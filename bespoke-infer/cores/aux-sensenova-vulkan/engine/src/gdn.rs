//! Single-token decode of the GDN (linear attention) half of a Sensenova layer, checked against the fork's
//! per-token activation dumps. Physical layers 0..2, no loop/mHC, no FFN.
//!
//! Each stage writes its intermediates to host-visible device memory, so `layer-check --part gdn` reports the
//! first diverging tensor. Mat-vecs reuse `MatVec` (W4); recurrent state and conv state live in `Pools` (W3.2).

use crate::gpu::{self, Arena, Gpu, Instance, Pipe, Place, Push, Rec, Slice};
use crate::matvec::MatVec;
use crate::pools::Pools;
use crate::weights::Weights;
use anyhow::{bail, ensure, Result};
use std::sync::Arc;
use bespoke_sdk_weights::gguf::GgmlType;
use bespoke_sdk_weights::gguf_dequant;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const TOL: f64 = 5e-3;
const EPS: f32 = 1e-6;
const STATE: usize = 32 * 128 * 128;

struct Ref {
    dims: Vec<usize>,
    data: Vec<f32>,
}

struct Refs {
    dir: PathBuf,
    dims: BTreeMap<String, Vec<usize>>,
    data: BTreeMap<String, Ref>,
    tokens: Vec<u32>,
}

impl Refs {
    fn load(dir: &Path) -> Result<Refs> {
        let mut dims = BTreeMap::new();
        let text = std::fs::read_to_string(dir.join("index.tsv"))?;
        for line in text.lines().skip(1) {
            let f: Vec<&str> = line.split('\t').collect();
            if f.len() < 6 {
                continue;
            }
            let d: Vec<usize> = f[1..5].iter().map(|s| s.parse::<usize>().unwrap()).collect();
            dims.insert(f[0].to_owned(), d);
        }
        let bytes = std::fs::read(dir.join("tokens.u32"))?;
        ensure!(bytes.len() % 4 == 0, "bad tokens.u32");
        let tokens = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        Ok(Refs { dir: dir.to_owned(), dims, data: BTreeMap::new(), tokens })
    }

    fn need(&mut self, name: &str) -> Result<()> {
        if self.data.contains_key(name) {
            return Ok(());
        }
        let d = self.dims.get(name).unwrap_or_else(|| panic!("no dump {name}"));
        let bytes = std::fs::read(self.dir.join(format!("{name}.f32")))?;
        let n: usize = d.iter().product();
        ensure!(bytes.len() == n * 4, "{name}: {} bytes, expected {}", bytes.len(), n * 4);
        let data = bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        self.data.insert(name.to_owned(), Ref { dims: d.clone(), data });
        Ok(())
    }

    /// One token row. Tokens are the last non-singleton axis after ne0; a dump is either [width, T] or
    /// [feature, head, T]. State dumps have no token axis and are read whole instead.
    fn row(&self, name: &str, pos: usize) -> &[f32] {
        let r = &self.data[name];
        let ti = (1..4).rev().find(|&i| r.dims[i] > 1).expect("no token axis");
        let w: usize = r.dims[..ti].iter().product();
        assert!(pos < r.dims[ti], "position {pos} outside {name}");
        &r.data[pos * w..(pos + 1) * w]
    }
}

/// One token's intermediates in host-visible device memory; their addresses go into Vulkan push constants.
pub(crate) struct Buf {
    pub(crate) hidden: Slice,
    pub(crate) norm: Slice,
    pub(crate) qkv: Slice,
    pub(crate) z: Slice,
    pub(crate) alpha: Slice,
    pub(crate) beta: Slice,
    pub(crate) a_softplus: Slice,
    pub(crate) gate: Slice,
    pub(crate) beta_sig: Slice,
    pub(crate) conv_raw: Slice,
    pub(crate) conv_silu: Slice,
    pub(crate) q_norm: Slice,
    pub(crate) k_norm: Slice,
    pub(crate) attn: Slice,
    /// Weighted per-head RMSNorm; the fork dumps only the pre-weight `norm` node, so no reference exists.
    #[allow(dead_code)]
    pub(crate) gnorm: Slice,
    pub(crate) gnorm_raw: Slice,
    pub(crate) final_out: Slice,
    pub(crate) lin_out: Slice,
    pub(crate) residual: Slice,
    pub(crate) state_host: Slice,
    pub(crate) conv_host: Slice,
}

impl Buf {
    pub(crate) fn map(&self) -> Vec<(&'static str, Slice)> {
        vec![
            ("gdn.hidden", self.hidden), ("gdn.norm", self.norm), ("gdn.qkv", self.qkv),
            ("gdn.z", self.z), ("gdn.alpha", self.alpha), ("gdn.beta", self.beta),
            ("gdn.a_softplus", self.a_softplus), ("gdn.gate", self.gate), ("gdn.beta_sig", self.beta_sig),
            ("gdn.conv_raw", self.conv_raw), ("gdn.conv_silu", self.conv_silu),
            ("gdn.q_norm", self.q_norm), ("gdn.k_norm", self.k_norm), ("gdn.attn", self.attn),
            ("gdn.gnorm", self.gnorm), ("gdn.gnorm_raw", self.gnorm_raw),
            ("gdn.final_out", self.final_out), ("gdn.lin_out", self.lin_out),
            ("gdn.residual", self.residual), ("gdn.state_host", self.state_host), ("gdn.conv_host", self.conv_host),
        ]
    }

    fn alloc(g: &Gpu, arena: &mut Arena) -> Result<Buf> {
        let mut b = |n: usize| arena.alloc(g, n * 4);
        Ok(Buf {
            hidden: b(4096)?,
            norm: b(4096)?,
            qkv: b(8192)?,
            z: b(4096)?,
            alpha: b(32)?,
            beta: b(32)?,
            a_softplus: b(32)?,
            gate: b(32)?,
            beta_sig: b(32)?,
            conv_raw: b(8192)?,
            conv_silu: b(8192)?,
            q_norm: b(16 * 128)?,
            k_norm: b(16 * 128)?,
            attn: b(32 * 128)?,
            gnorm_raw: b(32 * 128)?,
            gnorm: b(32 * 128)?,
            final_out: b(4096)?,
            lin_out: b(4096)?,
            residual: b(4096)?,
            state_host: b(STATE)?,
            conv_host: b(3 * 8192)?,
        })
    }
}

/// Record-only GDN half; the caller owns the command buffer and submission so a token can span all layers.
pub(crate) struct GdnHalf<'a> {
    g: &'a Gpu,
    w: &'a Weights,
    pools: &'a Pools,
    mv: &'a MatVec<'a>,
    _arena: Arena,
    buf: Buf,
    norm4: Arc<Pipe>,
    norm128: Arc<Pipe>,
    conv_pipe: Arc<Pipe>,
    gates_pipe: Arc<Pipe>,
    step_pipe: Arc<Pipe>,
    add_pipe: Arc<Pipe>,
}

impl<'a> GdnHalf<'a> {
    pub(crate) fn new(g: &'a Gpu, w: &'a Weights, pools: &'a Pools, mv: &'a MatVec<'a>) -> Result<GdnHalf<'a>> {
        let mut arena = Arena::new(Place::Device, 0);
        let buf = Buf::alloc(g, &mut arena)?;
        Ok(GdnHalf {
            g,
            w,
            pools,
            mv,
            _arena: arena,
            buf,
            norm4: g.pipe("gdn_norm", &[4096])?,
            norm128: g.pipe("gdn_norm", &[128])?,
            conv_pipe: g.pipe("gdn_conv", &[])?,
            gates_pipe: g.pipe("gdn_gates", &[])?,
            step_pipe: g.pipe("gdn_step", &[])?,
            add_pipe: g.pipe("gdn_add", &[])?,
        })
    }

    pub(crate) fn buf(&self) -> &Buf {
        &self.buf
    }

    pub(crate) fn state(&self, layer: usize) -> Slice {
        let slot = self.pools.gdn_slot(layer).expect("not a GDN layer");
        self.pools.gdn_state.sub(slot * STATE * 4, STATE * 4)
    }

    pub(crate) fn conv(&self, layer: usize) -> Slice {
        let slot = self.pools.gdn_slot(layer).expect("not a GDN layer");
        self.pools.gdn_conv.sub(slot * self.pools.conv_bytes, self.pools.conv_bytes)
    }

    pub(crate) fn residual_slice(&self) -> Slice {
        self.buf.residual
    }

    pub(crate) fn reset(&self, rec: &mut Rec, layer: usize) -> Result<()> {
        let state = self.state(layer);
        let conv = self.conv(layer);
        rec.fill(self.g, &state, state.bytes, 0);
        rec.fill(self.g, &conv, conv.bytes, 0);
        rec.copy(self.g, &state, &self.buf.state_host, state.bytes);
        Ok(())
    }

    /// Append this layer's GDN half; `x` is the device address of one 4096-float layer input.
    /// Returns `attn_residual` when `add_residual`, else the bare sublayer output (mHC uses the merge instead).
    pub(crate) fn record(&self, rec: &mut Rec, layer: usize, _pos: usize, x: u64, add_residual: bool) -> Result<u64> {
        let block = Weights::physical_block(layer);
        let prefix = format!("blk.{block}.");
        let wnorm = self.w.get(&format!("{prefix}attn_norm.weight"));
        let wqkv = tref(self.w, &format!("{prefix}attn_qkv.weight"));
        let wz = tref(self.w, &format!("{prefix}attn_gate.weight"));
        let wbeta = tref(self.w, &format!("{prefix}ssm_beta.weight"));
        let walpha = tref(self.w, &format!("{prefix}ssm_alpha.weight"));
        let wconv = self.w.get(&format!("{prefix}ssm_conv1d.weight"));
        let wdt = self.w.get(&format!("{prefix}ssm_dt.bias"));
        let wa = self.w.get(&format!("{prefix}ssm_a"));
        let wsnorm = self.w.get(&format!("{prefix}ssm_norm.weight"));
        let wsout = tref(self.w, &format!("{prefix}ssm_out.weight"));
        let slot = self.pools.gdn_slot(layer)?;
        let state = self.pools.gdn_state.sub(slot * STATE * 4, STATE * 4);
        let conv = self.pools.gdn_conv.sub(slot * self.pools.conv_bytes, self.pools.conv_bytes);
        let buf = &self.buf;

        let push = Push::new().p(x).p(wnorm.addr).p(buf.norm.addr).p(0).f(EPS).u(1).u(1).u(0);
        rec.dispatch(self.g, &self.norm4, &push, (1, 1, 1));
        self.mv.record(rec, &wqkv, buf.norm.addr, buf.qkv.addr)?;
        self.mv.record(rec, &wz, buf.norm.addr, buf.z.addr)?;
        self.mv.record(rec, &walpha, buf.norm.addr, buf.alpha.addr)?;
        self.mv.record(rec, &wbeta, buf.norm.addr, buf.beta.addr)?;

        let gp = Push::new()
            .p(buf.alpha.addr).p(buf.beta.addr).p(wdt.addr).p(wa.addr)
            .p(buf.a_softplus.addr).p(buf.gate.addr).p(buf.beta_sig.addr)
            .u(32);
        rec.dispatch(self.g, &self.gates_pipe, &gp, (1, 1, 1));

        let cp = Push::new()
            .p(conv.addr).p(buf.qkv.addr).p(wconv.addr)
            .p(buf.conv_raw.addr).p(buf.conv_silu.addr)
            .u(8192);
        rec.dispatch(self.g, &self.conv_pipe, &cp, (8192 / 64, 1, 1));
        for (src, dst) in [(buf.conv_silu.addr, buf.q_norm.addr), (buf.conv_silu.at(2048 * 4), buf.k_norm.addr)] {
            let np = Push::new().p(src).p(0).p(dst).p(0).f(EPS).u(0).u(0).u(0);
            rec.dispatch(self.g, &self.norm128, &np, (16, 1, 1));
        }

        let sp = Push::new()
            .p(state.addr).p(buf.q_norm.addr).p(buf.k_norm.addr)
            .p(buf.conv_silu.at(4096 * 4)).p(buf.gate.addr).p(buf.beta_sig.addr)
            .p(buf.attn.addr);
        rec.dispatch(self.g, &self.step_pipe, &sp, (32 * 128 / 64, 1, 1));

        let np = Push::new()
            .p(buf.attn.addr).p(wsnorm.addr).p(buf.gnorm.addr).p(buf.z.addr)
            .f(EPS).u(1).u(1).u(1).p(buf.final_out.addr).p(buf.gnorm_raw.addr);
        rec.dispatch(self.g, &self.norm128, &np, (32, 1, 1));
        self.mv.record(rec, &wsout, buf.final_out.addr, buf.lin_out.addr)?;
        if !add_residual {
            return Ok(buf.lin_out.addr);
        }
        let ap = Push::new().p(buf.lin_out.addr).p(x).p(buf.residual.addr).u(4096);
        rec.dispatch(self.g, &self.add_pipe, &ap, (4096 / 64, 1, 1));
        Ok(buf.residual.addr)
    }
}

struct Report {
    worst: BTreeMap<String, f64>,
    fails: Vec<String>,
}

impl Report {
    fn new() -> Report {
        Report { worst: BTreeMap::new(), fails: vec![] }
    }

    fn cmp(&mut self, ours: &[f32], reference: &[f32], layer: usize, pos: usize, name: &str) -> Result<()> {
        assert_eq!(ours.len(), reference.len(), "{name}: {} vs {} values", ours.len(), reference.len());
        let mut num = 0f64;
        let mut den = 0f64;
        let mut mx = 0f64;
        let mut bad = 0usize;
        for (a, b) in ours.iter().zip(reference.iter()) {
            if !a.is_finite() || !b.is_finite() {
                bad += 1;
            }
            let d = *a as f64 - *b as f64;
            den += *b as f64 * *b as f64;
            num += d * d;
            mx = mx.max(d.abs());
        }
        let computed = if den == 0.0 { mx } else { (num / den).sqrt() };
        let rel = if bad > 0 || !computed.is_finite() || mx.is_nan() { f64::INFINITY } else { computed };
        println!("layer {layer} pos {pos:2} {name:<26} rel_l2={rel:.3e} max_abs={mx:.3e} bad={bad}");
        let w = self.worst.entry(name.to_owned()).or_insert(0.0);
        *w = w.max(rel);
        if rel > TOL {
            self.fails.push(format!("layer {layer} pos {pos} {name}: rel_l2={rel:.3e} bad={bad}"));
        }
        Ok(())
    }
}

fn tref(w: &Weights, name: &str) -> crate::matvec::TensorRef {
    let t = w.get(name);
    crate::matvec::TensorRef {
        addr: t.addr,
        rows: *t.dims.last().expect("no dims"),
        cols: t.dims[0],
        row_bytes: t.bytes / *t.dims.last().expect("no dims"),
        ty: t.ty,
    }
}

fn input_row(w: &Weights, refs: &Refs, layer: usize, pos: usize, out: &mut [f32]) -> Result<()> {
    if layer == 0 {
        let tok = refs.tokens[pos] as usize;
        gguf_dequant::dequant(GgmlType::Q8_0, w.embd_row(tok)?, out)?;
    } else {
        out.copy_from_slice(refs.row(&format!("l_out-{}", layer - 1), pos));
    }
    Ok(())
}

pub fn run(device: &str, model: &Path, refs_dir: &Path, layers: &[usize], part: &str) -> Result<()> {
    ensure!(part == "gdn", "layer-check: unknown part {part} (this CLI supports gdn)");
    ensure!(layers.iter().all(|&l| l < 3), "this bring-up covers layers 0..2");
    let t0 = std::time::Instant::now();
    let inst = Instance::new()?;
    let g = Gpu::open(&inst, device, 0)?;
    eprintln!("layer-check --part gdn on {}", g.name);
    let w = Weights::load(&g, model)?;
    let pools = Pools::alloc(&g, &w, 64, 1)?;
    let mv = MatVec::new(&g)?;
    let mut refs = Refs::load(refs_dir)?;
    for &l in layers {
        if l > 0 {
            refs.need(&format!("l_out-{}", l - 1))?;
        }
    }
    // Device-local scratch for bandwidth. (The earlier "GTT is stale" note was a misdiagnosed norm-shader race, LOG L-010.)
    let half = GdnHalf::new(&g, &w, &pools, &mv)?;
    let buf = half.buf();
    let mut report = Report::new();
    let mut rec = Rec::new(&g, false)?;

    for &layer in layers {

        // Reset both recurrent states to zero for this layer's 24-token run and capture the pre-state dump.
        rec.begin(&g, false)?;
        half.reset(&mut rec, layer)?;
        rec.end(&g)?;
        let f = g.fence()?;
        gpu::submit(&g, g.cq, rec.cb, f)?;
        gpu::wait(&g, f, 0)?;
        unsafe { g.device.destroy_fence(f, None) };

        for n in [
            "attn_norm", "linear_attn_qkv_mixed", "z", "alpha", "beta", "conv_input", "conv_output_raw",
            "conv_output_silu", "q_conv", "k_conv", "v_conv_predelta", "q_conv_predelta", "k_conv_predelta",
            "conv_state_last", "a_softplus", "gate", "beta_sigmoid", "state_predelta", "new_state",
            "attn_output", "final_output", "linear_attn_out", "attn_residual",
        ] {
            refs.need(&format!("{n}-{layer}"))?;
        }
        refs.need(&format!("norm-{layer}#2"))?;

        let name = format!("state_predelta-{layer}");
        report.cmp(&buf.state_host.read::<f32>(0, STATE), &refs.data[&name].data, layer, 0, "state_predelta (before token 0)")?;

        for pos in 0..refs.tokens.len() {
            let mut x = vec![0f32; 4096];
            input_row(&w, &refs, layer, pos, &mut x)?;
            buf.hidden.write(0, &x);

            rec.begin(&g, false)?;
            let conv = half.conv(layer);
            rec.copy(&g, &conv, &buf.conv_host, pools.conv_bytes);

            half.record(&mut rec, layer, pos, buf.hidden.addr, true)?;

            rec.end(&g)?;
            let f = g.fence()?;
            gpu::submit(&g, g.cq, rec.cb, f)?;
            gpu::wait(&g, f, 0)?;
            unsafe { g.device.destroy_fence(f, None) };

            report.cmp(&buf.norm.read::<f32>(0, 4096), refs.row(&format!("attn_norm-{layer}"), pos), layer, pos, "attn_norm")?;
            report.cmp(&buf.qkv.read::<f32>(0, 8192), refs.row(&format!("linear_attn_qkv_mixed-{layer}"), pos), layer, pos, "linear_attn_qkv_mixed")?;
            report.cmp(&buf.z.read::<f32>(0, 4096), refs.row(&format!("z-{layer}"), pos), layer, pos, "z")?;
            report.cmp(&buf.alpha.read::<f32>(0, 32), refs.row(&format!("alpha-{layer}"), pos), layer, pos, "alpha")?;
            report.cmp(&buf.beta.read::<f32>(0, 32), refs.row(&format!("beta-{layer}"), pos), layer, pos, "beta")?;
            report.cmp(&buf.a_softplus.read::<f32>(0, 32), refs.row(&format!("a_softplus-{layer}"), pos), layer, pos, "a_softplus")?;
            report.cmp(&buf.gate.read::<f32>(0, 32), refs.row(&format!("gate-{layer}"), pos), layer, pos, "gate")?;
            report.cmp(&buf.beta_sig.read::<f32>(0, 32), refs.row(&format!("beta_sigmoid-{layer}"), pos), layer, pos, "beta_sigmoid")?;

            // conv_input / conv_state_last are [tap, channel] views with ne0 fastest: channel-major on disk.
            let cs = buf.conv_host.read::<f32>(0, 24576);
            let qkv = buf.qkv.read::<f32>(0, 8192);
            let r = &refs.data[&format!("conv_input-{layer}")].data;
            let mut got = vec![0f32; 4 * 8192];
            let mut want = vec![0f32; 4 * 8192];
            for c in 0..8192 {
                got[4 * c..4 * c + 4].copy_from_slice(&[cs[c], cs[8192 + c], cs[16384 + c], qkv[c]]);
                want[4 * c..4 * c + 4].copy_from_slice(&r[c * 27 + pos..c * 27 + pos + 4]);
            }
            report.cmp(&got, &want, layer, pos, "conv_input_window")?;
            report.cmp(&buf.conv_raw.read::<f32>(0, 8192), refs.row(&format!("conv_output_raw-{layer}"), pos), layer, pos, "conv_output_raw")?;
            report.cmp(&buf.conv_silu.read::<f32>(0, 8192), refs.row(&format!("conv_output_silu-{layer}"), pos), layer, pos, "conv_output_silu")?;
            report.cmp(&buf.conv_silu.read::<f32>(0, 2048), refs.row(&format!("q_conv-{layer}"), pos), layer, pos, "q_conv")?;
            report.cmp(&buf.conv_silu.read::<f32>(2048, 2048), refs.row(&format!("k_conv-{layer}"), pos), layer, pos, "k_conv")?;
            report.cmp(&buf.conv_silu.read::<f32>(4096, 4096), refs.row(&format!("v_conv_predelta-{layer}"), pos), layer, pos, "v_conv_predelta")?;
            report.cmp(&buf.q_norm.read::<f32>(0, 2048), refs.row(&format!("q_conv_predelta-{layer}"), pos), layer, pos, "q_conv_predelta")?;
            report.cmp(&buf.k_norm.read::<f32>(0, 2048), refs.row(&format!("k_conv_predelta-{layer}"), pos), layer, pos, "k_conv_predelta")?;

            report.cmp(&buf.attn.read::<f32>(0, 32 * 128), refs.row(&format!("attn_output-{layer}"), pos), layer, pos, "attn_output")?;
            report.cmp(&buf.gnorm_raw.read::<f32>(0, 32 * 128), refs.row(&format!("norm-{layer}#2"), pos), layer, pos, "gated_norm (pre-weight)")?;
            report.cmp(&buf.final_out.read::<f32>(0, 4096), refs.row(&format!("final_output-{layer}"), pos), layer, pos, "final_output")?;
            report.cmp(&buf.lin_out.read::<f32>(0, 4096), refs.row(&format!("linear_attn_out-{layer}"), pos), layer, pos, "linear_attn_out")?;
            report.cmp(&buf.residual.read::<f32>(0, 4096), refs.row(&format!("attn_residual-{layer}"), pos), layer, pos, "attn_residual")?;
        }

        // Capture the recurrent states after the final token for the whole-state dumps.
        rec.begin(&g, false)?;
        let conv = half.conv(layer);
        let state = half.state(layer);
        rec.copy(&g, &conv, &buf.conv_host, pools.conv_bytes);
        rec.copy(&g, &state, &buf.state_host, state.bytes);
        rec.end(&g)?;
        let f = g.fence()?;
        gpu::submit(&g, g.cq, rec.cb, f)?;
        gpu::wait(&g, f, 0)?;
        unsafe { g.device.destroy_fence(f, None) };

        let cs = buf.conv_host.read::<f32>(0, 24576);
        let mut csl = vec![0f32; 3 * 8192];
        for c in 0..8192 {
            csl[3 * c..3 * c + 3].copy_from_slice(&[cs[c], cs[8192 + c], cs[16384 + c]]);
        }
        let name = format!("conv_state_last-{layer}");
        report.cmp(&csl, &refs.data[&name].data, layer, refs.tokens.len() - 1, "conv_state_last")?;
        let name = format!("new_state-{layer}");
        report.cmp(&buf.state_host.read::<f32>(0, STATE), &refs.data[&name].data, layer, refs.tokens.len() - 1, "new_state")?;
    }

    println!("\nWorst relative L2 over all compared positions / layers (tolerance {TOL}):");
    for (name, v) in &report.worst {
        println!("  {name:<26} {v:.3e} {}", if *v <= TOL { "PASS" } else { "FAIL" });
    }
    if report.fails.is_empty() {
        println!("layer-check --part gdn: PASS ({} layers, {} positions, {} tensors, {:.1}s)", layers.len(), refs.tokens.len(), report.worst.len(), t0.elapsed().as_secs_f64());
    } else {
        println!("layer-check --part gdn: FAIL ({} violations)", report.fails.len());
        for s in report.fails.iter().take(10) {
            println!("  {s}");
        }
        bail!("GDN check failed");
    }
    Ok(())
}
