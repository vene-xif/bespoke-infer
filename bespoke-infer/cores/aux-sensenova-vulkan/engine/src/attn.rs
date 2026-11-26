//! Single-token decode of the full-attention half of physical layer 3, checked against the fork's per-token
//! activation dumps. No loop/mHC, no FFN, no prefill. Q8_0 K/V live in the one-slot KV pool; every intermediate
//! is device-local memory (bandwidth; see LOG L-010 for the corrected GTT note).

use crate::gpu::{self, Arena, Gpu, Instance, Pipe, Place, Push, Rec, Slice};
use crate::matvec::MatVec;
use crate::pools::{KvKind, Pools};
use crate::weights::Weights;
use anyhow::{bail, ensure, Result};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const TOL: f64 = 5e-3;
const EPS: f32 = 1e-6;
const LAYER: usize = 3;
/// Scratch rows are transient per token; `pos` can reach thousands in decode, so the row index wraps.
const SCRATCH_ROWS: usize = 24;
struct Refs {
    dir: PathBuf,
    dims: BTreeMap<String, Vec<usize>>,
    data: BTreeMap<String, Ref>,
    tokens: Vec<u32>,
}

impl Refs {
    fn load(dir: &Path) -> Result<Refs> {
        let mut dims = BTreeMap::new();
        for line in std::fs::read_to_string(dir.join("index.tsv"))?.lines().skip(1) {
            let f: Vec<&str> = line.split('\t').collect();
            if f.len() < 6 {
                continue;
            }
            dims.insert(f[0].to_owned(), (1..5).map(|i| f[i].parse::<usize>().unwrap()).collect());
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

    /// One token row: ggml writes ne0 fastest, so the token axis is the last non-singleton dimension.
    fn row(&self, name: &str, pos: usize) -> &[f32] {
        let r = &self.data[name];
        let ti = (1..4).rev().find(|&i| r.dims[i] > 1).expect("no token axis");
        let w: usize = r.dims[..ti].iter().product();
        assert!(pos < r.dims[ti], "position {pos} outside {name}");
        &r.data[pos * w..(pos + 1) * w]
    }
}

struct Ref {
    dims: Vec<usize>,
    data: Vec<f32>,
}

/// All device-local scratch for one token. Addresses go into Vulkan push constants; host reads after the fence.
pub(crate) struct Buf {
    pub(crate) hidden: Slice,
    pub(crate) norm: Slice,
    pub(crate) qkv: Slice,
    pub(crate) q: Slice,
    pub(crate) gate: Slice,
    pub(crate) k: Slice,
    pub(crate) v: Slice,
    pub(crate) qnorm: Slice,
    pub(crate) qnorm_raw: Slice,
    pub(crate) knorm: Slice,
    pub(crate) knorm_raw: Slice,
    pub(crate) qrope: Slice,
    pub(crate) krope: Slice,
    pub(crate) qrot: Slice,
    pub(crate) krot: Slice,
    pub(crate) vrot: Slice,
    pub(crate) attn_rot: Slice,
    pub(crate) attn: Slice,
    pub(crate) gate_sig: Slice,
    pub(crate) gated: Slice,
    pub(crate) lin_out: Slice,
    pub(crate) residual: Slice,
}

impl Buf {
    pub(crate) fn map(&self) -> Vec<(&'static str, Slice)> {
        vec![
            ("attn.hidden", self.hidden), ("attn.norm", self.norm), ("attn.qkv", self.qkv),
            ("attn.q", self.q), ("attn.gate", self.gate), ("attn.k", self.k), ("attn.v", self.v),
            ("attn.qnorm", self.qnorm), ("attn.qnorm_raw", self.qnorm_raw),
            ("attn.knorm", self.knorm), ("attn.knorm_raw", self.knorm_raw),
            ("attn.qrope", self.qrope), ("attn.krope", self.krope),
            ("attn.qrot", self.qrot), ("attn.krot", self.krot), ("attn.vrot", self.vrot),
            ("attn.attn_rot", self.attn_rot), ("attn.attn", self.attn),
            ("attn.gate_sig", self.gate_sig), ("attn.gated", self.gated),
            ("attn.lin_out", self.lin_out), ("attn.residual", self.residual),
        ]
    }

    fn alloc(g: &Gpu, arena: &mut Arena) -> Result<Buf> {
        let t = SCRATCH_ROWS;
        let mut b = |n: usize| arena.alloc(g, n * 4);
        Ok(Buf {
            hidden: b(t * 4096)?,
            norm: b(t * 4096)?,
            qkv: b(t * 8192)?,
            q: b(t * 4096)?,
            gate: b(t * 4096)?,
            k: b(t * 1024)?,
            v: b(t * 1024)?,
            qnorm: b(t * 4096)?,
            qnorm_raw: b(t * 4096)?,
            knorm: b(t * 1024)?,
            knorm_raw: b(t * 1024)?,
            qrope: b(t * 4096)?,
            krope: b(t * 1024)?,
            qrot: b(t * 4096)?,
            krot: b(t * 1024)?,
            vrot: b(t * 1024)?,
            attn_rot: b(t * 4096)?,
            attn: b(t * 4096)?,
            gate_sig: b(t * 4096)?,
            gated: b(t * 4096)?,
            lin_out: b(t * 4096)?,
            residual: b(t * 4096)?,
        })
    }
}

/// Record-only full-attention half; the caller owns the command buffer and submission. One scratch set holds all
/// 24 token rows (indexed by `pos`), while KV state lives in this execution's `Pools` slot.
pub(crate) struct AttnHalf<'a> {
    g: &'a Gpu,
    w: &'a Weights,
    pools: &'a Pools,
    mv: &'a MatVec<'a>,
    _arena: Arena,
    buf: Buf,
    _h_arena: Arena,
    h256s: Slice,
    h64s: Slice,
    norm4: Arc<Pipe>,
    split: Arc<Pipe>,
    qknorm: Arc<Pipe>,
    rope: Arc<Pipe>,
    rope_k: Arc<Pipe>,
    kvq: Arc<Pipe>,
    decode: Arc<Pipe>,
    gate: Arc<Pipe>,
    had256: Arc<Pipe>,
    had64: Arc<Pipe>,
    add: Arc<Pipe>,
}

impl<'a> AttnHalf<'a> {
    pub(crate) fn new(g: &'a Gpu, w: &'a Weights, pools: &'a Pools, mv: &'a MatVec<'a>) -> Result<AttnHalf<'a>> {
        let mut arena = Arena::new(Place::Device, 0);
        let buf = Buf::alloc(g, &mut arena)?;
        // The fork rotates Q/K by H256 and V by H64 before quantizing into the q8_0 KV cache, and unrotates the
        // attention result by H64. Upload the same orthonormal matrices (H*H = I).
        let mut h_arena = Arena::new(Place::Device, 0);
        let h256 = hadamard(256);
        let h64 = hadamard(64);
        let h256s = h_arena.alloc(g, h256.len() * 4)?;
        let h64s = h_arena.alloc(g, h64.len() * 4)?;
        h256s.write(0, &h256);
        h64s.write(0, &h64);
        Ok(AttnHalf {
            g,
            w,
            pools,
            mv,
            _arena: arena,
            buf,
            _h_arena: h_arena,
            h256s,
            h64s,
            norm4: g.pipe("attn_norm", &[])?,
            split: g.pipe("attn_split", &[])?,
            qknorm: g.pipe("attn_qknorm", &[])?,
            rope: g.pipe("attn_rope", &[16])?,
            rope_k: g.pipe("attn_rope", &[4])?,
            kvq: g.pipe("attn_kvq", &[])?,
            decode: g.pipe("attn_decode", &[])?,
            gate: g.pipe("attn_gate", &[])?,
            had256: g.pipe("attn_hadamard", &[256])?,
            had64: g.pipe("attn_hadamard", &[64])?,
            add: g.pipe("attn_add", &[])?,
        })
    }

    pub(crate) fn buf(&self) -> &Buf {
        &self.buf
    }

    pub(crate) fn residual_slice(&self, pos: usize) -> Slice {
        self.buf.residual.sub((pos % SCRATCH_ROWS) * 4096 * 4, 4096 * 4)
    }

    pub(crate) fn reset(&self, rec: &mut Rec) -> Result<()> {
        self.reset_slot(rec, LAYER)
    }

    /// Zero this execution's KV slot. Every execution has its own slot (LOG L-010 / pools.rs).
    pub(crate) fn reset_slot(&self, rec: &mut Rec, layer: usize) -> Result<()> {
        let (_, k_off) = self.pools.kv_offset(layer, KvKind::K, 0)?;
        let (_, v_off) = self.pools.kv_offset(layer, KvKind::V, 0)?;
        let kslot = self.pools.kv[0].sub(k_off, self.pools.ctx as usize * 1088);
        let vslot = self.pools.kv[1].sub(v_off, self.pools.ctx as usize * 1088);
        rec.fill(self.g, &kslot, kslot.bytes, 0);
        rec.fill(self.g, &vslot, vslot.bytes, 0);
        Ok(())
    }

    /// Append this layer's attention half; `x` is the device address of one 4096-float layer input.
    /// Returns `attn_residual` when `add_residual`, else the bare sublayer output (mHC uses the merge instead).
    pub(crate) fn record(&self, rec: &mut Rec, layer: usize, pos: usize, x: u64, add_residual: bool) -> Result<u64> {
        let p = format!("blk.{}.", Weights::physical_block(layer));
        let wnorm = self.w.get(&format!("{p}attn_norm.weight"));
        let wq = tref(self.w, &format!("{p}attn_q.weight"));
        let wk = tref(self.w, &format!("{p}attn_k.weight"));
        let wv = tref(self.w, &format!("{p}attn_v.weight"));
        let wqnorm = self.w.get(&format!("{p}attn_q_norm.weight"));
        let wknorm = self.w.get(&format!("{p}attn_k_norm.weight"));
        let wo = tref(self.w, &format!("{p}attn_output.weight"));
        let buf = &self.buf;
        let slot = pos % SCRATCH_ROWS;
        let (_, k_off) = self.pools.kv_offset(layer, KvKind::K, 0)?;
        let (_, v_off) = self.pools.kv_offset(layer, KvKind::V, 0)?;
        let kpool = self.pools.kv[0].at(k_off);
        let vpool = self.pools.kv[1].at(v_off);

        // Fork YaRN hparams: factor 2, orig ctx 262144, base 1e7, beta_fast 32, beta_slow 1 -> corr dims [14,22].
        // llama-context.cpp cancels get_mscale(2) in cparams.yarn_attn_factor; rope_yarn's own mscale of
        // 1 + 0.1*ln(2) is therefore the only magnitude scaling (the shader applies it internally).
        let attn_factor = 1.0f32;
        let rope_push = Push::new()
            .p(buf.qnorm.addr).p(buf.qrope.addr).u(pos as u32)
            .f(0.5).f(1.0).f(attn_factor).f(1e7f64.powf(-2.0 / 64.0) as f32)
            .f(14.0).f(22.0).u(slot as u32);

        let nbase = slot * 4096 * 4;
        let kbase = slot * 1024 * 4;
        let np = Push::new().p(x).p(wnorm.addr).p(buf.norm.at(nbase)).f(EPS).u(0);
        rec.dispatch(self.g, &self.norm4, &np, (1, 1, 1));
        self.mv.record(rec, &wq, buf.norm.at(nbase), buf.qkv.at(slot * 8192 * 4))?;
        self.mv.record(rec, &wk, buf.norm.at(nbase), buf.k.at(kbase))?;
        self.mv.record(rec, &wv, buf.norm.at(nbase), buf.v.at(kbase))?;
        let sp = Push::new().p(buf.qkv.addr).p(buf.q.addr).p(buf.gate.addr).u(slot as u32);
        rec.dispatch(self.g, &self.split, &sp, (4096 / 64, 1, 1));

        let qnp = Push::new().p(buf.q.addr).p(wqnorm.addr).p(buf.qnorm.addr).p(buf.qnorm_raw.addr)
            .f(EPS).u(slot as u32).u(16);
        rec.dispatch(self.g, &self.qknorm, &qnp, (16, 1, 1));
        let knp = Push::new().p(buf.k.addr).p(wknorm.addr).p(buf.knorm.addr).p(buf.knorm_raw.addr)
            .f(EPS).u(slot as u32).u(4);
        rec.dispatch(self.g, &self.qknorm, &knp, (4, 1, 1));

        rec.dispatch(self.g, &self.rope, &rope_push, (16, 1, 1));
        let kr = Push::new().p(buf.knorm.addr).p(buf.krope.addr).u(pos as u32)
            .f(0.5).f(1.0).f(attn_factor).f(1e7f64.powf(-2.0 / 64.0) as f32).f(14.0).f(22.0).u(slot as u32);
        rec.dispatch(self.g, &self.rope_k, &kr, (4, 1, 1));

        let qh = Push::new().p(buf.qrope.addr).p(self.h256s.addr).p(buf.qrot.addr).u(slot as u32);
        rec.dispatch(self.g, &self.had256, &qh, (16, 1, 1));
        let kh = Push::new().p(buf.krope.addr).p(self.h256s.addr).p(buf.krot.addr).u(slot as u32);
        rec.dispatch(self.g, &self.had256, &kh, (4, 1, 1));
        let vh = Push::new().p(buf.v.addr).p(self.h64s.addr).p(buf.vrot.addr).u(slot as u32);
        rec.dispatch(self.g, &self.had64, &vh, (4, 1, 1));

        let kp = Push::new().p(buf.krot.addr).p(buf.vrot.addr).p(kpool).p(vpool)
            .u(pos as u32).u(slot as u32);
        rec.dispatch(self.g, &self.kvq, &kp, (1, 1, 1));

        let ap = Push::new().p(buf.qrot.addr).p(kpool).p(vpool).p(buf.attn_rot.addr)
            .u(pos as u32).f(1.0 / 16.0).u(slot as u32);
        rec.dispatch(self.g, &self.decode, &ap, (16, 1, 1));
        let ah = Push::new().p(buf.attn_rot.addr).p(self.h64s.addr).p(buf.attn.addr).u(slot as u32);
        rec.dispatch(self.g, &self.had64, &ah, (16, 1, 1));

        let gp = Push::new().p(buf.gate.addr).p(buf.attn.addr).p(buf.gate_sig.addr).p(buf.gated.addr).u(slot as u32);
        rec.dispatch(self.g, &self.gate, &gp, (4096 / 64, 1, 1));
        self.mv.record(rec, &wo, buf.gated.at(nbase), buf.lin_out.at(nbase))?;
        if !add_residual {
            return Ok(buf.lin_out.at(nbase));
        }
        let rp = Push::new().p(buf.lin_out.at(nbase)).p(x).p(buf.residual.at(nbase)).u(0);
        rec.dispatch(self.g, &self.add, &rp, (4096 / 64, 1, 1));
        Ok(buf.residual.at(nbase))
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

    fn cmp(&mut self, ours: &[f32], reference: &[f32], pos: usize, name: &str) -> Result<()> {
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
        println!("layer {LAYER} pos {pos:2} {name:<22} rel_l2={rel:.3e} max_abs={mx:.3e} bad={bad}");
        let w = self.worst.entry(name.to_owned()).or_insert(0.0);
        *w = w.max(rel);
        if rel > TOL {
            self.fails.push(format!("layer {LAYER} pos {pos} {name}: rel_l2={rel:.3e} bad={bad}"));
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
/// `ggml_gen_hadamard` from the fork: orthonormal Sylvester H_n in natural order, symmetric with H*H = I.
fn hadamard(n: usize) -> Vec<f32> {
    let mut h = vec![0f32; n * n];
    h[0] = 1.0 / (n as f32).sqrt();
    let mut s = 1;
    while s < n {
        for i in 0..s {
            for j in 0..s {
                let v = h[i * n + j];
                h[(i + s) * n + j] = v;
                h[i * n + j + s] = v;
                h[(i + s) * n + j + s] = -v;
            }
        }
        s *= 2;
    }
    h
}

pub fn run(device: &str, model: &Path, refs_dir: &Path, layers: &[usize], part: &str) -> Result<()> {
    ensure!(part == "attn", "layer-check: unknown part {part} (this CLI supports gdn and attn)");
    ensure!(layers == [LAYER], "this bring-up covers only layer {LAYER}");
    let t0 = std::time::Instant::now();
    let inst = Instance::new()?;
    let g = Gpu::open(&inst, device, 0)?;
    eprintln!("layer-check --part attn on {}", g.name);
    let w = Weights::load(&g, model)?;
    let pools = Pools::alloc(&g, &w, 64, 1)?;
    let mv = MatVec::new(&g)?;
    let mut refs = Refs::load(refs_dir)?;
    refs.need(&format!("l_out-{}", LAYER - 1))?;
    for n in [
        "norm", "attn_norm", "Qcur_full", "Vcur", "Kcur", "Qcur_reshaped", "Qcur_normed", "Qcur",
        "Kcur_normed", "gate_reshaped", "attn_pregate", "gate_sigmoid", "attn_gated",
        "attn_output", "attn_residual",
    ] {
        refs.need(&format!("{n}-{LAYER}"))?;
    }
    for n in ["Vcur", "Kcur"] {
        refs.need(&format!("{n}-{LAYER}#2"))?;
    }
    refs.need(&format!("norm-{LAYER}#2"))?;
    refs.need(&format!("norm-{LAYER}#3"))?;

    let half = AttnHalf::new(&g, &w, &pools, &mv)?;
    let buf = half.buf();

    // Reset this execution's KV slot to a known state before stepping positions 0..23.
    let mut rec = Rec::new(&g, false)?;
    rec.begin(&g, false)?;
    half.reset(&mut rec)?;
    rec.end(&g)?;
    let f = g.fence()?;
    gpu::submit(&g, g.cq, rec.cb, f)?;
    gpu::wait(&g, f, 0)?;
    unsafe { g.device.destroy_fence(f, None) };


    let mut report = Report::new();
    for pos in 0..refs.tokens.len() {
        let x = refs.row(&format!("l_out-{}", LAYER - 1), pos);
        buf.hidden.write(pos * 4096, x);

        rec.begin(&g, false)?;
        half.record(&mut rec, LAYER, pos, buf.hidden.at(pos * 4096 * 4), true)?;
        rec.end(&g)?;
        let f = g.fence()?;
        gpu::submit(&g, g.cq, rec.cb, f)?;
        gpu::wait(&g, f, 0)?;
        unsafe { g.device.destroy_fence(f, None) };
        let (no, ko, qo) = (pos * 4096, pos * 1024, pos * 8192);
        report.cmp(&buf.norm.read::<f32>(no, 4096), refs.row(&format!("attn_norm-{LAYER}"), pos), pos, "attn_norm")?;
        report.cmp(&buf.qkv.read::<f32>(qo, 8192), refs.row(&format!("Qcur_full-{LAYER}"), pos), pos, "Qcur_full")?;
        report.cmp(&buf.k.read::<f32>(ko, 1024), refs.row(&format!("Kcur-{LAYER}"), pos), pos, "Kcur")?;
        report.cmp(&buf.v.read::<f32>(ko, 1024), refs.row(&format!("Vcur-{LAYER}"), pos), pos, "Vcur")?;
        report.cmp(&buf.q.read::<f32>(no, 4096), refs.row(&format!("Qcur_reshaped-{LAYER}"), pos), pos, "Qcur_reshaped")?;
        report.cmp(&buf.qnorm_raw.read::<f32>(no, 4096), refs.row(&format!("norm-{LAYER}#2"), pos), pos, "Q norm (raw)")?;
        report.cmp(&buf.qnorm.read::<f32>(no, 4096), refs.row(&format!("Qcur_normed-{LAYER}"), pos), pos, "Qcur_normed")?;
        report.cmp(&buf.knorm_raw.read::<f32>(ko, 1024), refs.row(&format!("norm-{LAYER}#3"), pos), pos, "K norm (raw)")?;
        report.cmp(&buf.knorm.read::<f32>(ko, 1024), refs.row(&format!("Kcur_normed-{LAYER}"), pos), pos, "Kcur_normed")?;
        report.cmp(&buf.qrope.read::<f32>(no, 4096), refs.row(&format!("Qcur-{LAYER}"), pos), pos, "Qcur (rope)")?;
        report.cmp(&buf.krope.read::<f32>(ko, 1024), refs.row(&format!("Kcur-{LAYER}#2"), pos), pos, "Kcur (rope)")?;
        report.cmp(&buf.gate.read::<f32>(no, 4096), refs.row(&format!("gate_reshaped-{LAYER}"), pos), pos, "gate_reshaped")?;
        report.cmp(&buf.attn.read::<f32>(no, 4096), refs.row(&format!("attn_pregate-{LAYER}"), pos), pos, "attn_pregate")?;
        report.cmp(&buf.gate_sig.read::<f32>(no, 4096), refs.row(&format!("gate_sigmoid-{LAYER}"), pos), pos, "gate_sigmoid")?;
        report.cmp(&buf.gated.read::<f32>(no, 4096), refs.row(&format!("attn_gated-{LAYER}"), pos), pos, "attn_gated")?;
        report.cmp(&buf.lin_out.read::<f32>(no, 4096), refs.row(&format!("attn_output-{LAYER}"), pos), pos, "attn_output")?;
        report.cmp(&buf.residual.read::<f32>(no, 4096), refs.row(&format!("attn_residual-{LAYER}"), pos), pos, "attn_residual")?;
    }

    println!("\nWorst relative L2 over all compared positions (tolerance {TOL}):");
    for (name, v) in &report.worst {
        println!("  {name:<22} {v:.3e} {}", if *v <= TOL { "PASS" } else { "FAIL" });
    }
    if report.fails.is_empty() {
        println!(
            "layer-check --part attn: PASS (1 layer, {} positions, {} tensors, {:.1}s)",
            refs.tokens.len(),
            report.worst.len(),
            t0.elapsed().as_secs_f64()
        );
    } else {
        println!("layer-check --part attn: FAIL ({} violations)", report.fails.len());
        for s in report.fails.iter().take(10) {
            println!("  {s}");
        }
        bail!("attention check failed");
    }
    Ok(())
}
