//! End-to-end single-token decode for plain layers 0..3: GDN/attention half + dense FFN half, recorded into one
//! command buffer per token. `layer-check --part ffn` compares every FFN intermediate against the fork's dumps
//! using the dumped `attn_residual`; `--part chain` feeds each layer from our previous layer's output, carrying
//! recurrent state and q8_0 KV across positions 0..23, and compares the four `attn_residual` / `l_out` rows.

use crate::attn::AttnHalf;
use crate::ffn::FfnHalf;
use crate::gdn::GdnHalf;
use crate::gpu::{self, Arena, Gpu, Instance, Place, Rec, Slice};
use crate::matvec::MatVec;
use crate::pools::Pools;
use crate::weights::Weights;
use anyhow::{bail, ensure, Result};
use bespoke_sdk_weights::gguf::GgmlType;
use bespoke_sdk_weights::gguf_dequant;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const DIM: usize = 4096;
const TOL_FFN: f64 = 5e-3;
const TOL_CHAIN: f64 = 1e-2;

/// All device-local, host-visible and coherent: a GTT scratch hand-off is stale on gfx803 (LOG L-007).
pub(crate) struct Decoder<'a> {
    w: &'a Weights,
    pools: &'a Pools,
    gdn: GdnHalf<'a>,
    attn: AttnHalf<'a>,
    ffn: FfnHalf<'a>,
    _arena: Arena,
    input: Slice,
    embd: Slice,
    chain_out: Vec<Slice>,
    chain_res: Vec<Slice>,
}

impl<'a> Decoder<'a> {
    pub(crate) fn new(g: &'a Gpu, w: &'a Weights, pools: &'a Pools, mv: &'a MatVec<'a>, layers: &[usize]) -> Result<Decoder<'a>> {
        let mut arena = Arena::new(Place::Device, 0);
        let input = arena.alloc(g, DIM * 4)?;
        let embd = arena.alloc(g, DIM * 4)?;
        let mut chain_out = vec![];
        let mut chain_res = vec![];
        for _ in layers {
            chain_out.push(arena.alloc(g, DIM * 4)?);
            chain_res.push(arena.alloc(g, DIM * 4)?);
        }
        Ok(Decoder {
            w,
            pools,
            gdn: GdnHalf::new(g, w, pools, mv)?,
            attn: AttnHalf::new(g, w, pools, mv)?,
            ffn: FfnHalf::new(g, mv)?,
            _arena: arena,
            input,
            embd,
            chain_out,
            chain_res,
        })
    }

    /// Append state/KV zeroing for this execution's layers (separate submission, before the token loop).
    pub(crate) fn reset(&self, rec: &mut Rec, layers: &[usize]) -> Result<()> {
        let mut attn_reset = false;
        for &layer in layers {
            if self.pools.gdn_slot(layer).is_ok() {
                self.gdn.reset(rec, layer)?;
            } else {
                attn_reset = true;
            }
        }
        if attn_reset {
            self.attn.reset(rec)?;
        }
        Ok(())
    }

    /// One layer, in order: attention/GDN half then FFN half, all into the caller's command buffer.
    pub(crate) fn decode_layer(&self, rec: &mut Rec, layer: usize, pos: usize, x: u64) -> Result<u64> {
        let residual = if self.pools.gdn_slot(layer).is_ok() {
            self.gdn.record(rec, layer, pos, x)?
        } else {
            self.attn.record(rec, layer, pos, x)?
        };
        self.ffn.record(rec, self.w, layer, residual)
    }

    /// Address of this layer's `attn_residual` row, for copying into a per-layer snapshot before the next layer.
    fn residual_slice(&self, layer: usize, pos: usize) -> Slice {
        if self.pools.gdn_slot(layer).is_ok() {
            self.gdn.residual_slice()
        } else {
            self.attn.residual_slice(pos)
        }
    }
}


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

    /// Dumps are [width, T] in ggml order: the token axis is the last non-singleton dimension.
    fn row(&self, name: &str, pos: usize) -> &[f32] {
        let r = &self.data[name];
        let ti = (1..4).rev().find(|&i| r.dims[i] > 1).expect("no token axis");
        let w: usize = r.dims[..ti].iter().product();
        assert!(pos < r.dims[ti], "position {pos} outside {name}");
        &r.data[pos * w..(pos + 1) * w]
    }
}

struct Report {
    worst: BTreeMap<String, f64>,
    fails: Vec<String>,
    tol: f64,
}

impl Report {
    fn new(tol: f64) -> Report {
        Report { worst: BTreeMap::new(), fails: vec![], tol }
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
        let w = self.worst.entry(name.to_owned()).or_insert(0.0);
        *w = w.max(rel);
        if rel > self.tol {
            self.fails.push(format!("layer {layer} pos {pos} {name}: rel_l2={rel:.3e} bad={bad}"));
        }
        Ok(())
    }

    fn finish(&self, part: &str, layers: &[usize], positions: usize) -> Result<()> {
        println!("\nWorst relative L2 over all compared positions / layers (tolerance {}):", self.tol);
        for (name, v) in &self.worst {
            println!("  {name:<28} {v:.3e} {}", if *v <= self.tol { "PASS" } else { "FAIL" });
        }
        if self.fails.is_empty() {
            println!(
                "layer-check --part {part}: PASS ({} layers, {} positions, {} tensors)",
                layers.len(), positions, self.worst.len()
            );
            Ok(())
        } else {
            println!("layer-check --part {part}: FAIL ({} violations)", self.fails.len());
            for s in self.fails.iter().take(10) {
                println!("  {s}");
            }
            bail!("{part} check failed")
        }
    }
}

/// End a recorded command buffer, submit on the compute queue and wait for the fence.
fn run_cb(g: &Gpu, rec: &mut Rec) -> Result<()> {
    rec.end(g)?;
    let f = g.fence()?;
    gpu::submit(g, g.cq, rec.cb, f)?;
    gpu::wait(g, f, 0)?;
    unsafe { g.device.destroy_fence(f, None) };
    Ok(())
}

fn raw_norm_name(layer: usize) -> String {
    if layer == 3 { format!("norm-{layer}#4") } else { format!("norm-{layer}#3") }
}
fn check_ffn(g: &Gpu, w: &Weights, decoder: &Decoder, refs: &mut Refs, layers: &[usize]) -> Result<()> {
    let mut report = Report::new(TOL_FFN);
    let mut rec = Rec::new(g, false)?;
    // The raw post-attention norm is `norm-N#3` for GDN layers (attn_norm is #1, gated norm #2), but the full
    // attention layer 3 spends #2/#3 on Q/K norms, so its post-FFN norm is `norm-3#4`.
    for &layer in layers {
        refs.need(&format!("attn_residual-{layer}"))?;
        refs.need(&raw_norm_name(layer))?;
        for n in ["attn_post_norm", "ffn_gate", "ffn_up", "ffn_swiglu", "ffn_out", "l_out"] {
            refs.need(&format!("{n}-{layer}"))?;
        }
    }
    for &layer in layers {
        for pos in 0..refs.tokens.len() {
            let mut x = vec![0f32; DIM];
            x.copy_from_slice(refs.row(&format!("attn_residual-{layer}"), pos));
            decoder.input.write(0, &x);

            rec.begin(g, false)?;
            decoder.ffn.record(&mut rec, w, layer, decoder.input.addr)?;
            run_cb(g, &mut rec)?;

            let b = decoder.ffn.buf();
            report.cmp(&b.norm_raw.read::<f32>(0, DIM), refs.row(&raw_norm_name(layer), pos), layer, pos, "raw_post_norm")?;
            report.cmp(&b.norm.read::<f32>(0, DIM), refs.row(&format!("attn_post_norm-{layer}"), pos), layer, pos, "attn_post_norm")?;
            report.cmp(&b.gate.read::<f32>(0, 12288), refs.row(&format!("ffn_gate-{layer}"), pos), layer, pos, "ffn_gate")?;
            report.cmp(&b.up.read::<f32>(0, 12288), refs.row(&format!("ffn_up-{layer}"), pos), layer, pos, "ffn_up")?;
            report.cmp(&b.swiglu.read::<f32>(0, 12288), refs.row(&format!("ffn_swiglu-{layer}"), pos), layer, pos, "ffn_swiglu")?;
            report.cmp(&b.ffn_out.read::<f32>(0, DIM), refs.row(&format!("ffn_out-{layer}"), pos), layer, pos, "ffn_out")?;
            report.cmp(&b.l_out.read::<f32>(0, DIM), refs.row(&format!("l_out-{layer}"), pos), layer, pos, "l_out")?;
        }
    }
    report.finish("ffn", layers, refs.tokens.len())
}

fn check_chain(g: &Gpu, w: &Weights, decoder: &Decoder, refs: &mut Refs, layers: &[usize]) -> Result<()> {
    ensure!(layers.first() == Some(&0) && layers.windows(2).all(|p| p[1] == p[0] + 1), "chain needs contiguous layers starting at 0");
    let mut report = Report::new(TOL_CHAIN);
    for &layer in layers {
        refs.need(&format!("attn_residual-{layer}"))?;
        refs.need(&format!("l_out-{layer}"))?;
    }
    let mut rec = Rec::new(g, false)?;
    rec.begin(g, false)?;
    decoder.reset(&mut rec, layers)?;
    run_cb(g, &mut rec)?;

    for pos in 0..refs.tokens.len() {
        let tok = refs.tokens[pos] as usize;
        let mut x = vec![0f32; DIM];
        gguf_dequant::dequant(GgmlType::Q8_0, w.embd_row(tok)?, &mut x)?;
        decoder.embd.write(0, &x);

        rec.begin(g, false)?;
        let mut cur = decoder.embd.addr;
        for (i, &layer) in layers.iter().enumerate() {
            let res = decoder.residual_slice(layer, pos);
            cur = decoder.decode_layer(&mut rec, layer, pos, cur)?;
            rec.copy(g, &res, &decoder.chain_res[i], DIM * 4);
            rec.copy(g, &decoder.ffn.buf().l_out, &decoder.chain_out[i], DIM * 4);
        }
        run_cb(g, &mut rec)?;

        for (i, &layer) in layers.iter().enumerate() {
            report.cmp(&decoder.chain_res[i].read::<f32>(0, DIM), refs.row(&format!("attn_residual-{layer}"), pos), layer, pos, &format!("attn_residual-{layer}"))?;
            report.cmp(&decoder.chain_out[i].read::<f32>(0, DIM), refs.row(&format!("l_out-{layer}"), pos), layer, pos, &format!("l_out-{layer}"))?;
        }
    }
    report.finish("chain", layers, refs.tokens.len())
}

/// CLI entry: `--part ffn` (dump-fed FFN intermediates) or `--part chain` (layers 0..3 end to end).
pub fn run(device: &str, model: &Path, refs_dir: &Path, layers: &[usize], part: &str) -> Result<()> {
    ensure!(part == "ffn" || part == "chain", "layer-check: unknown part {part}");
    ensure!(layers.iter().all(|&l| l < 4), "this bring-up covers layers 0..3");
    let t0 = std::time::Instant::now();
    let inst = Instance::new()?;
    let g = Gpu::open(&inst, device, 0)?;
    eprintln!("layer-check --part {part} on {}", g.name);
    let w = Weights::load(&g, model)?;
    let pools = Pools::alloc(&g, &w, 64, 1)?;
    let mv = MatVec::new(&g)?;
    let decoder = Decoder::new(&g, &w, &pools, &mv, layers)?;
    let mut refs = Refs::load(refs_dir)?;
    match part {
        "ffn" => check_ffn(&g, &w, &decoder, &mut refs, layers)?,
        _ => check_chain(&g, &w, &decoder, &mut refs, layers)?,
    }
    eprintln!("wall time: {:.1}s", t0.elapsed().as_secs_f64());
    Ok(())
}
