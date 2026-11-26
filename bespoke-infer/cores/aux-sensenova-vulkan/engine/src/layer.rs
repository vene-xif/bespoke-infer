//! End-to-end single-token decode of all 56 executions: plain prelude/coda, mHC loop twice, + head checks.
//! GDN/attention half + dense FFN half (plain) or route → bare sublayer → merge (mHC), recorded into
//! one command buffer per token.
//! `layer-check --part ffn` compares FFN intermediates against the fork's dumps using the dumped `attn_residual`;
//! `--part mhc` does the same for the router and the two wrapped sublayers of loop layers;
//! `--part chain` feeds every execution from our previous output, carrying recurrent state, q8_0 KV and the
//! two mHC streams across positions 0..23, and compares `l_out-N`, `result_norm` and `result_output` (KL).

use crate::attn::AttnHalf;
use crate::ffn::FfnHalf;
use crate::gdn::GdnHalf;
use crate::gpu::{self, Arena, Gpu, Instance, Place, Rec, Slice};
use crate::mhc::{Mhc, MERGED};
use crate::matvec::MatVec;
use crate::head::Head;
use crate::pools::Pools;
use crate::weights::Weights;

use anyhow::{bail, ensure, Result};
use bespoke_sdk_weights::gguf::GgmlType;
use bespoke_sdk_weights::gguf_dequant;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const DIM: usize = 4096;
const PACKED: usize = DIM + 6;
const TOL_FFN: f64 = 5e-3;
const TOL_MHC: f64 = 5e-3;
const TOL_CHAIN: f64 = 1e-2;
const LOGITS: usize = 248320;
/// All device-local, host-visible and coherent (VRAM bandwidth). The old "GTT hand-off is stale" note was a misdiagnosed norm-shader race (LOG L-010).
pub(crate) struct Decoder<'a> {
    g: &'a Gpu,
    w: &'a Weights,
    pools: &'a Pools,
    gdn: GdnHalf<'a>,

    attn: AttnHalf<'a>,
    ffn: FfnHalf<'a>,
    mhc: Mhc<'a>,
    _arena: Arena,
    input: Slice,
    pub(crate) embd: Slice,
    chain_out: Vec<Slice>,
    chain_res: Vec<Slice>,
    chain_mhc: Vec<Slice>,
    chain_attn_packed: Vec<Slice>,
    chain_attn_merged: Vec<Slice>,
    chain_gdn_norm: Vec<Slice>,
    chain_gdn_out: Vec<Slice>,
    /// Two-stream loop state: [a][4096] and [b][4096], carried between executions in device memory.
    stream_a: Slice,
    stream_b: Slice,
    /// Kind-2 (`mhc_leave`) output: mean of both streams at executions 27 and 51.
    leave: Slice,
    mhc_merged: Slice,
    attn_packed: Slice,
    attn_merged_snapshot: Slice,
    ffn_packed: Slice,

}

impl<'a> Decoder<'a> {
    pub(crate) fn new(g: &'a Gpu, w: &'a Weights, pools: &'a Pools, mv: &'a MatVec<'a>, layers: &[usize]) -> Result<Decoder<'a>> {
        let mut arena = Arena::new(Place::Device, 0);
        let input = arena.alloc(g, DIM * 4)?;
        let embd = arena.alloc(g, DIM * 4)?;
        let mut chain_out = vec![];
        let mut chain_res = vec![];
        let mut chain_mhc = vec![];
        let mut chain_attn_packed = vec![];
        let mut chain_attn_merged = vec![];
        let mut chain_gdn_norm = vec![];
        let mut chain_gdn_out = vec![];
        for _ in layers {
            chain_gdn_norm.push(arena.alloc(g, DIM * 4)?);

            chain_gdn_out.push(arena.alloc(g, DIM * 4)?);
            chain_out.push(arena.alloc(g, DIM * 4)?);
            chain_res.push(arena.alloc(g, DIM * 4)?);
            chain_mhc.push(arena.alloc(g, MERGED * 4)?);
            chain_attn_packed.push(arena.alloc(g, PACKED * 4)?);
            chain_attn_merged.push(arena.alloc(g, MERGED * 4)?);
        }
        let stream_a = arena.alloc(g, DIM * 4)?;

        let stream_b = arena.alloc(g, DIM * 4)?;
        let leave = arena.alloc(g, DIM * 4)?;

        let mhc_merged = arena.alloc(g, MERGED * 4)?;
        let attn_packed = arena.alloc(g, PACKED * 4)?;
        let ffn_packed = arena.alloc(g, PACKED * 4)?;
        let attn_merged_snapshot = arena.alloc(g, MERGED * 4)?;
        Ok(Decoder {
            g,
            w,
            pools,
            gdn: GdnHalf::new(g, w, pools, mv)?,

            attn: AttnHalf::new(g, w, pools, mv)?,
            ffn: FfnHalf::new(g, mv)?,
            mhc: Mhc::new(g)?,
            _arena: arena,
            input,
            embd,
            chain_out,
            chain_res,
            chain_mhc,
            chain_attn_packed,
            chain_gdn_norm,
            chain_gdn_out,
            chain_attn_merged,
            stream_a,
            stream_b,
            leave,
            mhc_merged,
            attn_packed,
            ffn_packed,
            attn_merged_snapshot,

        })
    }


    /// Append state/KV zeroing for every execution in `layers` (each has its own slot) to one command buffer.
    pub(crate) fn reset(&self, rec: &mut Rec, layers: &[usize]) -> Result<()> {
        for &layer in layers {
            if self.pools.gdn_slot(layer).is_ok() {
                self.gdn.reset(rec, layer)?;
            } else {
                self.attn.reset_slot(rec, layer)?;
            }
        }
        Ok(())
    }

    /// One plain layer, in order: attention/GDN half then FFN half, all into the caller's command buffer.
    pub(crate) fn decode_layer(&self, rec: &mut Rec, layer: usize, pos: usize, x: u64) -> Result<u64> {
        let residual = if self.pools.gdn_slot(layer).is_ok() {
            self.gdn.record(rec, layer, pos, x, true)?
        } else {
            self.attn.record(rec, layer, pos, x, true)?
        };
        self.ffn.record(rec, self.w, layer, residual, true)
    }

    pub(crate) fn stream(&self, index: usize) -> Slice {
        if index == 0 { self.stream_a } else { self.stream_b }
    }

    /// Hang-probe debug map: scratch arenas of the attention and GDN halves.
    pub(crate) fn print_map(&self) {
        for (name, s) in self.attn.buf().map().into_iter().chain(self.gdn.buf().map()) {
            eprintln!("MAP {name:<17} addr=0x{:016x} bytes={} end=0x{:016x}", s.addr, s.bytes, s.addr + s.bytes as u64);
        }
    }

    /// One mHC loop layer: route → bare sublayer → merge → route → bare sublayer → merge. `reset_input` is
    /// `Some(x)` for kind 1 (both streams start at the incoming hidden state), `None` for kind 4 (carry).
    pub(crate) fn decode_mhc_layer(&self, rec: &mut Rec, layer: usize, pos: usize, reset_input: Option<u64>) -> Result<u64> {
        let g = self.g;
        let (a, b) = match reset_input {
            Some(x) => (x, x),
            None => (self.stream_a.addr, self.stream_b.addr),
        };

        self.mhc.route(rec, self.w, layer, "attn", a, b, &self.attn_packed)?;
        let branch = self.attn_packed.at(0);
        let sub = if self.pools.gdn_slot(layer).is_ok() {
            self.gdn.record(rec, layer, pos, branch, false)?
        } else {
            self.attn.record(rec, layer, pos, branch, false)?
        };
        self.mhc.merge(rec, a, b, sub, &self.attn_packed, &self.mhc_merged)?;
        rec.copy(g, &self.mhc_merged.sub(0, DIM * 4), &self.stream_a, DIM * 4);
        rec.copy(g, &self.mhc_merged.sub(DIM * 4, DIM * 4), &self.stream_b, DIM * 4);
        rec.copy(g, &self.mhc_merged, &self.attn_merged_snapshot, MERGED * 4);

        self.mhc.route(rec, self.w, layer, "ffn", self.stream_a.addr, self.stream_b.addr, &self.ffn_packed)?;
        let branch = self.ffn_packed.at(0);
        let sub = self.ffn.record(rec, self.w, layer, branch, false)?;
        self.mhc.merge(rec, self.stream_a.addr, self.stream_b.addr, sub, &self.ffn_packed, &self.mhc_merged)?;
        rec.copy(g, &self.mhc_merged.sub(0, DIM * 4), &self.stream_a, DIM * 4);
        rec.copy(g, &self.mhc_merged.sub(DIM * 4, DIM * 4), &self.stream_b, DIM * 4);
        if mhc_kind(layer) == 2 {
            self.mhc.leave(rec, self.stream_a.addr, self.stream_b.addr, &self.leave)?;
            Ok(self.leave.addr)
        } else {
            Ok(self.stream_a.addr)
        }
    }

    /// `l_out` for this execution: stream a, or the averaged `mhc_leave` output for kind 2.
    pub(crate) fn l_out(&self, layer: usize) -> Slice {
        if mhc_kind(layer) == 2 { self.leave } else { self.stream(0) }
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

/// Pinned layer kinds from the GGUF array `sensenova_loop.mhc.layer_kinds` (verified from the file and the
/// reference dumps): 0 outside 4..51, 1 at the two loop entries (4 and 28), 2 at the loop exits (27 and 51),
/// 4 elsewhere. `graph-names.md` incorrectly claims there is no kind 2; `l_out-27`/`l_out-51` are the mean
/// of both streams, matching the fork's `mhc_leave`.
fn is_mhc(layer: usize) -> bool {
    (4..=51).contains(&layer)
}

fn mhc_kind(layer: usize) -> u8 {
    if layer == 4 || layer == 28 { 1 } else if layer == 27 || layer == 51 { 2 } else { 4 }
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
    /// `result_output` KL distribution and top-1 agreement, scored like tools/cmp_logits.py.
    kls: Vec<f64>,
    tops: usize,
    logits_bad: usize,
}

impl Report {
    fn new(tol: f64) -> Report {
        Report { worst: BTreeMap::new(), fails: vec![], tol, kls: vec![], tops: 0, logits_bad: 0 }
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

    /// KL(ref || ours) and top-1 agreement for one logit row, same reduction as tools/cmp_logits.py.
    fn cmp_logits(&mut self, ours: &[f32], reference: &[f32], pos: usize) -> Result<()> {
        assert_eq!(ours.len(), reference.len(), "result_output: {} vs {}", ours.len(), reference.len());
        let bad = ours.iter().chain(reference.iter()).any(|v| !v.is_finite());
        if bad {
            self.logits_bad += 1;
            self.fails.push(format!("pos {pos} result_output: non-finite logits"));
            return Ok(());
        }
        let mr = reference.iter().map(|&v| v as f64).fold(f64::NEG_INFINITY, f64::max);
        let mc = ours.iter().map(|&v| v as f64).fold(f64::NEG_INFINITY, f64::max);
        let sr: f64 = reference.iter().map(|&v| ((v as f64) - mr).exp()).sum();
        let sc: f64 = ours.iter().map(|&v| ((v as f64) - mc).exp()).sum();
        let mut kl = 0f64;
        let mut top_ref = 0usize;
        let mut top_ours = 0usize;
        for i in 0..ours.len() {
            let lr = (reference[i] as f64) - mr - sr.ln();
            let lc = (ours[i] as f64) - mc - sc.ln();
            kl += lr.exp() * (lr - lc);
            if reference[i] > reference[top_ref] { top_ref = i; }
            if ours[i] > ours[top_ours] { top_ours = i; }
        }
        let kl = if kl.is_finite() { kl.max(0.0) } else { f64::INFINITY };
        self.kls.push(kl);
        if top_ref == top_ours { self.tops += 1; }
        if !kl.is_finite() {
            self.fails.push(format!("pos {pos} result_output: KL is not finite"));
        }
        Ok(())
    }
    fn finish(&self, part: &str, layers: &[usize], positions: usize) -> Result<()> {
        println!("\nWorst relative L2 over all compared positions / layers (tolerance {}):", self.tol);
        for (name, v) in &self.worst {
            println!("  {name:<28} {v:.3e} {}", if *v <= self.tol { "PASS" } else { "FAIL" });
        }

        if !self.kls.is_empty() {
            let mut sorted = self.kls.clone();
            sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let mean = self.kls.iter().sum::<f64>() / self.kls.len() as f64;
            let p99 = sorted[(sorted.len() * 99) / 100];
            eprintln!(
                "result_output: KL mean {mean:.6} p99 {p99:.6} max {:.6} (pos {}) top1 {:.2}% bad {}",
                sorted[sorted.len() - 1],
                self.kls.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0,
                100.0 * self.tops as f64 / self.kls.len() as f64,
                self.logits_bad
            );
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
            decoder.ffn.record(&mut rec, w, layer, decoder.input.addr, true)?;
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

/// Dump-fed mHC sublayer check. Layer 4 starts from `l_out-3` in both streams (kind 1); layer 5 starts from the
/// two streams of the fork's `mhc_ffn_merged-4` (kind 4). Positions run in order so GDN state carries forward.
fn check_mhc(g: &Gpu, decoder: &Decoder, refs: &mut Refs, layers: &[usize]) -> Result<()> {
    let mut report = Report::new(TOL_MHC);
    for &layer in layers {
        for n in [
            "mhc_attn_packed", "mhc_attn_norm", "mhc_attn_out", "mhc_attn_merged",
            "mhc_ffn_packed", "mhc_ffn_norm", "mhc_ffn_out", "mhc_ffn_merged", "l_out",
            "ffn_gate", "ffn_up", "ffn_swiglu",
        ] {
            refs.need(&format!("{n}-{layer}"))?;
        }
    }
    refs.need("l_out-3")?;
    refs.need("mhc_ffn_merged-4")?;

    let mut rec = Rec::new(g, false)?;
    rec.begin(g, false)?;
    decoder.reset(&mut rec, layers)?;
    run_cb(g, &mut rec)?;

    for &layer in layers {
        for pos in 0..refs.tokens.len() {
            // Kind 1 resets both streams to the incoming hidden state; kind 4 starts from the previous
            // execution's two streams, here taken from the fork's dump rather than our own output.
            let (a, b) = if layer == 4 {
                let s = refs.row("l_out-3", pos);
                (s, s)
            } else {
                let m = refs.row("mhc_ffn_merged-4", pos);
                (&m[..DIM], &m[DIM..])
            };
            decoder.stream(0).write(0, a);
            decoder.stream(1).write(0, b);

            rec.begin(g, false)?;
            decoder.decode_mhc_layer(&mut rec, layer, pos, None)?;
            run_cb(g, &mut rec)?;


            report.cmp(
                &decoder.attn_packed.read::<f32>(0, PACKED),
                refs.row(&format!("mhc_attn_packed-{layer}"), pos), layer, pos, "mhc_attn_packed",
            )?;
            report.cmp(
                &decoder.gdn.buf().norm.read::<f32>(0, DIM),
                refs.row(&format!("mhc_attn_norm-{layer}"), pos), layer, pos, "mhc_attn_norm",
            )?;
            report.cmp(
                &decoder.gdn.buf().lin_out.read::<f32>(0, DIM),
                refs.row(&format!("mhc_attn_out-{layer}"), pos), layer, pos, "mhc_attn_out",
            )?;
            report.cmp(
                &decoder.attn_merged_snapshot.read::<f32>(0, MERGED),
                refs.row(&format!("mhc_attn_merged-{layer}"), pos), layer, pos, "mhc_attn_merged",
            )?;
            report.cmp(
                &decoder.ffn_packed.read::<f32>(0, PACKED),
                refs.row(&format!("mhc_ffn_packed-{layer}"), pos), layer, pos, "mhc_ffn_packed",
            )?;
            let f = decoder.ffn.buf();
            report.cmp(&f.norm.read::<f32>(0, DIM), refs.row(&format!("mhc_ffn_norm-{layer}"), pos), layer, pos, "mhc_ffn_norm")?;
            report.cmp(&f.gate.read::<f32>(0, 12288), refs.row(&format!("ffn_gate-{layer}"), pos), layer, pos, "ffn_gate")?;
            report.cmp(&f.up.read::<f32>(0, 12288), refs.row(&format!("ffn_up-{layer}"), pos), layer, pos, "ffn_up")?;
            report.cmp(&f.swiglu.read::<f32>(0, 12288), refs.row(&format!("ffn_swiglu-{layer}"), pos), layer, pos, "ffn_swiglu")?;
            report.cmp(&f.ffn_out.read::<f32>(0, DIM), refs.row(&format!("mhc_ffn_out-{layer}"), pos), layer, pos, "mhc_ffn_out")?;
            let merged = decoder.mhc_merged.read::<f32>(0, MERGED);
            report.cmp(&merged, refs.row(&format!("mhc_ffn_merged-{layer}"), pos), layer, pos, "mhc_ffn_merged")?;
            report.cmp(&merged[..DIM], refs.row(&format!("l_out-{layer}"), pos), layer, pos, "l_out")?;
        }
    }
    report.finish("mhc", layers, refs.tokens.len())
}
fn check_chain(g: &Gpu, w: &Weights, decoder: &Decoder, mv: &MatVec<'_>, refs: &mut Refs, layers: &[usize]) -> Result<()> {
    ensure!(layers.first() == Some(&0) && layers.windows(2).all(|p| p[1] == p[0] + 1), "chain needs contiguous layers starting at 0");
    let mut report = Report::new(TOL_CHAIN);
    for &layer in layers {
        refs.need(&format!("l_out-{layer}"))?;
        if is_mhc(layer) {
            refs.need(&format!("mhc_ffn_merged-{layer}"))?;
            refs.need(&format!("mhc_attn_packed-{layer}"))?;
            refs.need(&format!("mhc_attn_merged-{layer}"))?;
            refs.need(&format!("mhc_attn_norm-{layer}"))?;
            refs.need(&format!("mhc_attn_out-{layer}"))?;
        } else {
            refs.need(&format!("attn_residual-{layer}"))?;
        }
    }

    let full_head = layers.last() == Some(&55);
    if full_head {
        refs.need("result_norm")?;
        refs.need("result_output")?;
    }
    let head = Head::new(g, mv)?;
    let mut arena = Arena::new(Place::Device, 0);
    let chain_norm = arena.alloc(g, DIM * 4)?;
    let chain_logits = arena.alloc(g, LOGITS * 4)?;
    // One command buffer for the whole token, plain and mHC layers alike.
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

            if is_mhc(layer) {
                // Kind 1 resets both streams to our incoming layer output; kind 4 carries our own streams.
                let reset = if mhc_kind(layer) == 1 { Some(cur) } else { None };
                cur = decoder.decode_mhc_layer(&mut rec, layer, pos, reset)?;
                rec.copy(g, &decoder.mhc_merged, &decoder.chain_mhc[i], MERGED * 4);
                rec.copy(g, &decoder.attn_packed, &decoder.chain_attn_packed[i], PACKED * 4);
                rec.copy(g, &decoder.attn_merged_snapshot, &decoder.chain_attn_merged[i], MERGED * 4);
                rec.copy(g, &decoder.l_out(layer), &decoder.chain_out[i], DIM * 4);
                if decoder.pools.gdn_slot(layer).is_ok() {
                    rec.copy(g, &decoder.gdn.buf().norm, &decoder.chain_gdn_norm[i], DIM * 4);
                    rec.copy(g, &decoder.gdn.buf().lin_out, &decoder.chain_gdn_out[i], DIM * 4);
                }
            } else {
                let res = decoder.residual_slice(layer, pos);
                cur = decoder.decode_layer(&mut rec, layer, pos, cur)?;
                rec.copy(g, &res, &decoder.chain_res[i], DIM * 4);
                rec.copy(g, &decoder.ffn.buf().l_out, &decoder.chain_out[i], DIM * 4);
            }
        }
        if full_head {
            let logits = head.record(&mut rec, w, cur)?;
            rec.copy(g, &head.norm(), &chain_norm, DIM * 4);
            rec.copy(g, &logits, &chain_logits, LOGITS * 4);
        }
        run_cb(g, &mut rec)?;

        for (i, &layer) in layers.iter().enumerate() {
            if is_mhc(layer) {
                let name = format!("mhc_ffn_merged-{layer}");
                report.cmp(&decoder.chain_mhc[i].read::<f32>(0, MERGED), refs.row(&name, pos), layer, pos, &name)?;
                let name = format!("mhc_attn_packed-{layer}");
                report.cmp(&decoder.chain_attn_packed[i].read::<f32>(0, PACKED), refs.row(&name, pos), layer, pos, &name)?;
                let name = format!("mhc_attn_merged-{layer}");
                report.cmp(&decoder.chain_attn_merged[i].read::<f32>(0, MERGED), refs.row(&name, pos), layer, pos, &name)?;
                if decoder.pools.gdn_slot(layer).is_ok() {
                    let name = format!("mhc_attn_norm-{layer}");
                    report.cmp(&decoder.chain_gdn_norm[i].read::<f32>(0, DIM), refs.row(&name, pos), layer, pos, &name)?;
                    let name = format!("mhc_attn_out-{layer}");
                    report.cmp(&decoder.chain_gdn_out[i].read::<f32>(0, DIM), refs.row(&name, pos), layer, pos, &name)?;
                }
            } else {
                let name = format!("attn_residual-{layer}");
                report.cmp(&decoder.chain_res[i].read::<f32>(0, DIM), refs.row(&name, pos), layer, pos, &name)?;
            }
            let name = format!("l_out-{layer}");
            report.cmp(&decoder.chain_out[i].read::<f32>(0, DIM), refs.row(&name, pos), layer, pos, &name)?;
        }

        if full_head {
            report.cmp(&chain_norm.read::<f32>(0, DIM), refs.row("result_norm", pos), 56, pos, "result_norm")?;
            report.cmp_logits(&chain_logits.read::<f32>(0, LOGITS), refs.row("result_output", pos), pos)?;
        }
    }
    report.finish("chain", layers, refs.tokens.len())
}

/// CLI entry: `--part ffn` (dump-fed FFN), `--part mhc` (loop layers 4/5) or `--part chain` (0..55 end to end).
pub fn run(device: &str, model: &Path, refs_dir: &Path, layers: &[usize], part: &str) -> Result<()> {
    ensure!(part == "ffn" || part == "mhc" || part == "chain", "layer-check: unknown part {part}");
    match part {
        "ffn" => ensure!(layers.iter().all(|&l| l < 4), "ffn bring-up covers layers 0..3"),
        "mhc" => ensure!(layers.iter().all(|&l| l == 4 || l == 5), "mhc bring-up covers layers 4 and 5"),
        _ => ensure!(layers.last() <= Some(&55), "chain covers executions 0..55"),
    }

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
        "mhc" => check_mhc(&g, &decoder, &mut refs, layers)?,
        _ => check_chain(&g, &w, &decoder, &mv, &mut refs, layers)?,
    }
    eprintln!("wall time: {:.1}s", t0.elapsed().as_secs_f64());
    Ok(())
}
