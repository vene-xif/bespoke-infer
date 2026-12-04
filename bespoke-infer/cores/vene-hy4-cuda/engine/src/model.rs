//! The Hy4-Flash model on one GPU: weights (dense in VRAM, routed experts in a pinned host store with a VRAM-resident
//! subset), caches, and the forward pass over a window of tokens (bespoke-infer/cores/vene-hy4-cuda/plans/hy4-core.md P1).
//!
//! Token path (a window of T <= W rows at consecutive positions): every GEMV over int8 activations (gguf.cu's gq
//! kernels, Maya's numerics); F32 weights (router, indexer) by an f32 GEMV. The prompt is fed through the same windows
//! (P1: correctness first; the GEMM prompt path is P1.5).

use crate::cpu_tier::{CpuTier, LayerMeta, DONE_WORD};
use crate::dev::{Dev, Pinned, A};
use cudarc::driver::sys;
use std::collections::HashMap;
use crate::engram::EngramReader;
use crate::geo::Geo;
use anyhow::{bail, ensure, Context, Result};
use bespoke_sdk_weights::gguf::{GgmlType, Gguf};
use rayon::prelude::*;
use std::path::PathBuf;

/// The token path's widest window (gq_gemv takes up to 8 rows).
pub const W: usize = 8;

#[derive(Clone, Copy, Debug)]
pub struct Mat {
    pub w: u64,
    pub ty: GgmlType,
    /// inputs (row length) and outputs (rows)
    pub k: usize,
    pub n: usize,
    pub row_bytes: usize,
}

pub(crate) fn suffix(ty: GgmlType) -> Result<&'static str> {
    Ok(match ty {
        GgmlType::Q8_0 => "q8_0",
        GgmlType::IQ3_XXS => "iq3_xxs",
        GgmlType::IQ4_XS => "iq4_xs",
        GgmlType::Q3_K => "q3_k",
        GgmlType::Q4_K => "q4_k",
        GgmlType::Q5_K => "q5_k",
        GgmlType::Q6_K => "q6_k",
        t => bail!("no Hy4 kernels for {t:?}"),
    })
}

/// Expert types served by the generic float kernels (hy_moe_*_f_*; no int8 unit, no prompt-path GEMM, no CPU tier):
/// other publishers' quants for KL comparisons.
/// H-025: next-layer prefetch budget per layer (HY4_PF_NEXT, default 0 = off) and candidates (HY4_PF_TOPM, default 4)
pub fn pf_budget() -> i32 {
    static V: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("HY4_PF_NEXT").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}
/// H-026: HY4_PF_MODE=self — prefetch a layer's own experts from its attention input (default `next`)
pub(crate) fn pf_self() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| pf_budget() > 0 && std::env::var("HY4_PF_MODE").as_deref() == Ok("self"))
}
pub(crate) fn pf_topm() -> i32 {
    static V: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("HY4_PF_TOPM").ok().and_then(|v| v.parse().ok()).unwrap_or(4))
}

/// ns between the GPU's polls of the CPU tier's done word (HY4_WAIT_NS, default 256)
pub(crate) fn wait_ns() -> i32 {
    static V: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("HY4_WAIT_NS").ok().and_then(|v| v.parse().ok()).unwrap_or(256))
}

/// blocks per fetch job (HY4_FETCH_BX, default 32): zero-copy reads need many requests in flight
pub(crate) fn fetch_bx() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("HY4_FETCH_BX").ok().and_then(|v| v.parse().ok()).unwrap_or(32))
}

pub(crate) fn f_path(ty: GgmlType) -> bool {
    matches!(ty, GgmlType::Q3_K | GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K)
}

pub(crate) struct Layer {
    pub(crate) il: usize,
    pub(crate) h: usize,
    pub(crate) swa: bool,
    pub(crate) ix: bool,
    pub(crate) dense: bool,
    pub(crate) base: f32,
    pub(crate) eg: Option<usize>,
    pub(crate) attn_norm: u64,
    pub(crate) ffn_norm: u64,
    pub(crate) post_attn: u64,
    pub(crate) post_ffn: u64,
    pub(crate) q_a_norm: u64,
    pub(crate) kv_a_norm: u64,
    pub(crate) sinks: u64,
    pub(crate) q_a: Mat,
    pub(crate) q_b: Mat,
    pub(crate) kv_a: Mat,
    pub(crate) k_b: Mat,
    pub(crate) v_b: Mat,
    pub(crate) wo: Mat,
    pub(crate) gate: Mat,
    pub(crate) hca: [u64; 3],
    pub(crate) hcf: [u64; 3],
    // indexer
    pub(crate) ix_q_b: Option<Mat>,
    pub(crate) ix_k: Option<Mat>,
    pub(crate) ix_val: Option<Mat>,
    pub(crate) ix_gate: Option<Mat>,
    pub(crate) ix_proj: Option<Mat>,
    pub(crate) ix_k_norm: u64,
    pub(crate) ix_ape: u64,
    pub(crate) ix_pnorm: u64,
    // Engram
    pub(crate) eg_kv: Option<Mat>,
    /// f16 copies of the F32 router / indexer weights for the prompt path's GEMMs (ix_proj pre-scaled by its alpha)
    pub(crate) w16: std::collections::HashMap<&'static str, u64>,
    pub(crate) eg_kv_b: u64,
    pub(crate) eg_gate: u64,
    pub(crate) eg_lookup: u64,
    pub(crate) eg_gamma: u64,
    pub(crate) eg_hcs: u64,
    // FFN
    pub(crate) ffn_gate: Option<Mat>,
    pub(crate) ffn_up: Option<Mat>,
    pub(crate) ffn_down: Option<Mat>,
    pub(crate) router: Option<Mat>,
    pub(crate) router_b: u64,
    pub(crate) rdown: Option<Mat>,
    pub(crate) rup: Option<Mat>,
    pub(crate) sh_gate: Option<Mat>,
    pub(crate) sh_up: Option<Mat>,
    pub(crate) sh_down: Option<Mat>,
    // routed experts: blob = [gate rows | up rows (gate_bytes on) | down rows (down_off on)]
    pub(crate) tg: GgmlType,
    pub(crate) td: GgmlType,
    pub(crate) g_row: usize,
    pub(crate) d_row: usize,
    pub(crate) gate_bytes: usize,
    pub(crate) down_off: usize,
    pub(crate) blob: usize,
    pub(crate) host_off: usize,
    pub(crate) slot: u64,
    pub(crate) vram: u64,
    /// cache slots: n_res in all, the first n_own at vram, the rest lent from the prompt arena at lend (H-013)
    pub(crate) n_res: usize,
    pub(crate) n_own: usize,
    /// slots the adaptive cache may use now (n_res, or without the KV tail's while the sequence reaches it)
    pub(crate) n_act: usize,
    /// slots lent from the prompt arena (after the own ones), then from the KV tail
    pub(crate) n_arena: usize,
    /// every slot's address (device table, H-019) and its host copy
    pub(crate) saddr: u64,
    pub(crate) saddr_h: Vec<u64>,
    pub(crate) lend: u64,
    // the adaptive cache: owner[slot], score[expert], stamp[slot]
    pub(crate) owner: u64,
    pub(crate) score: u64,
    pub(crate) stamp: u64,
    // caches
    pub(crate) kv: u64,
    pub(crate) ring: usize,
    pub(crate) ivg: u64,
    pub(crate) pooled: u64,
}

/// Activation scratch (device addresses).
pub(crate) struct Scratch {
    pub(crate) x: u64,
    pub(crate) post: u64,
    pub(crate) part: u64,
    pub(crate) xa: u64,
    pub(crate) qa: u64,
    pub(crate) qr: u64,
    pub(crate) q: u64,
    pub(crate) qcat: u64,
    pub(crate) kvr: u64,
    pub(crate) o: u64,
    pub(crate) ob: u64,
    pub(crate) g: u64,
    pub(crate) y: u64,
    pub(crate) y2: u64,
    pub(crate) xf: u64,
    pub(crate) gu: u64,
    pub(crate) hd: u64,
    pub(crate) rl: u64,
    pub(crate) ids: u64,
    pub(crate) rw: u64,
    pub(crate) lat: u64,
    pub(crate) latout: u64,
    pub(crate) hbuf: u64,
    pub(crate) yd: u64,
    pub(crate) xq: u64,
    pub(crate) xd: u64,
    pub(crate) ue: u64,
    pub(crate) uq: u64,
    pub(crate) un: u64,
    pub(crate) addr: u64,
    pub(crate) nu: u64,
    pub(crate) rec_u: u64,
    pub(crate) ws: u64,
    pub(crate) pos: u64,
    pub(crate) lo: u64,
    pub(crate) nk: u64,
    pub(crate) keys: u64,
    pub(crate) knk: u64,
    pub(crate) iq: u64,
    pub(crate) ik: u64,
    pub(crate) ivt: u64,
    pub(crate) wt: u64,
    pub(crate) score: u64,
    pub(crate) eg_rows: u64,
    pub(crate) eg_valid: u64,
    pub(crate) eg_r: u64,
    pub(crate) eg_kvo: u64,
    pub(crate) hcur: u64,
    pub(crate) logits: u64,
}

pub struct Options {
    pub gguf: Vec<PathBuf>,
    pub max_ctx: usize,
    /// a routing profile (u32 [layers][experts]): the most routed experts are kept in VRAM
    pub profile: Option<PathBuf>,
    /// VRAM to leave free after loading (bytes)
    pub reserve: usize,
    /// cap on resident experts per layer (None: as many as fit)
    pub max_res: Option<usize>,
    /// count every layer's routings (save_profile writes them)
    pub count_routes: bool,
}

pub struct Model {
    pub dev: Dev,
    pub g: Geo,
    pub(crate) layers: Vec<Layer>,
    pub(crate) s: Scratch,
    pub(crate) tok_embd: Vec<u8>,
    pub(crate) tok_row: usize,
    pub(crate) out: Mat,
    pub(crate) out_norm: u64,
    pub(crate) out_hc: [u64; 3],
    pub(crate) store: Pinned,
    pub(crate) engram: EngramReader,
    pub(crate) eg_host: Pinned,
    pub max_ctx: usize,
    pub(crate) ix_ring: usize,
    pub(crate) swa_ring: usize,
    pub(crate) npool_ld: usize,
    pub(crate) kv_rb: usize,
    /// the sequence so far (Engram's n-grams look back two tokens)
    pub tokens: Vec<u32>,
    pub stats: Stats,
    /// routing counts [layer][expert] on the device (Some: counting)
    pub(crate) counts: Option<u64>,
    /// pinned input staging: embeddings [W][hc][E] f32, positions / window starts / key counts [3][W] i32, Engram
    /// validity [W] f32
    pub(crate) inp: Pinned,
    pub(crate) graphs: HashMap<(usize, usize), sys::CUgraphExec>,
    /// replay each (rows, wanted) window as a CUDA graph (HY4_GRAPHS=0: eager launches)
    pub use_graphs: bool,
    /// HY4_TRACE=path: every window's routing (i32 [layers][t][16] per window, appended) for cache simulations
    pub(crate) trace: Option<(u64, std::fs::File)>,
    /// the adaptive expert cache (HY4_ADAPT=0: the static resident set, misses read in place)
    pub(crate) adapt: bool,
    pub(crate) decay: f32,
    pub(crate) win: u64,
    pub(crate) stage: u64,
    pub(crate) n_stage: usize,
    pub(crate) jobs: u64,
    pub(crate) njobs: u64,
    /// the CPU expert tier (HY4_CPU=0: off): PCIe takes floor(misses · pcie_milli / 1000), the CPU the rest (cap)
    pub(crate) cpu: Option<CpuTier>,
    pub(crate) pcie_milli: i32,
    pub(crate) cpu_cap: i32,
    pub(crate) cpu_n: u64,
    /// hy_plan2 counters (u32): picks, uniques, missed uniques, missed picks, CPU uniques, skipped picks
    pub(crate) pst: u64,
    /// HY4_SKIP_W (experimental, lossy, KL-gated): missed experts whose routing weight in the window is below this are
    /// dropped (no fetch, no CPU work); 0 = off
    pub(crate) skip_w: f32,
    /// the prompt path's buffers live in one region (arena, bytes); between prompts its room holds lent expert slots
    /// (HY4_LEND, default on): `lent` while they may be occupied
    /// Engram table rows: 0 FP8 E4M3, 1 IQ4_NL
    pub(crate) eg_fmt: i32,
    pub(crate) arena: u64,
    pub(crate) arena_bytes: usize,
    pub(crate) lent: bool,
    /// the prompt path's buffers (HY4_PF=0: prompts through the token windows)
    pub(crate) pf: Option<crate::prompt::PfBuf>,
    /// prompts of at least this many tokens take the prompt path (HY4_PF_MIN)
    pub(crate) pf_min: usize,
    /// the DFly2 drafter (load_dfly)
    pub dfly: Option<crate::dfly::Dfly>,
    /// H-019: KV-tail lending — positions from kv_from on of the sparse layers' latent caches hold expert slots while
    /// the sequence stays below it (kv_lent); 0 = off
    pub(crate) kv_from: usize,
    pub(crate) kv_lent: bool,
    /// H-020: fetches by copy engine (HY4_DMA=1)
    pub(crate) dma: Option<crate::dma::DmaTier>,
    /// H-025: next-layer prefetch: the next layer's router logits [n_expert], jobs per layer [64]
    pub(crate) pf_logits: u64,
    pub(crate) pf_n: u64,
}

impl Layer {
    /// VRAM address of cache slot s (own slots, then the lent ones)
    pub(crate) fn slot_addr(&self, s: usize) -> u64 {
        self.saddr_h[s]
    }
}

#[derive(Default, Debug, Clone)]
pub struct Stats {
    pub experts_res: usize,
    pub experts_all: usize,
    pub vram_free_mb: usize,
}

fn mat(dev: &Dev, gg: &Gguf, name: &str, k: usize, n: usize) -> Result<Mat> {
    let t = gg.info(name)?;
    ensure!(t.dims[0] == k && t.dims.iter().skip(1).product::<usize>() == n, "{name}: dims {:?}, want {k} x {n}", t.dims);
    let b = gg.bytes(name)?;
    let w = dev.alloc(b.len())?;
    dev.htod(w, b)?;
    Ok(Mat { w, ty: t.ty, k, n, row_bytes: t.row_bytes() })
}
/// The head; a 16-bit one re-quantized to Q8_0 on load unless HY4_HEAD_Q8=0 (half the bytes read every token and in
/// VRAM; ggml's quantize_row_q8_0_ref rounding)
fn head_mat(dev: &Dev, gg: &Gguf, k: usize, n: usize) -> Result<Mat> {
    let t = gg.info("output.weight")?;
    if !matches!(t.ty, GgmlType::F16 | GgmlType::BF16) || std::env::var("HY4_HEAD_Q8").as_deref() == Ok("0") || k % 32 != 0 {
        return mat(dev, gg, "output.weight", k, n);
    }
    ensure!(t.dims[0] == k && t.dims[1] == n, "output.weight dims {:?}", t.dims);
    let b = gg.bytes("output.weight")?;
    let rb = k / 32 * 34;
    let mut q = vec![0u8; n * rb];
    let bf = t.ty == GgmlType::BF16;
    q.par_chunks_mut(rb).enumerate().for_each(|(r, out)| {
        let src = &b[r * k * 2..(r + 1) * k * 2];
        let x: Vec<f32> = src
            .chunks_exact(2)
            .map(|c| {
                let u = u16::from_le_bytes([c[0], c[1]]);
                if bf { f32::from_bits((u as u32) << 16) } else { half::f16::from_bits(u).to_f32() }
            })
            .collect();
        for (bi, blk) in x.chunks_exact(32).enumerate() {
            let amax = blk.iter().fold(0f32, |a, v| a.max(v.abs()));
            let d = amax / 127.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            let o = &mut out[bi * 34..bi * 34 + 34];
            o[..2].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
            for j in 0..32 {
                o[2 + j] = (blk[j] * id).round() as i8 as u8;
            }
        }
    });
    let w = dev.alloc(q.len())?;
    dev.htod(w, &q)?;
    eprintln!("hy4: {:?} head re-quantized to Q8_0", t.ty);
    Ok(Mat { w, ty: GgmlType::Q8_0, k, n, row_bytes: rb })
}
fn f32v(dev: &Dev, gg: &Gguf, name: &str, n: usize) -> Result<u64> {
    let t = gg.info(name)?;
    ensure!(t.ty == GgmlType::F32 && t.elements() == n, "{name}: {:?} {:?}, want F32 x {n}", t.ty, t.dims);
    let b = gg.bytes(name)?;
    let p = dev.alloc(b.len())?;
    dev.htod(p, b)?;
    Ok(p)
}

fn al256(b: usize) -> usize {
    b.div_ceil(256) * 256
}

impl Model {
    pub fn load(o: &Options) -> Result<Model> {
        let t0 = std::time::Instant::now();
        // H-024: keep this thread (GPU launches, each window's host work) and everything it spawns (CUDA's threads,
        // rayon) off the CPU tier's pinned CPUs — sharing one with a spinning tier participant made a whole process
        // ~20 % slower (43 vs 35.8 ms per token), depending on where the scheduler first put the main thread
        if std::env::var("HY4_CPU").as_deref() != Ok("0") && bespoke_cpu::cpu_list_env("BESPOKE_CPU_PIN").is_empty() {
            let threads: usize = std::env::var("HY4_CPU_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(5);
            let tier = bespoke_cpu::distinct_core_cpus(threads);
            let n = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
            let dma_c = if std::env::var("HY4_DMA").as_deref() == Ok("1") && crate::dma::dma_own_thread() { crate::dma::dma_cpu() } else { None };
            let rest: Vec<usize> = (0..n).filter(|c| !tier.contains(c) && Some(*c) != dma_c).collect();
            if !tier.is_empty() && !rest.is_empty() && bespoke_cpu::pin_current_thread_set(&rest) {
                eprintln!("hy4: main thread on CPUs {rest:?} (the CPU tier pins {tier:?})");
            }
        }
        let gg = Gguf::open(&o.gguf)?;
        let mut g = Geo::from_gguf(&gg)?;
        let dev = Dev::new(0)?;
        let e = g.n_embd;
        let hc = g.hc;
        // the Engram table (shard 2): its file and offset
        let tab = gg.info("per_layer_token_embd.weight")?.clone();
        ensure!(tab.dims[0] == g.engram.dim, "Engram table rows of {} (want {})", tab.dims[0], g.engram.dim);
        g.engram.rows = tab.dims[1] as u64;
        // rows: FP8 E4M3 (Maya's packer) or IQ4_NL (llama.cpp quants), decoded on the GPU (hy_engram_rows fmt)
        let (eg_fmt, eg_rb) = match tab.ty {
            GgmlType::IQ4_NL => (1, tab.row_bytes()),
            GgmlType::Other(_) => (0, g.engram.dim),
            t => bail!("Engram table type {t:?}"),
        };
        let engram = EngramReader::open(&gg.paths[tab.shard], tab.offset as u64, g.engram.dim, eg_rb)?;
        // the token embedding stays on the host (a row per token)
        let te = gg.info("token_embd.weight")?;
        ensure!(te.ty == GgmlType::Q8_0, "token_embd: {:?}", te.ty);
        let tok_row = te.row_bytes();
        let tok_embd = gg.bytes("token_embd.weight")?.to_vec();
        let out = head_mat(&dev, &gg, e, g.n_vocab)?;
        let out_norm = f32v(&dev, &gg, "output_norm.weight", e)?;
        let out_hc = [
            f32v(&dev, &gg, "output_hc_fn.weight", hc * hc * e)?,
            f32v(&dev, &gg, "output_hc_base.weight", hc)?,
            f32v(&dev, &gg, "output_hc_scale.weight", 1)?,
        ];
        let max_ctx = o.max_ctx;
        let kv_rb = g.kv_q8_bytes();
        let ix_ring = 16384usize;
        let swa_ring = 16384usize;
        let npool_ld = max_ctx / g.ix_kpool + 1;
        // pinned expert store: every routed expert's blob, layer after layer
        let mut layers = Vec::with_capacity(g.n_layer);
        let mut host_total = 0usize;
        for il in 0..g.n_layer {
            let p = format!("blk.{il}.");
            let h = g.heads[il];
            let swa = g.swa[il];
            let ix = !swa && g.indexer[il];
            ensure!(swa || ix, "layer {il}: full attention without an indexer");
            let dense = il < g.n_dense_lead;
            let (km, vm, nope) = (g.k_mla, g.v_mla, g.nope());
            let m = |n: &str, k, nn| mat(&dev, &gg, &format!("{p}{n}"), k, nn);
            let fv = |n: &str, nn| f32v(&dev, &gg, &format!("{p}{n}"), nn);
            let eg = g.engram.module_of(il);
            let mut l = Layer {
                il,
                h,
                swa,
                ix,
                dense,
                base: if swa { g.rope_base_swa } else { g.rope_base },
                eg,
                attn_norm: fv("attn_norm.weight", e)?,
                ffn_norm: fv("ffn_norm.weight", e)?,
                post_attn: fv("post_attention_norm.weight", e)?,
                post_ffn: fv("post_ffw_norm.weight", e)?,
                q_a_norm: fv("attn_q_a_norm.weight", g.q_lora)?,
                kv_a_norm: fv("attn_kv_a_norm.weight", g.kv_lora)?,
                sinks: fv("attn_sinks.weight", h)?,
                q_a: m("attn_q_a.weight", e, g.q_lora)?,
                q_b: m("attn_q_b.weight", g.q_lora, h * km)?,
                kv_a: m("attn_kv_a_mqa.weight", e, g.kv_row())?,
                k_b: m("attn_k_b.weight", nope, g.kv_lora * h)?,
                v_b: m("attn_v_b.weight", g.kv_lora, vm * h)?,
                wo: m("attn_output.weight", h * vm, e)?,
                gate: m("attn_gate.weight", e, h * vm)?,
                hca: [fv("hc_attn_fn.weight", 2 * hc * hc * e)?, fv("hc_attn_base.weight", 2 * hc)?, fv("hc_attn_scale.weight", 2)?],
                hcf: [fv("hc_ffn_fn.weight", 2 * hc * hc * e)?, fv("hc_ffn_base.weight", 2 * hc)?, fv("hc_ffn_scale.weight", 2)?],
                ix_q_b: None,
                ix_k: None,
                ix_val: None,
                ix_gate: None,
                ix_proj: None,
                ix_k_norm: 0,
                ix_ape: 0,
                ix_pnorm: 0,
                eg_kv: None,
                w16: std::collections::HashMap::new(),
                eg_kv_b: 0,
                eg_gate: 0,
                eg_lookup: 0,
                eg_gamma: 0,
                eg_hcs: 0,
                ffn_gate: None,
                ffn_up: None,
                ffn_down: None,
                router: None,
                router_b: 0,
                rdown: None,
                rup: None,
                sh_gate: None,
                sh_up: None,
                sh_down: None,
                tg: GgmlType::F32,
                td: GgmlType::F32,
                g_row: 0,
                d_row: 0,
                gate_bytes: 0,
                down_off: 0,
                blob: 0,
                host_off: 0,
                slot: 0,
                vram: 0,
                n_res: 0,
                n_own: 0,
                n_act: 0,
                n_arena: 0,
                saddr: 0,
                saddr_h: vec![],
                lend: 0,
                owner: 0,
                score: 0,
                stamp: 0,
                kv: 0,
                ring: 0,
                ivg: 0,
                pooled: 0,
            };
            if ix {
                let (d, ih) = (g.ix_dim, g.ix_heads);
                l.ix_q_b = Some(m("indexer.attn_q_b.weight", g.q_lora, ih * d)?);
                l.ix_k = Some(m("indexer.attn_k.weight", e, d)?);
                l.ix_val = Some(m("indexer_compressor_value.weight", d, d)?);
                l.ix_gate = Some(m("indexer_compressor_gate.weight", d, d)?);
                l.ix_proj = Some(m("indexer.proj.weight", e, ih)?);
                l.ix_k_norm = fv("indexer.k_norm.weight", d)?;
                l.ix_ape = fv("indexer_compressor_ape.weight", d * g.ix_kpool)?;
                l.ix_pnorm = fv("indexer_compressor_norm.weight", d)?;
            }
            if eg.is_some() {
                let cols = g.engram.cols() * g.engram.dim;
                l.eg_kv = Some(m("engram_kv.weight", cols, e * (hc + 1))?);
                l.eg_kv_b = fv("engram_kv_b.weight", e * (hc + 1))?;
                l.eg_gate = fv("engram_gate.weight", e * hc)?;
                l.eg_lookup = fv("engram_lookup_norm.weight", cols)?;
                l.eg_gamma = fv("engram_pre_gamma.weight", e)?;
                l.eg_hcs = fv("engram_hc_scale.weight", e * hc)?;
            }
            if dense {
                l.ffn_gate = Some(m("ffn_gate.weight", e, g.n_ff)?);
                l.ffn_up = Some(m("ffn_up.weight", e, g.n_ff)?);
                l.ffn_down = Some(m("ffn_down.weight", g.n_ff, e)?);
            } else {
                let (lat, ff) = (g.n_lat, g.n_ff_exp);
                l.router = Some(m("ffn_gate_inp.weight", e, g.n_expert)?);
                l.router_b = fv("exp_probs_b.bias", g.n_expert)?;
                l.rdown = Some(m("ffn_routed_down.weight", e, lat)?);
                l.rup = Some(m("ffn_routed_up.weight", lat, e)?);
                l.sh_gate = Some(m("ffn_gate_shexp.weight", e, ff)?);
                l.sh_up = Some(m("ffn_up_shexp.weight", e, ff)?);
                l.sh_down = Some(m("ffn_down_shexp.weight", ff, e)?);
                let tg = gg.info(&format!("{p}ffn_gate_exps.weight"))?;
                let tu = gg.info(&format!("{p}ffn_up_exps.weight"))?;
                let td = gg.info(&format!("{p}ffn_down_exps.weight"))?;
                ensure!(tg.ty == tu.ty, "layer {il}: gate {:?} / up {:?}", tg.ty, tu.ty);
                ensure!(tg.dims == vec![lat, ff, g.n_expert] && td.dims == vec![ff, lat, g.n_expert], "layer {il}: expert dims");
                suffix(tg.ty)?;
                suffix(td.ty)?;
                l.tg = tg.ty;
                l.td = td.ty;
                l.g_row = tg.row_bytes();
                l.d_row = td.row_bytes();
                l.gate_bytes = al256(l.g_row * ff);
                l.down_off = 2 * l.gate_bytes;
                l.blob = al256(l.down_off + l.d_row * lat);
                l.host_off = host_total;
                host_total += l.blob * g.n_expert;
            }
            // caches
            if swa {
                l.ring = swa_ring;
                l.kv = dev.alloc_zeroed(swa_ring * kv_rb)?;
            } else {
                l.ring = 0;
                l.kv = dev.alloc_zeroed(max_ctx * kv_rb)?;
                l.ivg = dev.alloc_zeroed(ix_ring * 2 * g.ix_dim * 2)?;
                l.pooled = dev.alloc_zeroed((max_ctx / g.ix_kpool + 1) * g.ix_dim * 2)?;
            }
            layers.push(l);
        }
        eprintln!("hy4: dense weights and caches loaded in {:.1} s; expert store {:.1} GB", t0.elapsed().as_secs_f64(), host_total as f64 / 1e9);
        // the expert store: page-locked, zero-copy readable by the kernels
        let store = Pinned::new(host_total).context("pinned expert store")?;
        {
            let t1 = std::time::Instant::now();
            let base = store.ptr as usize;
            let jobs: Vec<(usize, usize, usize)> =
                layers.iter().filter(|l| !l.dense).flat_map(|l| (0..g.n_expert).map(move |x| (l.il, x, 0))).collect();
            let lay: Vec<(usize, usize, usize, usize, usize)> = layers.iter().map(|l| (l.host_off, l.blob, l.gate_bytes, l.down_off, l.il)).collect();
            jobs.par_iter().try_for_each(|&(il, x, _)| -> Result<()> {
                let (off, blob, gb, doff, _) = lay[il];
                let dst = (base + off + x * blob) as *mut u8;
                let p = format!("blk.{il}.");
                let gs = gg.expert_bytes(&format!("{p}ffn_gate_exps.weight"), x)?;
                let us = gg.expert_bytes(&format!("{p}ffn_up_exps.weight"), x)?;
                let ds = gg.expert_bytes(&format!("{p}ffn_down_exps.weight"), x)?;
                unsafe {
                    std::ptr::copy_nonoverlapping(gs.as_ptr(), dst, gs.len());
                    std::ptr::copy_nonoverlapping(us.as_ptr(), dst.add(gb), us.len());
                    std::ptr::copy_nonoverlapping(ds.as_ptr(), dst.add(doff), ds.len());
                }
                Ok(())
            })?;
            eprintln!("hy4: expert store filled in {:.1} s", t1.elapsed().as_secs_f64());
        }
        // scratch
        let s = Self::scratch(&dev, &g, max_ctx, npool_ld)?;
        let cols = g.engram.cols() * g.engram.dim;
        let eg_host = Pinned::new(g.engram.layers.len() * W * cols + W * 4)?;
        let mut m = Model {
            dev,
            g,
            layers,
            s,
            tok_embd,
            tok_row,
            out,
            out_norm,
            out_hc,
            store,
            engram,
            eg_host,
            max_ctx,
            ix_ring,
            swa_ring,
            npool_ld,
            kv_rb,
            tokens: vec![],
            stats: Stats::default(),
            counts: None,
            inp: Pinned::new(W * hc * e * 4 + 16 * W * 4)?,
            graphs: HashMap::new(),
            use_graphs: std::env::var("HY4_GRAPHS").as_deref() != Ok("0") && std::env::var("HY4_DUMP_X").is_err(),
            trace: None,
            adapt: std::env::var("HY4_ADAPT").as_deref() != Ok("0"),
            decay: std::env::var("HY4_DECAY").ok().and_then(|v| v.parse().ok()).unwrap_or(0.95),
            win: 0,
            stage: 0,
            n_stage: 0,
            jobs: 0,
            njobs: 0,
            cpu: None,
            pcie_milli: std::env::var("HY4_PCIE_FRAC").ok().and_then(|v| v.parse::<f64>().ok()).map(|f| (f * 1000.0) as i32).unwrap_or(400),
            cpu_cap: std::env::var("HY4_CPU_CAP").ok().and_then(|v| v.parse().ok()).unwrap_or(8),
            cpu_n: 0,
            pst: 0,
            skip_w: std::env::var("HY4_SKIP_W").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0),
            arena: 0,
            eg_fmt,
            arena_bytes: 0,
            lent: false,
            pf: None,
            pf_min: std::env::var("HY4_PF_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(64),
            dfly: None,
            kv_from: 0,
            kv_lent: false,
            dma: None,
            pf_logits: 0,
            pf_n: 0,
        };
        if let Ok(p) = std::env::var("HY4_TRACE") {
            m.trace = Some((m.dev.alloc_zeroed(m.g.n_layer * W * m.g.n_used * 4)?, std::fs::OpenOptions::new().create(true).append(true).open(p)?));
        }
        if o.count_routes {
            m.counts = Some(m.dev.alloc_zeroed(m.g.n_layer * m.g.n_expert * 4)?);
        }
        if m.adapt {
            let maxblob = m.layers.iter().map(|l| l.blob).max().unwrap_or(0);
            m.n_stage = std::env::var("HY4_STAGE").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
            m.stage = m.dev.alloc(m.n_stage * maxblob)?;
            m.jobs = m.dev.alloc_zeroed(2 * W * m.g.n_used * 8)?;
            m.njobs = m.dev.alloc_zeroed(64)?;
            m.win = m.dev.alloc_zeroed(64)?;
        }
        // the prompt-path GEMMs and the CPU tier take the Maya-M expert types only (others: the float token path)
        let f_experts = m.layers.iter().any(|l| !l.dense && (f_path(l.tg) || f_path(l.td)));
        if f_experts {
            eprintln!("hy4: expert types without the fast paths: prompts through the token windows, no CPU tier");
        }
        let pf_on = !f_experts && std::env::var("HY4_PF").as_deref() != Ok("0");
        let pf_c: usize = std::env::var("HY4_PF_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(4096);
        let maxblob = m.layers.iter().map(|l| l.blob).max().unwrap_or(0);
        let mut pf_scratch = None;
        if pf_on {
            // the staging ring (HY4_PF_RING expert slots, default 448)
            let ring_slots: usize = std::env::var("HY4_PF_RING").ok().and_then(|v| v.parse().ok()).unwrap_or(448);
            let groups = (ring_slots / crate::prompt::RING_G).max(2);
            // one region: measure (dry run), allocate, carve, clear
            m.dev.bump_begin(0);
            let dry = crate::prompt::PfBuf::new(&m.dev, &m, pf_c, groups, maxblob);
            let bytes = m.dev.bump_end();
            drop(dry?);
            m.arena = m.dev.alloc(bytes)?;
            m.arena_bytes = bytes;
            m.dev.bump_begin(m.arena);
            let p = crate::prompt::PfBuf::new(&m.dev, &m, pf_c, groups, maxblob);
            m.dev.bump_end();
            pf_scratch = Some(p?);
            m.dev.memset(m.arena, 0, bytes)?;
        }
        m.place_experts(o, 0)?;
        if let Some(p) = pf_scratch {
            for name in ["gg_hg7_256", "gg_hg7_128", "gg_moe_hg8_iq3_xxs", "gg_moe_hg8_iq4_xs"] {
                m.dev.set_smem(name, if name.contains("hg8") { 101_376 } else if name.ends_with("256") { 98_304 } else { 49_152 })?;
            }
            m.pf = Some(p);
            if std::env::var("HY4_PF_W16").is_ok() {
                m.make_w16()?;
            }
        }
        // idle tier threads doze instead of spinning (H-023); windows keep them awake
        if std::env::var("HY4_DOZE").as_deref() != Ok("0") {
            bespoke_cpu::doze_enable();
        }
        if m.adapt && std::env::var("HY4_DMA").as_deref() == Ok("1") {
            let blob: Vec<usize> = m.layers.iter().map(|l| l.blob).collect();
            let flag = m.dev.alloc_zeroed(64)?;
            let pf_flag = m.dev.alloc_zeroed(64 * 4)?;
            m.dma = Some(crate::dma::DmaTier::new(m.dev.ctx.clone(), blob, m.store.ptr as usize, m.store.dev, flag, pf_flag)?);
            m.pf_logits = m.dev.alloc_zeroed(m.g.n_expert * 4)?;
            m.pf_n = m.dev.alloc_zeroed(64 * 4)?;
            eprintln!("hy4: DMA fetch tier on");
        }
        if m.adapt && !f_experts && std::env::var("HY4_CPU").as_deref() != Ok("0") {
            let lim = m.g.limit[1];
            ensure!(m.g.limit.iter().skip(m.g.n_dense_lead).take(m.g.n_layer - m.g.n_dense_lead).all(|&v| v == lim), "per-layer SwiGLU clamps differ");
            bespoke_cpu::gguf::set_swiglu_limit(lim);
            // 1536 x 1536 experts: smaller down chunks, larger gate / up chunks (cpu_gguf_bench BENCH_HY4: 111 -> 102 µs)
            bespoke_cpu::gguf::set_pipe_chunks(8, 96);
            let id = |t: GgmlType| -> u32 {
                match t {
                    GgmlType::IQ3_XXS => 18,
                    GgmlType::IQ4_XS => 23,
                    _ => 0,
                }
            };
            let metas: Vec<Option<LayerMeta>> = m
                .layers
                .iter()
                .map(|l| {
                    (!l.dense).then(|| LayerMeta {
                        base: m.store.ptr as usize + l.host_off,
                        blob: l.blob,
                        ty_gu: id(l.tg),
                        ty_dn: id(l.td),
                        gu_rb: l.g_row,
                        dn_rb: l.d_row,
                        gate_bytes: l.gate_bytes,
                    })
                })
                .collect();
            let threads = std::env::var("HY4_CPU_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(5);
            let dcfg = if crate::dma::dma_own_thread() { None } else { m.dma.as_ref().map(|d| d.cfg.clone()) };
            m.cpu = Some(CpuTier::start(metas, m.g.n_lat, m.g.n_used, threads, dcfg)?);
            m.dev.bind()?;
            m.cpu_n = m.dev.alloc_zeroed(64)?;
        }
        if m.cpu.is_none() || crate::dma::dma_own_thread() {
            if let Some(d) = m.dma.as_mut() {
                d.spawn()?;
                m.dev.bind()?;
            }
        }
        m.pst = m.dev.alloc_zeroed(64)?;
        eprintln!("hy4: loaded in {:.1} s ({} of {} routed experts in VRAM, {} MB free)", t0.elapsed().as_secs_f64(), m.stats.experts_res, m.stats.experts_all, m.stats.vram_free_mb);
        Ok(m)
    }

    fn scratch(dev: &Dev, g: &Geo, max_ctx: usize, npool_ld: usize) -> Result<Scratch> {
        let (e, hc, w) = (g.n_embd, g.hc, W);
        let hmax = *g.heads.iter().max().unwrap();
        let hv = hmax * g.v_mla;
        let nq = w * g.n_used;
        let maxk = g.ix_top_k + g.ix_kpool;
        let kc = 32usize;
        let nchunk = maxk.div_ceil(kc);
        let f = |n: usize| dev.alloc_zeroed(n * 4);
        let xq_ints = (w * hv.max(g.n_ff)).max(hmax * w * g.kv_lora).max(nq * g.n_ff_exp) / 4 + 64;
        let _ = max_ctx;
        Ok(Scratch {
            x: f(w * hc * e)?,
            post: f(w * hc)?,
            part: f(w * 24 * 17)?,
            xa: f(w * e)?,
            qa: f(w * g.q_lora)?,
            qr: f(w * g.q_lora)?,
            q: f(w * hmax * g.k_mla)?,
            qcat: f(w * hmax * g.kv_row())?,
            kvr: f(w * g.kv_row())?,
            o: f(w * hmax * g.kv_lora)?,
            ob: f(w * hv)?,
            g: f(w * hv)?,
            y: f(w * e)?,
            y2: f(w * e)?,
            xf: f(w * e)?,
            gu: f(2 * w * g.n_ff)?,
            hd: f(w * g.n_ff)?,
            rl: f(w * g.n_expert)?,
            ids: f(nq)?,
            rw: f(nq)?,
            lat: f(w * g.n_lat)?,
            latout: f(w * g.n_lat)?,
            hbuf: f(nq * g.n_ff_exp)?,
            yd: f(nq * g.n_lat)?,
            xq: f(xq_ints)?,
            xd: f(xq_ints / 8 + 64)?,
            ue: f(nq)?,
            uq: f(nq * 8)?,
            un: f(nq)?,
            addr: dev.alloc_zeroed(nq * 8)?,
            nu: f(4)?,
            rec_u: {
                let p = dev.alloc(nq * 4)?;
                dev.memset(p, 0xff, nq * 4)?;
                p
            },
            ws: f(w * hmax * nchunk * 514)?,
            pos: f(w)?,
            lo: f(w)?,
            nk: f(w)?,
            keys: f(w * maxk)?,
            knk: f(w)?,
            iq: f(w * g.ix_heads * g.ix_dim)?,
            ik: f(w * g.ix_dim)?,
            ivt: f(w * 2 * g.ix_dim)?,
            wt: f(w * g.ix_heads)?,
            score: f(w * npool_ld)?,
            eg_rows: dev.alloc_zeroed(g.engram.layers.len() * w * g.engram.cols() * g.engram.dim)?,
            eg_valid: f(w)?,
            eg_r: f(w * g.engram.cols() * g.engram.dim)?,
            eg_kvo: f(w * (hc + 1) * e)?,
            hcur: f(w * e)?,
            logits: f(w * g.n_vocab)?,
        })
    }

    /// Choose and upload the VRAM-resident experts: the most routed by the profile (else the lowest ids), as many per
    /// layer as fit in the free VRAM less the reserve, split evenly over the MoE layers.
    /// stage_blob > 0: the prompt path's two staging halves (each the non-resident experts of a layer at stage_blob bytes)
    /// come out of the same budget.
    fn place_experts(&mut self, o: &Options, stage_blob: usize) -> Result<()> {
        let g = &self.g;
        let prof: Option<Vec<u32>> = match &o.profile {
            Some(p) => {
                let b = std::fs::read(p).with_context(|| format!("{}", p.display()))?;
                Some(b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
            }
            None => None,
        };
        let (free, _) = self.dev.mem_info()?;
        let budget = free.saturating_sub(o.reserve).saturating_sub(64 << 20);
        let moe: Vec<usize> = (0..g.n_layer).filter(|&i| !self.layers[i].dense).collect();
        let per_set: usize = moe.iter().map(|&i| self.layers[i].blob).sum();
        let mut n = if stage_blob > 0 {
            // budget = n per_set + 2 (n_exp - n) stage_blob
            let fixed = 2 * g.n_expert * stage_blob;
            (budget.saturating_sub(fixed) / per_set.saturating_sub(2 * stage_blob).max(1)).min(g.n_expert)
        } else {
            (budget / per_set).min(g.n_expert)
        };
        if let Some(c) = o.max_res {
            n = n.min(c);
        }
        let ne = g.n_expert;
        // lent slots: as many per layer as the prompt arena holds
        let lend_on = self.adapt && self.arena_bytes > 0 && std::env::var("HY4_LEND").as_deref() != Ok("0");
        let n_lend = if lend_on { (self.arena_bytes / per_set).min(ne - n) } else { 0 };
        let mut lend_at = self.arena;
        // KV-tail slots (HY4_KV_LEND_FROM, default 65,536; 0 = off): each sparse layer's latent rows from that position on
        let kv_from: usize = std::env::var("HY4_KV_LEND_FROM").ok().and_then(|v| v.parse().ok()).unwrap_or(65536);
        let blob0 = moe.first().map(|&i| self.layers[i].blob).unwrap_or(1);
        let mut kv_slots: Vec<u64> = vec![];
        if self.adapt && kv_from > 0 && kv_from + 1024 < self.max_ctx && moe.iter().all(|&i| self.layers[i].blob == blob0) {
            for l in self.layers.iter().filter(|l| !l.swa) {
                let a0 = (l.kv + (kv_from * self.kv_rb) as u64).div_ceil(256) * 256;
                let end = l.kv + (self.max_ctx * self.kv_rb) as u64;
                let mut a = a0;
                while a + blob0 as u64 <= end {
                    kv_slots.push(a);
                    a += blob0 as u64;
                }
            }
        }
        let n_kv = (kv_slots.len() / moe.len().max(1)).min(ne - n - n_lend);
        self.kv_from = if n_kv > 0 { kv_from } else { 0 };
        for &il in &moe {
            let mut order: Vec<usize> = (0..ne).collect();
            if let Some(pc) = &prof {
                if pc.len() >= (il + 1) * ne {
                    let c = &pc[il * ne..(il + 1) * ne];
                    order.sort_by(|&a, &b| c[b].cmp(&c[a]).then(a.cmp(&b)));
                }
            }
            let nt = n + n_lend + n_kv;
            // own slots: the top n (by id); lent slots: the next n_lend (arena), then n_kv (KV tail)
            let mut res: Vec<usize> = order[..n].to_vec();
            res.sort();
            let mut lent: Vec<usize> = order[n..nt].to_vec();
            lent.sort();
            res.extend(lent);
            let mut slot = vec![-1i32; ne];
            for (s, &x) in res.iter().enumerate() {
                slot[x] = s as i32;
            }
            let l = &mut self.layers[il];
            l.n_res = nt;
            l.n_act = nt;
            l.n_own = n;
            l.n_arena = n_lend;
            l.lend = lend_at;
            l.vram = self.dev.alloc(n.max(1) * l.blob)?;
            let mut sa: Vec<u64> = (0..n).map(|s| l.vram + (s * l.blob) as u64).collect();
            sa.extend((0..n_lend).map(|k| lend_at + (k * l.blob) as u64));
            let kvi = moe.iter().position(|&x| x == il).unwrap();
            sa.extend((0..n_kv).map(|k| kv_slots[kvi * n_kv + k]));
            l.saddr = self.dev.alloc(nt.max(1) * 8)?;
            self.dev.htod(l.saddr, &sa)?;
            l.saddr_h = sa;
            lend_at += (n_lend * l.blob) as u64;
            l.slot = self.dev.alloc(ne * 4)?;
            self.dev.htod(l.slot, &slot)?;
            // the adaptive cache's state: owners, scores warm-started from the profile (a total of 50 per layer), stamps
            let owner: Vec<i32> = res.iter().map(|&x| x as i32).collect();
            l.owner = self.dev.alloc(nt.max(1) * 4)?;
            self.dev.htod(l.owner, &owner)?;
            let mut sc = vec![0f32; ne];
            if let Some(pc) = &prof {
                if pc.len() >= (il + 1) * ne {
                    let c = &pc[il * ne..(il + 1) * ne];
                    let tot: f64 = c.iter().map(|&v| v as f64).sum::<f64>().max(1.0);
                    for x in 0..ne {
                        sc[x] = (c[x] as f64 / tot * 50.0) as f32;
                    }
                }
            }
            l.score = self.dev.alloc(ne * 4)?;
            self.dev.htod(l.score, &sc)?;
            l.stamp = self.dev.alloc_zeroed(nt.max(1) * 4)?;
            for (s, &x) in res.iter().enumerate() {
                let src = unsafe { self.store.ptr.add(l.host_off + x * l.blob) };
                self.dev.htod_pinned(l.slot_addr(s), src, l.blob)?;
            }
        }
        self.dev.sync()?;
        self.lent = n_lend > 0;
        self.kv_lent = n_kv > 0;
        if n_kv > 0 {
            eprintln!("hy4: KV-tail lending: {} slots per MoE layer from position {kv_from} on", n_kv);
        }
        self.stats.experts_res = (n + n_lend + n_kv) * moe.len();
        self.stats.experts_all = ne * moe.len();
        self.stats.vram_free_mb = self.dev.mem_info()?.0 >> 20;
        Ok(())
    }

    /// Empty the lent slots (their room is the prompt arena) and clear the arena for the prompt path. The adaptive cache
    /// refills them from its misses afterwards.
    pub(crate) fn evict_lent(&mut self) -> Result<()> {
        if !self.lent {
            return Ok(());
        }
        let ne = self.g.n_expert;
        self.dev.sync()?;
        for l in self.layers.iter().filter(|l| !l.dense && l.n_arena > 0) {
            let mut owner: Vec<i32> = self.dev.dtoh(l.owner, l.n_res)?;
            let mut slot: Vec<i32> = self.dev.dtoh(l.slot, ne)?;
            for s in l.n_own..l.n_own + l.n_arena {
                if owner[s] >= 0 {
                    slot[owner[s] as usize] = -1;
                    owner[s] = -1;
                }
            }
            self.dev.htod(l.owner, &owner)?;
            self.dev.htod(l.slot, &slot)?;
        }
        self.dev.memset(self.arena, 0, self.arena_bytes)?;
        self.lent = false;
        Ok(())
    }

    /// H-019: before running positions up to `p_end`: give the KV tail back once the sequence nears it (its slots
    /// emptied and left out of the cache), or lend it again after the sequence went back below it. Graphs carry the
    /// active slot count: they are rebuilt.
    pub(crate) fn kv_lend_check(&mut self, p_end: usize) -> Result<()> {
        if self.kv_from == 0 {
            return Ok(());
        }
        let ne = self.g.n_expert;
        if self.kv_lent && p_end + 2 * W >= self.kv_from {
            self.dev.sync()?;
            for l in self.layers.iter_mut().filter(|l| !l.dense && l.n_res > l.n_own + l.n_arena) {
                let mut owner: Vec<i32> = self.dev.dtoh(l.owner, l.n_res)?;
                let mut slot: Vec<i32> = self.dev.dtoh(l.slot, ne)?;
                for s in l.n_own + l.n_arena..l.n_res {
                    if owner[s] >= 0 {
                        slot[owner[s] as usize] = -1;
                        owner[s] = -1;
                    }
                }
                self.dev.htod(l.owner, &owner)?;
                self.dev.htod(l.slot, &slot)?;
                l.n_act = l.n_own + l.n_arena;
            }
            self.kv_lent = false;
            self.drop_graphs();
            eprintln!("hy4: KV tail returned (sequence reaches {p_end})");
        } else if !self.kv_lent && p_end + 4096 < self.kv_from {
            for l in self.layers.iter_mut().filter(|l| !l.dense) {
                l.n_act = l.n_res;
            }
            self.kv_lent = true;
            self.drop_graphs();
        }
        Ok(())
    }
    fn drop_graphs(&mut self) {
        for (_, x) in self.graphs.drain() {
            unsafe { sys::cuGraphExecDestroy(x) };
        }
    }

    /// Load the DFly2 drafter (tools/hy4/dfly_gguf.py). Before the first window (graphs capture its copies).
    pub fn load_dfly(&mut self, path: &std::path::Path) -> Result<()> {
        ensure!(self.graphs.is_empty(), "load the drafter before the first window");
        self.dfly = Some(crate::dfly::Dfly::load(self, path)?);
        Ok(())
    }

    /// Roll the sequence back to its first `n` tokens when the ring caches (SWA latent rows, indexer rows) still hold
    /// the window before position n; false: they do not (the caller resets).
    pub fn rollback(&mut self, n: usize) -> bool {
        let len = self.tokens.len();
        if n > len {
            return false;
        }
        let ring = self.swa_ring.min(self.ix_ring);
        if len - n + self.g.n_swa + 8 >= ring {
            return false;
        }
        self.tokens.truncate(n);
        true
    }

    /// The routing counts so far (u32 [layers][experts], little-endian) to `path`, added to the file's if it exists.
    pub fn save_profile(&self, path: &std::path::Path) -> Result<()> {
        let Some(c) = self.counts else { bail!("routes were not counted (Options::count_routes)") };
        let mut v: Vec<u32> = self.dev.dtoh(c, self.g.n_layer * self.g.n_expert)?;
        if let Ok(b) = std::fs::read(path) {
            if b.len() == v.len() * 4 {
                for (x, c) in v.iter_mut().zip(b.chunks_exact(4)) {
                    *x += u32::from_le_bytes(c.try_into().unwrap());
                }
            }
        }
        let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(path, b)?;
        Ok(())
    }

    // ------------------------------------------------------------------------------------------ launch helpers
    pub(crate) fn mm(&self, m: &Mat, x: u64, ldx: usize, t: usize, y: u64, ldy: usize, alpha: f32) -> Result<()> {
        match m.ty {
            GgmlType::F32 => self.mm_f32(m, x, ldx, t, y, ldy, alpha),
            GgmlType::BF16 | GgmlType::F16 => {
                ensure!(m.n >= 128 && m.k % 128 == 0 && ldx % 4 == 0, "16-bit GEMV shape {} x {}", m.k, m.n);
                self.dev.launch(
                    if m.ty == GgmlType::F16 { "hy_gemv_f16" } else { "hy_gemv_bf16" },
                    ((m.n as u32).div_ceil(8), (t as u32).div_ceil(8), 1),
                    256,
                    0,
                    &[A::P(m.w), A::L(m.k as i64), A::I(m.k as i32), A::I(m.n as i32), A::P(x), A::L(ldx as i64), A::I(t as i32), A::P(y), A::L(ldy as i64), A::F(alpha)],
                )
            }
            ty => {
                let d = &self.dev;
                ensure!(t <= 8, "a GEMV of {t} rows (8 at most)");
                ensure!(alpha == 1.0, "alpha on a quantized GEMV");
                self.quant(x, ldx, t, m.k)?;
                let l = if m.k >= 2048 { 16u32 } else { 8 };
                d.launch(
                    &format!("gq_gemv_{}", suffix(ty)?),
                    ((m.n as u32).div_ceil(256 / l), 1, 1),
                    256,
                    0,
                    &[A::P(m.w), A::L(m.row_bytes as i64), A::I(m.k as i32), A::I(m.n as i32), A::P(self.s.xq), A::P(self.s.xd), A::P(y), A::L(ldy as i64), A::I(t as i32)],
                )
            }
        }
    }
    /// F32 weights: y = alpha W x over t rows (8 per block row, any t)
    pub(crate) fn mm_f32(&self, m: &Mat, x: u64, ldx: usize, t: usize, y: u64, ldy: usize, alpha: f32) -> Result<()> {
        let d = &self.dev;
        match m.ty {
            GgmlType::F32 => {
                if m.n >= 128 && m.k % 128 == 0 && ldx % 4 == 0 {
                    d.launch(
                        "hy_gemv_f32",
                        ((m.n as u32).div_ceil(8), (t as u32).div_ceil(8), 1),
                        256,
                        0,
                        &[A::P(m.w), A::L(m.k as i64), A::I(m.k as i32), A::I(m.n as i32), A::P(x), A::L(ldx as i64), A::I(t as i32), A::P(y), A::L(ldy as i64), A::F(alpha)],
                    )
                } else {
                    d.launch(
                        "hy_gemv_rows_f32",
                        (m.n as u32, t as u32, 1),
                        256,
                        0,
                        &[A::P(m.w), A::L(m.k as i64), A::I(m.k as i32), A::P(x), A::L(ldx as i64), A::P(y), A::L(ldy as i64), A::F(alpha)],
                    )
                }
            }
            ty => bail!("mm_f32 on {ty:?}"),
        }
    }
    /// int8 rows of x (t rows of k, ldx apart) into xq / xd
    fn quant(&self, x: u64, ldx: usize, t: usize, k: usize) -> Result<()> {
        let blocks = (t * k / 32) as u32;
        if ldx == k {
            self.dev.launch("gq_quant", (blocks.div_ceil(8), 1, 1), 256, 0, &[A::P(x), A::I(k as i32), A::I(t as i32), A::P(self.s.xq), A::P(self.s.xd)])
        } else {
            self.dev.launch(
                "hy_quant_heads",
                (blocks.div_ceil(8), 1, 1),
                256,
                0,
                &[A::P(x), A::L(ldx as i64), A::L(0), A::I(t as i32), A::I(1), A::I(k as i32), A::P(self.s.xq), A::P(self.s.xd)],
            )
        }
    }
    /// per-head GEMV of a 3D Q8_0 weight [h][n][k]: x row (h, t) at t ldt + h ldh; y[t ldyt + h ldyh + n]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mm_heads(&self, m: &Mat, h: usize, n: usize, x: u64, ldt: usize, ldh: usize, t: usize, y: u64, ldyt: usize, ldyh: usize) -> Result<()> {
        ensure!(m.ty == GgmlType::Q8_0, "per-head weights in {:?}", m.ty);
        let k = m.k;
        let blocks = (t * h * k / 32) as u32;
        self.dev.launch(
            "hy_quant_heads",
            (blocks.div_ceil(8), 1, 1),
            256,
            0,
            &[A::P(x), A::L(ldt as i64), A::L(ldh as i64), A::I(t as i32), A::I(h as i32), A::I(k as i32), A::P(self.s.xq), A::P(self.s.xd)],
        )?;
        self.dev.launch(
            "hy_heads_q8",
            ((n as u32).div_ceil(32), h as u32, 1),
            256,
            0,
            &[A::P(m.w), A::L(m.row_bytes as i64), A::I(k as i32), A::I(n as i32), A::P(self.s.xq), A::P(self.s.xd), A::I(t as i32), A::P(y), A::L(ldyt as i64), A::L(ldyh as i64)],
        )
    }
    pub(crate) fn rmsnorm(&self, x: u64, ldx: usize, rows: usize, n: usize, w: u64, eps: f32, y: u64, ldy: usize) -> Result<()> {
        self.dev.launch("hy_rmsnorm", (rows as u32, 1, 1), 256, 0, &[A::P(x), A::L(ldx as i64), A::I(n as i32), A::P(w), A::F(eps), A::P(y), A::L(ldy as i64)])
    }
    fn hc_pre(&self, t: usize, hcw: &[u64; 3], norm: u64, cur: u64) -> Result<()> {
        let (e, hc, g) = (self.g.n_embd, self.g.hc, &self.g);
        self.dev.launch("hy_hc_part", (24, t as u32, 1), 256, 0, &[A::P(self.s.x), A::I((hc * e) as i32), A::I((2 * hc) as i32), A::P(hcw[0]), A::P(self.s.part)])?;
        self.dev.launch(
            "hy_hc_fin",
            (t as u32, 1, 1),
            512,
            0,
            &[A::P(self.s.x), A::I(hc as i32), A::I(e as i32), A::I(0), A::P(self.s.part), A::P(hcw[2]), A::P(hcw[1]), A::F(g.eps), A::F(g.hc_eps), A::F(g.hc_mag), A::P(cur), A::P(self.s.post), A::P(norm), A::F(g.eps)],
        )
    }
    fn hc_post(&self, t: usize, w: u64) -> Result<()> {
        let (e, hc) = (self.g.n_embd, self.g.hc);
        self.dev.launch("hy_hc_post_norm", (12, t as u32, 1), 256, 0, &[A::P(self.s.x), A::I(hc as i32), A::I(e as i32), A::P(self.s.y), A::P(self.s.post), A::P(w), A::F(self.g.eps)])
    }
    pub(crate) fn ew(&self, name: &str, n: usize, args: &[A]) -> Result<()> {
        self.dev.launch(name, ((n as u32).div_ceil(256), 1, 1), 256, 0, args)
    }

    // ------------------------------------------------------------------------------------------ forward
    /// Run `ids` at positions `p0 ..` (the caches hold every position before p0) and return the logits of the last
    /// `want` rows (want <= ids.len()). Windows of W rows.
    pub fn forward(&mut self, ids: &[u32], p0: usize, want: usize) -> Result<Vec<f32>> {
        ensure!(p0 + ids.len() <= self.max_ctx, "context {} past the maximum {}", p0 + ids.len(), self.max_ctx);
        ensure!(p0 <= self.tokens.len(), "position {p0} past the sequence ({})", self.tokens.len());
        self.kv_lend_check(p0 + ids.len())?;
        self.tokens.truncate(p0);
        self.tokens.extend_from_slice(ids);
        let mut out = Vec::with_capacity(want * self.g.n_vocab);
        let n = ids.len();
        if self.pf.is_some() && n >= self.pf_min && want <= 1 {
            if let Some(df) = self.dfly.as_mut() {
                df.src = None;
            }
            return self.prompt(ids, p0, want);
        }
        let mut i = 0;
        while i < n {
            let t = (n - i).min(W);
            // the rows of this window among the wanted ones
            let first_want = n - want;
            let w0 = first_want.max(i);
            let wn = (i + t).saturating_sub(w0);
            self.window(p0 + i, t, wn)?;
            if wn > 0 {
                let v: Vec<f32> = self.dev.dtoh(self.s.logits + ((t - wn) * self.g.n_vocab * 4) as u64, wn * self.g.n_vocab)?;
                out.extend_from_slice(&v);
            }
            i += t;
        }
        Ok(out)
    }

    /// The window of t tokens at positions p0 .. p0 + t - 1 (self.tokens holds them); logits of its last `want` rows into
    /// s.logits rows t - want ..
    fn window(&mut self, p0: usize, t: usize, want: usize) -> Result<()> {
        // the CPU / DMA tier spins while windows come; it parks a second after the last (H-023)
        bespoke_cpu::keep_awake(1000);
        let g = self.g.clone();
        let (e, hc) = (g.n_embd, g.hc);
        self.dev.bind()?;
        // inputs into the pinned staging buffer: embeddings (every stream), positions, Engram rows and validity
        let inp = self.inp.ptr;
        {
            let xs = unsafe { std::slice::from_raw_parts_mut(inp as *mut f32, W * hc * e) };
            for r in 0..t {
                let id = self.tokens[p0 + r] as usize;
                ensure!(id < g.n_vocab, "token {id} outside the vocabulary");
                let row = &self.tok_embd[id * self.tok_row..(id + 1) * self.tok_row];
                let x0 = r * hc * e;
                for b in 0..e / 32 {
                    let blk = &row[b * 34..b * 34 + 34];
                    let dd = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                    for j in 0..32 {
                        xs[x0 + b * 32 + j] = dd * blk[2 + j] as i8 as f32;
                    }
                }
                for st in 1..hc {
                    xs.copy_within(x0..x0 + e, x0 + st * e);
                }
            }
        }
        let ib = W * hc * e * 4;
        {
            let pi = unsafe { std::slice::from_raw_parts_mut(inp.add(ib) as *mut i32, 4 * W) };
            for r in 0..t {
                let p = (p0 + r) as i32;
                let lo = (p - g.n_swa as i32 + 1).max(0);
                pi[r] = p;
                pi[W + r] = lo;
                pi[2 * W + r] = p - lo + 1;
            }
        }
        let cols = g.engram.cols();
        let dim = g.engram.dim;
        let nmod = g.engram.layers.len();
        {
            let mut reqs: Vec<(usize, u64)> = Vec::with_capacity(nmod * t * cols);
            let valid = unsafe { std::slice::from_raw_parts_mut(inp.add(ib + 12 * W) as *mut f32, W) };
            let mut rows = vec![0u64; cols];
            for m in 0..nmod {
                for r in 0..t {
                    let ok = g.engram.rows_of(m, &self.tokens, p0 + r, &mut rows);
                    if m == 0 {
                        valid[r] = if ok { 1.0 } else { 0.0 };
                    }
                    for (c, &row) in rows.iter().enumerate() {
                        reqs.push((((m * W + r) * cols + c) * dim, row));
                    }
                }
            }
            let host = self.eg_host.slice_mut();
            self.engram.read_rows(&reqs, host)?;
        }
        let d = &self.dev;
        d.htod_pinned(self.s.x, inp, t * hc * e * 4)?;
        d.htod_pinned(self.s.pos, unsafe { inp.add(ib) }, 3 * W * 4)?;
        d.dtod(self.s.lo, self.s.pos + (W * 4) as u64, W * 4)?;
        d.dtod(self.s.nk, self.s.pos + (2 * W * 4) as u64, W * 4)?;
        d.htod_pinned(self.s.eg_valid, unsafe { inp.add(ib + 12 * W) }, W * 4)?;
        for m in 0..nmod {
            d.htod_pinned(self.s.eg_rows + (m * W * cols * dim) as u64, unsafe { self.eg_host.ptr.add(m * W * cols * dim) }, t * cols * dim)?;
        }
        if self.use_graphs {
            let key = (t, want);
            let exec = match self.graphs.get(&key) {
                Some(&x) => x,
                None => {
                    let x = self.capture(t, want)?;
                    self.graphs.insert(key, x);
                    x
                }
            };
            let r = unsafe { sys::cuGraphLaunch(exec, self.dev.cu_stream()) };
            ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuGraphLaunch: {r:?}");
        } else {
            self.body(t, want)?;
        }
        if let Some(df) = self.dfly.as_mut() {
            df.src = if want > 0 { Some((p0, t)) } else { None };
        }
        self.dev.sync()?;
        if let Some((tr, f)) = &mut self.trace {
            use std::io::Write;
            let nu = self.g.n_used;
            let v: Vec<i32> = self.dev.dtoh(*tr, self.g.n_layer * W * nu)?;
            let mut b = Vec::with_capacity(self.g.n_layer * t * nu * 4 + 8);
            b.extend_from_slice(&(t as i32).to_le_bytes());
            b.extend_from_slice(&(p0 as i32).to_le_bytes());
            for l in 0..self.g.n_layer {
                for x in &v[l * W * nu..l * W * nu + t * nu] {
                    b.extend_from_slice(&x.to_le_bytes());
                }
            }
            f.write_all(&b)?;
        }
        Ok(())
    }

    fn capture(&self, t: usize, want: usize) -> Result<sys::CUgraphExec> {
        let st = self.dev.cu_stream();
        let r = unsafe { sys::cuStreamBeginCapture_v2(st, sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuStreamBeginCapture: {r:?}");
        let res = self.body(t, want);
        let mut graph: sys::CUgraph = std::ptr::null_mut();
        let r = unsafe { sys::cuStreamEndCapture(st, &mut graph) };
        res?;
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuStreamEndCapture: {r:?}");
        let mut exec: sys::CUgraphExec = std::ptr::null_mut();
        let r = unsafe { sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0) };
        ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuGraphInstantiate: {r:?}");
        unsafe { sys::cuGraphDestroy(graph) };
        Ok(exec)
    }

    /// The layers and the head for a window of t rows whose inputs are in the device buffers (capturable: no host work).
    fn body(&self, t: usize, want: usize) -> Result<()> {
        let g = &self.g;
        let (e, hc) = (g.n_embd, g.hc);
        let d = &self.dev;
        if self.adapt {
            d.launch("hy_tick", (1, 1, 1), 1, 0, &[A::P(self.win)])?;
        }
        for il in 0..g.n_layer {
            if let Some(m) = self.layers[il].eg {
                self.engram_layer(il, m, t)?;
            }
            self.attention(il, t)?;
            self.dump_x("tok", il, "a", self.s.x, t)?;
            self.ffn(il, t)?;
            self.dump_x("tok", il, "f", self.s.x, t)?;
        }
        if want > 0 {
            self.head(t, want)?;
        }
        Ok(())
    }

    /// HY4_DUMP_RT=dir (debug, eager only: HY4_GRAPHS=0): a layer's input of `name` (f32 [t][E]) or routed ids (i32 [t][16])
    /// appended to dir/{name}_{layer}.bin — routing-prediction studies (docs/research/moe-speculation-papers.md group 2)
    pub(crate) fn dump_rt(&self, name: &str, il: usize, p: u64, n: usize) -> Result<()> {
        let Ok(dir) = std::env::var("HY4_DUMP_RT") else { return Ok(()) };
        use std::io::Write;
        let v: Vec<u32> = self.dev.dtoh(p, n)?;
        let b: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
        std::fs::OpenOptions::new().create(true).append(true).open(format!("{dir}/{name}_{il}.bin"))?.write_all(&b)?;
        Ok(())
    }

    /// HY4_DUMP_X=dir (debug, eager only): the streams after each layer half, appended to dir/{path}_{layer}_{a|f}.bin
    pub(crate) fn dump_x(&self, path: &str, il: usize, half: &str, x: u64, t: usize) -> Result<()> {
        let Ok(dir) = std::env::var("HY4_DUMP_X") else { return Ok(()) };
        use std::io::Write;
        let v: Vec<f32> = self.dev.dtoh(x, t * self.g.hc * self.g.n_embd)?;
        let b: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
        std::fs::OpenOptions::new().create(true).append(true).open(format!("{dir}/{path}_{il}_{half}.bin"))?.write_all(&b)?;
        Ok(())
    }

    /// The head over the window's rows in s.x: the last `want` rows' logits into s.logits rows t - want ..
    pub(crate) fn head(&self, t: usize, want: usize) -> Result<()> {
        let g = &self.g;
        let (e, hc) = (g.n_embd, g.hc);
        let d = &self.dev;
        {
            let s = &self.s;
            d.launch("hy_hc_part", (24, t as u32, 1), 256, 0, &[A::P(s.x), A::I((hc * e) as i32), A::I(hc as i32), A::P(self.out_hc[0]), A::P(s.part)])?;
            d.launch(
                "hy_hc_fin",
                (t as u32, 1, 1),
                512,
                0,
                &[A::P(s.x), A::I(hc as i32), A::I(e as i32), A::I(1), A::P(s.part), A::P(self.out_hc[2]), A::P(self.out_hc[1]), A::F(g.eps), A::F(g.hc_eps), A::F(1.0), A::P(s.hcur), A::P(0), A::P(0), A::F(0.0)],
            )?;
            self.rmsnorm(s.hcur, e, t, e, self.out_norm, g.eps, s.hcur, e)?;
            self.dfly_keep_hidden(t)?;
            let r0 = t - want;
            let out = self.out;
            self.mm(&out, s.hcur + (r0 * e * 4) as u64, e, want, s.logits + (r0 * g.n_vocab * 4) as u64, g.n_vocab, 1.0)?;
        }
        Ok(())
    }

    pub(crate) fn engram_layer(&self, il: usize, m: usize, t: usize) -> Result<()> {
        let (g, s, l) = (&self.g, &self.s, &self.layers[il]);
        let (cols, dim, e, hc) = (g.engram.cols(), g.engram.dim, g.n_embd, g.hc);
        let eps = 1.1920929e-07f32;
        self.dev.launch(
            "hy_engram_rows",
            (cols as u32, t as u32, 1),
            dim.div_ceil(32) as u32 * 32,
            0,
            &[A::P(s.eg_rows + (m * W * cols * dim) as u64), A::P(s.eg_valid), A::I(cols as i32), A::I(dim as i32), A::P(l.eg_lookup), A::F(eps), A::P(s.eg_r), A::I(self.eg_fmt)],
        )?;
        let kv = l.eg_kv.unwrap();
        self.mm(&kv, s.eg_r, cols * dim, t, s.eg_kvo, (hc + 1) * e, 1.0)?;
        self.dev.launch(
            "hy_engram_mix",
            (t as u32, 1, 1),
            512,
            0,
            &[A::P(s.x), A::P(s.eg_kvo), A::P(l.eg_kv_b), A::I(hc as i32), A::I(e as i32), A::P(l.eg_gate), A::P(l.eg_gamma), A::P(l.eg_hcs), A::P(s.eg_valid), A::F(crate::geo::engram_eps_v()), A::F(crate::geo::engram_eps_qk())],
        )
    }

    pub(crate) fn attention(&self, il: usize, t: usize) -> Result<()> {
        let (g, s, l, d) = (&self.g, &self.s, &self.layers[il], &self.dev);
        let (e, h, km, kl, r, kr, vm) = (g.n_embd, l.h, g.k_mla, g.kv_lora, g.rope, g.kv_row(), g.v_mla);
        let nope = g.nope();
        self.hc_pre(t, &l.hca, l.attn_norm, s.xa)?;
        self.dump_rt("xa", il, s.xa, t * e)?;
        // H-026 (HY4_PF_MODE=self): this layer's likely experts from its attention input, copied during attention
        if pf_self() && t == 1 && !l.dense {
            self.pf_plan(il, s.xa)?;
        }
        self.mm(&l.q_a, s.xa, e, t, s.qa, g.q_lora, 1.0)?;
        self.mm(&l.kv_a, s.xa, e, t, s.kvr, kr, 1.0)?;
        self.mm(&l.gate, s.xa, e, t, s.g, h * vm, 1.0)?;
        if l.ix {
            self.mm(l.ix_k.as_ref().unwrap(), s.xa, e, t, s.ik, g.ix_dim, 1.0)?;
        }
        self.rmsnorm(s.qa, g.q_lora, t, g.q_lora, l.q_a_norm, g.eps, s.qr, g.q_lora)?;
        self.mm(&l.q_b, s.qr, g.q_lora, t, s.q, h * km, 1.0)?;
        d.launch(
            "hy_kv_store_q8",
            (t as u32, 1, 1),
            256,
            0,
            &[A::P(s.kvr), A::I(kl as i32), A::I(r as i32), A::P(l.kv_a_norm), A::F(g.eps), A::P(s.pos), A::F(l.base), A::P(l.kv), A::I(l.ring as i32), A::I(self.kv_rb as i32)],
        )?;
        // q_pe roped in place; q_nope into the latent space per head (k_b); both side by side in qcat [t][h][576]
        d.launch(
            "hy_rope",
            (((h * r / 2) as u32).div_ceil(256), t as u32, 1),
            256,
            0,
            &[A::P(s.q), A::I(h as i32), A::L(km as i64), A::L((h * km) as i64), A::I(nope as i32), A::I(r as i32), A::P(s.pos), A::F(l.base)],
        )?;
        self.mm_heads(&l.k_b, h, kl, s.q, h * km, km, t, s.qcat, h * kr, kr)?;
        self.ew("hy_copy_cols", t * h * r, &[A::P(s.q + (nope * 4) as u64), A::L(km as i64), A::P(s.qcat + (kl * 4) as u64), A::L(kr as i64), A::I(r as i32), A::L((t * h * r) as i64)])?;
        let scale = 1.0 / (km as f32).sqrt();
        let maxk = g.ix_top_k + g.ix_kpool;
        let kc = 32usize;
        if l.ix {
            let (dd, ih, kp) = (g.ix_dim, g.ix_heads, g.ix_kpool);
            self.mm(l.ix_q_b.as_ref().unwrap(), s.qr, g.q_lora, t, s.iq, ih * dd, 1.0)?;
            d.launch(
                "hy_rope",
                (((ih * r / 2) as u32).div_ceil(256), t as u32, 1),
                256,
                0,
                &[A::P(s.iq), A::I(ih as i32), A::L(dd as i64), A::L((ih * dd) as i64), A::I((dd - r) as i32), A::I(r as i32), A::P(s.pos), A::F(l.base)],
            )?;
            self.rmsnorm(s.ik, dd, t, dd, l.ix_k_norm, g.eps, s.ik, dd)?;
            self.mm(l.ix_val.as_ref().unwrap(), s.ik, dd, t, s.ivt, 2 * dd, 1.0)?;
            self.mm(l.ix_gate.as_ref().unwrap(), s.ik, dd, t, s.ivt + (dd * 4) as u64, 2 * dd, 1.0)?;
            d.launch("hy_store_rows_h", (1, t as u32, 1), 256, 0, &[A::P(s.ivt), A::I((2 * dd) as i32), A::P(l.ivg), A::I(self.ix_ring as i32), A::P(s.pos)])?;
            d.launch(
                "hy_ix_pool",
                (t as u32, 1, 1),
                dd as u32,
                0,
                &[A::P(l.ivg), A::I(self.ix_ring as i32), A::P(s.pos), A::I(kp as i32), A::I(dd as i32), A::P(l.ix_ape), A::P(l.ix_pnorm), A::F(g.eps), A::I(r as i32), A::F(l.base), A::P(l.pooled)],
            )?;
            self.mm(l.ix_proj.as_ref().unwrap(), s.xa, e, t, s.wt, ih, 1.0 / ((dd * ih) as f32).sqrt())?;
            let top = g.ix_top_k / kp - 1;
            d.launch(
                "hy_ix_score",
                ((self.npool_ld as u32).div_ceil(256), t as u32, 1),
                256,
                ((ih * dd + ih) * 4) as u32,
                &[A::P(s.iq), A::P(s.wt), A::I(ih as i32), A::I(dd as i32), A::P(l.pooled), A::P(s.pos), A::I(kp as i32), A::P(s.score), A::L(self.npool_ld as i64)],
            )?;
            d.launch(
                "hy_ix_select",
                (t as u32, 1, 1),
                1024,
                0,
                &[A::P(s.score), A::L(self.npool_ld as i64), A::P(s.pos), A::I(kp as i32), A::I(top as i32), A::P(s.keys), A::I(maxk as i32), A::P(s.knk)],
            )?;
            self.dfly_keep_keys(il, t)?;
            let nchunk = maxk.div_ceil(kc);
            d.launch(
                "hy_attn",
                (nchunk as u32, (h as u32).div_ceil(8), t as u32),
                256,
                0,
                &[A::P(s.qcat), A::I(h as i32), A::P(l.kv), A::I(0), A::P(s.keys), A::I(maxk as i32), A::P(0), A::P(s.knk), A::F(scale), A::I(nchunk as i32), A::I(kc as i32), A::P(s.ws), A::I(self.kv_rb as i32)],
            )?;
            d.launch("hy_attn_combine", (h as u32, t as u32, 1), 512, 0, &[A::I(h as i32), A::I(nchunk as i32), A::I(kc as i32), A::P(s.knk), A::P(l.sinks), A::P(s.ws), A::P(s.o)])?;
        } else {
            let nchunk = g.n_swa.div_ceil(kc);
            d.launch(
                "hy_attn",
                (nchunk as u32, (h as u32).div_ceil(8), t as u32),
                256,
                0,
                &[A::P(s.qcat), A::I(h as i32), A::P(l.kv), A::I(l.ring as i32), A::P(0), A::I(0), A::P(s.lo), A::P(s.nk), A::F(scale), A::I(nchunk as i32), A::I(kc as i32), A::P(s.ws), A::I(self.kv_rb as i32)],
            )?;
            d.launch("hy_attn_combine", (h as u32, t as u32, 1), 512, 0, &[A::I(h as i32), A::I(nchunk as i32), A::I(kc as i32), A::P(s.nk), A::P(l.sinks), A::P(s.ws), A::P(s.o)])?;
        }
        self.mm_heads(&l.v_b, h, vm, s.o, h * kl, kl, t, s.ob, h * vm, vm)?;
        self.ew("hy_sigmoid_mul", t * h * vm, &[A::P(s.ob), A::P(s.g), A::L((t * h * vm) as i64)])?;
        self.mm(&l.wo, s.ob, h * vm, t, s.y, e, 1.0)?;
        self.hc_post(t, l.post_attn)
    }

    /// hy_plan2's counters since the last call (picks, uniques, missed uniques, missed picks, CPU uniques), reset after.
    /// … and [6] experts prefetched for the next layer (H-025)
    pub fn plan_stats(&self) -> Result<[u32; 7]> {
        self.dev.sync()?;
        let v: Vec<u32> = self.dev.dtoh(self.pst, 7)?;
        self.dev.memset(self.pst, 0, 28)?;
        self.dev.sync()?;
        Ok([v[0], v[1], v[2], v[3], v[4], v[5], v[6]])
    }

    /// Prefetch plan for layer `il` from input `x` (its router on x; one row): HY4_PF_MODE=self
    fn pf_plan(&self, il: usize, x: u64) -> Result<()> {
        let (d, g) = (&self.dev, &self.g);
        let Some(dm) = &self.dma else { return Ok(()) };
        let l = &self.layers[il];
        self.mm(l.router.as_ref().unwrap(), x, g.n_embd, 1, self.pf_logits, g.n_expert, 1.0)?;
        d.launch(
            "hy_pf_plan",
            (1, 1, 1),
            512,
            0,
            &[
                A::P(self.pf_logits),
                A::P(l.router_b),
                A::I(g.n_expert as i32),
                A::P(l.slot),
                A::P(l.owner),
                A::P(l.score),
                A::P(l.stamp),
                A::P(self.win),
                A::I(l.n_act as i32),
                A::P(l.saddr),
                A::P(self.store.dev + l.host_off as u64),
                A::L(l.blob as i64),
                A::I(pf_topm()),
                A::I(pf_budget()),
                A::P(dm.pf_post.dev),
                A::I(il as i32),
                A::P(self.pf_n),
                A::P(self.pst),
            ],
        )
    }

    pub(crate) fn ffn(&self, il: usize, t: usize) -> Result<()> {
        let (g, s, l, d) = (&self.g, &self.s, &self.layers[il], &self.dev);
        let e = g.n_embd;
        self.hc_pre(t, &l.hcf, l.ffn_norm, s.xf)?;
        if l.dense {
            let ff = g.n_ff;
            self.mm(l.ffn_gate.as_ref().unwrap(), s.xf, e, t, s.gu, ff, 1.0)?;
            self.mm(l.ffn_up.as_ref().unwrap(), s.xf, e, t, s.gu + (t * ff * 4) as u64, ff, 1.0)?;
            self.ew("hy_swiglu", t * ff, &[A::P(s.gu), A::P(s.gu + (t * ff * 4) as u64), A::L(ff as i64), A::I(ff as i32), A::P(s.hd), A::L(ff as i64), A::L((t * ff) as i64)])?;
            self.mm(l.ffn_down.as_ref().unwrap(), s.hd, ff, t, s.y, e, 1.0)?;
        } else {
            let (lat, ff, nu, ne) = (g.n_lat, g.n_ff_exp, g.n_used, g.n_expert);
            self.mm(l.router.as_ref().unwrap(), s.xf, e, t, s.rl, ne, 1.0)?;
            d.launch(
                "hy_router",
                (t as u32, 1, 1),
                512,
                0,
                &[A::P(s.rl), A::I(ne as i32), A::P(l.router_b), A::I(nu as i32), A::I(g.w_norm as i32), A::F(g.w_scale), A::P(s.ids), A::P(s.rw)],
            )?;
            if let Some((tr, _)) = &self.trace {
                d.dtod(tr + (il * W * nu * 4) as u64, s.ids, t * nu * 4)?;
            }
            self.dump_rt("xf", il, s.xf, t * e)?;
            self.dump_rt("ids", il, s.ids, t * nu)?;
            if let Some(c) = self.counts {
                let nq = t * nu;
                d.launch("hy_count", ((nq as u32).div_ceil(128), 1, 1), 128, 0, &[A::P(s.ids), A::I(nq as i32), A::P(c + (il * ne * 4) as u64)])?;
            }
            self.mm(l.rdown.as_ref().unwrap(), s.xf, e, t, s.lat, lat, 1.0)?;
            // routed experts: plan (unique experts, their blobs), gate / up (+ clamp), down, weighted sum
            let nq = t * nu;
            d.memset(s.un, 0, nq * 4)?;
            if self.adapt {
                d.launch(
                    "hy_plan2",
                    (1, 1, 1),
                    512,
                    0,
                    &[
                        A::P(s.ids),
                        A::I(nq as i32),
                        A::I(t as i32),
                        A::P(l.slot),
                        A::P(l.owner),
                        A::P(l.score),
                        A::P(l.stamp),
                        A::P(self.win),
                        A::I(l.n_act as i32),
                        A::F(self.decay),
                        A::P(l.saddr),
                        A::P(self.stage),
                        A::P(self.store.dev + l.host_off as u64),
                        A::L(l.blob as i64),
                        A::P(s.ue),
                        A::P(s.uq),
                        A::P(s.un),
                        A::P(s.addr),
                        A::P(self.jobs),
                        A::P(self.njobs),
                        A::I(ne as i32),
                        A::I(self.n_stage as i32),
                        A::I(self.pcie_milli),
                        A::I(self.cpu_cap),
                        A::P(self.cpu.as_ref().map(|c| c.post.dev).unwrap_or(0)),
                        A::P(s.rw),
                        A::P(s.lat),
                        A::I(lat as i32),
                        A::P(if self.cpu.is_some() { self.cpu_n } else { self.njobs + 16 }),
                        A::I(il as i32),
                        A::P(self.pst),
                        A::I(l.n_own as i32),
                        A::P(l.lend),
                        A::F(self.skip_w),
                    ],
                )?;
                if let Some(dm) = &self.dma {
                    d.launch("hy_dma_post", (1, 1, 1), 128, 0, &[A::P(self.jobs), A::P(self.njobs), A::P(self.win), A::I(il as i32), A::P(dm.post.dev), A::I(((crate::dma::POST_WORDS - 2) / 2) as i32)])?;
                    // H-025: the next layer's likely experts, copied behind this layer's fetches
                    let nl = il + 1;
                    if pf_budget() > 0 && !pf_self() && t == 1 && nl < g.n_layer && !self.layers[nl].dense {
                        let ln = &self.layers[nl];
                        self.mm(ln.router.as_ref().unwrap(), s.xf, e, 1, self.pf_logits, ne, 1.0)?;
                        d.launch(
                            "hy_pf_plan",
                            (1, 1, 1),
                            512,
                            0,
                            &[
                                A::P(self.pf_logits),
                                A::P(ln.router_b),
                                A::I(ne as i32),
                                A::P(ln.slot),
                                A::P(ln.owner),
                                A::P(ln.score),
                                A::P(ln.stamp),
                                A::P(self.win),
                                A::I(ln.n_act as i32),
                                A::P(ln.saddr),
                                A::P(self.store.dev + ln.host_off as u64),
                                A::L(ln.blob as i64),
                                A::I(pf_topm()),
                                A::I(pf_budget()),
                                A::P(dm.pf_post.dev),
                                A::I(nl as i32),
                                A::P(self.pf_n),
                                A::P(self.pst),
                            ],
                        )?;
                    }
                }
                // the shared expert while the CPU and the copies work
                self.mm(l.sh_gate.as_ref().unwrap(), s.xf, e, t, s.gu, ff, 1.0)?;
                self.mm(l.sh_up.as_ref().unwrap(), s.xf, e, t, s.gu + (t * ff * 4) as u64, ff, 1.0)?;
                self.ew("hy_swiglu", t * ff, &[A::P(s.gu), A::P(s.gu + (t * ff * 4) as u64), A::L(ff as i64), A::I(ff as i32), A::P(s.hd), A::L(ff as i64), A::L((t * ff) as i64)])?;
                self.mm(l.sh_down.as_ref().unwrap(), s.hd, ff, t, s.y2, e, 1.0)?;
                if let Some(dm) = &self.dma {
                    d.launch("hy_dma_wait", (1, 1, 1), 32, 0, &[A::P(self.njobs), A::P(dm.flag), A::P(self.win), A::I(il as i32)])?;
                    if pf_budget() > 0 {
                        d.launch("hy_pf_wait", (1, 1, 1), 1, 0, &[A::P(self.pf_n), A::I(il as i32), A::P(dm.pf_flag), A::P(self.win)])?;
                    }
                } else {
                    d.launch("hy_fetch", (fetch_bx(), nq as u32, 1), 256, 0, &[A::P(self.jobs), A::P(self.njobs), A::L(l.blob as i64)])?;
                }
            } else {
                d.launch(
                    "hy_plan",
                    (1, 1, 1),
                    128,
                    0,
                    &[A::P(s.ids), A::I(nq as i32), A::P(l.slot), A::P(l.saddr), A::P(self.store.dev + l.host_off as u64), A::L(l.blob as i64), A::P(s.ue), A::P(s.uq), A::P(s.un), A::P(s.addr), A::P(s.nu), A::I(l.n_own as i32), A::P(l.lend)],
                )?;
            }
            let mq = match t {
                1 => 1,
                2 => 2,
                3 | 4 => 4,
                _ => 8,
            };
            let lim = g.limit[il];
            if f_path(l.tg) {
                d.launch(
                    &format!("hy_moe_gu_f_{}", suffix(l.tg)?),
                    ((ff as u32).div_ceil(8), nq as u32, 1),
                    256,
                    0,
                    &[A::P(s.lat), A::P(s.uq), A::P(s.un), A::P(s.addr), A::I(nu as i32), A::L(l.gate_bytes as i64), A::L(l.g_row as i64), A::I(lat as i32), A::I(ff as i32), A::F(lim), A::P(s.hbuf)],
                )?;
            } else {
                self.quant(s.lat, lat, t, lat)?;
                d.launch(
                    &format!("hy_moe_gu_{}_{mq}", suffix(l.tg)?),
                    ((ff as u32).div_ceil(32), nq as u32, 1),
                    256,
                    0,
                    &[A::P(s.xq), A::P(s.xd), A::P(s.uq), A::P(s.un), A::P(s.addr), A::I(nu as i32), A::L(l.gate_bytes as i64), A::L(l.g_row as i64), A::I(lat as i32), A::I(ff as i32), A::F(lim), A::P(s.hbuf)],
                )?;
            }
            if f_path(l.td) {
                d.launch(
                    &format!("hy_moe_dn_f_{}", suffix(l.td)?),
                    ((lat as u32).div_ceil(8), nq as u32, 1),
                    256,
                    0,
                    &[A::P(s.hbuf), A::P(s.uq), A::P(s.un), A::P(s.addr), A::L(l.down_off as i64), A::L(l.d_row as i64), A::I(ff as i32), A::I(lat as i32), A::P(s.yd)],
                )?;
            } else {
                self.quant(s.hbuf, ff, nq, ff)?;
                d.launch(
                    &format!("gq_moe_dn_{}_{mq}", suffix(l.td)?),
                    ((lat as u32).div_ceil(32), nq as u32, 1),
                    256,
                    0,
                    &[A::P(s.xq), A::P(s.xd), A::P(s.uq), A::P(s.un), A::P(s.addr), A::L(l.down_off as i64), A::L(l.d_row as i64), A::I(ff as i32), A::I(lat as i32), A::P(s.yd), A::P(s.rec_u), A::I(2)],
                )?;
            }
            d.launch("hy_moe_sum", ((lat as u32).div_ceil(256), t as u32, 1), 256, 0, &[A::P(s.yd), A::I(nu as i32), A::I(lat as i32), A::P(s.rw), A::P(s.latout)])?;
            if let Some(c) = &self.cpu {
                d.launch(
                    "hy_cpu_wait",
                    (((t * lat) as u32).div_ceil(256).min(64), 1, 1),
                    256,
                    0,
                    &[A::P(self.cpu_n), A::P(c.res.dev + (DONE_WORD * 4) as u64), A::P(self.win), A::I(il as i32), A::P(c.res.dev), A::P(s.latout), A::I((t * lat) as i32), A::I(wait_ns())],
                )?;
            }
            self.mm(l.rup.as_ref().unwrap(), s.latout, lat, t, s.y, e, 1.0)?;
            if !self.adapt {
                self.mm(l.sh_gate.as_ref().unwrap(), s.xf, e, t, s.gu, ff, 1.0)?;
                self.mm(l.sh_up.as_ref().unwrap(), s.xf, e, t, s.gu + (t * ff * 4) as u64, ff, 1.0)?;
                self.ew("hy_swiglu", t * ff, &[A::P(s.gu), A::P(s.gu + (t * ff * 4) as u64), A::L(ff as i64), A::I(ff as i32), A::P(s.hd), A::L(ff as i64), A::L((t * ff) as i64)])?;
                self.mm(l.sh_down.as_ref().unwrap(), s.hd, ff, t, s.y2, e, 1.0)?;
            }
            self.ew("hy_add", t * e, &[A::P(s.y), A::P(s.y2), A::L((t * e) as i64)])?;
        }
        self.hc_post(t, l.post_ffn)
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        // the CPU tier's thread reads the pinned store: stop it first; then the graphs, before the device goes
        self.cpu.take();
        self.dma.take();
        let _ = self.dev.bind();
        let _ = self.dev.sync();
        for (_, x) in self.graphs.drain() {
            unsafe { sys::cuGraphExecDestroy(x) };
        }
    }
}
