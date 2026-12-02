//! DSpark / 2DSD / DFlash-2 speculative drafters (LOG L-006). A `dflash`-arch drafter GGUF loads for the Inkling 2
//! target; one 8-row draft block runs per decode step from the target's captured taps, and the target verifies
//! 1+W rows in one pass (lossless: the committed stream is bit-identical to W=0).
//! - stock DSpark: 3 layers, 4-tap softmax mix, RNN chain head, 1024 window + one linear KV plane.
//! - 2DSD: 5 layers, raw 5-tap concat, vanilla Markov head, linear KV planes.
//! - DFlash-2: 5 layers, all 2112-cell rings (2048 window), grouped dynamic conv inside both residual
//!   branches, the target's raw output head, top-32 (configurable, default 32) and a rank-256 selector with an
//!   after-correction softcap
//!   (plan `docs/plans/inkling2-dflash2.md`). No linear plane, no dctx cap.

use crate::engine::{Card, K, D, NMAX, TOPK};
use crate::gpu::{Arena, Gpu, Place, Push, Rec, Slice};
use anyhow::{bail, ensure, Context, Result};
use bespoke_sdk_weights::gguf::{Gguf, Meta};
use std::cell::Cell;
use std::collections::HashMap;

use crate::model::{fmt_of, Tensor};

pub const DBLOCK: usize = 8; // draft block rows
pub const DRANK: usize = 256; // markov / selector rank
pub const DFF: usize = 9216; // stock DSpark FFN width
pub const DFF2: usize = 6912; // DFlash-2 FFN width
pub const DFLASH2_RING: usize = 2112; // 2048 window + 64 slack (plan §3.4)
pub const ROPE_EXP_1E6: f32 = -0.3114307588956865; // -log2(1e6)/64
pub const ROPE_EXP_1E4: f32 = -0.2076205059304612; // -log2(1e4)/64

/// Candidate count passed as `p.topk` to `dflash2_select` (1..=32, default 32).
pub fn dflash2_topk() -> usize {
    std::env::var("CHERRY_DFLASH2_TOPK").ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(32)
        .clamp(1, 32)
}

/// spec_ctl words (u32, BAR; kernels read via GU32; the host writes before every submit).
pub const SPEC_ANCHOR: usize = 0;
pub const SPEC_FROW: usize = 1;
pub const SPEC_POS0: usize = 2;
pub const SPEC_REWIND: usize = 3;
pub const SPEC_KEEP: usize = 4;
pub const SPEC_NCH_FULL: usize = 5;
pub const SPEC_NCH_SWA: usize = 6;
/// L-014: the resident slot the guarded conv rewind (word 3/4) belongs to (conv_rewind.comp restores only it)
pub const SPEC_SLOT: usize = 7;
pub const SPEC_WORDS: usize = 16;

/// Selector control (DFlash-2): word 0 temperature bits, 1 greedy flag, 2..8 seven uniform draws,
/// 9 anchor id (written by `write_draft_ctl` each round), 10..15 reserved.
pub const SEL_TEMP: usize = 0;
pub const SEL_GREEDY: usize = 1;
pub const SEL_U0: usize = 2;
pub const SEL_ANCHOR: usize = 9;
pub const SEL_WORDS: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftKind {
    Dspark,
    TwoDsd,
    Dflash2,
}

#[derive(Clone, Debug)]
pub struct DraftHp {
    pub n_layer: usize,
    pub ff: usize,
    pub rank: usize,
    pub block: usize,
    pub vocab: usize,
    pub vocab_used: usize,
    pub swa: Vec<bool>,
    pub window: usize,
    pub eps: f32,
    pub target_layers: Vec<usize>,
    pub kind: DraftKind,
    /// query heads per KV head: 3 stock / 2DSD, 4 DFlash-2
    pub qh: usize,
    pub ring_cells: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub softcap: f32,
    pub mask_token: usize,
    pub rope_base: f32,
}

/// One drafter instance. Buffers live in the card's arenas (allocated before the KV pool is sized).
pub struct Draft {
    pub hp: DraftHp,
    pub warena: Arena,
    /// markov_w1 (the [vocab][rank] token embedding of the stock chain) stays in host memory; held to keep
    /// the allocation alive. DFlash-2 has no chain and allocates an empty host arena.
    #[allow(dead_code)]
    hostarena: Arena,
    pub w: HashMap<String, Tensor>,
    // capture / rollback / control
    pub taps: Slice, // [planes][NMAX][D] f32, device (4 planes stock/DFlash-2; 5 for 2DSD)
    pub conv_hist: Slice, // [48][nres][11][CONV_C] f32 (stock only)
    pub ctl: Slice, // SPEC_WORDS u32, BAR
    pub dtick: Slice, // block tick (BAR): [0]=8, words 8..10 / 12..14: attn_a indirect grids
    pub otick: Slice, // chain tick (BAR): [0]=1, [2]=1
    pub dids: Slice, // draft ids readback [8][32] u32
    pub tap_slots: Vec<usize>, // capture points: tap i = pre-visit copy of x at target slot tap_slots[i]
    pub tapcat: Option<Slice>, // raw tap concat fed to fc.weight (2DSD: 5 taps, DFlash-2: 4)
    pub fuse: [[f32; 4]; 4], // softmaxed dspark_fuse rows (0..2 layers, 3 = f_rnn); stock only
    // block scratch [DBLOCK rows]
    pub cur: Slice, // [8][D] (BAR: rows written by H0 / MODE 3)
    xn: Slice,
    xn2: Slice,   // DFlash-2: conv side-0 output [8][D]
    q: Slice,
    k: Slice,
    v: Slice,
    opre: Slice,
    gu: Slice, // [8][ff]
    gup: Slice,
    act: Slice,
    // injection scratch [NMAX rows]
    xn_ctx: Slice,
    kc: Slice, // [NMAX][1024]
    vc: Slice,
    // drafter KV (q8_0): per layer, K plane then V plane of [slot][8 heads][136 B]
    pub kv: Vec<Option<Slice>>,
    pub dctx: usize, // committed-position capacity of the linear plane; usize::MAX for DFlash-2
    part: Slice, // attn partials [nchunks][8 kvh][8*QH pairs][130]
    state: Slice,
    frnn: Slice,
    joint_in: Slice,
    joint_out: Slice,
    latent: Slice,
    corr: Slice,
    hcorr: Slice, // [8][D], also the DFlash-2 final-norm output
    pub dids_dev: Slice,
    dids_val: Slice,
    // DFlash-2 only
    mask_emb: Slice,   // [D] f32: normalized target embedding of token 200056
    conv_delta: Slice, // [8][576] f32
    hsel: Slice,       // [8][256] f32
    cand_dev: Slice,   // [8][32] u32 device (unaliased top-32 candidate ids for selector + sampled_pairs)
    cand_rb: Slice,    // [8][32] u32 readback
    out_q: Slice,      // [7][topk<=32] f32 + 7 T=1 confidences at fixed [224..230] device
    out_q_rb: Slice,   // [7][topk<=32] f32 + 7 T=1 confidences at fixed [224..230] readback
    out_idx: Slice,    // [7] u32
    pub sel_ctl: Slice,    // SEL_WORDS u32, BAR
    pub sel: Cell<[u32; SEL_WORDS]>,
}

/// q8_0 KV: 4 blocks x (2 B f16 scale + 32 B i8) per 128-dim head = 136 B; 8 heads = 1088 B per position and plane.
pub const KV_POS: usize = 8 * 136;
/// chunks of the attention stage A (dspark_attn.comp: 256 keys), max chunks for the partial buffer
pub const ACHUNK: usize = 512;

/// Chronological layer visit -> physical engine slot (plan §2.1).
pub fn v2s(t: usize) -> usize {
    match t {
        0..=17 => t,
        18..=29 => 24 + (t - 18),
        30..=41 => 36 + (t - 30),
        42..=47 => 18 + (t - 42),
        _ => t, // visit 48 is the final norm, not a slot
    }
}

/// Default capture points (logical visit ids from the GGUF, mapped to physical slots). The last target layer
/// (visit 48) is the final-norm plane, not a pre-visit capture, for stock DSpark and DFlash-2.
pub fn default_tap_slots(kind: DraftKind, target_layers: &[usize]) -> Vec<usize> {
    let n = if kind == DraftKind::TwoDsd { 5 } else { 3 };
    target_layers.iter().take(n).map(|&t| v2s(t)).collect()
}

/// Adaptive W mode (`CHERRY_ADAPTIVE_W`). Off keeps the configured draft width; Threshold stops at the first
/// prefix whose cumulative T=1 confidence falls below the threshold; Util maximizes expected tokens / step
/// cost using the measured per-width ms curve (W=0..7).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AdaptiveMode {
    Off,
    Threshold(f32),
    Util([f32; 8]),
}

/// ROI #13: On-GPU calibrated per-round wall cost (ms/round) for W=0..7 on RX 6900 XT (gfx1030)
/// at 32k depth with Inkling-2-Mini UD-IQ3_XXS + QSA K=1024 + 256 MiB cache + DFlash-2 IQ4_NL-dyn-lite
/// + greedy GPU handoff (spec-check --prompt 32000 --widths 0..7 steady-state, 0/64 mismatches).
const UTIL_COST_DEFAULT: [f32; 8] = [17.0, 30.8, 37.4, 42.7, 45.3, 51.2, 57.0, 62.4];

fn parse_adaptive_mode(v: &str) -> AdaptiveMode {
    let v = v.trim();
    match v.to_ascii_lowercase().as_str() {
        "" | "0" | "off" | "false" => AdaptiveMode::Off,
        "1" | "true" => AdaptiveMode::Threshold(0.45),
        "util" => AdaptiveMode::Util(UTIL_COST_DEFAULT),
        _ if v.to_ascii_lowercase().starts_with("util:") => {
            let mut c = [0f32; 8];
            let xs: Vec<_> = v[5..].split(',').collect();
            if xs.len() == 8 && xs.iter().enumerate().all(|(i, x)| match x.trim().parse::<f32>() {
                Ok(f) if f.is_finite() && f > 0.0 => { c[i] = f; true }
                _ => false,
            }) {
                AdaptiveMode::Util(c)
            } else {
                AdaptiveMode::Off
            }
        }
        _ => match v.parse::<f32>() {
            Ok(x) if x.is_finite() && x > 0.0 && x <= 1.0 => AdaptiveMode::Threshold(x),
            _ => AdaptiveMode::Off,
        },
    }
}

pub fn adaptive_mode() -> AdaptiveMode {
    match std::env::var("CHERRY_ADAPTIVE_W") {
        Ok(v) => parse_adaptive_mode(&v),
        Err(_) => AdaptiveMode::Off,
    }
}

/// Pick the draft width. Always >= 1 when `w_max >= 1`: spec verification commits one token even for W=0,
/// so serve / spec-check keep at least one draft row in the round.
pub fn adaptive_w_select(confs: &[f32], w_max: usize, mode: &AdaptiveMode) -> usize {
    if w_max == 0 { return 0; }
    match *mode {
        AdaptiveMode::Off => w_max,
        AdaptiveMode::Threshold(th) => adaptive_w(confs, w_max, th),
        AdaptiveMode::Util(cost) => {
            let cap = w_max.min(confs.len());
            if cap == 0 { return 1; }
            // E(w) = 1 + sum_{k=0..w-1} prod_{j=0..k} confs[j]: expected tokens committed per step.
            // cost[0] is intentionally unused; w=0 would leave no draft row for spec verification.
            let mut prod = 1.0f32;
            let mut expected = 1.0f32;
            let mut best_w = 1usize;
            let mut best = f32::NEG_INFINITY;
            for (i, &c) in confs.iter().take(cap).enumerate() {
                prod *= c;
                expected += prod;
                let ms = cost[i + 1];
                if ms.is_finite() && ms > 0.0 {
                    let score = expected / ms;
                    if score > best { best = score; best_w = i + 1; }
                }
            }
            best_w
        }
    }
}

/// Legacy threshold helper; kept as a thin wrapper so direct callers stay source-compatible.
pub fn adaptive_w(confs: &[f32], w_max: usize, thresh: f32) -> usize {
    let mut prod = 1.0f32;
    let mut w = 1usize;
    for (e, &p) in confs.iter().take(w_max).enumerate() {
        prod *= p;
        if prod >= thresh {
            w = e + 1;
        } else {
            break;
        }
    }
    w.min(w_max)
}

impl Draft {
    /// Allocate the drafter inside the card's arenas. `non_engine` / `ours` are the pool-sizing numbers from
    /// Card::new at the point of the call; the drafter claims its share of the remaining VRAM (keeping the
    /// >= 1024-page KV floor) for its own context KV, up to `ACHUNK`*256 committed positions.
    pub fn new(
        g: &Gpu,
        scratch: &mut Arena,
        bar: &mut Arena,
        rb: &mut Arena,
        path: &std::path::Path,
        nres: usize,
        non_engine: usize,
        ours: usize,
        page_bytes: usize,
    ) -> Result<Draft> {
        let (scratch0, bar0) = (scratch.allocated, bar.allocated);
        let gguf = Gguf::open_path(path)?;
        ensure!(gguf.arch().unwrap_or("") == "dflash", "drafter is not a dflash GGUF (arch {:?})", gguf.arch());
        let gk = |s: &str| format!("dflash.{s}");
        let u = |s: &str| gguf.meta_u64(&gk(s)).map(|v| v as usize).with_context(|| format!("GGUF key {}", gk(s)));
        let f = |s: &str| gguf.meta_f64(&gk(s)).map(|v| v as f32).with_context(|| format!("GGUF key {}", gk(s)));
        let strg = |s: &str| -> Option<String> { match gguf.meta.get(s) { Some(Meta::Str(x)) => Some(x.clone()), _ => None } };
        let boolean = |s: &str| -> bool { matches!(gguf.meta.get(s), Some(Meta::Bool(true))) };
        let arr_u = |s: &str| -> Result<Vec<u64>> {
            match gguf.meta.get(&gk(s)) {
                Some(Meta::Arr(v)) => Ok(v.iter().map(|m| m.as_u64().unwrap_or(0)).collect()),
                Some(m) => Ok(vec![m.as_u64().unwrap_or(0)]),
                None => bail!("GGUF key {}", gk(s)),
            }
        };
        let swa = match gguf.meta.get(&gk("attention.sliding_window_pattern")) {
            Some(Meta::Arr(v)) => v.iter().map(|m| matches!(m, Meta::Bool(true))).collect(),
            _ => bail!("sliding_window_pattern"),
        };
        let variant = strg("dflash.variant").unwrap_or_else(|| "dspark".into());
        let kind = match variant.as_str() {
            "dspark" => DraftKind::Dspark,
            "2dsd" => DraftKind::TwoDsd,
            "dflash2" => DraftKind::Dflash2,
            _ => bail!("unknown dflash.variant {variant:?}"),
        };
        let dflash2 = kind == DraftKind::Dflash2;
        let two_dsd = kind == DraftKind::TwoDsd;
        let hp = DraftHp {
            n_layer: u("block_count")?,
            ff: u("feed_forward_length")?,
            rank: if dflash2 { u("selector.rank")? } else { u("dspark.markov_rank")? },
            block: u("block_size")?,
            vocab: u("vocab_size")?,
            vocab_used: u("vocab_size_unpadded")?,
            swa,
            window: u("attention.sliding_window")?,
            eps: f("attention.layer_norm_rms_epsilon")?,
            target_layers: arr_u("target_layers")?.iter().map(|&v| v as usize).collect(),
            kind,
            qh: if dflash2 { u("attention.head_count")? / u("attention.head_count_kv")? } else { 3 },
            ring_cells: if dflash2 { u("attention.sliding_window")? + 64 } else { crate::engine::RING },
            selector_rank: if dflash2 { u("selector.rank")? } else { 0 },
            selector_top_k: if dflash2 { u("selector.top_k")? } else { 0 },
            softcap: if dflash2 { f("final_logit_softcapping")? } else { 0.0 },
            mask_token: if dflash2 { u("mask_token_id")? } else { 0 },
            rope_base: if dflash2 { f("rope.freq_base")? } else { 1e6 },
        };
        if dflash2 {
            // §4.1 metadata: all keys are load-bearing (shape, window anchor, softcap placement, mask row).
            ensure!(
                hp.n_layer == 5 && hp.ff == DFF2 && hp.rank == DRANK && hp.block == DBLOCK
                    && hp.vocab == 201024 && hp.vocab_used == 200058 && hp.window == 2048
                    && hp.qh == 4 && hp.ring_cells == DFLASH2_RING && hp.selector_rank == DRANK
                    && hp.selector_top_k == 16 && hp.softcap == 30.0 && hp.mask_token == 200056
                    && hp.target_layers == [5, 23, 41, 48] && hp.swa.iter().all(|s| *s),
                "unexpected DFlash-2 drafter shape {hp:?}"
            );
            ensure!(
                u("embedding_length")? == D && u("attention.head_count")? == 32 && u("attention.head_count_kv")? == 8
                    && u("attention.key_length")? == 128 && u("attention.value_length")? == 128
                    && u("rope.dimension_count")? == 128 && u("conv_kernel_size")? == 2 && u("conv_group_size")? == 16
                    && (hp.eps - 1e-6).abs() < 1e-8 && (hp.rope_base - 1e4).abs() < 1e-3
                    && !boolean(&gk("attention.causal")) && strg(&gk("selector.softcap_mode")).as_deref() == Some("after_correction"),
                "unexpected DFlash-2 metadata"
            );
        } else if two_dsd {
            ensure!(
                hp.n_layer == 5 && hp.ff == DFF && hp.rank == DRANK && hp.block == DBLOCK && hp.vocab == 201024 && hp.vocab_used == 200058
                    && hp.window == 1024 && hp.target_layers.len() == 5 && hp.swa.iter().all(|s| !s),
                "unexpected 2DSD drafter shape {hp:?}"
            );
        } else {
            ensure!(
                hp.n_layer == 3 && hp.ff == DFF && hp.rank == DRANK && hp.block == DBLOCK && hp.vocab == 201024 && hp.vocab_used == 200058
                    && hp.window == 1024 && hp.target_layers.len() == 4,
                "unexpected drafter shape {hp:?}"
            );
        }
        // Capture points are LOGICAL visit ids (GGUF `target_layers`); v2s maps them to engine slots.
        // CHERRY_TAPS overrides with logical visit ids too (5,23,41), never raw physical slots.
        let tap_slots: Vec<usize> = match std::env::var("CHERRY_TAPS") {
            Ok(v) => {
                let s: Vec<usize> = v.split(',').map(|x| x.trim().parse::<usize>().unwrap_or(usize::MAX)).collect();
                ensure!(!s.iter().any(|&x| x > 48), "CHERRY_TAPS visit ids must be <= 48");
                s.iter().map(|&x| v2s(x)).collect()
            }
            Err(_) => default_tap_slots(kind, &hp.target_layers),
        };
        ensure!(tap_slots.len() == if two_dsd { 5 } else { 3 }, "tap_slots count {} for kind {kind:?}", tap_slots.len());
        eprintln!("{}: {kind:?} taps: logical {:?} -> slots {:?} (plane 3 = final norm)", g.name, hp.target_layers, tap_slots);
        // softmaxed feature-mixture weights (host-side, once; stock only)
        let mut fuse = [[0.0f32; 4]; 4];
        if kind == DraftKind::Dspark {
            let fz = gguf.bytes("dspark_fuse.weight")?;
            for r in 0..4 {
                let w: Vec<f32> = (0..4).map(|i| f32::from_le_bytes(fz[(r * 16 + i * 4)..(r * 16 + i * 4 + 4)].try_into().unwrap())).collect();
                let m = w.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let e: Vec<f32> = w.iter().map(|x| (x - m).exp()).collect();
                let z: f32 = e.iter().sum();
                fuse[r] = [e[0] / z, e[1] / z, e[2] / z, e[3] / z];
            }
        }

        // weights: everything on-device except markov_w1 (stock / 2DSD only)
        let mut names: Vec<String> = gguf.tensors.keys().cloned().collect();
        names.sort();
        let mut plan = crate::gpu::Plan::new();
        let mut hplan = crate::gpu::Plan::new();
        for n in &names {
            let info = gguf.info(n)?;
            if *n == "markov_w1.weight" {
                hplan.add(info.nbytes + 64);
            } else {
                plan.add(info.nbytes + 64);
            }
        }
        let mut warena = Arena::new(Place::Device, 0);
        let slices = plan.commit(g, &mut warena)?;
        let mut hostarena = Arena::new(Place::Host, 0);
        let hslices = hplan.commit(g, &mut hostarena)?;
        let mut w = HashMap::new();
        let mut si = 0usize;
        let mut hi = 0usize;
        for n in &names {
            let info = gguf.info(n)?.clone();
            let data = gguf.bytes(n)?;
            let s = if *n == "markov_w1.weight" {
                let s = hslices[hi];
                hi += 1;
                s
            } else {
                let s = slices[si];
                si += 1;
                s
            };
            s.write(0, data);
            let t = Tensor { addr: s.addr, ty: info.ty, fmt: fmt_of(info.ty)?, dims: info.dims.clone(), row_bytes: info.row_bytes(), expert_bytes: 0, soa: None };
            w.insert(n.clone(), t);
        }
        if dflash2 {
            for need in ["fc.weight", "hidden_norm.weight", "output_norm.weight", "selector.hidden.weight",
                         "selector.predecessor.weight", "selector.successor.weight"] {
                ensure!(w.contains_key(need), "DFlash-2 GGUF lacks {need}");
            }
            for il in 0..5 {
                for need in ["attn_norm", "ffn_norm", "attn_q_norm", "attn_k_norm", "attn_q.weight", "attn_k.weight",
                             "attn_v.weight", "attn_output.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
                             "attn_conv.weight", "attn_conv_base.weight", "ffn_conv.weight", "ffn_conv_base.weight"] {
                    let k = format!("blk.{il}.{need}");
                    ensure!(w.contains_key(&k) || w.contains_key(&format!("{k}.weight")), "DFlash-2 GGUF lacks {k}");
                }
            }
        } else if two_dsd {
            for need in ["mask_embd.weight", "output_norm.weight", "hidden_norm.weight", "fc.weight", "markov_w1.weight", "markov_w2.weight"] {
                ensure!(w.contains_key(need), "drafter GGUF lacks {need}");
            }
            for il in 0..5 {
                for need in ["attn_norm", "ffn_norm", "attn_q_norm", "attn_k_norm"] {
                    ensure!(w.contains_key(&format!("blk.{il}.{need}.weight")), "drafter GGUF lacks blk.{il}.{need}.weight");
                }
            }
        } else {
            for need in ["mask_embd.weight", "output_norm.weight", "dspark_norm.weight", "joint_proj.bias", "dspark_hidden_out.bias", "markov_w1.weight"] {
                ensure!(w.contains_key(need), "drafter GGUF lacks {need}");
            }
            for il in 0..3 {
                for need in ["attn_norm", "dflare_norm", "ffn_norm", "attn_q_norm", "attn_k_norm", "attn_k_ctx_norm"] {
                    ensure!(w.contains_key(&format!("blk.{il}.{need}.weight")), "drafter GGUF lacks blk.{il}.{need}.weight");
                }
            }
        }

        let f32 = |a: &mut Arena, g: &Gpu, n: usize| -> Result<Slice> { a.alloc(g, n * 4) };
        let dummy = scratch.alloc(g, 4)?; // unused per-kind scratch (keeps the struct simple)
        let taps = f32(scratch, g, if two_dsd { 5 } else { 4 } * NMAX * D)?;
        let tapcat = if kind == DraftKind::Dspark { None } else { Some(f32(scratch, g, NMAX * if two_dsd { 5 } else { 4 } * D)?) };
        // conv_hist is the TARGET model's 48-layer conv rollback history for speculative verification (needed for ALL drafter kinds!)
        let conv_hist = f32(scratch, g, 48 * nres * 11 * crate::engine::CONV_C)?;
        let ctl = bar.alloc(g, SPEC_WORDS * 4)?;
        ctl.write(0, &vec![0u32; SPEC_WORDS]);
        let dtick = bar.alloc(g, crate::engine::TICK_WORDS * 4)?;
        dtick.write(0, &vec![0u32; crate::engine::TICK_WORDS]);
        let otick = bar.alloc(g, crate::engine::TICK_WORDS * 4)?;
        otick.write(0, &vec![0u32; crate::engine::TICK_WORDS]);
        let dids = rb.alloc(g, DBLOCK * TOPK * 4)?;
        let cur = bar.alloc(g, DBLOCK * D * 4)?;
        let xn = f32(scratch, g, DBLOCK * D)?;
        let xn2 = if dflash2 { f32(scratch, g, DBLOCK * D)? } else { dummy };
        let q = f32(scratch, g, DBLOCK * if dflash2 { 4096 } else { 3072 })?;
        let k = f32(scratch, g, DBLOCK * 1024)?;
        let v = f32(scratch, g, DBLOCK * 1024)?;
        let opre = f32(scratch, g, DBLOCK * D)?;
        let ff = if dflash2 { DFF2 } else { DFF };
        let gu = f32(scratch, g, DBLOCK * ff)?;
        let gup = f32(scratch, g, DBLOCK * ff)?;
        let act = f32(scratch, g, DBLOCK * ff)?;
        let xn_ctx = f32(scratch, g, NMAX * D)?;
        let kc = f32(scratch, g, NMAX * 1024)?;
        let vc = f32(scratch, g, NMAX * 1024)?;
        let part = f32(scratch, g, if dflash2 { 16 * 8 * 32 * 130 } else { 513 * 8 * 24 * 130 })?;
        let state = if dflash2 { dummy } else { f32(scratch, g, DRANK)? };
        let frnn = if dflash2 { dummy } else { f32(scratch, g, D)? };
        let joint_in = if dflash2 { dummy } else { f32(scratch, g, 2 * DRANK + 2 * D)? };
        let joint_out = if dflash2 { dummy } else { f32(scratch, g, 4 * DRANK)? };
        let latent = if dflash2 { dummy } else { f32(scratch, g, DRANK)? };
        let corr = if dflash2 { dummy } else { f32(scratch, g, D)? };
        let hcorr = f32(scratch, g, DBLOCK * D)?;
        let dids_dev = scratch.alloc(g, DBLOCK * TOPK * 4)?;
        let dids_val = scratch.alloc(g, DBLOCK * TOPK * 4)?;
        let (mask_emb, conv_delta, hsel, cand_dev, cand_rb, out_q, out_q_rb, out_idx, sel_ctl) = if dflash2 {
            let me = f32(bar, g, D)?;
            let cd = f32(scratch, g, DBLOCK * 576)?;
            let hs = f32(scratch, g, DBLOCK * DRANK)?;
            let cdev = scratch.alloc(g, DBLOCK * TOPK * 4)?;
            let crb = rb.alloc(g, DBLOCK * TOPK * 4)?;
            let oq = f32(scratch, g, 7 * 32 + 8)?;
            let oqrb = f32(rb, g, 7 * 32 + 8)?;
            let oi = scratch.alloc(g, 7 * 4)?;
            let sc = bar.alloc(g, SEL_WORDS * 4)?;
            sc.write(0, &[0u32; SEL_WORDS]);
            (me, cd, hs, cdev, crb, oq, oqrb, oi, sc)
        } else {
            (dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy)
        };
        // own context KV: DFlash-2 has only 2112-cell rings; the other kinds share a linear plane sized from
        // the VRAM left above the 1024-page pool floor.
        let dctx = if dflash2 {
            usize::MAX
        } else {
            let avail = (g.vram_total() as usize).saturating_sub(non_engine + ours + warena.allocated + (scratch.allocated - scratch0) + (bar.allocated - bar0));
            let n_ring = hp.swa.iter().filter(|s| **s).count();
            let n_lin = hp.swa.iter().filter(|s| !**s).count();
            let ring_bytes = n_ring * 2 * hp.ring_cells * KV_POS;
            let budget = avail.saturating_sub(1024 * page_bytes).saturating_sub(ring_bytes);
            let cap = (budget / (2 * KV_POS * n_lin.max(1))).min(ACHUNK * 256);
            let min_dctx = if two_dsd { 4096 } else { 16384 };
            ensure!(cap >= min_dctx, "not enough VRAM for a useful drafter KV window ({} MiB left, need >= {} positions; total {} non_engine {} ours {} scratch+{} bar+{} page {}) ", budget >> 20, min_dctx, g.vram_total() >> 20, non_engine >> 20, ours >> 20, (scratch.allocated - scratch0) >> 20, (bar.allocated - bar0) >> 20, page_bytes);
            eprintln!("{}: drafter KV: {n_lin} linear layer(s) x {cap} positions ({} MiB), rings {} MiB", g.name, (n_lin * 2 * cap * KV_POS) >> 20, ring_bytes >> 20);
            cap
        };
        let mut kv: Vec<Option<Slice>> = vec![None; hp.n_layer];
        for il in 0..hp.n_layer {
            let cap = if hp.swa[il] { hp.ring_cells } else { dctx };
            kv[il] = Some(scratch.alloc(g, 2 * cap * KV_POS)?);
        }
        if dflash2 {
            eprintln!("{}: DFlash-2 rings: {} layers x 2 x {} x {} B = {} MiB (no linear plane)", g.name, hp.n_layer, hp.ring_cells, KV_POS, (hp.n_layer * 2 * hp.ring_cells * KV_POS) >> 20);
        }
        let mut sel = [0u32; SEL_WORDS];
        sel[SEL_GREEDY] = 1;
        Ok(Draft {
            hp, warena, hostarena, w, taps, conv_hist, ctl, dtick, otick, dids, tap_slots, tapcat, fuse,
            cur, xn, xn2, q, k, v, opre, gu, gup, act, xn_ctx, kc, vc, kv, dctx, part,
            state, frnn, joint_in, joint_out, latent, corr, hcorr, dids_dev, dids_val,
            mask_emb, conv_delta, hsel, cand_dev, cand_rb, out_q, out_q_rb, out_idx, sel_ctl,
            sel: Cell::new(sel),
        })
    }

    /// Upload the normalized target embedding of `mask_token_id` (computed by the engine at load).
    pub fn load_mask_emb(&self, v: &[f32]) {
        assert_eq!(v.len(), D, "mask embedding must have {D} floats");
        self.mask_emb.write(0, v);
        // Host path: H3 may be unavailable when the pinned embedding table (H0) is not installed; seed the
        // seven mask rows directly so replaying a host-path CB always has them.
        for r in 1..DBLOCK {
            self.cur.write(r * D, v);
        }
    }

    /// Sampling controls for the DFlash-2 selector. The BAR is rewritten by `write_draft_ctl` every round,
    /// so replaying a recorded draft command buffer keeps the per-round temperature/draws.
    pub fn set_sampling(&self, temp: f32, greedy: bool, draws: [f32; 7]) {
        let mut s = self.sel.get();
        s[SEL_TEMP] = temp.to_bits();
        s[SEL_GREEDY] = greedy as u32;
        for (i, u) in draws.iter().enumerate() {
            s[SEL_U0 + i] = u.to_bits();
        }
        self.sel.set(s);
    }

    /// The selector's up-to-32 (token, q) pairs per slot, for serve's sampled acceptance path.
    pub fn sampled_pairs(&self, w: usize) -> Vec<Vec<(u32, f64)>> {
        let topk = dflash2_topk();
        let ids = self.cand_rb.read::<u32>(0, DBLOCK * TOPK);
        let qs = self.out_q_rb.read::<f32>(0, 7 * topk);
        // unaliased candidate sets C[e] live in cand_rb row e+1; chosen path ids live in dids row e
        (0..w.min(7)).map(|e| (0..topk)
            .map(|c| (ids[(e + 1) * TOPK + c], qs[e * topk + c] as f64)).collect()).collect()
    }

    /// DFlash-2 selector's per-slot T=1 confidence of the chosen candidate (out_q words 224..230).
    pub fn slot_confs(&self, w_max: usize) -> Vec<f32> {
        self.out_q_rb.read::<f32>(7 * 32, w_max.min(7))
    }

    /// Tensor by (short) name: bare names resolve to `<name>.weight` (`.bias` fallback), like llama.cpp's lookup.
    #[inline]
    fn w(&self, n: &str) -> &Tensor {
        match self.w.get(n) {
            Some(t) => t,
            None => match self.w.get(&format!("{n}.weight")).or_else(|| self.w.get(&format!("{n}.bias"))) {
                Some(t) => t,
                None => panic!("drafter lacks {n}"),
            },
        }
    }
    #[inline]
    fn blk(&self, il: usize, s: &str) -> &Tensor {
        self.w(&format!("blk.{il}.{s}"))
    }
    #[inline]
    fn kvk(&self, il: usize) -> u64 {
        self.kv[il].as_ref().expect("draft KV allocated").addr
    }
    #[inline]
    fn kvv(&self, il: usize) -> u64 {
        let s = self.kv[il].as_ref().unwrap();
        let cap = if self.hp.swa[il] { self.hp.ring_cells } else { self.dctx };
        s.addr + (cap * KV_POS) as u64
    }

    /// The guarded conv rewind (spec_ctl[3]): prepended to every speculative pass of the spec'ed sequence so a
    /// partially accepted verify batch is rolled back before the next conv read (applies to ALL drafter kinds).
    pub fn rewind(&self, c: &Card, rec: &mut Rec, g: &Gpu) -> Result<()> {
        let p = g.pipe("conv_rewind", &[])?;
        let push = Push::new().p(c.conv.addr).p(self.conv_hist.addr).p(self.ctl.addr).u(crate::engine::CONV_C as u32).u(c.nres as u32);
        rec.dispatch(g, &p, &push, ((3 * crate::engine::CONV_C * c.nres).div_ceil(256) as u32, 48, 1));
        Ok(())
    }

    /// A command buffer holding only the guarded conv rewind (for the flush on detach).
    pub fn record_rewind(&self, c: &Card, rec: &mut Rec) -> Result<()> {
        self.rewind(c, rec, &c.g)
    }

    /// Context-KV injection for the rows of the just-recorded pass (taps already captured): per draft layer the
    /// tap mix + k_ctx/v_ctx GEMMs + norm/rope/quantize write-out; `frnn` also refreshes f_rnn from ctl.frow.
    pub fn inject(&self, k: &K, rec: &mut Rec, frnn: bool) -> Result<()> {
        let c = k.c;
        let g = &c.g;
        if self.hp.kind == DraftKind::Dflash2 {
            // §3.5: ctx row = rmsnorm(fc(concat of the 4 raw tap planes), hidden_norm), then each layer's own
            // k_proj/v_proj + k_norm + rope(theta=1e4) -> q8_0 K/V in that layer's 2112-cell ring.
            let pm = g.pipe("dspark_mix", &[2])?;
            let push = Push::new()
                .p(self.taps.addr).p(0).p(self.tapcat.as_ref().unwrap().addr).p(k.tick).p(self.ctl.addr)
                .u(NMAX as u32).u(D as u32).f(0.).f(0.).f(0.).f(0.).f(self.hp.eps).u(4);
            rec.dispatch(g, &pm, &push, (k.n as u32, 1, 1));
            k.mmv(rec, self.w("fc.weight"), self.tapcat.as_ref().unwrap().addr, self.xn_ctx.addr, false)?;
            k.rmsnorm(rec, self.xn_ctx.addr, self.xn_ctx.addr, Some(self.w("hidden_norm.weight")), D)?;
            let rexp = ROPE_EXP_1E4;
            for il in 0..self.hp.n_layer {
                k.mmv(rec, self.blk(il, "attn_k.weight"), self.xn_ctx.addr, self.kc.addr, false)?;
                k.mmv(rec, self.blk(il, "attn_v.weight"), self.xn_ctx.addr, self.vc.addr, false)?;
                let pk = g.pipe("dspark_nrq", &[0])?;
                let push = Push::new()
                    .p(self.kc.addr).p(self.blk(il, "attn_k_norm.weight").addr).p(self.kvk(il))
                    .p(k.tick).p(self.ctl.addr).u(1).u(self.hp.ring_cells as u32).u(1024).u(self.hp.ring_cells as u32)
                    .f(self.hp.eps).f(rexp);
                rec.dispatch(g, &pk, &push, (k.n as u32, 8, 1));
                let pv = g.pipe("dspark_nrq", &[1])?;
                let push = Push::new().p(self.vc.addr).p(self.vc.addr).p(self.kvv(il)).p(k.tick).p(self.ctl.addr)
                    .u(1).u(self.hp.ring_cells as u32).u(1024).u(self.hp.ring_cells as u32).f(self.hp.eps).f(rexp);
                rec.dispatch(g, &pv, &push, (k.n as u32, 8, 1));
            }
            return Ok(());
        }
        if self.hp.kind == DraftKind::TwoDsd {
            // 2DSD (L-006 6B): ctx row = rmsnorm(fc(concat of the 5 raw taps), hidden_norm), then per layer the
            // layer's own k_proj/v_proj + k_norm + rope -> the layer's q8_0 KV plane (no f_rnn, no per-layer mix).
            let pm = g.pipe("dspark_mix", &[2])?;
            let push = Push::new()
                .p(self.taps.addr).p(0).p(self.tapcat.as_ref().unwrap().addr).p(k.tick).p(self.ctl.addr)
                .u(NMAX as u32).u(D as u32).f(0.).f(0.).f(0.).f(0.).f(self.hp.eps).u(5);
            rec.dispatch(g, &pm, &push, (k.n as u32, 1, 1));
            k.mmv(rec, self.w("fc.weight"), self.tapcat.as_ref().unwrap().addr, self.xn_ctx.addr, false)?;
            k.rmsnorm(rec, self.xn_ctx.addr, self.xn_ctx.addr, Some(self.w("hidden_norm.weight")), D)?;
            for il in 0..self.hp.n_layer {
                k.mmv(rec, self.blk(il, "attn_k.weight"), self.xn_ctx.addr, self.kc.addr, false)?;
                k.mmv(rec, self.blk(il, "attn_v.weight"), self.xn_ctx.addr, self.vc.addr, false)?;
                let dcap = if self.hp.swa[il] { self.hp.ring_cells } else { self.dctx };
                let pk = g.pipe("dspark_nrq", &[0])?;
                let push = Push::new()
                    .p(self.kc.addr).p(self.blk(il, "attn_k_norm.weight").addr).p(self.kvk(il))
                    .p(k.tick).p(self.ctl.addr).u(self.hp.swa[il] as u32).u(self.hp.ring_cells as u32).u(1024).u(dcap as u32).f(self.hp.eps).f(ROPE_EXP_1E6);
                rec.dispatch(g, &pk, &push, (k.n as u32, 8, 1));
                let pv = g.pipe("dspark_nrq", &[1])?;
                let push = Push::new().p(self.vc.addr).p(self.vc.addr).p(self.kvv(il)).p(k.tick).p(self.ctl.addr).u(self.hp.swa[il] as u32).u(self.hp.ring_cells as u32).u(1024).u(dcap as u32).f(self.hp.eps).f(ROPE_EXP_1E6);
                rec.dispatch(g, &pv, &push, (k.n as u32, 8, 1));
            }
            return Ok(());
        }
        for il in 0..3 {
            let f = self.fuse[il];
            let pm = g.pipe("dspark_mix", &[0])?;
            let push = Push::new()
                .p(self.taps.addr)
                .p(self.blk(il, "dflare_norm.weight").addr)
                .p(self.xn_ctx.addr)
                .p(k.tick)
                .p(self.ctl.addr)
                .u(NMAX as u32)
                .u(D as u32)
                .f(f[0])
                .f(f[1])
                .f(f[2])
                .f(f[3])
                .f(self.hp.eps).u(0);
            rec.dispatch(g, &pm, &push, (k.n as u32, 1, 1));
            k.mmv(rec, self.blk(il, "attn_k_ctx.weight"), self.xn_ctx.addr, self.kc.addr, false)?;
            k.mmv(rec, self.blk(il, "attn_v_ctx.weight"), self.xn_ctx.addr, self.vc.addr, false)?;
            let dcap = if self.hp.swa[il] { self.hp.ring_cells } else { self.dctx };
            let pk = g.pipe("dspark_nrq", &[0])?;
            let push = Push::new()
                .p(self.kc.addr)
                .p(self.blk(il, "attn_k_ctx_norm.weight").addr)
                .p(self.kvk(il))
                .p(k.tick)
                .p(self.ctl.addr)
                .u(self.hp.swa[il] as u32)
                .u(crate::engine::RING as u32)
                .u(1024)
                .u(dcap as u32)
                .f(self.hp.eps).f(ROPE_EXP_1E6);
            rec.dispatch(g, &pk, &push, (k.n as u32, 8, 1));
            let pv = g.pipe("dspark_nrq", &[1])?;
            let push = Push::new().p(self.vc.addr).p(self.vc.addr).p(self.kvv(il)).p(k.tick).p(self.ctl.addr).u(self.hp.swa[il] as u32).u(crate::engine::RING as u32).u(1024).u(dcap as u32).f(self.hp.eps).f(ROPE_EXP_1E6);
            rec.dispatch(g, &pv, &push, (k.n as u32, 8, 1));
        }
        if frnn {
            let f = self.fuse[3];
            let pm = g.pipe("dspark_mix", &[1])?;
            let push = Push::new()
                .p(self.taps.addr)
                .p(self.w("dspark_norm.weight").addr)
                .p(self.frnn.addr)
                .p(k.tick)
                .p(self.ctl.addr)
                .u(NMAX as u32)
                .u(D as u32)
                .f(f[0])
                .f(f[1])
                .f(f[2])
                .f(f[3])
                .f(self.hp.eps).u(0);
            rec.dispatch(g, &pm, &push, (1, 1, 1));
        }
        Ok(())
    }

    /// Record one full draft round: block forward over 8 rows + the W-step Markov chain; the W draft tokens land
    /// in the `dids` readback slice (row i = draft for position pos0+i+1). All dynamic values (anchor, pos0,
    /// f_rnn row, chunk counts, rewind) come from spec_ctl / the ticks, written by the host before the submit.
    pub fn record(&self, c: &Card, hp: &crate::model::Hp, emu: bool, rec: &mut Rec, w: usize, dev: bool) -> Result<()> {
        if self.hp.kind == DraftKind::Dflash2 {
            return self.record_dflash2(c, hp, emu, rec);
        }
        // temporary stage-split knob (L-006 debug): record only groups [a, b)
        let a: u32 = std::env::var("CHERRY_DRAFT_FROM").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let b: u32 = std::env::var("CHERRY_DRAFT_TO").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
        self.record_range(c, hp, emu, rec, w, a, b, dev)
    }

    /// Record the draft pass; groups: 0 rewind, 1 prep (chain0 / mask / f_rnn mix), 2 layer0 pre-qkv,
    /// 3 layer0 norm-rope + attention, 4 layer0 output + FFN, 5 layers 1..2 + final norm, 6 chain steps, 7 readback copy.
    pub fn record_range(&self, c: &Card, hp: &crate::model::Hp, emu: bool, rec: &mut Rec, w: usize, a: u32, b: u32, dev: bool) -> Result<()> {
        let g = &c.g;
        let k8 = K { emu, prof: false, c, hp, tick: self.dtick.addr, n: DBLOCK, multi: false, spec: 0, maxkeys: (0, 0), sparse: false, qsa: false, qsa_chain: false, qsa_union: false, qsa_union8: false, arms: 0, runs1: true, nrun: 1, chunk_keyed: false };
        let ko = K { emu, prof: false, c, hp, tick: self.otick.addr, n: 1, multi: false, spec: 0, maxkeys: (0, 0), sparse: false, qsa: false, qsa_chain: false, qsa_union: false, qsa_union8: false, arms: 0, runs1: true, nrun: 1, chunk_keyed: false };
        if dev && a <= 1 && 1 < b {
            // H0: anchor row = gain * rmsnorm(dequant(token_embd[ctl.anchor])) -> cur[0].
            // Written before the chain consumes cur; no host embed_row / scalar rmsnorm round-trip.
            let tab = c.emb_tab.as_ref().expect("handoff needs the pinned embedding table");
            let hp0 = g.pipe("dspark_handoff", &[0])?;
            let push = Push::new()
                .p(tab.addr).p(self.cur.addr).p(c.w.globals["token_embd_norm.weight"].addr)
                .p(0).p(self.dids_dev.addr).p(self.ctl.addr).p(0).p(0).p(self.dtick.addr)
                .u(self.hp.vocab_used as u32).u(c.emb_row_bytes as u32).u(self.dctx as u32)
                .f(self.hp.eps);
            assert_eq!(push.0.len(), 88, "dspark_handoff H0 push layout");
            rec.dispatch(g, &hp0, &push, (1, 1, 1));
        }
        if a <= 0 && 0 < b {
            self.rewind(c, rec, g)?;
        }
        if a <= 1 && 1 < b {
            // prep: state = 0, prev (dids_dev row 0) = anchor; mask rows 1..7; f_rnn mix (frow from ctl; stock only)
            self.chain(rec, g, 0, 0)?;
            self.chain(rec, g, 4, 0)?;
            if self.hp.kind == DraftKind::Dspark {
                let f = self.fuse[3];
                let pm = g.pipe("dspark_mix", &[1])?;
                let push = Push::new().p(self.taps.addr).p(self.w("dspark_norm.weight").addr).p(self.frnn.addr).p(self.dtick.addr).p(self.ctl.addr).u(NMAX as u32).u(D as u32).f(f[0]).f(f[1]).f(f[2]).f(f[3]).f(self.hp.eps).u(0);
                rec.dispatch(g, &pm, &push, (1, 1, 1));
            }
        }
        for il in 0..self.hp.n_layer {
            let last = il + 1 == self.hp.n_layer;
            if a <= 2 && 2 < b {
                k8.rmsnorm(rec, self.cur.addr, self.xn.addr, Some(self.blk(il, "attn_norm")), D)?;
                k8.mmv(rec, self.blk(il, "attn_q.weight"), self.xn.addr, self.q.addr, false)?;
                k8.mmv(rec, self.blk(il, "attn_k.weight"), self.xn.addr, self.k.addr, false)?;
                k8.mmv(rec, self.blk(il, "attn_v.weight"), self.xn.addr, self.v.addr, false)?;
            }
            if a <= 3 && 3 < b {
                let pn = g.pipe("dspark_nr", &[])?;
                let push = Push::new().p(self.q.addr).p(self.blk(il, "attn_q_norm.weight").addr).p(self.ctl.addr).u(3072).f(self.hp.eps).f(ROPE_EXP_1E6);
                rec.dispatch(g, &pn, &push, (DBLOCK as u32, 24, 1));
                let push = Push::new().p(self.k.addr).p(self.blk(il, "attn_k_norm.weight").addr).p(self.ctl.addr).u(1024).f(self.hp.eps).f(ROPE_EXP_1E6);
                rec.dispatch(g, &pn, &push, (DBLOCK as u32, 8, 1));
                let pa = g.pipe("dspark_attn", &[crate::engine::dspark_f16s(), 3])?;
                let scale = 1.0f32 / (128.0f32).sqrt();
                let push = Push::new().p(self.q.addr).p(self.kvk(il)).p(self.kvv(il)).p(self.k.addr).p(self.v.addr).p(self.part.addr).p(self.ctl.addr).u(self.hp.swa[il] as u32).u(self.hp.swa[il] as u32).u(crate::engine::RING as u32).f(scale).u(self.hp.window as u32);
                if self.hp.swa[il] {
                    rec.dispatch_indirect(g, &pa, &push, &self.dtick.sub(48, 12));
                } else {
                    rec.dispatch_indirect(g, &pa, &push, &self.dtick.sub(32, 12));
                }
            }
            if a <= 4 && 4 < b {
                let pb = g.pipe("dspark_merge", &[3])?;
                let push = Push::new().p(self.part.addr).p(self.q.addr).p(self.ctl.addr).u(self.hp.swa[il] as u32);
                rec.dispatch(g, &pb, &push, (DBLOCK as u32, 24, 1));
                k8.mmv(rec, self.blk(il, "attn_output.weight"), self.q.addr, self.opre.addr, false)?;
                k8.ew(rec, 1, self.cur.addr, self.opre.addr, self.cur.addr, D, 1.0)?;
                k8.rmsnorm(rec, self.cur.addr, self.xn.addr, Some(self.blk(il, "ffn_norm")), D)?;
                k8.mmv(rec, self.blk(il, "ffn_gate.weight"), self.xn.addr, self.gu.addr, false)?;
                k8.mmv(rec, self.blk(il, "ffn_up.weight"), self.xn.addr, self.gup.addr, false)?;
                let pg = g.pipe("dspark_act", &[])?;
                let push = Push::new().p(self.gu.addr).p(self.gup.addr).p(self.act.addr).u(DFF as u32);
                rec.dispatch(g, &pg, &push, ((DFF / 256) as u32, DBLOCK as u32, 1));
                k8.mmv(rec, self.blk(il, "ffn_down.weight"), self.act.addr, self.xn.addr, false)?;
                k8.ew(rec, 1, self.cur.addr, self.xn.addr, self.cur.addr, D, 1.0)?;
            }
            if last && a <= 5 && 5 < b {
                k8.rmsnorm(rec, self.cur.addr, self.cur.addr, Some(self.w("output_norm.weight")), D)?;
            }
        }
        if a <= 6 && 6 < b && self.hp.kind == DraftKind::TwoDsd {
            // vanilla Markov head (2DSD): logits_s = head . hidden[s] + markov_w2 . markov_w1[prev]; prev is the
            // chain's running argmax (dids_dev row s-2, or the anchor written by mode 0 at step 1).
            let vocab = c.w.globals["output.weight"].rows();
            for s in 1..=w {
                self.chain(rec, g, 5, s)?; // emb = markov_w1[prev] -> corr
                ko.mmv(rec, &c.w.globals["output.weight"], self.cur.addr + (s * D * 4) as u64, c.mb[0].logits_dev.addr + ((s - 1) * vocab) as u64 * 4, false)?;
                let pb = g.pipe("dspark_bias", &[])?;
                let push = Push::new().p(c.mb[0].logits_dev.addr + ((s - 1) * vocab) as u64 * 4).p(self.w("markov_w2.weight").addr).p(self.corr.addr).p(0).p(0).p(0).p(self.otick.addr).u(self.hp.vocab_used as u32);
                rec.dispatch(g, &pb, &push, ((self.hp.vocab_used / 256 + 1) as u32, 1, 1));
                let pv = c.bufs.topk_p.addr;
                let pi = pv + (crate::engine::NOUT * crate::engine::TOPK_WGS as usize * TOPK * 4) as u64;
                let p0 = g.pipe("topk", &[0])?;
                let push0 = Push::new().p(c.mb[0].logits_dev.addr + ((s - 1) * vocab) as u64 * 4).p(pv).p(pi).p(0).p(0).p(self.otick.addr).u(self.hp.vocab_used as u32).u(crate::engine::TOPK_WGS);
                rec.dispatch(g, &p0, &push0, (crate::engine::TOPK_WGS, 1, 1));
                let p1 = g.pipe("topk", &[1])?;
                let push1 = Push::new().p(0).p(pv).p(pi).p(self.dids_val.addr + ((s - 1) * TOPK) as u64 * 4).p(self.dids_dev.addr + ((s - 1) * TOPK) as u64 * 4).p(self.otick.addr).u(0).u(crate::engine::TOPK_WGS);
                rec.dispatch(g, &p1, &push1, (1, 1, 1));
            }
        }
        if a <= 6 && 6 < b && self.hp.kind != DraftKind::TwoDsd {
            // chain steps 1..W: prev = dids_dev[s-1]; logits row s-1; ids -> dids_dev[s-1]
            let vocab = c.w.globals["output.weight"].rows();
            for s in 1..=w {
                self.chain(rec, g, 1, s)?;
                ko.mmv(rec, self.w("joint_proj.weight"), self.joint_in.addr, self.joint_out.addr, false)?;
                self.chain(rec, g, 2, s)?;
                ko.mmv(rec, self.w("dspark_hidden_out.weight"), self.latent.addr, self.corr.addr, false)?;
                self.chain(rec, g, 3, s)?;
                ko.mmv(rec, &c.w.globals["output.weight"], self.hcorr.addr + (s * D * 4) as u64, c.mb[0].logits_dev.addr + ((s - 1) * vocab) as u64 * 4, false)?;
                let pv = c.bufs.topk_p.addr;
                let pi = pv + (crate::engine::NOUT * crate::engine::TOPK_WGS as usize * TOPK * 4) as u64;
                let p0 = g.pipe("topk", &[0])?;
                let push0 = Push::new().p(c.mb[0].logits_dev.addr + ((s - 1) * vocab) as u64 * 4).p(pv).p(pi).p(0).p(0).p(self.otick.addr).u(self.hp.vocab_used as u32).u(crate::engine::TOPK_WGS);
                rec.dispatch(g, &p0, &push0, (crate::engine::TOPK_WGS, 1, 1));
                let p1 = g.pipe("topk", &[1])?;
                let push1 = Push::new().p(0).p(pv).p(pi).p(self.dids_val.addr + ((s - 1) * TOPK) as u64 * 4).p(self.dids_dev.addr + ((s - 1) * TOPK) as u64 * 4).p(self.otick.addr).u(0).u(crate::engine::TOPK_WGS);
                rec.dispatch(g, &p1, &push1, (1, 1, 1));
            }
        }
        if a <= 7 && 7 < b {
            rec.copy(g, &self.dids_dev, &self.dids, DBLOCK * TOPK * 4);
        }
        Ok(())
    }


    /// DFlash-2 round (plan §5.5): one command buffer, cached by `(w, dev)`; all dynamic values live in
    /// spec_ctl / dtick / sel_ctl so the same CB replays for every round and width.
    fn record_dflash2(&self, c: &Card, hp: &crate::model::Hp, emu: bool, rec: &mut Rec) -> Result<()> {
        let g = &c.g;
        let k8 = K { emu, prof: false, c, hp, tick: self.dtick.addr, n: DBLOCK, multi: false, spec: 0, maxkeys: (0, 0), sparse: false, qsa: false, qsa_chain: false, qsa_union: false, qsa_union8: false, arms: 0, runs1: true, nrun: 1, chunk_keyed: false };
        // Rewind the TARGET model's 48-layer conv states after partial acceptance (same as DSpark group 0).
        self.rewind(c, rec, g)?;
        // MODE 3: row 0 = norm(anchor embedding), rows 1..7 = the constant mask embedding.
        if let Some(tab) = c.emb_tab.as_ref() {
            let prep = g.pipe("dspark_handoff", &[3])?;
            let push = Push::new()
                .p(tab.addr).p(self.cur.addr).p(c.w.globals["token_embd_norm.weight"].addr).p(self.mask_emb.addr)
                .p(0).p(self.ctl.addr).p(0).p(0).p(self.dtick.addr)
                .u(self.hp.vocab_used as u32).u(c.emb_row_bytes as u32).u(0).f(self.hp.eps);
            assert_eq!(push.0.len(), 88, "dspark_handoff H3 push layout");
            rec.dispatch(g, &prep, &push, (1, 1, 1));
        }
        let pc0 = g.pipe("dflash2_conv", &[])?;
        let conv = |rec: &mut Rec, x: u64, y: u64, base: &Tensor, mode: u32| {
            let push = Push::new().p(x).p(self.conv_delta.addr).p(base.addr).p(y)
                .u(D as u32).u((D / 16) as u32).u(16).u(mode);
            rec.dispatch(g, &pc0, &push, (D.div_ceil(256) as u32, DBLOCK as u32, 1));
        };
        let pn = g.pipe("dspark_nr", &[])?;
        let pa = g.pipe("dspark_attn", &[crate::engine::dspark_f16s(), self.hp.qh as u32])?;
        let pb = g.pipe("dspark_merge", &[self.hp.qh as u32])?;
        let scale = 1.0f32 / 128.0f32.sqrt();
        // Barrier groups (decode wave 8): members of each group are RAW/WAR/WAW-free (pairwise-disjoint
        // writes, reads only of buffers no member writes, no copy reading a member's write, no indirect
        // dispatch), so only the end-of-group barrier orders them; -22 barriers per round.
        // AUX_NO_GROUP=df2_qkv,df2_nr,df2_gu,df2_copy re-enables per-command barriers for the A/B.
        for il in 0..self.hp.n_layer {
            k8.rmsnorm(rec, self.cur.addr, self.xn.addr, Some(self.blk(il, "attn_norm")), D)?;
            k8.mmv(rec, self.blk(il, "attn_conv.weight"), self.xn.addr, self.conv_delta.addr, false)?;
            conv(rec, self.xn.addr, self.xn2.addr, self.blk(il, "attn_conv_base.weight"), 0);
            // df2_qkv: all three read xn2, write disjoint q/k/v
            rec.group_begin_t("df2_qkv");
            k8.mmv_l(rec, self.blk(il, "attn_q.weight"), self.xn2.addr, self.q.addr, false, "df2_q")?;
            k8.mmv_l(rec, self.blk(il, "attn_k.weight"), self.xn2.addr, self.k.addr, false, "df2_k")?;
            k8.mmv_l(rec, self.blk(il, "attn_v.weight"), self.xn2.addr, self.v.addr, false, "df2_v")?;
            rec.group_end(g);
            // df2_nr: in-place q and in-place k, disjoint buffers, ctl read-only; the indirect attention
            // (group_end emits its barrier) and its args stay outside the group
            rec.group_begin_t("df2_nr");
            let push = Push::new().p(self.q.addr).p(self.blk(il, "attn_q_norm.weight").addr).p(self.ctl.addr)
                .u((128 * 8 * self.hp.qh) as u32).f(self.hp.eps).f(ROPE_EXP_1E4);
            rec.dispatch(g, &pn, &push, (DBLOCK as u32, (8 * self.hp.qh) as u32, 1));
            let push = Push::new().p(self.k.addr).p(self.blk(il, "attn_k_norm.weight").addr).p(self.ctl.addr)
                .u(1024).f(self.hp.eps).f(ROPE_EXP_1E4);
            rec.dispatch(g, &pn, &push, (DBLOCK as u32, 8, 1));
            rec.group_end(g);
            let push = Push::new().p(self.q.addr).p(self.kvk(il)).p(self.kvv(il)).p(self.k.addr).p(self.v.addr)
                .p(self.part.addr).p(self.ctl.addr).u(1).u(1).u(self.hp.ring_cells as u32).f(scale).u(self.hp.window as u32);
            rec.dispatch_indirect(g, &pa, &push, &self.dtick.sub(48, 12));
            let push = Push::new().p(self.part.addr).p(self.q.addr).p(self.ctl.addr).u(1);
            rec.dispatch(g, &pb, &push, (DBLOCK as u32, (8 * self.hp.qh) as u32, 1));
            k8.mmv_l(rec, self.blk(il, "attn_output.weight"), self.q.addr, self.opre.addr, false, "df2_o")?;
            // MODE 3: side-1 conv + residual add into cur in one dispatch (was conv mode 1 + ew mode 1);
            // bit-identical: IEEE-754 addition is commutative over the same conv value and cur
            conv(rec, self.opre.addr, self.cur.addr, self.blk(il, "attn_conv_base.weight"), 3);
            k8.rmsnorm(rec, self.cur.addr, self.xn.addr, Some(self.blk(il, "ffn_norm")), D)?;
            k8.mmv(rec, self.blk(il, "ffn_conv.weight"), self.xn.addr, self.conv_delta.addr, false)?;
            conv(rec, self.xn.addr, self.xn2.addr, self.blk(il, "ffn_conv_base.weight"), 0);
            // df2_gu: both read xn2, write disjoint gu/gup; dspark_act reads both - outside, after group_end
            rec.group_begin_t("df2_gu");
            k8.mmv_l(rec, self.blk(il, "ffn_gate.weight"), self.xn2.addr, self.gu.addr, false, "df2_gu")?;
            k8.mmv_l(rec, self.blk(il, "ffn_up.weight"), self.xn2.addr, self.gup.addr, false, "df2_gu")?;
            rec.group_end(g);
            let pag = g.pipe("dspark_act", &[])?;
            let push = Push::new().p(self.gu.addr).p(self.gup.addr).p(self.act.addr).u(DFF2 as u32);
            rec.dispatch(g, &pag, &push, ((DFF2 / 256) as u32, DBLOCK as u32, 1));
            k8.mmv_l(rec, self.blk(il, "ffn_down.weight"), self.act.addr, self.xn.addr, false, "df2_down")?;
            conv(rec, self.xn.addr, self.cur.addr, self.blk(il, "ffn_conv_base.weight"), 3);
        }
        k8.rmsnorm(rec, self.cur.addr, self.hcorr.addr, Some(self.w("output_norm.weight")), D)?;
        // Raw logits: the target head has no fused softcap on this path (§3.6).
        let vocab = c.w.globals["output.weight"].rows();
        k8.mmv(rec, &c.w.globals["output.weight"], self.hcorr.addr, c.mb[0].logits_dev.addr, false)?;
        let pv = c.bufs.topk_p.addr;
        let pi = pv + (crate::engine::NOUT * crate::engine::TOPK_WGS as usize * TOPK * 4) as u64;
        let p0 = g.pipe("topk", &[0])?;
        let push0 = Push::new().p(c.mb[0].logits_dev.addr).p(pv).p(pi).p(0).p(0).p(self.dtick.addr)
            .u(self.hp.vocab_used as u32).u(crate::engine::TOPK_WGS).u(vocab as u32);
        rec.dispatch(g, &p0, &push0, (crate::engine::TOPK_WGS, DBLOCK as u32, 1));
        let p1 = g.pipe("topk", &[1])?;
        let push1 = Push::new().p(0).p(pv).p(pi).p(self.dids_val.addr).p(self.cand_dev.addr).p(self.dtick.addr)
            .u(0).u(crate::engine::TOPK_WGS);
        rec.dispatch(g, &p1, &push1, (1, DBLOCK as u32, 1));
        k8.mmv_l(rec, self.w("selector.hidden.weight"), self.hcorr.addr, self.hsel.addr, false, "df2_hsel")?;
        let ps = g.pipe("dflash2_select", &[])?;
        let push = Push::new().p(self.cand_dev.addr).p(self.dids_val.addr).p(self.hsel.addr)
            .p(self.w("selector.predecessor.weight").addr).p(self.w("selector.successor.weight").addr)
            .p(self.sel_ctl.addr).p(self.dids_dev.addr).p(self.out_q.addr).p(self.out_idx.addr)
            .u(self.hp.softcap as u32).u(self.hp.selector_rank as u32).u(dflash2_topk() as u32).u(7);
        assert_eq!(push.0.len(), 88, "dflash2_select push layout");
        rec.dispatch(g, &ps, &push, (1, 1, 1));
        // df2_copy: disjoint (src, dst) pairs; the sources were written by the selector above, whose
        // trailing barrier (pending) covers the group's first copy
        rec.group_begin_t("df2_copy");
        rec.copy(g, &self.dids_dev, &self.dids, DBLOCK * TOPK * 4);
        rec.copy(g, &self.cand_dev, &self.cand_rb, DBLOCK * TOPK * 4);
        rec.copy(g, &self.out_q, &self.out_q_rb, (7 * 32 + 8) * 4);
        rec.group_end(g);
        Ok(())
    }

    /// One chain stage (MODE spec const), grid per mode.
    fn chain(&self, rec: &mut Rec, g: &Gpu, mode: u32, step: usize) -> Result<()> {
        let p = g.pipe("dspark_chain", &[mode])?;
        let prev = if step <= 1 { self.dids_dev.addr } else { self.dids_dev.addr + ((step - 2) * TOPK) as u64 * 4 };
        let push = Push::new()
            .p(self.state.addr)
            .p(prev)
            .p(self.w("markov_w1.weight").addr)
            .p(self.cur.addr)
            .p(self.frnn.addr)
            .p(match mode {
                1 => self.joint_in.addr,
                2 => self.joint_out.addr,
                4 => self.w("mask_embd.weight").addr,
                _ => self.joint_in.addr,
            })
            .p(self.latent.addr)
            .p(self.corr.addr)
            .p(self.hcorr.addr)
            .p(self.ctl.addr)
            .p(self.w.get("joint_proj.bias").map_or(self.frnn.addr, |t| t.addr))
            .p(self.w.get("dspark_hidden_out.bias").map_or(self.frnn.addr, |t| t.addr))
            .u(D as u32)
            .u(DRANK as u32)
            .u(step as u32);
        let grid = match mode {
            0 | 1 | 2 | 5 => (1, 1, 1),
            3 => (D.div_ceil(256) as u32, 1, 1),
            _ => (7, D.div_ceil(256) as u32, 1), // mode 4: mask rows 1..7
        };
        rec.dispatch(g, &p, &push, grid);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_threshold_selects_longest_confident_prefix() {
        let confs = [0.9f32, 0.9, 0.9];
        assert_eq!(adaptive_w_select(&confs, 7, &AdaptiveMode::Off), 7);
        assert_eq!(adaptive_w_select(&confs, 7, &AdaptiveMode::Threshold(0.45)), 3);
        assert_eq!(adaptive_w_select(&confs, 7, &AdaptiveMode::Threshold(0.8)), 2);
        assert_eq!(adaptive_w_select(&confs, 7, &AdaptiveMode::Threshold(0.95)), 1);
        // one low-confidence slot never drops below the single draft row
        assert_eq!(adaptive_w_select(&[0.01], 7, &AdaptiveMode::Threshold(0.45)), 1);
        assert_eq!(adaptive_w_select(&confs, 0, &AdaptiveMode::Threshold(0.45)), 0);
    }

    #[test]
    fn adaptive_util_trades_expected_tokens_for_step_cost() {
        let confs = [0.95f32, 0.95, 0.95];
        let flat = [1f32; 8];
        assert_eq!(adaptive_w_select(&confs, 7, &AdaptiveMode::Util(flat)), 3);
        assert_eq!(adaptive_w_select(&confs, 2, &AdaptiveMode::Util(flat)), 2);
        // a steep W=2 cost makes the one-draft round win despite higher acceptance
        let steep = [1f32, 1.1, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0];
        assert_eq!(adaptive_w_select(&confs, 3, &AdaptiveMode::Util(steep)), 1);
        // cost[0] is never consulted, and w is clamped to confs.len()
        let zero = [0.01f32, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        assert_eq!(adaptive_w_select(&[0.9, 0.9], 7, &AdaptiveMode::Util(zero)), 2);
    }

    #[test]
    fn adaptive_mode_parses_env_values() {
        assert_eq!(parse_adaptive_mode("0"), AdaptiveMode::Off);
        assert_eq!(parse_adaptive_mode("off"), AdaptiveMode::Off);
        assert_eq!(parse_adaptive_mode("false"), AdaptiveMode::Off);
        assert_eq!(parse_adaptive_mode("1"), AdaptiveMode::Threshold(0.45));
        assert_eq!(parse_adaptive_mode("TRUE"), AdaptiveMode::Threshold(0.45));
        assert_eq!(parse_adaptive_mode("0.45"), AdaptiveMode::Threshold(0.45));
        assert_eq!(parse_adaptive_mode("util"), AdaptiveMode::Util(UTIL_COST_DEFAULT));
        assert_eq!(parse_adaptive_mode("util:1,2,3,4,5,6,7,8"),
            AdaptiveMode::Util([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]));
        assert_eq!(parse_adaptive_mode("util:1,2,3"), AdaptiveMode::Off);
        assert_eq!(parse_adaptive_mode("1.5"), AdaptiveMode::Off);
    }

    #[test]
    fn dflash2_topk_is_clamped() {
        assert!(dflash2_topk() >= 1 && dflash2_topk() <= 32);
    }
}
