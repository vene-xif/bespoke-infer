//! DSpark / 2DSD / DFlash-2 speculative drafters (LOG L-006). A `dflash`-arch drafter GGUF loads for the Inkling 2
//! target; one 8-row draft block runs per decode step from the target's captured taps, and the target verifies
//! 1+W rows in one pass (lossless: the committed stream is bit-identical to W=0).
//! - stock DSpark: 3 layers, 4-tap softmax mix, RNN chain head, 1024 window + one linear KV plane.
//! - 2DSD: 5 layers, raw 5-tap concat, vanilla Markov head, linear KV planes.
//! - DFlash-2: 5 layers, all 2112-cell rings (2048 window), grouped dynamic conv inside both residual
//!   branches, the target's raw output head, top-32 (configurable, default 32) and a rank-256 selector with an
//!   after-correction softcap
//!   (plan `docs/plans/inkling2-dflash2.md`). No linear plane, no dctx cap.
//! - DFly2-KV: 3 layers, Inkling-2 sheared relative bias + gate/sink + log-scaled full layer, target KV
//!   read-only (SWA rings 17/19, QSA full slot 3), 8-row ephemeral scratch, ZERO persistent draft state.
//!   An optional dense full-slot read (`CHERRY_DFLY2KV_DENSE_GLOBAL`, off by default) trades VRAM for
//!   context coverage; a round whose QSA selection row is invalid falls back to it only while it
//!   costs nothing extra (`dfly2kv_dense_round`).


use crate::engine::{Card, K, D, NMAX, TOPK};
use crate::gpu::{Arena, Gpu, Place, Push, Rec, Slice};
use anyhow::{bail, ensure, Context, Result};
use bespoke_sdk_weights::gguf::{GgmlType, Gguf, Meta};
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
pub const DFLY2KV_FF: usize = 8192; // correction SwiGLU width (converter `corr.*_proj`)
pub const DFLY2KV_SCRATCH: usize = 2 * DBLOCK * DBLOCK * 128 * 4; // 64 KiB: k_d/v_d + blk_k/blk_v
/// Target engine visit slots [20,23,22] (SWA / full / SWA) and their engine `Kind` ids:
/// visit(20) = Swa(17), visit(23) = Full(3), visit(22) = Swa(19). These are the ids the
/// DFly2-KV shaders hardcode as LAYER_IDX 17/19 (rings) and 3 (full slot / tail / sealed word).
pub const DFLY2KV_SLOTS: [usize; 3] = [20, 23, 22];
pub const DFLY2KV_SWA_RINGS: [usize; 2] = [17, 19];
pub const DFLY2KV_FULL_SLOT: usize = 3;
/// 256-key context chunks: 4 cover the 1024 SWA window; QSA needs ceil((4*kblk + qw + 31)/256).
pub const DFLY2KV_NCTX_SWA: usize = 4;
/// `dfly2kv_attn.comp`'s SWA window (DF_WIN): keys are exactly [max(0, p0-1023), p0).
pub const DFLY2KV_WIN: usize = 1024;
/// Draft rows per attention workgroup: 1 for the f16 SWA ring (3 pairs, 4 WGs/CU), 4 for the
/// KVarN QSA slot (12 pairs, 2 WGs/CU - K decode is the expensive side there).
pub const DFLY2KV_RWG_SWA: usize = 1;
pub const DFLY2KV_RWG_QSA: usize = 4;
/// `dfly2kv_attn.comp`'s `sel[]` row capacity (`DF_QSA_ROWS`); the host must not hand it a row index
/// outside this, and `qsa.rs::QSA_ROWS` is the allocation. A build-time failure beats a silent OOB.
const _: () = assert!(crate::qsa::QSA_ROWS == 32, "dfly2kv_attn.comp DF_QSA_ROWS must be 32");
/// `dfly2kv_corr` MODE 2 workgroups per query head: each owns `128/DSPLIT` output dims and runs the
/// same ascending-`u` sum, so a split never re-associates a float (24 or 96 WGs over 80 CUs).
/// Forced to 1 when the target SWA ring's V is rotated (B4: the inverse FWHT spans all 128 dims).
pub const DFLY2KV_CORR_DSPLIT: usize = 4;
/// Per-pipe chunk bound (`NCTX` spec constant, sizes `part`). The shader aligns the QSA window start
/// down to a 32-key boundary, so the live range is `4*kblk + qw + (0..31)` keys, not `4*kblk + qw`.
pub fn dfly2kv_nctx_qsa(kblk: usize, qw: usize) -> usize { (4 * kblk + qw + 31).div_ceil(256) }
/// Context chunks (intra chunk excluded) the SWA pipeline reads at this `p0`.
pub fn dfly2kv_nch_swa(pos0: usize) -> usize {
    let lo = pos0.saturating_sub(DFLY2KV_WIN - 1);
    (pos0 - lo + 255) / 256
}
/// Context chunks the QSA pipeline reads at this `p0`. The shader walks `4*nsel` selected-block
/// slots (`nsel <= min(kblk, ncand)`, `qsa_sel.comp`'s budget) plus the exact window
/// `[kme, p0)`, `kme = (p0-qw) & ~31`; `exqw` selects `ncand = kme/4` (window blocks excluded) vs
/// the legacy full row `p0/4`. Both are upper bounds, so `grid.x = nch+1` never drops a key.
/// `dfly2kv_attn.comp` forces `nsel = 0` when `kme == 0`, when the round is dense (B3) or when the
/// host's `sel[]` row is invalid (B1: a prefill / short-dense pass wrote none), so `ncand = 0` is
/// exact there.
pub fn dfly2kv_nch_qsa(pos0: usize, kblk: usize, qw: usize, exqw: bool) -> usize {
    let kme = if pos0 > qw { (pos0 - qw) & !31 } else { 0 };
    let ncand = if exqw { (kme / 4).min(kblk) } else { (pos0 / 4).min(kblk) };
    (4 * ncand + (pos0 - kme) + 255) / 256
}

/// B3: context chunks a dense full-slot round reads at `pos0` (`[0, p0)`, the intra chunk is c == nch).
pub fn dfly2kv_nch_dense(pos0: usize) -> usize { pos0.div_ceil(256) }

/// B3: the one `NCTX` bound behind `dfly2kv_attn` / `dfly2kv_merge` and the `part` scratch size:
/// the sparse fan-out bound, raised by the dense cap. `dense_chunks == 0` (the default) reproduces
/// the previous allocation exactly, so the dense feature costs zero VRAM unless enabled.
pub fn dfly2kv_nctx_bound(kblk: usize, qw: usize, dense_chunks: usize) -> usize {
    dfly2kv_nctx_qsa(kblk, qw).max(dense_chunks)
}

/// B3 dense cap in tokens: 32768 is the design bound (129 chunks, ~12.3 MiB `part`; 262144 would
/// need 102 MiB and a 1025-chunk serial merge fold - rejected).
pub const DFLY2KV_DENSE_CAP: usize = 32768;

/// `CHERRY_DFLY2KV_DENSE_GLOBAL`: `0` / unset = off, `1` = dense full-slot rounds up to
/// [`DFLY2KV_DENSE_CAP`], `N` = up to N tokens (clamped to the cap).
pub fn dfly2kv_dense_max() -> usize {
    match std::env::var("CHERRY_DFLY2KV_DENSE_GLOBAL") {
        Ok(v) => match v.trim() {
            "" | "0" => 0,
            "1" => DFLY2KV_DENSE_CAP,
            s => s.parse::<usize>().map_or(0, |n| n.min(DFLY2KV_DENSE_CAP)),
        },
        Err(_) => 0,
    }
}

/// Chunks the dense cap can ever need (0 when the feature is off).
pub fn dfly2kv_dense_chunks() -> usize { dfly2kv_nch_dense(dfly2kv_dense_max()) }

/// B3 + B1 fallback: whether this draft round reads the full slot densely. `dense_max > 0` enables
/// it per round below the cap. An invalid selection row (a prefill / short-dense target pass wrote
/// no `sel[]`) must not silently drop the remote `[0, kme)` keys, so the round goes dense instead
/// while every block below the window still fits the sparse fan-out budget
/// (`pos0 <= qw + 4*k_full + 31`): there `dfly2kv_nch_dense(pos0) <= dfly2kv_nctx_bound` holds, so
/// the fallback allocates nothing extra.
pub fn dfly2kv_dense_round(pos0: usize, dense_max: usize, srow: u32, qw: usize, k_full: usize) -> bool {
    let dense_on = dense_max > 0 && pos0 <= dense_max;
    let free_band = pos0 <= qw + 4 * k_full + 31;
    dense_on || (srow == u32::MAX && free_band)
}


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
/// B1: sel[] row of the last committed target row, or `u32::MAX` when that pass did not run the
/// QSA score/select chain (prefill / short-dense / disarmed). Never the tap row (SPEC_FROW).
pub const SPEC_SELROW: usize = 8;
/// B3: word 9 flags; bit 0 = this round reads the full slot densely (`[0, p0)`).
pub const SPEC_FLAGS: usize = 9;
pub const SPEC_FLAGS_DENSE: u32 = 1;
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
    Dfly2Kv,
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
    /// DFly2-KV only: layer-local ids, relative-bias geometry and log-scaling hyperparams.
    pub local_layers: Vec<usize>,
    pub d_rel: usize,
    pub rel_extent: usize,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub log_alpha: f32,
    pub log_floor: usize,
    pub correction_intermediate: usize,
    pub block_gated: bool,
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
    /// DFly2-KV-only scratch; None (zero bytes) for every other drafter kind.
    pub dfly2kv: Option<Dfly2KvBufs>,

}

/// All DFly2-KV scratch is ephemeral: 64 KiB of in-block K/V plus one round's projections/partials.
/// No KV plane, no conv state, no QSA appends, no snapshot. `desc` is a boot-stable BAR table of the
/// correction shader's device addresses, rewritten per round (only the pointer is pushed).
pub struct Dfly2KvBufs {
    pub mask: Slice,    // [D] f32 trained mask_embedding
    pub tau: Slice,     // [8] f32 BAR
    pub desc: Slice,    // 35 u64 device addresses (dfly2kv_corr)
    pub qraw: Slice,    // [8][24][128] f32
    pub rraw: Slice,    // [8][24][16] f32
    pub kdraw: Slice,   // [8][8][128] f32
    pub vdraw: Slice,   // [8][8][128] f32
    pub r: Slice,       // [8][24][16] f32 clipped r
    pub kd: Slice,      // [8][8][128] f32 clipped k_d
    pub proj: Slice,    // [8][24][128] f32 gated projection fed to wo_ud
    pub vd: Slice,      // [8][8][128] f32 unit-normed v_d
    pub gate: Slice,    // [8][24][128] f32 attention gate
    pub sink: Slice,    // [8][24] f32
    pub rel: Slice,     // [24][8][1024] f32
    pub gb: Slice,      // [8][24] f32 block gate
    pub ctx: Slice,     // [24][128] f32 correction context read
    pub inp: Slice,     // [8][4608] f32 hidden/embed concat
    pub bk: Slice,      // [8][8][128] f32 ephemeral blk_k
    pub bv: Slice,      // [8][8][128] f32 ephemeral blk_v
    pub vals: Slice,    // [8][32] f32 top-32 logits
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

/// DFly2-KV CPU metadata oracle (spec §3.3 / §4.1). Pure: no GPU, no allocations from the card arenas,
/// so the loader and the CPU tests read the exact same validated hyperparameters.
pub fn draft_kind_from_variant(variant: &str) -> Result<DraftKind> {
    match variant {
        "dspark" => Ok(DraftKind::Dspark),
        "2dsd" => Ok(DraftKind::TwoDsd),
        "dflash2" => Ok(DraftKind::Dflash2),
        "dfly2kv" => Ok(DraftKind::Dfly2Kv),
        _ => bail!("unknown dflash.variant {variant:?}"),
    }
}

fn arr_u(gguf: &Gguf, key: &str) -> Result<Vec<usize>> {
    match gguf.meta.get(key) {
        Some(Meta::Arr(v)) => Ok(v.iter().map(|m| m.as_u64().unwrap_or(0) as usize).collect()),
        Some(m) => Ok(vec![m.as_u64().unwrap_or(0) as usize]),
        None => bail!("GGUF key {key}"),
    }
}

fn arr_bool(gguf: &Gguf, key: &str) -> Result<Vec<bool>> {
    match gguf.meta.get(key) {
        Some(Meta::Arr(v)) => Ok(v.iter().map(|m| matches!(m, Meta::Bool(true))).collect()),
        Some(Meta::Bool(v)) => Ok(vec![*v]),
        _ => bail!("GGUF key {key}"),
    }
}

fn bool_meta(gguf: &Gguf, key: &str) -> Result<bool> {
    match gguf.meta.get(key) {
        Some(Meta::Bool(v)) => Ok(*v),
        _ => bail!("GGUF key {key}"),
    }
}

pub fn dfly2kv_hp_from_gguf(gguf: &Gguf) -> Result<DraftHp> {
    ensure!(gguf.arch().unwrap_or("") == "dflash", "DFly2-KV: not a dflash GGUF");
    let gk = |s: &str| format!("dflash.{s}");
    let u = |s: &str| gguf.meta_u64(&gk(s)).map(|v| v as usize).with_context(|| format!("GGUF key {}", gk(s)));
    let f = |s: &str| gguf.meta_f64(&gk(s)).map(|v| v as f32).with_context(|| format!("GGUF key {}", gk(s)));
    let hp = DraftHp {
        n_layer: u("block_count")?,
        ff: u("feed_forward_length")?,
        rank: 0,
        block: u("block_size")?,
        vocab: u("vocab_size")?,
        vocab_used: u("vocab_size_unpadded")?,
        swa: arr_bool(gguf, &gk("attention.sliding_window_pattern"))?,
        window: u("attention.sliding_window")?,
        eps: f("attention.layer_norm_rms_epsilon")?,
        target_layers: arr_u(gguf, &gk("target_layers"))?,
        kind: DraftKind::Dfly2Kv,
        qh: u("attention.head_count")? / u("attention.head_count_kv")?,
        ring_cells: 0,
        selector_rank: 0,
        selector_top_k: 0,
        softcap: f("final_logit_softcapping")?,
        mask_token: 0, // the trained mask_embedding replaces a token lookup
        rope_base: 0.0,
        local_layers: arr_u(gguf, &gk("local_layers"))?,
        d_rel: u("d_rel")?,
        rel_extent: u("rel_extent")?,
        qk_clip: f("qk_clip")?,
        rel_clip: f("rel_clip")?,
        log_alpha: f("log_scale_alpha")?,
        log_floor: u("log_scale_n_floor")?,
        correction_intermediate: D,
        block_gated: bool_meta(gguf, &gk("block_gated"))?,
    };
    // Every value here is load-bearing: a wrong target slot or window changes which KV the shader reads.
    ensure!(
        hp.n_layer == 3 && hp.ff == DFLY2KV_FF && hp.block == DBLOCK
            && hp.vocab == 201024 && hp.vocab_used == 200058 && hp.window == 1024
            && hp.swa == [true, false, true] && hp.target_layers == DFLY2KV_SLOTS
            && hp.local_layers == [0, 2] && hp.qh == 3 && hp.d_rel == 16 && hp.rel_extent == 1024
            && hp.log_floor == 8192 && hp.correction_intermediate == D && hp.block_gated
            && (hp.eps - 1e-6).abs() < 1e-8 && (hp.softcap - 30.0).abs() < 1e-4
            && (hp.qk_clip - 16.0f32 * 2.0f32.sqrt()).abs() < 1e-4 && (hp.rel_clip - 8.0).abs() < 1e-4
            && (hp.log_alpha - 0.1).abs() < 1e-5,
        "unexpected DFly2-KV drafter shape {hp:?}"
    );
    ensure!(
        u("embedding_length")? == D && u("attention.head_count")? == 24 && u("attention.head_count_kv")? == 8
            && u("attention.key_length")? == 128 && u("attention.value_length")? == 128
            && bool_meta(gguf, &gk("mtp_fusion"))? && bool_meta(gguf, &gk("hidden_correction"))?
            && bool_meta(gguf, &gk("attentive_correction"))? && bool_meta(gguf, &gk("correction_is_local"))?
            && !bool_meta(gguf, &gk("causal_draft"))?,
        "unexpected DFly2-KV metadata"
    );
    Ok(hp)
}

const DF_ANY_LINEAR: u32 = u32::MAX; // Q8_0 ("high") or IQ4_NL ("none") converter tier

/// Exact converter tensor inventory (71 names, GGUF dims fastest-first, format class).
pub fn dfly2kv_tensor_spec() -> Vec<(String, Vec<usize>, u32)> {
    let mut s: Vec<(String, Vec<usize>, u32)> = vec![
        ("mask_embedding".into(), vec![D], 0),
        ("mtp.enorm.weight".into(), vec![D], 0), ("mtp.hnorm.weight".into(), vec![D], 0),
        ("mtp.gate.weight".into(), vec![D], 0), ("mtp.eh_proj.weight".into(), vec![2 * D, D], DF_ANY_LINEAR),
    ];
    for il in 0..3 {
        let b = |n: &str| -> String { format!("blk.{il}.{n}") };
        s.push((b("attn_norm.weight"), vec![D], 0));
        s.push((b("ffn_norm.weight"), vec![D], 0));
        for (n, dims) in [
            ("attn_q.weight", vec![D, 3072]), ("attn_r.weight", vec![D, 384]),
            ("attn_gate.weight", vec![D, 3072]), ("attn_sink.weight", vec![D, 24]),
            ("attn_k.weight", vec![D, 1024]), ("attn_v.weight", vec![D, 1024]),
            ("attn_output.weight", vec![3072, D]),
            ("ffn_gate.weight", vec![D, DFLY2KV_FF]), ("ffn_up.weight", vec![D, DFLY2KV_FF]),
            ("ffn_down.weight", vec![DFLY2KV_FF, D]),
        ] {
            s.push((b(n), dims, DF_ANY_LINEAR));
        }
        for (n, dims) in [
            ("attn_q_scale.weight", vec![128, 24]), ("attn_r_scale.weight", vec![16, 24]),
            ("attn_rel_proj.weight", vec![1024, 16]), ("intra_rel_bias.weight", vec![31, 24]),
        ] {
            s.push((b(n), dims, 0));
        }
    }
    s.push(("output_norm.weight".into(), vec![D], 0));
    s.push(("corr.hidden_norm.weight".into(), vec![D], 0));
    s.push(("corr.embed_norm.weight".into(), vec![D], 0));
    for (n, dims) in [
        ("corr.gate_proj.weight", vec![2 * D, D]), ("corr.up_proj.weight", vec![2 * D, D]),
        ("corr.down_proj.weight", vec![D, D]), ("corr.attn_q_in.weight", vec![2 * D, 3072]),
        ("corr.attn_r_in.weight", vec![2 * D, 384]), ("corr.attn_o.weight", vec![3072, D]),
        ("corr.attn_k_blk.weight", vec![2 * D, 1024]), ("corr.attn_v_blk.weight", vec![2 * D, 1024]),
        ("corr.block_gate.weight", vec![2 * D, 24]),
    ] {
        s.push((n.into(), dims, DF_ANY_LINEAR));
    }
    for (n, dims) in [
        ("corr.attn_q_scale.weight", vec![128, 24]), ("corr.attn_r_scale.weight", vec![16, 24]),
        ("corr.attn_rel_proj.weight", vec![1024, 16]), ("corr.block_sink.weight", vec![24]),
        ("corr.block_rel_bias.weight", vec![16, 24]), ("corr.block_gate_bias.weight", vec![16, 24]),
    ] {
        s.push((n.into(), dims, 0));
    }
    s
}

pub fn dfly2kv_validate_tensors(gguf: &Gguf) -> Result<()> {
    let spec = dfly2kv_tensor_spec();
    ensure!(spec.len() == 71, "DFly2-KV spec has {} tensors, want 71", spec.len());
    ensure!(gguf.tensors.len() == 71, "DFly2-KV GGUF has {} tensors, want 71", gguf.tensors.len());
    for (name, dims, fmt) in &spec {
        let info = gguf.info(name).with_context(|| format!("DFly2-KV GGUF lacks {name}"))?;
        ensure!(info.dims == *dims, "DFly2-KV tensor {name} dims {:?}, want {:?}", info.dims, dims);
        let got = fmt_of(info.ty)?;
        ensure!(*fmt == DF_ANY_LINEAR || got == *fmt, "DFly2-KV tensor {name} fmt {got}, want {fmt}");
    }
    Ok(())
}

/// Shape gate for the optional shortlist head: `weight [D, K]` and `vocab_map [K]`. Pure so the
/// unit test covers the K/stride invariants without a GPU or a GGUF fixture.
fn dfly2kv_lm_head_k(w_dims: &[usize], map_dims: &[usize], vocab: usize) -> Result<usize> {
    ensure!(w_dims.len() == 2 && w_dims[0] == D, "draft_lm_head.weight dims {w_dims:?}, want [{D}, K]");
    let k = w_dims[1];
    ensure!(map_dims.len() == 1 && map_dims[0] == k, "draft_lm_head.vocab_map dims {map_dims:?}, want [{k}]");
    ensure!(k % 256 == 0, "draft_lm_head K {k} is not a multiple of 256");
    ensure!(k <= vocab, "draft_lm_head K {k} exceeds the target vocab {vocab}");
    // topk.comp stage 0 scans 13 x 256 entries per thread over TOPK_WGS slices.
    ensure!(
        k.div_ceil(crate::engine::TOPK_WGS as usize) <= 13 * 256,
        "draft_lm_head K {k} exceeds the topk stage-0 coverage"
    );
    Ok(k)
}

/// Strictly increasing, unique ids below the unpadded vocab. The words are stored as raw u32; the
/// shipped files use I32 (type 26), and the design's F32 map type is byte-identical.
fn dfly2kv_vocab_map_check(raw: &[u8], k: usize, vocab_used: usize) -> Result<()> {
    ensure!(raw.len() == k * 4, "draft_lm_head.vocab_map has {} B, want {}", raw.len(), k * 4);
    let mut prev = None;
    for (i, c) in raw.chunks_exact(4).enumerate() {
        let id = u32::from_le_bytes(c.try_into().unwrap()) as usize;
        ensure!(id < vocab_used, "draft_lm_head.vocab_map[{i}] = {id} is >= vocab_used {vocab_used}");
        if let Some(p) = prev {
            ensure!(id > p, "draft_lm_head.vocab_map[{i}] = {id} is not strictly increasing");
        }
        prev = Some(id);
    }
    Ok(())
}

/// GGUF bytes per 256-dim block of the shortlist-head weight types the Q8_1 dot4 kernels decode
/// (fmt 3/4/5). Any other type falls off `mmv_l_q4`'s gate and loses the fast Stage-C GEMV.
fn dfly2kv_lm_head_block(ty: GgmlType) -> Option<usize> {
    match ty {
        GgmlType::Q4_K => Some(144),
        GgmlType::Q5_K => Some(176),
        GgmlType::Q6_K => Some(210),
        _ => None,
    }
}

/// Validate the separate two-tensor `draft_lm_head` GGUF (Q4_K / Q5_K / Q6_K `[D, K]` + I32 `[K]`)
/// and return K.
pub fn dfly2kv_validate_lm_head(gguf: &Gguf, vocab: usize, vocab_used: usize) -> Result<usize> {
    ensure!(
        gguf.tensors.len() == 2
            && gguf.tensors.keys().all(|n| n == "draft_lm_head.weight" || n == "draft_lm_head.vocab_map"),
        "draft_lm_head GGUF has {:?}, want exactly draft_lm_head.weight + draft_lm_head.vocab_map",
        gguf.tensors.keys().collect::<Vec<_>>()
    );
    let w = gguf.info("draft_lm_head.weight")?;
    let m = gguf.info("draft_lm_head.vocab_map")?;
    let bb = dfly2kv_lm_head_block(w.ty)
        .with_context(|| format!("draft_lm_head.weight type {:?}, want Q4_K, Q5_K or Q6_K", w.ty))?;
    ensure!(matches!(m.ty, GgmlType::I32 | GgmlType::F32), "draft_lm_head.vocab_map type {:?}, want I32", m.ty);
    let k = dfly2kv_lm_head_k(&w.dims, &m.dims, vocab)?;
    ensure!(w.row_bytes() == D / 256 * bb, "draft_lm_head.weight row bytes {}, want {}", w.row_bytes(), D / 256 * bb);
    ensure!(w.nbytes == k * w.row_bytes(), "draft_lm_head.weight bytes {}, want {}", w.nbytes, k * w.row_bytes());
    ensure!(m.nbytes == 4 * k, "draft_lm_head.vocab_map bytes {}, want {}", m.nbytes, 4 * k);
    dfly2kv_vocab_map_check(gguf.bytes("draft_lm_head.vocab_map")?, k, vocab_used)?;
    Ok(k)
}

/// (draft KV bytes, draft conv bytes, snapshot bytes, ephemeral in-block K/V bytes) — all zero except
/// the explicitly bounded 64 KiB one-round scratch. The target's 48-layer conv history is engine-owned.
pub fn dfly2kv_zero_state() -> (usize, usize, usize, usize) {
    (0, 0, 0, DFLY2KV_SCRATCH)
}
/// No committed-context cap: DFly2-KV reads the target's KV through the QSA chain / exact window only.
pub fn dfly2kv_dctx() -> usize { usize::MAX }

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
        lm_head: Option<&std::path::Path>,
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
        let kind = draft_kind_from_variant(&variant)?;
        if kind == DraftKind::Dfly2Kv {
            // Separate zero-state path: no KV rings/planes, no conv, no selector, no markov chain.
            let head = lm_head.map(Gguf::open_path).transpose()?;
            return Self::new_dfly2kv(g, scratch, bar, rb, &gguf, head.as_ref(), nres);
        }
        ensure!(lm_head.is_none(), "--draft-lm-head is only supported by a DFly2-KV drafter (kind {kind:?})");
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
            local_layers: Vec::new(), d_rel: 0, rel_extent: 0, qk_clip: 0.0, rel_clip: 0.0,
            log_alpha: 0.0, log_floor: 0, correction_intermediate: 0, block_gated: false,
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
            dfly2kv: None,
            sel: Cell::new(sel),
        })
    }

    /// DFly2-KV loader (spec §4.1): 71 tensors, four compatibility tap planes, target conv rewind state,
    /// and only one round of intra-block scratch. No `kv[]`, no linear plane, no conv/short-conv,
    /// no selector — `dctx` is `usize::MAX` and every snapshot is 0 B.
    fn new_dfly2kv(
        g: &Gpu,
        scratch: &mut Arena,
        bar: &mut Arena,
        rb: &mut Arena,
        gguf: &Gguf,
        lm_head: Option<&Gguf>,
        nres: usize,
    ) -> Result<Draft> {
        let hp = dfly2kv_hp_from_gguf(gguf)?;
        dfly2kv_validate_tensors(gguf)?;
        let head_k = lm_head.map(|h| -> Result<(usize, GgmlType)> {
            let k = dfly2kv_validate_lm_head(h, hp.vocab, hp.vocab_used)?;
            Ok((k, h.info("draft_lm_head.weight")?.ty))
        }).transpose()?;
        // The optional shortlist head is a separate two-tensor GGUF; upload it into the same weight
        // arena so `record_dfly2kv` reaches it through the ordinary `self.w` map. I32 tensor words
        // are opaque bytes here: `fmt_of` has no I32 arm, and the remap shader reads raw u32.
        let mut sources: Vec<(String, &Gguf)> = gguf.tensors.keys().map(|n| (n.clone(), gguf)).collect();
        if let Some(h) = lm_head {
            sources.extend(h.tensors.keys().map(|n| (n.clone(), h)));
        }
        sources.sort_by(|a, b| a.0.cmp(&b.0));
        let mut plan = crate::gpu::Plan::new();
        for (n, src) in &sources {
            plan.add(src.info(n)?.nbytes + 64);
        }
        let mut warena = Arena::new(Place::Device, 0);
        let slices = plan.commit(g, &mut warena)?;
        let mut w = HashMap::new();
        for ((n, src), s) in sources.iter().zip(slices) {
            let info = src.info(n)?.clone();
            s.write(0, src.bytes(n)?);
            let fmt = if info.ty == GgmlType::I32 { 0 } else { fmt_of(info.ty)? };
            w.insert(n.clone(), Tensor {
                addr: s.addr, ty: info.ty, fmt, dims: info.dims.clone(),
                row_bytes: info.row_bytes(), expert_bytes: 0, soa: None,
            });
        }
        let f32 = |a: &mut Arena, g: &Gpu, n: usize| -> Result<Slice> { a.alloc(g, n * 4) };
        let dummy = scratch.alloc(g, 4)?;
        let taps = f32(scratch, g, 4 * NMAX * D)?;
        let conv_hist = f32(scratch, g, 48 * nres * 11 * crate::engine::CONV_C)?; // target rollback only
        let ctl = bar.alloc(g, SPEC_WORDS * 4)?;
        ctl.write(0, &[0u32; SPEC_WORDS]);
        let dtick = bar.alloc(g, crate::engine::TICK_WORDS * 4)?;
        dtick.write(0, &vec![0u32; crate::engine::TICK_WORDS]);
        let otick = bar.alloc(g, crate::engine::TICK_WORDS * 4)?;
        otick.write(0, &vec![0u32; crate::engine::TICK_WORDS]);
        let cur = bar.alloc(g, DBLOCK * D * 4)?;
        let xn = f32(scratch, g, DBLOCK * D)?;
        let opre = f32(scratch, g, DBLOCK * D)?;
        let hcorr = f32(scratch, g, DBLOCK * D)?;
        let gu = f32(scratch, g, DBLOCK * DFLY2KV_FF)?;
        let gup = f32(scratch, g, DBLOCK * DFLY2KV_FF)?;
        let act = f32(scratch, g, DBLOCK * DFLY2KV_FF)?;
        // (NCTX + 1) chunks x 8 kvh x 24 query heads x {max,sum,acc[128]}. Size for the largest
        // shipped/configured QSA budget (up to kblk=2048, qw=2048 -> 40 chunks = ~4 MiB) so CLI
        // --qsa flags (which do not set CHERRY_QSA env) never under-allocate `part`; the dense cap
        // raises the same bound (0 extra chunks unless CHERRY_DFLY2KV_DENSE_GLOBAL is set).
        let dense_chunks = dfly2kv_dense_chunks();
        let nctx = crate::qsa::from_env().ok().flatten()
            .map_or(DFLY2KV_NCTX_SWA, |(_, cfg)| dfly2kv_nctx_bound(cfg.kblk as usize, cfg.qw as usize, dense_chunks))
            .max(dfly2kv_nctx_bound(2048, 2048, dense_chunks))
            .max(DFLY2KV_NCTX_SWA);
        let part = f32(scratch, g, (nctx + 1) * 8 * 24 * 130)?;
        let state = f32(scratch, g, DRANK)?; // only used by chain MODE 0 to seed dids[0] = anchor
        let dids = rb.alloc(g, DBLOCK * TOPK * 4)?;
        let dids_dev = scratch.alloc(g, DBLOCK * TOPK * 4)?;
        let dids_val = scratch.alloc(g, DBLOCK * TOPK * 4)?;
        let cand_dev = scratch.alloc(g, DBLOCK * TOPK * 4)?;
        let cand_rb = rb.alloc(g, DBLOCK * TOPK * 4)?;
        let out_q = f32(scratch, g, 7 * 32 + 8)?;
        let out_q_rb = f32(rb, g, 7 * 32 + 8)?;
        let out_idx = scratch.alloc(g, 7 * 4)?;
        let sel_ctl = bar.alloc(g, SEL_WORDS * 4)?;
        sel_ctl.write(0, &[0u32; SEL_WORDS]);
        let dfly2kv = Some(Dfly2KvBufs {
            mask: f32(bar, g, D)?,
            tau: f32(bar, g, DBLOCK)?,
            proj: f32(scratch, g, DBLOCK * 3072)?,
            desc: bar.alloc(g, 35 * 8)?,
            qraw: f32(scratch, g, DBLOCK * 3072)?,
            rraw: f32(scratch, g, DBLOCK * 384)?,
            kdraw: f32(scratch, g, DBLOCK * 1024)?,
            vdraw: f32(scratch, g, DBLOCK * 1024)?,
            r: f32(scratch, g, DBLOCK * 384)?,
            kd: f32(scratch, g, DBLOCK * 1024)?,
            vd: f32(scratch, g, DBLOCK * 1024)?,
            gate: f32(scratch, g, DBLOCK * 3072)?,
            sink: f32(scratch, g, DBLOCK * 24)?,
            rel: f32(scratch, g, (DBLOCK * 24 + 1) * 1024)?, // [24, 8, 1024] Stage-B rel + 1024 Stage-C staging cells
            gb: f32(scratch, g, DBLOCK * 24)?,
            ctx: f32(scratch, g, 24 * 128)?,
            inp: f32(scratch, g, DBLOCK * 4608)?,
            bk: f32(scratch, g, DBLOCK * 1024)?,
            bv: f32(scratch, g, DBLOCK * 1024)?,
            vals: f32(scratch, g, DBLOCK * 32)?,
        });
        dfly2kv.as_ref().unwrap().mask.write(0, gguf.bytes("mask_embedding")?);
        let (kv_bytes, conv_bytes, snap_bytes, scratch_bytes) = dfly2kv_zero_state();
        assert_eq!((kv_bytes, conv_bytes, snap_bytes), (0, 0, 0));
        let head = head_k.map_or(String::new(), |(k, ty)| {
            let rb = dfly2kv_lm_head_block(ty).unwrap_or(144); // validated above
            format!(" + draft_lm_head K={k} ({ty:?}, {} MiB, u32 map)", (k * (D / 256 * rb)) >> 20)
        });
        eprintln!("{}: DFly2-KV: 71 tensors{} {} MiB, 0 B draft KV/conv/snapshot, {} KiB ephemeral scratch",
            g.name, head, warena.allocated >> 20, scratch_bytes >> 10);
        let mut sel = [0u32; SEL_WORDS];
        sel[SEL_GREEDY] = 1;
        let n_layer = hp.n_layer;
        Ok(Draft {
            hp, warena, hostarena: Arena::new(Place::Host, 0), w, taps, conv_hist, ctl, dtick, otick, dids,
            tap_slots: Vec::new(), tapcat: None, fuse: [[0.0; 4]; 4],
            cur, xn, xn2: dummy, q: dummy, k: dummy, v: dummy, opre, gu, gup, act,
            xn_ctx: dummy, kc: dummy, vc: dummy,
            kv: vec![None; n_layer], dctx: dfly2kv_dctx(), part, state,
            frnn: dummy, joint_in: dummy, joint_out: dummy, latent: dummy, corr: dummy, hcorr,
            dids_dev, dids_val, mask_emb: dummy, conv_delta: dummy, hsel: dummy,
            cand_dev, cand_rb, out_q, out_q_rb, out_idx, sel_ctl, dfly2kv, sel: Cell::new(sel),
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
        // `dfly2kv_sample.comp` always writes 32 candidates/value rows per slot (`row = slot-1`, stride
        // 32), independent of CHERRY_DFLASH2_TOPK. Reading it with the DFlash-2 knob's stride would
        // interleave/crop rows whenever that knob is not 32 and corrupt every T>0 acceptance check.
        let topk = if self.hp.kind == DraftKind::Dfly2Kv { TOPK } else { dflash2_topk() };
        let ids = self.cand_rb.read::<u32>(0, DBLOCK * TOPK);
        let qs = self.out_q_rb.read::<f32>(0, 7 * topk);
        // DFlash-2's unaliased candidate sets C[e] live in cand_rb row e+1 (row 0 is the anchor);
        // DFly2-KV's sampler writes candidate row `slot-1 == e` directly (dfly2kv_sample.comp).
        let off = if self.hp.kind == DraftKind::Dfly2Kv { 0 } else { 1 };
        (0..w.min(7)).map(|e| (0..topk)
            .map(|c| (ids[(e + off) * TOPK + c], qs[e * topk + c] as f64)).collect()).collect()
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
        if self.hp.kind == DraftKind::Dfly2Kv {
            return Ok(()); // no context-KV injection and no f_rnn refresh: 0 B persistent draft state
        }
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
        if self.hp.kind == DraftKind::Dfly2Kv {
            return self.record_dfly2kv(c, hp, emu, rec, w, dev);
        }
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


    /// BAR table of device addresses for `dfly2kv_corr` (spec §5.2). Only the table's address is pushed,
    /// so the recorded CB stays replayable while the table is refreshed every round.
    pub fn write_dfly2kv_desc(&self, c: &Card) -> Result<()> {
        let d = self.dfly2kv.as_ref().context("DFly2-KV descriptor: wrong drafter kind")?;
        let w = |n: &str| self.w(n).addr;
        let emb = c.emb_tab.as_ref().context("DFly2-KV needs the pinned target embedding table")?.addr;
        let words: [u64; 35] = [
            emb, c.w.globals["token_embd_norm.weight"].addr, self.hcorr.addr, self.dids_dev.addr,
            self.hcorr.addr, d.inp.addr, self.act.addr, d.qraw.addr, d.rraw.addr, d.kdraw.addr,
            d.vdraw.addr, d.rel.addr, d.gb.addr, d.ctx.addr, d.bk.addr, d.bv.addr,
            w("corr.hidden_norm.weight"), w("corr.embed_norm.weight"), w("corr.gate_proj.weight"),
            w("corr.up_proj.weight"), w("corr.down_proj.weight"), w("corr.attn_q_in.weight"),
            w("corr.attn_r_in.weight"), w("corr.attn_q_scale.weight"), w("corr.attn_r_scale.weight"),
            w("corr.attn_rel_proj.weight"), w("corr.attn_o.weight"), w("corr.attn_k_blk.weight"),
            w("corr.attn_v_blk.weight"), w("corr.block_sink.weight"), w("corr.block_rel_bias.weight"),
            w("corr.block_gate.weight"), w("corr.block_gate_bias.weight"), self.ctl.addr, c.rings.addr,
        ];
        let mut bytes = Vec::with_capacity(words.len() * 8);
        for x in words { bytes.extend_from_slice(&x.to_le_bytes()); }
        d.desc.write(0, &bytes);
        Ok(())
    }

    /// One DFly2-KV round (spec §5.3), one cached host/device CB keyed by `w`. Every per-tick value is
    /// read from `ctl` / `dtick` / `sel_ctl` / the descriptor table; pushes hold only boot-stable
    /// addresses and shape constants. No kv_commit, kv_tail, qsa_*, seal_* or conv writes exist here:
    /// the only guarded write is the target conv rewind, shared with every other drafter kind.
    /// Only correction slots 1..=w are recorded: the sampler emits one draft token per slot and the
    /// other slots' logits/reads are never consumed, so a W=1 round pays one slot, not seven.
    fn record_dfly2kv(&self, c: &Card, hp: &crate::model::Hp, emu: bool, rec: &mut Rec, w: usize, dev: bool) -> Result<()> {
        let g = &c.g;
        let d = self.dfly2kv.as_ref().context("DFly2-KV CB: wrong drafter kind")?;
        let qsa = c.qsa.as_ref().context("DFly2-KV needs --qsa on the target (full slot 3 + sel[])")?;
        let k8 = K { emu, prof: false, c, hp, tick: self.dtick.addr, n: DBLOCK, multi: false, spec: 0,
            maxkeys: (0, 0), sparse: false, qsa: false, qsa_chain: false, qsa_union: false,
            qsa_union8: false, arms: 0, runs1: true, nrun: 1, chunk_keyed: false };
        let ko = K { emu, prof: false, c, hp, tick: self.otick.addr, n: 1, multi: false, spec: 0,
            maxkeys: (0, 0), sparse: false, qsa: false, qsa_chain: false, qsa_union: false,
            qsa_union8: false, arms: 0, runs1: true, nrun: 1, chunk_keyed: false };
        // Formats with an mmv7 dot4 kernel (engine.rs::mmv_l_q4): only these gain from leaving a
        // `group_begin_t` fan, which is the one place mmv_l_q4 disables the Q8_1 x_quant + dot4 path.
        let dot4 = |t: &Tensor| matches!(t.fmt, 2 | 3 | 4 | 5) && t.rows() >= 512;

        self.rewind(c, rec, g)?; // target conv history, guarded by ctl[3]
        if dev {
            // H0: gain * rmsnorm(embed[ctl.anchor]) -> cur[0]. The host path wrote the same row already.
            let tab = c.emb_tab.as_ref().context("handoff needs the pinned embedding table")?;
            let p = g.pipe("dspark_handoff", &[0])?;
            let push = Push::new().p(tab.addr).p(self.cur.addr).p(c.w.globals["token_embd_norm.weight"].addr)
                .p(0).p(self.dids_dev.addr).p(self.ctl.addr).p(0).p(0).p(self.dtick.addr)
                .u(self.hp.vocab_used as u32).u(c.emb_row_bytes as u32).u(0).f(self.hp.eps);
            assert_eq!(push.0.len(), 88, "dspark_handoff H0 push layout");
            rec.dispatch(g, &p, &push, (1, 1, 1));
        }
        // Chain MODE 0 is used only to seed dids_dev[0] = ctl[0] (correction slot 1 reads the anchor).
        // Its state zeroing is harmless; no markov weight is touched (the unused pointers are never read).
        let pc = g.pipe("dspark_chain", &[0])?;
        let push = Push::new().p(self.state.addr).p(self.dids_dev.addr).p(0).p(self.cur.addr)
            .p(0).p(0).p(0).p(0).p(0).p(self.ctl.addr).p(0).p(0)
            .u(D as u32).u(DRANK as u32).u(0);
        rec.dispatch(g, &pc, &push, (1, 1, 1));

        // Stage A: cur[0] already holds the target embed_normalized -- H0 above (dev) or the host
        // path (engine.rs::spec_draft_for, gain * rmsnorm(embed_row)) -- so prep leaves row 0 alone
        // and writes only the trained mask rows + tau[pos0+s]; MTP fuses the final-norm tap row.
        let pp = g.pipe("dfly2kv_prep", &[])?;
        let push = Push::new().p(self.cur.addr).p(d.mask.addr).p(d.tau.addr).p(self.ctl.addr);
        assert_eq!(push.0.len(), 32, "dfly2kv_prep push layout");
        rec.dispatch(g, &pp, &push, (1, 1, 1));
        // MODE 0 builds the concat; ko.mmv runs the 4608->2304 projection across the CUs; MODE 1
        // folds the result times mtp.gate into cur[0]. One push, two boot-stable specializations.
        let mut mtp_spec = vec![0u32; 7];
        mtp_spec[6] = 0;
        let pm0 = g.pipe("dfly2kv_mtp", &mtp_spec)?;
        let push = Push::new().p(self.cur.addr).p(self.taps.addr)
            .p(self.w("mtp.enorm.weight").addr).p(self.w("mtp.hnorm.weight").addr)
            .p(self.w("mtp.gate.weight").addr).p(self.ctl.addr)
            .p(d.inp.addr).p(self.xn.addr)
            .f(self.hp.eps).u(0).u(0);
        assert_eq!(push.0.len(), 76, "dfly2kv_mtp push layout");
        rec.dispatch(g, &pm0, &push, (1, 1, 1));
        ko.mmv(rec, self.w("mtp.eh_proj.weight"), d.inp.addr, self.xn.addr, false)?;
        mtp_spec[6] = 1;
        let pm1 = g.pipe("dfly2kv_mtp", &mtp_spec)?;
        rec.dispatch(g, &pm1, &push, (1, 1, 1));

        let fs = c.kvf.spec(crate::engine::Kind::Full(DFLY2KV_FULL_SLOT));
        let ss = c.kvf.spec(crate::engine::Kind::Swa(0));
        let tslot = c.kvf.tslot(DFLY2KV_FULL_SLOT);
        let tail_cap = c.tail_cap as u32;
        // byte distance between resident slots in the f16 tail ring (attn_qsa.comp's p.tres)
        let tres = (c.kvf.ntslots() * 2 * c.tail_cap * 2048) as u32;
        let kblk = qsa.cfg.kblk;
        let qw = qsa.cfg.qw;
        let nctx_bound = dfly2kv_nctx_bound(kblk as usize, qw as usize, dfly2kv_dense_chunks());
        let common = [fs[0], fs[1], ss[2], ss[3]]; // KQ, VQ (full slot), KVB, VVB (SWA rings)
        let rot_full = c.kvf.rot_mask(fs[0], fs[1]); // full slot 3 (KVarN), V/K rotated
        // SWA rings are f16 in the shipped recipe; a low-bit recipe (`swa=q5_0:q6_0`, ...) rotates
        // them (bit 0 K, bit 2 V) and Stage C must apply the same mask (B4).
        let rot_swa = c.kvf.rot_mask(ss[0], ss[1]);
        // The inverse V FWHT spans all 128 dims; DSPLIT partitions dims across WGs, so a rotated V
        // ring must use the single-WG geometry. K-side rotation is per-WG and works at any DSPLIT.
        let dspl = if rot_swa & 4u32 != 0 { 1 } else { DFLY2KV_CORR_DSPLIT };
        debug_assert!(rot_swa & 4 == 0 || dspl == 1, "rotated SWA V needs DSPLIT == 1");
        let attn_spec = |mode: u32, layer: u32, nctx: usize, rwg: usize| -> Vec<u32> {
            let rot = if mode == 0u32 { rot_swa } else { rot_full };
            vec![common[0], common[1], common[2], common[3], mode, layer, 256, qw, 4,
                 crate::engine::RING as u32, 40, tail_cap,
                 if tslot == usize::MAX { 0 } else { tslot as u32 }, tres, kblk,
                 c.page_bytes as u32, c.slot_off[DFLY2KV_FULL_SLOT] as u32, nctx as u32, rot,
                 rwg as u32]
        };
        for il in 0..self.hp.n_layer {
            // intra_rel_bias is a per-draft-layer table: layer 0's bias must not be reused for
            // layers 1 and 2. Build both pushes inside the layer loop.
            let ibias = self.blk(il, "intra_rel_bias").addr;
            let qsa_push = Push::new().p(d.qraw.addr).p(d.kd.addr).p(d.vd.addr).p(d.rel.addr)
                .p(ibias).p(self.part.addr)
                .p(self.ctl.addr).p(c.rings.addr).p(c.pool_base()).p(c.pt.addr)
                .p(c.sealed.addr).p(c.tail.addr).p(qsa.sel.addr);
            assert_eq!(qsa_push.0.len(), 104, "dfly2kv_attn push layout");
            let swa_push = Push::new().p(d.qraw.addr).p(d.kd.addr).p(d.vd.addr).p(d.rel.addr)
                .p(ibias).p(self.part.addr)
                .p(self.ctl.addr).p(c.rings.addr).p(0).p(0).p(0).p(0).p(0);
            assert_eq!(swa_push.0.len(), 104, "dfly2kv_attn push layout");
            k8.rmsnorm(rec, self.cur.addr, self.xn.addr, Some(self.blk(il, "attn_norm")), D)?;
            // dfly_qkv: six Q8_0/IQ4_NL GEMVs read xn and write disjoint q/r/gate/sink/k/v scratch rows.
            // In-group `mmv` takes the tuned path (engine.rs:2763-2772: xq = 0 when grouped), so no
            // in-group x_quant writes to the shared b.xq region - no WAW/WAR aliasing; one barrier closes it.
            rec.group_begin_t("dfly_qkv");
            k8.mmv(rec, self.blk(il, "attn_q.weight"), self.xn.addr, d.qraw.addr, false)?;
            k8.mmv(rec, self.blk(il, "attn_r.weight"), self.xn.addr, d.rraw.addr, false)?;
            k8.mmv(rec, self.blk(il, "attn_gate.weight"), self.xn.addr, d.gate.addr, false)?;
            k8.mmv(rec, self.blk(il, "attn_sink.weight"), self.xn.addr, d.sink.addr, false)?;
            k8.mmv(rec, self.blk(il, "attn_k.weight"), self.xn.addr, d.kdraw.addr, false)?;
            k8.mmv(rec, self.blk(il, "attn_v.weight"), self.xn.addr, d.vdraw.addr, false)?;
            rec.group_end(g);
            let global = self.hp.local_layers.iter().all(|&l| l != il) as u32;
            let mut qk_spec = vec![0u32; 5];
            qk_spec[4] = global;
            let pqk = g.pipe("dfly2kv_qk", &qk_spec)?;
            let push = Push::new().p(d.qraw.addr).p(d.rraw.addr).p(d.kdraw.addr).p(d.vdraw.addr)
                .p(d.qraw.addr).p(d.r.addr).p(d.kd.addr).p(d.vd.addr)
                .p(self.blk(il, "attn_q_scale.weight").addr).p(self.blk(il, "attn_r_scale.weight").addr).p(d.tau.addr);
            assert_eq!(push.0.len(), 88, "dfly2kv_qk push layout");
            rec.dispatch(g, &pqk, &push, (24, DBLOCK as u32, 4));
            let pr = g.pipe("dfly2kv_rel", &[])?;
            let push = Push::new().p(d.r.addr).p(self.blk(il, "attn_rel_proj.weight").addr).p(d.rel.addr);
            assert_eq!(push.0.len(), 24, "dfly2kv_rel push layout");
            rec.dispatch(g, &pr, &push, (4, 24, DBLOCK as u32));
            if global != 0 {
                let pa = g.pipe("dfly2kv_attn", &attn_spec(1, DFLY2KV_FULL_SLOT as u32, nctx_bound,
                                                          DFLY2KV_RWG_QSA))?;
                rec.dispatch_indirect(g, &pa, &qsa_push, &self.dtick.sub(32, 12));
            } else {
                let ring = if il == 0 { DFLY2KV_SWA_RINGS[0] } else { DFLY2KV_SWA_RINGS[1] };
                let pa = g.pipe("dfly2kv_attn", &attn_spec(0, ring as u32, DFLY2KV_NCTX_SWA,
                                                          DFLY2KV_RWG_SWA))?;
                rec.dispatch_indirect(g, &pa, &swa_push, &self.dtick.sub(48, 12));
            }
            let mut merge_spec = vec![0u32; 18];
            merge_spec[4] = global;
            merge_spec[17] = (if global != 0 { nctx_bound } else { DFLY2KV_NCTX_SWA }) as u32;
            let pb = g.pipe("dfly2kv_merge", &merge_spec)?;
            let push = Push::new().p(self.part.addr).p(d.gate.addr).p(d.sink.addr)
                .p(d.proj.addr).p(self.dtick.addr);
            assert_eq!(push.0.len(), 40, "dfly2kv_merge push layout");
            // One WG per (query head, draft row), grid (DF_QH = 24, 8, 1): the fold was already
            // independent per (row, h) and runs the same ascending-c sequence, so it is bit-exact.
            rec.dispatch(g, &pb, &push, (24u32, DBLOCK as u32, 1));
            k8.mmv(rec, self.blk(il, "attn_output.weight"), d.proj.addr, self.opre.addr, false)?;
            k8.ew(rec, 1, self.cur.addr, self.opre.addr, self.cur.addr, D, 1.0)?;
            k8.rmsnorm(rec, self.cur.addr, self.xn.addr, Some(self.blk(il, "ffn_norm")), D)?;
            // dfly_gu: both read xn, write disjoint gu/gup; dspark_act after group_end consumes them.
            // engine.rs::mmv_l_q4 only reaches the Q8_1 dot4 kernels OUTSIDE a `group_begin_t` (inside
            // it falls back to the tuned scalar GEMV), so the fan keeps its barrier-free group only when
            // the FFN weights have no dot4 kernel. The shipped IQ4_NL backbone does not; a Q8_0 /
            // K-quant FFN does and is left ungrouped to take x_quant + dot4.
            let gu_group = !dot4(self.blk(il, "ffn_gate.weight"));
            if gu_group { rec.group_begin_t("dfly_gu"); }
            k8.mmv(rec, self.blk(il, "ffn_gate.weight"), self.xn.addr, self.gu.addr, false)?;
            k8.mmv(rec, self.blk(il, "ffn_up.weight"), self.xn.addr, self.gup.addr, false)?;
            if gu_group { rec.group_end(g); }
            let pag = g.pipe("dspark_act", &[])?;
            let push = Push::new().p(self.gu.addr).p(self.gup.addr).p(self.act.addr).u(DFLY2KV_FF as u32);
            rec.dispatch(g, &pag, &push, ((DFLY2KV_FF / 256) as u32, DBLOCK as u32, 1));
            k8.mmv(rec, self.blk(il, "ffn_down.weight"), self.act.addr, self.xn.addr, false)?;
            k8.ew(rec, 1, self.cur.addr, self.xn.addr, self.cur.addr, D, 1.0)?;
        }
        k8.rmsnorm(rec, self.cur.addr, self.hcorr.addr, Some(self.w("output_norm.weight")), D)?;

        // Stage C: slot 0 only seeds the ephemeral blk_k/v rows (its hidden is discarded). Slots
        // 1..=w run the full correction (one draft token per slot; a W=1 round must not pay seven).
        // All GEMVs go through ko.mmv (n=1, otick) so the 8192-wide SwiGLU and 3072-wide q/o
        // projections fill the 80 CUs instead of one workgroup.
        let cspec = |slot: usize, mode: u32| -> Vec<u32> {
            let mut s = vec![0u32; 11];
            s[0] = common[0];
            s[1] = common[1];
            s[2] = common[2];
            s[3] = common[3];
            s[4] = slot as u32;
            s[5] = DFLY2KV_SWA_RINGS[1] as u32;
            s[6] = mode;
            s[7] = dspl as u32;
            s[8] = rot_swa; // B4: Stage C K/V rotation of the target L22 ring (was left 0)
            s[9] = crate::engine::RING as u32;
            s[10] = 40;
            s
        };
        // DSPLIT workgroups per query head (MODE 2): each owns 128/DSPLIT output dims and reproduces
        // the identical per-dim ascending-u sum, so the split never changes a bit.
        let corr_grid = if dspl != 1 {
            (dspl as u32, 24u32, 1u32)
        } else {
            (24u32, 1u32, 1u32)
        };
        let cpush = Push::new().p(d.desc.addr);
        assert_eq!(cpush.0.len(), 8, "dfly2kv_corr push layout");
        let pc0 = g.pipe("dfly2kv_corr", &cspec(0, 0))?;
        rec.dispatch(g, &pc0, &cpush, (1, 1, 1));
        // Slot 0 seeds ephemeral blk_k/v; the two GEMVs read d.inp and write disjoint rows. They stay
        // UNGROUPED so mmv_l_q4 takes the Q8_1 dot4 path (correction linears are Q8_0).
        ko.mmv(rec, self.w("corr.attn_k_blk.weight"), d.inp.addr, d.kdraw.addr, false)?;
        ko.mmv(rec, self.w("corr.attn_v_blk.weight"), d.inp.addr, d.vdraw.addr, false)?;
        let pk0 = g.pipe("dfly2kv_corr", &cspec(0, 1))?;
        rec.dispatch(g, &pk0, &cpush, (1, 1, 1));

        let vocab = c.w.globals["output.weight"].rows();
        // Optional hot-vocabulary shortlist head (Q4_K [D, K] + u32[K] map). K stays a namespace
        // detail: logits_dev rows keep the FULL target stride (`vocab`), only the within-row width
        // shrinks to K, so rows never overlap. topk sees vocab = stride = K.
        let short = self.w.get("draft_lm_head.weight");
        let smap = self.w.get("draft_lm_head.vocab_map").map_or(0, |t| t.addr);
        let pv = c.bufs.topk_p.addr;
        let pi = pv + (crate::engine::NOUT * crate::engine::TOPK_WGS as usize * TOPK * 4) as u64;
        let p0 = g.pipe("topk", &[0])?;
        let p1 = g.pipe("topk", &[1])?;
        for slot in 1..=w.min(DBLOCK - 1) {
            let pre = g.pipe("dfly2kv_corr", &cspec(slot, 0))?;
            rec.dispatch(g, &pre, &cpush, (1, 1, 1));
            // gate/up both read d.inp, write disjoint gu/gup. Left UNGROUPED for the dot4 path;
            // dspark_act follows and consumes both (the mmv barrier closes the RAW epoch).
            ko.mmv(rec, self.w("corr.gate_proj.weight"), d.inp.addr, self.gu.addr, false)?;
            ko.mmv(rec, self.w("corr.up_proj.weight"), d.inp.addr, self.gup.addr, false)?;
            let pag = g.pipe("dspark_act", &[])?;
            let push = Push::new().p(self.gu.addr).p(self.gup.addr).p(self.act.addr).u(D as u32);
            rec.dispatch(g, &pag, &push, ((D / 256) as u32, 1, 1));
            ko.mmv(rec, self.w("corr.down_proj.weight"), self.act.addr, self.xn.addr, false)?;
            let hc = self.hcorr.addr + (slot * D * 4) as u64;
            ko.ew(rec, 1, hc, self.xn.addr, hc, D, 1.0)?;
            // The five remaining correction projections read d.inp and write disjoint k/v/q/r/gate
            // rows; ungrouped for the Q8_1 dot4 path (Q8_0 weights), after down_proj's ew.
            ko.mmv(rec, self.w("corr.attn_k_blk.weight"), d.inp.addr, d.kdraw.addr, false)?;
            ko.mmv(rec, self.w("corr.attn_v_blk.weight"), d.inp.addr, d.vdraw.addr, false)?;
            ko.mmv(rec, self.w("corr.attn_q_in.weight"), d.inp.addr, d.qraw.addr, false)?;
            ko.mmv(rec, self.w("corr.attn_r_in.weight"), d.inp.addr, d.rraw.addr, false)?;
            ko.mmv(rec, self.w("corr.block_gate.weight"), d.inp.addr, d.gb.addr, false)?;
            let pk = g.pipe("dfly2kv_corr", &cspec(slot, 1))?;
            rec.dispatch(g, &pk, &cpush, (1, 1, 1));
            let pa = g.pipe("dfly2kv_corr", &cspec(slot, 2))?;
            rec.dispatch(g, &pa, &cpush, corr_grid);
            ko.mmv(rec, self.w("corr.attn_o.weight"), d.ctx.addr, self.xn.addr, false)?;
            ko.ew(rec, 1, hc, self.xn.addr, hc, D, 1.0)?;

            let row = slot - 1;
            let lrow = c.mb[0].logits_dev.addr + (row * vocab) as u64 * 4;
            let vrow = d.vals.addr + (row * TOPK) as u64 * 4;
            let crow = self.cand_dev.addr + (row * TOPK) as u64 * 4;
            let (head, width, stride) = match short {
                Some(h) => (h, h.rows() as u32, h.rows() as u32),
                None => (&c.w.globals["output.weight"], self.hp.vocab_used as u32, vocab as u32),
            };
            // AUX_PROF tags: the Stage-C lm_head GEMV is one of many `mmv` dispatches, so give the
            // full and shortlist variants their own names; the dispatch/pipeline path is unchanged.
            ko.mmv_l(rec, head, hc, lrow, false, if short.is_some() { "draft_lm_head" } else { "output.weight" })?;
            let push0 = Push::new().p(lrow).p(pv).p(pi).p(0).p(0).p(self.otick.addr)
                .u(width).u(crate::engine::TOPK_WGS).u(stride);
            rec.dispatch(g, &p0, &push0, (crate::engine::TOPK_WGS, 1, 1));
            let push1 = Push::new().p(0).p(pv).p(pi).p(vrow).p(crow).p(self.otick.addr)
                .u(0).u(crate::engine::TOPK_WGS);
            rec.dispatch(g, &p1, &push1, (1, 1, 1));
            let mut sample_spec = vec![0u32; 5];
            sample_spec[4] = slot as u32;
            if short.is_some() {
                // Shortlist row index -> real target token id, in place, BEFORE the sampler: cand_dev
                // feeds sampled_pairs() (T > 0 acceptance) and dids_dev (next-slot Stage-C embed),
                // both of which need target ids. dfly2kv_sample must never remap again.
                let pm = g.pipe("draft_lm_head_map", &sample_spec)?;
                let pushm = Push::new().p(self.cand_dev.addr).p(smap);
                rec.dispatch(g, &pm, &pushm, (1, 1, 1));
            }
            let ps = g.pipe("dfly2kv_sample", &sample_spec)?;
            let push = Push::new().p(self.cand_dev.addr).p(d.vals.addr).p(self.sel_ctl.addr)
                .p(self.dids_dev.addr).p(self.out_q.addr).p(self.out_idx.addr);
            assert_eq!(push.0.len(), 48, "dfly2kv_sample push layout");
            rec.dispatch(g, &ps, &push, (1, 1, 1));
        }
        rec.copy(g, &self.dids_dev, &self.dids, DBLOCK * TOPK * 4);
        rec.copy(g, &self.cand_dev, &self.cand_rb, DBLOCK * TOPK * 4);
        rec.copy(g, &self.out_q, &self.out_q_rb, (7 * 32 + 8) * 4);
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
mod dfly2kv_cpu_tests {
    use super::*;

    #[test]
    fn variant_and_zero_state_invariants() {
        assert_eq!(draft_kind_from_variant("dfly2kv").unwrap(), DraftKind::Dfly2Kv);
        assert_eq!(draft_kind_from_variant("dflash2").unwrap(), DraftKind::Dflash2);
        assert!(draft_kind_from_variant("nope").is_err());
        assert_eq!(dfly2kv_zero_state(), (0, 0, 0, 64 << 10));
        assert_eq!(dfly2kv_dctx(), usize::MAX);
        assert_eq!(dfly2kv_tensor_spec().len(), 71);
        assert_eq!(DFLY2KV_SLOTS, [20, 23, 22]);
        // Epilogue visits 20/23/22 map to engine Kinds Swa(17)/Full(3)/Swa(19), not pass-3
        // loop layers 44/47/46 (which are visits 14/17/16 in the unrolled 8-slot pass).
        assert_eq!(DFLY2KV_SWA_RINGS, [17, 19]);
        assert_eq!(DFLY2KV_FULL_SLOT, 3);
        // 4*512 + 1024 = 3072 keys plus the shader's 0..31 window-alignment slack -> 13 chunks.
        assert_eq!(dfly2kv_nctx_qsa(512, 1024), 13);
        assert_eq!(dfly2kv_nctx_qsa(2048, 2048), 41);
        // Dynamic grid: p0=300 -> kme=0, no selected blocks, 300 window keys = 2 chunks.
        assert_eq!(dfly2kv_nch_swa(300), 2);
        assert_eq!(dfly2kv_nch_swa(1024), 4);
        assert_eq!(dfly2kv_nch_qsa(300, 512, 1024, true), 2);
        assert_eq!(dfly2kv_nch_qsa(1024, 512, 1024, true), 4);
        // p0=2048: kme=1024, ncand=256 (EXQW) -> 1024 selected + 1024 window = 8 chunks.
        assert_eq!(dfly2kv_nch_qsa(2048, 512, 1024, true), 8);
        // Legacy EXQW=0 selects over the whole row: p0/4 = 512 candidates = 8 chunks + window.
        assert_eq!(dfly2kv_nch_qsa(2048, 512, 1024, false), 12);
        // Every helper is an upper bound on the shader's own chunk count.
        for p0 in [0usize, 1, 255, 256, 300, 1000, 1023, 1024, 1025, 2048, 8192] {
            assert!(dfly2kv_nch_swa(p0) <= DFLY2KV_NCTX_SWA);
            assert!(dfly2kv_nch_qsa(p0, 512, 1024, true) <= dfly2kv_nctx_qsa(512, 1024));
        }
    }

    #[test]
    fn dense_chunk_bound_and_free_band_policy() {
        // B3: dense chunks are ceil(p0/256); 0 stays 0 (an empty context dispatches no chunk).
        assert_eq!(dfly2kv_nch_dense(0), 0);
        assert_eq!(dfly2kv_nch_dense(1), 1);
        assert_eq!(dfly2kv_nch_dense(4096), 16);
        assert_eq!(dfly2kv_nch_dense(12288), 48);
        assert_eq!(dfly2kv_nch_dense(30720), 120);
        assert_eq!(dfly2kv_nch_dense(DFLY2KV_DENSE_CAP), 128);
        // The single bound: off (0 dense chunks) is the sparse bound exactly; the cap is 128.
        assert_eq!(dfly2kv_nctx_bound(512, 1024, 0), dfly2kv_nctx_qsa(512, 1024));
        assert_eq!(dfly2kv_nctx_bound(512, 1024, 128), 128);
        assert_eq!(dfly2kv_nctx_bound(2048, 2048, 0), 41);
        assert_eq!(dfly2kv_nctx_bound(2048, 2048, 128), 128);
        // B1 free band: with qw=1024 and k_full=512 dense is exact below 1024 + 4*512 + 31 = 3103,
        // where its chunk count never exceeds the sparse bound.
        let (qw, k) = (1024usize, 512usize);
        assert_eq!(qw + 4 * k + 31, 3103);
        assert!(!dfly2kv_dense_round(3103, 0, 7, qw, k), "a valid sel row stays sparse");
        assert!(dfly2kv_dense_round(3103, 0, u32::MAX, qw, k), "invalid row: dense inside the band");
        assert!(!dfly2kv_dense_round(3104, 0, u32::MAX, qw, k), "past the band: window-only");
        assert!(dfly2kv_nch_dense(3103) <= dfly2kv_nctx_bound(512, 1024, 0),
            "the free band must not grow `part`");
        // Enabled: dense below/at the cap regardless of the row; above it only the free band applies.
        assert!(dfly2kv_dense_round(4096, 4096, 7, qw, k));
        assert!(!dfly2kv_dense_round(4097, 4096, 7, qw, k));
        assert!(!dfly2kv_dense_round(4097, 4096, u32::MAX, qw, k));
        assert!(dfly2kv_dense_round(100, DFLY2KV_DENSE_CAP, u32::MAX, qw, k));
    }

    #[test]
    fn converted_gguf_metadata_and_71_tensors_parse() {
        let path = std::path::Path::new("/mnt/dura/models/inkling2/dfly2kv-Inkling-2-Mini-IQ4_NL.gguf");
        if !path.exists() { return; } // CPU fixture is optional outside the owner's machine
        let gguf = Gguf::open_path(path).unwrap();
        let hp = dfly2kv_hp_from_gguf(&gguf).unwrap();
        dfly2kv_validate_tensors(&gguf).unwrap();
        assert_eq!(hp.kind, DraftKind::Dfly2Kv);
        assert_eq!(hp.n_layer, 3);
        assert_eq!(hp.ff, DFLY2KV_FF);
        assert_eq!(hp.window, 1024);
        assert_eq!(hp.target_layers, DFLY2KV_SLOTS);
        assert_eq!(hp.local_layers, [0, 2]);
        assert_eq!(hp.ring_cells, 0);
        assert_eq!(gguf.tensors.len(), 71);
        assert!(!gguf.tensors.contains_key("embed_tokens"));
        assert!(!gguf.tensors.contains_key("lm_head"));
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

    #[test]
    fn draft_lm_head_shapes_and_vocab_map() {
        assert_eq!(dfly2kv_lm_head_k(&[D, 32768], &[32768], 201024).unwrap(), 32768);
        assert_eq!(dfly2kv_lm_head_k(&[D, 65536], &[65536], 201024).unwrap(), 65536);
        // K must divide a Q4_K block, match the map length, and stay inside the target vocab.
        assert!(dfly2kv_lm_head_k(&[D, 32001], &[32001], 201024).is_err());
        assert!(dfly2kv_lm_head_k(&[D, 32768], &[32767], 201024).is_err());
        assert!(dfly2kv_lm_head_k(&[D, 32768], &[32768], 30000).is_err());
        assert!(dfly2kv_lm_head_k(&[2048, 32768], &[32768], 201024).is_err());

        let map = |ids: &[u32]| ids.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
        dfly2kv_vocab_map_check(&map(&[0, 5, 9, 200057]), 4, 200058).unwrap();
        assert!(dfly2kv_vocab_map_check(&map(&[5, 5, 9, 10]), 4, 200058).is_err()); // duplicate
        assert!(dfly2kv_vocab_map_check(&map(&[5, 3, 9, 10]), 4, 200058).is_err()); // unsorted
        assert!(dfly2kv_vocab_map_check(&map(&[0, 1, 2, 200058]), 4, 200058).is_err()); // out of range
        assert!(dfly2kv_vocab_map_check(&map(&[0, 1, 2]), 4, 200058).is_err()); // short

        // The shortlist head accepts exactly the Q8_1 dot4 weight types; the block size follows.
        assert_eq!(dfly2kv_lm_head_block(GgmlType::Q4_K), Some(144));
        assert_eq!(dfly2kv_lm_head_block(GgmlType::Q5_K), Some(176));
        assert_eq!(dfly2kv_lm_head_block(GgmlType::Q6_K), Some(210));
        assert_eq!(dfly2kv_lm_head_block(GgmlType::Q8_0), None);

        // Real artifacts (owner machine only): the shipped I32 maps and Q4_K / Q5_K tables validate.
        for (file, ty, bb) in [
            ("draft-lm-head-32k-Q4_K.gguf", GgmlType::Q4_K, 144),
            ("draft-lm-head-32k-Q5_K.gguf", GgmlType::Q5_K, 176),
        ] {
            let head = std::path::Path::new("/mnt/dura/models/inkling2").join(file);
            if !head.exists() {
                continue;
            }
            let gguf = Gguf::open_path(&head).unwrap();
            assert_eq!(dfly2kv_validate_lm_head(&gguf, 201024, 200058).unwrap(), 32768);
            let w = gguf.info("draft_lm_head.weight").unwrap();
            assert_eq!((w.ty, w.row_bytes()), (ty, D / 256 * bb));
            assert_eq!(gguf.info("draft_lm_head.vocab_map").unwrap().ty, GgmlType::I32);
        }
    }
}
