//! The forward pass on the single GPU (SPEC D1-D3). A microbatch is a set of rows (tokens) grouped by sequence;
//! it runs as one command buffer: input norm, the three core passes with the prelude, the coda, the depth mix and the
//! head. The card owns all scratch and, per microbatch slot, the state that persists between microbatches (residual
//! blocks, the loop bank, the prelude output).

use crate::gpu::{self, Arena, Gpu, Instance, Place, Push, Rec, Slice};
use crate::model::{CardWeights, Hp, Model, Tensor, SOA_BLOCK};
use anyhow::{ensure, Result};
use ash::vk;
use crate::qsa::{QSA_ROWS, QSA_RUNS};
use std::sync::Arc;

pub const D: usize = 2304;
// mix phase grids (and the mix_b conv-state commit partition) tile D by exact 256-channel slices;
// D = 2304 = 9 * 256 (the mix_b commit would spill past D per channel row if a tail tile existed).
const _: () = assert!(D % 256 == 0);



/// rows from which projections and experts use the prefill GEMMs instead of mat-vecs (AUX_GEMM_MIN)
/// attn_pf disabled (AUX_NO_ATTN_PF) or the oracle emulation (AUX_EMU): attn2 serves every batch
fn attn_pf_off() -> bool {
    std::env::var("AUX_NO_ATTN_PF").is_ok() || std::env::var("AUX_EMU").is_ok_and(|v| v == "1")
}

/// Timing studies only: AUX_SKIP=ctrl,conv,mix,attn,moe,proj skips those stages (outputs are wrong)
fn skip(what: &str) -> bool {
    std::env::var("AUX_SKIP").is_ok_and(|v| v.split(',').any(|x| x == what))
}

/// Minimum keys per full-attention chunk (decode partials; AUX_CKF overrides)
fn ckf_min() -> usize {
    std::env::var("AUX_CKF").ok().and_then(|v| v.parse().ok()).unwrap_or(512)
}

/// ROI #6: the `attn3` phase-1 K `[[unroll]]` is unconditional; MLP selects the phase-3 V prefetch depth.
/// 0 (default until paired GPU A/B) / 2 / 4 keys in flight. Any other value is a loud boot error.
pub(crate) fn attn3_mlp() -> u32 {
    static MLP: std::sync::LazyLock<u32> = std::sync::LazyLock::new(|| {
        let v = std::env::var("CHERRY_ATTN3_MLP")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(0);
        assert!(matches!(v, 0 | 2 | 4), "CHERRY_ATTN3_MLP must be 0, 2 or 4 (got {v})");
        v
    });
    *MLP
}

/// ROI #9: keys per `attn_qsa` split chunk. Strict 256 or 512; unset = 512 (safe default until the
/// paired A/B / KL gate proves 256 wins). Read once at boot: recorded decode CBs replay frozen pushes,
/// so every pipe spec, grid and merge-fold term must use this single value.
pub fn qsa_kmax() -> u32 {
    static KMAX: std::sync::LazyLock<u32> = std::sync::LazyLock::new(|| {
        let v = std::env::var("CHERRY_QSA_KMAX")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(512);
        assert!(matches!(v, 256 | 512), "CHERRY_QSA_KMAX must be 256 or 512 (got {v})");
        v
    });
    *KMAX
}

/// ROI #14: eight-row D-UNION (`qsa_union8.comp` + `attn_qsa_u.comp` 8-bit row masks). Boot-time
/// strict 0/1, default 0: recorded CBs freeze pushes, so the wide path needs a paired W=5,7 A/B
/// before it may become the default. `CHERRY_QSA_UNION=0` still disables union entirely.
pub(crate) fn qsa_union8_opt() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        match std::env::var("CHERRY_QSA_UNION8") {
            Ok(v) => match v.trim().parse::<u32>() {
                Ok(0) => false,
                Ok(1) => true,
                _ => panic!("CHERRY_QSA_UNION8 must be 0 or 1 (got {v})"),
            },
            Err(_) => false,
        }
    });
    *ON
}

/// ROI #15: replay-safe tight `qsa_k` grids `(8, ceil(recorded_nb/4), ...)`. Boot-time strict 0/1,
/// default 0 until the KBs/KBf dispatch-count A/B decides. `k.n` is the RECORDED batch size; never
/// derive this grid from `tick_n` at replay time.
fn qsa_k_grid_tight() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        match std::env::var("CHERRY_QSA_KB_GRID") {
            Ok(v) => match v.trim().parse::<u32>() {
                Ok(0) => false,
                Ok(1) => true,
                _ => panic!("CHERRY_QSA_KB_GRID must be 0 or 1 (got {v})"),
            },
            Err(_) => false,
        }
    });
    *ON
}

/// ROI #15: fold the standalone QKB=0 KT dispatch into QKB=4 (KBf + KT, one writer per run).
/// Boot-time strict 0/1, default 0. The non-sliced prefill path keeps its separate KT dispatch.
fn qsa_k_fold() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        match std::env::var("CHERRY_QSA_KB_FOLD") {
            Ok(v) => match v.trim().parse::<u32>() {
                Ok(0) => false,
                Ok(1) => true,
                _ => panic!("CHERRY_QSA_KB_FOLD must be 0 or 1 (got {v})"),
            },
            Err(_) => false,
        }
    });
    *ON
}

/// Prefill ROI #4 (spec `CHERRY_CONV_COMMIT_GRID`): mode-1 conv state commit launches one workgroup per
/// sequence RUN instead of one per batch row. Strict 0/1, default 1 (GPU-verified -4.72 ms / 4096 tok,
/// 0 bit diffs); 0 opts out. A recorded CB freezes the grid, so the arm rides replay bit 7 (plus `nrun`
/// in the key).
fn conv_rungrid() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        match std::env::var("CHERRY_CONV_RUNGRID") {
            Ok(v) => match v.trim().parse::<u32>() {
                Ok(0) => false,
                Ok(1) => true,
                _ => panic!("CHERRY_CONV_RUNGRID must be 0 or 1 (got {v})"),
            },
            Err(_) => true,
        }
    });
    *ON
}

/// Upper bound on `K::nrun` for the ROI #4 reduced commit grid: above it the arm stays inactive and the
/// legacy `grid.y = n` is used. 64 runs x 9 channel workgroups is already a full RX 6900 XT.
const CONV_RUN_CAP: usize = 64;

/// Prefill ROI #5a (spec: the `CHERRY_CONV_KV_ROPE` predicate widened to prefill): arm `conv_kv_fused`
/// with kv = 1 on prefill visits. Strict 0/1, default 1 (GPU-verified -11.46 ms / 4096 tok, 0 bit diffs);
/// 0 opts out. The decode arm stays `CHERRY_CONV_KV_ROPE`.
fn pf_kv_fuse() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        match std::env::var("CHERRY_PF_KV_FUSE") {
            Ok(v) => match v.trim().parse::<u32>() {
                Ok(0) => false,
                Ok(1) => true,
                _ => panic!("CHERRY_PF_KV_FUSE must be 0 or 1 (got {v})"),
            },
            Err(_) => true,
        }
    });
    *ON
}

/// Prefill ROI #5b (spec `CHERRY_QKVR_ROWS`): four rows per qkvr workgroup (256 threads, one wave64 per
/// row) on prefill. Strict 0/1, default 0; requires `Gpu::wave64` and the ROI #5a arm (replay bit 8).
fn qkvr_4row() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        match std::env::var("CHERRY_QKVR_4ROW") {
            Ok(v) => match v.trim().parse::<u32>() {
                Ok(0) => false,
                Ok(1) => true,
                _ => panic!("CHERRY_QKVR_4ROW must be 0 or 1 (got {v})"),
            },
            Err(_) => false,
        }
    });
    *ON
}

/// Wave E (`CHERRY_PF_QKVR_OPT`, replay bit 25): 4-row workgroups plus the KV=0 grid.y trim 64 -> 48.
/// Strict 0/1, default 1 after the paired ABBA gate (bitwise-identical, KL 0.000000, 60/60
/// `qkvr_rows`); `=0` opts out and restores the exact HEAD dispatch. `spec != 2` keeps parity.
fn pf_qkvr_opt() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| cfg01_default("CHERRY_PF_QKVR_OPT", true));
    *ON
}

/// Prefill ROI #6: `situ_q8` workgroup size (F = 1152 = 36 Q8_1 blocks = 144 threads x 8 values).
/// Strict 0 | 144 | 256; 0 means the legacy 256. Boot-time only (the pipe spec is frozen into recorded CBs).
pub(crate) fn situ_q8_wgs() -> u32 {
    static WGS: std::sync::LazyLock<u32> = std::sync::LazyLock::new(|| {
        match std::env::var("CHERRY_SITU_Q8_WGS") {
            Ok(v) => match v.trim().parse::<u32>() {
                Ok(0) => 256,
                Ok(n @ (144 | 256)) => n,
                _ => panic!("CHERRY_SITU_Q8_WGS must be 0, 144 or 256 (got {v})"),
            },
            Err(_) => 256,
        }
    });
    *WGS
}

/// Prefill ROI #7 (spec `CHERRY_PF_F32SRC`): skip the f32 -> f16 batch-cell round trip on plain prefill
/// (spec == 0): `attn_pf` reads the f32 k/v rows and `kv_commit` quantizes from f32. Strict 0/1, default 0.
/// Not bit-identical by design (removing the f16 rounding); KVarN seal and spec=2 verify stay untouched.
fn pf_no_kvq() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        match std::env::var("CHERRY_PF_NO_KVQ") {
            Ok(v) => match v.trim().parse::<u32>() {
                Ok(0) => false,
                Ok(1) => true,
                _ => panic!("CHERRY_PF_NO_KVQ must be 0 or 1 (got {v})"),
            },
            Err(_) => true, // GPU-verified -9.45 ms / 4096 tok & -22% KL vs short.ref.f32; 0 opts out
        }
    });
    *ON
}

/// Prefill ROI #8 (spec `CHERRY_QSA_PF_MEAN`): `qsa_k` QKB==1 stages the 4-row mean in LDS once per half
/// instead of recomputing it per lane. Strict 0/1, default 1 (GPU-verified -1.29 ms / 4096 tok, 0 bit
/// diffs); 0 opts out (replay bit 10: the pipe spec changes).
fn qsa_k_lds() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        match std::env::var("CHERRY_QSAK_LDS") {
            Ok(v) => match v.trim().parse::<u32>() {
                Ok(0) => false,
                Ok(1) => true,
                _ => panic!("CHERRY_QSAK_LDS must be 0 or 1 (got {v})"),
            },
            Err(_) => true,
        }
    });
    *ON
}

/// The decode-shaped `qsa_k` KB splits its dot EIGHT ways and finalizes in a second dispatch (QKB=2/3/4).
/// Prefill visits keep the block-parallel QKB=1 shape. `n <= 116` bounds the 64-entry partial window.
fn qsa_k_sliced(n: usize) -> bool {
    n <= 116 && std::env::var("CHERRY_QSA_KB").map_or(true, |v| v != "0")
}

/// ROI #10-B: collapse the prefill-only `pfz` key bits on decode/verify segments. Strict 0/1, default 0:
/// a recorded CB must never silently change its replay identity without a paired A/B.
fn cb_pfz_stable() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        match std::env::var("CHERRY_CB_PFZ_STABLE") {
            Ok(v) => match v.trim().parse::<u32>() {
                Ok(0) => false,
                Ok(1) => true,
                _ => panic!("CHERRY_CB_PFZ_STABLE must be 0 or 1 (got {v})"),
            },
            Err(_) => true,
        }
    });
    *ON
}

/// ROI #10-C: arm the guarded conv rewind in the next plain tick's CB instead of a dedicated
/// submit + fence. Strict 0/1, default 1 (verified 0/64 mismatches on 32k spec-check).
fn spec_rewind_merge() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        match std::env::var("CHERRY_SPEC_REWIND_MERGE") {
            Ok(v) => match v.trim().parse::<u32>() {
                Ok(0) => false,
                Ok(1) => true,
                _ => panic!("CHERRY_SPEC_REWIND_MERGE must be 0 or 1 (got {v})"),
            },
            Err(_) => true,
        }
    });
    *ON
}

/// ROI #10-D: sorted-hand stage 2 in `topk.comp`. Strict 0/1, default 1 (4/4 topk selftest ok,
/// paired bench-ram 14.05 -> 13.97 ms/step with QLOAD=7).
pub(crate) fn topk_s2mode() -> u32 {
    static MODE: std::sync::LazyLock<u32> = std::sync::LazyLock::new(|| {
        match std::env::var("CHERRY_TOPK_S2") {
            Ok(v) => match v.trim().parse::<u32>() {
                Ok(0) => 0,
                Ok(1) => 1,
                _ => panic!("CHERRY_TOPK_S2 must be 0 or 1 (got {v})"),
            },
            Err(_) => 1,
        }
    });
    *MODE
}

/// ROI #11: `attn_qsa` load-path bitmask: 1 = BK hoist, 2 = probe dedupe, 4 = unroll-16,
/// 8 = phase-3 V lookahead. Boot-time only (recorded CBs freeze pushes); strict 0..=15, default 7
/// (1+2+4 won paired bench-ram 13.97 ms/step vs 14.04 ms with bit 8).
pub(crate) fn qsa_load_opt() -> u32 {
    static OPT: std::sync::LazyLock<u32> = std::sync::LazyLock::new(|| {
        let raw = std::env::var("CHERRY_QSA_LOAD")
            .or_else(|_| std::env::var("CHERRY_QSA_LOAD_OPT"))
            .ok();
        match raw {
            None => 7,
            Some(v) => match v.trim().parse::<u32>() {
                Ok(x) if x <= 15 => x,
                _ => panic!("CHERRY_QSA_LOAD must be a bitmask in 0..=15 (got {v})"),
            },
        }
    });
    *OPT
}

/// L-025: minimum mmv6 decode grid (workgroups) before lowering the tuned WAVES count. 0 = off; 160 covers
/// all 80 CUs twice on cherry. MoE multiplies the grid by the expert-pair count; verify rounds are untouched.
fn dense_wgs_min() -> u32 {
    static MIN: std::sync::LazyLock<u32> = std::sync::LazyLock::new(|| {
        std::env::var("CHERRY_DENSE_WGS_MIN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    });
    *MIN
}

/// ROI #4 (`qsa_score`): workgroups per row when the recorded grid is capped. The shader strides its
/// block loop by `gl_NumWorkGroups.x * 256`, so the grid is depth-independent (recorded CBs are
/// replayed at any depth) and `nblk <= 65536` needs at most ceil(65536 / (nx*256)) waves. 64 WGs/row
/// covers 16384 blocks per wave (4 waves at the deepest context); with a small context
/// `min(ceil(nblk/256), QSA_SCORE_WGS)` is the old one-wave grid.
const QSA_SCORE_WGS: u32 = 64;

/// `CHERRY_QSA_SCORE_WGS`: 1..=256 overrides the cap for the A/B; 0 (and any value >= the old grid)
/// restores the pre-ROI `ceil(nblk/256)` grid.
fn qsa_score_wgs() -> u32 {
    static WGS: std::sync::LazyLock<u32> = std::sync::LazyLock::new(|| {
        match std::env::var("CHERRY_QSA_SCORE_WGS").ok().and_then(|v| v.trim().parse::<u32>().ok()) {
            Some(0) => 256,
            Some(n) => n.clamp(1, 256),
            None => QSA_SCORE_WGS,
        }
    });
    *WGS
}

/// L-025: stable ascending-expert MoE pair order, default OFF for A/B. The permutation kernel runs right after
/// the router; mmv6 reads ids[64 + z] as the pair index when this is on. mmv7 / grouped paths never use it.
fn moe_sorted() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var("CHERRY_MOE_SORTED").is_ok_and(|v| v == "1"));
    *ON
}

/// L-030: fused mmv6 MoE gate_up SiTU epilogue. Default on; `CHERRY_NO_SITU_FUSE=1` opts out so the same
/// binary can A/B the old mmv6 + situ pair.
fn situ_fuse_on() -> bool {
    static OFF: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var("CHERRY_NO_SITU_FUSE").is_ok_and(|v| v == "1"));
    !*OFF
}

/// Prefill wave 8: fused MoE prefill SiTU + Q8_1 (`situ_q8.comp`, byte-identical to the `situ` +
/// `x_quant` pair it replaces: one wave64 workgroup per (row, expert) pair turns the gate_up rows
/// straight into gemm_mmq XQ = 1 blocks; -30.4 ms @ 4k chunk 2048 / -5.9 ms @ 4k chunk 1024, 0
/// bit-diffs on the xq blocks, gfx1030). Default ON; `CHERRY_SITU_Q8=0` opts out for the A/B.
/// Wired only on the prefill path whose down GEMM takes the XQ = 1 tile (gate at the dispatch).
fn situ_q8_on() -> bool {
    std::env::var("CHERRY_SITU_Q8").map_or(true, |v| v != "0")
}

/// ROI #19: fused prefill MoE `gate+up -> SiTU -> Q8_1` (`gemm_mmq_gu_q8.comp`). One dispatch replaces
/// gemm_moe(gate_up) + situ_q8, writes the down GEMM's Q8_1 blocks straight into `b.act` (zero aliasing,
/// zero VRAM growth). Strict opt-in: only `CHERRY_GU_FUSE_Q8=1` arms it; default 0 keeps the paired A/B.
/// Boot-time only: the dispatch set changes, so the arm rides the replay key (bit 16).
fn gu_fuse_q8_on() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        match std::env::var("CHERRY_GU_FUSE_Q8") {
            Ok(v) => match v.trim().parse::<u32>() {
                Ok(0) => false,
                Ok(1) => true,
                _ => panic!("CHERRY_GU_FUSE_Q8 must be 0 or 1 (got {v})"),
            },
            Err(_) => true, // GPU-verified 0 byte diffs, 100% bit-identical logits, 0/128 spec-check; 0 opts out
        }
    });
    *ON
}

/// ROI #19 + Batch 3B: one layer's gate_up / down pair is eligible for the fused `gemm_mmq_gu_q8`
/// epilogue. gate_up needs an IQ3_XXS (fmt 9) or enabled IQ2 (fmt 6/7/8) dot4 record (canonical row
/// bytes for its format, or SoA planes); down needs an MMQ tile (NVFP4 fmt 11, or IQ4_NL fmt 10 when
/// its arm is on). Shared by the replay-key arm and the per-layer dispatch gate so a CB can never be
/// recorded under one predicate and replayed under the other.
fn gu_fuse_q8_layer(gu: &Tensor, dn: &Tensor) -> bool {
    let gu_ok = (gu.fmt == 9 || (mmq_iq2() && matches!(gu.fmt, 6 | 7 | 8)))
        && (gu.soa.is_some() || crate::model::ggml_block_bytes(gu.fmt)
            .is_some_and(|b| gu.row_bytes == b * (gu.k() / 256)));
    let dn_ok = mmq_active() && (mmq_fmt(dn.fmt) || (mmq_iq4nl() && dn.fmt == 10));
    gu_ok && dn_ok
}

/// Prefill wave 8: conv FFN pre-combine (`conv_precombine.comp`): the top-k routed down rows are
/// summed into one scratch matrix ONCE, so the post-FFN conv runs flags = 1 instead of re-summing
/// k rows per channel per mode (bit-identical: conv.comp xin()'s ascending-e accumulation, same
/// weights; 0 bit-diffs on y and the conv state, gfx1030; -16.1 ms @ 4k chunk 1024, neutral at
/// 2048 - hence the n <= 1024 gate). Default ON; `CHERRY_CONV_PRECOMBINE=0` opts out for the A/B.
fn conv_precombine_on() -> bool {
    std::env::var("CHERRY_CONV_PRECOMBINE").map_or(true, |v| v != "0")
}

/// Decode P2.1: ONE fused K+V short-conv dispatch (conv_kv_fused.comp), bit-identical to the two conv.comp
/// calls it replaces. Default ON; `CHERRY_NO_CONV_FUSE=1` opts out so the same binary A/Bs the old pair.
fn conv_kv_fuse() -> bool {
    std::env::var("CHERRY_NO_CONV_FUSE").is_err()
}
/// ROI #20: fold qkvr's K clip / V rmsnorm (+ rot&2 / rot&4 Hadamard) into `conv_kv_fused`.
/// Strict opt-in: only `CHERRY_CONV_KV_ROPE=1` arms it; default 0 keeps the qkvr pair intact.
/// Boot-time only: recorded CBs freeze their dispatch set, so the arm rides the replay key.
fn conv_kv_rope() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        match std::env::var("CHERRY_CONV_KV_ROPE") {
            Ok(v) => match v.trim().parse::<u32>() {
                Ok(0) => false,
                Ok(1) => true,
                _ => panic!("CHERRY_CONV_KV_ROPE must be 0 or 1 (got {v})"),
            },
            Err(_) => false,
        }
    });
    *ON
}

/// ROI #20: fold the qkvr Q clip / fwht and the reltab R bias into `attn3` (spec ids 8/9).
/// Strict opt-in: `CHERRY_ATTN3_QB=1`; default 0 leaves both spec constants at 0.
fn attn3_qb() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        match std::env::var("CHERRY_ATTN3_QB") {
            Ok(v) => match v.trim().parse::<u32>() {
                Ok(0) => false,
                Ok(1) => true,
                _ => panic!("CHERRY_ATTN3_QB must be 0 or 1 (got {v})"),
            },
            Err(_) => false,
        }
    });
    *ON
}

/// ROI #20 follow-up: the K/V half of the fusion is legal on EVERY decode layer, including all
/// QSA full visits. `conv_kv_fused` with kv=1 performs qkvr's K clip + FWHT and V rmsnorm + FWHT;
/// qkvr then runs with KV=0 (Q/R only) and reltab stays in place. It does not depend on attn3's
/// QB/TAB path, so CHERRY_CONV_KV_ROPE can be A/B'd alone.
/// Prefill ROI #5a: `CHERRY_PF_KV_FUSE` widens the same arm to prefill; the decode arm keeps its own
/// toggle so each can be A/B'd (and reverted) independently.
fn conv_kv_fuse_arm(k: &K) -> bool {
    conv_kv_fuse()
        && (if k.pf() { pf_kv_fuse() } else { conv_kv_rope() })
        && !k.emu && !(k.n >= 2 && pf_fam("attn")) && !attn_pf_off() && !skip("conv")
}

/// Decode P0 (plan rank 1): fold the two post convolutions into the depth mix that consumes them
/// (`mix_a_conv.comp`, bitwise vs the conv.comp mode 2 + mix_a.comp pair it replaces). Validated
/// shapes: n = 1 and single-run n = 2..8 (spec-2 verify, `runs1`), plus n = 2..8 all-singleton
/// plain-decode rows (each row reads its own tick descriptor, `nrun == n`). The n >= 2 conv-state
/// commit runs in the phase-2 mix_b so no phase-1 tap read is still in flight. Default ON;
/// `CHERRY_NO_MIX_CONV=1` opts out so the same binary A/Bs the split dispatches.
fn mix_conv_fuse() -> bool {
    std::env::var("CHERRY_NO_MIX_CONV").is_err()
}

/// P5 §5.3: bit-exact MoE weight dedup for ungrouped 2..=8-row batches (spec verify, multi-row decode):
/// `router_dedup` replaces the router.comp tail and builds the unique-expert worklist that
/// `mmv6_moe_dedup` consumes at gemm_down (each expert's weight bytes decoded once per item, every pair
/// keeps its own rows and accumulator). Default ON; `CHERRY_NO_MOE_DEDUP=1` restores router.comp + mmv6.
/// Routed only where measured (gfx1030 cold DRAM 2.17-2.23x): NVFP4 (fmt 11) + IQ4_NL (fmt 10,
/// coda layers 20-23, see `moe_dedup_iq4nl`) down projection.
fn moe_dedup_on() -> bool {
    std::env::var("CHERRY_NO_MOE_DEDUP").is_err()
}

/// P5 §5.3: opt-in bit-exact gate_up dedup (IQ3_XXS, fused SiTU):
/// `CHERRY_MOE_DEDUP_GU=1` enables A/B (default OFF: with the 2026-11-30 epilogue/UNR=1/W8/direct-grid
/// promotion the cold bench reaches 1.02-1.03x over the sorted-direct mmv6 3408 at gate_up n=4 and parity
/// at n=8, but the sorted-direct path (§2) needs no indirect table and stays the production choice).
fn moe_dedup_gu() -> bool {
    std::env::var("CHERRY_MOE_DEDUP_GU").is_ok_and(|v| v == "1")
}

/// §2 (audit spec 2026-11-30): expert-ID sorted dispatch for the DIRECT ungrouped gate_up / down mmv6
/// dispatches while `router_dedup` is active. Its Phase 3 mirror-writes the exact `moe_pair_order`
/// permutation into ids[64..64+pairs] (L-025 math: same destinations and dot products, only grid.z order
/// -> bit-identical), so the sorted stream costs ZERO extra dispatches: the L-025 pass below is skipped
/// and the mmv6 pipelines get their SORTED constant. Default ON with dedup; `CHERRY_MOE_DEDUP_SORT=0`
/// restores the plain grid.z order (and re-enables moe_pair_order under CHERRY_MOE_SORTED=1) for a clean
/// full-model verify A/B (adopt at >= 2%, delete otherwise - ground rule 4).
fn moe_dedup_sort() -> bool {
    std::env::var("CHERRY_MOE_DEDUP_SORT").is_ok_and(|v| v != "0")
}

/// IQ4_NL (fmt 10) `ffn_down_exps` on the `moe_down_dedup` gate (coda layers 20-23 of the mainline
/// UD-IQ3_XXS quant): the shader has the full FMT = 10 branch + forced table staging, IQ4_NL is the
/// same 648 B/row as NVFP4 (identical rpw 16 / WAVES 8 / gx 18 grid, no per-expert scale tensor ->
/// b.ones, bit-identical escale), and the kernel-kb 2026-11-29 "parity" note covered fmt 9/11
/// timings only - fmt 10 was bit-diffed, never timed. Default ON; `CHERRY_MOE_DEDUP_IQ4NL=0`
/// restores the fmt-11-only gate + sorted-direct mmv_moe fallback for a clean A/B (adopt at >= 2%
/// coda ms/step, delete otherwise - ground rule 4).
fn moe_dedup_iq4nl() -> bool {
    // map_or(true, ..): default ON when the env is UNSET (is_ok_and would read unset as false and
    // silently gate IQ4_NL back to the mmv_moe fallback - the wave-3 prof bug, 32 blk.20..23 moe_down)
    std::env::var("CHERRY_MOE_DEDUP_IQ4NL").map_or(true, |v| v != "0")
}

/// mmv6_moe_dedup specialization [FMT, G, TLDS, WAVES, WG, RPW, SITU, MAXR, UNR]: the GPU-verified config
/// (kernel-kb 2026-11-30; promoted 2026-11-30 from the /tmp/mmv6_dedup_final A/B: PAIR_N-bounded dot body
/// AND epilogue, UNR = 1, WAVES = 8, direct fixed grid - 0 bit-diffs, spill-free, 1.03x gate_up n=4 /
/// 1.01x down n=8 over mmv6 3408 on the cold bench). MAXR pairs per worklist item; router_dedup splits
/// larger experts into items, so the router push and both dedup specs MUST take the same value from
/// `dedup_maxr` (n * top_k <= 64 pairs, grid <= 64 items: items <= pairs, since ceil(c/4) <= c).
pub(crate) const DEDUP_MAXR: u32 = 4;
/// The `CHERRY_MOE_DEDUP_MAXR=8` A/B value: kept for the override arm + the selftest MAXR=8 bit-diff.
pub(crate) const DEDUP_MAXR_WIDE: u32 = 8;

/// Flat 4 for every n (reverted 2026-11-30 after the GPU A/B): MAXR 8 at n=8 reached zero splits
/// (cnt[e] <= 8 = one item/expert, -23.6% cold, /tmp/mmv6_dedup_opt_report) but REGRESSED in-engine:
/// moe_down_dedup 3.822 -> 4.059 ms/step (+0.53 ms/verify, W=3 stream) - acc[8]/xrow[8] VGPR
/// pressure under real routing. At MAXR 4, n=8 experts with 5..8 pairs split into two items
/// (bit-exact, the pre-Wave-3 production config). `CHERRY_MOE_DEDUP_MAXR=8` keeps the wide value
/// A/B-testable (adopt only at >= 2% in-engine, ground rule 4).
#[inline]
pub(crate) fn dedup_maxr() -> u32 {
    std::env::var("CHERRY_MOE_DEDUP_MAXR")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(DEDUP_MAXR)
}
pub(crate) const DEDUP_WAVES_DN: u32 = 2; // NVFP4 down: RPW 16 x WAVES 2 = 32 rows/WG (2304 rows -> 72 WGs; cold-DRAM n=8: 361 -> 401 GB/s = 79.1 % of 507, -1.202 ms/verify, 0 bit-diffs)
pub(crate) const DEDUP_WAVES_GU: u32 = 8; // IQ3_XXS gate_up SITU=1: RPW/2 rows x WAVES 8
pub(crate) const DEDUP_UNR: u32 = 1;      // compiler-unrolled superblock loop (the tuned mmv6 3408 flavor)
/// Direct fixed grid.y for the dedup dispatches: items <= pairs <= 64 (host contract), and the shader's
/// workgroup-uniform `it >= items[0]` guard retires every surplus item workgroup before its first barrier.
pub(crate) const DEDUP_GRID_ITEMS: u32 = 64;

/// Decode P2.3 / ROI #19: depth mix on the wave32 pipelines (mix_a_32 / mix_b_32, and the fused
/// mix_a_conv_32 when a mix carries a deferred conv): requiredSubgroupSize = 32, D / 32 = 72 partial
/// slices instead of 9. Decode-sized batches (n <= 16). Opt-in: `CHERRY_MIX32=1` enables it; default
/// OFF until the owner has run the paired GPU A/B + KL + spec-check on the corrected polarity. The
/// wave32 tree is not bit-identical to wave64, but row-count invariant (selftest filter mix32).
fn mix32_on() -> bool {
    std::env::var("CHERRY_MIX32").is_ok_and(|v| v == "1")
}

/// ROI #2: row-key budget for the prefill chunk size. The budget is per dispatch (`n * ck` keys, the
/// partials scale as `n * nch * 8 * 1568`), so a wide prefill batch gets the smallest chunk that keeps
/// `nch` under control instead of trading merge work for occupancy. Only batches with `n >= 128` use it;
/// decode keeps the n-independent chunk so spec-verify rows stay bit-identical to solo.
const PF_ROWKEY_BUDGET: usize = 7_300_000;

/// ROI #2: prefill row-key budget toggle. Strict 0/1, default 0 (initial landing arm: a clean paired A/B);
/// 1 enables `PF_ROWKEY_BUDGET`. Parsed once at boot, like the other spec toggles.
fn pf_chunk_budget() -> usize {
    static B: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| {
        match std::env::var("CHERRY_PF_CHUNK_BUDGET") {
            Ok(v) => match v.trim().parse::<u32>() {
                Ok(0) => 0,
                Ok(1) => PF_ROWKEY_BUDGET,
                _ => panic!("CHERRY_PF_CHUNK_BUDGET must be 0 or 1 (got {v})"),
            },
            Err(_) => PF_ROWKEY_BUDGET, // GPU-verified -34.5 ms attn_merge / 4096 tok; 0 opts out
        }
    });
    *B
}

/// (keys per chunk, chunks) for `n` rows over up to `maxkeys` keys: the partials of all rows fit PART_BYTES.
/// `budget != 0` raises the chunk size for prefill-sized batches so fewer partials are merged (ROI #2).
fn attn_chunk_with_budget(n: usize, maxkeys: usize, min: usize, budget: usize) -> (usize, usize) {
    let nch_max = (PART_BYTES / (n * 8 * 392 * 4)).max(1);
    // never divide by ck == 0, even for maxkeys == 0 AND min == 0
    let mut ck = maxkeys.div_ceil(nch_max).max(min).next_multiple_of(256).max(256);
    if n >= 128 && budget != 0 {
        let want = (budget / n).max(256).next_multiple_of(256);
        ck = ck.max(want.min(maxkeys.next_multiple_of(256)));
    }
    (ck, maxkeys.div_ceil(ck)) // maxkeys == 0 => (256, 0), no division by zero
}

/// (keys per chunk, chunks) for `n` rows over up to `maxkeys` keys: the partials of all rows fit PART_BYTES
fn attn_chunk(n: usize, maxkeys: usize, min: usize) -> (usize, usize) {
    attn_chunk_with_budget(n, maxkeys, min, pf_chunk_budget())
}

/// (ck, nch) published in the tick for `which`, derived ONLY from replay-key fields (`nb`, `maxkeys`,
/// `spec`). Callers pass the actual row count; this helper rounds it exactly like `write_tick` does.
fn attn_tick_chunk(n: usize, spec: u8, maxkeys: (u32, u32), which: u32) -> (usize, usize) {
    let nb = if spec == 2 { n.min(NMAX) } else { n.next_power_of_two().min(NMAX) };
    if which == 0 {
        attn_chunk(nb, maxkeys.0 as usize, ckf_min())
    } else {
        attn_chunk(nb, maxkeys.1 as usize, 256)
    }
}

/// ROI #3: `attn_merge` grid (n, 8) with three query heads per kv head (`G3H = 1`). Landing default 0
/// (clean paired A/B); after the gate the default becomes `k.pf() && k.n >= gemm_min()`, which is identical
/// to `k.pf()` for every normal prefill and keeps n <= 8 decode on the (n, 24) grid. Strict 0/1.
fn merge_3h(k: &K) -> bool {
    static ON: std::sync::LazyLock<Option<bool>> = std::sync::LazyLock::new(|| {
        match std::env::var("CHERRY_ATTN_MERGE_3H") {
            Ok(v) => match v.trim().parse::<u32>() {
                Ok(0) => Some(false),
                Ok(1) => Some(true),
                _ => panic!("CHERRY_ATTN_MERGE_3H must be 0 or 1 (got {v})"),
            },
            Err(_) => None,
        }
    });
    ON.unwrap_or(k.pf() && k.n >= gemm_min())
}

/// ROI #3: `attn_merge` single-chunk fast path (`C1 = 1`). Host only sets it when the tick says one chunk
/// fits the whole visited range. Strict 0/1, default 0 (clean paired A/B).
fn merge_c1_on() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        match std::env::var("CHERRY_ATTN_MERGE_C1") {
            Ok(v) => match v.trim().parse::<u32>() {
                Ok(0) => false,
                Ok(1) => true,
                _ => panic!("CHERRY_ATTN_MERGE_C1 must be 0 or 1 (got {v})"),
            },
            Err(_) => true, // GPU-verified 1024 B LDS & -2.4 ms over 3H; 0 opts out
        }
    });
    *ON
}

/// gemm2: waves past the item's tokens skip the math (AUX_WSKIP=0: off). The wave-uniform form (scalar branch); the
/// first, lane-derived form coincided with card B hangs, but card B also hangs without it (LOG L-020 / L-022)
fn wskip() -> u32 {
    std::env::var("AUX_WSKIP").map_or(1, |v| (v != "0") as u32)
}

/// L-020a5: shaderFloat16 support of the opened device (`Gpu::open` clears it when the driver does
/// not report it; a toggle explicitly requested as 1/2 fails the boot instead).
static F16_SUPPORT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
pub fn set_f16_support(ok: bool) {
    F16_SUPPORT.store(ok, std::sync::atomic::Ordering::Relaxed);
}
pub(crate) fn f16_supported() -> bool {
    F16_SUPPORT.load(std::sync::atomic::Ordering::Relaxed)
}

/// dot4 prefill GEMM (gemm_mmq): opt-in with CHERRY_MMQ=1; `Gpu::open` clears support when the device lacks
/// Vulkan 1.3 shaderIntegerDotProduct (or VK_KHR_shader_integer_dot_product), so the f32 gemm2 stays the contract.
static MMQ_SUPPORT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
pub fn set_mmq_support(ok: bool) {
    MMQ_SUPPORT.store(ok, std::sync::atomic::Ordering::Relaxed);
}
/// Formats whose expanded weights fit signed i8 exactly (playbook §8.16); IQ4_NL stays on gemm2,
/// while canonical Q5_K routes to the CHERRY_MMQ_Q5K v5 dot4 arm and is absent from this list.
/// NVFP4 joins the set in v2: 2 * E2M1 is an exact signed i8 ([-12, 12]), the ue4m3 sub-block scale halves.
pub fn mmq_fmt(fmt: u32) -> bool {
    matches!(fmt, 2 | 3 | 5 | 9 | 11)
}
/// CHERRY_MMQ=1 on a device with shaderIntegerDotProduct (format-agnostic half of `mmq_on`)
fn mmq_active() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var("CHERRY_MMQ").is_ok_and(|v| v == "1"));
    *ON && MMQ_SUPPORT.load(std::sync::atomic::Ordering::Relaxed)
}
pub fn mmq_on(fmt: u32) -> bool {
    mmq_active() && mmq_fmt(fmt)
}

/// gemm_mmq v3: XQ = 1 consumes x_quant.comp's pre-quantized Q8_1 activations; CHERRY_MMQ_NO_XQ=1
/// restores the v2 on-the-fly f32 quantization (clean A/B comparison). v4 fix: the predicate was
/// inverted - the default ran XQ = 0 and the "NO_XQ" switch enabled XQ = 1.
fn mmq_xq() -> bool {
    !std::env::var("CHERRY_MMQ_NO_XQ").is_ok_and(|v| v != "0")
}
/// Strict 0/1 boot-time toggles. Unset uses `default`; "0"/"1" (trimmed) override; anything else
/// fails the boot instead of silently selecting an unmeasured arm. Cached per call site with LazyLock
/// so dispatch and the replay key can never disagree mid-process.
fn cfg01_default(name: &str, default: bool) -> bool {
    std::env::var(name).map_or(default, |v| match v.trim() {
        "0" => false,
        "1" => true,
        other => panic!("{name} must be 0 or 1 (got {other})"),
    })
}
fn cfg01(name: &str) -> bool {
    cfg01_default(name, false)
}
/// Phase 3 opt-in: batched DFly2-KV verify (B<=4) and its prefill-family arms. Default 0;
/// CHERRY_SPEC_B4=1 changes the verify numerics (different reduction order at n>=16), so a
/// bundle never picks it up silently. LazyLock keeps dispatch and replay keys in agreement.
pub(crate) fn spec_b4() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| cfg01_default("CHERRY_SPEC_B4", false));
    *ON
}
/// One predicate for every gate that used to read `spec != 2`: with the opt-in off the shipped
/// bit-lossless 8-row verify path is byte-identical.
pub(crate) fn spec_prefill(spec: u8) -> bool {
    spec != 2 || spec_b4()
}
/// Batch 3B: IQ2_XXS / IQ2_XS / IQ2_S (fmt 6/7/8) gate_up on gemm_mmq's v_dot4 tile. Default on;
/// `CHERRY_MMQ_IQ2=0` opts out to the gemm2 contract path (boot-time replay bit 17).
fn mmq_iq2() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| cfg01_default("CHERRY_MMQ_IQ2", true));
    *ON
}
/// Batch 3B: IQ4_NL (fmt 10) down on gemm_mmq_v5's v_dot4 tile. Default on;
/// `CHERRY_MMQ_IQ4NL=0` opts out (boot-time replay bit 18).
fn mmq_iq4nl() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| cfg01_default("CHERRY_MMQ_IQ4NL", true));
    *ON
}

/// MoE-down opt (replay bit 26): the ue4m3 LUT / IQ4_NL pre-mask changes are bit-exact and ship in
/// every arm; the TK=64 down tile is a STRICT opt-in (`CHERRY_PF_MOE_DOWN_OPT=1`, default 0) until
/// the paired shaderstats (VGPR <= 128, Scratch = 0, 2 WG/CU) and ABBA gates pass on the owner's card.
/// Only `pf && spec != 2` arms it; decode and speculative verify keep the shipped TK=32 tile.
fn pf_moe_down_opt() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| cfg01_default("CHERRY_PF_MOE_DOWN_OPT", true));
    *ON
}

/// L-073 Target 1: zero-roundtrip ctrl_down via `gemm2.comp` NORM_PROLOGUE (constant_id 13).
/// The exact 64x128 / TK=16 / KS=16 tile is kept: ctrl modes 3/4 write only inv_rms into
/// c.cg's first n*2 floats and gemm2 scales raw cur/msg loads in-register, so the f32 product
/// and the full split-K sum order are unchanged. Strict 0/1, default 1 after the owner's paired
/// ABBA (ctrl_down 55.1 -> 47.1 ms, ctrl 18.8 -> 13.6 ms; 1.63 s / 2513 tok/s) and 100% bitwise
/// identical (KL 0.000000). Replay bit 30 keeps the changed dispatch set frozen.
/// Like the other zero-IO arm it ignores `AUX_PROF` so the profiler can time the new pipeline.
fn pf_ctrl_norm_prologue() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| cfg01_default("CHERRY_PF_CTRL_NORM_PROLOGUE", true));
    *ON
}
/// Pure form of the NORM_PROLOGUE gate, shared by the dispatch and its replay bit.
pub(crate) fn pf_ctrl_norm_gate(pf: bool, spec: u8, emu: bool, skipped: bool, enabled: bool) -> bool {
    pf && spec_prefill(spec) && !emu && !skipped && enabled
}
/// Wave D: dense Q8_0 prefill XQ2 (register-resident X) behind replay bit 24. Strict 0/1,
/// default 0 until the paired GPU A/B and shaderstats gate pass. Only `pf && spec != 2` arms
/// it; decode and speculative verify keep the 100-B push and LDS X staging by construction.
fn dense_q8_regx() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| cfg01_default("CHERRY_DENSE_Q8_REGX", true));
    *ON
}
/// Single guard for the REGX push field: a zero `xq2` under REGX=1 is a GPUVM fault (the shader
/// dereferences the record base unconditionally), never a benign wrong answer.
pub(crate) fn ensure_xq2(xq2: u64) -> Result<()> {
    ensure!(xq2 != 0, "CHERRY_DENSE_Q8_REGX: xq2 push must be non-zero");
    Ok(())
}
/// Dense v5: force TK=32 where K and the split slice allow it, replay bit 12.
fn dense_tk32() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| cfg01("CHERRY_DENSE_TK32"));
    *ON
}
/// Dense v5: RN=4 (TN=64) instead of RN=8, replay bit 13.
fn dense_rn4() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| cfg01("CHERRY_DENSE_RN4"));
    *ON
}
/// Dense fmt 4: the Q5_K dot4 arm is the default (SLAM-DUNK in Batch 3A); `CHERRY_MMQ_Q5K=0` opts
/// out to the gemm2 contract path, replay bit 14.
fn mmq_q5k() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| cfg01_default("CHERRY_MMQ_Q5K", true));
    *ON
}

/// mmv7_q8_dot4.comp (L-037): dense Q8_0 x Q8_1 batched mat-vec on v_dot4_i32_i8 - 8 packed-byte
/// dots per 32-weight block, ONE fma per token, no LUT / dequant / int->float per weight; the token's
/// Q8_1 blocks (x_quant layout) are staged in LDS (SG = 64, RPW = 4, XLD = 1: 3 KiB at NB = 4).
/// Cold-DRAM verify pools, RX 6900 XT (kernel-kb 2026-11-30_mmv7-q8-dot4): 441-442 GB/s (87 % of
/// 507) at NB = 4, 399-414 GB/s (79-82 %) at NB = 8; -0.95 ms/verify @ n = 4, -2.40 ms @ n = 8.
/// Gated n = 1..=8 (2026-11-30): single-row decode
/// takes the SAME Q8_1 path as verify (NB = 1 is legal: 768 B LDS, 48 staging slots), which is what
/// makes widths 0/1/3/7 agree to 6 decimals - the pre-gate W=0 mismatch was exactly FP32-X n=1
/// vs Q8_1-X n>=2. W=7 -3.2 ms/verify (49.5 -> 53.6 tok/s), W=3 70.2 -> 73.9 tok/s.
/// PROMOTED 2026-11-30: default ON (quantized activations differ from mmv7's f32 dots at the Q8_1
/// level, but decode == verify); `CHERRY_MMV7_Q8_DOT4 = 0` opts out for a clean A/B and keeps every
/// tuned mmv / mmv3 / mmv4 / mmv6 / mmv7 choice untouched - after spec-check --widths 0,1,3,7
/// (0 mismatches) + short.tokens KL gate (mean KL 0.000001, top-1 100 %).
fn mmv7_q8_dot4() -> bool {
    std::env::var("CHERRY_MMV7_Q8_DOT4").map_or(true, |v| v != "0")
}

/// mmv7_q5_q6_dot4.comp (L-037 extension): dense Q5_K / Q6_K x Q8_1 batched mat-vec on the same
/// v_dot4_i32_i8 design (FMT spec constant; Q5_K: 8 dots + one fma + the -dmin*mn*xsum term per
/// 32-value group; Q6_K: 4 dots + one fma per 16-value half, signed i8 sub-scales). Cold-DRAM
/// pools, RX 6900 XT (kernel-kb 2026-11-30_mmv7-q5-q6-dot4): Q5_K head (201024 x 2304) 464.3 GB/s
/// (91.6 % of 507) at NB = 8, 1105 -> 687 us, -0.418 ms/verify, and 480.5 (94.8 %) at NB = 4,
/// 760 -> 664 us, -0.097; Q6_K q (3072 x 2304, 12 visits) 37.0 -> 19.6 us at NB = 8 (-0.209
/// ms/verify), 24.1 -> 16.3 at NB = 4 (-0.093), with the q4_pf hoist sharing the x_quant.
/// ON by default when `mmv7_q8_dot4()` is on; `CHERRY_MMV7_Q56_DOT4 = 0` opts out for a clean
/// A/B (= 1 forces it on with the Q8_0 dot4 off).
fn mmv7_q56_dot4() -> bool {
    std::env::var("CHERRY_MMV7_Q56_DOT4").map_or_else(|_| mmv7_q8_dot4(), |v| v != "0")
}

/// ROI #18: Q4_K (fmt 3) arm of `mmv7_q5_q6_dot4.comp`. Verified on RX 6900 XT: selftest q4_dot4
/// 16/16 (relL2 3.5e-8..5.1e-8), 32k spec-check W=0,1,3 0/64 mismatches, paired bench-ram 32768
/// 13.97/14.00 ms vs 14.00/14.14 ms baseline. ON by default with `mmv7_q56_dot4()`; `=0` opts out.
fn mmv7_q4_dot4() -> bool {
    std::env::var("CHERRY_MMV7_Q4_DOT4").map_or_else(|_| mmv7_q56_dot4(), |v| v != "0")
}

/// gemm_mmq v5 (prefill wave 5): v4 numerics (16/16 bit-identical on the 6900 XT), coalesced
/// Q8_0/Q6_K/NVFP4 staging, 16-entry FP4 nibble LUT and an RM spec constant (0 spilled VGPRs).
/// ON by default with CHERRY_MMQ=1; CHERRY_NO_MMQ_V5=1 falls back to gemm_mmq v4 for a clean A/B.
fn mmq_v5() -> bool {
    std::env::var("CHERRY_NO_MMQ_V5").is_err()
}

/// gemm_mmq v6 (prefill wave 6): wave32 pipelines (`Gpu::pipe_w32`) for both mmq shaders - on the 6900 XT
/// wave32 beat wave64 on every format (+0.9 % to +6.1 %), 128 VGPRs / 8 subgroups per SIMD on both tiles.
/// ON by default when the device can force a 32-lane subgroup; CHERRY_MMQ_W64=1 keeps wave64 for a clean A/B.
fn mmq_w32() -> bool {
    std::env::var("CHERRY_MMQ_W64").is_err()
}

/// gemm_mmq v7 (prefill wave 7): IQ3_XXS MoE gate_up on the A256 tile (RM = 4 -> TM = 64, RN = 4,
/// TK = 64, RAW = 0): 80 VGPRs / 12 subgroups per SIMD / 0 spills, 80/80 bit-exact vs the v4+LUT tile,
/// +14.8 % on the ragged gate_up shapes of the 6900 XT. ON by default when `mmq_active() && mmq_v5()`;
/// CHERRY_NO_A256=1 falls back to gemm_mmq v4+LUT (RM = 8, 128-row item tiles) for a clean A/B.
fn mmq_a256() -> bool {
    std::env::var("CHERRY_A256").is_ok_and(|v| v == "1")
}

/// Does the prefill gate_up list (gemm_moe's `pitems`) dispatch on the v5 A256 tile? The predicate
/// doubles as the moe_route row-tile selector: A256 tiles are 64 rows tall (RM = 4 x TX = 16), the
/// v4+LUT tile 128. Must match gemm_moe's own gate exactly (same tile-shape inputs).
fn moe_gu_a256(t: &crate::model::Tensor) -> bool {
    let (tn, tx, _tk) = moe_gu();
    mmq_active() && mmq_v5() && mmq_a256() && t.fmt == 9 && tn == 64 && tx == 16 && t.k() % 64 == 0
}

/// L-020a5: packed-f16 gemm2 LDS staging + f32-accumulator dots - REJECTED (kernel-kb
/// gemm2-attn-pf_fp16-lds-staging_attempt01: ACO emits no packed FP16 instruction from this
/// pattern), so the default is OFF; `CHERRY_GEMM2_F16=1` probes the f16 tiles, FP32 is the contract.
pub fn gemm2_f16() -> u32 {
    (f16_supported() && std::env::var("CHERRY_GEMM2_F16").is_ok_and(|v| v == "1")) as u32
}

/// L-025: f16 score matrix in dspark_attn (24 KiB LDS -> 2 WGs/CU). Off by default; it changes draft ids only,
/// never the target's verify path, so greedy token streams must stay bit-identical (G3 gate).
pub fn dspark_f16s() -> u32 {
    (f16_supported() && std::env::var("CHERRY_DSPARK_F16S").is_ok_and(|v| v == "1")) as u32
}
fn gemm2_swizzle(moe: bool) -> u32 {
    if moe { return 1; }
    std::env::var("CHERRY_GEMM2_SWIZZLE").ok()
        .and_then(|v| v.trim().parse::<u32>().ok())
        .filter(|&s| s == 1 || s == 4 || s == 8).unwrap_or(1)
}

/// L-020a5 / L-041 / L-042: packed-f16 attn_pf K/V staging + f32-accumulator dots (1), packed-f16 QK with an
/// f16 accumulator and f32 promote (2, `v_pk_fmac_f16`), arm 2 plus a packed-f16 PV accumulator promoted
/// to the f32 acc once per 16-key block (5), or signed-i8 QK (`v_dot4_i32_i8`, per-32 amax/127) stacked
/// on that f16 PV accumulator (6). Independent of `gemm2_f16` for A/B isolation.
/// The env is parsed once at first use (no mid-process flip); default 0 (FP32) and 1 stay as shipped.
fn parse_attn_pf_f16(raw: Option<&str>) -> u32 {
    match raw.map(str::trim) {
        Some("5") => 5,
        Some("6") => 6,
        Some("2") => 2,
        Some("1") => 1,
        _ => 0,
    }
}
static ATTN_PF_F16_PARSED: std::sync::LazyLock<u32> = std::sync::LazyLock::new(|| {
    parse_attn_pf_f16(std::env::var("CHERRY_ATTN_PF_F16").ok().as_deref())
});
pub fn attn_pf_f16() -> u32 {
    if !f16_supported() { return 0; }
    *ATTN_PF_F16_PARSED
}
/// Spec=2 verify rows keep the shipped arm-1 staging even when arm 2 / 5 is armed in the process.
pub fn attn_pf_f16_eff_word(arm: u32, spec: u8) -> u32 {
    if spec == 2 { arm.min(1) } else { arm }
}
pub fn attn_pf_f16_eff(spec: u8) -> u32 {
    attn_pf_f16_eff_word(attn_pf_f16(), spec)
}

/// AUX_PF_FAM=dense,attn,moe: batches of 2+ rows run those kernel families on the prefill kernels (debugging)
fn pf_fam(f: &str) -> bool {
    std::env::var("AUX_PF_FAM").is_ok_and(|v| v.split(',').any(|x| x == f))
}
/// Pure form of the mmv_l -> GEMM routing condition. Factored out so a unit test can prove that
/// prefill `o` (K=3072) reaches gemm_inner (and therefore REGX bit 24), not the decode dot4 path.
pub(crate) fn pf_gemm_route(pf: bool, n: usize, acc: bool, emu: bool, k: usize) -> bool {
    (pf || n >= 2 && pf_fam("dense")) && !acc && !emu && k % 64 == 0
}

/// L-027 Card B: fused router GEMV + top-k (`router_fused`). Bit-exact but measured ~+1.4 ms/step
/// at 300/W=3 on cherry, so OPT-IN (`CHERRY_ROUTER_FUSED=1`); the old pair is the default.
/// Both spellings are accepted (the plan's `CHERRY_ROUTER_FUSE` and the deploy toggle).
fn router_fused_on() -> bool {
    std::env::var("CHERRY_ROUTER_FUSED").or_else(|_| std::env::var("CHERRY_ROUTER_FUSE")).is_ok_and(|v| v == "1")
}

/// ROI #16: n=1-only bit-exact fused router GEMV + max8 (`router_gemv1`). Strict opt-in behind
/// `CHERRY_ROUTER_GEMV1=1` until the paired GPU A/B lands; the mmv + router pair stays default.
fn router_gemv1_on() -> bool {
    std::env::var("CHERRY_ROUTER_GEMV1").is_ok_and(|v| v == "1")
}
/// ROI #16: replay-key arm bit; the new n=1 arm wins over `CHERRY_ROUTER_FUSED`'s bit 0.
const ARM_ROUTER_GEMV1: u32 = 1 << 4;
/// ROI #20: the full conv_kv_fused + attn3 fusion changes the recorded dispatch set (qkvr and
/// reltab disappear) and push layout. Bit 5 keeps a toggled binary from replaying an unfused CB.
const ARM_ATTN_FUSE: u32 = 1 << 5;
/// ROI #20 follow-up: the K/V-only arm changes conv_kv_fused's push and qkvr's spec word (KV=0)
/// on all eligible layers, including QSA visits that cannot use attn3's QB/TAB path. Prefill ROI #5a
/// rides the same bit (the prefill arm changes the same dispatch set).
const ARM_CONV_KV_ROPE: u32 = 1 << 6;
/// Prefill ROI #4: the mode-1 conv commit grid is `nrun` instead of `n` (bit 7).
const ARM_CONV_RUNGRID: u32 = 1 << 7;
/// Prefill ROI #5b: qkvr launches four rows per workgroup (bit 8).
const ARM_QKVR_4ROW: u32 = 1 << 8;
/// Prefill ROI #7: `attn_pf` reads the f32 k/v rows and `kv_commit` quantizes from f32 (bit 9).
const ARM_PF_NO_KVQ: u32 = 1 << 9;
/// Prefill ROI #8: `qsa_k` QKB==1 stages the block mean in LDS (bit 10).
const ARM_QSAK_LDS: u32 = 1 << 10;
/// Batch 3A: prefill-only replay bits. Bit 11 freed by the reverted IQ3 RAW128 attempt; TK32/RN4
/// stay clean opt-ins at 0, Q5_K dot4 is default-on and gated by its opt-out at bit 14; bit 26 is
/// claimed by the MoE-down opt.
const ARM_DENSE_TK32: u32 = 1 << 12;
const ARM_DENSE_RN4: u32 = 1 << 13;
const ARM_MMQ_Q5K: u32 = 1 << 14;
/// ROI #19: the fused gate_up -> SiTU -> Q8_1 dispatch replaces two kernels and changes the XQ source
/// of gemm_down (`b.act` instead of `b.xq`). Bit 16 keeps a toggled binary from replaying the old CB.
// Bit 11 stays dead (reverted RAW128 attempt); bit 15 is the zero-roundtrip prefill IO arm.
const ARM_PF_CTRL_IO: u32 = 1 << 15;
const ARM_GU_FUSE_Q8: u32 = 1 << 16;
/// Batch 3B: IQ2 fmt 6/7/8 gate_up and IQ4_NL fmt 10 down change the prefill dispatch set; bits 17/18
/// keep a toggled binary from replaying a CB recorded on the other arm.
const ARM_MMQ_IQ2: u32 = 1 << 17;
const ARM_MMQ_IQ4NL: u32 = 1 << 18;

/// Wave D: XQ2 transpose dispatches and the 120-B REGX push change the recorded GEMM set (bit 24).
const ARM_DENSE_Q8_REGX: u32 = 1 << 24;

/// PK-FMA arm changes attn_pf's spec word on every `pf_visit` (bit 23). Packed-f16 PV arms 5/6 change it
/// too (bit 28) and int8-QK arm 6 changes it again (bit 29); bit 27 is the fmt-9 BSOA layout arm.
const ARM_ATTN_PF_PKFMA: u32 = 1 << 23;
/// L-041: packed-f16 PV arm (5) changes attn_pf's spec word on every `pf_visit` dispatch. Bit 28 keeps
/// a toggled binary from replaying a CB recorded on the shipped arm.
const ARM_ATTN_PF_PV16: u32 = 1 << 28;
/// L-042: int8 QK arm (6) changes attn_pf's spec word on every `pf_visit` dispatch. Bit 29 keeps a CB
/// recorded on arm 6 from replaying under any other arm (or vice versa); spec=2 verify stays on arm 1.
const ARM_ATTN_PF_I8QK: u32 = 1 << 29;
/// Wave E: qkvr's 4-row workgroup + KV=0 grid.y = 48 trim changes the recorded grid (bit 25).
/// Bit 23 is owned by attn_pf PK-FMA; bit 26 by the MoE-down opt.
const ARM_PF_QKVR_OPT: u32 = 1 << 25;
/// MoE-down opt: the TK=64 down spec is a different recorded pipeline (RM stays 8, TN stays 64).
/// Bit 26 keeps a toggled binary from replaying a CB recorded on the TK=32 arm.
const ARM_PF_MOE_DOWN_OPT: u32 = 1 << 26;
/// fmt 9 gate_up block-major BSOA changes both the prefill (`RAW=0`, `SOA=2`) and decode (`SOA=2`) pipelines.
/// Set for all K so a CB recorded on either layout can never replay under the other.
const ARM_GU_BSOA: u32 = 1 << 27;

/// Tier 2 replay bits (boot-frozen, prefill only): bit 19 = the ctrl dispatch set
/// (`CTRL_GF_FUSED ∨ KSCAP != 32`), bit 20 = fused depth mix, bit 21 = 4-row router.
/// Bit 11 stays reserved, bit 15 is the L-069 fused gain/forget IO arm; bit 22 is the
/// sliding-window mode-0 conv arm (grid.y = ceil(n/32), SLIDE = 32), bit 25 is owned by qkvr.
const ARM_PF_CTRL: u32 = 1 << 19;
const ARM_PF_MIX_FUSED: u32 = 1 << 20;
const ARM_PF_ROUTER_MROW: u32 = 1 << 21;
const ARM_PF_CONV_SLIDE: u32 = 1 << 22;
/// L-073: the ctrl_down NORM pipeline (bit 30) is a boot-frozen prefill arm.
/// Decode and spec=2 always keep bit 30 at 0.
const ARM_PF_CTRL_NORM: u32 = 1 << 30;

/// Tier 2 ROI #9: fused gain+forget F32 prefill GEMM (two `gemm2` calls -> one dispatch).
/// GPU-verified: bitwise identical (KL 0.000000), ABBA -20 ms / 4096 tok. Default ON;
/// `CHERRY_PF_CTRL_GF_FUSED=0` opts out. Strict 0/1, prefill/spec != 2 only.
fn pf_ctrl_gf_fused() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| cfg01_default("CHERRY_PF_CTRL_GF_FUSED", true));
    *ON
}
/// L-069 Fusion A (`CHERRY_PF_CTRL_FUSE_IO`, replay bit 15): fused gain+forget+gate GEMM epilogue.
/// GPU-verified 100% bitwise identical (KL 0.000000), paired ABBA 4096-token prefill 1.66 s -> 1.65 s.
/// Strict boot-time 0/1, default ON; `=0` opts out. Like the other Tier 2 arms it ignores `!self.prof`
/// so `AUX_PROF=1` can time `ctrl_gf_post` exactly. Fusion B (ctrl modes 3/4 + `gemm2_ctrl_down`)
/// was reverted; the control-down path stays unchanged.
fn pf_ctrl_fuse_io() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| cfg01_default("CHERRY_PF_CTRL_FUSE_IO", true));
    *ON
}
/// Pure form of the L-069 gate: prefill, non-verify, non-emulation and `AUX_SKIP=ctrl` free.
pub(crate) fn pf_ctrl_io_gate(pf: bool, spec: u8, emu: bool, skipped: bool, enabled: bool) -> bool {
    pf && spec_prefill(spec) && !emu && !skipped && enabled
}
/// Sliding-window mode-0 conv: one invocation handles 32 consecutive tokens, `w[c][0..3]` loads
/// once and `xin()` is called once per token (history re-primed at sequence-run boundaries, so
/// bit-identical). Strict boot-time 0/1, default 0 until the paired ABBA/KL gate lands; replay
/// bit 22. It deliberately ignores `!self.prof` so AUX_PROF=1 can time `conv` directly.
fn pf_conv_slide() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| cfg01_default("CHERRY_PF_CONV_SLIDE", true));
    *ON
}
/// Pure form of the conv-slide gate, shared by the dispatch and its replay bit.
pub(crate) fn pf_conv_slide_gate(pf: bool, spec: u8, emu: bool, n: usize, enabled: bool) -> bool {
    pf && spec != 2 && !emu && n >= 64 && enabled
}
/// Tier 2 ROI #9: cap for the dense split-K count of 64-row controls. 32 is the no-op default;
/// strict 8 | 16 | 32 (never raises `ks`; `CHERRY_SPLITK_*` / `AUX_NO_SPLITK` stay authoritative).
fn pf_ctrl_kscap() -> u32 {
    static CAP: std::sync::LazyLock<u32> = std::sync::LazyLock::new(|| {
        match std::env::var("CHERRY_PF_CTRL_KSCAP").as_deref() {
            Ok(v) => match v.trim().parse::<u32>() {
                Ok(c @ (8 | 16 | 32)) => c,
                _ => panic!("CHERRY_PF_CTRL_KSCAP must be 8, 16 or 32 (got {v})"),
            },
            Err(_) => 32,
        }
    });
    *CAP
}
/// Tier 2 ROI #10: fused wave64 depth mix (one dispatch instead of mix_a + mix_b).
/// GPU-verified: bitwise identical (KL 0.000000), ABBA -20 ms / 4096 tok. Default ON; `=0` opts out.
fn pf_mix_fused() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| cfg01_default("CHERRY_PF_MIX_FUSED", true));
    *ON
}
/// Tier 2 ROI #11: four rows per wave64 router workgroup. Same GPU evidence: bitwise identical,
/// ABBA -20 ms / 4096 tok. Default ON; `CHERRY_PF_ROUTER_MROW=0` opts out.
fn pf_router_mrow() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| cfg01_default("CHERRY_PF_ROUTER_MROW", true));
    *ON
}

/// ROI #17b: emit `o`'s Q8_1 input in attn_merge's epilogue (H[128] 16-lane / 4-XOR-shuffle).
/// Verified on RX 6900 XT: 32/32 Q8_1 byte-compare ok, 32k spec-check 0/64 mismatches, paired
/// bench-ram 32768 14.02 vs 14.07 ms median (13.91 vs 13.99/14.04 ms prior). Default ON; `=0` opts out.
fn merge_xq_o_on() -> bool {
    std::env::var("CHERRY_MERGE_XQ_O").map_or(true, |v| v != "0")
}

/// ROI #12: fused Q8_1 epilogue in rmsnorm.comp. Strict opt-in until the paired GPU A/B lands;
/// `CHERRY_XQ_FUSE=0` (or unset) keeps x_quant.comp and the 128-byte push with three zero addresses.
fn xq_fuse_on() -> bool {
    std::env::var("CHERRY_XQ_FUSE").is_ok_and(|v| v == "1")
}

/// ROI #17b: max extent of the two `x_quant_pf` / `q4_pf` regions at the widest decode bucket
/// (3 distinct norms x n=8 x D/32 blocks x 40 B). attn_merge's o-Q8_1 region starts here.
const Q4_PF_MAX: usize = 3 * 8 * (D / 32) * 40;

/// L-027 Card B: packed ctrl_down / ctrl_post. Bit-exact, wall-neutral on cherry; opt-in with
/// `CHERRY_CTRL_PACKED=1`, default keeps the original per-control loop.
fn ctrl_packed_on() -> bool {
    std::env::var("CHERRY_CTRL_PACKED").or_else(|_| std::env::var("CHERRY_CTRL_PACK")).is_ok_and(|v| v == "1")
}

/// P1 wave-rich controls: ctrl_down_ks8 (K axis split over 8 grid.y slices, per-slice cgate partials) +
/// ctrl_post_w4 (partials summed in the LDS cgate stage, 4 lanes per channel): 32 VGPRs, 0 spills,
/// 1.38x on n = 1 / 1.54x on n = 4 vs the mmv + ctrl_post pair; the fixed ascending slice order keeps the
/// summed cgate independent of the batch row count (bit-identical n = 1 vs n = 4). Default ON for the
/// grouped 3-control stage with 1 <= n <= 15; CHERRY_NO_CTRL_KS8=1 keeps the original path for a clean A/B.
fn ctrl_ks8_on() -> bool {
    std::env::var("CHERRY_NO_CTRL_KS8").is_err()
}

fn gemm_min() -> usize {
    std::env::var("AUX_GEMM_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(16)
}

/// mmv3 codebooks in shared memory (1) or through the cache (0); AUX_TLDS overrides (A/B experiments)
fn tlds() -> u32 {
    std::env::var("AUX_TLDS").ok().and_then(|v| v.parse().ok()).unwrap_or(1)
}

/// L-005: batch / dedup the loop-control pre-norms (ctrl mode 2, one dispatch for the three attention controls,
/// shared cur normalized once) and the three-output rmsnorms; CHERRY_NO_BATCH_NORM=1 restores the per-control kernels
fn batch_norm() -> bool {
    std::env::var("CHERRY_NO_BATCH_NORM").is_err()
}

/// L-005: on-device top-32 candidate reduction instead of shipping 800 KB of logits per output row;
/// CHERRY_NO_TOPK=1 disables (full logits on the readback buffer, host-side sampling as before)
fn topk_on() -> bool {
    std::env::var("CHERRY_NO_TOPK").is_err()
}
/// rows per microbatch
pub const NMAX: usize = 2048;
/// Wave D XQ2 arena: one 144-B record per (4-token group, 32-K block); three D-wide planes
/// (q/gate/k/v) plus the K=3072 `o` plane, sized by NMAX/4 groups so every bucket (incl. nb=32/80/128)
/// fits, +64 B tail slack. (rt3 M1: 512 groups, not 2048 tokens, per plane.)
const _: () = assert!(NMAX % 4 == 0);
pub(crate) const XQ2_RECORD: usize = 144;
pub(crate) const XQ2_D_PLANE: usize = (NMAX / 4) * (D / 32) * XQ2_RECORD;
pub(crate) const XQ2_O_PLANE: usize = (NMAX / 4) * (3072 / 32) * XQ2_RECORD;
pub(crate) const XQ2_BYTES: usize = 3 * XQ2_D_PLANE + XQ2_O_PLANE + 64;
const _: () = assert!(XQ2_BYTES == 23_003_200);
/// tokens per prefill expert work item (gemm2 tile width: 8 threads x TN / 8 tokens): gate_up is bound by the IQ
/// decode (one per item: wider items), down by the FMAs (narrow items waste fewer on partly filled tiles)
const MOE_TN_GU: u32 = 64;
const MOE_TN_DN: u32 = 64;
/// gemm2 expert tiles: (threads along M (rows = 8x), K step) for gate_up (128 rows: the rows' blocks stay in L1
/// across K steps) and down (256 rows)
const MOE_GU: (u32, u32) = (16, 16);
const MOE_DN: (u32, u32) = (32, 16);
/// NMAX 2048 wave: CHERRY_MOE_TN128 = 1 with CHERRY_MMQ = 1 (v5) raises the MoE prefill item cap to
/// 128 tokens (RN = 8); gemm_moe then dispatches the v5 tile with RM = 4, so it stays 64 rows x 128
/// tokens = 128 VGPRs / 8 subgroups per SIMD (v5 loses to v4+LUT on IQ3 only on the RM = 8 tile with
/// 160 VGPRs - same argument as wave 7's A256). The gemm2 contract keeps TN = 64: its down tile
/// (tx = 32, RN <= 8 -> TN <= 64) cannot cover 128 tokens. TN = 64 stays the default until the
/// chunk-1024 / chunk-2048-TN64 / chunk-2048-TN128 A/B on the box.
fn moe_tn128() -> bool {
    mmq_active() && mmq_v5() && std::env::var("CHERRY_MOE_TN128").is_ok_and(|v| v == "1")
}
/// gate_up (tokens per item, threads along M, K step), overridable for experiments (AUX_GU=tn,tx,tk).
/// CHERRY_MOE_TN128 = 1 (mmq v5) raises the default TN to 128 (see `moe_tn128`).
/// down (tokens per item, threads along M, K step), overridable for experiments (AUX_DN=tn,tx,tk).
/// gemm_mmq v3.1: with CHERRY_MMQ=1 the default is (64, 16, 32) - tx = 16 enables gemm_mmq for the
/// NVFP4 down projection, and CHERRY_MOE_TN128 = 1 raises it to (128, 16, 32). The v3 (128, 16, 32)
/// one-tile-per-run idea is kept available via `AUX_DN=128,16,32` for the static-jg A/B (RN = 8 vs
/// two RN = 4 tiles); the gemm2 contract (CHERRY_MMQ unset) keeps (64, 32, 16).
fn moe_dn() -> (u32, u32, u32) {
    let dflt = if mmq_active() {
        if moe_tn128() { (128, 16, 32) } else { (64, 16, 32) }
    } else {
        (MOE_TN_DN, MOE_DN.0, MOE_DN.1)
    };
    std::env::var("AUX_DN")
        .ok()
        .and_then(|v| {
            let x: Vec<u32> = v.split(',').filter_map(|a| a.parse().ok()).collect();
            (x.len() == 3).then(|| (x[0], x[1], x[2]))
        })
        .unwrap_or(dflt)
}

fn gu_rm() -> u32 {
    if moe_gu().0 == 32 { std::env::var("AUX_GU_RM").ok().and_then(|v| v.parse().ok()).unwrap_or(8) } else { 8 }
}
fn moe_gu() -> (u32, u32, u32) {
    let dflt = if moe_tn128() { (128, MOE_GU.0, MOE_GU.1) } else { (MOE_TN_GU, MOE_GU.0, MOE_GU.1) };
    std::env::var("AUX_GU")
        .ok()
        .and_then(|v| {
            let x: Vec<u32> = v.split(',').filter_map(|a| a.parse().ok()).collect();
            (x.len() == 3).then(|| (x[0], x[1], x[2]))
        })
        .unwrap_or(dflt)
}
/// rows per item tile of the prefill gate_up GEMM: 64 on the v5 RM = 4 tiles (wave 7 A256, TN128),
/// else rm x tx (the v4+LUT / v5 RM = 8 tile or gemm2: 128 rows at tx = 16). The predicate mirrors
/// gemm_moe's own tile gate; moe_route's gate_up row_tiles MUST divide 2 x ff by this height
/// (gemm_moe reads its rows as `m0 = gx * TM`).
fn moe_gu_rows(t: &crate::model::Tensor, arms: u32) -> usize {
    let (tn, tx, _tk) = moe_gu();
    let mmq = (mmq_on(t.fmt) || (matches!(t.fmt, 6 | 7 | 8) && arms & ARM_MMQ_IQ2 != 0))
        && (tn == 64 || tn == 128) && tx == 16;
    if moe_gu_a256(t) || (mmq && mmq_v5() && tn == 128) {
        64
    } else {
        gu_rm() as usize * tx as usize
    }
}
/// rows per item tile of the prefill down GEMM: 64 on the v5 RM=4 TN=128 tile, else 8 x tx
/// (128 rows on the mmq tile tx = 16, 256 on the gemm2 fallback tx = 32). Same contract as
/// `moe_gu_rows`: moe_route's down row_tiles divide D by this height.
fn moe_dn_rows(t: &crate::model::Tensor, arms: u32) -> usize {
    let (tn, tx, _tk) = moe_dn();
    let mmq = (mmq_on(t.fmt) || (t.fmt == 10 && arms & ARM_MMQ_IQ4NL != 0))
        && (tn == 64 || tn == 128) && tx == 16;
    if mmq && mmq_v5() && tn == 128 {
        64
    } else {
        8 * tx as usize
    }
}
/// logit rows per microbatch
pub const NOUT: usize = 64;
/// candidates (top-k pairs) the on-device reduction keeps per output row (L-005 topk.comp)
pub const TOPK: usize = 32;
/// stage-1 workgroups of topk.comp (each reduces a disjoint vocab slice to its exact top-32)
pub const TOPK_WGS: u32 = 64;
/// sequence ring capacity: the 1024 window plus slack for rollback, and it MUST stay > NMAX: a
/// single prefill pass longer than RING wraps the ring inside the pass (two commits per slot in
/// one unordered kv_commit dispatch) -> last-writer-wins slot contents -> run-to-run
/// nondeterministic continuations (measured: chunk-2048 on the 6900 XT). 2080 = NMAX + 32 supplies
/// that margin only: the no-barrier commit gate `n + 1024 <= RING` holds for n <= 1056 = RING - 1024,
/// and fails already at n = 1057 - a legal NMAX = 2048 pass needs 3072 > 2080 - so those passes take
/// the barrier branch (see the `kind == 0 || k.n + 1024 <= RING` commit gate).
pub const RING: usize = 2080;
pub const PAGE: usize = 256;
/// page-table capacity per resident slot (L-017 Phase B: 2048 x 256 = 512k tokens addressable;
/// the VRAM pool and the QSA caches stay sized independently, pages past them live in host RAM)
pub const MAXPAGES: usize = 2048;
/// QSA indexer pool ceiling in tokens. The legacy 4-row union bitmap covers 4x2048 = 65536 blocks;
/// the ROI #14 8-row bitmap covers 32768 blocks (131072 tokens) and is gated on the ACTIVE depth
/// even when this pool capacity is larger.
pub const QSA_MAX_CTX: usize = 262144;
/// one microbatch in flight: a single GPU has no second device to ping-pong against
pub const NMB: usize = 1;
/// NMAX 2048 wave: at 2048 rows the 64 MiB cap allows only nch_max = 2 attn chunks, putting a
/// 2048-row x 17.4k-key attn_pf dispatch (35.6M row-key units) on the 10 s ring - 4.9x the 7.3M
/// proven-clean budget (L-022: KVarN 512 x 13568 at 131k). 256 MiB -> nch_max = 10: the worst
/// shallow dispatch is back to ~7.3M units, deep --chunk 2048 offline capped at 27.3M (past 32k,
/// serve's DEEP_PF rule drops to 512-row chunks anyway). Any (ck, nch) change reorders the
/// attn_merge partials like a chunk-size change does (L-022 acceptance band applies, not bit-equality).
const PART_BYTES: usize = 256 << 20;
/// L-024c: union entries per attn_qsa_u workgroup and the fixed partial stride.
const QSA_UNION_UC: usize = 32;
/// (tokens): ceil((8k+64)/UC) union-gather chunks plus the WCH = ceil((QW+31)/KMAX) window chunks
/// dispatched by attn_qsa (kstride = 0) and folded by attn_qsa_merge (`wch` push word - the same
/// term, never a literal 3; both sites move together with qw). KMAX is ROI #9's `qsa_kmax()`,
/// one source of truth for the spec word, the window grid and this cap. The 8-row budget (ROI #14)
/// sizes `uhead` and the union PART arena for both pipelines; the legacy 4-row kernel emits fewer
/// entries into the same buffer. Sizing gates call this with the max-layer K (cfg.kblk).
fn qsa_union_cap(kblk: u32, qw: u32) -> usize {
    (8 * kblk as usize + 64).div_ceil(QSA_UNION_UC) + (qw as usize + 31).div_ceil(qsa_kmax() as usize)
}
/// L-022: below the threshold the unsplit block-format scan is safe; past it the 10 s compute-ring
/// timeout starts, so the full-attention key range switches to the (ck, nch) grid.z split. The
/// per-dispatch budget is rows x keys: L-022 measured ~56k with 1024-row chunks, so NMAX 2048
/// halves the key threshold - worst unsplit dispatch 2048 x 24575 = 50.3M row-key units, exactly
/// the proven-safe 1024 x 49151 budget. (Irrelevant on cherry's all-KVarN recipe, which always
/// splits; it guards balanced/k8v6 boxes.)
const ATTN_PF_SPLIT_FROM: usize = 24576;
/// L-020a4 capability: `attn_qsa` decodes KVarN pool tiles (with the bf16 tail fallback for
/// [sealed, base)). A partial backport without the shader path must flip this to false - the boot
/// guard then refuses `CHERRY_RAM_KV` + KVarN instead of letting `segment_cb`'s dense-refusal be
/// bypassed by an armed-but-ungatherable QSA batch (O(depth^2) host PCIe reads, audit finding 6).
const QSA_KVN: bool = true;
const TICK_ROWS: usize = 16;
const ROWD: usize = 12;
const OUTS_OFF: usize = TICK_ROWS + NMAX * ROWD;
pub const TICK_WORDS: usize = OUTS_OFF + NMAX;
pub const CONV_C: usize = 6656;

/// KV cache formats (engine LOG L-007), matching kv.glsl's specialization constants:
///   0 bf16, 1 q8_0, 2 q6_0, 3 q5_0, 4 q4_0, 5 q4_1, 6 iq4_nl, 12..18 KVarN 2..8 bit (pool only).
/// One (K, V) format pair per full-attention slot (the pool pages hold all 8 slots side by side, at
/// `slot_off[s]`), one shared pair for the SWA rings (block formats only); a KVarN slot's batch cells
/// are bf16 (L-020a3: the verify batch's in-flight tokens must match their exact bf16 tail-ring cells).
/// `tail` = bf16 recent-token ring capacity.
/// L-008 AutoQuant named recipes (measured per-slot sensitivity, engine LOG L-008):
/// near-lossless  q8_0 K / q6_0 V everywhere, q8_0 SWA rings - q8_0 quality at -12 % bytes;
/// balanced       q6_0 K/V on the two sensitive prelude slots' chain + SWA q8_0, nibbles where
///                the sweep says free - beats k6v6 on KL (-14 % bytes);
/// compact        q4_0 on the three sensitive prelude slots, KVarN4 on the quiet five (their recent
///                tokens stay exact in the tail ring), q5_0 rings - L-020b: beats the L-008
///                all-q4_0 compact on deep KL (-8 %), pages (+5 %) and kl_max, speed equal.
const NEAR_LOSSLESS: &str = "full=q8_0:q6_0,q8_0:q6_0,q8_0:q6_0,q8_0:q6_0,q8_0:q6_0,q8_0:q6_0,q8_0:q6_0,q8_0:q6_0;swa=q8_0:q8_0";
const BALANCED: &str = "full=q6_0:q6_0,q6_0:q6_0,q6_0:q6_0,q5_0:q4_0,q5_0:q5_0,q5_0:q4_0,q5_0:q4_0,q4_1:q4_0;swa=q8_0:q8_0";
const COMPACT: &str = "full=q4_0:q4_0,q4_0:q4_0,q4_0:q4_0,kvarn4:kvarn4,kvarn4:kvarn4,kvarn4:kvarn4,kvarn4:kvarn4,kvarn4:kvarn4;swa=q5_0:q5_0";

/// From CHERRY_KV (AUX_KV as fallback): "k6v6" style shorthands, "@file.json", or
/// "full=k4_0:q8_0,kvarn4:q8_0,...;swa=q8_0:q8_0;tail=256". Unset = `balanced` (L-019b).
#[derive(Clone, Copy, Debug)]
pub struct KvCfg {
    pub kfull: [u32; 8],
    pub vfull: [u32; 8],
    pub kswa: u32,
    pub vswa: u32,
    pub tail: usize,
    /// L-020a3 (`CHERRY_KV_SEAL_LAG`): positions held back from the KVarN seal frontier - the last
    /// `seal_lag .. seal_lag + 127` tokens of every tile stay exact bf16 in the tail ring until they
    /// age past `pos - seal_lag`. Clamped in `from_env` so the tail ring window always covers
    /// `[sealed, pass_end)` at the operating prefill chunk.
    pub seal_lag: usize,
}

fn fmt_db(f: u32) -> usize {
    match f {
        0 | 7 => 256,
        1 => 128,
        2 => 96,
        3 => 80,
        _ => 64,
    }
}
fn fmt_sb(f: u32) -> usize {
    if f == 0 || f == 7 { 0 } else if f == 5 { 16 } else { 8 }
}
fn fmt_cell(f: u32) -> usize {
    fmt_db(f) + fmt_sb(f)
}
// mirror of kv.glsl::tail_idx: tile 0 is pinned in the first 128 slots, the rest cycle the ring.
fn tail_idx(pos: usize, tail_cap: usize) -> usize {
    if tail_cap == 0 {
        0
    } else if pos < 128 || tail_cap <= 128 {
        pos % tail_cap
    } else {
        128 + (pos - 128) % (tail_cap - 128)
    }
}
/// a pool plane of `fmt` for one 256-token page (block: 8 heads x 256 cells; KVarN: 8 heads x 2 tiles)
fn pool_plane_bytes(f: u32) -> usize {
    if (12..=18).contains(&f) {
        16 * (2048 * (f - 10) as usize + 1024)
    } else {
        // cells (each fmt_cell bytes, the scale area padded out) followed by the scale region
        PAGE * 8 * (fmt_cell(f) + fmt_sb(f))
    }
}
fn fmt_name(f: u32) -> &'static str {
    match f {
        0 => "bf16",
        7 => "f16",
        1 => "q8_0",
        2 => "q6_0",
        3 => "q5_0",
        4 => "q4_0",
        5 => "q4_1",
        6 => "iq4_nl",
        12 => "kvarn2",
        13 => "kvarn3",
        14 => "kvarn4",
        15 => "kvarn5",
        16 => "kvarn6",
        17 => "kvarn7",
        18 => "kvarn8",
        _ => "?",
    }
}
fn parse_fmt(s: &str) -> Result<u32> {
    let s = s.trim().to_ascii_lowercase();
    let f = match s.as_str() {
        "bf16" => 0,
        "q8_0" | "q8" | "k8" | "v8" => 1,
        "q6_0" | "q6" | "k6" | "v6" => 2,
        "q5_0" | "q5" | "k5" | "v5" => 3,
        "q4_0" | "q4" | "k4" | "v4" => 4,
        "q4_1" => 5,
        "iq4_nl" | "iq4" => 6,
        "f16" => 7,
        _ => {
            if let Some(n) = s.strip_prefix("kvarn") {
                let n: u32 = n.trim().parse()?;
                ensure!((2..=8).contains(&n), "kvarn needs 2..=8 bits, got {n}");
                n + 10
            } else {
                anyhow::bail!("unknown KV format {s:?}")
            }
        }
    };
    Ok(f)
}
/// "q6_0:q8_0" or "q6_0" (both sides)
fn parse_pair(s: &str) -> Result<(u32, u32)> {
    match s.split_once(':') {
        Some((a, b)) => Ok((parse_fmt(a)?, parse_fmt(b)?)),
        None => {
            let f = parse_fmt(s)?;
            Ok((f, f))
        }
    }
}

impl KvCfg {
    pub fn from_env() -> Result<KvCfg> {
        let raw = std::env::var("CHERRY_KV").or_else(|_| std::env::var("AUX_KV")).unwrap_or_default();
        let mut cfg = KvCfg::default();
        let s = raw.trim().to_ascii_lowercase();
        let s = if let Some(path) = s.strip_prefix('@') {
            std::fs::read_to_string(std::path::Path::new(path.trim())).map_err(|e| anyhow::anyhow!("kv spec {path}: {e}"))?
        } else {
            s.clone()
        };
        let s = s.trim().to_ascii_lowercase();
        let s = match s.as_str() {
            // L-008 per-slot AutoQuant recipes (engine LOG L-008; specs mirrored in configs/kv-recipes/);
            // unset env = `balanced`, the production recipe (L-019b, matches shell-cherry-inkling2.toml)
            "" => BALANCED.to_string(),
            "near-lossless" | "nearlossless" => NEAR_LOSSLESS.to_string(),
            "balanced" => BALANCED.to_string(),
            "compact" => COMPACT.to_string(),
            _ => s,
        };
        // shorthands (the k8v6-style names keep their L-004 meaning)
        let short = match s.as_str() {
            "bf16" => Some((0, 0)),
            "k8v8" => Some((1, 1)),
            "k6v6" => Some((2, 2)),
            "k8v6" => Some((1, 2)),
            "k6v8" => Some((2, 1)),
            "k5v5" => Some((3, 3)),
            "k4v4" => Some((4, 4)),
            "k4_1v4_1" => Some((5, 5)),
            "kiq4viq4" => Some((6, 6)),
            "k8v4" => Some((1, 4)),
            "k6v4" => Some((2, 4)),
            _ => None,
        };
        if let Some((k, v)) = short {
            cfg.kfull = [k; 8];
            cfg.vfull = [v; 8];
            cfg.kswa = k;
            cfg.vswa = v;
        } else if s.contains('=') {
            for part in s.split(';') {
                let part = part.trim();
                if part.is_empty() {
                    continue;
                }
                let (key, val) = part.split_once('=').ok_or_else(|| anyhow::anyhow!("kv spec part {part:?}"))?;
                match key.trim() {
                    "full" => {
                        let pairs: Vec<(u32, u32)> = val.split(',').map(parse_pair).collect::<Result<_>>()?;
                        match pairs.len() {
                            1 => {
                                cfg.kfull = [pairs[0].0; 8];
                                cfg.vfull = [pairs[0].1; 8];
                            }
                            8 => {
                                for (s, p) in cfg.kfull.iter_mut().zip(&pairs) {
                                    *s = p.0;
                                }
                                for (s, p) in cfg.vfull.iter_mut().zip(&pairs) {
                                    *s = p.1;
                                }
                            }
                            n => anyhow::bail!("kv spec full=: need 1 or 8 slot pairs, got {n}"),
                        }
                    }
                    "swa" | "bat" => {
                        let (k, v) = parse_pair(val)?;
                        cfg.kswa = k;
                        cfg.vswa = v;
                    }
                    "tail" => cfg.tail = val.trim().parse()?,
                    k => anyhow::bail!("kv spec key {k:?}"),
                }
            }
        } else {
            // a plain pair for everything: "q4_0:q8_0", "kvarn4"
            let (k, v) = parse_pair(&s)?;
            cfg.kfull = [k; 8];
            cfg.vfull = [v; 8];
            cfg.kswa = k;
            cfg.vswa = v;
        }
        for f in [cfg.kswa, cfg.vswa] {
            ensure!(f < 12, "ring / batch format must be a block format, got {}", fmt_name(f));
        }
        for s in 0..8 {
            // a slot's cells are committed as a pair (kv_commit for block formats, tiles for KVarN)
            ensure!((cfg.kfull[s] >= 12) == (cfg.vfull[s] >= 12), "slot {s}: KVarN needs both K and V (got {}/{})", fmt_name(cfg.kfull[s]), fmt_name(cfg.vfull[s]));
        }
        // CHERRY_KV_TAIL overrides the spec's tail
        if let Ok(v) = std::env::var("CHERRY_KV_TAIL") {
            if let Ok(n) = v.trim().parse() {
                cfg.tail = n;
            }
        }
        // a KVarN pool needs the f16 tail; the default covers any pass length up to NMAX (2048) plus
        // seal_lag (256) and up to 127 unsealed tile-remainder rows: 2048 + 256 + 127 = 2431 <= 2560
        // ring slots (tail 2304 -> tail_cap 2688; the invariant tail_cap - 128 >= 127 + NMAX + 256
        // must hold or max_lag clamps seal-lag protection away - the L-020a3 drift bug class).
        if cfg.kvarn() && cfg.tail == 0 {
            cfg.tail = 2304;
        }
        // CHERRY_KV_SEAL_LAG (L-020a3): hold the last N positions of the seal frontier back in exact
        // f16 tail-ring cells. Clamped against the cycling ring (tail_cap - 128 pinned tile-0 slots)
        // so an unaligned NMAX-row prefill pass never slides the ring window past the frontier:
        // lag <= ring - (127 tile rounding + NMAX pass rows); seal_upto_record stays the backstop.
        // L-020a5 (owner-approved): KVarN pools default to lag 256 - two full tiles stay exact f16
        // behind the frontier; CHERRY_KV_SEAL_LAG=0 restores the sealed-through-frontier behaviour.
        let ring = cfg.tail_cap().saturating_sub(128);
        let max_lag = ring.saturating_sub(127 + NMAX);
        if cfg.kvarn() {
            cfg.seal_lag = 256.min(max_lag);
        }
        if let Ok(v) = std::env::var("CHERRY_KV_SEAL_LAG") {
            if let Ok(n) = v.trim().parse::<usize>() {
                cfg.seal_lag = n.min(max_lag);
                if cfg.seal_lag != n {
                    eprintln!("kv seal lag {n} clamped to {} for tail_cap {} (ring {ring})", cfg.seal_lag, cfg.tail_cap());
                }
            }
        }
        if cfg.tail != 0 && !cfg.kvarn() {
            eprintln!("kv tail {n} without a KVarN slot: the pool holds every committed token, tail unused", n = cfg.tail);
        }
        Ok(cfg)
    }
    pub fn kvarn(&self) -> bool {
        self.kfull.iter().chain(self.vfull.iter()).any(|f| *f >= 12)
    }
    /// KVarN K slots, compacted to their bf16 tail ring indices (usize::MAX for non-KVarN slots)
    pub fn tslot(&self, slot: usize) -> usize {
        if self.kfull[slot] < 12 && self.vfull[slot] < 12 {
            usize::MAX
        } else {
            self.kfull[..slot].iter().zip(&self.vfull[..slot]).filter(|(k, v)| **k >= 12 || **v >= 12).count()
        }
    }
    pub fn ntslots(&self) -> usize {
        self.kfull.iter().zip(&self.vfull).filter(|(k, v)| **k >= 12 || **v >= 12).count()
    }
    /// f16 tail capacity (positions): 128 permanent slots pin tile 0 (the first 128 sink tokens, never sealed),
    /// followed by a full ring of `tail + 144` rounded to a tile; only positions >= 128 cycle, so a sealed
    /// tile plus the look-ahead is never overwritten before kvarn_seal runs.
    pub fn tail_cap(&self) -> usize {
        if self.tail == 0 {
            0
        } else {
            128 + (self.tail + 144).next_multiple_of(128)
        }
    }
    /// bytes of one page (all 8 full-attention slot pairs, 16 B-aligned) and the per-slot offsets
    pub fn page_layout(&self) -> (usize, [usize; 8]) {
        let mut off = [0usize; 8];
        let mut acc = 0usize;
        for s in 0..8 {
            off[s] = acc;
            acc += pool_plane_bytes(self.kfull[s]) + pool_plane_bytes(self.vfull[s]);
            acc = acc.next_multiple_of(16);
        }
        (acc, off)
    }
    /// bytes of a ring / batch K + V plane pair with `cap` cells (ring / batch formats; a plane holds the cells
    /// plus the scale region of cap * 8 * sb bytes)
    pub fn pair_bytes(&self, cap: usize) -> usize {
        cap * 8 * (fmt_cell(self.kswa) + fmt_sb(self.kswa) + fmt_cell(self.vswa) + fmt_sb(self.vswa))
    }
    /// bkv scratch holds the widest planes any visit writes: a slot's batch formats are its own pool formats
    /// (block slots) or f16 (KVarN slots: bit-identical to the f16 tail cells)
    pub fn bkv_bytes(&self) -> usize {
        let kplane = |f: u32| fmt_cell(f) + fmt_sb(f);
        let mut kmax = kplane(self.kswa);
        let mut vmax = kplane(self.vswa);
        for s in 0..8 {
            let kf = if self.kfull[s] >= 12 { 7 } else { self.kfull[s] };
            let vf = if self.vfull[s] >= 12 { 7 } else { self.vfull[s] };
            kmax = kmax.max(kplane(kf));
            vmax = vmax.max(kplane(vf));
        }
        NMAX * 8 * (kmax + vmax)
    }
    /// (K, V, K-batch, V-batch) specialization constants of one slot visit
    pub fn spec(&self, kind: Kind) -> [u32; 4] {
        match kind {
            Kind::Full(i) => {
                // A KVarN slot's batch cells are f16 (fmt 7), not the ring format. The verify batch's
                // in-flight rows (spec=2) sit in bkv and must carry the SAME bits as the f16 tail ring
                // cells those tokens occupy in plain decode (0.00e0 spec=2 drift); reading them as
                // q8_0 drifted the verify logits by up to 0.28 (LOG L-020a, kernel-kb spec-kvarn-verify-drift).
                let kb = if self.kfull[i] >= 12 { 7 } else { self.kfull[i] };
                let vb = if self.vfull[i] >= 12 { 7 } else { self.vfull[i] };
                [self.kfull[i], self.vfull[i], kb, vb]
            }
            Kind::Swa(_) => [self.kswa, self.vswa, self.kswa, self.vswa],
        }
    }
    /// auto rotation mask of a format pair (Hadamard rotation pays for the nibble formats and for KVarN's
    /// variance balancer; off for bf16 / q8_0). CHERRY_KV_ROT / AUX_KV_ROT overrides: 0 / 1 / mask value
    pub fn rot_mask(&self, kf: u32, vf: u32) -> u32 {
        if let Ok(v) = std::env::var("CHERRY_KV_ROT").or_else(|_| std::env::var("AUX_KV_ROT")) {
            if let Ok(x) = v.trim().parse::<u32>() {
                return match x {
                    0 => 0,
                    1 => 7,
                    m => m,
                };
            }
        }
        let bit = |f: u32| if (2..=6).contains(&f) || f >= 12 { 1 } else { 0 };
        let (qk, v) = (bit(kf), bit(vf));
        qk | (qk << 1) | (v << 2)
    }
}

impl Default for KvCfg {
    fn default() -> KvCfg {
        KvCfg { kfull: [1; 8], vfull: [1; 8], kswa: 1, vswa: 1, tail: 0, seal_lag: 0 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Full(usize),
    Swa(usize),
}

/// One slot visit on a card.
#[derive(Clone, Copy, Debug)]
pub struct Visit {
    pub slot: usize,
    pub ip: usize,
    pub pass: usize,
    pub kind: Kind,
    pub conv: usize,
}

/// Loop-control scratch for one control: concat(norm(cur), norm(msg)) [rows][2D], gate [rows][64], gain / forget [rows][D]
#[derive(Clone, Copy)]
pub struct Ctl {
    pub cg: Slice,
    pub cgate: Slice,
    pub cgain: Slice,
    pub cforget: Slice,
}

impl Ctl {
    fn new(s: &mut Arena, g: &Gpu, n: usize) -> Result<Ctl> {
        // cgate doubles as the ctrl_down_ks8 partial buffer [rows][S = 8][64] f32 for n <= 16: floor the
        // allocation at 16 * 64 * S floats (32 KiB); set 0 (n = NMAX) already clears it by 8x
        Ok(Ctl { cg: alloc_f32(s, g, n * 2 * D)?, cgate: alloc_f32(s, g, (n * 64).max(16 * 64 * 8))?, cgain: alloc_f32(s, g, n * D)?, cforget: alloc_f32(s, g, n * D)? })
    }
}

/// rows per mmv7 MOE work item (batched decode: an expert's rows decoded once for up to this many routed rows)
const MOE7_ROWS: u32 = 8;

/// batches up to this many rows run the q / k / v loop controls side by side (sets 1-2 of the control scratch)
const CTL_GROUP_ROWS: usize = 64;

/// Convolution input / output options: `acc` adds the output into y (residual); `comb` = (dn, rw, k) makes the input the
/// weighted sum of the k routed expert outputs.
#[derive(Clone, Copy, Default)]
pub struct ConvIn {
    pub acc: bool,
    pub comb: Option<(u64, u64, u32)>,
}

/// Decode P0: a post convolution whose dispatch is deferred into the following depth mix (`K::mix_a_conv`):
/// the fused mix phase 1 computes the conv for its channel slice, writes `y` (the residual `b.x`), captures
/// the L-006 history in phase 1 exactly as `conv_mode`'s mode-2 dispatch did and commits the state inline
/// for n == 1, in the phase-2 `mix_b` (commit block below) for the n = 2..8 verify batch, and uses the
/// output as the mix state read at `y`. The parameters mirror `Engine::conv`'s (`x` is the conv input,
/// unused when `ci.comb` is set). Any other reader of `y` must flush the pending conv first
/// (`Engine::flush_conv`, the plain conv.comp dispatch) - see the flush sites in `record_into`.
#[derive(Clone, Copy)]
pub struct PendingConv {
    pub v: Visit,
    pub x: u64,
    pub y: u64,
    pub w: u64,
    pub ci: ConvIn,
    pub coff: usize,
    pub norm: f32,
}

thread_local! {
    /// L-008 KVarN recheck knob: CHERRY_KV_GAUGE=1 turns on the gauge renormalization of
    /// `kvarn_seal` (fold the Sinkhorn gauge drift into the geometric mean before the f16 casts).
    static KVG_GAUGE: u32 = std::env::var("CHERRY_KV_GAUGE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0);
    /// Seal-time MSE-optimal affine clipping (kvarn_seal's p.gauge bit 1). Default 0 for A/B; when set,
    /// each sealed axis searches 9 symmetric shrinks about its midpoint for the lowest exact L2 error.
    static KVG_MSE: u32 = std::env::var("CHERRY_KV_MSE_CLIP").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0);
}

/// K slices of a dense prefill GEMM (slices x rows <= 2048: gsplit = NMAX x 2048): enough row tiles x slices to cover
/// the GPU, slices of >= 128 values; bigger tensors have enough tiles of their own. L-005: the tile-count threshold
/// (enough tiles to fill the machine; 32 = the RX 580's 36 CUs, CHERRY's 80-CU RX 6900 XT is tuned via
/// CHERRY_SPLITK_TILES) and the `slices x rows` bound (gsplit capacity, CHERRY_SPLITK_ROWS; default 2048 =
/// gsplit's size) are env-overridable for prefill tuning.
fn split_k(rows: usize, k: usize) -> usize {
    let tiles: usize = std::env::var("CHERRY_SPLITK_TILES").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
    let rows_cap: usize = std::env::var("CHERRY_SPLITK_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(2048);
    let mut ks = 1;
    while std::env::var("AUX_NO_SPLITK").is_err() && rows * ks * 2 <= rows_cap && rows.div_ceil(128) * ks < tiles && k % (16 * ks * 2) == 0 && k / (ks * 2) >= 128 {
        ks *= 2;
    }
    ks
}

/// Tier 2 ROI #9: cap the dense split-K count, never raise it. Only the 64-row F32 controls
/// (`rows == 64`, `K == 2*D`) are eligible; `CHERRY_SPLITK_TILES` / `CHERRY_SPLITK_ROWS` and
/// `AUX_NO_SPLITK` remain authoritative for the uncapped count. At ks = 32 `gsplit` is exactly
/// 32 * NMAX * 64 * 4 = 16 MiB (the equality `ensure!` in `gemm_inner`): any future raise of ks or
/// rows, or reuse of gsplit in a group without `rec.barrier`, fails or races. Headroom is zero.
fn split_k_cap(rows: usize, k: usize, cap: u32) -> usize {
    split_k(rows, k).min(cap as usize)
}

pub fn slot_layer(s: usize) -> (usize, usize) {
    if s < 24 {
        (s, 1)
    } else if s < 36 {
        (6 + s - 24, 2)
    } else {
        (6 + s - 36, 3)
    }
}

/// Per-microbatch-slot persistent buffers on the card.
pub struct MbBufs {
    pub tick: Slice,
    /// the logits of this microbatch's output rows (host-readable)
    pub logits: Slice,
    /// the logits when the top-k reduction runs (VRAM only; L-005 `topk.comp` reads them there)
    pub logits_dev: Slice,
    /// the top-32 candidates of the output rows, host-readable: ids plane [NOUT][32] u32 then values plane f32
    pub cands: Slice,
    pub emb: Slice,
    pub b: [Slice; 4],
    pub bank_b12: Slice,
    pub bank_out: Slice,
    pub pre_out: Slice,
    /// L-027: 16-word greedy handoff block written by H2, read once by the host
    pub hand: Slice,
}

pub struct Bufs {
    pub x: Slice,
    pub inp: [Slice; 3],
    pub nrm: [Slice; 3],
    /// depth-mix partial sums [rows][D / 256][60], two buffers (two mixes side by side)
    pub mixp: [Slice; 2],
    pub msgs: Slice,
    /// loop-control scratch: set 0 sized for any batch, sets 1-2 for batches of <= CTL_GROUP_ROWS (the q / k / v
    /// controls then run their stages side by side)
    pub ctl: [Ctl; 3],
    pub q: Slice,
    pub k: Slice,
    pub v: Slice,
    pub r: Slice,
    pub gte: Slice,
    pub sink: Slice,
    pub kdyn: Slice,
    pub vdyn: Slice,
    pub kpre: Slice,
    pub vpre: Slice,
    pub tab: Slice,
    pub bkv: Slice,
    pub part: Slice,
    pub att: Slice,
    pub opre: Slice,
    pub mx: Slice,
    pub xn: Slice,
    pub rlog: Slice,
    pub ids: Slice,
    pub rw: Slice,
    pub gu: Slice,
    pub act: Slice,
    /// expert down outputs [pairs][D]: shares gu's memory (gu is consumed by situ before down writes)
    pub dn: Slice,
    pub hn: Slice,
    pub hg: Slice,
    /// prefill MoE: pairs grouped by expert, GEMM work items (+ indirect dispatch args)
    pub plist: Slice,
    pub pitems: Slice,
    /// the same work items split at MOE_TN_DN tokens (down projection)
    pub pitems2: Slice,
    /// split-K partial sums of small prefill GEMMs [ks][n][M]
    pub gsplit: Slice,
    /// gemm_mmq XQ = 1: Q8_1 activations pre-quantized by x_quant.comp, [rows][K / 32] blocks of 40 bytes
    pub xq: Slice,
    /// REGX: XQ2 transposed Q8_1 records, four fixed NMAX-sized regions (q/gate/k/v + o).
    pub xq2: Slice,
    /// topk.comp stage-1 partials: values then ids, [NOUT][TOPK_WGS][TOPK]
    pub topk_p: Slice,
    /// 1.0 x 4096: the per-expert scale of layers that have none (kernels never see a null pointer)
    pub ones: Slice,
    /// dequantization codebooks (shaders/dq.glsl)
    pub tabs: Slice,
    /// L-027: one u32 release/acquire counter for the fused router's workgroup relay (BAR)
    pub rdone: Slice,
    /// P5 §5.3: relay counter of router_dedup, boot-zeroed once (the shader resets it with a Release on exit);
    /// NEVER shared with router_fused's rdone (BAR)
    pub dedup_rdone: Slice,
    /// router_dedup's worklist: header + items (expert, list offset, pair count); words 1..3 double as the
    /// gate_up indirect dispatch args (BAR)
    pub dedup_items: Slice,
    /// the down projection's header: n_items + its own indirect dispatch args, same item records in
    /// dedup_items (BAR)
    pub dedup_items_dn: Slice,
    /// original pair indices, grouped by ascending expert (BAR)
    pub dedup_list: Slice,
}

/// Training-free sparse attention at depth (engine LOG L-009, plan L-009). Buffers and settings for the
/// decode reads of the full pool slots (non-KVarN): per 32-key block metadata (M1 / M2 / M3), per-row
/// block scores, the per-8-key-sub-block read masks, the exact per-block log-mass probe dump, and the
/// host-visible count of metadata blocks written per (resident, slot). Allocated iff CHERRY_SPARSE != 0.
pub struct Sparse {
    /// attn_score `method`: 0 A (Gaussian + var) | 1 A2 (mean only) | 2 B8 (8-key centroids) | 3 C (bbox) | 4 oracle
    pub method: u32,
    /// selection unit is a 32-key block (A / A2 / C / oracle) vs an 8-key centroid record (B8)
    pub unit32: u32,
    /// f32 bits of the keep-fraction of the mid region (attn_topk `frac_bits`)
    pub frac_bits: u32,
    pub bg: bool,
    /// IndexCache donor slot (attn_topk `donor`; 0xFFFFFFFF = score the slot's own blocks)
    pub donor: u32,
    /// attn3 exact-mass dump (probe runs)
    pub mass: bool,
    /// 32-key records per (slot, kv head)
    pub recs: u32,
    pub m1: Slice,
    pub m2: Slice,
    pub m3: Slice,
    pub score: Slice,
    pub mask: Slice,
    pub mass_buf: Slice,
    pub meta_end: Slice,
}

/// sparse decode batches stay at most this many rows (spec-2 verify batches reach 8; larger batches run dense)
pub(crate) const SPARSE_ROWS: usize = 8;

/// L-041: host-side epoch counters for the QSA block cache (qsa_cache.glsl): RowDesc word 8 carries
/// `v[res]` into every recorded dispatch; a cache tag must equal it to serve. A bump invalidates
/// everything the cache holds for that resident sequence; when the count wraps the host zeroes the
/// whole tag pool before the next tick ships (write_tick), so the pool never stores epoch 0 or
/// 0xFFFFFFFF. All-zero (`None` card field) = the cache is off: word 8 stays 0, nothing reads it.
pub struct QsaEpoch {
    v: Vec<std::cell::Cell<u32>>,
    wrap: std::cell::Cell<bool>,
    /// L-041b: monotone per-visit LRU-stamp clock written into RowDesc word 9. Stamps are a
    /// heuristic, so a wrap merely restarts at 1 (no tag-pool zeroing is needed for it).
    clock: std::cell::Cell<u32>,
}

impl QsaEpoch {
    /// Invalidate everything cached for `res`: epoch + 1; at the top of the range restart at 1 and
    /// raise the zero-the-pool flag (write_tick zeroes the tag pool before shipping the tick).
    pub fn bump(&self, res: usize) {
        if self.v[res].get() >= 0xFFFF_FFFE {
            self.v[res].set(1);
            self.wrap.set(true);
        } else {
            self.v[res].set(self.v[res].get() + 1);
        }
    }

    pub fn get(&self, res: usize) -> u32 {
        self.v[res].get()
    }

    /// Advance once per tick write; the stamp never stores boot 0 or the wrap sentinel.
    pub fn advance(&self) -> u32 {
        let c = self.clock.get();
        let n = if c >= 0xFFFF_FFFE { 1 } else { c + 1 };
        self.clock.set(n);
        n
    }
}

pub struct Card {
    pub kvf: KvCfg,
    pub page_bytes: usize,
    /// byte offset of each full-attention slot pair inside a page
    pub slot_off: [usize; 8],
    /// the bf16 recent-token tail ring (KVarN slots): [res][tslot][2 planes][tail_cap][8 kvh][128], or empty
    pub tail: Slice,
    pub tail_cap: usize,
    /// host-visible [res][8 full slots] u32: the sealed_end position of each KVarN slot (keys < sealed_end
    /// come from the pool tiles, [sealed_end, base) from the tail, >= base from the batch planes)
    pub sealed: Slice,
    pub g: Gpu,
    pub w: CardWeights,
    pub scratch: Arena,
    pub bar: Arena,
    pub rb: Arena,
    pub bufs: Bufs,
    pub mb: Vec<MbBufs>,
    pub pool: Slice,
    pub npages: usize,
    pub rings: Slice,
    pub conv: Slice,
    pub pt: Slice,
    pub visits: Vec<Visit>,
    pub nres: usize,
    pub recs: Vec<std::cell::RefCell<Rec>>,
    /// replayed command buffers by (microbatch slot, row bucket, output bucket, multi-row sequence, candidate path,
    /// speculation mode, shallow context, sparse attention, tap-dump capture) + (pfz, union, union8,
    /// dev, arms, runs1, ROI #10-C armed-rewind bit, ROI #4 nrun). The union8 bit keeps a wide recorded
    /// CB from replaying past 131072 active tokens.
    pub cache: std::cell::RefCell<std::collections::HashMap<((usize, usize, usize, bool, bool, u8, bool, bool, bool, bool, bool), (usize, bool, bool, bool, u32, bool, bool, u16, u32), (u32, u32)), Rec>>,
    /// speculative drafter (LOG L-006) and its replayed draft command buffers, keyed by draft width W
    pub draft: Option<crate::dspark::Draft>,
    /// `prefill_dump_taps` staging: [4][NMAX][D] f32 on device + host readback, allocated on first use
    pub tap_dump: Option<(Slice, Slice)>,
    /// adds the tap-copy dispatches to the recorded pass; part of the replay key
    pub tap_dump_on: std::cell::Cell<bool>,
    /// Wave D: the boot fill of `bufs.xq2` happens once, on the first REGX transpose dispatch.
    pub xq2_zeroed: std::cell::Cell<bool>,
    pub dcache: std::cell::RefCell<std::collections::HashMap<(usize, u8), Rec>>,
    pub tune: std::cell::RefCell<crate::tune::Tune>,
    pub fences: Vec<vk::Fence>,
    /// sparse attention buffers (LOG L-009), allocated iff CHERRY_SPARSE != 0
    pub sparse: Option<Sparse>,
    /// runtime switch (a probe / serve knob; recorded command buffers are keyed by it)
    pub sparse_on: std::cell::Cell<bool>,
    /// context length the sparse buffers were sized for (blocks = ctx / 32)
    pub sparse_ctx: usize,
    /// L-017: trained QSA indexer (plan L-017): allocated iff --qsa / CHERRY_QSA names a file.
    pub qsa: Option<crate::qsa::Qsa>,
    /// runtime switch for the QSA path (probe arms; recorded command buffers are keyed by it)
    pub qsa_on: std::cell::Cell<bool>,
    /// per resident slot: the next position this slot's indexer block-key stream expects (a run that
    /// does not continue the stream means unseen hidden states - the slot is disarmed, dense until restart)
    /// L-017 Phase B: the device address of the pinned host arena while the KV pool lives in host
    /// RAM (0 = the VRAM pool). Host memory has a plain device address, so the shaders need no flag.
    pub ram: std::cell::Cell<u64>,
    /// keeps the host arena alive (its Vulkan memory must outlive every replayed dispatch)
    pub ram_host: std::cell::RefCell<Vec<crate::gpu::Slice>>,
    pub qsa_frontier: Vec<std::cell::Cell<u32>>,
    /// per resident slot: sticky "the block-key stream has a hole" (cold attach, a dense pass in a
    /// mixed batch): the slot runs dense attention until its sequence restarts at position 0
    pub qsa_disarmed: Vec<std::cell::Cell<bool>>,
    /// B1: per resident slot, the `sel[]` row of the last committed target row, or `u32::MAX` when
    /// that pass did not run the QSA score/select chain (prefill, short-dense, disarmed). The draft
    /// reads it through ctl word 8; it must never use `Spec::frow` (the tap row, up to NMAX-1 after a
    /// long prefill - out of the 32-row `sel[]` allocation).
    pub sel_row: Vec<std::cell::Cell<u32>>,
    /// B1: whether the most recent committed pass wrote `sel` rows `0..n-1` (consumed when the round
    /// settles into `sel_row`).
    pub last_sel: std::cell::Cell<bool>,
    /// L-041: QSA block-cache epochs (RowDesc word 8), Some iff the block cache is on. Shared Rc:
    /// Kv::drop_seq invalidates a recycled resident slot through it without borrowing the Engine.
    pub qepoch: Option<std::rc::Rc<QsaEpoch>>,
    /// L-010: vision tower (mmproj in pinned RAM, streamed through the scratch buffers; present iff an mmproj
    /// was configured). Runs only while no text pass is in flight (single worker thread).
    pub vision: Option<crate::vision::Vision>,
    /// L-027: pinned host token_embd table (BDA, +64 trailing slack) for H0/H1; None = handoff off
    pub emb_tab: Option<Slice>,
    /// Q4_K row bytes of the pinned embedding table (from TensorInfo at attach time)
    pub emb_row_bytes: usize,
    /// keeps the pinned host arena alive
    pub embarena: Option<Arena>,
    /// seal CBs consumed into the queue whose execution completion is not yet proven (R2)
    pub cb_retire: Vec<Rec>,
}

/// L-027: the shared planning result of `run_cb` and `spec_round_begin`.
struct RoundPlan {
    multi: bool,
    maxkeys: (u32, u32),
    qsa: bool,
    qsa_chain: bool,
    /// B1: this pass ran qsa_score/qsa_sel and wrote `sel` rows `0..n-1`.
    sel: bool,
    qsa_union: bool,
    /// ROI #14: the union selected the 8-row pipeline. Part of the CB replay key: a recorded
    /// wide CB must not be replayed after the active depth crosses 131072 tokens.
    qsa_union8: bool,
    runs1: bool,
    /// Prefill ROI #4: sequence runs of this batch (`tick` word 1 walk); the reduced mode-1 conv grid.
    nrun: u16,
}

/// Rows of one microbatch.
#[derive(Clone, Debug, Default)]
pub struct Batch {
    /// per row: (resident index, position, token)
    pub rows: Vec<(usize, u32, u32)>,
    /// rows whose logits are wanted
    pub outs: Vec<usize>,
    /// L-010: rows whose embedding comes from a vision tower output instead of the text table:
    /// (batch row index, row of the embedding, the [n_img][D] embedding). The row's token must be IMG_TOK.
    pub img_rows: Vec<(usize, usize, std::sync::Arc<Vec<f32>>)>,
}

/// B1: record which `sel[]` row each resident's last committed pass left valid. `sel` is
/// `[QSA_ROWS][QSA_NFULL][kblk]`, so only a pass that ran the score/select chain (`wrote`) leaves
/// a valid row; a verify pass (`spec == 2`) is settled later with the accepted row, hence the
/// provisional sentinel. A written pass overwrites rows `[0, n)` regardless of sequence, which
/// invalidates any other resident whose saved row falls inside that window.
fn note_sel_rows(sel_row: &[std::cell::Cell<u32>], last_sel: &std::cell::Cell<bool>,
                 rows: &[(usize, u32, u32)], spec: u8, wrote: bool) {
    last_sel.set(wrote);
    let n = rows.len();
    let mut i = 0;
    while i < n {
        let res = rows[i].0;
        let mut j = i + 1;
        while j < n && rows[j].0 == res { j += 1; }
        if res < sel_row.len() {
            sel_row[res].set(if wrote && spec != 2 { (j - 1) as u32 } else { u32::MAX });
        }
        i = j;
    }
    if wrote {
        for r in 0..sel_row.len() {
            let in_batch = rows.iter().any(|x| x.0 == r);
            if !in_batch && sel_row[r].get() < n as u32 {
                sel_row[r].set(u32::MAX);
            }
        }
    }
}

pub struct Engine {
    /// host (GTT) memory for parked page slots (sequence / checkpoint state lives in pageable RAM:
    /// `StateSnap` / `QsaSnap` transfer through `state_stage`)
    pub host_arena: std::rc::Rc<std::cell::RefCell<Arena>>,
    /// oracle calibration: emulate llama.cpp CPU attention rounding (AUX_EMU=1)
    pub emu: bool,
    /// the on-device top-32 candidate reduction is available (L-005; off with CHERRY_NO_TOPK=1 or in emu)
    pub topk: bool,
    pub dbg: Arc<std::sync::Mutex<String>>,
    pub hp: Hp,
    pub model: Model,
    pub card: Card,
    pub prof: bool,
    pub profile: std::collections::BTreeMap<&'static str, (f64, usize)>,
    /// active speculation (LOG L-006): the resident slot whose forwards carry the drafter's side effects.
    /// `dlen` = committed positions whose context KV / taps the drafter is up to date with (the host keeps it
    /// in sync: every committed pass injects its rows, so dlen == the sequence's token count).
    pub spec: Option<Spec>,
    /// ROI #10-C: mirror of the pending guarded conv rewind (`d.ctl[3]`). Only set by the
    /// host-only arm path; every path that clears/reuses ctl[3] must clear this too, or a replayed
    /// CB would either drop a pending restore or apply a stale one.
    rewind_armed: bool,
    /// L-014: whose state the drafter's VRAM (context KV + rings) holds and up to which committed position.
    /// Set by `spec_attach` with a sequence tag, advanced by the spec'ed passes and **survives `spec_off`**, so
    /// a later turn on the same sequence can resume speculation on its reused prefix without re-prefilling.
    pub dseq: Option<u64>,
    pub ddlen: usize,
    /// L-014: reusable host staging for drafter KV snapshots (grow-only, power-of-two steps).
    dsnap_stage: std::cell::RefCell<Option<Slice>>,
    /// L-025 F-B: staging for the one in-flight deferred snapshot; separate from `dsnap_stage` so a restore
    /// or a blocking checkpoint cannot reuse the DMA destination while the worker's copy is still pending.
    dsnap_pending_stage: std::cell::RefCell<Option<Slice>>,
    /// Hybrid-cache overhaul: one reusable staging buffer for **all** trimmed-state / QSA-snapshot traffic
    /// (state save/restore and QSA save/restore never overlap: GPU ops are serialized on `&Engine`), so the
    /// pinned GTT footprint of checkpointing is a single grow-only buffer instead of per-snapshot arena chunks.
    /// CPU-cached (`Place::Readback`): both the DMA-out read and the DMA-in write run through cached RAM.
    state_stage_arena: std::cell::RefCell<Arena>,
    state_stage: std::cell::RefCell<Option<Slice>>,
    /// L-027: a recorded-but-not-submitted seal CB, and whether the current round is a device handoff
    pending_seal: Option<Rec>,
    handoff_active: bool,
}

/// Speculation state for one resident sequence (LOG L-006).
#[derive(Clone, Copy, Debug)]
pub struct Spec {
    pub res: usize,
    /// committed positions the drafter's context KV covers (== seq token count while attached)
    pub dlen: usize,
    /// draft width requested for the next round
    pub w: usize,
    /// taps row of the last committed pass (the row f_rnn mixes from)
    pub frow: usize,
    /// pending conv rewind: the next draft pass restores the conv state to `keep` rows of the last verify batch
    pub rewind: bool,
    pub keep: usize,
}

/// L-014: a host-memory snapshot of the drafter's KV for one sequence prefix (see `Engine::drafter_snap`):
/// the SWA rings plus the linear planes' `0..pos` slice. Rides along with the KV checkpoints and the
/// end-of-turn snapshot of a spec'ed sequence; `drafter_restore` makes speculation resumable on a reused
/// turn without a full re-prefill. Cheap to keep: 4.6 MiB of rings + 2.1 KB per committed position.
#[derive(Debug)]
pub struct DraftSnap {
    pub pos: usize,
    pub bytes: std::rc::Rc<Vec<u8>>,
}

/// L-025 F-B: a drafter snapshot whose device->host copy has been submitted but not waited for. The worker owns
/// the slot; `drafter_snap_finish` waits, copies out of `stage` and releases the fence / command buffer.
pub struct PendingSnap {
    pub fence: vk::Fence,
    pub stage: Slice,
    pub rec: Rec,
    pub pos: usize,
    pub total: usize,
}

/// L-021: a host copy of one sequence's QSA indexer stream (complete block keys + the raw hidden tail).
/// Kept per sequence (and per checkpoint) so a fork / cold attach / unpark can re-arm a resident slot
/// without a dense pass over the host-resident KV pool. `nblk` is the number of 4-token blocks copied.
/// The bytes live in **pageable** host RAM (`Vec<u8>`, freed by `Drop`): the device transfer runs through the
/// engine's reusable staging slice, so snapshots never pin GTT and can't leak the bump arena.
#[derive(Clone)]
pub struct QsaSnap {
    pub pos: usize,
    pub nblk: usize,
    /// `QSA_NFULL * nblk * QSA_DIDX * 2` f16 block keys, layer-major
    pub keys: Vec<u8>,
    /// `QSA_NFULL * QSA_TAIL * QSA_NEMBD * 4` f32 raw hidden tail (1.125 MiB), layer-major
    pub tail: Vec<u8>,
}

impl QsaSnap {
    /// Pageable bytes held by this snapshot (for the state byte budget).
    pub fn byte_len(&self) -> usize {
        self.keys.len() + self.tail.len()
    }
}

impl Clone for DraftSnap {
    fn clone(&self) -> DraftSnap {
        DraftSnap { pos: self.pos, bytes: self.bytes.clone() }
    }
}

/// The hybrid-cache overhaul: a window-trimmed copy of one sequence's state at frontier `pos`, living in
/// **pageable** host RAM (one `Vec<u8>`, freed by `Drop`: no pinned GTT, no fixed slot pool, no starvation).
/// The packed staging layout is produced / consumed by `Engine::state_regions`:
/// `[swa window | conv 3.66 MiB | tail sink + live cells]`; the sealed frontiers ride along as a field.
#[derive(Debug)]
pub struct StateSnap {
    pub pos: usize,
    /// live SWA ring cells per plane: `pos.min(hp.window)`
    pub n_swa: usize,
    /// first live KVarN cycling tail position (`max(min sealed, 128)`); live cells cover `[start, start + len)`
    pub tail_start: usize,
    pub tail_len: usize,
    /// sealed frontiers of the 8 full-attention slots (device-visible BAR copy)
    pub sealed: [u32; 8],
    pub bytes: Vec<u8>,
}

impl StateSnap {
    pub fn byte_len(&self) -> usize {
        self.bytes.len()
    }
}

/// The conv-only rewind checkpoint of a resident sequence (`Kv::checkpoint_short`): everything that a same-slot
/// rollback of at most `RING - window` positions cannot recompute in place.
#[derive(Debug)]
pub struct ShortSnap {
    pub pos: usize,
    /// all 48 slot conv states (3.66 MiB)
    pub conv: Vec<u8>,
    pub sealed: [u32; 8],
    /// QSA hidden tail (1.125 MiB) when the stream was armed at a non-block-aligned `pos`
    pub qsa_tail: Option<Vec<u8>>,
}

impl ShortSnap {
    pub fn byte_len(&self) -> usize {
        self.conv.len() + 8 * 4 + self.qsa_tail.as_ref().map_or(0, |t| t.len())
    }
}

fn alloc_f32(a: &mut Arena, g: &Gpu, n: usize) -> Result<Slice> {
    a.alloc(g, n * 4)
}

impl Card {
    fn new(inst: &Arc<Instance>, pci: &str, model: &Model, nres: usize, pool_pages: Option<usize>, draft_path: Option<&std::path::Path>, mmproj: Option<&std::path::Path>, target_ctx: Option<usize>, draft_lm_head: Option<&std::path::Path>) -> Result<Card> {
        let g = Gpu::open(inst, pci, 0)?;
        let kvf = KvCfg::from_env()?;
        // VRAM the driver and others hold before us. A process that just exited (a restart) still shows for a few
        // seconds while amdgpu frees its buffers: wait up to 15 s for the count to drop below 1 GiB.
        let mut base_used = g.vram_sysfs().map_or(0, |(u, _)| u as usize);
        for _ in 0..30 {
            if base_used < 1 << 30 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(500));
            base_used = g.vram_sysfs().map_or(0, |(u, _)| u as usize);
        }
        let hp = &model.hp;
        // fmt 9 BSOA is an in-place byte permutation: every reader (prefill RAW=0/SOA=2, decode mmv6 SOA=2)
        // must agree on the layout. Fail BEFORE the repack/upload when any precondition is missing (single
        // source of truth for boot and for the runtime guards).
        if crate::model::gate_up_bsoa_on() {
            ensure!(g.wave64, "CHERRY_GU_BSOA requires wave64");
            ensure!(mmq_active(), "CHERRY_GU_BSOA requires CHERRY_MMQ=1 + shaderIntegerDotProduct");
            ensure!(mmq_xq(), "CHERRY_GU_BSOA requires XQ=1 (unset CHERRY_MMQ_NO_XQ)");
            ensure!(gu_fuse_q8_on(), "CHERRY_GU_BSOA requires CHERRY_GU_FUSE_Q8=1");
            ensure!(situ_q8_on(), "CHERRY_GU_BSOA requires CHERRY_SITU_Q8=1");
            ensure!(!moe_dedup_gu(), "CHERRY_GU_BSOA requires CHERRY_MOE_DEDUP_GU unset/0");
            ensure!(!moe_tn128(), "CHERRY_GU_BSOA requires CHERRY_MOE_TN128 unset/0");
            ensure!(!mmq_a256(), "CHERRY_GU_BSOA requires CHERRY_A256 unset/0");
            let (gtn, gtx, _) = moe_gu();
            ensure!(gtn == 64 && gtx == 16, "CHERRY_GU_BSOA requires AUX_GU/CHERRY defaults (64,16,32)");
            ensure!(hp.ff % 64 == 0, "CHERRY_GU_BSOA requires ff % 64 == 0");
            let mut any = false;
            for (name, info) in &model.gguf.tensors {
                if !name.ends_with(".ffn_gate_up_exps.weight")
                    || !matches!(crate::model::fmt_of(info.ty).ok(), Some(6) | Some(7) | Some(8) | Some(9))
                {
                    continue;
                }
                any = true;
                let layer = name.split('.').nth(1).unwrap_or("");
                let down = format!("blk.{layer}.ffn_down_exps.weight");
                let di = model.gguf.info(&down).ok();
                ensure!(
                    di.is_some() && matches!(crate::model::fmt_of(di.unwrap().ty).ok(), Some(10) | Some(11)),
                    "CHERRY_GU_BSOA: {name} has no mmq down fmt (10/11)"
                );
            }
            ensure!(any, "CHERRY_GU_BSOA: model has no fmt 6/7/8/9 gate_up");
        }
        // the single GPU owns every physical layer and every global
        let layers: Vec<usize> = (0..24).collect();
        let globals: Vec<&str> = vec!["output.weight", "token_embd_norm.weight", "output_norm.weight", "output_res_query.weight"];
        let w = model.upload_card(&g, &layers, &globals)?;
        // all 48 slot visits, global slot order
        let mut visits = vec![];
        let (mut nf, mut ns, mut nc) = (0, 0, 0);
        for s in 0..48 {
            let (ip, pass) = slot_layer(s);
            let kind = if hp.swa[ip] {
                ns += 1;
                Kind::Swa(ns - 1)
            } else {
                nf += 1;
                Kind::Full(nf - 1)
            };
            nc += 1;
            visits.push(Visit { slot: s, ip, pass, kind, conv: nc - 1 });
        }
        ensure!(nf == 8 && ns == 40 && nc == 48, "unexpected slot split {nf}/{ns}/{nc}");

        let debug = std::env::var("AUX_DEBUG").is_ok_and(|v| v == "1");
        // host-map the scratch arena for probe read-back without per-dispatch step recording (which is very slow)
        let map_scratch = debug || std::env::var("AUX_MAP_SCRATCH").is_ok_and(|v| v == "1");
        // chunk size 0: every buffer is its own exact-size allocation (no wasted chunk tails)
        let mut scratch = Arena::new(if map_scratch { Place::Device } else { Place::DeviceOnly }, 0);
        let mut bar = Arena::new(Place::Device, 0);
        let mut rb = Arena::new(Place::Readback, 0);
        let n = NMAX;
        let np = NMAX * hp.top_k;
        let s = &mut scratch;
        let gu = alloc_f32(s, &g, np * (2 * hp.ff).max(D))?;
        // the attention output shares q's memory (q is consumed by attention before attn_merge writes att)
        let q = alloc_f32(s, &g, n * 3072)?;
        let bufs = Bufs {
            x: alloc_f32(s, &g, n * D)?,
            inp: {
                let all = alloc_f32(s, &g, 3 * n * D)?;
                [all.sub(0, n * D * 4), all.sub(n * D * 4, n * D * 4), all.sub(2 * n * D * 4, n * D * 4)]
            },
            nrm: [alloc_f32(s, &g, n * D)?, alloc_f32(s, &g, n * D)?, alloc_f32(s, &g, n * D)?],
            mixp: [alloc_f32(s, &g, n * D.div_ceil(256) * 60)?, alloc_f32(s, &g, n * D.div_ceil(256) * 60)?],
            msgs: alloc_f32(s, &g, 4 * n * D)?,
            ctl: [Ctl::new(s, &g, n)?, Ctl::new(s, &g, n.min(CTL_GROUP_ROWS))?, Ctl::new(s, &g, n.min(CTL_GROUP_ROWS))?],
            q,
            k: alloc_f32(s, &g, n * 1024)?,
            v: alloc_f32(s, &g, n * 1024)?,
            r: alloc_f32(s, &g, n * 384)?,
            gte: alloc_f32(s, &g, n * 3072)?,
            sink: alloc_f32(s, &g, n * 24)?,
            kdyn: alloc_f32(s, &g, n * 32)?,
            vdyn: alloc_f32(s, &g, n * 32)?,
            kpre: alloc_f32(s, &g, n * 1024)?,
            vpre: alloc_f32(s, &g, n * 1024)?,
            // relative-bias table for attn2 batches only (prefill batches use attn_pf, which computes the bias inline)
            tab: alloc_f32(s, &g, if attn_pf_off() { n } else { n.min(gemm_min()) } * 24 * (hp.extent + 1))?,
            bkv: s.alloc(&g, kvf.bkv_bytes())?,
            part: s.alloc(&g, PART_BYTES)?,
            att: q,
            opre: alloc_f32(s, &g, n * D)?,
            mx: alloc_f32(s, &g, n * D)?,
            xn: alloc_f32(s, &g, n * D)?,
            rlog: alloc_f32(s, &g, n * hp.n_exp)?,
            ids: s.alloc(&g, np * 4)?,
            rw: alloc_f32(s, &g, np)?,
            gu,
            dn: gu,
            act: alloc_f32(s, &g, np * hp.ff)?,
            hn: alloc_f32(s, &g, n * D)?,
            hg: alloc_f32(s, &g, NOUT * D)?,
            plist: s.alloc(&g, np * 4)?,
            // items: one per expert plus one per 32 pairs (the narrower split), 3 words each
            pitems: s.alloc(&g, (4 + 3 * (128 + NMAX * 8 / 32)) * 4)?,
            pitems2: s.alloc(&g, (4 + 3 * (128 + NMAX * 8 / 32)) * 4)?,
            gsplit: alloc_f32(s, &g, NMAX * 2048)?,
            // the widest pre-quantized X: MoE down (NMAX * top_k rows x ff) vs dense / gate_up (NMAX rows,
            // K up to the attention output 3072); x_quant() asserts every dispatch against these bytes
            xq: s.alloc(&g, (NMAX * D.div_ceil(32)).max(NMAX * 3072 / 32).max(NMAX * hp.top_k * hp.ff.div_ceil(32)) * 40)?,
            // Boot-fixed, NMAX-sized; zeroed on the first REGX transpose dispatch (GPU fill) so no
            // tail record can ever be read from uninitialized VRAM.
            xq2: s.alloc(&g, XQ2_BYTES)?,
            topk_p: s.alloc(&g, NOUT * TOPK_WGS as usize * TOPK * 8)?,
            tabs: {
                let t = crate::tables::words();
                let o = bar.alloc(&g, t.len() * 4)?;
                o.write(0, &t);
                o
            },
            ones: {
                let o = bar.alloc(&g, 4 * 4096)?;
                o.write(0, &[1.0f32; 4096]);
                o
            },
            rdone: {
                let o = bar.alloc(&g, 256)?;
                o.write(0, &[0u32; 1]);
                o
            },
            // P5 §5.3 dedup worklist: n * top_k <= 64 pairs -> at most 64 items (4 + 3*64 words; the 128-item
            // headroom matches pitems' sizing), 1-word header per list, 64 pair indices
            dedup_rdone: {
                let o = bar.alloc(&g, 64)?;
                o.write(0, &[0u32; 1]);
                o
            },
            dedup_items: bar.alloc(&g, 2048)?,
            dedup_items_dn: bar.alloc(&g, 64)?,
            dedup_list: bar.alloc(&g, 256)?,
        };
        let vb = n * D * 4;
        let mut mb = vec![];
        for _ in 0..NMB {
            let tick = bar.alloc(&g, TICK_WORDS * 4)?;
            let emb = bar.alloc(&g, vb)?;
            let b = [s.alloc(&g, vb)?, s.alloc(&g, vb)?, s.alloc(&g, vb)?, s.alloc(&g, vb)?];
            let bank_b12 = s.alloc(&g, vb)?;
            let bank_out = s.alloc(&g, vb)?;
            let pre_out = s.alloc(&g, vb)?;
            let logits = rb.alloc(&g, NOUT * hp.vocab * 4)?;
            // L-005: the candidate path keeps the full logits in VRAM and reads back only 32 pairs per row
            let logits_dev = s.alloc(&g, NOUT * hp.vocab * 4)?;
            let cands = rb.alloc(&g, NOUT * TOPK * 2 * 4)?;
            let hand = bar.alloc(&g, 256)?;
            hand.write(0, &[0u32; 16]);
            mb.push(MbBufs { tick, logits, logits_dev, cands, emb, b, bank_b12, bank_out, pre_out, hand });
        }
        // rings: all 40 sliding-window slots of a sequence; conv: all 48 slot conv states
        let rings = s.alloc(&g, nres * 40 * kvf.pair_bytes(RING))?;
        // the bf16 recent-token tail ring of the KVarN slots (allocated before the pool is sized: it counts
        // as ours); empty (a dummy 16 B) when no slot uses KVarN
        let tail_cap = kvf.tail_cap();
        let tail = s.alloc(&g, (nres * kvf.ntslots() * 2 * tail_cap * 2048).max(16))?;
        let conv = s.alloc(&g, 48 * nres * 3 * CONV_C * 4)?;
        let pt = bar.alloc(&g, nres * MAXPAGES * 4)?;
        pt.write(0, &vec![0u32; nres * MAXPAGES]);
        let sealed = bar.alloc(&g, nres * 8 * 4)?;
        sealed.write(0, &vec![0u32; nres * 8]);
        // L-009: sparse attention buffers (allocated iff CHERRY_SPARSE != 0; sparse_on also requires it != off)
        let sp_env = std::env::var("CHERRY_SPARSE").unwrap_or_default();
        let sp_on = !sp_env.is_empty() && sp_env != "0";
        let mut sparse_ctx = 262144usize;
        let mut sparse = None;
        if sp_on {
            if let Ok(v) = std::env::var("CHERRY_SPARSE_CTX") {
                sparse_ctx = v.parse::<usize>().unwrap_or(262144).clamp(4096, 262144);
            }
            let recs = sparse_ctx.div_ceil(32) as u32;
            let method = match std::env::var("CHERRY_SPARSE_METHOD").as_deref() {
                Ok("a2") => 1,
                Ok("b8") => 2,
                Ok("c") => 3,
                Ok("oracle") => 4,
                _ => 0,
            };
            let unit32 = if method == 2 { 0 } else { 1 };
            let bg = std::env::var("CHERRY_SPARSE_BG").is_ok_and(|v| v != "0");
            let mass = std::env::var("CHERRY_SPARSE_MASS").is_ok_and(|v| v != "0");
            let donor = match std::env::var("CHERRY_SPARSE_DONOR") {
                Ok(v) => v.parse::<u32>().unwrap_or(0xFFFFFFFF),
                Err(_) => 0xFFFFFFFF,
            };
            let frac: f32 = std::env::var("CHERRY_SPARSE_FRAC").ok().and_then(|v| v.parse().ok()).unwrap_or(0.25);
            ensure!(method != 4 || donor == 0xFFFFFFFF, "oracle sparse takes no donor");
            ensure!(donor == 0xFFFFFFFF || !bg, "donor sparse takes no bg (bg reads each slot's own scores)");
            // the meta kernel writes m2/m3 only for the methods that read them (method in its push), so the
            // unread tables may alias m1 - they are never dereferenced (L-009: writing them unconditionally
            // while aliased overran m1 by 135 MB and silently corrupted decode logits)
            let m1 = s.alloc(&g, 64 * recs as usize * 768)?;
            let (m2, m3) = (
                if method == 2 { s.alloc(&g, 64 * recs as usize * 1024)? } else { m1 },
                if method == 3 { s.alloc(&g, 64 * recs as usize * 512)? } else { m1 },
            );
            let score = s.alloc(&g, SPARSE_ROWS.max(1) * 64 * 32768 * 4)?;
            // mask and mass must be host-visible: the oracle writes masks, the mass probe dumps are read back
            let mask = bar.alloc(&g, SPARSE_ROWS * 64 * 1024 * 4)?;
            let mass_buf = rb.alloc(&g, if mass { SPARSE_ROWS * 64 * 8192 * 3 * 4 } else { 16 })?;
            let meta_end = bar.alloc(&g, nres * 8 * 4)?;
            meta_end.write(0, &vec![0u32; nres * 8]);
            sparse = Some(Sparse { method, unit32, frac_bits: frac.to_bits(), bg, donor, mass, recs, m1, m2, m3, score, mask, mass_buf, meta_end });
            eprintln!("{}: sparse on: method {method}, frac {frac}, bg {bg}, donor {donor}, mass {mass}, ctx {sparse_ctx}", g.name);
        }
        // L-010: vision tower: mmproj weights pinned in host RAM, streamed block-by-block into two scratch
        // slots. Every device window aliases scratch the text engine already owns (no new allocations: the KV
        // pool sizes identically with or without a vision tower, and nothing extra is held between images).
        let vision = match mmproj {
            Some(p) => {
                let mm = crate::vision::Mmproj::open(&g, p)?;
                let host_mib = mm.slice.bytes >> 20;
                let v = crate::vision::Vision::new(&g, &bufs, &mb[0].logits, mm)?;
                eprintln!("{}: vision: {host_mib} MiB pinned host, streamed {} blocks, cap {} image tokens/img", g.name, v.mm.hp.n_blk, v.mm.hp.max_tokens);
                Some(v)
            }
            None => None,
        };
        // the pool takes what is left: VRAM minus our own allocations minus the memory that must stay outside the
        // engine. Counted from our allocations, not sysfs: amdgpu places buffers lazily, so sysfs undercounts
        // untouched scratch, and an overcommit makes it evict buffers to system RAM. CHERRY is a desktop: keep at
        // least CHERRY_RESERVE_MIB (default 768) MiB of VRAM free of engine allocations, and always account for
        // what the desktop held before us plus a 256 MiB driver margin.
        let reserve_mib = std::env::var("CHERRY_RESERVE_MIB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(768);
        let reserve_floor = reserve_mib << 20;
        let non_engine = (base_used + (256 << 20)).max(reserve_floor);
        eprintln!("{}: weights {} MiB, scratch {} MiB, bar {} MiB", g.name, w.arena.allocated >> 20, scratch.allocated >> 20, bar.allocated >> 20);
        let total = g.vram_total() as usize;
        let (page_bytes, slot_off) = kvf.page_layout();
        // the drafter claims its own VRAM share (context KV) from what is left above the 1024-page pool floor
        let ours0 = w.arena.allocated + scratch.allocated + bar.allocated;
        let draft = match draft_path {
            Some(p) => Some(crate::dspark::Draft::new(&g, &mut scratch, &mut bar, &mut rb, p, draft_lm_head, nres, non_engine, ours0, page_bytes)?),
            None => None,
        };
        // DFlash-2 has no mask-embedding tensor: use the target's normalized token_embd row (SGLang's
        // get_input_embeddings() on mask_token_id), uploaded once at load.
        if let Some(d) = draft.as_ref() {
            if d.hp.kind == crate::dspark::DraftKind::Dflash2 {
                let mut row = vec![0.0f32; D];
                model.embed_row(d.hp.mask_token as u32, &mut row)?;
                let gain = model.gguf.bytes("token_embd_norm.weight")?;
                ensure!(gain.len() == D * 4, "unexpected token_embd_norm size");
                let s2: f32 = row.iter().map(|x| x * x).sum::<f32>() / D as f32;
                let inv = 1.0 / (s2 + hp.eps).sqrt();
                for (i, x) in row.iter_mut().enumerate() {
                    *x = *x * inv * f32::from_le_bytes(gain[i * 4..i * 4 + 4].try_into().unwrap());
                }
                d.load_mask_emb(&row);
                eprintln!("{}: DFlash-2 mask token {} embedding rms {:.4}", g.name, d.hp.mask_token, (row.iter().map(|x| x * x).sum::<f32>() / D as f32).sqrt());
            }
        }
        // L-017: the QSA indexer claims its share before the pool is sized. The caches are sized for the
        // no-QSA pool capacity (they are ~ctx-linear, so the shrunken pool is always covered); the mask's
        // per-slice stride is the attn3 constant 2048 words (262144 keys at 4-key granularity).
        let qsa_spec = crate::qsa::from_env()?;
        ensure!(qsa_spec.is_none() || !sp_on, "CHERRY_QSA and CHERRY_SPARSE are mutually exclusive (both drive the attn3 mask)");
        let ram_kv = std::env::var("CHERRY_RAM_KV").is_ok_and(|v| v != "0");
        if let Some(ctx) = target_ctx {
            ensure!(ctx >= PAGE && ctx <= MAXPAGES * PAGE, "--ctx {ctx} out of range [{PAGE}, {}]", MAXPAGES * PAGE);
            ensure!(qsa_spec.is_none() || ctx <= QSA_MAX_CTX, "--ctx {ctx} exceeds QSA indexer ceiling ({QSA_MAX_CTX} tokens): lower --ctx or disable --qsa");
        }
        let mut qsa = None;
        if let Some((path, qcfg)) = &qsa_spec {
            let host = crate::qsa::Qsa::read_file(path)?;
            let fit_pre = total.saturating_sub(non_engine + ours0 + draft.as_ref().map_or(0, |d| d.warena.allocated)) / page_bytes;
            if std::env::var("CHERRY_QSA_DEBUG").is_ok_and(|v| v != "0") {
                eprintln!("qsa-fit: total {} MiB non_engine {} ours0 {} draft {} page {} fit_pre {}", total >> 20, non_engine >> 20, ours0 >> 20, draft.as_ref().map_or(0, |d| d.warena.allocated) >> 20, page_bytes >> 10, fit_pre);
            }
            // Derive QSA cache depth from --ctx (clamped to QSA_MAX_CTX = 262144). Under --ram-kv, the KV pool
            // lives in host RAM (not VRAM), so never shrink qsa_ctx by VRAM pool fit (which would silently drop
            // deep keys while serving --ctx).
            let want_qsa_ctx = target_ctx.map_or(QSA_MAX_CTX, |c| c.next_multiple_of(PAGE).min(QSA_MAX_CTX));
            let qsa_ctx = if ram_kv { want_qsa_ctx } else { fit_pre.min(want_qsa_ctx / PAGE) * PAGE };
            if qsa_ctx < want_qsa_ctx {
                // never silent: the indexer caches stop at qsa_ctx, so keys past it leave the QSA
                // selection's reach - deep middle context degrades even though --ctx was accepted
                eprintln!(
                    "{}: WARNING: qsa indexer cache shrunk to {} tok < requested {} ({}): selection past {} tok is not covered - free VRAM or use --ram-kv for full --ctx QSA",
                    g.name, qsa_ctx, want_qsa_ctx,
                    if ram_kv { "unexpected ram-kv shrink" } else { "VRAM pool fit" }, qsa_ctx
                );
            }
            // L-041: the block VRAM cache rides --ram-kv only (its whole point is keeping host-pool
            // PCIe reads off the decode steps; a VRAM pool is already on-chip). A MIB > 0 without
            // --ram-kv is reported and ignored - the VRAM-fit arithmetic then stays identical to a
            // cache-less boot. The stats block is BAR (host-visible): the --probe qsa arm reads it
            // after the fence without a readback dispatch.
            let qc_stats = if qcfg.cache_mib > 0 && ram_kv {
                Some(bar.alloc(&g, 64)?)
            } else {
                if qcfg.cache_mib > 0 {
                    eprintln!("{}: qsa cache: CHERRY_QSA_CACHE_MIB={} ignored (needs --ram-kv)", g.name, qcfg.cache_mib);
                }
                None
            };
            let q = crate::qsa::Qsa::new(&g, &mut scratch, &host, nres, qsa_ctx, *qcfg, qc_stats)?;
            if let Some(qc) = q.qcache.as_ref() {
                eprintln!(
                    "{}: qsa: cache {} MiB, {} sets x 8 ways, f16 payload ({:.1}x K={}/layer, shared across res), epoch in RowDesc w8",
                    g.name, qcfg.cache_mib, qc.sets, qc.sets as f64 / qcfg.kblk as f64, qcfg.kblk
                );
            }
            eprintln!(
                "{}: qsa: {} (8 indexers, {qsa_ctx} tok cache: {} MiB), budget {:?} blocks (stride {}, union cap {}), local {}, sink {}, qw {}",
                g.name, path.display(), crate::qsa::Qsa::cache_bytes(nres, qsa_ctx, qcfg) >> 20,
                qcfg.k, qcfg.kblk, qsa_union_cap(qcfg.kblk, qcfg.qw), qcfg.local, qcfg.sink, qcfg.qw
            );
            if qcfg.kblk > 1024 {
                eprintln!("{}: qsa: K={k} blocks (8K tokens) - union gather is ~4x the K=512 cost", g.name, k = qcfg.kblk);
            }
            // ROI #9: worst-case NON-union split budget must fit PART_BYTES at the smaller KMAX.
            // Phase 3: QSA visits cover QSA_ROWS rows, so the bound scales with the widened rings;
            // the union path has its own per-run guard in plan_batch. A kblk change must fail loudly
            // here rather than silently overrun the shared partial arena.
            let kmax = qsa_kmax() as usize;
            let nch_worst = (4 * qcfg.kblk as usize + qcfg.qw as usize + 31 + kmax - 1) / kmax;
            ensure!(nch_worst <= 1024, "qsa KMAX={kmax}: worst non-union split count {nch_worst} exceeds 1024");
            ensure!(nch_worst * 8 * 392 * 4 * QSA_ROWS <= PART_BYTES,
                    "qsa KMAX={kmax}: worst non-union partials {} B exceed PART_BYTES {}",
                    nch_worst * 8 * 392 * 4 * QSA_ROWS, PART_BYTES);
            qsa = Some(q);
        }
        let ours = w.arena.allocated + scratch.allocated + bar.allocated + draft.as_ref().map_or(0, |d| d.warena.allocated) + qsa.as_ref().map_or(0, |q| q.warena.allocated);
        let fit = total.saturating_sub(non_engine + ours) / page_bytes;
        let max_pool_pages = 0xFFFF_0000 / page_bytes;
        let npages = if ram_kv {
            // --ram-kv pins the pool in host RAM: size from --ctx (+256 pages headroom), not VRAM fit.
            let ctx_pages = target_ctx.map_or(1024, |c| c.div_ceil(PAGE));
            ensure!(ctx_pages <= max_pool_pages, "--ctx needs {ctx_pages} KV pages ({} MiB), exceeding the single-buffer host KV pool cap ({max_pool_pages} pages)", (ctx_pages * page_bytes) >> 20);
            let floor_pages = (ctx_pages + 256).min(max_pool_pages);
            pool_pages.unwrap_or(fit.max(floor_pages)).max(ctx_pages).min(max_pool_pages)
        } else {
            pool_pages.unwrap_or(fit).min(fit).min(max_pool_pages)
        };
        ensure!(npages >= 4, "no VRAM left for the KV pool ({} MiB ours, {} MiB kept, {} MiB total)", ours >> 20, non_engine >> 20, total >> 20);
        if draft.is_some() {
            let need_pages = target_ctx.map_or(1024, |c| c.div_ceil(PAGE));
            ensure!(npages >= need_pages, "drafter loaded but only {npages} KV pages left (need {need_pages}): shrink the reserve, --ctx, or the draft window");
        }
        // L-017b: --ram-kv boots with the pool ALREADY host-resident (vs L-017's mid-run evict): the
        // same page count, pinned host arena instead of VRAM, so every kernel reads the pool through
        // its plain device address and the VRAM the pool would occupy stays free. QSA-gated: only
        // masked (QSA) passes may read a host pool (segment_cb refuses the dense ones).
        ensure!(!ram_kv || qsa_spec.is_some(), "CHERRY_RAM_KV needs --qsa <indexer>: only QSA-masked passes may read a host pool");
        // L-020a4: a host-resident KVarN pool is only safe while the QSA arming gate and the
        // attn_qsa decode agree (both under QSA_KVN); if the gather path is not compiled in, the
        // armed batch would bypass segment_cb's dense refusal - refuse at boot instead.
        ensure!(!ram_kv || !kvf.kvarn() || QSA_KVN, "CHERRY_RAM_KV with a KVarN recipe needs the 20a4 attn_qsa KVarN path");
        let mut pa = Arena::new(if ram_kv { Place::Host } else { Place::DeviceOnly }, 0);
        let pool = pa.alloc(&g, npages * page_bytes)?;
        std::mem::forget(pa);
        if ram_kv {
            // same guarantee qsa_ram_evict gives the bench-ram cells: never-written pages read as zeros
            let zero = vec![0u8; 1 << 20];
            for o in (0..npages * page_bytes).step_by(zero.len()) {
                let n = zero.len().min(npages * page_bytes - o);
                pool.write::<u8>(o, &zero[..n]);
            }
            eprintln!("{}: ram-kv: KV pool pinned in host RAM, VRAM freed: {} MiB", g.name, npages * page_bytes >> 20);
        }
        let kvdesc = {
            let mut d = String::new();
            for s in 0..8 {
                if s > 0 && kvf.kfull[s] == kvf.kfull[0] && kvf.vfull[s] == kvf.vfull[0] {
                    continue;
                }
                d.push_str(&format!("s{s}:{}/{},", fmt_name(kvf.kfull[s]), fmt_name(kvf.vfull[s])));
            }
            d.push_str(&format!("swa:{}/{},tail{}", fmt_name(kvf.kswa), fmt_name(kvf.vswa), kvf.tail));
            d
        };
        if let Some((u, t)) = g.vram_sysfs() {
            eprintln!("{}: {} KV pages ({} MiB, {}), VRAM {} / {} MiB", g.name, npages, npages * page_bytes >> 20, kvdesc, u >> 20, t >> 20);
        }
        let mut recs = vec![];
        let mut fences = vec![];
        for _ in 0..NMB {
            let mut r = Rec::new(&g, false)?;
            if debug {
                r.step = Some((g.cq, g.fence()?));
            }
            recs.push(std::cell::RefCell::new(r));
            fences.push(g.fence()?);
        }
        let tune = std::cell::RefCell::new(crate::tune::Tune::load(&g.pci));
        // L-041: epochs count from 1 with the cache on (a 0 epoch matches nothing: tag words are
        // zero-invalid at boot); absent = off, RowDesc word 8 stays a declared-unused 0.
        let qepoch = qsa.as_ref().and_then(|q| q.qcache.as_ref()).map(|_| std::rc::Rc::new(QsaEpoch { v: (0..nres).map(|_| std::cell::Cell::new(1)).collect(), wrap: std::cell::Cell::new(false), clock: std::cell::Cell::new(0) }));
        Ok(Card { kvf, page_bytes, slot_off, tail, tail_cap, sealed, g, w, scratch, bar, rb, bufs, mb, pool, npages, rings, conv, pt, visits, nres, recs, fences, tune, cache: Default::default(), draft, tap_dump: None, tap_dump_on: std::cell::Cell::new(false), xq2_zeroed: std::cell::Cell::new(false), dcache: Default::default(), sparse, sparse_on: std::cell::Cell::new(sp_on), sparse_ctx,
            qsa, qsa_on: std::cell::Cell::new(true), ram: std::cell::Cell::new(if ram_kv { pool.addr } else { 0 }), ram_host: Default::default(), qsa_frontier: (0..nres).map(|_| std::cell::Cell::new(0)).collect(), qsa_disarmed: (0..nres).map(|_| std::cell::Cell::new(false)).collect(), sel_row: (0..nres).map(|_| std::cell::Cell::new(u32::MAX)).collect(), last_sel: std::cell::Cell::new(false), qepoch,
            vision, emb_tab: None, embarena: None, cb_retire: vec![], emb_row_bytes: 0 })
}

    /// the pool base every attention/commit/seal visit pushes: the VRAM pool, or once
    /// `qsa_ram_evict` moved it, the tagged host chunk table (kv.glsl pool_page)
    pub(crate) fn pool_base(&self) -> u64 {
        let r = self.ram.get();
        if r != 0 {
            r
        } else {
            self.pool.addr
        }
    }
}

/// Dispatch helpers: one place for push-constant layouts (must match the shaders).
pub struct K<'a> {
    pub emu: bool,
    /// the recording runs in profile mode (`AUX_PROF=1`): record-and-submit, new kernels disabled.
    /// Carried on K so helpers that only see K (mixes, conv, x_quant) gate on the same flag as Engine.
    pub prof: bool,
    pub c: &'a Card,
    pub hp: &'a Hp,
    pub tick: u64,
    pub n: usize,
    /// some sequence has 2+ rows in this microbatch: it runs the prefill kernels whatever its size (LOG L-019)
    pub multi: bool,
    /// speculative path (LOG L-006): 0 = off; 1 = committed pass (capture tasks, append drafter context-KV
    /// injection + f_rnn); 2 = verify pass (as 1 without the f_rnn refresh, plus the conv history capture).
    pub spec: u8,
    /// max keys per chunk this microbatch can visit (full attention, sliding window): sizes attn3 (L-007)
    pub maxkeys: (u32, u32),
    /// sparse decode attention enabled for this microbatch (LOG L-009)
    pub sparse: bool,
    /// the trained QSA indexer drives this microbatch (plan L-017): block-key appends on every full-slot
    /// visit, and score/select/mask + the attn3 mask on full-slot decode batches (rows <= SPARSE_ROWS)
    pub qsa: bool,
    /// L-021b: the score/select/gather chain is skipped below 4 * QSA budget blocks (all keys fit
    /// in the card's cache even on a host-resident pool); block-key appends still run.
    pub qsa_chain: bool,
    /// L-024c batch-shape gate for exact D-UNION; the per-visit `!pf` / gatherability gates still apply.
    pub qsa_union: bool,
    /// ROI #14: the eight-row pipeline was selected (also part of the CB replay key).
    pub qsa_union8: bool,
    /// L-027 Card B arm bits, computed once per recording from the effective tune choices: bit0 fused
    /// router (VR=0), bit1 packed ctrl_down, bit2 packed ctrl_post, bit3 conv mode-2 reduced grid,
    /// bit4 ROI #16 n=1 fused router GEMV (wins over bit 0 when both toggles are set), bits 5..10 the
    /// conv/attn fusion and prefill ROI #4-#8 arms, bits 12..14 Batch 3A, bit 16 ROI #19 Q8_1 fusion,
    /// bits 17/18 Batch 3B IQ2 gate_up / IQ4_NL down, bits 19..21 Tier 2 PF ctrl/mix/router,
    /// bit 15 L-069 fused gain/forget IO, bit 22 sliding-window mode-0 conv.
    /// Bit 23 is attn_pf packed-f16 QK (PK-FMA), bit 24 is dense Q8 REGX,
    /// bit 25 is the prefill qkvr geometry opt; bit 26 is free if DUAL is revived.
    pub arms: u32,
    /// L-027 Card B: every verify row belongs to one sequence run (conv mode 2's `i == 0` rule).
    pub runs1: bool,
    /// Prefill ROI #4: number of sequence runs in the batch (maximal same-`res` row groups, the tick's
    /// `nseq`). Only the reduced mode-1 conv commit grid reads it.
    pub nrun: u16,
    /// ROI #2/#3: this recording's replay key pins the tick's chunk counts (both visits), so
    /// `attn_merge` may take the single-chunk fast path. False on decode and on the never-replayed
    /// record-and-submit paths (arms_for never reads it; `..k` inherits it).
    pub chunk_keyed: bool,
}

impl K<'_> {
    /// Prefill kernels (GEMMs, attn_pf, grouped-expert GEMMs) instead of the decode ones: large batches, and batches in
    /// which a sequence has several rows. The decode attention and dense mat-vecs gave intermittently wrong logits for
    /// multi-row sequences when two microbatches interleave on a card (root cause not found; LOG L-019).
    pub fn pf(&self) -> bool {
        self.n >= gemm_min() || self.multi
    }

    /// Prefill ROI #4: the reduced mode-1 commit grid (`nrun` workgroups, one per sequence run) when
    /// the arm is live; `None` keeps the legacy `grid.y = n`.
    fn conv_rungrid_y(&self, only: u32) -> Option<u32> {
        (only == 1 && pf_visit(self) && conv_rungrid() && self.nrun > 0 && self.nrun as usize <= CONV_RUN_CAP)
            .then_some(self.nrun as u32)
    }

    fn g(&self) -> &Gpu {
        &self.c.g
    }

    /// mmq pipeline (v6): the wave32 variant when the toggle is ON and the device supports it
    /// (`Gpu::supports_w32`), the wave64 `Gpu::pipe` otherwise. Both mmq shaders carry wave-size-agnostic
    /// reduction trees (differential 64/64 on the 6900 XT, 0 bit-diffs on wave32 and wave64).
    fn mmq_pipe(&self, name: &'static str, spec: &[u32]) -> Result<Arc<gpu::Pipe>> {
        if mmq_w32() && self.g().supports_w32() {
            self.g().pipe_w32(name, spec)
        } else {
            self.g().pipe(name, spec)
        }
    }
    /// Wave D arm, mirrored byte-for-byte in gemm_inner's v5 predicate: bit 24 is only set on
    /// prefill / spec != 2, and REGX=1 is only ever pushed through the wave32 pipeline.
    fn regx_on(&self) -> bool {
        self.arms & ARM_DENSE_Q8_REGX != 0 && dense_q8_regx() && spec_prefill(self.spec)
            && mmq_active() && mmq_v5() && mmq_xq() && mmq_w32() && self.g().supports_w32()
    }

    /// Map an already-quantized D-wide xq region to its fixed XQ2 region; the canonical regions
    /// are `b.xq.addr + i * n*(D/32)*40`, so the offset is enough (and independent of the norm).
    fn regx_region(&self, xq: u64) -> Result<u64> {
        ensure!(self.n > 0 && self.n <= NMAX, "regx: live n {} outside 1..={}", self.n, NMAX);
        let b = &self.c.bufs;
        let stride = self.n.checked_mul(D / 32).and_then(|v| v.checked_mul(40)).ok_or_else(|| anyhow::anyhow!("regx region overflow"))?;
        let off = xq.checked_sub(b.xq.addr).ok_or_else(|| anyhow::anyhow!("regx: xq {xq:#x} before b.xq {:#x}", b.xq.addr))?;
        ensure!(off % stride as u64 == 0, "regx: xq offset {off} is not a D-wide region boundary");
        let i = off / stride as u64;
        ensure!(i < 3, "regx: xq region {i} out of range");
        Ok(b.xq2.at((i as usize) * XQ2_D_PLANE))
    }

    /// xq2_transpose.comp: canonical Q8_1 blocks -> 144-B XQ2 records. Grid is
    /// (ceil(ceil(n/4)/32), K/32, 1); 256 threads = 32 token groups x 8 q words, so the 128-B
    /// XD plane of each record is written by one fully coalesced wave. The one boot fill makes
    /// tail records deterministic even for buckets smaller than the NMAX-sized arena.
    fn xq2_transpose(&self, rec: &mut Rec, xq: u64, xq2: u64, k: usize, label: &'static str) -> Result<()> {
        ensure_xq2(xq2)?;
        ensure!(k % 32 == 0, "xq2_transpose: K {k} not a multiple of 32");
        let p = self.g().pipe("xq2_transpose", &[])?;
        let push = Push::new().p(xq).p(xq2).u(k as u32).u(self.n as u32).u((k / 32) as u32);
        ensure!(push.0.len() == 28, "xq2_transpose push layout");
        if !self.c.xq2_zeroed.replace(true) {
            rec.fill(self.g(), &self.c.bufs.xq2, self.c.bufs.xq2.bytes, 0);
        }
        rec.tag = Some(label);
        rec.dispatch(self.g(), &p, &push, (self.n.div_ceil(4).div_ceil(32) as u32, (k / 32) as u32, 1));
        rec.tag = None;
        Ok(())
    }

    /// Only these two dense roles get their own tune key: every other projection shares one shape key
    /// (attn_rel is visited 48x/step and must not inflate the key space, LOG L-004).
    fn dense_tag(label: &str) -> &'static str {
        match label {
            "q" => "q",
            "gate" => "gate",
            _ => "",
        }
    }

    /// Tuned kernel for a mat-vec shape (times candidates on first use; persisted per card).
    fn choice(&self, t: &Tensor, moe: bool, nb: u32) -> Result<crate::tune::Choice> {
        self.choice_s(t, moe, nb, false, "")
    }

    /// Same shape with a role tag (`q` / `gate`) or the dedicated `dot4` family key.
    fn choice_t(&self, t: &Tensor, moe: bool, nb: u32, tag: &str) -> Result<crate::tune::Choice> {
        self.choice_s(t, moe, nb, false, tag)
    }

    /// As `choice`, with the fused SiTU epilogue as part of the tune key (decode wave 1): the `gate_up` SITU = 1
    /// dispatch gets its own optimal (WAVES, TLDS, XLDS, UNR) instead of inheriting the non-SITU choice.
    /// Tile64 BSOA is the exception: its choice (2004) and spec (RPW 32 / W4 / SGN 1 / TLDS 1 / XLDS 2 / UNR 0)
    /// are fixed, so neither a tuned entry nor a stale `-bsoa` cache row can change the decode reader.
    /// `tag` is appended AFTER `-situ` / `-soa`; only `choice_t` passes a non-empty tag.
    fn choice_s(&self, t: &Tensor, moe: bool, nb: u32, situ: bool, tag: &str) -> Result<crate::tune::Choice> {
        if crate::tune::is_bsoa(t) {
            return Ok(crate::tune::BSOA_CHOICE);
        }
        let key = crate::tune::key_t(t, moe, nb, situ, tag);
        if let Some(&c) = self.c.tune.borrow().map.get(&key) {
            return Ok(c);
        }
        let c = crate::tune::tune_one(&self.c.g, t, moe, nb, self.c.bufs.tabs.addr, self.c.bufs.ones.addr, situ, tag == "dot4")?;
        let mut tu = self.c.tune.borrow_mut();
        tu.map.insert(key, c);
        tu.dirty = true;
        Ok(c)
    }

    /// The choice `mmv_l` ACTUALLY dispatches (post-rewrite). A fused mirror is valid only against this,
    /// never against the raw tune value (AUX_NO_MMV7/3 and the batch>1 mmv6 rewrite fold in here).
    fn mmv_eff(&self, t: &Tensor, label: &'static str, nb: u32) -> Result<crate::tune::Choice> {
        if self.emu { return Ok(0); }
        let ch = self.choice_t(t, false, nb, Self::dense_tag(label))?;
        let ch = if label == "q" && nb == 1 && !self.pf() { crate::tune::mmv6_min_wgs(t, ch, 1, dense_wgs_min()) } else { ch };
        let ch = if (100..4000).contains(&ch) && nb > 1 { 0 } else { ch };
        let ch = if nb > 1 && ((4000..5000).contains(&ch) && std::env::var("AUX_NO_MMV7").is_ok()
            || (1..100).contains(&ch) && std::env::var("AUX_NO_MMV3").is_ok()) { 0 } else { ch };
        Ok(ch)
    }

    /// (pipeline, workgroups) for a tuned choice
    /// (pipeline, workgroup grid) for a tuned choice; `pairs` = expert pairs (MoE) or 1,
    /// `sorted` = ids[64 + z] holds the stable pair permutation, written by moe_pair_order (L-025) or by
    /// router_dedup's Phase 3 in the same visit (§2, CHERRY_MOE_DEDUP_SORT - same permutation, no pass).
    fn mmv_pipe(&self, t: &Tensor, moe: bool, nb: u32, ch: crate::tune::Choice, pairs: u32, sorted: bool) -> Result<(Arc<gpu::Pipe>, (u32, u32, u32))> {
        let m = t.rows();
        let g2 = |wgs: usize| ((wgs.min(32768)) as u32, wgs.div_ceil(32768) as u32, if moe { pairs } else { 1 });
        if ch >= 5000 {
            // A dot4 choice is decoded by mmv_l_q4 only (it needs the Q8_1 xq base under p.tick). It must
            // never flow into the 4000.. mmv7 / mmv6 / mmv3 ladder: decode it to a canonical kernel here.
            let safe = if !moe && !self.emu && t.soa.is_none() && t.rows() >= 64
                && crate::gpu::mmv7_fmt(t.fmt) && t.k() % 256 == 0 { 4004 } else { 0 };
            return self.mmv_pipe(t, moe, nb, safe, pairs, sorted);
        }
        Ok(if ch == 0 {
            (self.g().pipe("mmv", &[t.fmt, if moe { 1 } else { nb }, moe as u32, self.emu_mode(t.fmt)])?, g2(m))
        } else if (4000..5000).contains(&ch) {
            let (spec, grid) = crate::tune::mmv7_choice(t, nb, ch);
            (self.g().pipe("mmv7", &spec)?, grid)
        } else if crate::tune::mmv6_family(ch) {
            let (spec, grid) = crate::tune::mmv6_choice(t, moe, ch, pairs, sorted);
            (self.g().pipe("mmv6", &spec)?, grid)
        } else if ch >= 100 {
            let (spec, grid) = crate::tune::mmv4_choice(t, moe, ch, pairs);
            (self.g().pipe("mmv4", &spec)?, grid)
        } else {
            let rw = ((t.row_bytes + 7) / 4) as u32;
            (self.g().pipe("mmv3", &[t.fmt, if moe { 1 } else { nb }, moe as u32, ch, rw, tlds(), 0, 0])?, g2(m.div_ceil(ch as usize)))
        })
    }

    /// llama.cpp CPU vec_dot input rounding per weight format (oracle calibration, AUX_EMU=1)
    fn emu_mode(&self, fmt: u32) -> u32 {
        if !self.emu {
            return 0;
        }
        match fmt {
            0 => 0,
            1 => 3,
            2 | 10 | 11 => 2,
            _ => 1,
        }
    }

    pub fn mmv(&self, rec: &mut Rec, t: &Tensor, x: u64, y: u64, acc: bool) -> Result<()> {
        self.mmv_l(rec, t, x, y, acc, "mmv")
    }

    pub fn mmv_l(&self, rec: &mut Rec, t: &Tensor, x: u64, y: u64, acc: bool, label: &'static str) -> Result<()> {
        self.mmv_l_q4(rec, t, x, y, acc, label, 0)
    }

    /// ROI #17b: `o`'s merge epilogue pre-quantized its activation into a dedicated xq region; feed that
    /// region to the Q8_1 dot4 GEMV instead of re-running x_quant inside mmv_l_q4.
    pub fn mmv_l_prexq(&self, rec: &mut Rec, t: &Tensor, x: u64, y: u64, acc: bool, label: &'static str, xq_pre: u64) -> Result<()> {
        self.mmv_l_q4(rec, t, x, y, acc, label, xq_pre)
    }

    /// As `mmv_l`, with the `x` rows optionally pre-quantized into Q8_1 blocks by the caller (L-037):
    /// `xq_pre` is an x_quant-layout region (n rows x K/32 blocks of 40 bytes). 0 = not pre-quantized.
    /// The decode `q4_pf` region is D-wide; a caller-supplied fused region may have K != D (ROI #17b's
    /// `o` projection has K = 3072) as long as K % 32 == 0 and the region holds n * K/32 * 40 bytes.
    /// OUTSIDE a group: x_quant barriers on both sides, which inside the L1071 fan-out would serialize
    /// it, so in-group dispatches without a hoisted region stay on the tuned path. Zero b.xq aliasing
    /// either way: every write is an x_quant barrier-bracketed dispatch and every reader follows it.
    pub fn mmv_l_q4(&self, rec: &mut Rec, t: &Tensor, x: u64, y: u64, acc: bool, label: &'static str, xq_pre: u64) -> Result<()> {
        if pf_gemm_route(self.pf(), self.n, acc, self.emu, t.k()) {
            return self.gemm(rec, t, x, y, label);
        }
        // L-037 / ROI #18: dense projections with enough rows to fill the dot4 grid (q 3072, o 2304,
        // k / v / kdyn / vdyn >= 512) run the Q8_1 dot4 kernels at decode/verify batch sizes:
        // Q8_0 -> mmv7_q8_dot4, Q4_K (opt-in) / Q5_K / Q6_K -> mmv7_q5_q6_dot4 with FMT = t.fmt.
        // n in 1..=8: the canonical chunk is one dispatch; a tuned dot4 choice may split it into
        // row-disjoint chunks staged from the SAME xq region (the kernel clamps stores per chunk).
        // Hoisted regions are D-wide for q4_pf; a caller-supplied region may be any K % 32 == 0
        // (o's K = 3072), with the caller proving the region's byte extent at the dispatch site.
        let q4 = !acc && !self.emu && !self.pf() && !pf_fam("dense")
            && t.rows() >= 512 && (1..=8).contains(&self.n)
            && (t.fmt == 2 && mmv7_q8_dot4() && t.k() % 32 == 0
                || t.fmt == 3 && mmv7_q4_dot4() && t.k() % 256 == 0
                || matches!(t.fmt, 4 | 5) && mmv7_q56_dot4() && t.k() % 256 == 0)
            && (xq_pre == 0 || t.k() % 32 == 0);
        let xq = if !q4 {
            0
        } else if xq_pre != 0 {
            xq_pre // quantized before the group opened: in-group readers only, no writer
        } else if !rec.grouped {
            self.x_quant(rec, x, self.c.bufs.xq.addr, t.k(), t.k(), self.n as u32, 1, "x_quant")?;
            self.c.bufs.xq.addr
        } else {
            0 // inside a group without a hoisted region: tuned path (q4_pf)
        };
        rec.tag = Some(label);
        if xq != 0 {
            // spec (constant_id order): [NB, G = K/32, RPW, WGS = SG * WAVES, SG, WAVES, XLD, DBG
            // (, FMT = t.fmt for the K-quant kernel - ALL 9 words, including on the canonical fallback)];
            // grid = ceil(rows / (RPW * WAVES)). NB = next_pow2(n) is the canonical single chunk.
            let nb4 = self.n.next_power_of_two() as u32;
            let g4 = (t.k() / 32) as u32;
            let (mut nbb, mut waves) = (nb4, 4u32);
            if std::env::var("CHERRY_TUNE_DOT4").is_ok_and(|v| v.trim() == "1") {
                let ch4 = self.choice_t(t, false, nb4, "dot4")?;
                if (5000..6000).contains(&ch4) {
                    let d = ch4 - 5000;
                    nbb = d / 16;
                    waves = d % 16;
                }
            }
            // Defensive decode: a corrupt tune entry must not build a zero-NB or 0-wave pipeline.
            nbb = nbb.clamp(1, nb4);
            if !matches!(waves, 2 | 4 | 8) {
                waves = 4;
            }
            let spec = if t.fmt == 2 {
                vec![nbb, g4, 4, 64 * waves, 64, waves, 1, 0]
            } else {
                vec![nbb, g4, 4, 64 * waves, 64, waves, 1, 0, t.fmt]
            };
            let p4 = if t.fmt == 2 {
                self.g().pipe("mmv7_q8_dot4", &spec)?
            } else {
                self.g().pipe("mmv7_q5_q6_dot4", &spec)?
            };
            let grid = (t.rows().div_ceil(4 * waves as usize) as u32, 1, 1);
            let mut b0 = 0u32;
            while b0 < self.n as u32 {
                let push = Push::new()
                    .p(t.addr)
                    .p(0u64) // x: unused - activations arrive as the Q8_1 blocks under tick
                    .p(y)
                    .p(xq) // tick: Q8_1 X base, n rows x G blocks of 40 bytes (x_quant layout)
                    .p(0u64) // ids / scale: unused
                    .p(0u64)
                    .u(t.row_bytes as u32)
                    .u(t.k() as u32)
                    .u(t.rows() as u32)
                    .u(self.n as u32)
                    .u(t.k() as u32) // ldx: unused
                    .u(t.rows() as u32) // ldy
                    .u(1)
                    .u(0)
                    .u(b0)
                    .u(0) // acc: q4 implies !acc
                    .f(1.0)
                    .u(1);
                rec.dispatch(self.g(), &p4, &push, grid);
                b0 += nbb;
            }
            rec.tag = None;
            return Ok(());
        }
        let m = t.rows();
        let kdim = t.k();
        let v2 = !self.emu;
        let mut b0 = 0;
        // L-006: a speculative verify batch must produce logits bit-identical to one-row-at-a-time decoding
        // (greedy spec-check). The tuned variants differ by batch bucket, so spec passes chunk one row per
        // dispatch with the nb=1 choice; the kernels take the row via the b0 offset, making this exact.
        let chunk = 16;
        while b0 < self.n {
            let nb = (self.n - b0).min(chunk).next_power_of_two() as u32;
            let ch = if v2 { self.choice_t(t, false, nb, Self::dense_tag(label))? } else { 0 };
            // L-025: A/B only (default off). q gains 0.7 ms/step but the associated pipeline change costs more
            // elsewhere (gate 0.12 -> 0.59, whole step +0.2); kept behind CHERRY_DENSE_WGS_MIN for re-measurement.
            let ch = if label == "q" && nb == 1 && !self.pf() && v2
                { crate::tune::mmv6_min_wgs(t, ch, 1, dense_wgs_min()) } else { ch };
            // mmv4 / mmv6 are batch-1 kernels
            let ch = if (100..4000).contains(&ch) && nb > 1 { 0 } else { ch };
            // debugging: AUX_NO_MMV7 / AUX_NO_MMV3 send those batched choices to mmv
            let ch = if nb > 1 && ((4000..5000).contains(&ch) && std::env::var("AUX_NO_MMV7").is_ok() || (1..100).contains(&ch) && std::env::var("AUX_NO_MMV3").is_ok()) { 0 } else { ch };
            let (p, groups) = self.mmv_pipe(t, false, nb, ch, 1, false)?;
            let push = Push::new()
                .p(t.addr)
                .p(x)
                .p(y)
                .p(self.tick)
                .p(self.c.bufs.ids.addr)
                .p(self.c.bufs.ones.addr)
                .u(t.row_bytes as u32)
                .u(kdim as u32)
                .u(m as u32)
                .u(self.n as u32)
                .u(kdim as u32)
                .u(m as u32)
                .u(1)
                .u(0)
                .u(b0 as u32)
                .u(acc as u32)
                .f(1.0)
                .u(1)
                .p(self.c.bufs.tabs.addr);
            rec.dispatch(self.g(), &p, &push, groups);
            b0 += chunk;
        }
        rec.tag = None;
        Ok(())
    }

    /// Q8_1 pre-quantization for gemm_mmq XQ = 1 (x_quant.comp): f32 X[n_rows][ldx] (ldx = row stride in
    /// elements, K contiguous per row) -> bufs.xq rows x (K/32) blocks of 40 bytes. One dispatch per GEMM:
    /// no cross-dispatch caching (zero aliasing risk), and AUX_PROF=1 shows the cost under `label`.
    /// Barriers on BOTH sides: the xq scratch is rewritten while an earlier gemm_mmq of the same recording
    /// may still be reading it (independent groups omit per-dispatch barriers - WAR), and the GEMM that
    /// reads the fresh blocks must wait for the write (RAW).
    pub fn x_quant(&self, rec: &mut Rec, x: u64, xq: u64, k: usize, ldx: usize, n_fixed: u32, xmul: u32, label: &'static str) -> Result<()> {
        ensure!(k % 32 == 0 && ldx % 32 == 0, "x_quant: K/ldx must be multiples of 32 (k {k} ldx {ldx})");
        let rows = if n_fixed > 0 { n_fixed as usize } else { self.n * xmul as usize };
        ensure!(rows * (k / 32) * 40 <= self.c.bufs.xq.bytes, "x_quant: {rows} rows x k {k} exceed the xq buffer");
        let p = self.g().pipe("x_quant", &[])?;
        let push = Push::new().p(x).p(xq).p(self.tick).u(k as u32).u(ldx as u32).u(rows as u32).u(xmul);
        rec.barrier(self.g());
        rec.tag = Some(label);
        rec.dispatch(self.g(), &p, &push, ((k / 32).div_ceil(64) as u32, rows as u32, 1));
        rec.barrier(self.g());
        Ok(())
    }

    /// ROI #12: region plan for the fused Q8_1 epilogue, mirroring `x_quant_pf` / `q4_pf`'s
    /// `base + i*stride` layout. All-zero = no fusion (keep the x_quant dispatches). Bounds are
    /// checked as OFFSETS into b.xq, never as GPU virtual addresses; a shared norm emits region 0
    /// only and the caller returns that address for all three readers. No extra barrier is needed:
    /// this dispatch is outside the L1071 group, so `Rec::dispatch`'s implicit post barrier is the
    /// single RAW epoch before the reader group's first dispatch.
    fn fused_xq_regions(&self, shared: bool) -> Option<[u64; 3]> {
        if !xq_fuse_on() || self.emu || skip("proj") || D % 32 != 0 || D > 3072 {
            return None;
        }
        // Only the two hoist paths consume these regions; identical gates to x_quant_pf / q4_pf.
        let pf_hoist = (self.pf() || self.n >= 2 && pf_fam("dense")) && mmq_active() && mmq_xq();
        let d4_hoist = (mmv7_q8_dot4() || mmv7_q56_dot4() || mmv7_q4_dot4()) && !self.pf() && !pf_fam("dense")
            && (1..=8).contains(&self.n);
        if !pf_hoist && !d4_hoist {
            return None;
        }
        let stride = self.n.checked_mul(D / 32)?.checked_mul(40)?;
        let need = if shared { stride } else { stride.checked_mul(3)? };
        let b = &self.c.bufs;
        if need > b.xq.bytes {
            return None;
        }
        // Decode must not reach ROI #17b's o region, which starts at offset Q4_PF_MAX.
        if !self.pf() && need > Q4_PF_MAX {
            return None;
        }
        let base = b.xq.addr;
        Some(if shared {
            [base, 0, 0]
        } else {
            [base, base + stride as u64, base + 2 * stride as u64]
        })
    }

    /// gemm_mmq v4 (L1071 hoist): quantize the projection input norms into disjoint xq regions BEFORE
    /// the group opens. x_quant barriers on both sides of its dispatch, so per-GEMM calls inside the
    /// group serialize the whole fan-out (1,392 barriers for a 4096-token batch). Returns the region
    /// base per norm input; all-zero means "not hoisted" (CHERRY_MMQ off / inverted NO_XQ, on-the-fly
    /// quantization, split-K fallback shapes) and the GEMMs keep quantizing per dispatch. All layers
    /// share one norm input (!full) -> one region. Falls back to no-hoist if the regions do not fit
    /// the xq scratch. Gating mirrors mmv_l's forwarding condition (t.k() = D is always % 64).
    pub fn x_quant_pf(&self, rec: &mut Rec, nrm: [u64; 3], _full: bool, fused: Option<[u64; 3]>) -> Result<[u64; 3]> {
        if !(self.pf() || self.n >= 2 && pf_fam("dense")) || self.emu || !mmq_active() || !mmq_xq() {
            return Ok([0u64; 3]);
        }
        let regions = if let Some(regions) = fused {
            // rmsnorm emitted these bytes; expand shared [base, 0, 0] to [base; 3] for all three readers.
            if regions[1] == 0 { [regions[0]; 3] } else { regions }
        } else {
            let shared = nrm[1] == nrm[0] && nrm[2] == nrm[0];
            let stride = self.n * (D / 32) * 40; // one region: n rows x K/32 blocks x 40 bytes
            if (if shared { stride } else { 3 * stride }) > self.c.bufs.xq.bytes {
                return Ok([0u64; 3]);
            }
            let base = self.c.bufs.xq.addr;
            self.x_quant(rec, nrm[0], base, D, D, 0, 1, "x_quant")?;
            if shared {
                [base; 3]
            } else {
                self.x_quant(rec, nrm[1], base + stride as u64, D, D, 0, 1, "x_quant")?;
                self.x_quant(rec, nrm[2], base + 2 * stride as u64, D, D, 0, 1, "x_quant")?;
                [base, base + stride as u64, base + 2 * stride as u64]
            }
        };
        // Wave D: one transpose per DISTINCT canonical region, outside the L1071 group. The
        // producer's implicit post-barrier is the single RAW epoch before the REGX GEMMs read it.
        // rt3 M3 invariant: this helper is called BEFORE group_begin_t("L1071"); the hoisted
        // gemm_inner branch only selects a region and adds no barrier. debug builds catch drift.
        debug_assert!(!rec.grouped, "REGX transposes must be emitted before the L1071 group opens");
        if self.regx_on() {
            let mut done = [0u64; 3];
            let mut ndone = 0usize;
            for &r in &regions {
                if r == 0 || done[..ndone].contains(&r) { continue; }
                let dst = self.regx_region(r)?;
                self.xq2_transpose(rec, r, dst, D, "xq2_transpose")?;
                done[ndone] = r;
                ndone += 1;
            }
        }
        Ok(regions)
    }


    /// L-037 (mmv7_q8_dot4 / mmv7_q5_q6_dot4): the SAME hoist as x_quant_pf, for the DECODE/verify
    /// batch (n in 1..=8)
    /// where the projections run as GEMVs. Quantize each distinct norm input of the L1071 group ONCE
    /// before the group opens - q / rel / gate / sink share nrm[0], k / kdyn share nrm[1], v / vdyn
    /// share nrm[2], and !full layers share ONE norm across all three - instead of once per dot4
    /// visit (3 quantizations -> 1 shared, or 1 when the norms are shared). The SAME region serves
    /// Q8_0, Q5_K and Q6_K dot4 visits of that norm input (identical x_quant layout).
    /// Barrier-bracketed
    /// dispatches OUTSIDE the group (x_quant semantics); inside, the dot4 GEMVs only read their
    /// region. Returns the region per norm input; all-zero = not hoisted (toggle off, wrong batch,
    /// regions would exceed the xq scratch) and eligible GEMVs stay on the tuned path. Mutually
    /// exclusive with x_quant_pf (prefill forwards to gemm before any dot4 gate).
    pub fn q4_pf(&self, rec: &mut Rec, nrm: [u64; 3], fused: Option<[u64; 3]>) -> Result<[u64; 3]> {
        if !((mmv7_q8_dot4() || mmv7_q56_dot4() || mmv7_q4_dot4()) && !self.pf() && !self.emu && !pf_fam("dense")
            && (1..=8).contains(&self.n))
        {
            return Ok([0u64; 3]);
        }
        if let Some(regions) = fused {
            // rmsnorm emitted these bytes; expand shared [base, 0, 0] to [base; 3] for all three readers.
            return Ok(if regions[1] == 0 { [regions[0]; 3] } else { regions });
        }
        let shared = nrm[1] == nrm[0] && nrm[2] == nrm[0];
        let stride = self.n * (D / 32) * 40; // one region: n rows x K/32 blocks x 40 bytes
        if (if shared { stride } else { 3 * stride }) > self.c.bufs.xq.bytes {
            return Ok([0u64; 3]);
        }
        let base = self.c.bufs.xq.addr;
        self.x_quant(rec, nrm[0], base, D, D, 0, 1, "x_quant")?;
        if shared {
            return Ok([base; 3]);
        }
        self.x_quant(rec, nrm[1], base + stride as u64, D, D, 0, 1, "x_quant")?;
        self.x_quant(rec, nrm[2], base + 2 * stride as u64, D, D, 0, 1, "x_quant")?;
        Ok([base, base + stride as u64, base + 2 * stride as u64])
    }

    /// Prefill GEMM (dense): y[n][M] = x[n][K] W^T. Tensors with few rows (loop controls, router) would leave most
    /// of the GPU idle on 128-row tiles: they split K over grid z into partial sums (gsplit), then ksum adds them. The
    /// split depends on the tensor shape only, so a row's result does not depend on the batch (G3).
    pub fn gemm(&self, rec: &mut Rec, t: &Tensor, x: u64, y: u64, label: &'static str) -> Result<()> {
        self.gemm_inner(rec, t, x, None, y, label)
    }

    /// Dense prefill GEMM over activations x_quant_pf already quantized into `xq` (n rows x K/32
    /// blocks of 40 bytes): skips the per-dispatch x_quant, so the L1071 group stays barrier-free.
    pub fn gemm_prexq(&self, rec: &mut Rec, t: &Tensor, x: u64, xq: u64, y: u64, label: &'static str) -> Result<()> {
        self.gemm_inner(rec, t, x, Some(xq), y, label)
    }

    fn gemm_inner(&self, rec: &mut Rec, t: &Tensor, x: u64, xq_pre: Option<u64>, y: u64, label: &'static str) -> Result<()> {
        let ks = if self.pf() && self.spec != 2 && !self.emu
            && t.rows() == 64 && t.k() == 2 * D && t.fmt == 0 && t.row_bytes == t.k() * 4
        {
            split_k_cap(t.rows(), t.k(), pf_ctrl_kscap())
        } else {
            split_k(t.rows(), t.k())
        };
        ensure!(ks == 1 || ks * NMAX * t.rows() * 4 <= self.c.bufs.gsplit.bytes, "split-K buffer too small");
        // Q5_K is deliberately absent from mmq_fmt(): v4 gemm_mmq has no Q5_K arm. Canonical XQ
        // fmt 4 routes to the v5 dot4 arm by default; CHERRY_MMQ_Q5K=0 restores the gemm2 path.
        let q5k = t.fmt == 4 && t.soa.is_none() && mmq_active() && mmq_v5() && mmq_xq() && mmq_q5k();
        let mmq = mmq_on(t.fmt) || q5k;
        let xq = mmq && mmq_xq();
        let v5 = mmq && mmq_v5();
        // Wave D: the only REGX recipe is canonical dense Q8_0 on the v5 TK=64/RN=8 tile, wave32.
        // Every other shape (MoE, spec=2, decode, TK32/RN4 opt-outs) keeps the LDS X path and 100-B push.
        let regx = self.regx_on() && t.fmt == 2 && t.soa.is_none() && mmq && v5 && xq
            && ks >= 1 && t.k() % 64 == 0 && !dense_tk32() && !dense_rn4();
        let ko: u32 = std::env::var("AUX_GEMM_KO").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let xaddr = if !xq {
            x
        } else if let Some(a) = xq_pre {
            a // v4: x_quant_pf hoisted this x's rows out of the group (or gemm_moe's own region)
        } else {
            // re-quantizing per GEMM (~0.03 ms) keeps the recording alias-free
            self.x_quant(rec, x, self.c.bufs.xq.addr, t.k(), t.k(), self.n as u32, 1, "x_quant")?;
            self.c.bufs.xq.addr
        };
        let xq2 = if !regx {
            0
        } else if t.k() == 3072 {
            // o has its own K=3072 plane. Its canonical xq lives at `xaddr` (hoisted xq_pre when the
            // caller pre-quantized, else b.xq.addr just written by x_quant above); transpose it into
            // plane 3 here, mirroring the in-group branch for D-wide tensors, otherwise the GEMM
            // reads the boot-zeroed plane (root cause of the full-forward KL).
            let dst = self.c.bufs.xq2.at(3 * XQ2_D_PLANE);
            self.xq2_transpose(rec, xaddr, dst, t.k(), "xq2_transpose")?;
            rec.barrier(self.g());
            dst
        } else if let Some(a) = xq_pre {
            // rt3 M3: x_quant_pf already emitted the producer for this region before
            // group_begin_t("L1071"), and Rec::dispatch's outside-group post barrier orders it
            // ahead of every reader. No second barrier here; only the region selection is needed.
            self.regx_region(a)?
        } else {
            // In-group input (including prefill o): canonical xq was just written at b.xq.addr.
            let dst = self.c.bufs.xq2.addr;
            self.xq2_transpose(rec, self.c.bufs.xq.addr, dst, t.k(), "xq2_transpose")?;
            // x_quant's post-barrier covers the canonical write; this one covers producer -> GEMM
            // while the L1071 group suppresses implicit per-dispatch barriers.
            rec.barrier(self.g());
            dst
        };
        if regx { ensure_xq2(xq2)?; }
        let rn: u32 = if dense_rn4() { 4 } else { 8 };
        let tn: u32 = rn * 16;   // TY = 256 / TX = 16: RN=8 -> TN=128, RN=4 -> TN=64
        let p = if v5 {
            // v5 + v6: RM = 4 -> TM = 64 x TN = rn*16; spec appends RM (constant_id 10).
            // v6 TK = 64 two-block staging when K and the split-K slice are both multiples of 64;
            // CHERRY_DENSE_TK32=1 forces 32 only when K and the slice are divisible by 32.
            let want32 = dense_tk32();
            let div32 = t.k() % 32 == 0 && (t.k() / ks) % 32 == 0;
            if want32 && !div32 {
                static WARNED: std::sync::Once = std::sync::Once::new();
                WARNED.call_once(|| eprintln!(
                    "CHERRY_DENSE_TK32=1: K {} / split {} not divisible by 32; keeping auto TK", t.k(), ks));
            }
            let tk: u32 = if want32 && div32 { 32 }
                          else if t.k() % 64 == 0 && (t.k() / ks) % 64 == 0 { 64 } else { 32 };
            self.mmq_pipe("gemm_mmq_v5", &[t.fmt, 0, 16, rn, tk, ks as u32, wskip(), 0, ko, xq as u32, 4, 0, regx as u32])?
        } else if mmq {
            // v3: RN = 8 (TM=128 x TN=128, the gemm2 tile); spec: [fmt, moe, tx, rn, tk, ks, wskip, raw, ko, xq]
            self.mmq_pipe("gemm_mmq", &[t.fmt, 0, 16, 8, 32, ks as u32, wskip(), 0, ko, xq as u32])?
        } else {
            // Wave 9 lever 3: RM = 4 (TM = 64) for the 64-row F32 controls (ctrl_down [64 x 4608]): the RM8
            // tile wasted the upper 64 rows of every 128-row tile. Bit-exact (RM only remaps row -> thread;
            // K/split-K/ksum order unchanged). gx = rows.div_ceil(128) == rows.div_ceil(64) == 1 for rows <= 64.
            let rm = if t.rows() <= 64 { 4 } else { 8 };
            self.g().pipe("gemm2", &[t.fmt, 0, 16, 8, 16, ks as u32, 0, 0, rm, wskip(), gemm2_f16(), gemm2_swizzle(false)])?
        };
        let mut push = Push::new()
            .p(t.addr)
            .p(xaddr)
            .p(if ks > 1 { self.c.bufs.gsplit.addr } else { y })
            .p(self.tick)
            .p(self.c.bufs.plist.addr)
            .p(self.c.bufs.pitems.addr)
            .p(self.c.bufs.ones.addr)
            .p(self.c.bufs.tabs.addr)
            .u(t.row_bytes as u32)
            .u(t.k() as u32)
            .u(t.rows() as u32)
            .u(0)
            .u(t.k() as u32)
            .u(t.rows() as u32)
            .u((self.n * t.rows()) as u32)
            .u(1)
            .u(0);
        if regx {
            // 8 u64 (64) + 9 u32 (100) + soa_a/b/c (112) + xq2 (120).
            push = push.soa(t.soa).p(xq2);
            assert_eq!(push.0.len(), 120, "REGX push layout (xq2 after soa_c)");
        } else if !mmq {
            // gemm2's push block is 112 B on the shader side (8 u64 + 12 u32); Rust sends 100 B and
            // the driver zero-pads the three trailing `soa_*` words. Pin the build order here.
            assert_eq!(push.0.len(), 100, "gemm2 push layout (112 B shader block, 3 trailing soa_* zero-padded)");
        }
        rec.tag = Some(label);
        let (gx, gy) = if mmq {
            (t.rows().div_ceil(if v5 { 64 } else { 128 }), self.n.div_ceil(if v5 { tn as usize } else { 128 }))
        } else {
            let s = gemm2_swizzle(false) as usize;
            (
                if s > 1 { t.rows().div_ceil(128 * s) * s } else { t.rows().div_ceil(128) },
                if s > 1 { self.n.div_ceil(128 * s) * s } else { self.n.div_ceil(128) },
            )
        };
        rec.dispatch(self.g(), &p, &push, (gx as u32, gy as u32, ks as u32));
        if ks > 1 {
            // explicit barriers: inside a group of independent dispatches the partial sums must still land before
            // ksum, and gsplit is reused by the next split GEMM
            rec.barrier(self.g());
            let pk = self.g().pipe("ksum", &[])?;
            let total = self.n * t.rows();
            let push = Push::new().p(self.c.bufs.gsplit.addr).p(y).u(total as u32).u(ks as u32);
            rec.dispatch(self.g(), &pk, &push, (total.div_ceil(256) as u32, 1, 1));
            rec.barrier(self.g());
        }
        rec.tag = None;
        Ok(())
    }

    /// L-073 Target 1: the shipped ctrl_down GEMM's inputs are replaced by raw cur / msg rows and
    /// the inv_rms table written into `inv_rms` (c.cg's first n*2 floats). Everything else - the
    /// FMT=0 / MOE=0 / RM=4 / RN=8 / TK=16 / KS=16 spec, push size, grid, split-K and ksum -
    /// mirrors `gemm_inner` exactly; only the NORM specialization and the aliased pointers differ.
    pub fn gemm_ctrl_norm(&self, rec: &mut Rec, t: &Tensor, cur: u64, msg: u64, inv_rms: u64, y: u64, label: &'static str) -> Result<()> {
        ensure!(t.fmt == 0 && t.rows() == 64 && t.k() == 2 * D && t.row_bytes == t.k() * 4,
            "NORM_PROLOGUE: expects F32 [64 x 2D] ctrl_down (fmt {}, rows {}, k {})", t.fmt, t.rows(), t.k());
        let ks = split_k_cap(t.rows(), t.k(), pf_ctrl_kscap());
        ensure!(ks == 1 || ks * NMAX * t.rows() * 4 <= self.c.bufs.gsplit.bytes, "split-K buffer too small");
        let p = self.g().pipe("gemm2", &[0, 0, 16, 8, 16, ks as u32, 0, 0, 4, wskip(), 0, gemm2_swizzle(false), 0, 1])?;
        let dst = if ks > 1 { self.c.bufs.gsplit.addr } else { y };
        // Shader block: w, x=cur, y, tick, list=msg, items=inv_rms, scale, tabs; dense F32
        // ignores scale/tabs. ldx = D is the raw cur/msg row stride; K stays 2D, n = 0 (tick).
        let push = Push::new()
            .p(t.addr)
            .p(cur)
            .p(dst)
            .p(self.tick)
            .p(msg)
            .p(inv_rms)
            .p(self.c.bufs.ones.addr)
            .p(self.c.bufs.tabs.addr)
            .u(t.row_bytes as u32)
            .u(t.k() as u32)
            .u(t.rows() as u32)
            .u(0)
            .u(D as u32)
            .u(t.rows() as u32)
            .u((self.n * t.rows()) as u32)
            .u(1)
            .u(0);
        assert_eq!(push.0.len(), 100, "gemm2 NORM push layout (112 B shader block, 3 trailing soa_* zero-padded)");
        let s = gemm2_swizzle(false) as usize;
        rec.tag = Some(label);
        rec.dispatch(self.g(), &p, &push, (
            (if s > 1 { t.rows().div_ceil(128 * s) * s } else { t.rows().div_ceil(128) }) as u32,
            (if s > 1 { self.n.div_ceil(128 * s) * s } else { self.n.div_ceil(128) }) as u32,
            ks as u32,
        ));
        if ks > 1 {
            rec.barrier(self.g());
            let pk = self.g().pipe("ksum", &[])?;
            let total = self.n * t.rows();
            let push = Push::new().p(self.c.bufs.gsplit.addr).p(y).u(total as u32).u(ks as u32);
            rec.dispatch(self.g(), &pk, &push, (total.div_ceil(256) as u32, 1, 1));
            rec.barrier(self.g());
        }
        rec.tag = None;
        Ok(())
    }
    /// Route for batched decode: both item lists split at `cap` rows, `row_tiles` row blocks of mmv7 (32 rows).
    pub fn moe_route_dec(&self, rec: &mut Rec, row_tiles: u32, cap: u32) -> Result<()> {
        let b = &self.c.bufs;
        let p = self.g().pipe("moe_route", &[])?;
        let push = Push::new()
            .p(b.ids.addr)
            .p(b.plist.addr)
            .p(b.pitems.addr)
            .p(self.tick)
            .p(b.pitems2.addr)
            .u(self.hp.top_k as u32)
            .u(self.hp.n_exp as u32)
            .u(row_tiles)
            .u(cap)
            .u(cap)
            .u(row_tiles);
        rec.dispatch(self.g(), &p, &push, (1, 1, 1));
        Ok(())
    }

    /// Batched-decode expert mat-vec (mmv7 MOE): over moe_route_dec's items (`second` = the second list), each
    /// expert's row block decoded once for all its routed rows.
    pub fn mmv7_moe(&self, rec: &mut Rec, t: &Tensor, scale: Option<&Tensor>, x: u64, xdiv: u32, y: u64, second: bool) -> Result<()> {
        let b = &self.c.bufs;
        let items = if second { &b.pitems2 } else { &b.pitems };
        // L-019b grid sweep (waves 1/2/4/8, n = 2/4/8): waves = 4 is the peak grid, keep hardcoded
        let p = self.g().pipe("mmv7", &[t.fmt, MOE7_ROWS, (t.k() / 32) as u32, 4, 256, 1])?;
        let push = Push::new()
            .p(t.addr)
            .p(x)
            .p(y)
            .p(self.tick)
            .p(b.ids.addr)
            .p(scale.map_or(b.ones.addr, |s| s.addr))
            .u(t.row_bytes as u32)
            .u(t.k() as u32)
            .u(t.rows() as u32)
            .u(0)
            .u(t.k() as u32)
            .u(t.rows() as u32)
            .u(xdiv)
            .u(t.expert_bytes as u32)
            .u(0)
            .u(0)
            .f(1.0)
            .u(0)
            .p(b.tabs.addr)
            .p(b.plist.addr)
            .p(items.addr);
        rec.tag = Some(if xdiv == 1 { "moe_down" } else { "moe_gate_up" });
        rec.dispatch_indirect(self.g(), &p, &push, &items.sub(4, 12));
        rec.tag = None;
        Ok(())
    }

    /// Split the routed pairs into per-expert items for the prefill GEMMs. `gu_row_tiles` /
    /// `dn_row_tiles` are ceil(M / item-tile-height) - they MUST use the tile height gemm_moe
    /// actually dispatches with (`moe_gu_rows` / `moe_dn_rows`: 64 rows on the v5 RM = 4 tiles,
    /// 128 or 256 elsewhere).
    pub fn moe_route(&self, rec: &mut Rec, gu_row_tiles: u32, dn_row_tiles: u32) -> Result<()> {
        let b = &self.c.bufs;
        let p = self.g().pipe("moe_route", &[])?;
        let push = Push::new()
            .p(b.ids.addr)
            .p(b.plist.addr)
            .p(b.pitems.addr)
            .p(self.tick)
            .p(b.pitems2.addr)
            .u(self.hp.top_k as u32)
            .u(self.hp.n_exp as u32)
            .u(gu_row_tiles)
            .u(moe_gu().0)
            .u(moe_dn().0)
            .u(dn_row_tiles);
        rec.dispatch(self.g(), &p, &push, (1, 1, 1));
        Ok(())
    }

    /// Prefill grouped GEMM over the routed pairs (after moe_route): x row = pair / xdiv, y row = pair.
    /// `xq_pre` = 1 means the XQ = 1 blocks of `x` were already produced byte-identically this visit by
    /// `situ_q8.comp` (prefill MoE down) or by the ROI #19 fused GEMM: skip the internal `x_quant` dispatch.
    /// `xq_src` is the XQ tile address: `b.xq` for gate_up / plain down, `b.act` for the fused down.
    /// `arms` is the recorded replay key: the Batch 3B tile predicates need the SAME bits moe_route used.
    pub fn gemm_moe(&self, rec: &mut Rec, t: &Tensor, scale: Option<&Tensor>, x: u64, xdiv: u32, y: u64, xq_pre: bool, xq_src: u64, arms: u32, spec: u8) -> Result<()> {
        let b = &self.c.bufs;
        // item tiles of 8 tx weight rows x tn tokens (moe_route's row tiles must match)
        let (tn, items, (tx, mut tk)) = if xdiv == 1 { (moe_dn().0, &b.pitems2, (moe_dn().1, moe_dn().2)) } else { (moe_gu().0, &b.pitems, (moe_gu().1, moe_gu().2)) };
        // IQ2 / IQ3 (gate_up): raw superblocks staged in shared memory, decoded from there. A SoA tensor has
        // ONLY plane-aware decode paths, all of them in the raw staging: force RAW = 1 and ignore the
        // AUX_NO_RAW / AUX_GU_RM debug knobs (they would select canonical decoders that misread the planes).
        let soa = t.soa;
        let bsoa = soa.is_some_and(|s| s.c == SOA_BLOCK);
        // BSOA bytes have no row-major / canonical reader here; the fused prefill dispatch is the only one.
        ensure!(!bsoa, "BSOA gate_up must dispatch gemm_mmq_gu_q8 (set CHERRY_GU_FUSE_Q8=1)");
        let raw = if bsoa { false } else { soa.is_some() || ((6..=9).contains(&t.fmt) && std::env::var("AUX_NO_RAW").is_err()) };
        // IQ2 uses the shipped 256-K record with TK = 32; AUX_GU_TK is not a legal knob for it.
        if raw && !matches!(t.fmt, 6 | 7 | 8) {
            tk = std::env::var("AUX_GU_TK").ok().and_then(|v| v.parse().ok()).unwrap_or(tk);
        }
        let ko: u32 = if raw { std::env::var("AUX_GEMM_KO").ok().and_then(|v| v.parse().ok()).unwrap_or(0) } else { 0 };
        // gate_up items of 32 tokens: 16 rows x 4 tokens per thread (same FMA per shared read as 8 x 8)
        let rm: u32 = if tn == 32 && xdiv != 1 && soa.is_none() {
            std::env::var("AUX_GU_RM").ok().and_then(|v| v.parse().ok()).unwrap_or(8)
        } else {
            8
        };
        let raw = raw && rm == 8;
        // Batch 3B: fmt 6/7/8 gate_up and fmt 10 down ride the dot4 tile only when their strict arm
        // is recorded; `mmq_fmt()` deliberately stays unchanged (no ROI #19 / situ_q8 interaction).
        let iq2_mmq = xdiv != 1 && matches!(t.fmt, 6 | 7 | 8) && arms & ARM_MMQ_IQ2 != 0;
        let iq4_mmq = xdiv == 1 && t.fmt == 10 && arms & ARM_MMQ_IQ4NL != 0;
        let mmq = (mmq_on(t.fmt) || iq2_mmq || iq4_mmq) && (tn == 64 || tn == 128) && tx == 16;
        let xq = mmq && mmq_xq();
        assert!(!xq_pre || xq, "gemm_moe: xq_pre requires the mmq XQ = 1 tile (fmt {} xdiv {xdiv})", t.fmt);
        // v6: IQ3_XXS (fmt 9) stays on gemm_mmq v4+LUT - the 256-entry sign-mask LUT tile runs 128 VGPRs
        // vs v5's 160 and beats it by +14 % on the 6900 XT (964 ms vs 1134 ms); NVFP4 (fmt 11) takes the
        // v5 packed-FP4 LO/HI tables (TK = 32, RM = 8, RN = tn / 16). Wave 7 revisits IQ3 gate_up on the
        // A256 tile (RM = 4 -> TM = 64, RN = 4, TK = 64, RAW = 0): 80 VGPRs, bit-exact, +14.8 %.
        let a256 = xdiv != 1 && mmq && moe_gu_a256(t);
        // TN128 revisits v5 on IQ3 gate_up too: the v5-only tile is RM = 8 (160 VGPRs), and the
        // TN128 tile halves RM to 4 -> 64 x 128, 128 VGPRs / 8 subgroups per SIMD (wave 7 reasoning)
        // IQ2 has no v5 plane-aware reader: the v4+LUT RAW=1 tile is the only Batch 3B gate_up path.
        let v5 = mmq && mmq_v5() && !matches!(t.fmt, 6 | 7 | 8) && (t.fmt != 9 || a256 || tn == 128);
        // MoE-down opt (bit 26): only fmt 10/11 down on the v5 RM=8 tile, prefill && spec != 2,
        // and only when the whole K span is 64-aligned. Every other shape keeps TK = 32.
        let kspan_dn = t.k();   // every v5 spec below pushes KS = 1
        let dn_tk64 = xdiv == 1 && (t.fmt == 10 || t.fmt == 11) && v5
            && spec_prefill(spec) && arms & ARM_PF_MOE_DOWN_OPT != 0
            && t.k() % 64 == 0 && kspan_dn % 64 == 0;
        let tk_dn = if dn_tk64 { 64 } else { 32 };
        let mmq_raw = ((t.fmt == 9 || matches!(t.fmt, 6 | 7 | 8))
            && (soa.is_some() || std::env::var("AUX_NO_RAW").is_err())) as u32;
        // a SoA tensor is either decoded from the plane-aware LDS staging (RAW = 1) or, on the A256 tile, from the
        // plane-aware global reads; every other combination would read canonical offsets into plane bytes
        ensure!(soa.is_none() || raw || a256, "gemm_moe: SoA fmt {} has no plane-aware tile (raw {raw}, a256 {a256})", t.fmt);
        if xq && !xq_pre {
            // x rows = pairs / xdiv: down reads act (n * top_k rows), gate_up the normalized input (n rows)
            let rows = (self.n * self.hp.top_k / xdiv as usize) as u32;
            self.x_quant(rec, x, b.xq.addr, t.k(), t.k(), rows, if xdiv == 1 { self.hp.top_k as u32 } else { 1 }, "x_quant")?;
        }
        let p = if v5 {
            if a256 {
                // A256: RM = 4 -> TM = 64 (moe_route's 64-row gate_up tiles), RN = 4, TK = 64, RAW = 0
                self.mmq_pipe("gemm_mmq_v5", &[9, 1, 16, 4, 64, 1, wskip(), 0, ko, xq as u32, 4, t.soa_flag(), 0])?
            } else if tn == 128 {
                // TN128 (NMAX 2048 wave): RM = 4 -> TM = 64, RN = 8 -> TN = 128; 128 VGPRs /
                // 8 subgroups per SIMD; moe_route splits both lists into 128-token items over
                // 64-row tiles (moe_gu_rows / moe_dn_rows)
                self.mmq_pipe("gemm_mmq_v5", &[t.fmt, 1, 16, tn / 16, 32, 1, wskip(), mmq_raw, ko, xq as u32, 4, t.soa_flag(), 0])?
            } else {
                // v5 MoE: RM = 8 -> TM = 128 (moe_route's 128-row item tiles), RN = tn / 16; spec appends RM
                self.mmq_pipe("gemm_mmq_v5", &[t.fmt, 1, 16, tn / 16, tk_dn, 1, wskip(), mmq_raw, ko, xq as u32, 8, t.soa_flag(), 0])?
            }
        } else if mmq {
            // v3: no IQ3 gate_up alternative here (the 128-K RAW128 attempt was refuted on hardware);
            // keep the shipped 11-word spec and 256-K record layout for every caller.
            self.mmq_pipe("gemm_mmq", &[t.fmt, 1, 16, tn / 16, 32, 1, wskip(), mmq_raw, ko, xq as u32, t.soa_flag()])?
        } else {
            self.g().pipe("gemm2", &[t.fmt, 1, tx, tn * tx / 256, tk, 1, raw as u32, ko, rm, wskip(), gemm2_f16(), gemm2_swizzle(true), t.soa_flag()])?
        };
        let push = Push::new()
            .p(t.addr)
            .p(if xq { xq_src } else { x })
            .p(y)
            .p(self.tick)
            .p(b.plist.addr)
            .p(items.addr)
            .p(scale.map_or(b.ones.addr, |s| s.addr))
            .p(b.tabs.addr)
            .u(t.row_bytes as u32)
            .u(t.k() as u32)
            .u(t.rows() as u32)
            .u(0)
            .u(t.k() as u32)
            .u(t.rows() as u32)
            .u(t.expert_bytes as u32)
            .u(xdiv)
            .u(0)
            .soa(soa);
        rec.tag = Some(if xdiv == 1 { "gemm_down" } else { "gemm_gate_up" });
        rec.dispatch_indirect(self.g(), &p, &push, &items.sub(4, 12));
        rec.tag = None;
        Ok(())
    }

    /// Expert mat-vec over (row, expert) pairs: x row = pair / xdiv.
    /// `dedup_sorted`: router_dedup already wrote the sorted pair table into ids[64..] this visit (§2),
    /// so the direct dispatch reads it instead of grid.z without any moe_pair_order pass. Bit-exact
    /// (L-025: same destinations and dot products, only the grid.z -> pair mapping).
    pub fn mmv_moe(&self, rec: &mut Rec, t: &Tensor, scale: Option<&Tensor>, x: u64, xdiv: u32, y: u64, dedup_sorted: bool) -> Result<()> {
        let m = t.rows();
        let kdim = t.k();
        let pairs = (self.n * self.hp.top_k) as u32;
        let ch = if !self.emu { self.choice(t, true, 1)? } else { 0 };
        // L-025: pairs (8 at decode, 32 at verify) multiply the grid; only the NVFP4 down shape is underfilled.
        let ch = if crate::tune::mmv6_family(ch) && !crate::tune::is_bsoa(t) { crate::tune::mmv6_min_wgs(t, ch, pairs, dense_wgs_min()) } else { ch };
        // a repacked tensor decodes only on mmv6 (plane layout); the fixed BSOA choice is 2004 (SGN 1),
        // so accept the whole mmv6 family here. A stale non-mmv6 choice would feed plane bytes to a
        // canonical reader; fail closed instead.
        ensure!(t.soa.is_none() || crate::tune::mmv6_family(ch), "mmv_moe: SoA tensor needs an mmv6 choice, got {ch}");
        let (p, grid) = self.mmv_pipe(t, true, 1, ch, pairs, pairs <= 64 && (moe_sorted() || dedup_sorted))?;
        let push = Push::new()
            .p(t.addr)
            .p(x)
            .p(y)
            .p(self.tick)
            .p(self.c.bufs.ids.addr)
            .p(scale.map_or(self.c.bufs.ones.addr, |s| s.addr))
            .u(t.row_bytes as u32)
            .u(kdim as u32)
            .u(m as u32)
            .u(pairs)
            .u(kdim as u32)
            .u(m as u32)
            .u(xdiv)
            .u(t.expert_bytes as u32)
            .u(0)
            .u(0)
            .f(1.0)
            .u(self.hp.top_k as u32)
            .p(self.c.bufs.tabs.addr)
            .soa(t.soa);
        rec.tag = Some(if xdiv == 1 { "moe_down" } else { "moe_gate_up" });
        rec.dispatch(self.g(), &p, &push, grid);
        rec.tag = None;
        Ok(())
    }

    /// Fused ungrouped MoE gate_up: mmv6's wave64 lane halves decode paired gate/up rows and finish SiTU into
    /// `y` (= b.act), removing the separate situ dispatch and the gu round trip. Returns false without dispatching
    /// when the tuned choice is not mmv6 (caller then runs mmv_moe + situ). Down / grouped / prefill paths never call this.
    /// `dedup_sorted`: as in `mmv_moe` - the sorted ids[64..] table shipped by router_dedup (§2); the tuned
    /// choice is untouched, `sorted` only adds the SORTED specialization constant.
    pub fn mmv_moe_situ(&self, rec: &mut Rec, t: &Tensor, scale: Option<&Tensor>, x: u64, xdiv: u32, y: u64, beta: f32, lb: f32, dedup_sorted: bool) -> Result<bool> {
        // a SoA tensor has no canonical-bytes fallback: refuse to boot the dispatch instead of running mmv_moe
        let soa = t.soa;
        if soa.is_some() {
            ensure!(self.g().wave64 && crate::gpu::mmv6_fmt(t.fmt), "mmv_moe_situ: SoA fmt {} needs mmv6 wave64", t.fmt);
        }
        if !self.g().wave64 || !crate::gpu::mmv6_fmt(t.fmt) {
            return Ok(false);
        }
        let pairs = (self.n * self.hp.top_k) as u32;
        // the "-situ" tune key: tuned with SITU = 1 dispatches, mmv6 candidates only (a non-mmv6 choice = fallback)
        let ch = self.choice_s(t, true, 1, true, "")?;
        // Tile64 BSOA's fixed RPW=32/W4 grid is below dense_wgs_min at n=1. Both the L-025 min-wgs
        // rewrite and the old WAVES>=2 clamp must be skipped or they silently reintroduce underfill.
        let ch = if crate::tune::mmv6_family(ch) && !crate::tune::is_bsoa(t) { crate::tune::mmv6_min_wgs(t, ch, pairs, dense_wgs_min()) } else { ch };
        if !crate::tune::mmv6_family(ch) {
            ensure!(soa.is_none(), "mmv_moe_situ: SoA tensor fell back to choice {ch} (mmv6 only)");
            return Ok(false);
        }
        let sorted = pairs <= 64 && (moe_sorted() || dedup_sorted);
        let (spec, grid) = crate::tune::mmv6_choice_situ(t, ch, pairs, sorted);
        let p = self.g().pipe("mmv6", &spec)?;
        let ff = (t.rows() / 2) as u32;
        let push = Push::new()
            .p(t.addr)
            .p(x)
            .p(y)
            .p(self.tick)
            .p(self.c.bufs.ids.addr)
            .p(scale.map_or(self.c.bufs.ones.addr, |s| s.addr))
            .u(t.row_bytes as u32)
            .u(t.k() as u32)
            .u(ff)             // M: gate rows per expert (up row = row + p.M)
            .u(pairs)
            .u(t.k() as u32)
            .u(ff)             // ldy: act row stride
            .u(xdiv)
            .u(t.expert_bytes as u32)
            .u(0)
            .u(0)
            .f(1.0)
            .u(self.hp.top_k as u32)
            .p(self.c.bufs.tabs.addr)
            .soa(soa)
            .f(beta)
            .f(lb);
        rec.tag = Some("moe_gate_up_situ");
        rec.dispatch(self.g(), &p, &push, grid);
        rec.tag = None;
        Ok(true)
    }

    /// P5 §5.3 down projection over router_dedup's worklist: one workgroup per (row tile, unique-expert item),
    /// the expert's bytes decoded once per lane/group, every pair keeping its own accumulator and writing its
    /// row at its original index (bit-identical to the mmv6 dispatch of `mmv_moe`). Item records live in
    /// `dedup_items`. Promoted 2026-11-30 to the DIRECT fixed grid (gx_dn, 64, 1) - items <= pairs <= 64,
    /// the in-shader `it >= items[0]` guard retires the surplus WGs - and to UNR = 1 + WAVES 8 (cold-bench
    /// parity-or-better vs the old indirect UNR=0/W2 arm in every arm, 1.01x at n=8; bit-identical). The
    /// `dedup_items_dn` header words are still written by router_dedup (selftest checks them; legacy).
    /// Wave 9 (2026-11-30): WAVES reverted 8 -> 2 (`DEDUP_WAVES_DN`) - cold-DRAM 1 GiB pools put W2 at
    /// 401 GB/s (79.1 % of 507) vs 342 for W8 at n=8: 72 row tiles per item instead of 18, -1.202
    /// ms/verify, bit-identical; neutral at n=4. UNR = 1 and the direct grid stay.
    pub fn mmv6_dedup_down(&self, rec: &mut Rec, t: &Tensor, scale: Option<&Tensor>, x: u64, y: u64) -> Result<()> {
        let b = &self.c.bufs;
        let rpw = gpu::mmv6_rpw(t.fmt, t.k());
        let gx = t.rows().div_ceil(rpw * DEDUP_WAVES_DN as usize) as u32;
        let spec = [t.fmt, (t.k() / 32) as u32, 1, DEDUP_WAVES_DN, 64 * DEDUP_WAVES_DN, rpw as u32, 0, dedup_maxr(), DEDUP_UNR, t.soa_flag()];
        let p = self.g().pipe("mmv6_moe_dedup", &spec)?;
        let push = Push::new()
            .p(t.addr)
            .p(x)
            .p(y)
            .p(self.tick)
            .p(b.ids.addr)
            .p(scale.map_or(b.ones.addr, |s| s.addr))
            .u(t.row_bytes as u32)
            .u(t.k() as u32)
            .u(t.rows() as u32)
            .u((self.n * self.hp.top_k) as u32)
            .u(t.k() as u32)
            .u(t.rows() as u32)
            .u(1)
            .u(t.expert_bytes as u32)
            .u(0)
            .u(0)
            .f(1.0)
            .u(self.hp.top_k as u32)
            .p(b.tabs.addr)
            .f(self.hp.situ_beta)
            .f(self.hp.situ_lb)
            .p(b.dedup_items.addr)
            .p(b.dedup_list.addr)
            .soa(t.soa);
        assert_eq!(push.0.len(), 140, "mmv6_moe_dedup push layout");
        rec.tag = Some("moe_down_dedup");
        rec.dispatch(self.g(), &p, &push, (gx, DEDUP_GRID_ITEMS, 1));
        rec.tag = None;
        Ok(())
    }

    /// P5 §5.3 gate_up with the fused SiTU epilogue over router_dedup's worklist (SITU = 1: a wave64 covers
    /// RPW/2 gate/up row pairs; x row = pair / top_k, y = b.act rows of ff, like `mmv_moe_situ`). Promoted
    /// 2026-11-30 to the DIRECT fixed grid (gx_gu, 64, 1) + UNR = 1 + WAVES 8 (PAIR_N epilogue; cold bench
    /// 1.02-1.03x vs the sorted-direct mmv6 3408 at gate_up n=4, parity at n=8; bit-identical). Still
    /// opt-in A/B (`CHERRY_MOE_DEDUP_GU=1`): the sorted-direct path (§2) stays the production default.
    pub fn mmv6_dedup_gate_up(&self, rec: &mut Rec, t: &Tensor, scale: Option<&Tensor>, x: u64, y: u64, beta: f32, lb: f32) -> Result<()> {
        // Fail-closed second line: the boot assert is primary, but a stale config must never feed BSOA
        // bytes to the row-major dedup gate_up reader.
        ensure!(!t.soa.is_some_and(|s| s.c == SOA_BLOCK),
            "mmv6_dedup_gate_up: BSOA is unsupported (unset CHERRY_MOE_DEDUP_GU)");
        let b = &self.c.bufs;
        let ff = t.rows() / 2;
        let rpw = gpu::mmv6_rpw(t.fmt, t.k());
        let gx = ff.div_ceil(rpw / 2 * DEDUP_WAVES_GU as usize) as u32;
        let spec = [t.fmt, (t.k() / 32) as u32, 1, DEDUP_WAVES_GU, 64 * DEDUP_WAVES_GU, rpw as u32, 1, dedup_maxr(), DEDUP_UNR, t.soa_flag()];
        let p = self.g().pipe("mmv6_moe_dedup", &spec)?;
        let push = Push::new()
            .p(t.addr)
            .p(x)
            .p(y)
            .p(self.tick)
            .p(b.ids.addr)
            .p(scale.map_or(b.ones.addr, |s| s.addr))
            .u(t.row_bytes as u32)
            .u(t.k() as u32)
            .u(ff as u32)
            .u((self.n * self.hp.top_k) as u32)
            .u(t.k() as u32)
            .u(ff as u32)
            .u(self.hp.top_k as u32)
            .u(t.expert_bytes as u32)
            .u(0)
            .u(0)
            .f(1.0)
            .u(self.hp.top_k as u32)
            .p(b.tabs.addr)
            .f(beta)
            .f(lb)
            .p(b.dedup_items.addr)
            .p(b.dedup_list.addr)
            .soa(t.soa);
        assert_eq!(push.0.len(), 140, "mmv6_moe_dedup push layout");
        rec.tag = Some("moe_gate_up_dedup");
        rec.dispatch(self.g(), &p, &push, (gx, DEDUP_GRID_ITEMS, 1));
        rec.tag = None;
        Ok(())
    }

    pub fn rmsnorm(&self, rec: &mut Rec, x: u64, y: u64, w: Option<&Tensor>, d: usize) -> Result<()> {
        self.rmsnorm_n(rec, &[(x, y, w.map_or(self.c.bufs.ones.addr, |t| t.addr))], d, None)
    }

    /// Up to 3 independent (x, y, w) row-norms in one dispatch (L-005, `rmsnorm.comp` grid.y = triples).
    /// ROI #12: `xq` adds the optional Q8_1 epilogue addresses per triple; zeros keep the old path bit-for-bit.
    pub fn rmsnorm_n(&self, rec: &mut Rec, rows: &[(u64, u64, u64)], d: usize, xq: Option<[u64; 3]>) -> Result<()> {
        ensure!(!rows.is_empty() && rows.len() <= 3, "rmsnorm_n: 1..=3 rows");
        let p = self.g().pipe("rmsnorm", &[])?;
        let g3 = |i: usize| rows.get(i).copied().unwrap_or(rows[0]);
        let (x0, y0, w0) = g3(0);
        let (x1, y1, w1) = g3(1);
        let (x2, y2, w2) = g3(2);
        let xq = xq.unwrap_or([0u64; 3]);
        let push = Push::new().p(x0).p(y0).p(w0).p(self.tick).p(x1).p(y1).p(w1).p(x2).p(y2).p(w2).u(0).u(d as u32).u(d as u32).u(d as u32).u(rows.len() as u32).f(self.hp.eps).p(xq[0]).p(xq[1]).p(xq[2]);
        assert_eq!(push.0.len(), 128, "rmsnorm push layout");
        rec.dispatch(self.g(), &p, &push, (self.n as u32, rows.len() as u32, 1));
        Ok(())
    }

    /// mode 0 y = a*sigmoid(b), 1 y = a+b, 2 y = a, 3 y = a*s
    pub fn ew(&self, rec: &mut Rec, mode: u32, a: u64, b: u64, y: u64, d: usize, s: f32) -> Result<()> {
        let p = self.g().pipe("ew", &[])?;
        let b = if b == 0 { a } else { b };
        let push = Push::new().p(a).p(b).p(y).p(self.tick).u(0).u(d as u32).u(d as u32).u(d as u32).u(d as u32).u(mode).f(s);
        rec.dispatch(self.g(), &p, &push, (d.div_ceil(256) as u32, self.n as u32, 1));
        Ok(())
    }

    pub fn copy(&self, rec: &mut Rec, src: &Slice, dst: &Slice, floats_per_row: usize) {
        rec.copy(self.g(), src, dst, self.n * floats_per_row * 4);
    }

    /// Depth mix (mix_a: partial sums per 256-wide slice, mix_b: outputs); `norm` = (gains per query, eps) RMS-norms
    /// each output (the following input norm).
    #[allow(clippy::too_many_arguments)]
    pub fn mix(&self, rec: &mut Rec, states: &[u64], q: u64, nq: usize, dst: u64, ostride: usize, norm: Option<([u64; 3], f32)>) -> Result<()> {
        self.mixes(rec, &[Mix { states, q, nq, dst, ostride, norm, conv: None }])
    }

    /// The conv state block of a visit: per (sequence, slot) [3][CONV_C] floats at `state`; the streams live at
    /// channel offsets K [0, 1024), V [1024, 2048), post-attn [2048, 2048 + D), post-FFN [2048 + D, 3 * CONV_C).
    fn conv_state(&self, v: Visit) -> u64 {
        self.c.conv.addr + (v.conv * self.c.nres * 3 * CONV_C * 4) as u64
    }

    /// L-006: the verify batch also writes the conv input history (state rollback after rejection); 0 = off.
    fn conv_hist(&self, v: Visit) -> u64 {
        if self.spec == 2 {
            self.c.draft.as_ref().map_or(0, |d| d.conv_hist.addr + (v.conv * self.c.nres * 11 * CONV_C * 4) as u64)
        } else {
            0
        }
    }

    /// Decode P0: dispatch `mix_a_conv.comp` - mix_a phase 1 with the preceding short convolution folded in
    /// (bit-identical to conv.comp mode 2 + mix_a). `push_a` is the item's mix_a phase-1 push (identical
    /// prefix, offsets 0..84); the conv block is appended at 88 on (exact 176-byte scalar layout, see the
    /// shader). Grid (n, D / 256, 1): workgroup (b, sl) owns batch row b, reading that row's tick
    /// descriptor (single-run: i = b; singleton: i = 0). For n == 1 the workgroup captures/commits
    /// the state inline; for n = 2..8 phase 1 is conv_state READ-ONLY and the post-batch commit runs
    /// in the phase-2 `mix_b` of this item (see `mixes`).
    fn mix_a_conv(&self, rec: &mut Rec, push_a: &Push, pc: &PendingConv, ns: usize, nq: usize) -> Result<()> {
        let (dn, rw, kk) = pc.ci.comb.unwrap_or((pc.x, pc.x, 0));
        let push = push_a
            .clone()
            .p(pc.x)
            .p(pc.y)
            .p(pc.w)
            .p(self.conv_state(pc.v))
            .p(dn)
            .p(rw)
            .u(D as u32)
            .u(pc.coff as u32)
            .u((3 * CONV_C) as u32)
            .u(D as u32)
            .f(pc.norm)
            .u(pc.ci.acc as u32 | (pc.ci.comb.is_some() as u32) << 1)
            .u(kk)
            .p(self.conv_hist(pc.v));
        assert_eq!(push.0.len(), 176, "mix_a_conv push layout");
        // NS / NQ specialization constants: the shader only computes the active 21 Gram + NS*NQ query
        // products (bit-identical partials); each fused phase-1 pipeline carries its own pair
        let p = self.g().pipe("mix_a_conv", &[ns as u32, nq as u32])?;
        rec.dispatch(self.g(), &p, &push, (self.n as u32, D.div_ceil(256) as u32, 1));
        Ok(())
    }

    /// ROI #19: wave32 twin of `mix_a_conv` - the same 176-B push and conv helpers, dispatched on
    /// grid (D / 32, n, 1) with NS / NQ specialization. Phase 1 writes mix_a_32's [rows][72][60]
    /// partials; each row reads its own tick descriptor (single-run i = b, singleton i = 0), and
    /// the n >= 2 state commit still runs in phase 2 (`mix_b_32`).
    fn mix_a_conv_32(&self, rec: &mut Rec, push_a: &Push, pc: &PendingConv, ns: usize, nq: usize) -> Result<()> {
        let (dn, rw, kk) = pc.ci.comb.unwrap_or((pc.x, pc.x, 0));
        let push = push_a
            .clone()
            .p(pc.x)
            .p(pc.y)
            .p(pc.w)
            .p(self.conv_state(pc.v))
            .p(dn)
            .p(rw)
            .u(D as u32)
            .u(pc.coff as u32)
            .u((3 * CONV_C) as u32)
            .u(D as u32)
            .f(pc.norm)
            .u(pc.ci.acc as u32 | (pc.ci.comb.is_some() as u32) << 1)
            .u(kk)
            .p(self.conv_hist(pc.v));
        assert_eq!(push.0.len(), 176, "mix_a_conv_32 push layout");
        let p = self.g().pipe_w32("mix_a_conv_32", &[ns as u32, nq as u32])?;
        rec.dispatch(self.g(), &p, &push, (D as u32 / 32, self.n as u32, 1));
        Ok(())
    }

    /// Up to two independent depth mixes side by side (one barrier per phase; each its own partial-sum buffer).
    /// Decode batches (n <= 16) run the wave32 pair (mix_a_32 / mix_b_32): grid.x = D / 32 slices,
    /// so the partial layout is [rows][D / 32][60] = n * 72 * 60 floats <= 16 * 72 * 60 = 69_120 <
    /// the mixp slot size (NMAX * 9 * 60 = 552_960 floats) and mixp is reused as-is. Prefill keeps
    /// the wave64 pair. A deferred conv (decode P0, `PendingConv`) uses the wave32 twin `mix_a_conv_32`
    /// when `w32`, so both mixes of the call share the same partial layout;
    /// and the item with `Some(conv)` carries the conv commit block in its phase-2 push
    /// (mix_b / mix_b_32 commits the conv_state per row for singleton batches, once for a multi-row
    /// run, and never at n == 1).
    pub fn mixes(&self, rec: &mut Rec, ms: &[Mix]) -> Result<()> {
        if skip("mix") {
            return Ok(());
        }
        let w32 = mix32_on() && self.n <= 16 && D % 32 == 0 && self.g().supports_w32();
        let slices = D.div_ceil(256) as u32;
        // Tier 2 ROI #10: wave64 prefill only. A deferred conv keeps the two-phase pair (its
        // commit lives in mix_b); CHERRY_MIX32 / n<=16 / emu / prof / spec=2 stay byte-identical.
        let fuse = pf_mix_fused() && !w32 && self.pf() && self.spec != 2 && self.n >= 64
            && !self.emu && !self.prof && self.g().wave64;
        let fused: Vec<bool> = ms.iter().map(|m| fuse && m.conv.is_none()).collect();
        let (pa, pb, grid) = if w32 {
            (self.g().pipe_w32("mix_a_32", &[])?, self.g().pipe_w32("mix_b_32", &[])?, (D as u32 / 32, self.n as u32, 1))
        } else {
            (self.g().pipe("mix_a", &[])?, self.g().pipe("mix_b", &[])?, (self.n as u32, slices, 1))
        };
        let pf = if fused.iter().any(|f| *f) { Some(self.g().pipe("mix_fused", &[0])?) } else { None };
        // wave64 phase 2: one wave64 workgroup per 256-channel output tile (D / 256 = 9 tiles, exact
        // partition; Opt 1 killed the old D / 64 = 36-tile grid that read/wrote [256, D) 4 times), so
        // phase 1 and phase 2 run on the same grid in both the w32 and the wave64 branch
        let pushes: Vec<(Push, Option<&PendingConv>, Push, Option<Push>)> = ms
            .iter()
            .enumerate()
            .map(|(i, m)| {
                let st: Vec<u64> = (0..6).map(|j| m.states.get(j).copied().unwrap_or(m.states[0])).collect();
                let part = self.c.bufs.mixp[i].addr;
                let mut a = Push::new();
                for x in &st {
                    a = a.p(*x);
                }
                let a = a.p(m.q).p(part).p(self.tick).u(m.states.len() as u32).u(m.nq as u32).u(D as u32);
                assert_eq!(a.0.len(), 84, "mix_a push layout");
                let (nw, eps) = m.norm.unwrap_or(([m.q; 3], 0.0));
                let mut b = Push::new();
                for x in &st {
                    b = b.p(*x);
                }
                let b = b.p(m.q).p(m.dst).p(self.tick).p(part).p(nw[0]).p(nw[1]).p(nw[2]).u(m.states.len() as u32).u(m.nq as u32).u(D as u32).u(m.ostride as u32).f(eps);
                // Design #1: a deferred conv commits its conv_state in this phase-2 dispatch (the row-parallel
                // mix_a_conv workgroups read the state but never write it; the phase-1 barrier precedes the mix_b
                // group). A mix without a deferred conv gets the zero block and commits nothing.
                let b = match m.conv {
                    Some(pc) => {
                        let (dn, rw, kk) = pc.ci.comb.unwrap_or((pc.x, pc.x, 0));
                        b.p(pc.x).p(dn).p(rw).p(self.conv_state(pc.v))
                            .u(pc.coff as u32).u((3 * CONV_C) as u32).u(D as u32)
                            .u(pc.ci.acc as u32 | (pc.ci.comb.is_some() as u32) << 1)
                            .u(kk)
                    }
                    None => b.p(0).p(0).p(0).p(0).u(0).u(0).u(0).u(0).u(0),
                };
                assert_eq!(b.0.len(), 180, "mix_b push layout");
                let f = if fused[i] {
                    let mut fp = Push::new();
                    for x in &st { fp = fp.p(*x); }
                    let fp = fp.p(m.q).p(m.dst).p(self.tick).p(nw[0]).p(nw[1]).p(nw[2]).p(part)
                        .u(m.states.len() as u32).u(m.nq as u32).u(D as u32).u(m.ostride as u32).f(eps);
                    assert_eq!(fp.0.len(), 124, "mix_fused push layout");
                    Some(fp)
                } else {
                    None
                };
                (a, m.conv.as_ref(), b, f)
            })
            .collect();
        for m in ms {
            ensure!(m.states.len() <= 6 && m.nq <= 4 && (m.norm.is_none() || m.nq <= 3));
        }
        let any_split = fused.iter().any(|f| !*f);
        if any_split {
            rec.group_begin_t("L842");
        }
        for (m, (a, pc, _, fp)) in ms.iter().zip(&pushes) {
            match fp {
                // mix_fused walks all nine slices inside one workgroup: grid.y must stay 1.
                Some(fp) => rec.dispatch(self.g(), pf.as_ref().unwrap(), fp, (self.n as u32, 1, 1)),
                None => match pc {
                    Some(pc) if w32 => self.mix_a_conv_32(rec, a, pc, m.states.len(), m.nq)?,
                    Some(pc) => self.mix_a_conv(rec, a, pc, m.states.len(), m.nq)?,
                    None => rec.dispatch(self.g(), &pa, a, grid),
                },
            }
        }
        if any_split {
            rec.group_end(self.g());
            rec.group_begin_t("L847");
            for (_, _, b, fp) in &pushes {
                if fp.is_none() {
                    rec.dispatch(self.g(), &pb, b, grid);
                }
            }
            rec.group_end(self.g());
        }
        Ok(())

    }
}

/// One depth mix (see K::mix).
pub struct Mix<'a> {
    pub states: &'a [u64],
    pub q: u64,
    pub nq: usize,
    pub dst: u64,
    pub ostride: usize,
    pub norm: Option<([u64; 3], f32)>,
    /// Decode P0: a convolution deferred into this mix (see `PendingConv`): phase 1 dispatches
    /// `mix_a_conv` (or `mix_a_conv_32` under mix32) instead of the plain phase-1 shader, and phase
    /// 2 (`mix_b` / `mix_b_32`) carries the conv commit block; the state list must contain `pc.y`.
    pub conv: Option<PendingConv>,
}

impl Drop for Engine {
    fn drop(&mut self) {
        unsafe {
            let _ = self.card.g.device.device_wait_idle();
        }
    }
}

/// Strict opt-in parsing for `CHERRY_SPEC_HANDOFF`: only explicit enable words arm the device path.
/// Empty / garbage / unrelated values are OFF (never enable a speculative path on a typo).
fn spec_handoff_enabled(raw: &str) -> bool {
    matches!(raw.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on")
}

/// L-027: identity of one submitted handoff round (the seq echo guards against a stale hand block).
pub struct SpecRound {
    pub seq: u32,
    pub w: usize,
}

/// L-027: the hand block published by H2; the host uses only these 16 words (no cands readback).
#[derive(Debug)]
pub struct SpecHand {
    pub drafts: Vec<u32>,
    pub acc: usize,
    pub final_tok: u32,
    pub rows: usize,
    pub rewind_next: bool,
    pub dctx_bail: bool,
}
/// One `kvarn_seal` dispatch planned by `seal_plan`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SealJob {
    slot: usize,
    /// compacted bf16 tail-ring index (`KvCfg::tslot(slot)`), the shader's `tail slot` word
    idx: usize,
    t0: u32,
    ntiles: u32,
    hi: u32,
}

/// A round that planned no seal work must leave an earlier pending seal CB alone: `pending_seal`
/// is only replaced, never cleared, by a `None` record (ROI #3 / L-027 R1).
fn keep_pending<T>(pending: &mut Option<T>, rec: Option<T>) {
    if let Some(rec) = rec {
        *pending = Some(rec);
    }
}

/// Pure seal planning (ROI #3), split from CB recording so an empty per-step seal allocates no
/// command buffer. Returns the dispatches to record and the tile-0-only frontier announcements,
/// which are host-side writes and must happen even when no dispatch is planned. The ring-window
/// backstop lives here, before any `Rec` exists.
fn seal_plan(
    res: usize,
    ks: &[usize],
    cur: &[u32],
    tslot: impl Fn(usize) -> usize,
    committed: u32,
    pass_end: u32,
    lag: u32,
    tail_cap: u32,
) -> Result<(Vec<SealJob>, Vec<(usize, u32)>)> {
    let mut jobs: Vec<SealJob> = Vec::new();
    let mut tile0: Vec<(usize, u32)> = Vec::new();
    for &slot in ks {
        let cur = cur[slot];
        // Tile 0 (the first 128 sink tokens) is NEVER sealed: its f16 rows are pinned in the tail,
        // so the sealer / read path start at tile 1 even on a fresh sequence.
        let cur_eff = cur.max(128);
        // Seal tiles fully covered by [0, committed), held back by `seal_lag` (L-020a3): the
        // most recent lag..lag+127 positions stay in exact f16 tail cells and seal only once
        // they age past `pos - seal_lag`.
        let hi = committed.saturating_sub(lag) / 128 * 128;
        if std::env::var("CHERRY_KV_DEBUG").is_ok() && hi > cur_eff {
            eprintln!("seal: res {res} slot {slot} {cur}->{cur_eff}->{hi} (committed {committed}, pass_end {pass_end})");
        }
        if hi > cur_eff {
            // L-018: every seal source row comes from the f16 tail ring (the shared f32 scratch is
            // rewritten by every visit's qkvr, so it cannot be a seal source after the batch ran).
            // Only positions >= 128 cycle: the ring portion holds the last ring_cap rows up to pass_end.
            let ring_cap = tail_cap.saturating_sub(128);
            let oldest = cur_eff;
            if pass_end as u64 > oldest as u64 + ring_cap as u64 {
                anyhow::bail!(
                    "kvarn seal: ring window {ring_cap} cannot cover the {}-position gap since the last seal: raise the kv spec's tail= (>= pass rows + 128)",
                    pass_end - oldest
                );
            }
            jobs.push(SealJob {
                slot,
                idx: tslot(slot),
                t0: cur_eff / 128,
                ntiles: (hi - cur_eff) / 128,
                hi,
            });
        } else if hi > cur {
            // below tile 1 there is nothing to seal; the frontier may still announce tile 0
            // (inert to the read path, which never takes tile 0 from the pool).
            tile0.push((slot, hi.min(128)));
        }
    }
    Ok((jobs, tile0))
}

/// The visit-level prefill predicate shared by the dispatches and the replay arm bits (mirrors
/// `K::visit`: forced `AUX_PF_FAM=attn`, emu and the attn_pf-off switch keep the decode kernels).
fn pf_visit(k: &K) -> bool {
    (k.pf() || k.n >= 2 && pf_fam("attn")) && !k.emu && !attn_pf_off()
}

/// Prefill ROI #5b: qkvr rows per workgroup (1 = 64 threads, 4 = 256 threads). Four rows need the
/// ROI #5a prefill arm (conv_kv_fused owns K/V) and a 64-lane subgroup: `subgroupAdd` is the row
/// reduction only when each row is exactly one wave.
/// Wave E adds a second 4-row predicate for `spec != 2` visits; spec 2 keeps the `CHERRY_QKVR_4ROW` value.
fn qkvr_rows(k: &K, pf: bool) -> u32 {
    let r4 = qkvr_4row() || (pf_qkvr_opt() && k.spec != 2);
    if pf && k.n >= 4 && pf_kv_fuse() && r4 && k.g().wave64 { 4 } else { 1 }
}

/// Wave E: the KV=0 grid.y = 48 trim is legal only when conv_kv_fused owns K/V on a plain prefill
/// visit. `pf_visit` / `conv_kv_fuse_arm` are monotone in n inside one `pf_fam` class, so a bit
/// computed from the recorded `rec_n >= n` is conservative: a clear bit can never hide a trim.
fn qkvr_trim_arm(k: &K) -> bool {
    pf_qkvr_opt() && k.spec != 2 && pf_visit(k) && conv_kv_fuse_arm(k)
}

impl Engine {
    pub fn new(path: &std::path::Path, pci: &str, nres: usize, pool_pages: Option<usize>) -> Result<Engine> {
        Self::new_ex(path, pci, nres, pool_pages, None, None, None, None)
    }

    /// L-006: the engine with a speculative DSpark drafter loaded, plus the optional Q4_K
    /// hot-vocabulary shortlist head (Phase 2B) for a DFly2-KV drafter.
    pub fn new_draft(path: &std::path::Path, pci: &str, nres: usize, pool_pages: Option<usize>, draft: &std::path::Path, draft_lm_head: Option<&std::path::Path>) -> Result<Engine> {
        Self::new_ex(path, pci, nres, pool_pages, Some(draft), None, None, draft_lm_head)
    }

    /// L-010: the engine with a speculative drafter and a RAM-resident vision tower (mmproj).
    pub fn new_mm(path: &std::path::Path, pci: &str, nres: usize, pool_pages: Option<usize>, draft: Option<&std::path::Path>, mmproj: &std::path::Path) -> Result<Engine> {
        Self::new_ex(path, pci, nres, pool_pages, draft, Some(mmproj), None, None)
    }

    /// Serve constructor: derives QSA cache depth, --ram-kv pool size, and drafter page floor from `--ctx`.
    pub fn new_for_serve(path: &std::path::Path, pci: &str, nres: usize, pool_pages: Option<usize>, draft: Option<&std::path::Path>, draft_lm_head: Option<&std::path::Path>, mmproj: Option<&std::path::Path>, ctx: usize) -> Result<Engine> {
        Self::new_ex(path, pci, nres, pool_pages, draft, mmproj, Some(ctx), draft_lm_head)
    }

    fn new_ex(path: &std::path::Path, pci: &str, nres: usize, pool_pages: Option<usize>, draft: Option<&std::path::Path>, mmproj: Option<&std::path::Path>, target_ctx: Option<usize>, draft_lm_head: Option<&std::path::Path>) -> Result<Engine> {
        anyhow::ensure!(draft_lm_head.is_none() || draft.is_some(), "--draft-lm-head requires a speculative drafter");
        let model = Model::open(path)?;
        let hp = model.hp.clone();
        let inst = Instance::new()?;
        let card = Card::new(&inst, pci, &model, nres, pool_pages, draft, mmproj, target_ctx, draft_lm_head)?;
        // ROI #9: boot-time assertion that the split-size toggle was parsed to one of the two arms.
        debug_assert!(matches!(qsa_kmax(), 256 | 512), "qsa_kmax must be 256 or 512");
        let prof = std::env::var("AUX_PROF").is_ok_and(|v| v == "1");
        let emu = std::env::var("AUX_EMU").is_ok_and(|v| v == "1");
        Ok(Engine { host_arena: std::rc::Rc::new(std::cell::RefCell::new(Arena::new(Place::Host, 0))), emu, topk: topk_on() && !emu, dbg: Default::default(), hp, model, card, prof, profile: Default::default(), spec: None, rewind_armed: false, dseq: None, ddlen: 0, dsnap_stage: Default::default(), dsnap_pending_stage: Default::default(), state_stage_arena: std::cell::RefCell::new(Arena::new(Place::Readback, 0)), state_stage: Default::default(), pending_seal: None, handoff_active: false })
    }

    pub fn page_bytes(&self) -> usize {
        self.card.page_bytes
    }

    /// L-010: per-image merged-token cap of the vision tower (part of the embedding cache key).
    pub fn vision_max_tokens(&self) -> usize {
        self.card.vision.as_ref().map_or(0, |v| v.mm.hp.max_tokens)
    }

    /// L-015: sha256 (hex) of the open mmproj file, computed once at Mmproj::open (embedding cache key).
    /// serve used to re-read and re-hash all 330 MiB of the file per image per request.
    pub fn vision_mmproj_hash(&self) -> Option<&str> {
        self.card.vision.as_ref().map(|v| v.mm.hash.as_str())
    }

    /// L-010: the vision tower's [n_img][D] embeddings for one image (RGB8). Safe only while no text pass is
    /// in flight: the encode reuses the text engine's scratch buffers.
    pub fn vision_encode(&mut self, rgb: &[u8], w: usize, h: usize) -> Result<Vec<f32>> {
        anyhow::ensure!(w >= 20 && h >= 20, "image too small: {w}x{h}");
        let g = &self.card.g;
        let v = self.card.vision.as_mut().ok_or_else(|| anyhow::anyhow!("no mmproj configured"))?;
        v.encode(g, rgb, w, h)
    }

    pub fn has_vision(&self) -> bool {
        self.card.vision.is_some()
    }

    /// a QSAW index set is loaded (the QSA path can run / the host pool is legal)
    pub fn qsa_enabled(&self) -> bool {
        self.card.qsa.is_some()
    }

    pub fn npages(&self) -> usize {
        self.card.npages
    }

    /// Write the page table of resident sequence `res`.
    pub fn set_pages(&self, res: usize, pages: &[u32]) {
        self.card.pt.write(res * MAXPAGES, pages);
    }

    /// Zero the conv state of resident index `res` (a new sequence).
    pub fn reset_res(&mut self, res: usize) -> Result<()> {
        // L-017: a fresh slot starts a clean indexer stream (disarmed streams are never re-armed
        // implicitly; this is the one place that does).
        if self.card.qsa.is_some() && res < self.card.nres {
            self.card.qsa_frontier[res].set(0);
            self.card.qsa_disarmed[res].set(false);
            self.set_sel_row(res, None); // B1: a recycled slot has no valid sel[] row
            // L-041: a recycled resident slot must answer nothing from the previous sequence
            // (same slot_id keys the cache; the new sequence's page table is fresh garbage)
            self.qsa_cache_bump(res);
        }
        let c = &self.card;
        let g = &c.g;
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        let per = 3 * CONV_C * 4;
        for slot in 0..48 {
            let off = (slot * c.nres + res) * per;
            unsafe { g.device.cmd_fill_buffer(rec.cb, c.conv.buf, (c.conv.off + off) as u64, per as u64, 0) };
        }
        // L-006: zero the ring set too — attention masks positions by the sequence length, so ring cells beyond it
        // are never read IF their bytes are sane (a garbage scale byte can dequantize to inf/NaN and leak through
        // the 0-weight multiply as NaN); this is the only guarantee that they are.
        let rbytes = 40 * c.kvf.pair_bytes(RING);
        unsafe { g.device.cmd_fill_buffer(rec.cb, c.rings.buf, (c.rings.off + res * rbytes) as u64, rbytes as u64, 0) };
        // L-007: the tail ring region and the sealed block of res
        let tbytes = c.kvf.ntslots() * 2 * c.tail_cap * 2048;
        if tbytes > 0 {
            unsafe { g.device.cmd_fill_buffer(rec.cb, c.tail.buf, (c.tail.off + res * tbytes) as u64, tbytes as u64, 0) };
        }
        c.sealed.write(res * 8, &[0u32; 8]);
        // L-009: no sparse block metadata counts as written for a fresh sequence
        if let Some(sp) = c.sparse.as_ref() {
            sp.meta_end.write(res * 8, &[0u32; 8]);
        }
        rec.end(g)?;
        let f = g.fence()?;
        gpu::submit(g, g.cq, rec.cb, f)?;
        gpu::wait(g, f, 0)?;
        unsafe {
            g.device.destroy_fence(f, None);
            g.device.free_command_buffers(g.pool, &[rec.cb]);
        }
        Ok(())
    }

    /// Phase 3: the tick's maximal same-sequence runs as (first row, row count). One source of
    /// truth for the host's per-run QSA dispatch and the replay key; read from the BAR tick block
    /// that `write_tick` just filled, exactly the `row_r0` / `row_nseq` the shaders see.
    fn qsa_run_spans(&self, m: usize, n: usize) -> Vec<(u32, u32)> {
        let t = &self.card.mb[m].tick;
        let mut out = Vec::with_capacity(QSA_RUNS);
        let mut i = 0usize;
        while i < n {
            let o = TICK_ROWS + i * ROWD;
            let rows = t.read::<u32>(o + 4, 1)[0] as usize;
            if rows == 0 || i + rows > n { break; }
            let r0 = t.read::<u32>(o + 3, 1)[0];
            out.push((r0, rows as u32));
            i += rows;
        }
        out
    }
    /// Fill the tick block of microbatch slot `m` and the batch's embeddings.
    fn write_tick(&mut self, m: usize, b: &Batch, dev_emb: bool, spec: u8) -> Result<(u32, u32)> {
        let n = b.rows.len();
        ensure!(n > 0 && n <= NMAX && b.outs.len() <= NOUT, "batch of {n} rows / {} outputs", b.rows.len());
        // L-041 epoch wrap: some resident stream's cache epoch restarted at 1 - zero the tag pool
        // BEFORE this tick ships (every in-flight recorded CB reads its epoch from the tick block,
        // and a stale pre-wrap tag could otherwise match the re-used epoch value). Ordered by
        // construction: this CB rides cq ahead of any visit CB built from this tick.
        if let Some(q) = self.card.qepoch.as_ref() {
            if q.wrap.replace(false) {
                if let Some(qc) = self.card.qsa.as_ref().and_then(|q| q.qcache.as_ref()) {
                    let g = &self.card.g;
                    let mut rec = Rec::new(g, false)?;
                    rec.begin(g, false)?;
                    unsafe { g.device.cmd_fill_buffer(rec.cb, qc.meta.buf, qc.meta.off as u64, qc.meta.bytes as u64, 0) };
                    rec.end(g)?;
                    let f = g.fence()?;
                    gpu::submit(g, g.cq, rec.cb, f)?;
                    gpu::wait(g, f, 0)?;
                    unsafe {
                        g.device.destroy_fence(f, None);
                        g.device.free_command_buffers(g.pool, &[rec.cb]);
                    }
                }
            }
        }
        // L-041b: RowDesc word 9 is the visit clock: ONE value per tick (identical for all rows),
        // so the enq-side hit bump is deterministic and recorded CBs read it live from the tick.
        let clk = self.card.qepoch.as_ref().map_or(0, |q| q.advance());
        let mut w = vec![0u32; TICK_WORDS];
        w[0] = n as u32;
        w[2] = b.outs.len() as u32;
        // rows of a sequence must be contiguous with consecutive positions
        let mut i = 0;
        let mut nseq = 0;
        let mut maxkeys_full = 0usize;
        let mut maxkeys_swa = 0usize;
        while i < n {
            let (res, pos0, _) = b.rows[i];
            let mut j = i;
            while j < n && b.rows[j].0 == res {
                ensure!(b.rows[j].1 == pos0 + (j - i) as u32, "rows of a sequence must have consecutive positions");
                j += 1;
            }
            nseq += 1;
            for r in i..j {
                let pos = b.rows[r].1 as usize;
                maxkeys_full = maxkeys_full.max(pos + 1);
                maxkeys_swa = maxkeys_swa.max((pos + 1).min(self.hp.window));
                let o = TICK_ROWS + r * ROWD;
                w[o] = res as u32;
                w[o + 1] = pos as u32;
                w[o + 2] = pos0;
                w[o + 3] = i as u32;
                w[o + 4] = (j - i) as u32;
                w[o + 7] = res as u32;
                // L-041: RowDesc word 8 = the resident stream's QSA block-cache epoch. EVERY
                // per-visit value must come from the tick block (recorded CBs replay frozen pushes),
                // and the recorded enq / fill / attn_qsa / attn_qsa_u dispatches read it there.
                w[o + 8] = self.card.qepoch.as_ref().map_or(0, |q| q.get(res));
                w[o + 9] = clk; // L-041b: per-visit LRU stamp clock (enq hit bumps + fill)
            }
            i = j;
        }
        w[1] = nseq;
        for (k, &r) in b.outs.iter().enumerate() {
            w[OUTS_OFF + k] = r as u32;
        }
        // chunks of >= 512 keys for full attention (fewer partials to merge, enough workgroups; attn3 takes up to 1024 keys
        // per chunk, which holds for batches below the prefill threshold at any context), >= 128 for the sliding window
        // (Wave 9 lever 2: n-independent ck keeps spec-verify rows bit-identical to solo; nch 4 -> 8 only widens
        // attn_merge, KMAX/LDS sizing unchanged at 256).
        // Speculative verify (spec == 2) uses the exact row count: W=2/4/5/6 verify batches are m=3/5/6/7
        // rows, not rounded up to 8. Other buckets keep the replay nb = next_power_of_two(n) so tick.nchf
        // ALWAYS equals attn_pf's gz.
        let nb = if spec == 2 { n.min(NMAX) } else { n.next_power_of_two().min(NMAX) };
        let (ckf, nchf) = attn_tick_chunk(nb, spec, (maxkeys_full as u32, maxkeys_swa as u32), 0);
        // ROI #2/RT1 B1: SWA uses `nb`, NOT the actual row count, so `nchs` is a function of key fields.
        let (cks, nchs) = attn_tick_chunk(nb, spec, (maxkeys_full as u32, maxkeys_swa as u32), 1);
        // L-009: with bg compensation the partial stride is one chunk wider (the virtual tail chunk); the attn3
        // dispatch keeps the real chunk count, the extra slot is written by attn_bg alone. Only batches that can
        // actually run sparse (n <= SPARSE_ROWS) widen: for others the extra slot could exceed the PART budget.
        let nchf_stride =
            if n <= SPARSE_ROWS && self.card.sparse_on.get() && self.card.sparse.as_ref().is_some_and(|s| s.bg && !s.mass) { nchf + 1 } else { nchf };
        w[4] = ckf as u32;
        w[5] = nchf_stride as u32;
        w[6] = cks as u32;
        w[7] = nchs as u32;
        // indirect dispatch args of the attention kernels (replayed command buffers read the grid from here)
        w[8] = nchf as u32;
        w[9] = 8;
        w[10] = n as u32;
        w[12] = nchs as u32;
        w[13] = 8;
        w[14] = n as u32;
        {
            let pt0 = self.card.pt.addr;
            let mut wc = w.clone();
            for r in 0..n {
                let o = TICK_ROWS + r * ROWD;
                let a = pt0 + (wc[o] as u64) * (MAXPAGES as u64 * 4);
                wc[o + 5] = a as u32;
                wc[o + 6] = (a >> 32) as u32;
            }
            self.card.mb[m].tick.write(0, &wc);
        }
        if !dev_emb {
        // embeddings (host dequant) into the BAR buffer; L-010 image rows copy the vision tower output instead
        let mut row = vec![0f32; D];
        let emb = &self.card.mb[m].emb;
        if b.img_rows.is_empty() {
            for (r, &(_, _, tok)) in b.rows.iter().enumerate() {
                self.model.embed_row(tok, &mut row)?;
                emb.write(r * D, &row);
            }
        } else {
            // Vision rows (projector output) must NOT pass through token_embd_norm (inkling2.cpp:269-272).
            // Pre-normalize only text rows on CPU here, and record_into copies mbb.emb -> b.x directly.
            let gbytes = self.model.gguf.bytes("token_embd_norm.weight")?;
            let gain: Vec<f32> = gbytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            let eps = self.hp.eps;
            let map: std::collections::HashMap<usize, (usize, &std::sync::Arc<Vec<f32>>)> =
                b.img_rows.iter().map(|(r, i, e)| (*r, (*i, e))).collect();
            for (r, &(_, _, tok)) in b.rows.iter().enumerate() {
                match map.get(&r) {
                    Some((i, e)) => {
                        ensure!(*i * D + D <= e.len(), "image embedding row {i} past the tower output");
                        emb.write(r * D, &e[*i * D..*i * D + D]);
                    }
                    None => {
                        self.model.embed_row(tok, &mut row)?;
                        let ss: f32 = row.iter().map(|&v| v * v).sum::<f32>() / (D as f32);
                        let inv = 1.0f32 / (ss + eps).sqrt();
                        for d in 0..D {
                            row[d] *= inv * gain[d];
                        }
                        emb.write(r * D, &row);
                    }
                }
            }
        }
        }
        Ok((maxkeys_full as u32, maxkeys_swa as u32))
    }

    /// Record one slot visit. `pending` threads the decode P0 deferred post-FFN conv across visits
    /// (see `PendingConv`): consumed here by the attention-input mix, produced at the visit's end.
    fn visit(&self, k: &K, rec: &mut Rec, m: usize, v: &Visit, pending: &mut Option<PendingConv>) -> Result<()> {
        if skip("layer") {
            return Ok(());
        }
        let c = k.c;
        let hp = &self.hp;
        let b = &c.bufs;
        let mbb = &c.mb[m];
        let lw = &c.w.layers[&v.ip];
        *self.dbg.lock().unwrap() = format!("slot {} (layer {} pass {})", v.slot, v.ip, v.pass);
        let full = matches!(v.kind, Kind::Full(_));
        let messages = v.pass > 1;
        let g = &c.g;
        rec.tag = None;
        // residual blocks before this layer (attention input) and after its push (FFN input)
        let blocks_before: Vec<u64> = (0..4).filter(|&j| 6 * j < v.ip).map(|j| mbb.b[j].addr).collect();
        let blocks_after: Vec<u64> = (0..4).filter(|&j| 6 * j <= v.ip).map(|j| mbb.b[j].addr).collect();

        // loop messages: mix(bank = [b12 of the previous pass], previous pass output) with 4 queries (q, k, v, ffn)
        let bank = [mbb.bank_b12.addr, mbb.bank_out.addr];
        let msg_mix = || Mix { states: &bank, q: lw.get("loop_msg_query.weight").addr, nq: 4, dst: b.msgs.addr, ostride: NMAX * D, norm: None, conv: None };
        let msg = |j: usize| b.msgs.addr + (j * NMAX * D * 4) as u64;

        // attention inputs, RMS-normed: the norm is fused into the depth mix, or into the loop controls on passes 2-3
        let nq = if full { 3 } else { 1 };
        let gains: [u64; 3] = if full {
            [lw.get("attn_q_inp_norm.weight").addr, lw.get("attn_k_inp_norm.weight").addr, lw.get("attn_v_inp_norm.weight").addr]
        } else {
            [lw.get("attn_norm.weight").addr; 3]
        };
        let mut src = [b.x.addr; 3];
        let rq = lw.opt("attn_res_query.weight");
        // Decode P0: fold the post convolutions into the depth mix that consumes them (mix_a_conv,
        // bit-identical, GPU-verified shapes): decode batch (not prefill), no tap dump, n <= 8, either
        // one run covering every row (spec-2 verify, `runs1`) or all-singleton rows (plain decode,
        // `nrun == n`; each row reads its own seq/r0/nseq and commits its own conv state). Taps are
        // static (both post convs always pass dyn = 0). The wave64 mix pair is implied; mix32
        // composes with the fusion through `mix_a_conv_32` (see K::mixes).
        let fuse = mix_conv_fuse() && !skip("conv") && !skip("mix") && !k.pf() && !c.tap_dump_on.get() && k.n <= 8 && (k.spec == 2 && k.runs1 || k.spec == 0 && k.nrun == k.n as u16);
        if rq.is_none() {
            // no am mix at this visit: the rmsnorm branch below reads b.x directly
            self.flush_conv(k, rec, pending)?;
        }
        if messages && rq.is_none() {
            k.mixes(rec, &[msg_mix()])?;
        }
        let astates = [blocks_before.as_slice(), &[b.x.addr]].concat();
        if let Some(rq) = rq {
            let norm = if messages { None } else { Some((gains, hp.eps)) };
            // the loop-message mix (passes 2-3) runs side by side with the attention-input mix; the
            // deferred post-FFN conv rides ONLY on am (msg_mix reads just the bank buffers)
            debug_assert!(pending.as_ref().map_or(true, |pc| pc.y == b.x.addr && astates.contains(&pc.y)));
            let am = Mix { states: &astates, q: rq.addr, nq, dst: b.inp[0].addr, ostride: NMAX * D, norm, conv: pending.take() };
            if messages {
                k.mixes(rec, &[msg_mix(), am])?;
            } else {
                k.mixes(rec, &[am])?;
            }
            for j in 0..3 {
                src[j] = b.inp[if full { j } else { 0 }].addr;
            }
        }
        // ROI #12: fuse Q8_1 emission into the batched attention-input rmsnorm_n (both direct and
        // messages/controls post-gate ctrl_norm). The rq path normalizes inside mix_b (out of scope).
        let mut xq_fused = if batch_norm() && (messages || rq.is_none()) && !self.prof {
            k.fused_xq_regions(!messages && !full)
        } else {
            None
        };
        let nrm = if messages {
            // each control reads its input and writes the gated, normed result (inputs are not modified)
            let cs: Vec<_> = (0..3).map(|j| (j, src[j], msg(j), Some((b.nrm[j].addr, gains[j])))).collect();
            if !self.controls(k, rec, lw, &cs, xq_fused)? {
                xq_fused = None;
            }
            [b.nrm[0].addr, b.nrm[1].addr, b.nrm[2].addr]
        } else if rq.is_some() {
            src
        } else {
            let names = if full { ["attn_q_inp_norm.weight", "attn_k_inp_norm.weight", "attn_v_inp_norm.weight"] } else { ["attn_norm.weight"; 3] };
            if batch_norm() {
                // the nq input norms are independent rows-shaped norms: one dispatch (L-005)
                let rows: Vec<(u64, u64, u64)> = (0..nq).map(|j| (src[j], b.nrm[j].addr, lw.get(names[j]).addr)).collect();
                k.rmsnorm_n(rec, &rows, D, xq_fused)?;
            } else {
                for j in 0..nq {
                    k.rmsnorm(rec, src[j], b.nrm[j].addr, Some(lw.get(names[j])), D)?;
                }
            }
            if full { [b.nrm[0].addr, b.nrm[1].addr, b.nrm[2].addr] } else { [b.nrm[0].addr; 3] }
        };

        if !skip("proj") {
        // gemm_mmq v4: XQ hoist. x_quant barriers on BOTH sides of its dispatch, so calling it per
        // GEMM inside this group serializes the whole fan-out (1,392 barriers on a 4096-token batch).
        // Quantize every distinct input norm ONCE before group_begin instead (full layers: three
        // disjoint xq regions for nrm[0..3]; !full layers share one norm -> one region); inside the
        // group the mmq GEMMs only read their region - readers only, no writers, zero in-group
        // barriers (split-K ksum barriers unchanged).
        let xqr = k.x_quant_pf(rec, nrm, full, xq_fused)?;
        // L-037: the same hoist for the decode/verify batch (n in 1..=8): one x_quant per DISTINCT norm
        // input before the group, consumed by the mmv7_q8_dot4 GEMVs (readers only in-group).
        // x_quant_pf (prefill) and q4_pf (decode) are mutually exclusive by their pf() gates.
        // With ROI #12 both return the regions already emitted by rmsnorm: no duplicate writer,
        // and the dispatch's existing post barrier is the only RAW epoch before L1071.
        let xq4 = k.q4_pf(rec, nrm, xq_fused)?;
        let proj = |k: &K, rec: &mut Rec, t: &Tensor, x: u64, xq: u64, x4: u64, y: u64, label: &'static str| -> Result<()> {
            if xq != 0 { k.gemm_prexq(rec, t, x, xq, y, label) } else { k.mmv_l_q4(rec, t, x, y, false, label, x4) }
        };
        // projections (independent: one barrier after all)
        rec.group_begin_t("L1071");
        proj(k, rec, lw.get("attn_q.weight"), nrm[0], xqr[0], xq4[0], b.q.addr, "q")?;
        proj(k, rec, lw.get("attn_rel.weight"), nrm[0], xqr[0], xq4[0], b.r.addr, "rel")?;
        proj(k, rec, lw.get("attn_gate.weight"), nrm[0], xqr[0], xq4[0], b.gte.addr, "gate")?;
        proj(k, rec, lw.get("attn_sink_proj.weight"), nrm[0], xqr[0], xq4[0], b.sink.addr, "sink")?;
        proj(k, rec, lw.get("attn_k.weight"), nrm[1], xqr[1], xq4[1], b.kpre.addr, "k")?;
        proj(k, rec, lw.get("attn_v.weight"), nrm[2], xqr[2], xq4[2], b.vpre.addr, "v")?;
        if full {
            proj(k, rec, lw.get("attn_k_conv_proj.weight"), nrm[1], xqr[1], xq4[1], b.kdyn.addr, "kdyn")?;
            proj(k, rec, lw.get("attn_v_conv_proj.weight"), nrm[2], xqr[2], xq4[2], b.vdyn.addr, "vdyn")?;
        }
        rec.group_end(g);
        }
        // short convolutions on K and V (dynamic taps on full-attention layers): outputs, then state commits.

        // ROI #20 follow-up: two independent arms. kv_fuse folds qkvr's K/V clip + FWHT into
        // conv_kv_fused on ALL 48 layers (QSA full visits included) and is tested by
        // CHERRY_CONV_KV_ROPE alone. afuse additionally replaces qkvr + reltab with attn3's
        // QB/TAB path and therefore excludes QSA full visits. Prefill / attn_pf / emu /
        // debug fallbacks stay byte-for-byte unchanged.
        let (kf, vf) = match v.kind {
            Kind::Full(i) => (c.kvf.kfull[i], c.kvf.vfull[i]),
            Kind::Swa(_) => (c.kvf.kswa, c.kvf.vswa),
        };
        let rot = c.kvf.rot_mask(kf, vf);
        let pf = pf_visit(k);
        let kv_fuse = conv_kv_fuse_arm(k);
        // Prefill ROI #7: plain or draft-capture prefill (spec != 2) may read the f32 k/v rows directly.
        // Verify (spec 2) keeps kvq + the fmt-7 batch cells: that is the frozen KVarN/spec-check contract.
        let src32 = pf && k.spec != 2 && pf_no_kvq();
        // B6: `afuse` is DERIVED from kv_fuse; prefill has no attn3 QB/TAB mirror of qkvr's Q clip and
        // R clip, so it must stay off there even when the ROI #5a prefill K/V arm is armed.
        let afuse = kv_fuse && !pf && attn3_qb()
            && std::env::var("AUX_NO_ATTN3").is_err()
            && !(k.qsa && matches!(v.kind, Kind::Full(i) if self.qsa_slot_ok(i)));
        // Decode P2.1: one fused K+V dispatch (conv_kv_fused) replaces the pair; CHERRY_NO_CONV_FUSE=1
        // restores the two conv_mode calls for the A/B benchmark. kv = kv_fuse: even when only
        // CHERRY_CONV_KV_ROPE is on, conv_kv_fused owns K/V and qkvr is reduced to Q/R (KV=0).
        let cnorm = if full { 1.0 / 3.0 } else { 1.0 / 5f32.sqrt() };
        let modes: &[u32] = if k.n <= CTL_GROUP_ROWS { &[2] } else { &[0, 1] };
        let (kdyn, vdyn) = (if full { b.kdyn.addr } else { 0 }, if full { b.vdyn.addr } else { 0 });
        for &mode in modes {
            rec.group_begin_t("L1088");
            if conv_kv_fuse() {
                self.conv_kv_fused_mode(k, rec, v, b.kpre.addr, b.k.addr, lw.get("attn_k_conv.weight").addr, kdyn, b.vpre.addr, b.v.addr, lw.get("attn_v_conv.weight").addr, vdyn, cnorm, mode, kv_fuse as u32, rot, hp.qk_clip, hp.eps)?;
            } else {
                self.conv_mode(k, rec, v, b.kpre.addr, b.k.addr, lw.get("attn_k_conv.weight").addr, kdyn, 1024, 0, cnorm, mode, ConvIn::default())?;
                self.conv_mode(k, rec, v, b.vpre.addr, b.v.addr, lw.get("attn_v_conv.weight").addr, vdyn, 1024, 1024, cnorm, mode, ConvIn::default())?;
            }
            rec.group_end(g);
        }

        // ROI #17b: the non-QSA merge arm may fill this dedicated xq region; o consumes it below.
        let mut xq_o = 0u64;
        if !skip("attn") {
        // clip / norm, relative bias table, batch KV, attention
        // L-007: rot / kf / vf / pf are hoisted above the conv group so the ROI #20 fusion
        // predicate can use them before the K/V convs are recorded (see `afuse` above).
        // P2 3b: attention-prep epoch collapse. Command order is unchanged; the barriers are grouped:
        // epoch A = qkvr + qsa_k KBs + qsa_q (when the chain is armed) - mutually independent (KBs
        // reads the OLD tail + the in-batch nrm[1] rows and writes only the kps partials; qkvr
        // rewrites q/k/v/r; qsa_q reads nrm[0], writes qi). epoch B = qsa_k KBf + KT + reltab + kvq
        // + kv_tail: KBf reads only kps, KT appends the run's rows to the tail ring (its slots can
        // alias rows KBs reads, so it must FOLLOW KBs - the epoch-A barrier is the shader's required
        // pipeline barrier), reltab/kvq/kv_tail read qkvr's q/k/v/r. qsa_score stays after epoch B
        // (it reads kc, finalized by KBf / the prefill-shape KB). CHERRY_NO_ATTN_EPOCH=1 restores
        // the pre-3b per-dispatch order for a clean A/B.
        let attn_ep = std::env::var("CHERRY_NO_ATTN_EPOCH").map_or(true, |v| v != "1");
        // L-017: QSA block-key append for this pass (every full-slot visit: prefill chunks and decode
        // rows alike; one workgroup per sequence run, rows ascending). nrm[1] is the k_proj input.
        // Hoisted above the qkvr dispatch so the ROI #20 epoch gate is known before any recording.
        let qsa_full = if k.qsa {
            match v.kind {
                // L-020a4: the gate is the shared qsa_slot_ok predicate (attn_qsa now decodes every
                // source attn3 can see: pool block formats, KVarN tiles + the bf16 tail fallback,
                // batch planes). A KVarN slot whose format the gather could not decode must appear
                // here as None AND keep run_cb from arming (audit: a frontier advanced with no
                // indexer append was the L-017b hole on --ram-kv + KVarN).
                Kind::Full(i) if self.qsa_slot_ok(i) => Some(i),
                _ => None,
            }
        } else {
            None
        };
        // ROI #20: an epoch-A group exists only if qkvr OR the QSA KB/qsa_q block runs. On a fused
        // visit with no QSA work it is skipped entirely (no empty group / barrier epoch).
        let qa_head = attn_ep && (!afuse || qsa_full.is_some() && c.qsa.is_some());
        if !afuse {
            // KV rides the pipe spec key (constant_id 0, shader default 1u). With the K/V-only
            // arm, conv_kv_fused already clipped/normalized K and V, so qkvr runs with KV=0 and
            // touches only heads 0..23 (Q) and 40..63 (R); reltab below stays in place.
            // ROI #5b: constant_id 1 is the THREAD COUNT (64 = one row, 256 = four rows; each
            // 64-lane subgroup owns one row, so `subgroupAdd` is the row reduction).
            let qrows = qkvr_rows(k, pf);
            let trim = qkvr_trim_arm(k);
            debug_assert!(!trim || kv_fuse, "qkvr trim requires conv_kv_fused to own K/V");
            let p = g.pipe("qkvr", &[(!kv_fuse) as u32, 64 * qrows])?;
            let push = Push::new()
                .p(b.q.addr)
                .p(b.k.addr)
                .p(b.v.addr)
                .p(b.r.addr)
                .p(lw.get("attn_q_clip.weight").addr)
                .p(lw.get("attn_rel_clip.weight").addr)
                .p(k.tick)
                .u(full as u32)
                .f(hp.qk_clip)
                .f(hp.rel_clip)
                .f(hp.eps)
                .f(hp.log_alpha)
                .f(hp.log_floor)
                .u(self.emu as u32)
                .u(rot);
            assert_eq!(push.0.len(), 88, "qkvr push layout");
            if qa_head {
                rec.group_begin_t("L1117a");
            }
            let gy = if trim { 48 } else { 64 };
            rec.dispatch(g, &p, &push, (k.n.div_ceil(qrows as usize) as u32, gy, 1));
        } else if qa_head {
            rec.group_begin_t("L1117a");
        }
        // P2 3b: qsa_q's epoch-A gate mirrors the score/select gate further below
        let qchain = attn_ep && qsa_full.is_some() && c.qsa.is_some() && k.qsa_chain
            && (!pf || k.spec == 2) && k.n <= QSA_ROWS;
        if let (Some(i), Some(qs)) = (qsa_full, c.qsa.as_ref()) {
            // KB* computes this pass's completed blocks (reading the OLD tail), then KT appends the
            // run's last rows to the tail. Two shapes (L-017b): the prefill KB is block-parallel
            // (2 blocks/workgroup, whole 2304-dim dot per lane pair); the DECODE shape splits the dot
            // EIGHT ways over grid.z into the kps partials + a finalize (a decode step appends <= 3
            // blocks per run: the old single-workgroup-per-block stream was 1152 dependent dword
            // iterations deep and latency-bound at ~34 GB/s). The sliced path stores partials in a
            // 64-entry block window (blk & 63), so it needs <= 32 new blocks per run: n/4 + 3 <= 32,
            // n <= 116 (decode rows and small tail chunks; bigger visits keep the prefill shape).
            // CHERRY_QSA_KB=0 pins the old shape everywhere.
            // ROI #15: the tight grid uses ceil(recorded nb / 4) instead of the old (n/4+3)*2
            // slack; a completed-block count can never exceed ceil(n/4), and `nb` is the recorded
            // bucket, so replay keeps the baked grid valid. SLICES stays the shader's plain const 8
            // (qsa_k.comp hardcodes 288 dims/slice and qsa.rs sizes kps for 8): no slices knob.
            let sliced = qsa_k_sliced(k.n);
            let nbnew = k.n.div_ceil(4).max(1) as u32;
            let tight = qsa_k_grid_tight();
            let fold = sliced && qsa_k_fold();
            if sliced { debug_assert!(nbnew <= 32, "sliced kps window holds 64 blocks / 2 per WG"); }
            let push = Push::new().p(nrm[1]).p(qs.kt.addr).p(qs.kc.addr).p(qs.w.addr).p(k.tick).u(qs.nblk).p(qs.kps.addr);
            // epoch A tail: the KBs partials (sliced decode shape) or the prefill-shape KB; plus
            // qsa_q (reads nrm[0], writes qi: independent of qkvr and the append chain)
            if sliced {
                let pk = g.pipe("qsa_k", &[i as u32, 2])?;
                let gy = if tight { nbnew } else { (k.n / 4 + 3) as u32 * 2 };
                rec.dispatch(g, &pk, &push, (8, gy, 8));
            } else {
                // ROI #8: QKB=5 stages the block mean in LDS (same grid / epilogue as QKB=1).
                let pk = g.pipe("qsa_k", &[i as u32, if qsa_k_lds() { 5 } else { 1 }])?;
                let ny = if tight { nbnew } else { (k.n / 4 + 3) as u32 };
                rec.dispatch(g, &pk, &push, (8, ny, 1));
            }
            if qchain {
                // qsa_q: one raw GEMV per run, grid (16, 2, 1) = 32 workgroups x 16 slots/WG.
                // Phase 3: x and qi are offset by the run's absolute first row; the shader's 8
                // unrolled accumulators and ncap cover exactly that run.
                let pq = g.pipe("qsa_q", &[i as u32])?;
                for (row0, rows) in self.qsa_run_spans(m, k.n) {
                    let pushq = Push::new()
                        .p(nrm[0] + (row0 as u64) * (D as u64) * 4)
                        .p(qs.qi.addr + ((i as u64) * QSA_ROWS as u64 + row0 as u64) * (512 * 4))
                        .p(qs.w.addr).p(k.tick).u(rows);
                    rec.dispatch(g, &pq, &pushq, (16, 2, 1));
                }
            }
            if qa_head {
                // epoch B head: KBf (+ KT when folded) and, in the legacy arms, standalone KT.
                // KBs ran behind the epoch-A barrier: its kps writes are visible and the old tail
                // is no longer aliased when the append happens.
                rec.group_end(g);
                rec.group_begin_t("L1117b");
            }
            if sliced {
                let mode = if fold { 4u32 } else { 3u32 };
                let pk = g.pipe("qsa_k", &[i as u32, mode])?;
                let gy = if tight { nbnew } else { (k.n / 4 + 3) as u32 };
                rec.dispatch(g, &pk, &push, (8, gy, 1));
            }
            if !fold {
                let pk = g.pipe("qsa_k", &[i as u32, 0])?;
                rec.dispatch(g, &pk, &push, (8, 1, 1));
            }
        } else if qa_head {
            rec.group_end(g);
            rec.group_begin_t("L1117b");
        }
        // the bias table (r, sink) and the batch KV quantization (k, v) are independent: one stage
        if !attn_ep {
            rec.group_begin_t("L1117");
        }
        if !afuse {
            let p = g.pipe("reltab", &[])?;
            let push = Push::new().p(b.r.addr).p(b.sink.addr).p(lw.get("attn_rel_bias.weight").addr).p(b.tab.addr).p(k.tick).u(hp.extent as u32).u(self.emu as u32);
            assert_eq!(push.0.len(), 48, "reltab push layout");
            if !pf {
                // parallel over (head, offset): 8 heads x 32 offsets per workgroup, grid.z picks the head group
                rec.dispatch(g, &p, &push, (k.n as u32, (hp.extent as u32 + 1).div_ceil(32), 3));
            }
        }
        let sp = c.kvf.spec(v.kind);
        // ROI #7: the f32 -> f16 batch cells exist only for the readers that need them (attn_pf's
        // legacy path and kv_commit's copy). The SRC32 arm reads / quantizes the f32 rows below.
        if !src32 {
            let p = g.pipe("kvq", &sp)?;
            let push = Push::new().p(b.k.addr).p(b.v.addr).p(b.bkv.addr).p(k.tick).u(NMAX as u32);
            rec.dispatch(g, &p, &push, (k.n as u32, 1, 1));
        }
        // L-007: the bf16 tail ring of a KVarN slot gets the same (already rotated) rows, exact
        let ts = match v.kind { Kind::Full(i) => c.kvf.tslot(i), Kind::Swa(_) => usize::MAX };
        if ts != usize::MAX && std::env::var("AUX_NO_TAIL").is_err() {
            let ptl = g.pipe("kv_tail", &[])?;
            let push = Push::new()
                .p(b.k.addr)
                .p(b.v.addr)
                .p(c.tail.addr)
                .p(k.tick)
                .u(c.tail_cap as u32)
                .u(ts as u32)
                .u((c.kvf.ntslots() * 2 * c.tail_cap * 1024) as u32);
            rec.dispatch(g, &ptl, &push, (k.n as u32, 1, 1));
        }
        rec.group_end(g);

        let (kind, slot, base, which, window) = match v.kind {
            Kind::Full(i) => (0u32, i as u32, c.pool_base(), 0u32, 0u32),
            Kind::Swa(i) => (1u32, i as u32, c.rings.addr, 1u32, hp.window as u32),
        };
        let so = if kind == 0u32 { c.slot_off[slot as usize] as u64 } else { 0 };
        // L-041: this visit's block-cache handles (spec 5.4): the two addresses grow the attn_qsa /
        // attn_qsa_u pushes, the set count is the hash modulus and the stats address the probe
        // counter block - the latter three ride pipe SPEC constants (recorded CBs freeze pushes;
        // all are constant per replay key). Off = all zeros + QCACHE 0: dead-stripped, and the
        // pipeline is bit-identical to the pre-cache engine (invariant 9).
        let (qcm, qcd, qc_sets, qc_on, qc_slo, qc_shi) = c
            .qsa
            .as_ref()
            .and_then(|q| q.qcache.as_ref())
            .map_or((0u64, 0u64, 0u32, 0u32, 0u32, 0u32), |qc| {
                (qc.meta.addr, qc.data.addr, qc.sets, 1, (qc.stats.addr & 0xFFFF_FFFF) as u32, (qc.stats.addr >> 32) as u32)
            });
        // L-009: training-free sparse attention at depth. Decode batches (attn3 path) with rows <= SPARSE_ROWS
        // over a paged non-KVarN full slot with no tail ring: score the 32-key blocks below the mid boundary
        // (metadata committed by sparse_meta_after after earlier passes), pick the top-K with the deterministic
        // histogram kernel, optionally compensate the unselected mean-V mass, and let attn3 read only the
        // masked keys. The oracle method applies a host-written mask and runs no selection kernels.
        let spv = if k.sparse && !pf && kind == 0 && c.tail_cap == 0 && c.sparse.is_some() && sp[0] < 12 && k.n <= SPARSE_ROWS {
            Some(c.sparse.as_ref().unwrap())
        } else {
            None
        };
        let mut spm = 0u32;
        if let Some(sb) = spv {
            if sb.mass && sb.method != 4 {
                // exact per-block log-mass dump (probes): dense reads only - mask and mass dump are mutually exclusive
                spm = 2;
            } else if sb.method != 4 {
                // oracle (4): the host writes the masks; nothing to score or select
                // with a donor slot only the donor's metadata is scored (IndexCache cross-slot reuse:
                // topk maps every slot's mask from the donor row), 8x less score bandwidth
                let sgs = if sb.donor == 0xFFFFFFFF { 64 } else { 8 };
                let ps = g.pipe("attn_score", &[])?;
                let push = Push::new()
                    .p(b.q.addr)
                    .p(b.tab.addr)
                    .p(sb.m1.addr)
                    .p(sb.m2.addr)
                    .p(sb.m3.addr)
                    .p(sb.score.addr)
                    .p(k.tick)
                    .u(sb.method)
                    .u(hp.extent as u32)
                    .u(sb.unit32)
                    .u(if sb.donor == 0xFFFFFFFF { 0 } else { (sb.donor & 7) * 8 })
                    .f(1.0 / (hp.hd as f32).sqrt());
                rec.dispatch(g, &ps, &push, (sgs, k.n as u32, 1));
                let pt = g.pipe("attn_topk", &[])?;
                let push = Push::new().p(sb.score.addr).p(sb.mask.addr).p(k.tick).u(sb.frac_bits).u(sb.method).u(sb.unit32).u(sb.donor);
                rec.dispatch(g, &pt, &push, (64, k.n as u32, 1));
                spm |= 1;
            } else if sb.donor != 0xFFFFFFFF {
                unreachable!()
            } else {
                // oracle with a host mask: the masks already cover the row (written right before this step)
                spm |= 1;
            }
            if sb.bg && !sb.mass {
                // bg's extra partial chunk rides the widened merge stride, which only exists with selection on
                let pb = g.pipe("attn_bg", &[])?;
                let push = Push::new().p(sb.score.addr).p(sb.mask.addr).p(sb.m1.addr).p(b.part.addr).p(k.tick).u(sb.method).u(sb.unit32);
                rec.dispatch(g, &pb, &push, (64, k.n as u32, 1));
            }
        }
        // L-017 / L-017b: the trained QSA indexer's own select chain (full slot, decode batch, rows <=
        // SPARSE_ROWS): per-row query, per-block scores (sink/local +1e6), deterministic histogram top-K
        // emitting the compact sel[] block-id list. L-017b: qsa_mask + the attn3 whole-context spm scan
        // are GONE - attn_qsa gathers exactly the sel blocks directly (grid fixed per visit, depth-
        // independent), so this visit writes no mask and sets no spm bit (an AUX_NO_ATTN3 debug run
        // simply falls back to dense attn2 over the selected slot).
        // L-021b: `qsa_chain` is false for armed batches below 4*kblk keys: the block-key append above
        // still runs (so qsa_frontier stays seamless past the boundary), but score/select/gather are
        // skipped and dense attn3 reads the whole bounded context.
        let mut qattn = 0u32; // attn_qsa split count (0: this visit runs the dense attn3 path)
        let mut qsel = 0u64;
        let mut qcap = (0u32, 0u32); // (score capacity in blocks, per-layer gather budget nsel) for attn_qsa
        let mut qstride = 0u32; // sel row stride = max-layer budget Kmax (cfg.kblk; I4: the same word qsa_sel / qsa_union use)
        let mut qw = 1024u32;   // exact window (cfg.qw), also the attn_qsa(_u) QW spec constant
        let mut qwin = 0u32;    // window chunk count ceil((QW+31)/KMAX): window dispatch grid + merge fold term
        let mut qs_uhead = 0u64;
        let mut qunion = false;
        if let (Some(i), Some(qs)) = (qsa_full, c.qsa.as_ref()) {
            if k.qsa_chain && (!pf || k.spec == 2) && k.n <= QSA_ROWS {
                let ncap = k.n as u32;
                let qi = qs.qi.addr + (i as u64) * (QSA_ROWS as u64 * 512 * 4);
                let sco = qs.score.addr + (i as u64) * (QSA_ROWS as u64 * qs.nblk as u64 * 4);
                // qsa_q: raw GEMV, grid (16, 2, 1) = 32 workgroups x 16 slots/WG = 512 slots (RMS folded into qsa_score)
                // (P2 3b: with the epoch layout on, qsa_q rode epoch A above - see qchain)
                if !attn_ep {
                    let pq = g.pipe("qsa_q", &[i as u32])?;
                    for (row0, rows) in self.qsa_run_spans(m, k.n) {
                        let push = Push::new()
                            .p(nrm[0] + (row0 as u64) * (D as u64) * 4)
                            .p(qi + (row0 as u64) * 512 * 4).p(qs.w.addr).p(k.tick).u(rows);
                        rec.dispatch(g, &pq, &push, (16, 2, 1));
                    }
                }
                // CHERRY_QSA_EXCLUDE_QW (default ON): score / select skip the blocks below the
                // attn_qsa window boundary kme (qsa_score.comp / qsa_sel.comp EXQW spec constant);
                // QW (CHERRY_QSA_QW) rides as the third spec constant of both. Per-layer budget
                // (CHERRY_QSA_K_PER_LAYER): ki selects, cfg.kblk (= max) stays the sel row stride.
                let exq = crate::qsa::exclude_qw() as u32;
                let ki = qs.cfg.k[i as usize];
                qw = qs.cfg.qw;
                qwin = (qw + 31).div_ceil(qsa_kmax());
                debug_assert!(ki >= 1 && ki <= qs.cfg.kblk, "per-layer K {ki} must fit the sel stride {}", qs.cfg.kblk);
                let ps = g.pipe("qsa_score", &[i as u32, exq, qw])?;
                let push = Push::new().p(qi).p(qs.kc.addr).p(qs.w.addr).p(sco).p(k.tick).u(qs.nblk).u(qs.cfg.sink).u(qs.cfg.local).u(ncap);
                // ROI #4: bounded grid per row; the shader strides its block loop by gl_NumWorkGroups.x,
                // so this depth-independent grid covers any context in ceil(nblk / (nx*256)) waves.
                let nx = qs.nblk.div_ceil(256).min(qsa_score_wgs()).max(1);
                rec.dispatch(g, &ps, &push, (nx, k.n as u32, 1));
                let pl = g.pipe("qsa_sel", &[i as u32, exq, qw])?;
                let push = Push::new().p(sco).p(qs.sel.addr).p(k.tick).u(qs.nblk).u(ki).u(qs.cfg.kblk).u(i as u32).u(ncap);
                assert_eq!(push.0.len(), 44, "qsa_sel push layout");
                rec.dispatch(g, &pl, &push, (k.n as u32, 1, 1));
                // L-041b: the block-cache pass for this visit (qsa_cache.glsl). enq resolves tag hits in
                // place (row-clock stamp bump, no chain) and links only real misses; for the first miss of
                // each set it reserves one slot in the compact dirty-set worklist and lifts ctl.args.x.
                // fill is a dispatch_indirect on that worklist: ONE WG per dirty set, ZERO WGs on a warm
                // visit, and WG 0 restores the ctl rest state for the next visit. Both dispatches sit
                // OUTSIDE any group, so Rec::dispatch / dispatch_indirect put a full device barrier on
                // each: sel -> enq read, enq worklist / payload -> fill read and indirect-args fetch
                // (INDIRECT_COMMAND_READ / DRAW_INDIRECT are covered by Rec::sync, no extra rec.barrier
                // unlike the grouped qsa_union site), fill payload / tag -> attn tag lookup. Never group
                // them with each other or with the attn dispatches (device scope).
                if let Some(qc) = qs.qcache.as_ref() {
                    // tile-0 exclusion (spec 5.1): if EITHER plane of this visit's full slot is
                    // KVarN, tile 0 of the pair is tail-pinned and its pool cells were never
                    // written - block b < 32 must not request for BOTH planes (the fill writes a
                    // whole 2-plane line; a mixed KQ<12 / VQ>=12 recipe with b < 32 would pack a
                    // garbage V plane). Tags stay self-authoritative for the attn-side KQ guard.
                    let kvarn = (c.kvf.kfull[i] >= 12 || c.kvf.vfull[i] >= 12) as u32;
                    let pqc = g.pipe("qsa_cache_enq", &[exq, qw, kvarn])?;
                    let pushq = Push::new()
                        .p(qs.sel.addr)
                        .p(qc.req.addr)
                        .p(qc.head.addr)
                        .p(qc.ctl.addr)
                        .p(qc.meta.addr)
                        .p(k.tick)
                        .p(c.sealed.addr)
                        .p(qc.stats.addr)
                        .u(qs.nblk)
                        .u(qs.cfg.kblk)
                        .u(ki)
                        .u(i as u32)
                        .u(ncap)
                        .u(qc.sets);
                    assert_eq!(pushq.0.len(), 88, "qsa_cache_enq push layout");
                    rec.dispatch(g, &pqc, &pushq, (((k.n as u32) * ki).div_ceil(256), 1, 1));
                    let pcf = g.pipe("qsa_cache_fill", &sp)?;
                    let pushf = Push::new()
                        .p(qc.req.addr)
                        .p(qc.head.addr)
                        .p(qc.meta.addr)
                        .p(qc.data.addr)
                        .p(qc.ctl.addr)
                        .p(k.tick)
                        .p(c.sealed.addr)
                        .p(base)
                        .p(c.page_bytes as u64)
                        .p(so)
                        .p(qc.stats.addr)
                        .u(qc.sets)
                        .u(qs.nblk)
                        .u(i as u32);
                    assert_eq!(pushf.0.len(), 100, "qsa_cache_fill push layout");
                    rec.dispatch_indirect(g, &pcf, &pushf, &qc.args);
                }
                qsel = qs.sel.addr;
                qs_uhead = qs.uhead.addr;
                qstride = qs.cfg.kblk;
                qcap = (qs.nblk, ki);
                qunion = k.qsa_union && (!pf || k.spec == 2);
                if qunion {
                    debug_assert!(k.n <= QSA_ROWS, "QSA union rings cover {} rows", QSA_ROWS);
                    let wide = k.qsa_union8;
                    let eff_nblk = if wide { qs.nblk.min(32768) } else { qs.nblk };
                    let nch_cap = qsa_union_cap(ki, qw) as u32;
                    let uhead_run = crate::qsa::uhead_bytes(qs.cfg.kblk) as u64;
                    let runs = self.qsa_run_spans(m, k.n);
                    debug_assert!(runs.len() <= QSA_RUNS && runs.iter().all(|&(_, r)| r >= 2 && r <= 8),
                        "union runs {runs:?} outside 2..=8 rows");
                    // sel -> ascending union blocks with row masks -> indirect args, ONE region
                    // per run. The explicit barrier protects INDIRECT_COMMAND_READ for all runs.
                    let pu = g.pipe(if wide { "qsa_union8" } else { "qsa_union" }, &[])?;
                    for &(row0, rows) in &runs {
                        let qa = qs.qargs.sub(row0 as usize * 12, 12);
                        let mut pushu = Push::new()
                            .p(qs.sel.addr).p(qs.uhead.addr + row0 as u64 * uhead_run).p(qa.addr).p(k.tick)
                            .u(eff_nblk).u(qs.cfg.kblk).u(ki).u(i as u32).u(rows);
                        if wide {
                            pushu = pushu.u(row0);
                            assert_eq!(pushu.0.len(), 56, "qsa_union8 push layout");
                        } else {
                            assert_eq!(pushu.0.len(), 52, "qsa_union push layout");
                        }
                        rec.dispatch(g, &pu, &pushu, (1, 1, 1));
                    }
                    rec.barrier(g);
                    let pua = g.pipe("attn_qsa_u", &[sp[0], sp[1], sp[2], sp[3], 32, 4, qw, qc_on, qc_sets, qc_slo, qc_shi])?;
                    for &(row0, rows) in &runs {
                        let qa = qs.qargs.sub(row0 as usize * 12, 12);
                        let pusha = Push::new()
                            .p(b.q.addr).p(b.tab.addr).p(b.bkv.addr).p(base).p(b.part.addr)
                            .p(k.tick).p(c.tail.addr).p(c.page_bytes as u64).p(so)
                            .p(c.sealed.addr).p(qsel).p(qs.uhead.addr + row0 as u64 * uhead_run)
                            .p(qcm).p(qcd)
                            .u(NMAX as u32).u(slot).u(40).u(RING as u32).u(eff_nblk).u(0).u(nch_cap)
                            .u(hp.extent as u32).u(c.tail_cap as u32)
                            .u(if ts == usize::MAX { 0 } else { ts as u32 })
                            .u((c.kvf.ntslots() * 2 * c.tail_cap * 2048) as u32)
                            .u(rows).u(row0).f(1.0 / (hp.hd as f32).sqrt());
                        assert_eq!(pusha.0.len(), 168, "attn_qsa_u push layout");
                        rec.dispatch_indirect(g, &pua, &pusha, &qa);
                    }
                    qattn = nch_cap;
                } else {
                    // per-row gather: worst-case keys = 4*min(nsel, nblk) + window (QW + 31 max)
                    let kmax = qsa_kmax();
                    qattn = (4 * ki.min(qs.nblk) + qw + 31 + kmax - 1) / kmax;
                }
            }
        }
        let p = g.pipe("attn2", &sp)?;
        let push = Push::new()
            .p(b.q.addr)
            .p(b.tab.addr)
            .p(b.bkv.addr)
            .p(base)
            .p(b.part.addr)
            .p(k.tick)
            .p(c.tail.addr)
            .p(c.page_bytes as u64)
            .p(so)
            .p(c.sealed.addr)
            .u(NMAX as u32)
            .u(kind)
            .u(slot)
            .u(40)
            .u(RING as u32)
            .u(window)
            .u(hp.extent as u32)
            .u(which)
            .u(c.tail_cap as u32)
            .u(if ts == usize::MAX { 0 } else { ts as u32 })
            .u((c.kvf.ntslots() * 2 * c.tail_cap * 2048) as u32)
            .f(1.0 / (hp.hd as f32).sqrt())
            // L-009: attn3 sparse fields (unused by attn2): mask, exact-mass dump buffer, spm bits.
            .p(spv.map_or(0, |sb| sb.mask.addr))
            .p(spv.filter(|sb| sb.mass).map_or(0, |sb| sb.mass_buf.addr))
            .u(spm);
        // the commit writes cache cells >= each row's base; attention reads cells < base and the batch planes. Ring
        // cells alias every RING positions, so for sliding-window slots only small batches may skip the barrier.
        if kind == 0 || k.n + 1024 <= RING {
            rec.group_begin_t("L1152");
        }
        if pf {
            // prefill: tiles of 21 rows read each key once per tile (attn2 reads it once per row)
            // wave 7: the f16 attn_pf tile (L-020a5 staging) is wave32-safe (0 / 3,211,264 bit-diffs on the
            // 6900 XT) and 1.208x @ 4k / 1.188x @ 16k on pipe_w32; FP16 = 0 keeps wave64 (faster there).
            // CHERRY_ATTN_PF_W64=1 forces the wave64 twin for a clean A/B.
            let pf16 = attn_pf_f16_eff(k.spec);
            let pspec = [sp[0], sp[1], sp[2], sp[3], pf16, src32 as u32];
            let pp = if pf16 != 0 && g.supports_w32() && std::env::var("CHERRY_ATTN_PF_W64").is_err() {
                g.pipe_w32("attn_pf", &pspec)?
            } else {
                g.pipe("attn_pf", &pspec)?
            };

            let pushp = Push::new()
                .p(b.q.addr)
                .p(b.r.addr)
                .p(b.bkv.addr)
                .p(base)
                .p(b.part.addr)
                .p(k.tick)
                .p(b.sink.addr)
                .p(lw.get("attn_rel_bias.weight").addr)
                .p(c.tail.addr)
                .p(c.page_bytes as u64)
                .p(so)
                .p(c.sealed.addr)
                .u(NMAX as u32)
                .u(kind)
                .u(slot)
                .u(40)
                .u(RING as u32)
                .u(window)
                .u(hp.extent as u32)
                .u(which)
                .u(c.tail_cap as u32)
                .u(if ts == usize::MAX { 0 } else { ts as u32 })
                .u((c.kvf.ntslots() * 2 * c.tail_cap * 2048) as u32)
                .f(1.0 / (hp.hd as f32).sqrt())
                // ROI #7: the f32 k/v rows for the SRC32 batch branch (dead otherwise).
                .p(b.k.addr)
                .p(b.v.addr);
            assert_eq!(pushp.0.len(), 160, "attn_pf push layout");
            // L-022: split the full-attention key range for ALL formats past the TDR threshold
            // (KVarN keeps its unconditional L-020a split). attn_chunk bounds one dispatch to ck
            // keys and caps nch by PART_BYTES (n=1024 -> <= 5, n=512 -> <= 10 chunks); attn_merge
            // folds the partials. SWA visits (which = 1) stay unsplit: each row's lo differs across
            // a prefill batch, so a z-window keyed off the segment's klo would not line up with
            // merge's per-row chunk slots (L-020a's exactness condition is window = 0).
            let gz = if which == 0 && (sp[0] >= 12 || k.maxkeys.0 as usize > ATTN_PF_SPLIT_FROM) {
                attn_tick_chunk(k.n, k.spec, k.maxkeys, 0).1 as u32
            } else {
                1
            };
            rec.dispatch(g, &pp, &pushp, (k.n.div_ceil(21) as u32, 8, gz));
        } else if qattn != 0 {
            // L-017b: grid (splits, 8 kv heads, rows) is fixed per visit; partials land in the attn3 part layout
            // with nch = splits, folded by attn_qsa_merge. KQ/VQ/KVB/VVB specs as attn3;
            // KMAX = qsa_kmax() keys (256 or 512, one source of truth for grid + spec + merge fold).
            // L-020a4: the push grows the attn3-compatible tail / seal fields (the kernel decodes KVarN
            // pool tiles + the bf16 tail ring), field order identical to attn2 / attn3 up to `sealed`,
            // then `sel` and the QSA budget fields.
            let qsa_push = |kstride: u32, nsel: u32, nch: u32, uhead: u64| {
                let push = Push::new()
                    .p(b.q.addr)
                    .p(b.tab.addr)
                    .p(b.bkv.addr)
                    .p(base)
                    .p(b.part.addr)
                    .p(k.tick)
                    .p(c.tail.addr)
                    .p(c.page_bytes as u64)
                    .p(so)
                    .p(c.sealed.addr)
                    .p(qsel)
                    .p(qcm)
                    .p(qcd)
                    .u(NMAX as u32)
                    .u(slot)
                    .u(40)
                    .u(RING as u32)
                    .u(qcap.0)
                    .u(kstride)
                    .u(nsel)
                    .u(nch)
                    .u(hp.extent as u32)
                    .u(c.tail_cap as u32)
                    .u(if ts == usize::MAX { 0 } else { ts as u32 })
                    .u((c.kvf.ntslots() * 2 * c.tail_cap * 2048) as u32)
                    .f(1.0 / (hp.hd as f32).sqrt())
                    .u(0) // pad: keeps uhead 8-byte aligned
                    .p(uhead);
                assert_eq!(push.0.len(), 168, "attn_qsa push layout");
                push
            };
            assert!(qattn <= 1024, "qsa split count {qattn} exceeds 1024");
            assert!((qattn as usize) * 8 * 392 * 4 * k.n <= PART_BYTES,
                    "qsa split partials {} B exceed PART_BYTES {}", (qattn as usize) * 8 * 392 * 4 * k.n, PART_BYTES);
            // ROI #11: QLOAD rides spec id 11 (boot-time only); KMAX is always qsa_kmax() (ROI #9).
            let qsa_uhead_spec = c.qsa.as_ref().map_or(0u32, |q| crate::qsa::uhead_bytes(q.cfg.kblk) as u32);
            let pq = g.pipe("attn_qsa", &[sp[0], sp[1], sp[2], sp[3], qsa_kmax(), 4, qw, qc_on, qc_sets, qc_slo, qc_shi, qsa_load_opt(), qsa_uhead_spec])?;
            if qunion {
                // kstride = 0 selects exactly the recent window; uhead supplies its nu chunk offset.
                let pushw = qsa_push(0, 0, qattn, qs_uhead);
                rec.dispatch(g, &pq, &pushw, (qwin, 8, k.n as u32));
            } else {
                let pushq = qsa_push(qstride, qcap.1, qattn, 0u64);
                rec.dispatch(g, &pq, &pushq, (qattn, 8, k.n as u32));
            }
        } else if !self.emu && std::env::var("AUX_NO_ATTN3").is_err() {
            // decode: a key per thread, K rows read whole (attn2 splits a key over 16 lanes)
            // shared arrays sized for the largest chunk this batch size can produce at the longest context
            // L-007: the arrays (S / VAD / VSC) only need the largest chunk this visit can dispatch, and acc2
            // the card's subgroup count - attn3's LDS decides the small-context occupancy (depth-0 A/B, LOG L-007)
            debug_assert!(k.n <= 16, "attn3 KMAX sizing requires a decode-sized batch");
            let ck = attn_chunk(k.n, MAXPAGES * 256, if which == 0 { ckf_min() } else { 256 }).0;
            let want = if which == 0 { k.maxkeys.0 as usize } else { k.maxkeys.1 as usize };
            let kmax = if want == 0 { ck } else { ck.min(want) }.next_power_of_two().clamp(256, 1024);
            // ids 0..3 formats, 4 KMAX, 5 NSUB; id 6 QGRAN=3 explicit so id 7 MLP lands correctly (ROI #6).
            // ROI #20: QB = constant_id 8 and TAB = constant_id 9 (7 is MLP). Both 0 keeps the old
            // pipeline byte-identical; both 1 selects the fused Q-clip + inline-bias body.
            let spec3: Vec<u32> = if afuse {
                vec![sp[0], sp[1], sp[2], sp[3], kmax as u32, 4, 3, attn3_mlp(), 1, 1]
            } else {
                vec![sp[0], sp[1], sp[2], sp[3], kmax as u32, 4, 3, attn3_mlp()]
            };
            let p3 = g.pipe("attn3", &spec3)?;
            let push = if afuse {
                // raw R (q rides p.q), clip scales, relb / sink, qkvr hyper-parameters. The
                // recorded CB freezes these like attn_qsa's push; all are constant per replay key.
                let p = push
                    .p(b.r.addr)
                    .p(lw.get("attn_q_clip.weight").addr)
                    .p(lw.get("attn_rel_clip.weight").addr)
                    .p(lw.get("attn_rel_bias.weight").addr)
                    .p(b.sink.addr)
                    .f(hp.qk_clip)
                    .f(hp.rel_clip)
                    .f(hp.log_alpha)
                    .f(hp.log_floor)
                    .u(full as u32)
                    .u(rot);
                assert_eq!(p.0.len(), 216, "fused attn3 push layout");
                p
            } else {
                assert_eq!(push.0.len(), 148, "attn3 push layout");
                push
            };
            assert!(push.0.len() <= 256, "attn3 push exceeds the 256 B layout");
            rec.dispatch_indirect(g, &p3, &push, &c.mb[m].tick.sub(if which == 0 { 32 } else { 48 }, 12));
        } else {
            rec.dispatch_indirect(g, &p, &push, &c.mb[m].tick.sub(if which == 0 { 32 } else { 48 }, 12));
        }
        if ts == usize::MAX {
            // ROI #7: SRC32 quantizes from the f32 rows (id 4). KVarN pools never reach here
            // (tslot != usize::MAX), so the sealed-cell / spec=2 contract is untouched.
            let pc = g.pipe("kv_commit", &[sp[0], sp[1], sp[2], sp[3], src32 as u32])?;
            let pushc = Push::new().p(b.bkv.addr).p(base).p(k.tick).p(c.page_bytes as u64).p(so)
                .p(b.k.addr).p(b.v.addr).u(NMAX as u32).u(kind).u(slot).u(40).u(RING as u32);
            assert_eq!(pushc.0.len(), 76, "kv_commit push layout");
            rec.dispatch(g, &pc, &pushc, (k.n as u32, 1, 1));
        }
        rec.group_end(g);
        if qattn != 0 {
            // L-017b: the attn_qsa partials live in their own nch = qattn split space, not the tick's
            // dense (ck, nch) - fold them with the sink / gate logic of attn_merge in the _merge variant.
            let pm = g.pipe("attn_qsa_merge", &[c.qsa.as_ref().map_or(0u32, |q| crate::qsa::uhead_bytes(q.cfg.kblk) as u32)])?;
            let pushm = Push::new().p(b.part.addr).p(b.att.addr).p(k.tick).p(b.gte.addr)
                .p(if qunion { qs_uhead } else { 0u64 }).u(qattn).u(which).u(rot).u(qwin);
            assert_eq!(pushm.0.len(), 56, "attn_qsa_merge push layout");
            rec.dispatch(g, &pm, &pushm, (k.n as u32, 24, 1));
        } else {
            // ROI #3: one workgroup folds all three query heads of a kv head (grid (n, 8)); with C1
            // the shader skips the chunk reduction when the keyed tick proves one chunk covers the
            // whole visited range. Both spec constants are baked into the recorded pipeline.
            let (ckm, nchm) = attn_tick_chunk(k.n, k.spec, k.maxkeys, which);
            let mk = if which == 0 { k.maxkeys.0 } else { k.maxkeys.1 } as usize;
            let bgv: u32 = spv.filter(|s| s.bg && !s.mass).map_or(0, |_| 1);
            let c1: u32 = (merge_c1_on() && k.pf() && k.spec != 2 && k.chunk_keyed && ckm != 0 && nchm == 1 && ckm >= mk && bgv == 0) as u32;
            let g3h: u32 = (merge_3h(k) && !k.emu) as u32;
            // wave 7: attn_merge is wave32-safe (drops VGPRs 72 -> 64); CHERRY_ATTN_MERGE_W64=1 forces wave64
            let p = if g.supports_w32() && std::env::var("CHERRY_ATTN_MERGE_W64").is_err() {
                g.pipe_w32("attn_merge", &[g3h, c1])?
            } else {
                g.pipe("attn_merge", &[g3h, c1])?
            };
            // ROI #17b: emit o's Q8_1 input here when the strict toggle is on and o would otherwise
            // re-quantize in mmv_l_q4. The dedicated region starts after every q4_pf/x_quant_pf region
            // (Q4_PF_MAX bytes); the post-attention group_end above covers the WAR against its readers.
            if merge_xq_o_on() {
                let ot = lw.get("attn_output.weight");
                let q4_ok = !k.pf() && !(k.n >= 2 && pf_fam("dense")) && !k.emu && !self.prof
                    && (1..=8).contains(&k.n) && ot.rows() >= 512
                    && (ot.fmt == 2 && mmv7_q8_dot4() && ot.k() % 32 == 0
                        || matches!(ot.fmt, 4 | 5) && mmv7_q56_dot4() && ot.k() % 256 == 0
                        || ot.fmt == 3 && mmv7_q4_dot4() && ot.k() % 256 == 0);
                if q4_ok {
                    xq_o = b.xq.addr + Q4_PF_MAX as u64;
                }
            }
            let o_blocks = 3072usize / 32;
            if xq_o != 0 {
                assert!(Q4_PF_MAX + k.n * o_blocks * 40 <= b.xq.bytes, "attn_merge xq_o region overflow");
            }
            // This dispatch is outside any group: Rec::dispatch already emits the single full
            // barrier owed to o's dot4 reader. Do not add a second rec.barrier here (it was a no-op
            // on the pending flag, but implied a barrier the dispatch had already emitted).
            let push = Push::new().p(b.part.addr).p(b.att.addr).p(k.tick).p(b.gte.addr)
                .u(window).u(which).u(rot).u(bgv)
                .p(xq_o).u(o_blocks as u32);
            assert_eq!(push.0.len(), 60, "attn_merge push layout");
            rec.dispatch(g, &p, &push, (k.n as u32, if g3h != 0 { 8 } else { 24 }, 1));
        }

        }
        // output projection (the gate is applied in attn_merge); post-attention convolution into the residual: the
        // first layer of a block starts a new stream (its input joins the blocks), the others add to it
        // rt3 M4: on prefill visits mmv_l/_prexq delegate through pf_gemm_route to gemm_inner, so
        // the K=3072 XQ2 plane and REGX bit 24 really fire here; only decode uses the dot4 body.
        if xq_o != 0 {
            k.mmv_l_prexq(rec, lw.get("attn_output.weight"), b.att.addr, b.opre.addr, false, "o", xq_o)?;
        } else {
            k.mmv_l(rec, lw.get("attn_output.weight"), b.att.addr, b.opre.addr, false, "o")?;
        }
        let start = v.ip % hp.block == 0;
        if start {
            k.copy(rec, &b.x, &mbb.b[v.ip / 6], D);
        }
        // Decode P0: on eligible shapes no conv dispatch here - the FFN depth mix below (the next and
        // only reader of b.x) carries it as a PendingConv and runs mix_a_conv instead of mix_a. If
        // `start`, the b.x -> block copy above still precedes the conv, and `acc` is false, matching
        // the conv this replaces.
        let ci = ConvIn { acc: !start, comb: None };
        let pw = lw.get("attn_post_conv.weight").addr;
        let fconv = fuse.then(|| PendingConv { v: *v, x: b.opre.addr, y: b.x.addr, w: pw, ci, coff: 2048, norm: 1.0 / 5f32.sqrt() });
        if fconv.is_none() {
            self.conv(k, rec, v, b.opre.addr, b.x.addr, pw, 0, D, 2048, 1.0 / 5f32.sqrt(), ci)?;
        }

        // MoE
        // FFN input: depth mix, then the loop control (passes 2-3) or directly the norm
        let fnw = lw.get("ffn_norm.weight").addr;
        let fstates = [blocks_after.as_slice(), &[b.x.addr]].concat();
        if messages {
            k.mixes(rec, &[Mix { states: &fstates, q: lw.get("ffn_res_query.weight").addr, nq: 1, dst: b.mx.addr, ostride: NMAX * D, norm: None, conv: fconv }])?;
            self.controls(k, rec, lw, &[(3, b.mx.addr, msg(3), Some((b.xn.addr, fnw)))], None)?;
        } else {
            k.mixes(rec, &[Mix { states: &fstates, q: lw.get("ffn_res_query.weight").addr, nq: 1, dst: b.xn.addr, ostride: NMAX * D, norm: Some(([fnw; 3], hp.eps)), conv: fconv }])?;
        }
        if !skip("moe") {
        let prefill = (k.pf() || k.n >= 2 && pf_fam("moe")) && !self.emu;
        // batched decode (2+ rows): experts grouped by moe_route, each expert decoded once for its rows (mmv7 MOE).
        // ON by default on cherry (L-011, G3 campaign green: deterministic + bit-clean across fresh processes);
        // `CHERRY_MOE7=0` opts out (old `AUX_MOE7` kept). On aux1 this path gave nondeterministic, sometimes wrong
        // results (G3 dlogit up to 32, KL 0.22 on multi-row batches); cause open (aux LOG L-020).
        // L-012: a speculative verify batch (spec 2) runs the ungrouped per-row experts, like the dense mmv_l
        // per-row chunking above: the grouped kernel sums the routed experts in a different order than one-row
        // decoding, and a verify row that is not bit-identical to the solo step's row flips argmax near ties
        // (spec-check widths 0,3 on deep.tokens: 2/64 positions). Measured cost of the exemption: zero at the
        // verify shapes (W=3 greedy stream 14.2 ms/step ungrouped vs 16.2 grouped) - genuine multi-request
        // decode batches keep the grouped path.
        let grouped = !prefill && k.n >= 2 && k.spec != 2 && !self.emu
            && [std::env::var("CHERRY_MOE7"), std::env::var("AUX_MOE7")].iter().flatten().all(|v| v != "0");
        // a repacked gate_up decodes only on mmv6: the batched-decode mmv7 path has no IQ2/IQ3 branch at all,
        // so the grouped arm keeps the down projection and gate_up runs the (bit-identical) per-row mmv6
        let soa_gu = lw.get("ffn_gate_up_exps.weight").soa.is_some();
        let (g_gu, g_dn) = (grouped && !soa_gu, grouped);
        // P5 §5.3: bit-exact expert weight dedup for the ungrouped 2..=8-row path (spec verify, multi-row
        // decode without mmv7): router_dedup replaces the router.comp tail and builds the worklist; the NVFP4
        // gemm_down dispatch consumes it via mmv6_moe_dedup. router_fused (arms bit 0) owns the router when on.
        let dedup = moe_dedup_on() && !self.emu && !prefill && !grouped && k.arms & 1 == 0 && (2..=8).contains(&k.n);
        // Tier 2 ROI #11: four rows per wave64 router workgroup. The arm bit is computed from the
        // same boot-frozen toggle in `arms_for`, so a cached CB can never mix router shapes.
        let router_mrow = pf_router_mrow() && k.arms & ARM_PF_ROUTER_MROW != 0
            && k.pf() && k.spec != 2 && !self.emu && !self.prof && !dedup
            && g.wave64 && hp.n_exp == 128 && hp.top_k == 8;
        // Single source of truth: the router_dedup push below and the mmv6_dedup_down /
        // mmv6_dedup_gate_up specs must carry the SAME MAXR (all read dedup_maxr(), flat unless
        // CHERRY_MOE_DEDUP_MAXR pins it), or an item split at one granularity is consumed at
        // another (lost or idle pairs).
        let maxr = if dedup { dedup_maxr() } else { DEDUP_MAXR };
        if dedup {
            // shader_audit.md finding 2: the host contract router_dedup.compile assumes (ne = 128 lane count,
            // top_id[16], pairs <= 64 items/list, maxr in {4, 8} splits)
            assert!(hp.n_exp == 128 && hp.top_k <= 16 && k.n * hp.top_k <= 64 && (maxr == 4 || maxr == 8), "router_dedup host contract");
        }
        // §2 (spec 2026-11-30): router_dedup's Phase 3 emits the exact moe_pair_order permutation into
        // ids[64..64+pairs] for free, so the ungrouped DIRECT dispatches (mmv_moe / mmv_moe_situ) run SORTED
        // with zero extra dispatches and the tuned choice untouched (mmv6 3408: flags 4 = UNR=1 + WAVES 8).
        // Default ON with dedup; `CHERRY_MOE_DEDUP_SORT=0` keeps the old grid.z order (and the L-025 pass
        // below, if CHERRY_MOE_SORTED=1) for a clean full-model verify A/B.
        let dedup_sorted = dedup && moe_dedup_sort();
        if k.arms & ARM_ROUTER_GEMV1 != 0 {
            // ROI #16: one dispatch = the n=1 mmv F32 GEMV + router.comp's max8 tail. rdone is
            // zeroed inside the CB (replay-safe), never on the host between record and replay.
            let rt = lw.get("ffn_gate_inp.weight");
            let rp = g.pipe("router_gemv1", &[])?;
            rec.fill(g, &b.rdone, 4, 0);
            let push = Push::new()
                .p(rt.addr).p(b.xn.addr).p(b.rlog.addr)
                .p(lw.get("exp_probs_b.bias").addr).p(b.ids.addr).p(b.rw.addr)
                .p(b.rdone.addr).p(k.tick).p(b.tabs.addr)
                .u(rt.row_bytes as u32).u(hp.n_exp as u32).u(rt.k() as u32)
                .u(hp.top_k as u32).f(hp.wscale).f(1e-20).f(1.0).u(rt.rows() as u32);
            assert_eq!(push.0.len(), 104, "router_gemv1 push layout");
            ensure!(k.n == 1 && hp.n_exp == 128 && hp.top_k == 8 && rt.fmt == 0, "router_gemv1 contract");
            rec.tag = Some("router_gemv1");
            rec.dispatch(g, &rp, &push, (rt.rows() as u32, 1, 1));
            rec.tag = None;
        } else if k.arms & 1 != 0 {
            // L-027: one dispatch = the exact mmv F32 router GEMV + the router.comp tail. rdone is
            // zeroed inside the CB so no stale relay count can elect a wrong workgroup.
            let rt = lw.get("ffn_gate_inp.weight");
            let rnb = k.n.next_power_of_two() as u32;
            let rp = g.pipe("router_fused", &[rnb])?;
            rec.fill(g, &b.rdone, 4, 0);
            let push = Push::new()
                .p(rt.addr)
                .p(b.xn.addr)
                .p(b.rlog.addr)
                .p(lw.get("exp_probs_b.bias").addr)
                .p(b.ids.addr)
                .p(b.rw.addr)
                .p(b.rdone.addr)
                .p(k.tick)
                .p(b.tabs.addr)
                .u(rt.row_bytes as u32)
                .u(hp.n_exp as u32)
                .u(rt.k() as u32)
                .u(hp.top_k as u32)
                .f(hp.wscale)
                .f(1e-20)
                .f(1.0)
                .u(rt.rows() as u32);
            assert_eq!(push.0.len(), 104, "router_fused push layout");
            rec.dispatch(g, &rp, &push, (rt.rows() as u32, 1, 1));
        } else {
        k.mmv_l(rec, lw.get("ffn_gate_inp.weight"), b.xn.addr, b.rlog.addr, false, "router")?;
        if dedup {
            // P5 §5.3: router.comp's exact tail (bit-identical ids / rw) plus the dedup worklist, built by the
            // closing workgroup of the relay. Grid.x is exactly n (audit finding 1: extra y/z workgroups race
            // the table build). Phase 3 additionally mirrors the sorted pair stream into ids[64..] (§2).
            // The mmv6_moe_dedup dispatches are DIRECT fixed grids now, so the indirect-args race that made
            // the full barrier below mandatory is gone; in-CB dispatch ordering already covers the shader ->
            // shader GU32 reads of the table (exactly how router -> mmv6 ids reads work every pass). The
            // barrier is kept pending the full-model A/B (zero measured risk either way; drop it with the
            // last indirect consumer's legacy once the win is banked).
            let tgu = lw.get("ffn_gate_up_exps.weight");
            let tdn = lw.get("ffn_down_exps.weight");
            // SITU = 1: a wave covers RPW/2 gate/up rows (M = ff); SITU = 0: RPW down rows (M = D)
            let gx_gu = hp.ff.div_ceil((gpu::mmv6_rpw(tgu.fmt, tgu.k()) / 2) * DEDUP_WAVES_GU as usize) as u32;
            let gx_dn = tdn.rows().div_ceil(gpu::mmv6_rpw(tdn.fmt, tdn.k()) * DEDUP_WAVES_DN as usize) as u32;
            let p = g.pipe("router_dedup", &[])?;
            let push = Push::new()
                .p(b.rlog.addr)
                .p(lw.get("exp_probs_b.bias").addr)
                .p(b.ids.addr)
                .p(b.rw.addr)
                .p(k.tick)
                .u(hp.n_exp as u32)
                .u(hp.top_k as u32)
                .f(hp.wscale)
                .f(1e-20)
                .p(b.dedup_items.addr)
                .p(b.dedup_items_dn.addr)
                .p(b.dedup_list.addr)
                .p(b.dedup_rdone.addr)
                .u(gx_gu)
                .u(gx_dn)
                .u(maxr);
            assert_eq!(push.0.len(), 100, "router_dedup push layout");
            rec.tag = Some("router_dedup");
            rec.dispatch(g, &p, &push, (k.n as u32, 1, 1));
            rec.tag = None;
            rec.barrier(g);
        } else if router_mrow {
            let p = g.pipe("router_mrow", &[])?;
            let push = Push::new()
                .p(b.rlog.addr).p(lw.get("exp_probs_b.bias").addr).p(b.ids.addr).p(b.rw.addr).p(k.tick)
                .u(hp.n_exp as u32).u(hp.top_k as u32).f(hp.wscale).f(1e-20);
            assert_eq!(push.0.len(), 56, "router_mrow push layout");
            rec.tag = Some("router_mrow");
            rec.dispatch(g, &p, &push, (k.n.div_ceil(4) as u32, 1, 1));
            rec.tag = None;
        } else {
        let p = g.pipe("router", &[])?;
        let push = Push::new()
            .p(b.rlog.addr)
            .p(lw.get("exp_probs_b.bias").addr)
            .p(b.ids.addr)
            .p(b.rw.addr)
            .p(k.tick)
            .u(hp.n_exp as u32)
            .u(hp.top_k as u32)
            .f(hp.wscale)
            .f(1e-20);
        rec.dispatch(g, &p, &push, (k.n as u32, 1, 1));
        }
        }
        // L-025: stream experts in stable ascending order for ungrouped mmv6 MoE (decode and spec=2 verify).
        // ids[64..64+pairs] is free scratch; mmv6's SORTED constant makes it read the permutation instead of
        // grid.z. No pair is dropped or duplicated and all destinations stay the same -> bit-identical output.
        // Skipped when the dedup router is on with CHERRY_MOE_DEDUP_SORT (the default): router_dedup's own
        // Phase 3 wrote the identical permutation this visit (§2), so the standalone pass is redundant.
        if !prefill && !grouped && !self.emu && (k.n * hp.top_k) <= 64 && moe_sorted() && !dedup_sorted {
            let pairs = (k.n * hp.top_k) as u32;
            let po = g.pipe("moe_pair_order", &[])?;
            let push = Push::new().p(b.ids.addr).u(pairs);
            rec.tag = Some("moe_pair_order");
            rec.dispatch(g, &po, &push, (1, 1, 1));
            rec.tag = None;
        }
        // L-030: only the ungrouped mmv6 MoE gate_up path fuses SiTU; prefill (gemm_moe), grouped decode
        // (mmv7_moe) and the down projection keep their current dispatches. Opt out with CHERRY_NO_SITU_FUSE=1.
        let mut situ_fused = false;
        // prefill wave 8: set when situ_q8.comp produced the down GEMM's XQ = 1 blocks this visit
        let mut dn_xq = false;
        // P5 §5.3 A/B: the dedup gate_up arm (IQ3_XXS fused SiTU; PAIR_N epilogue + UNR=1 + WAVES 8 +
        // direct grid: 1.02-1.03x vs sorted-direct 3408 at gate_up n=4, parity at n=8 - full-model A/B
        // still decides, opt-in) writes b.act directly, exactly like mmv_moe_situ - no b.gu round trip,
        // no situ dispatch.
        if dedup && moe_dedup_gu() && lw.get("ffn_gate_up_exps.weight").fmt == 9 {
            let gu = lw.get("ffn_gate_up_exps.weight");
            ensure!(!gu.soa.is_some_and(|s| s.c == SOA_BLOCK),
                "mmv6_dedup_gate_up: BSOA is unsupported (unset CHERRY_MOE_DEDUP_GU)");
            k.mmv6_dedup_gate_up(rec, gu, lw.opt("ffn_gate_up_exps.scale"), b.xn.addr, b.act.addr, hp.situ_beta, hp.situ_lb)?;
            situ_fused = true;
        }
        if !situ_fused && !prefill && !grouped && !self.emu && situ_fuse_on() {
            situ_fused = k.mmv_moe_situ(rec, lw.get("ffn_gate_up_exps.weight"), lw.opt("ffn_gate_up_exps.scale"), b.xn.addr, hp.top_k as u32, b.act.addr, hp.situ_beta, hp.situ_lb, dedup_sorted)?;
        }
        // ROI #19: per-layer check (some layers have IQ2 gate_up or IQ4_NL down, which do not use IQ3/NVFP4 mmq);
        // !situ_fused keeps the two other act-writing epilogues (dedup / mmv6_situ) untouched.
        let gu_w = lw.get("ffn_gate_up_exps.weight");
        let dn_w = lw.get("ffn_down_exps.weight");
        let fuse_q8 = !situ_fused && Self::gu_fuse_q8_arm(&k)? && gu_fuse_q8_layer(gu_w, dn_w);
        if !situ_fused {
        if prefill {
            let gu = lw.get("ffn_gate_up_exps.weight");
            let dn = lw.get("ffn_down_exps.weight");
            // row tiles = M / the item-tile height gemm_moe dispatches with: 64 rows on the v5
            // RM = 4 tiles (wave 7 A256, TN128), 128 / 256 elsewhere (moe_gu_rows / moe_dn_rows).
            // The fused tile pairs 64 gate + 64 up rows per workgroup: ff / 64 tiles (18 at ff = 1152).
            let gu_tiles = if fuse_q8 { hp.ff.div_ceil(64) } else { (2 * hp.ff).div_ceil(moe_gu_rows(gu, k.arms)) };
            assert!(!fuse_q8 || gu_tiles == 18, "gu_fuse_q8: expected 18 row tiles");
            let dn_tiles = D.div_ceil(moe_dn_rows(dn, k.arms));
            k.moe_route(rec, gu_tiles as u32, dn_tiles as u32)?;
            if fuse_q8 {
                ensure!(hp.ff % 32 == 0 && hp.ff <= 2048, "gu_fuse_q8: ff geometry");
                ensure!(k.n * hp.top_k * (hp.ff / 32) * 40 <= b.act.bytes, "gu_fuse_q8: Q8_1 output exceeds b.act");
                ensure!(k.n * (gu.k() / 32) * 40 <= b.xq.bytes, "gu_fuse_q8: XQ input exceeds b.xq");
                // gate_up's XQ input: gemm_moe's own x_quant is bypassed by this dispatch.
                k.x_quant(rec, b.xn.addr, b.xq.addr, gu.k(), gu.k(), k.n as u32, 1, "x_quant")?;
                // FMT is the specialization key: the shader derives HALF_SCALE / SBB / RWW / APW / BPW
                // from it, so IQ2 (6/7/8) gets its own shorter superblock record and sign-grid staging.
                let spec = [gu.fmt, 1, 16, 4, 32, 1, wskip(),
                    if gu.soa.is_some_and(|s| s.c == SOA_BLOCK) { 0 } else { 1 }, 0, 1, gu.soa_flag()];
                let p = k.mmq_pipe("gemm_mmq_gu_q8", &spec)?;
                let push = Push::new()
                    .p(gu.addr).p(b.xq.addr).p(b.act.addr).p(k.tick).p(b.plist.addr).p(b.pitems.addr)
                    .p(lw.opt("ffn_gate_up_exps.scale").map_or(b.ones.addr, |s| s.addr)).p(b.tabs.addr)
                    .u(gu.row_bytes as u32).u(gu.k() as u32).u(hp.ff as u32).u(hp.top_k as u32)
                    .u(gu.k() as u32).u(hp.ff as u32).u(gu.expert_bytes as u32).u(hp.top_k as u32).u(0)
                    .soa(gu.soa).u(hp.ff as u32).f(hp.situ_beta).f(hp.situ_lb);
                assert_eq!(push.0.len(), 124, "gu_fuse_q8 push layout");
                rec.tag = Some("gemm_gu_situ_q8");
                rec.dispatch_indirect(g, &p, &push, &b.pitems.sub(4, 12));
                rec.tag = None;
                dn_xq = true;   // the fused epilogue already wrote the down GEMM's Q8_1 blocks to b.act
            } else {
                k.gemm_moe(rec, gu, lw.opt("ffn_gate_up_exps.scale"), b.xn.addr, hp.top_k as u32, b.gu.addr, false, b.xq.addr, k.arms, k.spec)?;
            }
        } else if g_gu || g_dn {
            k.moe_route_dec(rec, (2 * hp.ff).div_ceil(32) as u32, MOE7_ROWS)?;
            if g_gu {
                k.mmv7_moe(rec, lw.get("ffn_gate_up_exps.weight"), lw.opt("ffn_gate_up_exps.scale"), b.xn.addr, hp.top_k as u32, b.gu.addr, false)?;
            } else {
                k.mmv_moe(rec, lw.get("ffn_gate_up_exps.weight"), lw.opt("ffn_gate_up_exps.scale"), b.xn.addr, hp.top_k as u32, b.gu.addr, dedup_sorted)?;
            }
        } else {
            k.mmv_moe(rec, lw.get("ffn_gate_up_exps.weight"), lw.opt("ffn_gate_up_exps.scale"), b.xn.addr, hp.top_k as u32, b.gu.addr, dedup_sorted)?;
        }
        // Prefill wave 8: situ_q8.comp (fused SiTU + Q8_1, byte-identical to situ -> barrier -> the
        // x_quant gemm_moe(down) would run) replaces the pair on ONE dispatch. Gate: prefill, toggle
        // ON, and gemm_moe's own down-tile predicate (mmq_on(fmt) && tn in {64,128} && tx == 16 &&
        // mmq_xq()): a mismatch only forfeits the fusion (plain situ below, down quantizes on the fly
        // or reads f32 act - the assert in gemm_moe guards the reverse), never correctness. Geometry
        // gate: one wave64 workgroup covers 64 blocks of 32 lanes -> ff % 32 == 0 && ff <= 2048.
        // Every other situ consumer is untouched: decode mmv6 / grouped mmv7 still run the situ
        // dispatch below, the fused dedup / mmv6_situ epilogues write b.act directly (situ_fused),
        // and emu never sets `prefill`. b.act itself stays byte-identical on every non-fused path.
        if !fuse_q8 && prefill && situ_q8_on() && hp.ff % 32 == 0 && hp.ff <= 2048 && {
            let dn = lw.get("ffn_down_exps.weight");
            let (tn, tx, _tk) = moe_dn();
            mmq_on(dn.fmt) && (tn == 64 || tn == 128) && tx == 16 && mmq_xq()
        } {
            ensure!(
                k.n * hp.top_k * (hp.ff / 32) * 40 <= b.xq.bytes,
                "situ_q8: {} rows x ff {ff} exceed the xq buffer",
                k.n * hp.top_k,
                ff = hp.ff
            );
            let p = g.pipe("situ_q8", &[situ_q8_wgs()])?;
            let push = Push::new().p(b.gu.addr).p(b.xq.addr).p(k.tick).u(hp.ff as u32).u(hp.top_k as u32).f(hp.situ_beta).f(hp.situ_lb);
            assert_eq!(push.0.len(), 40, "situ_q8 push layout");
            rec.tag = Some("situ_q8");
            rec.dispatch(g, &p, &push, (1, (k.n * hp.top_k) as u32, 1));
            rec.tag = None;
            dn_xq = true;
        } else if !fuse_q8 {
            let p = g.pipe("situ", &[])?;
            let push = Push::new().p(b.gu.addr).p(b.act.addr).p(k.tick).u(hp.ff as u32).u(hp.top_k as u32).f(hp.situ_beta).f(hp.situ_lb);
            rec.dispatch(g, &p, &push, (hp.ff.div_ceil(256) as u32, (k.n * hp.top_k) as u32, 1));
        }
        }
        if prefill {
            // dn_xq: the XQ = 1 blocks already carry SiTU(act) - skip gemm_moe's internal x_quant
            k.gemm_moe(rec, lw.get("ffn_down_exps.weight"), lw.opt("ffn_down_exps.scale"), b.act.addr, 1, b.dn.addr, dn_xq, if fuse_q8 { b.act.addr } else { b.xq.addr }, k.arms, k.spec)?;
        } else if g_dn {
            k.mmv7_moe(rec, lw.get("ffn_down_exps.weight"), lw.opt("ffn_down_exps.scale"), b.act.addr, 1, b.dn.addr, true)?;
        } else if dedup && {
            let fmt_dn = lw.get("ffn_down_exps.weight").fmt;
            matches!(fmt_dn, 10 | 11) && (fmt_dn != 10 || moe_dedup_iq4nl())
        } {
            // P5 §5.3: NVFP4 + IQ4_NL down projection over the router_dedup worklist (bit-identical to
            // the mmv6 dispatch below; 2.17-2.23x cold-cache at 32/64 pairs on gfx1030, UNR=1 + W8 +
            // direct grid since 2026-11-30). IQ4_NL (fmt 10, coda layers; CHERRY_MOE_DEDUP_IQ4NL=0
            // opts out): same 648 B/row decode class and grid as NVFP4, no escale tensor -> b.ones,
            // unmeasured gain (kernel-kb only ever diffed fmt 10 for bit-exactness). Other formats
            // keep mmv_moe (sorted-direct under §2; the dedup kernel measured parity there for the
            // timed fmts, kernel-kb 2026-11-29): the sorted stream keeps their IC win too.
            k.mmv6_dedup_down(rec, lw.get("ffn_down_exps.weight"), lw.opt("ffn_down_exps.scale"), b.act.addr, b.dn.addr)?;
        } else {
            k.mmv_moe(rec, lw.get("ffn_down_exps.weight"), lw.opt("ffn_down_exps.scale"), b.act.addr, 1, b.dn.addr, dedup_sorted)?;
        }
        }
        // combine the routed outputs inside the post-FFN convolution, which adds into the residual.
        // Decode P0: the dispatch is deferred ACROSS visits - consumed by the next visit's am mix (or
        // the final depth mix); b.dn / b.rw are untouched until then (the next visit writes them
        // only after its attention-input mix), and every other reader of b.x flushes first (see
        // `record_into`).
        let ci = ConvIn { acc: true, comb: Some((b.dn.addr, b.rw.addr, hp.top_k as u32)) };
        if fuse {
            debug_assert!(pending.is_none(), "pending conv survived its consuming mix");
            *pending = Some(PendingConv { v: *v, x: b.dn.addr, y: b.x.addr, w: lw.get("ffn_post_conv.weight").addr, ci, coff: 2048 + D, norm: 1.0 / 5f32.sqrt() });
        } else {
            self.conv(k, rec, v, b.dn.addr, b.x.addr, lw.get("ffn_post_conv.weight").addr, 0, D, 2048 + D, 1.0 / 5f32.sqrt(), ci)?;
        }
        Ok(())
    }

    /// Decode P0: flush a deferred conv - dispatch the plain conv path (conv.comp mode 2 for the
    /// small batches the fusion runs on) before a reader of the residual (b.x) that is not the
    /// consuming `mix_a_conv` mix: tap capture, the pre_out / bank saves, the rq-less rmsnorm branch.
    fn flush_conv(&self, k: &K, rec: &mut Rec, pending: &mut Option<PendingConv>) -> Result<()> {
        match pending.take() {
            Some(pc) => self.conv(k, rec, &pc.v, pc.x, pc.y, pc.w, 0, D, pc.coff, pc.norm, pc.ci),
            None => Ok(()),
        }
    }

    /// Loop control gates: each (j, cur, msg, norm) is gate j (0 q, 1 k, 2 v, 3 ffn) on `cur` with message `msg`, in
    /// place, or with `norm` = (out, gain) RMS-normed into `out` (cur unchanged). Small batches run the controls' four
    /// stages side by side (one barrier per stage); larger ones one control after the other with scratch set 0.
    fn controls(&self, k: &K, rec: &mut Rec, lw: &crate::model::Layer, cs: &[(usize, u64, u64, Option<(u64, u64)>)], xq: Option<[u64; 3]>) -> Result<bool> {
        if skip("ctrl") {
            return Ok(false);
        }
        if cs.len() > 1 && k.n <= CTL_GROUP_ROWS {
            self.control_stages(k, rec, lw, cs, true, xq)
        } else {
            for c in cs {
                self.control_stages(k, rec, lw, std::slice::from_ref(c), false, None)?;
            }
            Ok(false)
        }
    }

    fn control_stages(&self, k: &K, rec: &mut Rec, lw: &crate::model::Layer, cs: &[(usize, u64, u64, Option<(u64, u64)>)], grouped: bool, xq: Option<[u64; 3]>) -> Result<bool> {
        let b = &k.c.bufs;
        let g = &k.c.g;
        let p = g.pipe("ctrl", &[])?;
        let set = |i: usize| -> &Ctl { &b.ctl[if grouped { i } else { 0 }] };
        let name = |j: usize| ["q", "k", "v", "ffn"][j];
        // L-005: the three grouped attention pre-norms share one ctrl mode-2 dispatch; when all three inputs are the
        // same buffer (the SWA loop slots) its rmsnorm is computed once and broadcast to the three cg buffers.
        let nc = cs.len();
        let batch3 = batch_norm() && grouped && nc == 3;
        // P1 wave-rich controls: ctrl_down_ks8 + ctrl_post_w4 replace both stages when every control has the
        // geometry the shaders hardcode (ctrl_down [64 x 2D] F32, gain / forget [D x 64] F32); the partial
        // buffer is cgate ([n][8][64] f32, Ctl::new floors it for n <= 16). Control sets arrive as the three
        // attention controls (grouped) or the single FFN control; decode wave 8 opens ks8 to nc == 1, so the
        // 24 single-control FFN visits per target pass run the wave-rich pair too. NOT bit-identical to the
        // mmv path (K split over 8 slices, fixed slice sum order; measured relL2 ~1e-7, n=1 vs n=4 bitwise):
        // gate values shift -> the committed stream re-baselines, spec-check must be re-recorded, not bit-diffed.
        let ks8_shape = |j: usize| {
            let t = lw.get(&format!("loop_{}_ctrl_down.weight", name(j)));
            let gn = lw.get(&format!("loop_{}_ctrl_gain.weight", name(j)));
            let fr = lw.get(&format!("loop_{}_ctrl_forget.weight", name(j)));
            t.fmt == 0 && t.row_bytes == t.k() * 4 && t.rows() == 64 && t.k() == 2 * D
                && gn.fmt == 0 && fr.fmt == 0 && gn.k() == 64 && fr.k() == 64
                && gn.rows() == D && fr.rows() == D
                && gn.row_bytes == 64 * 4 && fr.row_bytes == 64 * 4
        };
        let ks8 = ctrl_ks8_on()
            && (nc == 1 || batch3)
            && k.n <= 15
            && !k.pf()
            && !self.emu
            && !self.prof
            && std::env::var("CHERRY_NO_CTRL_POST").is_err()
            && cs.iter().all(|c| ks8_shape(c.0));
        // Tier 2 ROI #9: plain prefill uses the dense F32 GEMM for ctrl_down (the cap in
        // `gemm_inner` applies only to this 64-row / 2D shape) and, when the fused toggle is on,
        // one `gemm2_gf_post` dispatch for gain + forget + gate. Decode and spec=2 keep every current path.
        let pf_ctrl = k.pf() && spec_prefill(k.spec) && !self.emu && !self.prof && !skip("ctrl")
            && cs.iter().all(|c| ks8_shape(c.0));
        // L-069 Fusion A: boot-frozen strict opt-in, default ON, replay bit 15. It deliberately
        // omits `!self.prof` so AUX_PROF=1 can time the fused dispatch exactly.
        let pf_io = pf_ctrl_io_gate(k.pf(), k.spec, self.emu, skip("ctrl"), pf_ctrl_fuse_io())
            && cs.iter().all(|c| ks8_shape(c.0));
        // L-073 Target 1: same prefill-only boundary as Fusion A, but independent (bit 30).
        // The inv_rms-only ctrl pre-norm (modes 3/4) and the NORM gemm2 ctrl_down replace
        // the cg write + cg read pair without changing the GEMM tile or split-K order.
        let pf_norm = pf_ctrl_norm_gate(k.pf(), k.spec, self.emu, skip("ctrl"), pf_ctrl_norm_prologue())
            && cs.iter().all(|c| ks8_shape(c.0));
        if ks8 {
            for i in 0..nc {
                ensure!(set(i).cgate.bytes >= k.n * 64 * 8 * 4, "ctrl_ks8: cgate holds the [n][8][64] f32 partials");
            }
        }
        rec.group_begin_t("L1286");
        if batch3 {
            let same = cs[0].1 == cs[1].1 && cs[1].1 == cs[2].1;
            let push = Push::new()
                .p(cs[0].1)
                .p(cs[0].2)
                .p(set(0).cg.addr)
                .p(0)
                .p(0)
                .p(k.tick)
                .p(0)
                .p(0)
                .p(cs[1].1)
                .p(cs[2].1)
                .p(cs[1].2)
                .p(cs[2].2)
                .p(set(1).cg.addr)
                .p(set(2).cg.addr)
                .u(D as u32)
                .u(D as u32)
                .u(D as u32)
                .u(if pf_norm { 4 } else { 2 })
                .u(if same { 1 } else { 3 })
                .f(0.0);
            rec.dispatch(g, &p, &push, (k.n as u32, if same { 4 } else { 6 }, 1));
        } else {
            for (i, &(_, cur, msg, _)) in cs.iter().enumerate() {
                let c = set(i);
                let mode = if pf_norm { 3 } else { 0 };
                let push = Push::new().p(cur).p(msg).p(c.cg.addr).p(c.cgain.addr).p(c.cforget.addr).p(k.tick).p(cur).p(cur).p(0).p(0).p(0).p(0).p(0).p(0).u(D as u32).u(D as u32).u(D as u32).u(mode).u(1).f(0.0);
                // grid.y = 2: one workgroup per (row, half of the concat norm) — L-004
                rec.dispatch(g, &p, &push, (k.n as u32, 2, 1));
            }
        }
        rec.group_end(g);
        if ks8 {
            // ctrl_down_ks8: ctrl_down_packed's 128 B push verbatim (acc = 0), K split over grid.y = 8,
            // per-slice partials into cgate; ctrl_post_w4: ctrl_post_packed's 164 B push verbatim, the
            // 8 slices summed in fixed ascending order in the LDS cgate stage (deterministic cgate).
            let nb = k.n.next_power_of_two() as u32;
            // The shaders keep their 3-slot push layout; with a single control (the FFN gate) slots 1/2
            // repeat slot 0 and are never dereferenced (grid.z = nc selects the item). set(i) already
            // collapses to ctl[0] when !grouped, so all six scratch pointers land on one control set.
            let slots: [usize; 3] = [0, if nc > 1 { 1 } else { 0 }, if nc > 2 { 2 } else { 0 }];
            let w = |s: usize| lw.get(&format!("loop_{}_ctrl_down.weight", name(cs[slots[s]].0)));
            let pd = g.pipe("ctrl_down_ks8", &[nb])?;
            let push = Push::new()
                .p(w(0).addr).p(w(1).addr).p(w(2).addr)
                .p(set(slots[0]).cg.addr).p(set(slots[1]).cg.addr).p(set(slots[2]).cg.addr)
                .p(set(slots[0]).cgate.addr).p(set(slots[1]).cgate.addr).p(set(slots[2]).cgate.addr)
                .p(k.tick).p(b.tabs.addr)
                .u(w(0).row_bytes as u32).u(w(0).k() as u32).u(w(0).rows() as u32).u(k.n as u32)
                .u(w(0).k() as u32).u(w(0).rows() as u32).u(0).u(0).f(1.0).u(1);
            assert_eq!(push.0.len(), 128, "ctrl_down_ks8 push layout");
            rec.group_begin_t("ctrl_down_ks8");
            rec.dispatch(g, &pd, &push, (w(0).rows() as u32, 8, nc as u32));
            rec.group_end(g);
            let pp = g.pipe("ctrl_post_w4", &[])?;
            let gw = |s: usize| lw.get(&format!("loop_{}_ctrl_gain.weight", name(cs[slots[s]].0))).addr;
            let fw = |s: usize| lw.get(&format!("loop_{}_ctrl_forget.weight", name(cs[slots[s]].0))).addr;
            let push = Push::new()
                .p(gw(0)).p(gw(1)).p(gw(2))
                .p(fw(0)).p(fw(1)).p(fw(2))
                .p(set(slots[0]).cgate.addr).p(set(slots[1]).cgate.addr).p(set(slots[2]).cgate.addr)
                .p(cs[slots[0]].1).p(cs[slots[1]].1).p(cs[slots[2]].1)
                .p(cs[slots[0]].2).p(cs[slots[1]].2).p(cs[slots[2]].2)
                .p(cs[slots[0]].3.map_or(cs[slots[0]].1, |(o, _)| o))
                .p(cs[slots[1]].3.map_or(cs[slots[1]].1, |(o, _)| o))
                .p(cs[slots[2]].3.map_or(cs[slots[2]].1, |(o, _)| o))
                .p(k.tick)
                .u(D as u32).u(D as u32).u(D as u32);
            assert_eq!(push.0.len(), 164, "ctrl_post_w4 push layout");
            rec.group_begin_t("ctrl_post_w4");
            rec.dispatch(g, &pp, &push, (D.div_ceil(16) as u32, k.n as u32, nc as u32));
            rec.group_end(g);
            let norms: Vec<(u64, u64, u64)> = cs.iter().filter_map(|c| c.3.map(|(out, w)| (out, out, w))).collect();
            let mut emitted_xq = false;
            if !norms.is_empty() {
                // L-005: the three post-gate norms are independent: one batched rmsnorm dispatch (batch3 => batch_norm)
                let xq_use = if norms.len() == 3 { xq } else { None };
                rec.group_begin_t("ctrl_norm");
                k.rmsnorm_n(rec, &norms, D, xq_use)?;
                rec.group_end(g);
                emitted_xq = xq_use.is_some();
            }
            return Ok(emitted_xq);
        }
        rec.group_begin_t("L1293");
        if batch3 && k.arms & 2 != 0 {
            // one dispatch for the three grouped ctrl_down GEMVs; NB is exactly mmv_l's single chunk bucket
            let nb = k.n.next_power_of_two() as u32;
            let pd = g.pipe("ctrl_down_packed", &[nb])?;
            let w = |j: usize| lw.get(&format!("loop_{}_ctrl_down.weight", name(j)));
            let push = Push::new()
                .p(w(0).addr).p(w(1).addr).p(w(2).addr)
                .p(set(0).cg.addr).p(set(1).cg.addr).p(set(2).cg.addr)
                .p(set(0).cgate.addr).p(set(1).cgate.addr).p(set(2).cgate.addr)
                .p(k.tick).p(b.tabs.addr)
                .u(w(0).row_bytes as u32).u(w(0).k() as u32).u(w(0).rows() as u32).u(k.n as u32)
                .u(w(0).k() as u32).u(w(0).rows() as u32).u(0).u(0).f(1.0).u(1);
            assert_eq!(push.0.len(), 128, "ctrl_down_packed push layout");
            rec.dispatch(g, &pd, &push, (w(0).rows() as u32, 1, 3));
        } else if pf_norm {
            // L-073: one NORM gemm2 per control; p.x = cur, p.list = msg, p.items = c.cg's
            // inv_rms table. Same weight, grid, split-K and cgate destination as mmv_l's gemm.
            for (i, &(j, cur, msg, _)) in cs.iter().enumerate() {
                let c = set(i);
                k.gemm_ctrl_norm(rec, lw.get(&format!("loop_{}_ctrl_down.weight", name(j))), cur, msg, c.cg.addr, c.cgate.addr, "ctrl_down")?;
            }
        } else {
            for (i, &(j, ..)) in cs.iter().enumerate() {
                let c = set(i);
                k.mmv_l(rec, lw.get(&format!("loop_{}_ctrl_down.weight", name(j))), c.cg.addr, c.cgate.addr, false, "ctrl_down")?;
            }
        }
        rec.group_end(g);
        // L-004: on the decode kernels one ctrl_post dispatch does gain, forget and the gate (ledger toggle
        // CHERRY_NO_CTRL_POST=1); prefill / emu keep the split stages (grouped gain / forget GEMM race, LOG L-020)
        if !k.pf() && !self.emu && std::env::var("CHERRY_NO_CTRL_POST").is_err() {
            let pp = g.pipe("ctrl_post", &[])?;
            rec.group_begin_t("ctrl_post");
            if batch3 && k.arms & 4 != 0 {
                let pp = g.pipe("ctrl_post_packed", &[])?;
                let gw = |j: usize| lw.get(&format!("loop_{}_ctrl_gain.weight", name(j))).addr;
                let fw = |j: usize| lw.get(&format!("loop_{}_ctrl_forget.weight", name(j))).addr;
                let push = Push::new()
                    .p(gw(0)).p(gw(1)).p(gw(2))
                    .p(fw(0)).p(fw(1)).p(fw(2))
                    .p(set(0).cgate.addr).p(set(1).cgate.addr).p(set(2).cgate.addr)
                    .p(cs[0].1).p(cs[1].1).p(cs[2].1)
                    .p(cs[0].2).p(cs[1].2).p(cs[2].2)
                    .p(cs[0].3.map_or(cs[0].1, |(o, _)| o))
                    .p(cs[1].3.map_or(cs[1].1, |(o, _)| o))
                    .p(cs[2].3.map_or(cs[2].1, |(o, _)| o))
                    .p(k.tick)
                    .u(D as u32).u(D as u32).u(D as u32);
                assert_eq!(push.0.len(), 164, "ctrl_post_packed push layout");
                rec.dispatch(g, &pp, &push, (D.div_ceil(64) as u32, k.n as u32, 3));
            } else {
            for (i, &(j, cur, msg, norm)) in cs.iter().enumerate() {
                let c = set(i);
                let dst = norm.map_or(cur, |(out, _)| out);
                let push = Push::new()
                    .p(lw.get(&format!("loop_{}_ctrl_gain.weight", name(j))).addr)
                    .p(lw.get(&format!("loop_{}_ctrl_forget.weight", name(j))).addr)
                    .p(c.cgate.addr)
                    .p(cur)
                    .p(msg)
                    .p(dst)
                    .p(k.tick)
                    .u(D as u32)
                    .u(D as u32)
                    .u(D as u32);
                rec.dispatch(g, &pp, &push, (D.div_ceil(64) as u32, k.n as u32, 1));
            }
            }
            rec.group_end(g);
            let norms: Vec<(u64, u64, u64)> = cs.iter().filter_map(|c| c.3.map(|(out, w)| (out, out, w))).collect();
            let mut emitted_xq = false;
            if !norms.is_empty() {
                // L-005: the three post-gate norms are independent: one batched rmsnorm dispatch
                rec.group_begin_t("ctrl_norm");
                if batch_norm() {
                    let xq_use = if norms.len() == 3 { xq } else { None };
                    k.rmsnorm_n(rec, &norms, D, xq_use)?;
                    emitted_xq = xq_use.is_some();
                } else {
                    for nrow in &norms {
                        k.rmsnorm_n(rec, std::slice::from_ref(nrow), D, None)?;
                    }
                }
                rec.group_end(g);
            }
            return Ok(emitted_xq);
        }
        if pf_io {
            // L-069 Fusion A: one dispatch computes BOTH gain and forget from cgate and applies
            // the exact L-004 gate into dst in the epilogue. No cgain / cforget VRAM round-trip;
            // in-place when there is no post norm (each thread owns one (tok, m) element).
            let pp = g.pipe("gemm2_gf_post", &[])?;
            for (i, &(j, cur, msg, norm)) in cs.iter().enumerate() {
                let c = set(i);
                let gn = lw.get(&format!("loop_{}_ctrl_gain.weight", name(j)));
                let fr = lw.get(&format!("loop_{}_ctrl_forget.weight", name(j)));
                let dst = norm.map_or(cur, |(out, _)| out);
                let push = Push::new()
                    .p(gn.addr)
                    .p(fr.addr)
                    .p(c.cgate.addr)
                    .p(cur)
                    .p(msg)
                    .p(dst)
                    .p(k.tick)
                    .u(64 * 4)
                    .u(64)
                    .u(D as u32)
                    .u(k.n as u32)
                    .u(64)
                    .u(D as u32)
                    .u(D as u32)
                    .u(0);
                assert_eq!(push.0.len(), 88, "gemm2_gf_post push layout");
                rec.tag = Some("ctrl_gf_post");
                rec.dispatch(g, &pp, &push, ((D / 64) as u32, k.n.div_ceil(128) as u32, 1));
                rec.tag = None;
            }
            let norms: Vec<(u64, u64, u64)> = cs.iter().filter_map(|c| c.3.map(|(out, w)| (out, out, w))).collect();
            let mut emitted_xq = false;
            if !norms.is_empty() {
                // Same contract as ctrl_post / ctrl_post_w4: one batched rmsnorm_n; xq only when
                // all three attention controls are emitted by this call.
                let xq_use = if norms.len() == 3 { xq } else { None };
                rec.group_begin_t("ctrl_norm");
                k.rmsnorm_n(rec, &norms, D, xq_use)?;
                rec.group_end(g);
                emitted_xq = xq_use.is_some();
            }
            return Ok(emitted_xq);
        }
        // gain and forget side by side only on the decode kernels: grouped GEMMs (no barrier between the two, both
        // reading cgate) gave nondeterministic prefill logits in mixed loads; root cause unknown (LOG L-020)
        let gf_grouped = !k.pf();
        if gf_grouped {
            rec.group_begin_t("L1299d");
        }
        if pf_ctrl && pf_ctrl_gf_fused() {
            // One `gemm2_gf` per control: half 0 = gain, half 1 = forget; both read cgate and
            // write disjoint cgain/cforget slices. No group: two producers are fused into one
            // dispatch (L-020 barrier rule), with the same FMA order as the two gemm2 calls.
            let p = g.pipe("gemm2_gf", &[0, 0, 16, 8, 16, 1, 0, 0, 8, 1, 0, 0])?;
            for (i, &(j, ..)) in cs.iter().enumerate() {
                let c = set(i);
                let gn = lw.get(&format!("loop_{}_ctrl_gain.weight", name(j)));
                let fr = lw.get(&format!("loop_{}_ctrl_forget.weight", name(j)));
                ensure!(gn.fmt == 0 && gn.row_bytes == gn.k() * 4 && gn.k() == 64 && gn.rows() == D
                    && fr.fmt == 0 && fr.row_bytes == fr.k() * 4 && fr.k() == 64 && fr.rows() == D,
                    "PF_CTRL_GF: requires F32 [D x 64] gain / forget");
                let push = Push::new()
                    .p(gn.addr).p(fr.addr).p(c.cgate.addr).p(c.cgain.addr).p(c.cforget.addr)
                    .p(k.tick).p(b.plist.addr).p(b.pitems.addr).p(b.ones.addr).p(b.tabs.addr)
                    .u(64 * 4).u(64).u(D as u32).u(0).u(64).u(D as u32).u(0).u(0);
                assert_eq!(push.0.len(), 112, "gemm2_gf push layout");
                rec.tag = Some("ctrl_gf_fused");
                rec.dispatch(g, &p, &push, ((D / 128) as u32, (2 * k.n.div_ceil(128)) as u32, 1));
                rec.tag = None;
            }
        } else {
            for (i, &(j, ..)) in cs.iter().enumerate() {
                let c = set(i);
                k.mmv_l(rec, lw.get(&format!("loop_{}_ctrl_gain.weight", name(j))), c.cgate.addr, c.cgain.addr, false, "ctrl_gf")?;
                k.mmv_l(rec, lw.get(&format!("loop_{}_ctrl_forget.weight", name(j))), c.cgate.addr, c.cforget.addr, false, "ctrl_gf")?;
            }
        }
        if gf_grouped {
            rec.group_end(g);
        }
        rec.group_begin_t("L1306");
        for (i, &(_, cur, msg, norm)) in cs.iter().enumerate() {
            let c = set(i);
            let (out, w) = norm.unwrap_or((cur, cur));
            let eps = if norm.is_some() { self.hp.eps } else { 0.0 };
            let push = Push::new().p(cur).p(msg).p(c.cg.addr).p(c.cgain.addr).p(c.cforget.addr).p(k.tick).p(out).p(w).p(0).p(0).p(0).p(0).p(0).p(0).u(D as u32).u(D as u32).u(D as u32).u(1).u(1).f(eps);
            rec.dispatch(g, &p, &push, (k.n as u32, 1, 1));
        }
        rec.group_end(g);
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn conv(&self, k: &K, rec: &mut Rec, v: &Visit, x: u64, y: u64, w: u64, dyn_: u64, ch: usize, coff: usize, norm: f32, ci: ConvIn) -> Result<()> {
        if k.n <= CTL_GROUP_ROWS {
            // small batches: outputs and the state commit in one stage (mode 2: the L-006 history and the
            // single-pass commit stay on conv.comp - precombine only replaces the mode 0 + mode 1 pair)
            return self.conv_mode(k, rec, v, x, y, w, dyn_, ch, coff, norm, 2, ci);
        }
        // Prefill wave 8: conv_precombine.comp folds the top-k expert rows into one scratch matrix once,
        // so BOTH modes below read flags = 1 (mode 1's commit re-reads xin() for the last three rows -
        // the same combined values). Bit-identical (conv.comp xin()'s ascending-e accumulation, byte-
        // verified against the repo shaders incl. the conv state; -16.1 ms @ 4k chunk 1024, NEUTRAL at
        // 2048 - hence the n <= 1024 gate; k.n <= 64 never reaches this branch, it runs mode 2 above).
        // Scratch aliasing: xc = b.act. Every comb conv is recorded in the same visit strictly AFTER the
        // MoE down dispatch that consumes act (b.act is written by situ / the fused epilogues and read
        // only by gemm_down / mmv7 / mmv6 / gemm2 down, command order + per-dispatch barriers order it);
        // b.act is a distinct scratch-arena slice - no overlap with dn (= gu), xq, xn, rw, x, y or the
        // conv state - and the deferred mix_a_conv comb (PendingConv, n <= 8) never reaches this branch.
        // Guards: top_k <= 8 (the shader's weight array), ch % 4 == 0 (vec4 lanes; D = 2304), and the
        // scratch fit - any miss silently keeps the flags = 3 pair, correctness never depends on it.
        let precombine_ok = conv_precombine_on() && !skip("conv") && k.n <= 1024
            && ci.comb.is_some_and(|(_, _, kk)| kk <= 8)
            && ch % 4 == 0 && k.n * ch * 4 <= k.c.bufs.act.bytes;
        let (x, ci) = match ci.comb {
            Some((dn, rw, kk)) if precombine_ok => {
                let g = &k.c.g;
                let xc = k.c.bufs.act.addr;
                let p = g.pipe("conv_precombine", &[])?;
                let push = Push::new().p(dn).p(rw).p(xc).p(k.tick).u(ch as u32).u(kk);
                assert_eq!(push.0.len(), 40, "conv_precombine push layout");
                rec.tag = Some("conv_precombine");
                rec.dispatch(g, &p, &push, (ch.div_ceil(256) as u32, k.n as u32, 1));
                rec.tag = None;
                (xc, ConvIn { acc: ci.acc, comb: None })
            }
            _ => (x, ci),
        };
        self.conv_mode(k, rec, v, x, y, w, dyn_, ch, coff, norm, 0, ci)?;
        self.conv_mode(k, rec, v, x, y, w, dyn_, ch, coff, norm, 1, ci)
    }

    #[allow(clippy::too_many_arguments)]
    fn conv_mode(&self, k: &K, rec: &mut Rec, v: &Visit, x: u64, y: u64, w: u64, dyn_: u64, ch: usize, coff: usize, norm: f32, only: u32, ci: ConvIn) -> Result<()> {
        if skip("conv") {
            return Ok(());
        }
        let c = k.c;
        let g = &c.g;
        let rungrid = k.conv_rungrid_y(only);
        let slide = if only == 0 && pf_conv_slide_gate(k.pf(), k.spec, self.emu, k.n, pf_conv_slide()) {
            32
        } else {
            0
        };
        let p = g.pipe("conv", &[rungrid.is_some() as u32, slide])?;
        let state = k.conv_state(*v);
        for mode in only..only + 1 {
            let push = Push::new()
                .p(x)
                .p(y)
                .p(w)
.p(if dyn_ != 0 { dyn_ } else { x })
                .p(state)
                .p(k.tick)
                .u(ch as u32)
                .u(coff as u32)
                .u((3 * CONV_C) as u32)
                .u(ch as u32)
                .u(32)
                .u(if dyn_ != 0 { 128 } else { 0 })
                .u(mode)
                .f(norm)
                .p(ci.comb.map_or(x, |c| c.0))
                .p(ci.comb.map_or(x, |c| c.1))
                .u(ci.acc as u32 | (ci.comb.is_some() as u32) << 1)
                .u(ci.comb.map_or(0, |c| c.2))
                // L-006: the verify batch also writes its conv input history (state rollback after rejection)
                .p(k.conv_hist(*v))
;
            let gy = if slide != 0 {
                k.n.div_ceil(32) as u32
            } else {
                rungrid.unwrap_or(if mode == 2 && k.spec == 2 && k.runs1 { 1 } else { k.n as u32 })
            };
            rec.dispatch(g, &p, &push, (ch.div_ceil(256) as u32, gy, 1));
        }
        Ok(())
    }

    /// Decode P2.1: one fused K+V short convolution (conv_kv_fused.comp). The engine's K/V convs are always
    /// `ConvIn::default()` passes (no MoE combine, no residual add) and the two streams share tick, mode,
    /// channel count and norm, so a single dispatch reproduces both `conv_mode` calls bit for bit: the K
    /// stream covers state channels [0, 1024), the V stream [1024, 2048), exactly as the pair did.
    #[allow(clippy::too_many_arguments)]
    fn conv_kv_fused_mode(&self, k: &K, rec: &mut Rec, v: &Visit, xk: u64, yk: u64, wk: u64, dynk: u64, xv: u64, yv: u64, wv: u64, dynv: u64, norm: f32, only: u32, kv: u32, rot: u32, thr: f32, eps: f32) -> Result<()> {
        if skip("conv") {
            return Ok(());
        }
        const CH: u32 = 1024;
        let c = k.c;
        let g = &c.g;
        let rungrid = k.conv_rungrid_y(only);
        let p = g.pipe("conv_kv_fused", &[rungrid.is_some() as u32])?;
        let state = k.conv_state(*v);
        // L-006: the verify batch also writes both streams' conv input history (same rule as conv_mode)
        let hist = k.conv_hist(*v);
        let push = Push::new()
            .p(xk)
            .p(yk)
            .p(wk)
            .p(if dynk != 0 { dynk } else { xk })
            .p(xv)
            .p(yv)
            .p(wv)
            .p(if dynv != 0 { dynv } else { xv })
            .p(state)
            .p(k.tick)
            .p(hist)
            .u(CH)
            .u(0)
            .u(CH)
            .u((3 * CONV_C) as u32)
            .u(CH)
            .u(32)
            .u(if dynk != 0 { 128 } else { 0 })
            .u(only)
            .f(norm)
            .f(norm)
            // ROI #20 follow-up: kv = 1 whenever conv_kv_fused owns K/V (CHERRY_CONV_KV_ROPE),
            // with or without attn3's QB/TAB arm. The trailing words stay dead otherwise.
            .u(kv)
            .u(rot)
            .f(thr)
            .f(eps);
        assert_eq!(push.0.len(), 144, "conv_kv_fused push layout");
        assert!(push.0.len() <= 256, "conv_kv_fused push exceeds the 256 B layout");
        // ROI #20: 64 lanes cover one 128-dim head (dims t and t + 64); grid.x = 2 * CH / 128 = 16
        // K/V head tiles, grid.y mirrors conv_mode (ROI #4: one workgroup per run in mode 1).
        let gy = rungrid.unwrap_or(if only == 2 && k.spec == 2 && k.runs1 { 1 } else { k.n as u32 });
        rec.dispatch(g, &p, &push, (2 * CH.div_ceil(128), gy, 1));
        Ok(())
    }

    /// The command buffer of microbatch slot `m` with `n` rows and `nout` logit rows: recorded once
    /// per (row bucket, output bucket) and replayed (every per-tick value comes from the tick block); recorded every
    /// time when profiling or debugging.
    /// L-021b: below 4 * kblk keys a QSA-armed batch reads the full KV densely (8 slots <= 34 MiB,
    /// cache-resident even when the pool is pinned in host RAM) instead of paying the indexer chain.
    /// Only armed (`qsa`) batches may do that: a host pool stays hard-refused for every other dense pass.

    /// ROI #19: the exact prefill-MoE predicate used by BOTH the replay key and the fused dispatch. Mirrors
    /// `record_into`'s `prefill` ((k.pf() || n >= 2 && pf_fam("moe")) && !emu) and gemm_moe's tile gates; a
    /// mismatch only forfeits the fusion, never correctness. `gtn == 128` disarms it (the RM = 4 TN128 tile).
    fn gu_fuse_q8_arm(k: &K) -> Result<bool> {
        let (gtn, gtx, _) = moe_gu();
        let (dtn, dtx, _) = moe_dn();
        let has_eligible = k.c.w.layers.values().any(|l| {
            let (Some(gu), Some(dn)) = (l.opt("ffn_gate_up_exps.weight"), l.opt("ffn_down_exps.weight")) else { return false; };
            gu_fuse_q8_layer(gu, dn)
        });
        Ok(gu_fuse_q8_on()
            && (k.pf() || (k.n >= 2 && pf_fam("moe"))) && !k.emu && spec_prefill(k.spec)
            && situ_q8_on()
            && k.hp.ff % 32 == 0 && k.hp.ff <= 2048
            && has_eligible && mmq_xq() && gtn == 64 && gtx == 16
            && (dtn == 64 || dtn == 128) && dtx == 16)
    }
    /// L-027 Card B: compute the recorded arm bits ONCE from the effective choices. The same bits ride
    /// the replay key, so a cached CB can never replay under a different arm after a re-tune or env change.
    fn arms_for(&self, k: &K) -> Result<u32> {
        let mut a = 0u32;
        // loop-control weights live only on the loop layers; never assume layer 0 has them.
        let layer = |name: &str| self.card.w.layers.values().find_map(|l| l.opt(name));
        let nb = k.n.next_power_of_two() as u32;
        if !k.pf() && !(k.n >= 2 && pf_fam("dense")) && !k.emu && !self.prof && router_fused_on() && k.n <= 8 {
            if let Some(t) = layer("ffn_gate_inp.weight") {
                // mirror = the mmv F32 body; any other weight format keeps the original pair
                if t.fmt == 0 && t.row_bytes == t.k() * 4 && k.mmv_eff(t, "router", nb)? == 0 { a |= 1; }
            }
        }
        // ROI #16: the n=1 fused GEMV supersedes CHERRY_ROUTER_FUSED when both toggles are set.
        if !k.pf() && !(k.n >= 2 && pf_fam("dense")) && !k.emu && !self.prof && router_gemv1_on() && k.n == 1 {
            if let Some(t) = layer("ffn_gate_inp.weight") {
                if t.fmt == 0 && t.row_bytes == t.k() * 4 && k.mmv_eff(t, "router", 1)? == 0 {
                    a |= ARM_ROUTER_GEMV1;
                    a &= !1;
                }
            }
        }
        let ctrl_ok = batch_norm() && k.n <= 16 && k.n >= 2 && !k.pf() && !k.emu && !self.prof
            && !skip("ctrl") && ctrl_packed_on();
        if ctrl_ok {
            if let Some(t) = layer("loop_q_ctrl_down.weight") {
                if t.fmt == 0 && t.row_bytes == t.k() * 4 && k.mmv_eff(t, "ctrl_down", nb)? == 0 {
                    a |= 2;
                    if std::env::var("CHERRY_NO_CTRL_POST").is_err() { a |= 4; }
                }
            }
        }
        if k.spec == 2 && k.runs1 { a |= 8; }
        // ROI #20 follow-up: replay identity now has three states - plain, K/V-only (conv push
        // and qkvr spec change on every eligible layer) and full (qkvr + reltab disappear, the
        // 9-word attn3 spec is used). Bits 6 and 5 keep an env flip from replaying the wrong CB.
        if conv_kv_fuse_arm(k) {
            a |= ARM_CONV_KV_ROPE;
            if attn3_qb() && std::env::var("AUX_NO_ATTN3").is_err() && !pf_visit(k) {
                a |= ARM_ATTN_FUSE;
            }
        }
        // Prefill ROI #4: the mode-1 commit grid is `nrun` (conversion of the recorded grid). The bit
        // is unconditional under the toggle because the recorded `grid.y` is the RECORDING batch's run
        // count: a replay of the same bucket must never reuse a CB recorded for another run layout.
        if conv_rungrid() && k.nrun > 0 && k.nrun as usize <= CONV_RUN_CAP {
            a |= ARM_CONV_RUNGRID;
        }
        // Prefill ROI #5b: qkvr's pipe spec carries the thread count (64 / 256).
        if qkvr_rows(k, pf_visit(k)) == 4 {
            a |= ARM_QKVR_4ROW;
        }
        // Wave E: qkvr's recorded grid.y changes 64 -> 48 under the KV=0 trim (bit 25).
        if qkvr_trim_arm(k) { a |= ARM_PF_QKVR_OPT; }
        // Prefill ROI #7: plain or draft-capture prefill (spec != 2) drops the f16 batch-cell round trip.
        if pf_visit(k) && k.spec != 2 && pf_no_kvq() {
            a |= ARM_PF_NO_KVQ;
        }
        // L-020a5 PK-FMA: changes attn_pf's spec word on every pf_visit dispatch, including
        // pf_fam("attn") batches where k.pf() is false. Gate like ARM_PF_NO_KVQ.
        if pf_visit(k) && k.spec != 2 && attn_pf_f16() == 2 {
            a |= ARM_ATTN_PF_PKFMA;
        }
        // L-041/L-042 packed-f16 PV: same dispatch shape change as PK-FMA (spec word 5 or 6), so a CB
        // recorded on either arm must never replay under the shipped arm. spec=2 verify stays on arm 1.
        if pf_visit(k) && k.spec != 2 && (attn_pf_f16() == 5 || attn_pf_f16() == 6) {
            a |= ARM_ATTN_PF_PV16;
        }
        // L-042 int8 QK: a separate replay bit from PV16 so arm 5 and arm 6 cannot share a CB.
        if pf_visit(k) && k.spec != 2 && attn_pf_f16() == 6 {
            a |= ARM_ATTN_PF_I8QK;
        }
        // Prefill ROI #8: the block-parallel qsa_k shape only (the sliced decode shapes are untouched).
        if qsa_k_lds() && k.qsa && !qsa_k_sliced(k.n) {
            a |= ARM_QSAK_LDS;
        }
        // Batch 3A: process-static arm bits; a CB recorded under any of these pipelines must never
        // replay across a toggle flip. Decode and spec=2 verify stay untouched.
        let pf_arm = k.pf() && spec_prefill(k.spec);
        if pf_arm && dense_tk32() { a |= ARM_DENSE_TK32; }
        if pf_arm && dense_q8_regx() { a |= ARM_DENSE_Q8_REGX; }
        if pf_arm && dense_rn4() { a |= ARM_DENSE_RN4; }
        if pf_arm && mmq_q5k() && mmq_active() && mmq_v5() && mmq_xq() { a |= ARM_MMQ_Q5K; }
        if pf_arm && mmq_iq2() && mmq_active() && mmq_xq() { a |= ARM_MMQ_IQ2; }
        if pf_arm && mmq_iq4nl() && mmq_active() && mmq_v5() && mmq_xq() { a |= ARM_MMQ_IQ4NL; }
        if pf_arm && pf_moe_down_opt() && mmq_active() && mmq_v5() && mmq_xq() { a |= ARM_PF_MOE_DOWN_OPT; }
        // L-073: independent boot-frozen prefill arm. Bit 30 freezes the NORM gemm2 pipeline;
        // decode and spec=2 keep it at 0.
        if pf_arm && pf_ctrl_norm_prologue() { a |= ARM_PF_CTRL_NORM; }
        // Tier 2: boot-frozen dispatch sets. All remaining arms are prefill/spec != 2, so decode bits stay 0.
        if pf_arm && (pf_ctrl_gf_fused() || pf_ctrl_kscap() != 32) {
            a |= ARM_PF_CTRL;
        }
        if pf_arm && pf_ctrl_fuse_io() { a |= ARM_PF_CTRL_IO; }
        if pf_arm && pf_conv_slide_gate(k.pf(), k.spec, self.emu, k.n, pf_conv_slide()) {
            a |= ARM_PF_CONV_SLIDE;
        }
        if pf_arm && pf_mix_fused() && k.g().wave64 { a |= ARM_PF_MIX_FUSED; }
        if pf_arm && pf_router_mrow() && k.g().wave64 { a |= ARM_PF_ROUTER_MROW; }
        if crate::model::gate_up_bsoa_on() { a |= ARM_GU_BSOA; }
        if Self::gu_fuse_q8_arm(k)? { a |= ARM_GU_FUSE_Q8; }
        Ok(a)
    }
    fn segment_cb(&self, m: usize, n: usize, nout: usize, multi: bool, cands: bool, spec: u8, maxkeys: (u32, u32), qsa: bool, qsa_chain: bool, qsa_union: bool, qsa_union8: bool, runs1: bool, nrun: u16, dev: bool, has_img: bool) -> Result<vk::CommandBuffer> {
        let c = &self.card;
        let dump = c.tap_dump_on.get();
        // L-007: the attn3 arrays are sized per command buffer by the deepest row of the batch, so the replay
        // cache keeps shallow batches (all rows < 256 keys: the depth-0 decode hot path) apart from deep ones
        let shallow = maxkeys.0 <= 256;
        // L-009: sparse changes the recorded dispatches (score / topk / bg, attn3 mask push, merge bg slot)
        // the exact-mass dump probe rides the same visit path even with selection off (spm=2 forces dense reads)
        let sparse = c.sparse.as_ref().is_some_and(|s| c.sparse_on.get() || s.mass);
        // the oracle probe writes masks from the host between steps: cached replays would race those BAR writes
        // (no barrier orders them), so oracle runs record-and-submit every step (AUX_DEBUG-style recording)
        let oracle_live = c.sparse.as_ref().is_some_and(|s| c.sparse_on.get() && s.method == 4);
        // Tier 2 §0.4: Tier 2 bits 19..21 are gated on the batch size ACTUALLY handed to
        // `record_into` (`rec_n`: raw n on the early record-and-submit paths, `nb` on the cached
        // path), closing the n=9..15 band where actual n is non-PF but nb=16 is PF. Every legacy
        // bit keeps its pre-change input, the raw `n`, so decode/verify keys and dispatches are
        // unchanged (including the attn_pf `pf` mirror below, which must not use the rounded nb).
        let early = has_img || self.prof || self.emu || oracle_live
            || c.recs[m].borrow().step.is_some() || std::env::var("AUX_NO_REPLAY").is_ok();
        let nb = if spec == 2 { n.min(NMAX) } else { n.next_power_of_two().min(NMAX) };
        let rec_n = if early { n } else { nb };
        // L-027: arm bits are a property of the recorded dispatches; computing them here (before the
        // cache lookup) makes a re-tune or env flip land under a fresh key, never silently on an old CB.
        let kp = K { emu: self.emu, prof: self.prof, c, hp: &self.hp, tick: c.mb[m].tick.addr, n, multi, spec, maxkeys, sparse, qsa, qsa_chain, qsa_union, qsa_union8, arms: 0, runs1, nrun, chunk_keyed: false };
        let kt = K { emu: self.emu, prof: self.prof, c, hp: &self.hp, tick: c.mb[m].tick.addr, n: rec_n, multi, spec, maxkeys, sparse, qsa, qsa_chain, qsa_union, qsa_union8, arms: 0, runs1, nrun, chunk_keyed: false };
        const TIER2_ARMS: u32 = ARM_PF_CTRL | ARM_PF_MIX_FUSED | ARM_PF_ROUTER_MROW | ARM_PF_QKVR_OPT;
        let arms = (self.arms_for(&kp)? & !TIER2_ARMS) | (self.arms_for(&kt)? & TIER2_ARMS);
        // L-017 Phase B: a host-resident pool answers only QSA-armed passes; dense passes on an
        // unarmed stream would read O(depth^2/chunk) bytes over PCIe. An armed short pass is the
        // L-021b exception: `qsa_chain == false` means the dense read is bounded - every key is
        // <= 4*kblk on a VRAM pool, <= qw on a host pool (L-039c short-dense cap).
        if c.ram.get() != 0 && !qsa {
            anyhow::bail!("the KV pool is host-resident (L-017 Phase B): only QSA-masked passes may run");
        }
        if early {
            let mut rec = c.recs[m].borrow_mut();
            self.record_into(&mut rec, m, rec_n, nout, multi, cands, spec, maxkeys, sparse, qsa, qsa_chain, qsa_union, qsa_union8, arms, runs1, nrun, dev, has_img, true)?;
            return Ok(rec.cb);
        }
        let ob = if nout == 0 { 0 } else if spec == 2 { nout.min(NOUT) } else { nout.next_power_of_two().min(NOUT) };
        // ROI #10-B: the re-record churn comes from `pf_chunks = ceil((pos+1)/512)` on KVarN decode,
        // but no `attn_pf` grid is baked into a non-prefill CB. Mirror the FULL K::visit predicate
        // (line ~3390) on the ACTUAL batch size: `nb` is the rounded replay bucket and would misclassify
        // n=3/5/7 verify batches as prefill. Prefill keeps the exact chunk/split bits unchanged.
        let pf = (kp.pf() || n >= 2 && pf_fam("attn")) && !self.emu && !attn_pf_off();
        let pf_split = maxkeys.0 as usize > ATTN_PF_SPLIT_FROM;
        // ROI #2/#3: the tick's `(ck, nch)` selected for this visit is now a function of the shape key
        // below (`nchs` moved to `nb`, `nchf` can move with the row-key budget). A recorded CB bakes the
        // grid from the tick, so pin both chunk counts whenever `attn_pf`'s grid is part of the
        // recording (`pf`) or the pfz arm is not collapsed; zero on decode keeps ROI #10-B's no-churn arm.
        let chunk_keyed = !cb_pfz_stable() || pf;
        let pf_chunks = if chunk_keyed || pf_split || self.card.kvf.kvarn() {
            attn_chunk(nb, maxkeys.0 as usize, ckf_min()).1
        } else {
            1
        };
        let pfz = if cb_pfz_stable() && !pf { 0 } else { (pf_chunks << 1) | (pf_split as usize) };
        // ROI #2/RT1 B1 + RT2 blocker: pin BOTH visits (full + SWA) so a replay can never reuse a CB
        // whose tick chunking differs. Both values derive only from replay-key fields.
        let (nchf_key, nchs_key) = if chunk_keyed {
            (attn_tick_chunk(nb, spec, maxkeys, 0).1 as u32, attn_tick_chunk(nb, spec, maxkeys, 1).1 as u32)
        } else {
            (0u32, 0u32)
        };
        // ROI #10-C: the arm bit is a property of the recorded dispatch (the guarded rewind sits at
        // the CB head), so it must be part of the replay identity. Off => always false.
        let rewind_armed = spec_rewind_merge() && self.rewind_armed;
        // ROI #4: the recorded `conv` mode-1 grid is the recording batch's run count, so `nrun` must
        // ride the key whenever the arm can be live (off => 0: no extra CBs for a plain shape change).
        let nrun_key = if nrun > 0 && conv_rungrid() && nrun as usize <= CONV_RUN_CAP { nrun } else { 0 };
        // Phase 3: per-run QSA dispatches bake each run's row count into their grids, so that
        // shape must ride the replay key. Four bytes suffice (one byte per run, each <= 8 rows).
        let qsa_runs_key = if qsa && qsa_chain && n > 8 {
            let mut v = 0u32;
            for (j, &(_, rows)) in self.qsa_run_spans(m, n).iter().take(QSA_RUNS).enumerate() {
                v |= (rows & 0xFF) << (8 * j);
            }
            v
        } else { 0 };
        let key = ((m, nb, ob, multi, cands, spec, shallow, sparse, qsa, qsa_chain, dump),
                   (pfz, qsa_union, qsa_union8, dev, arms, runs1, rewind_armed, nrun_key, qsa_runs_key),
                   (nchf_key, nchs_key));
        if std::env::var("CHERRY_CB_TRACE").is_ok_and(|v| v != "0") {
            // Stage B diagnostic: new-CB count can be read straight from `cached`; `rec_n` is the
            // batch size actually recorded (not the rounded key bucket).
            eprintln!("record new CB: key={key:?} pos={} rec_n={rec_n} pf={pf} cached={}", maxkeys.0, c.cache.borrow().len());
        }
        if let Some(r) = c.cache.borrow().get(&key) {
            return Ok(r.cb);
        }
        let mut rec = Rec::new(&c.g, false)?;
        self.record_into(&mut rec, m, rec_n, ob, multi, cands, spec, maxkeys, sparse, qsa, qsa_chain, qsa_union, qsa_union8, arms, runs1, nrun, dev, false, chunk_keyed)?;
        let cb = rec.cb;
        c.cache.borrow_mut().insert(key, rec);
        Ok(cb)
    }

    fn record_into(&self, rec: &mut Rec, m: usize, n: usize, nout: usize, multi: bool, cands: bool, spec: u8, maxkeys: (u32, u32), sparse: bool, qsa: bool, qsa_chain: bool, qsa_union: bool, qsa_union8: bool, arms: u32, runs1: bool, nrun: u16, dev: bool, has_img: bool, chunk_keyed: bool) -> Result<()> {
        let c = &self.card;
        let g = &c.g;
        let dump = c.tap_dump_on.get();
        let k = K { emu: self.emu, prof: self.prof, c, hp: &self.hp, tick: c.mb[m].tick.addr, n, multi, spec, maxkeys, sparse, qsa, qsa_chain, qsa_union, qsa_union8, arms, runs1, nrun, chunk_keyed };
        // Tier 2 ROI #14 Stage A (static audit, bit-identical): the only explicit synchronisation in
        // this function is `host_barrier` at the end and the two `mbb_bank` copy groups (disjoint
        // src/dst, already sharing one barrier each). Everything else is emitted by `Rec::dispatch`
        // / helper methods. Do NOT remove x_quant WAR/RAW barriers, the in-group indirect-qargs
        // barrier (gpu.rs), `host_barrier`, or `Rec::begin`'s first-command barrier without a
        // byte-dump + `AUX_NO_GROUPS` / `AUX_NO_GROUP=<tag>` proof. No removal is proven statically.
        // Stage B: `segment_cb` now computes arms from `rec_n` and pins `nrun` on the fused-conv arm;
        // further prefill-only key collapsing awaits a CHERRY_CB_TRACE churn measurement (no GPU
        // evidence in this pass), so grids that differ are never merged.
        rec.begin(g, self.prof)?;
        // ROI #10-C: a plain (spec=0) segment carries the guarded conv rewind at its head. The shader
        // reads ctl[3] at replay time, so the flag set by `spec_flush_rewind` survives until this CB
        // executes; the key bit keeps armed/unarmed variants apart. Speculative passes already carry
        // the same guard in their own body (below) - never dispatch it twice.
        if spec == 0 && spec_rewind_merge() && self.rewind_armed {
            if let Some(d) = &c.draft {
                d.rewind(c, rec, g)?;
            }
        }
        if std::env::var("AUX_POISON_SCRATCH").is_ok() {
            // debugging: per-visit scratch must be written before it is read within a visit; NaN-fill it at every
            // segment start so a stale read shows up as NaN even in solo runs
            let bb = &c.bufs;
            let mut ps: Vec<(&str, Slice)> = vec![("x", bb.x), ("mixp0", bb.mixp[0]), ("mixp1", bb.mixp[1]), ("msgs", bb.msgs), ("q", bb.q), ("k", bb.k), ("v", bb.v), ("r", bb.r), ("gte", bb.gte), ("sink", bb.sink), ("kdyn", bb.kdyn), ("vdyn", bb.vdyn), ("kpre", bb.kpre), ("vpre", bb.vpre), ("tab", bb.tab), ("bkv", bb.bkv), ("part", bb.part), ("opre", bb.opre), ("mx", bb.mx), ("xn", bb.xn), ("rlog", bb.rlog), ("rw", bb.rw), ("gu", bb.gu), ("act", bb.act), ("hn", bb.hn), ("hg", bb.hg)];
            for (i, s) in bb.inp.iter().enumerate() {
                ps.push(("inp", *s));
                let _ = i;
            }
            for (i, s) in bb.nrm.iter().enumerate() {
                ps.push(("nrm", *s));
                let _ = i;
            }
            for c3 in &bb.ctl {
                ps.extend([("cg", c3.cg), ("cgate", c3.cgate), ("cgain", c3.cgain), ("cforget", c3.cforget)]);
            }
            ps.extend([("att", bb.att), ("dn", bb.dn), ("gsplit", bb.gsplit), ("msgs", bb.msgs)]);
            // AUX_POISON_NAMES=att,part,... restricts the poisoned set (step-watch: find the first bad writer)
            let only = std::env::var("AUX_POISON_NAMES").ok();
            for (nm, sl) in ps {
                if only.as_ref().is_some_and(|o| !o.split(',').any(|x| x == nm)) {
                    continue;
                }
                rec.fill(g, &sl, sl.bytes & !3, 0x7fc00000);
            }
            // index buffers: zeros (a NaN pattern read as a count would launch a huge indirect dispatch)
            for sl in [bb.ids, bb.plist, bb.pitems, bb.pitems2, bb.rdone, bb.dedup_rdone, bb.dedup_items, bb.dedup_items_dn, bb.dedup_list] {
                rec.fill(g, &sl, sl.bytes & !3, 0);
            }
        }
        if rec.step.is_some() {
            let lab = self.dbg.clone();
            let bb = &c.bufs;
            let watch: Vec<(&'static str, Slice, usize)> = vec![
                ("x", bb.x, D),
                ("q", bb.q, 3072),
                ("k", bb.k, 1024),
                ("v", bb.v, 1024),
                ("att", bb.att, 3072),
                ("xn", bb.xn, D),
                ("hn", bb.hn, D),
                ("inp0", bb.inp[0], D),
                ("tab", bb.tab, 6144),
                ("part", bb.part, 2352),
                ("kdyn", bb.kdyn, 256),
                ("vdyn", bb.vdyn, 256),
                ("gte", bb.gte, 1024),
                ("sink", bb.sink, 24),
                ("r", bb.r, 384),
                ("opre", bb.opre, D),
                ("msgs", bb.msgs, D),
                ("hg", bb.hg, D),
                ("mixp0", bb.mixp[0], 2352),
                ("pre_out", c.mb[m].pre_out, D),
                ("bank_out", c.mb[m].bank_out, D),
                ("logits_dev", c.mb[m].logits_dev, 4096),
            ];
            // AUX_WATCH=x,att,... limits the checked buffers (each check reads them back)
            let watch: Vec<_> = match std::env::var("AUX_WATCH") {
                Ok(w) => watch.into_iter().filter(|(n, _, _)| w.split(',').any(|x| x == *n)).collect(),
                Err(_) => watch,
            };
            let ids = bb.ids;
            let card = 0usize;
            let seen = std::cell::RefCell::new(vec![false; watch.len()]);
            let report = std::env::var("AUX_WATCH_REPORT").is_ok();
            rec.on_step = Some(Box::new(move |name| {
                for (wi, (wn, sl, w)) in watch.iter().enumerate() {
                    if sl.ptr.is_null() {
                        continue;
                    }
                    // some watched buffers are sized per-bucket (tab for <= gemm_min rows only): clamp the read
                    let v: Vec<f32> = sl.read(0, (n * *w).min(sl.bytes / 4));
                    if let Some(i) = v.iter().position(|x| !x.is_finite()) {
                        if report && !seen.borrow()[wi] {
                            seen.borrow_mut()[wi] = true;
                            eprintln!("FIRSTBAD {wn}[{i}] = {} after {name} ({})", v[i], lab.lock().unwrap());
                        } else if !report {
                            anyhow::bail!("card {card} {} after {name}: {wn}[{}] = {}", lab.lock().unwrap(), i, v[i]);
                        }
                    }
                }
                if !ids.ptr.is_null() {
                    let v: Vec<u32> = ids.read(0, n * 8);
                    if let Some(i) = v.iter().position(|&e| e >= 128) {
                        anyhow::bail!("card {card} {} after {name}: expert id {} at {i}", lab.lock().unwrap(), v[i]);
                    }
                }
                if std::env::var("AUX_TRACE").is_ok() {
                    eprintln!("card {card} {} {name}", lab.lock().unwrap());
                }
                if let Ok(path) = std::env::var("AUX_TRACE_FILE") {
                    use std::io::Write;
                    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
                    writeln!(f, "card {card} {} {name}", lab.lock().unwrap())?;
                    f.sync_data()?;
                }
                Ok(())
            }));
        }
        let b = &c.bufs;
        let mbb = &c.mb[m];
        // temporary debug knob (L-006): stop the pass after visit slot CHERRY_DECODE_CUT
        let cut: usize = std::env::var("CHERRY_DECODE_CUT").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
        let visits = |lo: usize, hi: usize| c.visits.iter().filter(move |v| v.slot >= lo && v.slot < hi && v.slot < cut).copied().collect::<Vec<_>>();
        if spec != 0 {
            if let Some(d) = &c.draft {
                // Prefill wave 8 (2026-11-30, audited): the empty-batch skip for this dispatch (7488 WG
                // early-return when no rewind is pending) CANNOT be made static at record time. The
                // guard lives in the shader (`GU32(spec)[3]`), the host flips `ctl[3]` per submit
                // (`write_draft_ctl`), and the SAME cached CB replays across armed and unarmed rounds:
                // the replay key carries (bucket, spec, ...) but no rewind bit, so recording the CB
                // without the dispatch is only sound if the cache is keyed on the armed flag AND every
                // submit path proves it (the handoff round submits draft + verify as ONE batch with
                // `ctl[3]` = 1 still set - the draft applies the restore, the verify re-apply is an
                // idempotent state := hist copy; the host path clears `ctl[3]` right after the draft,
                // L-019a, whose poison-forever story is exactly why the guard must keep following the
                // ctl value at replay time). A key split would record one extra CB variant per arm bit
                // and save one all-early-out dispatch on unarmed verify / spec=1 replays - real but
                // unmeasured here: adopting it needs `spec-check` + `bench-depth` A/B on the oracle
                // (no GPU run in this promotion) - kept dynamic, correctness first.
                d.rewind(c, rec, g)?;
            }
        }
        // tap capture: pre-visit copy of the residual stream at the drafter's feature slots (LOG L-006).
        // DFlash-2 slots: chronological visits 5 / 23 / 41 -> physical 5 / 29 / 47 (dspark::v2s); plane 3
        // is the final-norm output. `prefill_dump_taps` uses the same planes without a drafter attached.
        const DUMP_SLOTS: [usize; 3] = [5, 29, 47];
        let tap_cap = |rec: &mut Rec, slot: usize| {
            if spec == 0 && !dump {
                return;
            }
            let taps = if dump {
                Some(&c.tap_dump.as_ref().expect("tap dump buffer").0)
            } else {
                c.draft.as_ref().map(|d| &d.taps)
            };
            let Some(taps) = taps else { return };
            let slots: &[usize] = if dump { &DUMP_SLOTS } else { &c.draft.as_ref().unwrap().tap_slots };
            for (ti, &ts) in slots.iter().enumerate() {
                if slot == ts {
                    rec.copy(g, &b.x, &taps.sub(ti * NMAX * D * 4, n * D * 4), n * D * 4);
                }
            }
        };
        // decode P0: a reader of b.x that tap_cap would copy before the visit must flush the deferred conv first
        let tap_slot = |slot: usize| -> bool {
            if dump {
                c.tap_dump.is_some() && DUMP_SLOTS.contains(&slot)
            } else {
                spec != 0 && c.draft.as_ref().is_some_and(|d| d.tap_slots.contains(&slot))
            }
        };
        // decode P0: the deferred post-FFN conv threaded across visits (see `PendingConv`); flushed
        // before every b.x reader that is not the consuming mix
        let mut pending: Option<PendingConv> = None;
        {
            {
                // prelude + core pass 1; the prelude output is saved for passes 2 and 3, the loop bank for pass 2
                // L-027 H1: dequant the verify rows into emb on the device (no host embed_row round-trip)
                if dev && spec == 2 && cands {
                    if let Some(d) = &c.draft {
                        let tab = c.emb_tab.as_ref().expect("handoff needs the pinned embedding table");
                        let hp1 = g.pipe("dspark_handoff", &[1])?;
                        let push = Push::new()
                            .p(tab.addr).p(0).p(0).p(mbb.emb.addr)
                            .p(d.dids_dev.addr).p(d.ctl.addr).p(0).p(0).p(k.tick)
                            .u(self.hp.vocab_used as u32).u(c.emb_row_bytes as u32).u(d.dctx as u32).f(self.hp.eps);
                        assert_eq!(push.0.len(), 88, "dspark_handoff H1 push layout");
                        rec.dispatch(g, &hp1, &push, (n as u32, 1, 1));
                    }
                }
                if has_img {
                    k.copy(rec, &mbb.emb, &b.x, D);
                } else {
                    k.rmsnorm(rec, mbb.emb.addr, b.x.addr, Some(&c.w.globals["token_embd_norm.weight"]), D)?;
                }
                for v in visits(0, 18) {
                    if tap_slot(v.slot) {
                        self.flush_conv(&k, rec, &mut pending)?;
                    }
                    tap_cap(rec, v.slot);
                    self.visit(&k, rec, m, &v, &mut pending)?;
                    if v.ip == 5 {
                        // pre_out reads b.x right after this visit (slot 5 keeps its conv dispatch)
                        self.flush_conv(&k, rec, &mut pending)?;
                        k.copy(rec, &b.x, &mbb.pre_out, D);
                    }
                }
                // P1 (decode wave 1): the two bank saves are mutually independent (disjoint src / dst): one group,
                // one shared barrier (copies respect `grouped` since wave 1)
                self.flush_conv(&k, rec, &mut pending)?; // bank_out reads b.x (slot 17 keeps its conv dispatch)
                rec.group_begin_t("mbb_bank");
                k.copy(rec, &mbb.b[2], &mbb.bank_b12, D);
                k.copy(rec, &b.x, &mbb.bank_out, D);
                rec.group_end(g);
                // core pass 2
                k.copy(rec, &mbb.pre_out, &b.x, D);
                for v in visits(24, 36) {
                    if tap_slot(v.slot) {
                        self.flush_conv(&k, rec, &mut pending)?;
                    }
                    tap_cap(rec, v.slot);
                    self.visit(&k, rec, m, &v, &mut pending)?;
                }
                // P1 (decode wave 1): independent bank saves share one barrier (see the pass-1 group)
                self.flush_conv(&k, rec, &mut pending)?; // bank_out reads b.x (slot 35 keeps its conv dispatch)
                rec.group_begin_t("mbb_bank");
                k.copy(rec, &mbb.b[2], &mbb.bank_b12, D);
                k.copy(rec, &b.x, &mbb.bank_out, D);
                rec.group_end(g);
                // core pass 3, then the coda (physical layers 18-23, run once)
                k.copy(rec, &mbb.pre_out, &b.x, D);
                for v in visits(36, 48) {
                    if tap_slot(v.slot) {
                        self.flush_conv(&k, rec, &mut pending)?;
                    }
                    tap_cap(rec, v.slot);
                    self.visit(&k, rec, m, &v, &mut pending)?;
                }
                // slot 47's deferred conv rides into slot 18's am mix (no b.x reader in between)
                for v in visits(18, 24) {
                    if tap_slot(v.slot) {
                        self.flush_conv(&k, rec, &mut pending)?;
                    }
                    tap_cap(rec, v.slot);
                    self.visit(&k, rec, m, &v, &mut pending)?;
                }
                // final depth mix over the four blocks and the residual, output-normed; slot 23's
                // deferred post-FFN conv rides into it (its state list ends in b.x)
                let blocks: Vec<u64> = (0..4).map(|j| mbb.b[j].addr).chain([b.x.addr]).collect();
                let onw = c.w.globals["output_norm.weight"].addr;
                let fmix = Mix { states: &blocks, q: c.w.globals["output_res_query.weight"].addr, nq: 1, dst: b.hn.addr, ostride: NMAX * D, norm: Some(([onw; 3], self.hp.eps)), conv: pending.take() };
                k.mixes(rec, &[fmix])?;
                assert!(pending.is_none(), "deferred conv silently dropped");
                if spec != 0 || dump {
                    // drafter tap 48 = the final-norm output (inkling2_reference.py: `48` = `b.hn`); the
                    // 2DSD variant uses five raw taps only and has no f_rnn (plane 3 is a real tap there).
                    if dump {
                        let (taps, _) = c.tap_dump.as_ref().expect("tap dump buffer");
                        rec.copy(g, &b.hn, &taps.sub(3 * NMAX * D * 4, n * D * 4), n * D * 4);
                    } else if let Some(d) = &c.draft {
                        if d.hp.kind != crate::dspark::DraftKind::TwoDsd {
                            rec.copy(g, &b.hn, &d.taps.sub(3 * NMAX * D * 4, n * D * 4), n * D * 4);
                        }
                    }
                }
            }
            {
                if nout > 0 {
                    let p = g.pipe("gather", &[])?;
                    let push = Push::new().p(b.hn.addr).p(b.hg.addr).p(k.tick).u(D as u32).u(OUTS_OFF as u32);
                    rec.dispatch(g, &p, &push, (D.div_ceil(256) as u32, nout as u32, 1));
                    let kh = K { n: nout, multi: false, spec: 0, maxkeys: k.maxkeys, ..k };
                    let head = &c.w.globals["output.weight"];
                    if rec.step.is_some() {
                        eprintln!("head {:x} rows {} rb {} hg {:x} logits {:x} ({} B) nout {nout}", head.addr, head.rows(), head.row_bytes, b.hg.addr, mbb.logits.addr, mbb.logits.bytes);
                    }
                    // the head reads nout rows: a tick-independent count
                    let m_rows = head.rows();
                    // the final softcap is fused into the head epilogue (acc = 2, alpha = cap): no readback round
                    // trip through softcap.comp (ledger toggle CHERRY_NO_FUSED_SOFTCAP=1)
                    let fused_cap = std::env::var("CHERRY_NO_FUSED_SOFTCAP").is_err();
                    // the candidate path keeps the logits in VRAM (no PCIe write): topk.comp reads them there
                    let lg_dst = if cands { mbb.logits_dev.addr } else { mbb.logits.addr };
                    // L-037 (dot4): the head takes the SAME Q8_1 activation path as the decode/verify
                    // projections for nout in 1..=8 (output.weight is Q5_K -> mmv7_q5_q6_dot4 FMT = 4,
                    // 464-480 GB/s cold; Q8_0 / Q4_K / Q6_K heads: mmv7_q8_dot4 / q5_q6 FMT = 3 / FMT = 5), so the W = 0
                    // decode and W >= 1 verify logits stay bit-identical through the head (n = 1 is the
                    // legal NB = 1 chunk, identical numerics to NB >= 2). Fused softcap rides the kernel
                    // epilogue (acc = 2, alpha = cap). nout > 8 (wide accept loops) keep the FP32 path.
                    let d4 = !self.emu && (1..=8).contains(&nout) && !kh.pf() && !pf_fam("dense")
                        && (head.fmt == 2 && mmv7_q8_dot4() && head.k() % 32 == 0
                            || head.fmt == 3 && mmv7_q4_dot4() && head.k() % 256 == 0
                            || matches!(head.fmt, 4 | 5) && mmv7_q56_dot4() && head.k() % 256 == 0);
                    if d4 {
                        kh.x_quant(rec, b.hg.addr, b.xq.addr, head.k(), D, nout as u32, 1, "x_quant")?;
                        let nb4 = nout.next_power_of_two() as u32;
                        let g4 = (head.k() / 32) as u32;
                        let p4 = if head.fmt == 2 {
                            g.pipe("mmv7_q8_dot4", &[nb4, g4, 4, 256, 64, 4, 1, 0])?
                        } else {
                            g.pipe("mmv7_q5_q6_dot4", &[nb4, g4, 4, 256, 64, 4, 1, 0, head.fmt])?
                        };
                        let push = Push::new()
                            .p(head.addr)
                            .p(0u64) // x: unused - activations arrive as the Q8_1 blocks under tick
                            .p(lg_dst)
                            .p(b.xq.addr) // tick: nout rows x G blocks of 40 bytes (x_quant layout)
                            .p(0u64) // ids / scale: unused
                            .p(0u64)
                            .u(head.row_bytes as u32)
                            .u(head.k() as u32)
                            .u(m_rows as u32)
                            .u(nout as u32)
                            .u(D as u32) // ldx: unused
                            .u(self.hp.vocab as u32) // ldy: logits row stride
                            .u(1)
                            .u(0)
                            .u(0) // b0: nout <= 8 -> single chunk
                            .u(if fused_cap { 2 } else { 0 })
                            .f(if fused_cap { self.hp.softcap } else { 1.0 })
                            .u(1);
                        rec.tag = Some("head");
                        rec.dispatch(g, &p4, &push, (m_rows.div_ceil(16) as u32, 1, 1));
                        rec.tag = None;
                    } else {
                        let mut b0 = 0;
                        let chunk = 16;
                        while b0 < nout {
                            let nb = (nout - b0).min(chunk).next_power_of_two() as u32;
                            let ch = if !self.emu { kh.choice(head, false, nb)? } else { 0 };
                            // batch-1 kernels (mmv4 / mmv6) only for one row; mmv7 is the batched one
                            let ch = if ch >= 100 && !(4000..5000).contains(&ch) && nb > 1 { 0 } else { ch };
                            let (p, hgrid) = kh.mmv_pipe(head, false, nb, ch, 1, false)?;
                            let push = Push::new()
                                .p(head.addr)
                                .p(b.hg.addr)
                                .p(lg_dst)
                                .p(k.tick)
                                .p(b.ids.addr)
                                .p(b.ones.addr)
                                .u(head.row_bytes as u32)
                                .u(head.k() as u32)
                                .u(m_rows as u32)
                                .u(nout as u32)
                                .u(D as u32)
                                .u(self.hp.vocab as u32)
                                .u(1)
                                .u(0)
                                .u(b0 as u32)
                                .u(if fused_cap { 2 } else { 0 })
                                .f(if fused_cap { self.hp.softcap } else { 1.0 })
                                .u(0x8000_0000)
                                .p(b.tabs.addr);
                            rec.tag = Some("head");
                            rec.dispatch(g, &p, &push, hgrid);
                            rec.tag = None;
                            b0 += chunk;
                        }
                    }
                    let _ = kh;
                    if !fused_cap {
                        let p = g.pipe("softcap", &[])?;
                        let push = Push::new().p(lg_dst).p(k.tick).u(self.hp.vocab_used as u32).u(self.hp.vocab as u32).f(self.hp.softcap);
                        rec.dispatch(g, &p, &push, (self.hp.vocab_used.div_ceil(256) as u32, nout as u32, 1));
                    }
                    if cands {
                        // two-stage exact top-32: slices of the vocab to partials, partials to the readback candidates
                        let pv = b.topk_p.addr;
                        let pi = pv + (NOUT * TOPK_WGS as usize * TOPK * 4) as u64;
                        let p0 = g.pipe("topk", &[0, topk_s2mode()])?;
                        let push0 = Push::new().p(mbb.logits_dev.addr).p(pv).p(pi).p(0).p(0).p(k.tick).u(self.hp.vocab_used as u32).u(TOPK_WGS).u(self.hp.vocab as u32);
                        rec.dispatch(g, &p0, &push0, (TOPK_WGS, nout as u32, 1));
                        let p1 = g.pipe("topk", &[1, topk_s2mode()])?;
                        let push1 = Push::new().p(0).p(pv).p(pi).p(mbb.cands.addr + (NOUT * TOPK * 4) as u64).p(mbb.cands.addr).p(k.tick).u(0).u(TOPK_WGS);
                        rec.dispatch(g, &p1, &push1, (1, nout as u32, 1));
                    }
                }
            }
        }
        if spec != 0 {
            if let Some(d) = &c.draft {
                d.inject(&k, rec, spec == 1)?;
            }
        }
        // L-027 H2: publish the greedy accept result after topk stage 2 wrote cands and inject ran.
        if dev && spec == 2 && cands {
            if let Some(d) = &c.draft {
                let hp2 = g.pipe("dspark_handoff", &[2])?;
                let push = Push::new()
                    .p(0).p(0).p(0).p(0)
                    .p(d.dids_dev.addr).p(d.ctl.addr).p(mbb.hand.addr).p(mbb.cands.addr).p(k.tick)
                    .u(self.hp.vocab_used as u32).u(c.emb_row_bytes as u32).u(d.dctx as u32).f(self.hp.eps);
                assert_eq!(push.0.len(), 88, "dspark_handoff H2 push layout");
                rec.dispatch(g, &hp2, &push, (1, 1, 1));
            }
        }
        // L-027: logits / candidates land in the cached host-visible readback arena; without a
        // device->host memory barrier the copy writes may still sit in the GPU L2 when the fence
        // signals, and the post-wait `Slice::read` then returns stale lines (the same barrier the
        // drafter snapshot and `read_back` have always issued). Every host byte the engine reads
        // after a pass fence (selftest parity, serve sampling) rides this barrier.
        rec.host_barrier(g);
        rec.end(g)?;
        Ok(())
    }

    /// Run one microbatch through the whole forward pass and return the logits of its output rows.
    pub fn run(&mut self, batch: &Batch) -> Result<Vec<Vec<f32>>> {
        self.run_cb(batch, false, 0)?;
        // read the logits before the slot is reused
        let nout = batch.outs.len();
        let c = &self.card;
        let lg = &c.mb[0].logits;
        let out = (0..nout).map(|r| lg.read::<f32>(r * self.hp.vocab, self.hp.vocab_used)).collect();
        c.tune.borrow_mut().save();
        Ok(out)
    }

    /// L-005: run one microbatch and return only the top-32 (token, logit) candidates of its output rows, as
    /// computed on the device by `topk.comp` (the full logits stay in VRAM). Requires `self.topk`.
    pub fn run_cands(&mut self, batch: &Batch) -> Result<Vec<Vec<(u32, f32)>>> {
        self.run_cands_spec(batch, 0)
    }

    /// L-006: candidate path with drafter side effects: spec 1 = committed pass (taps + context-KV injection +
    /// f_rnn), spec 2 = speculative verify batch (taps + injection + conv history, decode kernels).
    pub fn run_cands_spec(&mut self, batch: &Batch, spec: u8) -> Result<Vec<Vec<(u32, f32)>>> {
        ensure!(self.topk, "topk disabled (CHERRY_NO_TOPK / emu): run() the full logits instead");
        let nout = batch.outs.len();
        self.run_cb(batch, true, spec)?;
        let c = &self.card;
        let cd = &c.mb[0].cands;
        let out = (0..nout)
            .map(|r| {
                let ids = cd.read::<u32>(r * TOPK, TOPK);
                let vals = cd.read::<f32>(NOUT * TOPK + r * TOPK, TOPK);
                ids.into_iter().zip(vals).collect()
            })
            .collect();
        c.tune.borrow_mut().save();
        Ok(out)
    }
    /// The four DFlash-2 `fc.weight` tap planes of a committed prefill pass, in row order:
    /// `out[(row * 4 + p) * D ..][..D]` is the pre-visit residual at physical slot 5 / 29 / 47
    /// for p = 0..2 and the final-norm `b.hn` for p = 3. No drafter is loaded: the ordinary
    /// prefill pass is recorded with tap copies into a dedicated buffer.
    /// The caller owns the KV pages / conv state of `seq`; `pos0` is `toks[0]`'s position.
    pub fn prefill_dump_taps(&mut self, seq: usize, pos0: usize, toks: &[u32]) -> Result<Vec<f32>> {
        ensure!(!toks.is_empty() && toks.len() <= NMAX && seq < self.card.nres, "tap dump batch of {} rows in slot {seq} / {}", toks.len(), self.card.nres);
        ensure!(pos0 + toks.len() <= u32::MAX as usize, "tap dump position overflow at {pos0}");
        if self.card.tap_dump.is_none() {
            let bytes = 4 * NMAX * D * 4;
            let dev = self.card.scratch.alloc(&self.card.g, bytes)?;
            let host = self.host_alloc(bytes)?;
            self.card.tap_dump = Some((dev, host));
        }
        let n = toks.len();
        let b = Batch { rows: toks.iter().enumerate().map(|(i, &t)| (seq, (pos0 + i) as u32, t)).collect(), outs: vec![], img_rows: vec![] };
        self.card.tap_dump_on.set(true);
        let ran = self.run(&b);
        self.card.tap_dump_on.set(false);
        ran?;
        let (dev, host) = self.card.tap_dump.as_ref().expect("tap dump buffer");
        self.read_back(dev, host, dev.bytes)?;
        let mut out = vec![0.0f32; n * 4 * D];
        for p in 0..4 {
            let plane = host.read::<f32>(p * NMAX * D, n * D);
            for r in 0..n {
                out[(r * 4 + p) * D..(r * 4 + p + 1) * D].copy_from_slice(&plane[r * D..(r + 1) * D]);
            }
        }
        Ok(out)
    }

    /// L-027: the safety/planning half shared by `run_cb` and `spec_round_begin`. Callers may not
    /// skip any of it (KVarN straddle, multi, tick write, QSA arming, run shape).
    fn plan_batch(&mut self, batch: &Batch, spec: u8, dev_emb: bool) -> Result<RoundPlan> {
        let n = batch.rows.len();
        if spec == 2 && self.card.kvf.kvarn() {
            for w in batch.rows.windows(2) {
                let (g0, g1) = (self.seal_grid(w[0].1), self.seal_grid(w[1].1));
                ensure!(w[0].0 != w[1].0 || g0 == g1,
                    "spec verify batch straddles KVarN seal tile {g0} of slot {} (positions {}, {}): cap the round to {} rows",
                    w[0].0, w[0].1, w[1].1, self.spec_rows_cap(w[0].1 as usize));
            }
        }
        let multi = spec != 2 && batch.rows.windows(2).any(|w| w[0].0 == w[1].0) && std::env::var("AUX_NO_MULTI_PF").is_err();
        let maxkeys = self.write_tick(0, batch, dev_emb, spec)?;
        let mut qsa = false;
        if self.card.qsa.is_some() && self.card.qsa_on.get() && !self.emu && std::env::var("AUX_NO_ATTN3").is_err() && n <= NMAX && self.qsa_all_ok() {
            let (mut runs, mut ok, mut i) = (0usize, true, 0usize);
            while i < n {
                let res = batch.rows[i].0;
                let mut j = i + 1;
                while j < n && batch.rows[j].0 == res {
                    if batch.rows[j].1 != batch.rows[j - 1].1 + 1 { ok = false; }
                    j += 1;
                }
                if self.card.qsa_disarmed[res].get() || batch.rows[i].1 != self.card.qsa_frontier[res].get() { ok = false; }
                runs += 1;
                i = j;
            }
            qsa = ok && runs <= 8;
        }
        // L-039c: on --ram-kv the short-dense arm reads the WHOLE host-RAM frontier through attn3
        // over PCIe (at K=1024 the 4*kblk bound is 4096 keys - a 758-token image turn at ~3.3k
        // depth crawled in dense host attention). Past the exact window the gather arm reads the
        // SAME keys: attn_qsa attends [kme, pos] plus every block < kme - exact while
        // nblk_g <= nsel (depth <= 4K, uniform K: 4*kblk) - through the compact-ID path. Cap the
        // dense arm at the window itself on a host pool; the VRAM-pool bound stays 4*kblk.
        let short_dense = std::env::var("CHERRY_QSA_SHORT").map_or(true, |v| v != "0")
            && self.card.qsa.as_ref().is_some_and(|q| {
                let lim = if self.card.ram.get() != 0 { q.cfg.qw.min(4 * q.cfg.kblk) } else { 4 * q.cfg.kblk };
                maxkeys.0 <= lim
            });
        let qsa_chain = qsa && !short_dense;
        // B1: does this pass run qsa_score/qsa_sel and therefore write `sel` rows 0..n-1? Mirrors
        // the chain gate in `segment_cb` (`pf` = K::pf or AUX_PF_FAM=attn, minus emu/off) and the
        // `n <= QSA_ROWS` ring bound. A verify pass (spec 2) always runs the chain.
        let pf_pass = (n >= gemm_min() || multi || (n >= 2 && pf_fam("attn"))) && !self.emu && !attn_pf_off();
        let sel = qsa_chain && (!pf_pass || spec == 2) && n <= QSA_ROWS;
        let mut qsa_union = false;
        let mut qsa_union8 = false;
        if let Some(qs) = self.card.qsa.as_ref() {
            // Phase 3: runs are the tick's maximal same-res groups. A batched DFly2-KV verify has
            // B<=4 runs of <= 1+W<=8 rows each, so one 8-row union per run stays exact.
            let (mut run_count, mut maxrun, mut i) = (0usize, 0usize, 0usize);
            while i < n {
                let res = batch.rows[i].0;
                let mut j = i + 1;
                while j < n && batch.rows[j].0 == res { j += 1; }
                run_count += 1;
                maxrun = maxrun.max(j - i);
                i = j;
            }
            let cap = qsa_union_cap(qs.cfg.kblk, qs.cfg.qw); // max-layer K: the PART_BYTES guard
            debug_assert!(n <= QSA_ROWS || !qsa_chain, "QSA rings cover {} rows", QSA_ROWS);
            if let Some(qc) = qs.qcache.as_ref() {
                debug_assert!(n > QSA_ROWS || !qsa_chain || qc.req.bytes >= n * qs.cfg.kblk as usize * 12,
                    "qsa req ring too small for {n} rows");
            }
            if qsa_chain && n >= 2 && n <= QSA_ROWS && run_count <= QSA_RUNS && maxrun <= 8
                && (n <= 8 || spec_b4())
                && qs.cfg.kblk <= 2048
                && cap * 392 * 4 * 8 * n <= PART_BYTES
                && std::env::var("CHERRY_QSA_UNION").map_or(true, |v| v != "0") {
                // legacy 4-row bitmap covers all 65536 blocks; the 8-row bitmap covers 32768
                // blocks, so gate it on the ACTIVE depth, not the pool capacity. For n>8 each run
                // gets its own 8-row bitmap and uhead region (CHERRY_SPEC_B4 only).
                let legacy = n <= 4;
                let wide = qsa_union8_opt() && maxkeys.0 <= 131072 && qs.nblk <= 65536;
                if legacy || wide {
                    qsa_union = true;
                    qsa_union8 = wide;
                }
            }
        }
        let runs1 = batch.rows.windows(2).all(|w| w[0].0 == w[1].0);
        // ROI #4: the mode-1 conv commit grid runs once per maximal same-sequence group (the tick's
        // `nseq`). Count them here, once, next to the qsa run walk.
        let nrun = batch.rows.windows(2).filter(|w| w[0].0 != w[1].0).count() as u16 + 1;
        Ok(RoundPlan { multi, maxkeys, qsa, qsa_chain, sel, qsa_union, qsa_union8, runs1, nrun })
    }

    /// Shared part of `run` / `run_cands`: write the tick, record-or-replay, submit, wait.
    fn run_cb(&mut self, batch: &Batch, cands: bool, spec: u8) -> Result<()> {
        self.drain_seal("tick")?;
        let (n, nout) = (batch.rows.len(), batch.outs.len());
        let pl = self.plan_batch(batch, spec, false)?;
        let RoundPlan { multi, maxkeys, qsa, qsa_chain, sel, qsa_union, qsa_union8, runs1, nrun } = pl;
        let cb = self.segment_cb(0, n, nout, multi, cands, spec, maxkeys, qsa, qsa_chain, qsa_union, qsa_union8, runs1, nrun, false, !batch.img_rows.is_empty())?;
        gpu::submit(&self.card.g, self.card.g.cq, cb, self.card.fences[0])?;
        // spin a while before blocking: decode-step latency is the point
        gpu::wait(&self.card.g, self.card.fences[0], 500_000)?;
        // B1: the pass executed; record which sel[] row each resident may still trust.
        self.note_sel_rows(batch, spec, sel);
        // ROI #10-C: the guarded rewind has now executed inside this CB. Retire ctl[3] here (not in
        // the host-only arm path) so a later replay of the unarmed CB variant cannot re-apply it.
        if spec_rewind_merge() && self.rewind_armed {
            self.rewind_armed = false;
            if let Some(d) = &self.card.draft {
                d.ctl.write(3, &[0u32; 1]);
            }
        }
        self.reap_cb();
        let c = &self.card;
        if self.prof {
            let mut p = std::mem::take(&mut self.profile);
            c.recs[0].borrow().profile(&c.g, &mut p)?;
            self.profile = p;
        }
        // L-007: seal newly complete KVarN tiles from this pass's exact rows / the tail ring. Only committed
        // passes (spec 2 = speculative verify may be rolled back, so its tokens are not sealed).
        if spec != 2 && self.card.kvf.kvarn() {
            self.seal_after(batch)?;
        }
        // L-017: a committed pass that ran the QSA appends advances each run's indexer stream to the
        // pass end. A verify pass (spec 2) does not: the accept length decides where the stream is next,
        // and the speculation owner calls qsa_advance(res, next_pos) when the round settles.
        if spec != 2 {
            if qsa {
                let mut i = 0;
                while i < n {
                    let res = batch.rows[i].0;
                    let mut j = i + 1;
                    while j < n && batch.rows[j].0 == res {
                        j += 1;
                    }
                    self.card.qsa_frontier[res].set(batch.rows[j - 1].1 + 1);
                    i = j;
                }
            } else if self.card.qsa.is_some() {
                // Any committed pass that skipped QSA appends leaves a hole in kc/kt for its runs: disarm them.
                let mut i = 0;
                while i < n {
                    let res = batch.rows[i].0;
                    self.card.qsa_disarmed[res].set(true);
                    let mut j = i + 1;
                    while j < n && batch.rows[j].0 == res {
                        j += 1;
                    }
                    i = j;
                }
            }
        }
        // L-009: the sparse block metadata advances with the committed frontier (same rollback-safety argument
        // as seal_after); the first decode step after a prefill therefore already has metadata for the mid region.
        if spec != 2 && self.card.sparse_on.get() && std::env::var("CHERRY_SPARSE_NOMETA").is_err() {
            self.sparse_meta_after(batch)?;
        }
        Ok(())
    }

    /// L-017: the QSA block-key stream of resident slot `res` continues at position `next_pos`.
    /// Called by the speculation owner after a verify round settles (accepted prefix committed,
    /// rejected rows' writes will be overwritten when the stream revisits them - plan L-017),
    /// and by KV rollback (truncate). Never re-arms a disarmed slot: that needs a snapshot restore.
    pub fn qsa_advance(&self, res: usize, next_pos: u32) {
        if self.card.qsa.is_some() && res < self.card.nres {
            self.card.qsa_frontier[res].set(next_pos);
        }
    }

    /// B1: record the sel[] rows the executed pass left valid (free-function form for unit tests).
    fn note_sel_rows(&self, batch: &Batch, spec: u8, wrote: bool) {
        note_sel_rows(&self.card.sel_row, &self.card.last_sel, &batch.rows, spec, wrote);
    }

    /// B1: pin the sel[] row of one resident (`None` = no row may be read). Used by the settle paths
    /// that know the accepted verify row, and by every state replacement.
    pub fn set_sel_row(&self, res: usize, row: Option<u32>) {
        if res < self.card.nres {
            self.card.sel_row[res].set(row.unwrap_or(u32::MAX));
        }
    }

    /// B1: whether the most recent committed pass wrote sel[] rows (a round settle turns it into the
    /// accepted row).
    pub fn last_sel_wrote(&self) -> bool { self.card.last_sel.get() }

    /// L-041: invalidate everything the QSA block cache holds for resident stream `res`: bump the
    /// epoch cell write_tick copies into RowDesc word 8 - every dispatch recorded from the next
    /// tick on sees a new epoch, so tags carrying the old one stop answering (a bump, not an erase:
    /// stale ways simply stop matching, victims get reused by the ordinary stamp order).
    /// Call sites (spec 5.5): every host event that can rewrite / recycle / re-map pool cells a
    /// tag still names - truncate/rollback, snapshot restores, attach/detach/park/drop of a
    /// resident slot, reset_res, bench reseal. Append-only events (qsa_advance, reserve, seal
    /// progress) never bump: pool cells below a slot's sealed frontier keep their content.
    /// No-op when the cache is off (no epoch cells).
    pub fn qsa_cache_bump(&self, res: usize) {
        if let Some(q) = &self.card.qepoch {
            if res < self.card.nres {
                q.bump(res);
            }
        }
    }

    /// L-041: the cache counters (BAR, coherent after the step's fence - the same read discipline
    /// as qsa_sel_read): {visits, enq, hits_keys, misses_keys, fills, evictions, overflow_nodes,
    /// aux}. `None` = the cache is off. Best-effort u64 (per-word carry; probe-only counters).
    pub fn qsa_cache_stats(&self) -> Option<[u64; 8]> {
        let qc = self.card.qsa.as_ref()?.qcache.as_ref()?;
        let w = qc.stats.read::<u32>(0, 16);
        let mut o = [0u64; 8];
        for (i, v) in o.iter_mut().enumerate() {
            *v = (w[2 * i] as u64) | ((w[2 * i + 1] as u64) << 32);
        }
        Some(o)
    }

    /// L-041: host-pool bytes a single cache hit saves, averaged over the eight full-slot recipes:
    /// the K+V cell bytes a key costs on the miss path (block formats: data + scale per kvh;
    /// KVarN: code planes + axis amortization 8 * (16 * (bits - 10) + 8) - KVarN4 lands at the
    /// spec's 1152 B/key, bf16 at 4096 B/key). The probe prints `hits * this` as PCIe avoided.
    pub fn qsa_cache_key_bytes(&self) -> Option<usize> {
        if self.card.qsa.as_ref()?.qcache.is_none() {
            return None;
        }
        let per = |f: u32| {
            if f >= 12 {
                8 * (16 * (f as usize - 10) + 8)
            } else {
                8 * (fmt_cell(f) + fmt_sb(f))
            }
        };
        let kvf = &self.card.kvf;
        let sum: usize = (0..8).map(|s| per(kvf.kfull[s]) + per(kvf.vfull[s])).sum();
        Some(sum / 8)
    }

    /// L-021: the indexer stream state of resident slot `res`: next expected position and armed flag.
    pub fn qsa_stream(&self, res: usize) -> (u32, bool) {
        if self.card.qsa.is_some() && res < self.card.nres {
            (self.card.qsa_frontier[res].get(), !self.card.qsa_disarmed[res].get())
        } else {
            (0, false)
        }
    }

    /// L-021 / hybrid-cache overhaul: snapshot resident slot `res`'s indexer stream at `pos` into a fresh
    /// **pageable** `QsaSnap` (`QSA_NFULL * nblk * QSA_DIDX * 2` block keys + the full 1.125 MiB hidden tail):
    /// one batched device -> staging submission, then a memcpy out. Freeing the snapshot is a plain `Drop` —
    /// no pinned GTT and no bump-arena recycling needed.
    pub fn qsa_save_snap(&self, res: usize, pos: usize) -> Result<QsaSnap> {
        let c = &self.card;
        let q = c.qsa.as_ref().ok_or_else(|| anyhow::anyhow!("qsa buffers absent (--qsa not given)"))?;
        let nblk = (pos / crate::qsa::QSA_BLK).min(q.nblk as usize);
        ensure!(res < c.nres && nblk <= q.nblk as usize, "bad QSA snapshot geometry (res {res}, {nblk} blocks)");
        let kdev = q.nblk as usize * crate::qsa::QSA_DIDX * 2;
        let khl = nblk * crate::qsa::QSA_DIDX * 2;
        let khos = crate::qsa::QSA_NFULL * khl;
        let tend = crate::qsa::QSA_TAIL * crate::qsa::QSA_NEMBD * 4;
        let ktot = crate::qsa::QSA_NFULL * tend;
        let stage = self.state_stage(khos + ktot)?;
        let mut rec = Rec::new(&c.g, false)?;
        rec.begin(&c.g, false)?;
        unsafe {
            for i in 0..crate::qsa::QSA_NFULL {
                if khl != 0 {
                    c.g.device.cmd_copy_buffer(
                        rec.cb,
                        q.kc.buf,
                        stage.buf,
                        &[vk::BufferCopy::default()
                            .src_offset((q.kc.off + (res * crate::qsa::QSA_NFULL + i) * kdev) as u64)
                            .dst_offset((stage.off + i * khl) as u64)
                            .size(khl as u64)],
                    );
                }
                c.g.device.cmd_copy_buffer(
                    rec.cb,
                    q.kt.buf,
                    stage.buf,
                    &[vk::BufferCopy::default()
                        .src_offset((q.kt.off + (res * crate::qsa::QSA_NFULL + i) * tend) as u64)
                        .dst_offset((stage.off + khos + i * tend) as u64)
                        .size(tend as u64)],
                );
            }
        }
        self.submit_rec(&mut rec)?;
        Ok(QsaSnap { pos, nblk, keys: stage.read::<u8>(0, khos), tail: stage.read::<u8>(khos, ktot) })
    }

    /// L-021: restore a saved indexer stream into resident slot `res` (pageable Vecs -> staging -> device)
    /// and arm it at `snap.pos`. This is the re-arm path for fork / cold attach / unpark; the dense-pass
    /// refusal in `segment_cb` stays in force because no pass ever needs to read a host pool densely.
    pub fn qsa_restore(&self, res: usize, snap: &QsaSnap) -> Result<()> {
        let c = &self.card;
        let q = c.qsa.as_ref().ok_or_else(|| anyhow::anyhow!("qsa buffers absent (--qsa not given)"))?;
        let khl = snap.nblk * crate::qsa::QSA_DIDX * 2;
        let khos = crate::qsa::QSA_NFULL * khl;
        let tend = crate::qsa::QSA_TAIL * crate::qsa::QSA_NEMBD * 4;
        let ktot = crate::qsa::QSA_NFULL * tend;
        ensure!(
            res < c.nres && snap.nblk <= q.nblk as usize && snap.keys.len() == khos && snap.tail.len() == ktot,
            "bad QSA snapshot geometry (res {res}, {} blocks, {} + {} B)",
            snap.nblk,
            snap.keys.len(),
            snap.tail.len()
        );
        let kdev = q.nblk as usize * crate::qsa::QSA_DIDX * 2;
        let stage = self.state_stage(khos + ktot)?;
        if khos != 0 {
            stage.write(0, &snap.keys);
        }
        stage.write(khos, &snap.tail);
        let mut rec = Rec::new(&c.g, false)?;
        rec.begin(&c.g, false)?;
        unsafe {
            for i in 0..crate::qsa::QSA_NFULL {
                if khl != 0 {
                    c.g.device.cmd_copy_buffer(
                        rec.cb,
                        stage.buf,
                        q.kc.buf,
                        &[vk::BufferCopy::default()
                            .src_offset((stage.off + i * khl) as u64)
                            .dst_offset((q.kc.off + (res * crate::qsa::QSA_NFULL + i) * kdev) as u64)
                            .size(khl as u64)],
                    );
                }
                c.g.device.cmd_copy_buffer(
                    rec.cb,
                    stage.buf,
                    q.kt.buf,
                    &[vk::BufferCopy::default()
                        .src_offset((stage.off + khos + i * tend) as u64)
                        .dst_offset((q.kt.off + (res * crate::qsa::QSA_NFULL + i) * tend) as u64)
                        .size(tend as u64)],
                );
            }
        }
        self.submit_rec(&mut rec)?;
        self.card.qsa_frontier[res].set(snap.pos as u32);
        self.card.qsa_disarmed[res].set(false);
        self.set_sel_row(res, None); // B1: a restored snapshot carries no sel[] row
        // L-041: a re-arm may re-map the slot's pages to the snapshot's page set (attach does the
        // same bump; keeping it here too means no re-arm path can serve pre-restore cells)
        self.qsa_cache_bump(res);
        if std::env::var("CHERRY_QSA_LOG").is_ok() {
            eprintln!("qsa: res {res} re-armed from a {}-token snapshot", snap.pos);
        }
        // L-027 parity diagnostic (CHERRY_QSA_LOG / CHERRY_QSA_VERIFY): read the restored stream back and
        // assert it matches the snapshot byte-for-byte. `selftest --filter ckpt` under `--qsa` reproduces a
        // bit-exact prefix (263 steps) then a divergent full-rewind replay; this check splits the two
        // candidate causes - a restore that did not land (copy geometry / staging / submit) vs a faithful
        // restore whose divergence lives downstream (re-append / select / gather).
        if std::env::var("CHERRY_QSA_LOG").is_ok() || std::env::var("CHERRY_QSA_VERIFY").is_ok() {
            let mut rec = Rec::new(&c.g, false)?;
            rec.begin(&c.g, false)?;
            unsafe {
                for i in 0..crate::qsa::QSA_NFULL {
                    if khl != 0 {
                        c.g.device.cmd_copy_buffer(
                            rec.cb,
                            q.kc.buf,
                            stage.buf,
                            &[vk::BufferCopy::default()
                                .src_offset((q.kc.off + (res * crate::qsa::QSA_NFULL + i) * kdev) as u64)
                                .dst_offset((stage.off + i * khl) as u64)
                                .size(khl as u64)],
                        );
                    }
                    c.g.device.cmd_copy_buffer(
                        rec.cb,
                        q.kt.buf,
                        stage.buf,
                        &[vk::BufferCopy::default()
                            .src_offset((q.kt.off + (res * crate::qsa::QSA_NFULL + i) * tend) as u64)
                            .dst_offset((stage.off + khos + i * tend) as u64)
                            .size(tend as u64)],
                    );
                }
            }
            self.submit_rec(&mut rec)?;
            let back_k = stage.read::<u8>(0, khos);
            let back_t = stage.read::<u8>(khos, ktot);
            if let Some(o) = back_k.iter().zip(snap.keys.iter()).position(|(a, b)| a != b) {
                let (layer, blk, byte) = (o / khl.max(1), (o % khl.max(1)) / 256, o % 256);
                anyhow::bail!(
                    "qsa: restore verify FAILED res {res}: layer {layer} block {blk} byte {byte} want {:02x} got {:02x} ({} blocks, frontier {})",
                    snap.keys[o],
                    back_k[o],
                    snap.nblk,
                    self.card.qsa_frontier[res].get()
                );
            }
            if let Some(o) = back_t.iter().zip(snap.tail.iter()).position(|(a, b)| a != b) {
                anyhow::bail!(
                    "qsa: restore verify FAILED res {res}: tail layer {} slot {} byte {} want {:02x} got {:02x}",
                    o / tend,
                    (o % tend) / (crate::qsa::QSA_NEMBD * 4),
                    o % (crate::qsa::QSA_NEMBD * 4),
                    snap.tail[o],
                    back_t[o]
                );
            }
            eprintln!("qsa: restore verify res {res} OK ({} + {ktot} B)", snap.keys.len());
        }
        Ok(())
    }

    /// L-021: invalidate a slot whose prefix has no indexer cache (a state move without a snapshot).
    pub fn qsa_disarm(&self, res: usize) {
        if self.card.qsa.is_some() && res < self.card.nres {
            self.card.qsa_disarmed[res].set(true);
            self.set_sel_row(res, None); // B1: dense until restart, so no sel[] row is trusted
            // L-041: disarm precedes state moves whose pages may be rewritten before the re-arm
            // (dense passes ignore the cache, but the cells must not survive to the re-armed stream)
            self.qsa_cache_bump(res);
        }
    }


    /// L-017 Phase B v1: make the KV pool host-resident. Allocates `pages_total` pages of pinned host
    /// RAM (64-page chunks, zero-filled), copies the VRAM pool pages [0, pages_copy) out, then points
    /// every pool reference (attention reads, kvq commits, seals) at the host chunk table. From here
    /// only QSA-masked passes may touch the pool (segment_cb refuses dense passes: a dense read of a
    /// host pool is O(depth^2) PCIe bytes). Recorded replays are invalidated (they encode the old
    /// base address). Bench depths past the VRAM pool simply pass pages_copy < pages_total: those
    /// pages exist only as zeros in host RAM.
    pub fn qsa_ram_evict(&mut self, pages_copy: usize, pages_total: usize) -> Result<()> {
        let c = &self.card;
        anyhow::ensure!(c.qsa.is_some(), "the RAM pool needs --qsa (only masked passes can read it)");
        if c.ram.get() != 0 {
            // L-017b --ram-kv boot: the pool is already a pinned host arena covering npages; a
            // request inside that footprint (the bench-ram path) is the no-op it describes
            ensure!(pages_copy == 0 && pages_total <= c.npages, "the KV pool is already host-resident (evict({pages_copy}, {pages_total}) vs boot pool {} pages)", c.npages);
            eprintln!("{}: KV pool already host-resident (--ram-kv): {pages_total} pages reused", c.g.name);
            return Ok(());
        }
        ensure!(pages_copy <= pages_total && pages_total > 0 && pages_total <= MAXPAGES, "bad eviction range {pages_copy}/{pages_total}");
        let pb = c.page_bytes;
        // One pinned host arena for the whole pool: Cache.base stays a plain device address (host
        // memory has one too), so pool addressing needs no shader-side remap - a uint64_t
        // buffer_reference in the shader kernels wedges the RADV compute ring (L-017).
        let host = Arena::new(Place::Host, 0).alloc(&c.g, pages_total * pb)?;
        let zero = vec![0u8; 1 << 20];
        for o in (0..pages_total * pb).step_by(zero.len()) {
            let n = zero.len().min(pages_total * pb - o);
            host.write::<u8>(o, &zero[..n]);
        }
        // batched D2H of the committed pages in one submission (PCIe-bound)
        let regs: Vec<vk::BufferCopy> = (0..pages_copy)
            .map(|p| vk::BufferCopy::default().src_offset((c.pool.off + p * pb) as u64).dst_offset((host.off + p * pb) as u64).size(pb as u64))
            .collect();
        if !regs.is_empty() {
            let mut rec = Rec::new(&c.g, false)?;
            rec.begin(&c.g, false)?;
            unsafe { c.g.device.cmd_copy_buffer(rec.cb, c.pool.buf, host.buf, &regs) };
            self.submit_rec(&mut rec)?;
        }
        c.ram.set(host.addr);
        c.ram_host.borrow_mut().push(host);
        // replayed segments and draft segments encode the old pool base: drop them (re-record lazily)
        for r in c.recs.iter() {
            r.borrow_mut().step = None;
        }
        c.cache.borrow_mut().clear();
        c.dcache.borrow_mut().clear();
        eprintln!("{}: KV pool -> host RAM: {pages_total} pages ({} MiB pinned, {} copied out)", c.g.name, pages_total * pb >> 20, pages_copy * pb >> 20);
        Ok(())
    }

    /// Seal every KVarN pool tile that is now fully committed for each sequence in the batch (engine LOG L-007).
    /// L-018: every source row is read from the per-slot bf16 tail ring (kv_tail filled this pass's rows during
    /// the pass). The shared f32 K / V scratch is NOT a source: every visit's qkvr rewrites it, so after the
    /// batch it holds only the last visit's rows (the L-007 wrong-layer bug).
    fn seal_after(&mut self, batch: &Batch) -> Result<()> {
        let mut i = 0;
        while i < batch.rows.len() {
            let (res, pos0, _) = batch.rows[i];
            let mut j = i;
            while j < batch.rows.len() && batch.rows[j].0 == res {
                j += 1;
            }
            let end = pos0 + (j - i) as u32; // a committed pass: every row commits
            self.seal_upto(res, end, end)?;
            i = j;
        }
        if std::env::var("CHERRY_KV_DUMP").is_ok() {
            let staging = self.host_alloc(4 << 20)?; // [8 tiles | ring rows | scratch rows | tick | ring dump]
            self.kv_audit(batch, &staging)?;
        }
        Ok(())
    }

    /// Seal every KVarN tile of resident slot `res` fully covered by the committed length `committed`
    /// (the sealed frontier advances to `committed / 128 * 128`). Seal sources are the bf16 tail ring,
    /// which only spans the last `tail_cap` rows up to `pass_end` (a verify batch's pass end includes
    /// the rejected ghosts; the committed prefix is what gets sealed - L-020a). Runs per committed
    /// pass (seal_after) and per settled verify round (spec_after_round).
    /// L-027 R2: a consumed seal CB is freed only after its fence wait proves completion; a failed
    /// wait parks it until a later successful wait on the same queue-serialized fence.
    fn reap_cb(&mut self) {
        if self.card.cb_retire.is_empty() { return; }
        let g = &self.card.g;
        match gpu::fence_done(g, self.card.fences[0]) {
            Ok(true) => {
                let dead = std::mem::take(&mut self.card.cb_retire);
                let cbs: Vec<_> = dead.iter().map(|r| r.cb).collect();
                unsafe { g.device.free_command_buffers(g.pool, &cbs) };
            }
            _ => {}
        }
    }

    /// L-027 R1: PEEK across the fallible submit; take() only on Ok. A failed submit never enqueued
    /// the CB, so the seal stays pending for the next drain point.
    fn drain_seal(&mut self, what: &str) -> Result<()> {
        let Some(r) = self.pending_seal.as_ref() else { return Ok(()); };
        let g = &self.card.g;
        let fence = self.card.fences[0];
        gpu::submit(g, g.cq, r.cb, fence)?;
        let r = self.pending_seal.take().unwrap();
        let w = gpu::wait(g, fence, 500_000);
        match w {
            Ok(()) => unsafe { g.device.free_command_buffers(g.pool, &[r.cb]) },
            Err(_) => self.card.cb_retire.push(r),
        }
        self.reap_cb();
        if what == "debug" { /* call-site marker for CHERRY_KV_DEBUG */ }
        w
    }

    /// Non-handoff path: record, submit and wait exactly as before, freeing after an Ok wait only.
    fn seal_upto_tagged(&mut self, res: usize, committed: u32, pass_end: u32, tag: &str) -> Result<()> {
        let Some(rec) = self.seal_upto_record(res, committed, pass_end, tag)? else { return Ok(()); };
        let g = &self.card.g;
        let fence = self.card.fences[0];
        gpu::submit(g, g.cq, rec.cb, fence)?;
        let w = gpu::wait(g, fence, 500_000);
        match w {
            Ok(()) => unsafe { g.device.free_command_buffers(g.pool, &[rec.cb]) },
            Err(_) => self.card.cb_retire.push(rec),
        }
        self.reap_cb();
        w
    }

    fn seal_upto(&mut self, res: usize, committed: u32, pass_end: u32) -> Result<()> {
        self.seal_upto_tagged(res, committed, pass_end, "c")
    }

    fn seal_upto_record(&mut self, res: usize, committed: u32, pass_end: u32, tag: &str) -> Result<Option<Rec>> {
        let c = &self.card;
        let g = &c.g;
        let ks: Vec<usize> = (0..8).filter(|&s| c.kvf.kfull[s] >= 12).collect();
        if ks.is_empty() {
            return Ok(None);
        }
        let tail_cap = c.tail_cap as u32;
        let tres = (c.kvf.ntslots() * 2 * c.tail_cap * 1024) as u32;
        // L-020a3 debug: CHERRY_SEAL_DUMP=dir copies out every tile a seal writes (raw pool bytes) so the
        // per-round (spec) stream and the committed stream can be byte-diffed tile by tile.
        let dump = std::env::var("CHERRY_SEAL_DUMP").ok().filter(|d| c.ram.get() == 0 && !d.is_empty());
        let dfilter = std::env::var("CHERRY_SEAL_DUMP_RES").ok().and_then(|v| v.trim().parse::<usize>().ok());
        let dump_on = dump.is_some() && dfilter.map_or(true, |w| w == res);
        let cur = c.sealed.read::<u32>(res * 8, 8);
        let (jobs, tile0) = seal_plan(res, &ks, &cur, |s| c.kvf.tslot(s), committed, pass_end, c.kvf.seal_lag as u32, tail_cap)?;
        // Tile-0 frontier announcements are host-side: they land even on a zero-dispatch step.
        for &(slot, hi) in &tile0 {
            c.sealed.write(res * 8 + slot, &[hi]);
        }
        let mut newly: Vec<(usize, u32)> = vec![];
        if dump_on {
            for j in &jobs {
                for t in j.t0..j.hi / 128 {
                    newly.push((j.slot, t));
                }
            }
        }
        if let Some(dir) = dump.as_ref() {
            // preserve the debug side effect even when this step seals nothing
            std::fs::create_dir_all(dir).ok();
        }
        // ROI #3: no dispatches -> no CB allocation, no begin/end, no submit, no fence wait. The host
        // frontier writes above already ran, so `sealed` stays byte-identical to the old always-record path.
        if jobs.is_empty() {
            return Ok(None);
        }
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        {
            let pt0 = c.pt.addr + (res as u64) * (MAXPAGES as u64 * 4);
            for j in &jobs {
                let push = Push::new()
                    .p(c.tail.addr)
                    .p(c.pool_base())
                    .p(c.page_bytes as u64)
                    .p(c.slot_off[j.slot] as u64)
                    .p(pt0)
                    .u(tail_cap)
                    .u(j.t0)
                    .u(j.slot as u32)
                    .u(res as u32)
                    .u(j.idx as u32)
                    .u(tres)
                    .u((KVG_GAUGE.with(|g| *g) & 1u32) | (((KVG_MSE.with(|g| *g) != 0) as u32) << 1));
                let p = g.pipe("kvarn_seal", &c.kvf.spec(Kind::Full(j.slot)))?;
                rec.dispatch(g, &p, &push, (j.ntiles, 8, 2));
                // dispatch recorded -> advance the frontier (a pipe failure above leaves it untouched)
                c.sealed.write(res * 8 + j.slot, &[j.hi]);
            }
        }
        rec.end(g)?;
        if let Some(dir) = dump {
            let staging = self.host_arena.borrow_mut().alloc(g, 1 << 21)?;
            for &(slot, t) in &newly {
                for kv in 0..2usize {
                    let fmt = if kv == 0 { c.kvf.kfull[slot] } else { c.kvf.vfull[slot] };
                    let tbf = 2048 * (fmt - 10) as usize + 1024;
                    let kplane = pool_plane_bytes(c.kvf.kfull[slot]);
                    let pt = c.pt.read::<u32>(res * MAXPAGES, (((t + 1) * 128 + 255) / 256) as usize);
                    let page = pt[((128 * t + 64) >> 8) as usize] as usize;
                    let mut rec2 = Rec::new(g, false)?;
                    rec2.begin(g, false)?;
                    for kvh in 0..8usize {
                        let off = page * c.page_bytes
                            + c.slot_off[slot]
                            + if kv == 1 { kplane } else { 0 }
                            + (kvh * 2 + (t & 1) as usize) * tbf;
                        rec2.copy_at(g, &c.pool, off, &staging, kvh * tbf, tbf);
                    }
                    rec2.end(g)?;
                    let f2 = g.fence()?;
                    gpu::submit(g, g.cq, rec2.cb, f2)?;
                    gpu::wait(g, f2, 0)?;
                    unsafe {
                        g.device.destroy_fence(f2, None);
                        g.device.free_command_buffers(g.pool, &[rec2.cb]);
                    }
                    let mut out = Vec::with_capacity(8 * tbf);
                    for kvh in 0..8usize {
                        out.extend(staging.read::<u8>(kvh * tbf, tbf).iter());
                    }
                    std::fs::write(format!("{dir}/seal{tag}-r{res}s{slot}t{t}{}.bin", if kv == 0 { "K" } else { "V" }), &out)?;
                }
            }
        }
        Ok(Some(rec))
    }

    /// L-020a debug: raw copy-out of resident slot `res`'s tail ring (all tail slots, both planes) to
    /// L-018 root-cause audit (CHERRY_KV_DUMP=dir): reconstruct every KVarN pool tile sealed so far for this
    /// batch on the host with the exact `kvn_row8` loader model and compare against the exact truth rows - the
    /// bf16 tail ring (the only seal source; positions outside the ring window are skipped, their sources are
    /// no longer observable). One batched device->host copy per (tile, plane). Prints a relerr line per
    /// (tile, plane) - it must sit at the format's quantization noise (~0.02 at 6 bit) - and dumps
    /// [recon | truth] f32 tiles whose relerr exceeds the gate (L-018: the wrong-layer bug showed rel ~1.0).
    fn kv_audit(&self, batch: &Batch, staging: &gpu::Slice) -> Result<()> {
        let dir = std::env::var("CHERRY_KV_DUMP").unwrap();
        let c = &self.card;
        if c.ram.get() != 0 {
            return Ok(()); // the audit reads the VRAM pool slice; a host-resident pool is not covered
        }
        std::fs::create_dir_all(&dir).ok();
        let res_only: usize = std::env::var("CHERRY_KV_DUMP_RES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(usize::MAX);
        let ks: Vec<usize> = (0..8).filter(|&s| c.kvf.kfull[s] >= 12).collect();
        let mut front: Vec<(usize, u32)> = vec![]; // (res, frontier) per run
        let mut i = 0;
        while i < batch.rows.len() {
            let (res, pos0, _) = batch.rows[i];
            let mut j = i + 1;
            while j < batch.rows.len() && batch.rows[j].0 == res {
                j += 1;
            }
            front.push((res, pos0 + (j - i) as u32));
            i = j;
        }
        let tail_cap = c.tail_cap;
        let ntslots = c.kvf.ntslots();
        const TBM: usize = 2048 * 8 + 1024; // widest KVarN tile (8 bit)
        let off_ring = 8 * TBM;
        for &(res, frontier) in &front {
            if res_only != usize::MAX && res != res_only {
                continue;
            }
            for &slot in &ks {
                let (kf, vf) = (c.kvf.kfull[slot], c.kvf.vfull[slot]);
                let tb = |f: u32| 2048 * (f - 10) as usize + 1024;
                let hi = c.sealed.read::<u32>(res * 8 + slot, 1)[0] as usize;
                let ts = c.kvf.tslot(slot);
                let ntiles = hi / 128;
                if ntiles == 0 {
                    continue;
                }
                let pt = c.pt.read::<u32>(res * MAXPAGES, (ntiles * 128 + 255) / 256);
                for t in 0..ntiles {
                    // tile 0 is permanently exact; ring rows are valid only inside [frontier - ring_cap, frontier)
                    let ring_cap = tail_cap.saturating_sub(128);
                    if t > 0 && frontier as usize > 128 && 128 * t + 128 <= (frontier as usize).saturating_sub(ring_cap) {
                        continue;
                    }
                    let page = pt[(128 * t + 64) >> 8] as usize;
                    for kv in 0..2usize {
                        let fmt = if kv == 0 { kf } else { vf };
                        let tbf = tb(fmt);
                        let kplane = pool_plane_bytes(kf);
                        let mut rec = gpu::Rec::new(&c.g, false)?;
                        rec.begin(&c.g, false)?;
                        for kvh in 0..8usize {
                            let off = page * c.page_bytes
                                + c.slot_off[slot]
                                + if kv == 1 { kplane } else { 0 }
                                + (kvh * 2 + (t & 1)) * tbf;
                            rec.copy_at(&c.g, &c.pool, off, staging, kvh * TBM, tbf);
                            for r in 0..128usize {
                                let pos = 128 * t + r;
                                let idx = tail_idx(pos, tail_cap);
                                let off = ((res * ntslots + ts) * 2 + kv) * tail_cap * 2048 + idx * 2048 + kvh * 256;
                                rec.copy_at(&c.g, &c.tail, off, staging, off_ring + (r * 8 + kvh) * 256, 256);
                            }
                        }
                        rec.end(&c.g)?;
                        let f = c.g.fence()?;
                        gpu::submit(&c.g, c.g.cq, rec.cb, f)?;
                        gpu::wait(&c.g, f, 0)?;
                        unsafe {
                            c.g.device.destroy_fence(f, None);
                            c.g.device.free_command_buffers(c.g.pool, &[rec.cb]);
                        }
                        let mut recon = vec![0.0f32; 8 * 128 * 128];
                        let mut truth = vec![0.0f32; 8 * 128 * 128];
                        for kvh in 0..8usize {
                            let bytes = staging.read::<u8>(kvh * TBM, tbf);
                            for r in 0..128usize {
                                let row = crate::selftest::kvarn_row(&bytes, fmt, r, kv == 0);
                                let blk = kvh * 128 * 128 + r * 128;
                                recon[blk..blk + 128].copy_from_slice(&row);
                                let tr = staging.read::<u8>(off_ring + (r * 8 + kvh) * 256, 256);
                                for (d, tv) in truth[blk..blk + 128].iter_mut().enumerate() {
                                    *tv = crate::selftest::bf16_val(u16::from_le_bytes([tr[2 * d], tr[2 * d + 1]]));
                                }
                            }
                        }
                        let mut se = 0.0f64;
                        let mut sx = 0.0f64;
                        let mut mx = 0.0f64;
                        for (a, b) in recon.iter().zip(&truth) {
                            let d = *a as f64 - *b as f64;
                            se += d * d;
                            sx += *b as f64 * *b as f64;
                            if d.abs() > mx {
                                mx = d.abs();
                            }
                        }
                        let rel = (se / sx.max(1e-30)).sqrt();
                        let name = if kv == 0 { "K" } else { "V" };
                        eprintln!("kvaudit res{res} slot{slot} tile{t} {name}: rel {rel:.4} maxabs {mx:.2}");
                        if rel > 0.05 {
                            let mut o = Vec::with_capacity(2 * recon.len());
                            o.extend(recon.iter().chain(truth.iter()));
                            let raw: Vec<u8> = o.iter().flat_map(|v: &f32| v.to_le_bytes()).collect();
                            std::fs::write(format!("{dir}/res{res}-slot{slot}-tile{t}-{name}.f32"), raw)?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Toggle training-free sparse attention at depth (LOG L-009); requires the buffers (CHERRY_SPARSE != 0).
    /// Recorded command buffers depend on it, so the replay cache is dropped on every change.
    pub fn set_sparse(&mut self, on: bool) -> Result<()> {
        ensure!(self.card.sparse.is_some() || !on, "sparse buffers absent (CHERRY_SPARSE=0)");
        if self.card.sparse_on.get() != on {
            self.card.sparse_on.set(on);
            self.card.cache.borrow_mut().clear();
        }
        Ok(())
    }

    /// L-017 probes: read one layer's block-score row of the last scored decode batch (needs a host-mapped
    /// scratch: debug build / AUX_DEBUG=1). Empty when the scratch is not host-mapped.
    pub fn qsa_score_read(&self, row: usize, layer: usize) -> Vec<f32> {
        let q = self.card.qsa.as_ref().expect("qsa buffers absent");
        if q.score.ptr.is_null() {
            return vec![];
        }
        q.score.read::<f32>((layer * QSA_ROWS + row) * q.nblk as usize, q.nblk as usize)
    }

    /// binary16 -> f32 (probe read-backs only)
    fn f16_f32(h: u16) -> f32 {
        let sign = ((h >> 15) & 1) as u32;
        let exp = ((h >> 10) & 0x1F) as u32;
        let man = (h & 0x3FF) as u32;
        let (e, m) = match exp {
            0 => (0u32, man << 13),
            31 => (0xFFu32, man << 13),
            _ => (exp - 15 + 127, man << 13),
        };
        f32::from_bits((sign << 31) | (e << 23) | m)
    }

    /// L-017 probes: raw indexer tensors (AUX_MAP_SCRATCH=1): the per-(res,layer) hidden tail (4 x 2304 f32)
    /// and one pooled block key (128 f32).
    pub fn qsa_kt_read(&self, res: usize, layer: usize) -> Vec<f32> {
        let q = self.card.qsa.as_ref().expect("qsa buffers absent");
        if q.kt.ptr.is_null() {
            return vec![];
        }
        q.kt.read::<f32>((res * 8 + layer) * (crate::qsa::QSA_TAIL * crate::qsa::QSA_NEMBD), crate::qsa::QSA_TAIL * crate::qsa::QSA_NEMBD)
    }

    pub fn qsa_kc_read(&self, res: usize, layer: usize, blk: usize) -> Vec<f32> {
        let q = self.card.qsa.as_ref().expect("qsa buffers absent");
        if q.kc.ptr.is_null() {
            return vec![];
        }
        let raw = q.kc.read::<u16>(((res * 8 + layer) * q.nblk as usize + blk) * crate::qsa::QSA_DIDX, crate::qsa::QSA_DIDX);
        raw.iter().map(|&h| Self::f16_f32(h)).collect()
    }

    /// L-017 probes: the last visit's 4-head indexed query for one row of one layer (512 f32).
    pub fn qsa_qi_read(&self, row: usize, layer: usize) -> Vec<f32> {
        let q = self.card.qsa.as_ref().expect("qsa buffers absent");
        if q.qi.ptr.is_null() {
            return vec![];
        }
        q.qi.read::<f32>((layer * QSA_ROWS + row) * (crate::qsa::QSA_HIDX * crate::qsa::QSA_DIDX), crate::qsa::QSA_HIDX * crate::qsa::QSA_DIDX)
    }

    /// L-017 probes: row `r` of this-visit scratch buffer `j` of the attn block (2304 f32; the last recorded
    /// visit for that slot owns the buffer). j = 0 is the q_proj input, 1 the k_proj input. CHERRY_QSA_DUMP
    /// consumers replaying against the QSAW file must read wq ROW-major f16[512 x 2304] (only wk is
    /// in-dim-major - see the qsa.rs layout note).
    pub fn nrm_row_read(&self, j: usize, r: usize) -> Vec<f32> {
        let b = &self.card.bufs;
        if b.nrm[j].ptr.is_null() {
            return vec![];
        }
        b.nrm[j].read::<f32>(r * 2304, 2304)
    }

    /// L-017 probes: read one (row, slot) selection list (K i32 block ids, -1 pad) of the last decode batch.
    /// `sel` is [QSA_ROWS][QSA_NFULL][kblk]: the row stride is 8 slots, not 32.
    pub fn qsa_sel_read(&self, row: usize, slot: usize) -> Vec<i32> {
        let q = self.card.qsa.as_ref().expect("qsa buffers absent");
        if q.sel.ptr.is_null() {
            return vec![];
        }
        let k = q.cfg.kblk as usize;
        q.sel.read::<i32>(crate::qsa::max_sel_index(row, slot) * k, k)
    }

    /// Toggle the trained QSA indexer path (plan L-017); requires the buffers (--qsa / CHERRY_QSA).
    pub fn set_qsa(&mut self, on: bool) -> Result<()> {
        ensure!(self.card.qsa.is_some() || !on, "qsa buffers absent (--qsa not given)");
        self.card.qsa_on.set(on);
        Ok(())
    }

    /// Sparse settings for host-side tooling: (method, unit32, keep-fraction, bg compensation).
    pub fn sparse_params(&self) -> (u32, u32, f32, bool) {
        match self.card.sparse.as_ref() {
            Some(sp) => (sp.method, sp.unit32, f32::from_bits(sp.frac_bits), sp.bg),
            None => (0, 1, 0.0, false),
        }
    }

    /// L-009 oracle probes: overwrite the whole mask buffer (rows x 64 x 1024 u32 words, row 0 first).
    pub fn sparse_mask_write(&self, words: &[u32]) -> Result<()> {
        let sp = self.card.sparse.as_ref().ok_or_else(|| anyhow::anyhow!("sparse buffers absent (CHERRY_SPARSE=0)"))?;
        ensure!(words.len() == SPARSE_ROWS * 64 * 1024, "mask has {} words", words.len());
        sp.mask.write(0, words);
        Ok(())
    }

    /// L-009 probes: read back the live mask buffer (rows x 64 x 1024 u32 words).
    pub fn sparse_mask_read(&self) -> Vec<u32> {
        let sp = self.card.sparse.as_ref().expect("sparse buffers absent");
        sp.mask.read::<u32>(0, SPARSE_ROWS * 64 * 1024)
    }

    /// L-009 probes: read back one score row (64 sg x 32768 f32) of the last scored decode batch.
    /// Empty when scratch is not host-mapped (release builds; set AUX_DEBUG=1 to map it).
    pub fn sparse_score_read(&self, row: usize) -> Vec<f32> {
        let sp = self.card.sparse.as_ref().expect("sparse buffers absent");
        if sp.score.ptr.is_null() {
            return vec![];
        }
        sp.score.read::<f32>(row * 64 * 32768, 64 * 32768)
    }

    /// L-009 probes: read back the whole 32-key metadata table (f16 bit patterns, [sg][blk][192]).
    pub fn sparse_m1_read(&self) -> Vec<u16> {
        let sp = self.card.sparse.as_ref().expect("sparse buffers absent");
        if sp.m1.ptr.is_null() {
            return vec![];
        }
        sp.m1.read::<u16>(0, 64 * 8192 * 192)
    }

    /// L-009 probes: read back the exact per-block log-mass dump of the last mass-mode decode batch:
    /// row-major [(slot * 8 + g) x 8192 blocks][3 heads] f32, `rows` rows concatenated.
    pub fn sparse_mass_read(&self, rows: usize) -> Vec<f32> {
        let sp = self.card.sparse.as_ref().expect("sparse buffers absent");
        sp.mass_buf.read::<f32>(0, rows * 64 * 8192 * 3)
    }

    /// Write 32-key block metadata for everything the committed passes have filled (LOG L-009, the sparse
    /// counterpart of seal_after): per full non-KVarN slot, blocks [meta_end, (pos0 + nres) / 32). Only
    /// committed positions are covered, so a block's metadata is written after its last rewrite.
    fn sparse_meta_after(&mut self, batch: &Batch) -> Result<()> {
        let c = &self.card;
        let sp = match c.sparse.as_ref() {
            Some(s) => s,
            None => return Ok(()),
        };
        let g = &c.g;
        let ks: Vec<usize> = (0..8).filter(|&s| c.kvf.kfull[s] < 12 && c.kvf.vfull[s] < 12).collect();
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        let mut i = 0;
        while i < batch.rows.len() {
            let (res, pos0, _) = batch.rows[i];
            let mut j = i;
            while j < batch.rows.len() && batch.rows[j].0 == res {
                j += 1;
            }
            let hi = ((pos0 as usize + (j - i)) / 32) as u32;
            let pt0 = c.pt.addr + (res as u64) * (MAXPAGES as u64 * 4);
            for &slot in &ks {
                let cur = sp.meta_end.read::<u32>(res * 8 + slot, 1)[0];
                if hi > cur {
                    let npages = hi.div_ceil(8) - cur / 8;
                    let push = Push::new()
                        .p(c.pool_base())
                        .p(pt0)
                        .p(sp.m1.addr)
                        .p(sp.m2.addr)
                        .p(sp.m3.addr)
                        .p(c.page_bytes as u64)
                        .p(c.slot_off[slot] as u64)
                        .u(hi)
                        .u(cur)
                        .u(slot as u32)
                        .u(sp.method);
                    let p = g.pipe("attn_meta", &c.kvf.spec(Kind::Full(slot)))?;
                    rec.dispatch(g, &p, &push, (npages, 8, 1));
                    sp.meta_end.write(res * 8 + slot, &[hi]);
                }
            }
            i = j;
        }
        rec.end(g)?;
        let f = g.fence()?;
        gpu::submit(g, g.cq, rec.cb, f)?;
        gpu::wait(g, f, 0)?;
        unsafe {
            g.device.destroy_fence(f, None);
            g.device.free_command_buffers(g.pool, &[rec.cb]);
        }
        Ok(())
    }

    /// Run microbatches in order: one GPU has nothing to interleave them with; the guarantee that matters is that a
    /// later batch sees an earlier batch's KV / state (consecutive chunks of one sequence). Returns each one's logits.
    pub fn run_many(&mut self, batches: &[Batch]) -> Result<Vec<Vec<Vec<f32>>>> {
        ensure!(!batches.is_empty(), "no microbatches");
        batches.iter().map(|b| self.run(b)).collect()
    }

    /// `run_many` with the top-32 candidate reduction (L-005), see `run_cands`.
    pub fn run_many_cands(&mut self, batches: &[Batch]) -> Result<Vec<Vec<Vec<(u32, f32)>>>> {
        ensure!(!batches.is_empty(), "no microbatches");
        batches.iter().map(|b| self.run_cands(b)).collect()
    }

    // ---- speculative decoding (LOG L-006) ---------------------------------------------------------------

    /// Whether a DSpark drafter is loaded.
    pub fn has_draft(&self) -> bool {
        self.card.draft.is_some()
    }

    /// Phase 3: how many attached speculative slots this bundle allows. Batched rounds are
    /// DFly2-KV-only (zero draft KV / conv state, so no per-slot ring duplication) and opt-in.
    pub fn spec_batch(&self) -> usize {
        if spec_b4() && self.card.draft.as_ref().is_some_and(|d| d.hp.kind == crate::dspark::DraftKind::Dfly2Kv) { 4 } else { 1 }
    }

    /// L-020a4: can `attn_qsa` decode full-attention slot `slot`'s pool format? Block formats (< 12)
    /// always can (the kernel's tail split is inert for them: `sealed == base` without KVarN). KVarN
    /// (>= 12) needs this stage's gather + bf16 tail fallback: `QSA_KVN`. One predicate for the
    /// per-visit indexer gate (`qsa_full`: append + select + the attn_qsa dispatch) and the
    /// per-batch arming check in `run_cb` - they must agree or the frontier advances over a stream
    /// with no indexer keys (the L-017b `--ram-kv` + KVarN hole).
    pub fn qsa_slot_ok(&self, slot: usize) -> bool {
        self.card.kvf.spec(Kind::Full(slot))[0] < 12 || (self.card.kvf.kvarn() && QSA_KVN)
    }

    /// A QSA batch arms only if EVERY full slot's indexer appends would run under the same predicate
    /// `qsa_full` uses: one gated slot inside an otherwise-armed batch means the sel[] stream is
    /// incomplete while the per-batch frontier keeps advancing.
    pub fn qsa_all_ok(&self) -> bool {
        (0..8).all(|i| self.qsa_slot_ok(i))
    }

    /// Committed positions the drafter's context KV can hold (its share of the VRAM above the pool floor).
    /// and DFly2-KV (read-only target KV): `usize::MAX` means "no cap" to serve / spec-check.
    pub fn draft_ctx(&self) -> usize {
        self.card.draft.as_ref().map_or(0, |d| d.dctx)
    }

    /// DFlash-2 / DFly2-KV selector sampling controls (no-op for stock DSpark / 2DSD).
    pub fn set_draft_sampling(&self, temp: f32, greedy: bool, draws: [f32; 7]) {
        if let Some(d) = self.card.draft.as_ref() {
            if matches!(d.hp.kind, crate::dspark::DraftKind::Dflash2 | crate::dspark::DraftKind::Dfly2Kv) { d.set_sampling(temp, greedy, draws); }
        }
    }

    pub fn draft_kind(&self) -> Option<crate::dspark::DraftKind> {
        self.card.draft.as_ref().map(|d| d.hp.kind)
    }

    /// DFlash-2 / DFly2-KV up-to-32-candidate q per slot (None for the point-mass DSpark / 2DSD heads).
    pub fn draft_sampled_q(&self, w: usize) -> Option<Vec<Vec<(u32, f64)>>> {
        self.card.draft.as_ref().and_then(|d| {
            if matches!(d.hp.kind, crate::dspark::DraftKind::Dflash2 | crate::dspark::DraftKind::Dfly2Kv) { Some(d.sampled_pairs(w)) } else { None }
        })
    }
    /// DFlash-2 / DFly2-KV selector's per-slot T=1 confidence of the chosen candidate (out_q words 224..230).
    /// None for the point-mass DSpark / 2DSD heads.
    pub fn dflash2_slot_confs(&self, w_max: usize) -> Option<Vec<f32>> {
        self.card.draft.as_ref().and_then(|d| {
            if matches!(d.hp.kind, crate::dspark::DraftKind::Dflash2 | crate::dspark::DraftKind::Dfly2Kv) { Some(d.slot_confs(w_max)) } else { None }
        })
    }
    /// Apply a pending conv rewind now (L-014): a plain (spec=0) decode tick feeds a row of the attached
    /// sequence with whatever conv state the last **partial** verify batch left behind - its taps still hold
    /// the rejected draft rows. That row's K/V then stays in the KV pool un-recomputed: the next turn reusing
    /// the prefix attends over the poisoned vector and diverges from plain decode at the first near-tie
    /// (spec-mt long: B2, generated position 38). The serve worker calls this whenever it takes a tick while
    /// a rewind is pending, before the tick's rows run.
    pub fn spec_flush_rewind(&mut self) -> Result<()> {
        if let Some(sp) = self.spec {
            if sp.rewind {
                if spec_rewind_merge() {
                    // ROI #10-C: host-only arm. ctl[3]/[4]/[SPEC_SLOT] carry the restore into the
                    // next plain tick's CB; the guarded dispatch reads them at replay time. No submit,
                    // no fence, no drain: the flag is retired only after that CB has executed.
                    if let Some(d) = &self.card.draft {
                        let mut cw = [0u32; crate::dspark::SPEC_WORDS];
                        cw[3] = 1;
                        cw[4] = sp.keep as u32;
                        cw[crate::dspark::SPEC_SLOT] = sp.res as u32;
                        d.ctl.write(0, &cw);
                    }
                    self.rewind_armed = true;
                } else {
                    self.spec_rewind_flush(sp.keep, sp.res)?;
                    if let Some(d) = &self.card.draft {
                        d.ctl.write(3, &[0u32; 1]); // the flush already consumed the pending flag
                    }
                }
                if let Some(sp) = self.spec.as_mut() {
                    sp.rewind = false;
                }
            }
        }
        Ok(())
    }

    /// Detach speculation. A pending conv rewind is flushed first (the restore must land before any later pass
    /// reads the conv state); then the control block is cleared.
    pub fn spec_off(&mut self) -> Result<()> {
        self.drain_seal("off")?;
        if let Some(sp) = self.spec.take() {
            // ROI #10-C: an armed-but-not-yet-executed restore is still pending. Detach has no
            // guaranteed following tick, so keep the synchronous fallback even with the toggle on.
            if sp.rewind || self.rewind_armed {
                self.spec_rewind_flush(sp.keep, sp.res)?;
            }
            if let Some(d) = &self.card.draft {
                d.ctl.write(0, &[0u32; crate::dspark::SPEC_WORDS]);
            }
        }
        self.rewind_armed = false;
        self.handoff_active = false;
        Ok(())
    }

    /// L-020a4: bench-ram with a KVarN recipe. The fake context is built by `qsa_advance` and nothing ever
    /// seals tiles (the host pool stays zero-filled), so `seal_after` would never run and the first decode
    /// step's tail window check would bail. Pre-seal the frontier exactly like the bench-depth block in
    /// `main.rs`: frontier = `depth - seal_lag` rounded down to the tile, so the decode reads pool tiles
    /// below `sealed` and tail rows above it - the read-path shape of a real deep lagged decode.
    pub fn preseal_for_bench(&self, res: usize, depth: u32) {
        let hi = ((depth as usize - self.card.kvf.seal_lag.min(depth as usize)) / 128 * 128) as u32;
        self.card.sealed.write(res * 8, &[hi; 8]);
        // L-041 (invariant 22): a synthetic frontier over never-written (zero) pages must not let
        // the cache serve cells filled under a real frontier of this slot: bump, fill on zero pages,
        // bump again after the real pass - the bench harness bumps via the same entry point, and
        // reseal is exactly the "sealed lowered / cells rewritten" event in the bookkeeping table.
        self.qsa_cache_bump(res);
    }

    /// Attaches speculation to resident slot `res` at `dlen` committed positions: valid only when every position
    /// below `dlen` was forwarded in a spec=1 pass (attach before the job's first prefill chunk). `frow` is the
    /// f_rnn source row of the last committed pass (the next draft mixes taps of its last row).
    /// L-020a3: speculation is allowed on KVarN pools. The L-020a verify-vs-plain drift (up to 0.28) was the
    /// verify batch's in-flight rows read from bkv in the ring format (q8_0) while plain decode reads those
    /// same tokens from the bf16 tail ring; a KVarN slot's batch cells are bf16 now (`spec()`), making the
    /// two read paths bit-identical (verified 0.00e0 through the full spec battery). Per-round sealing of
    /// the accepted prefix stays in place (`spec_after_round`).
    /// `tag` (L-014) is the host's sequence id: the drafter's VRAM then holds that sequence's state up to
    /// `dlen` (`drafter_state()`; a `None` tag marks the drafter as owned by no tracked sequence).
    /// KVarN pools are allowed since L-020a4b: the verify batch stays inside one seal tile (`spec_rows_cap`),
    /// which keeps its read sources equal to the plain stream's.
    /// L-027: the device handoff is greedy-only, needs the candidate path, and needs the pinned Q4_K
    /// embedding table attached. Bit-exact but wall-neutral on cherry so far (GPU-bound rounds), so it stays
    /// OPT-IN: `CHERRY_SPEC_HANDOFF=1|true|on` (case-insensitive, trimmed) enables it; unset, empty,
    /// `0|false|off` and any other string keep the host round-trip. No paired A/B win has yet justified a
    /// default flip; the escape path stays fully maintained as the sampling oracle.
    pub fn handoff_on(&self, greedy: bool) -> bool {
        self.card.draft.is_some() && self.topk && !self.emu && !self.prof && greedy
            && self.card.emb_tab.is_some()
            // Both selector drafters (DFlash-2 and DFly2-KV) can adapt W only on the host round: the
            // confidences are known after the draft, while the device handoff submits draft+verify as
            // one fixed-width batch. Keeping the handoff on would make CHERRY_ADAPTIVE_W a silent no-op
            // (L-087). Their per-`w` draft CB cache makes the variable width free to replay.
            && !self.card.draft.as_ref().is_some_and(|d| matches!(d.hp.kind,
                    crate::dspark::DraftKind::Dflash2 | crate::dspark::DraftKind::Dfly2Kv)
                && crate::dspark::adaptive_mode() != crate::dspark::AdaptiveMode::Off)
            // ROI #7a: default ON for greedy decoding (paired 32k spec-check: W=1 20.7->19.1 ms, W=3 24.4->23.3 ms,
            // 0/64 mismatches); set CHERRY_SPEC_HANDOFF=0|false|off to disable.
            && std::env::var("CHERRY_SPEC_HANDOFF").map_or(true, |v| spec_handoff_enabled(&v))
    }


    /// Pin `token_embd.weight` in host RAM with a device address for H0/H1. No literal geometry:
    /// every number comes from TensorInfo; the shader mirror supports Q4_K rows only. A failed
    /// validation or allocation leaves handoff off (the host path is unchanged).
    fn attach_emb_table(&mut self) -> Result<()> {
        use bespoke_sdk_weights::gguf::GgmlType;
        let info = self.model.gguf.info("token_embd.weight")?.clone();
        let (be, bb) = info.ty.block();
        let gain = self.model.gguf.info("token_embd_norm.weight")?.clone();
        let ok = info.ty == GgmlType::Q4_K
            && info.dims.first() == Some(&D)
            && info.dims.len() >= 2 && info.dims[1] >= self.hp.vocab_used
            && info.row_bytes() == bb * D / be
            && info.nbytes == info.row_bytes() * info.dims[1]
            && gain.ty == GgmlType::F32 && gain.nbytes == D * 4;
        ensure!(ok, "handoff: unsupported token_embd geometry ({:?}, {} bytes/row)", info.ty, info.row_bytes());
        let g = &self.card.g;
        let mut arena = Arena::new(Place::Host, 0);
        // deadends: page-sized host weight allocations need trailing slack before the next chunk
        let tab = arena.alloc(g, info.nbytes + 64)?;
        tab.write(0, self.model.gguf.bytes("token_embd.weight")?);
        self.card.emb_row_bytes = info.row_bytes();
        self.card.emb_tab = Some(tab);
        self.card.embarena = Some(arena);
        Ok(())
    }

    pub fn spec_attach(&mut self, res: usize, dlen: usize, w: usize, frow: usize, tag: Option<u64>) -> Result<()> {
        self.spec = Some(Spec { res, dlen, w: w.min(crate::dspark::DBLOCK - 1), frow, rewind: false, keep: 0 });
        self.dseq = tag;
        self.ddlen = dlen;
        self.rewind_armed = false;
        // B1: a detach/reattach may reuse the sel[] rings for another slot or round; be conservative
        // (window/dense) until the next committed pass writes a row for this resident.
        self.set_sel_row(res, None);
        // clear a rewind left pending by a previous run: the prefill pass of a new sequence would apply it and
        // restore a stale conv state (the reset below already set the state for the new sequence)
        if let Some(d) = self.card.draft.as_ref() {
            let mut cw = d.ctl.read::<u32>(0, crate::dspark::SPEC_WORDS);
            cw[3] = 0;
            d.ctl.write(0, &cw);
        }
        if self.card.draft.is_some() && self.card.emb_tab.is_none() {
            if let Err(err) = self.attach_emb_table() {
                eprintln!("{}: handoff off: {err:#}", self.card.g.name);
                self.card.emb_tab = None;
                self.card.embarena = None;
            }
        }
        Ok(())
    }

    /// After a committed (spec=1) pass of `rows` rows on the attached sequence: the last row is the next f_rnn
    /// source; the drafter's context KV covers `rows` more positions.
    pub fn spec_note_pass(&mut self, rows: usize) {
        self.spec_note_pass_batch(rows, rows);
    }

    /// Like [`spec_note_pass`], when a tick executes multiple microbatches: `total_rows` advances `dlen`,
    /// while `last_rows` (the final microbatch's row count, <= NMAX) sets `frow` in `d.taps`.
    pub fn spec_note_pass_batch(&mut self, total_rows: usize, last_rows: usize) {
        if let Some(sp) = &mut self.spec {
            sp.frow = last_rows - 1;
            sp.dlen += total_rows;
            self.ddlen = sp.dlen;
        }
        // B1: the plain pass's sel[] row is the final microbatch's last row. `run_cb` recorded it per
        // microbatch already; pin the semantic here (the earlier microbatches' rows are overwritten).
        if let Some(res) = self.spec.as_ref().map(|sp| sp.res) {
            let row = self.last_sel_wrote().then_some((last_rows - 1) as u32);
            self.set_sel_row(res, row);
        }
    }

    /// Phase 3: advance the mirror's committed length without inventing a tap row. Used by the
    /// batched branch only; batched slots' frow is written in serve.rs::spec_round_commit and the
    /// plain-tick commit path, then passed explicitly through spec_draft_for -> write_draft_ctl.
    pub fn spec_note_pass_dlen(&mut self, total_rows: usize) {
        if let Some(sp) = &mut self.spec {
            sp.dlen += total_rows;
            self.ddlen = sp.dlen;
        }
    }

    /// After a verify round of `rows` (= 1 + drafts) rows that accepted a prefix of `accepted` drafts: the last
    /// committed row is `accepted`; `accepted + 1` positions commit. A partial round leaves a pending conv
    /// rewind to row `accepted + 1` of the verify batch (applied by the next speculative pass).
    pub fn spec_after_round(&mut self, rows: usize, accepted: usize) -> Result<()> {
        let (res, committed, pass_end) = match self.spec.as_mut() {
            Some(sp) => {
                sp.frow = accepted;
                let pass_end = sp.dlen + rows; // end of the verify pass, rejected ghost rows included
                sp.dlen += accepted + 1;
                sp.rewind = accepted + 1 < rows;
                sp.keep = accepted + 1;
                self.ddlen = sp.dlen;
                (sp.res, sp.dlen, pass_end)
            }
            None => return Ok(()),
        };
        // B1: the verify pass wrote row `accepted` of this round's sel[] rings at the position that
        // becomes pos0-1 for the next draft; only that row may be read afterwards.
        self.set_sel_row(res, self.last_sel_wrote().then_some(accepted as u32));
        self.spec_settle(res, committed, pass_end, accepted + 1)
    }

    /// Phase 3: settle a zero-state (DFly2-KV) verify round whose Spec lives in the serve worker.
    /// Positions come from the caller's sequence frontier, not Engine's single-slot Spec.
    pub fn spec_after_round_at(&mut self, res: usize, pos0: usize, rows: usize, accepted: usize) -> Result<()> {
        ensure!(self.draft_kind() == Some(crate::dspark::DraftKind::Dfly2Kv),
            "batched spec settle requires a zero-state DFly2-KV drafter");
        self.spec_settle(res, pos0 + accepted + 1, pos0 + rows, accepted + 1)
    }

    fn spec_settle(&mut self, res: usize, committed: usize, pass_end: usize, accepted_plus1: usize) -> Result<()> {
        // L-020a (KVarN): seal the accepted prefix now. The verify pass itself does not seal (spec 2 skips
        // seal_after), and if sealing waited for the next committed pass the tail-ring window (last
        // tail_cap rows) would slide past `sealed` and the climbing ghost rows would poison the slots the
        // [sealed, base) tail reads use - the L-007 failure that made spec_attach refuse KVarN. The seal
        // sources are this pass's tail rows, still inside the window (tail_cap >= rows + 128 by the tail rule).
        if std::env::var("CHERRY_KV_DEBUG").is_ok() {
            eprintln!("round: res {res} committed {committed} pass_end {pass_end} accepted+1 {accepted_plus1}");
        }
        if self.card.kvf.kvarn() && res < self.card.nres {
            if self.handoff_active {
                let rec = self.seal_upto_record(res, committed as u32, pass_end as u32, "s")?;
                keep_pending(&mut self.pending_seal, rec);
            } else {
                self.seal_upto_tagged(res, committed as u32, pass_end as u32, "s")?;
            }
        }
        // L-017: a verify pass (spec 2) does not advance the indexer stream itself; the accepted
        // prefix is what the stream continues from, ONLY if QSA was armed and contiguous at round start.
        let round_start = committed.saturating_sub(accepted_plus1);
        if res < self.card.nres
            && !self.card.qsa_disarmed[res].get()
            && self.card.qsa_frontier[res].get() as usize == round_start
        {
            self.card.qsa_frontier[res].set(committed as u32);
        }
        Ok(())
    }

    /// L-020a4b: the largest verify batch a speculative round starting at committed position `pos0` may carry.
    /// A KVarN slot answers keys below the seal frontier from the quantized pool and the
    /// `[frontier, base)` window from the exact bf16 tail ring; the frontier a *verify* pass sees is the
    /// one its round start left behind (`seal_upto` can only seal a tile once the tile's last row commits),
    /// while the plain stream's row at position `p` runs after `seal_after` has advanced the frontier to
    /// `floor((p - seal_lag) / 128) * 128`. The two agree exactly while no tile of the seal grid
    /// (`seal_lag + k * 128`) lies strictly between `pos0` and `p`: one row past that boundary verifies
    /// against exact tail rows the plain stream reads quantized, and the tiny logit drift flips the stream
    /// at the next near-tie (kernel-kb `spec-kvarn-verify-drift`: deep131072 `spec-mt` A3, divergence at
    /// generated position 55, from the round of rows 511..514 over an unsealed tile 384..511). Capping the
    /// round to its own tile makes the verify pass and the plain stream read the same sources for every
    /// key, so speculation stays bit-lossless. Non-KVarN pools never seal (their shaders run with
    /// `sealed == base`, one source per key): uncapped.
    pub fn spec_rows_cap(&self, pos0: usize) -> usize {
        if !self.card.kvf.kvarn() {
            return usize::MAX;
        }
        let g = self.seal_grid(pos0 as u32);
        // the first position whose plain-decode frontier is one tile further than pos0's
        let top = self.card.kvf.seal_lag as i64 + (g + 1) * 128;
        (top - pos0 as i64).max(1) as usize
    }

    /// L-020a4b: which seal tile a *plain* row at position `pos` reads with: `seal_after` leaves the frontier
    /// at `committed.saturating_sub(seal_lag) / 128 * 128` before the row runs, so the tile index is
    /// `(pos - seal_lag) / 128`, floored at 0 (the saturating region below `seal_lag + 128`).
    fn seal_grid(&self, pos: u32) -> i64 {
        (pos as i64).saturating_sub(self.card.kvf.seal_lag as i64).max(0) / 128
    }

    /// Drop a pending conv rewind: the KV rollback / reset that follows restores the conv state itself.
    /// Use this only at points that really reset/roll back the sequence (e.g. `spec_attach` of a fresh turn);
    /// at an emission stop point `spec_handoff_stop` is used instead because `spec_off` must still flush
    /// the truncated round's conv taps before taking the end-of-turn drafter snapshot.
    pub fn spec_clear_rewind(&mut self) {
        if let Some(sp) = &mut self.spec {
            sp.rewind = false;
        }
        // ROI #10-C: the KV rollback / reset that follows restores the conv state, so an armed
        // in-CB restore must be dropped together with ctl[3] - never leave a stale guard behind.
        self.rewind_armed = false;
        // L-019a: with the merged submission the old mid-round `ctl[3]` clear is gone (the guarded
        // rewind is idempotent). At a stop point the NEXT action is a plain tick, which replays that
        // guard: clear it here so the final committed row is not computed from stale conv taps.
        if let Some(d) = &self.card.draft {
            d.ctl.write(3, &[0u32; 1]);
        }
        self.handoff_active = false;
    }

    /// ROI #7a stop point: the handoff round is over and the next action is a plain tick / detach. Clear the
    /// deferred-seal flag so `spec_after_round` cannot leave a seal queued for a round that will never start,
    /// but KEEP `sp.rewind` - a truncated round's ghost conv taps still have to be flushed by `spec_off`.
    pub fn spec_handoff_stop(&mut self) {
        self.handoff_active = false;
    }

    /// Track an external truncation of the attached sequence (checkpoint rollback) in the drafter's coverage.
    pub fn spec_fix_len(&mut self, res: usize, len: usize) {
        if let Some(sp) = &mut self.spec {
            if sp.res == res {
                sp.dlen = len;
                self.ddlen = len;
            }
        }
    }


    /// One draft round with the attached sequence's frow / rewind state (see `spec_draft`).
    pub fn spec_draft_round(&mut self, anchor: u32, pos0: usize, w: usize) -> Result<Vec<u32>> {
        self.drain_seal("draft")?;
        // ROI #10-C: a draft pass overwrites ctl[3]/[4] with its own round state. If a plain tick's
        // in-CB rewind was armed but never executed, flush it synchronously here rather than lose it.
        self.consume_armed_rewind()?;
        let (frow, rewind, keep) = match self.spec {
            Some(sp) => (sp.frow, sp.rewind, sp.keep),
            None => anyhow::bail!("no spec attached"),
        };
        let drafts = self.spec_draft(anchor, pos0, frow, keep, rewind, w)?;
        if let Some(sp) = &mut self.spec {
            sp.rewind = false;
        }
        Ok(drafts)
    }

    /// L-027 Card A: one greedy round in ONE submission: [pending seal?] [draft+H0] [verify+H1+H2].
    /// The tick/ctl writes and all safety planning are the same as the host path; the embedding, the
    /// accept decision and the candidate readback move onto the device.
    pub fn spec_round_begin(&mut self, anchor: u32, pos0: usize, w: usize) -> Result<SpecRound> {
        ensure!(self.handoff_on(true), "handoff unavailable (toggle, emu/prof, topk or embedding table)");
        let w = w.min(crate::dspark::DBLOCK - 1).max(1);
        // ROI #10-C: the draft CB overwrites ctl[3]/[4]; an unexecuted plain-tick arm must be
        // flushed first, or the pending conv restore is lost.
        self.consume_armed_rewind()?;
        let (res, frow, rewind, keep) = match self.spec {
            Some(sp) => (sp.res, sp.frow, sp.rewind, sp.keep),
            None => anyhow::bail!("no spec attached"),
        };
        self.handoff_active = true;
        self.write_draft_ctl(anchor, pos0, frow, keep, rewind, w, self.spec.map_or(0, |sp| sp.res))?;
        let seq = self.card.mb[0].hand.read::<u32>(15, 1)[0].wrapping_add(1).max(1);
        self.card.mb[0].hand.write(15, &[seq]);
        let mut rows = vec![(res, pos0 as u32, anchor)];
        rows.extend((0..w).map(|j| (res, (pos0 + 1 + j) as u32, 0u32)));
        let batch = Batch { rows, outs: (0..w + 1).collect(), img_rows: vec![] };
        let pl = self.plan_batch(&batch, 2, true)?;
        let c = &self.card;
        let d = c.draft.as_ref().unwrap();
        // DFly2-KV's CB now depends on `w` (only correction slots 1..=w are recorded); DFlash-2's does not.
        let dkey = if matches!(d.hp.kind, crate::dspark::DraftKind::Dflash2) { (0usize, 1u8) } else { (w, 1u8) };
        // AUX_PROF: record the draft CB with timestamps too (K.prof stays false, so the production
        // kernels are recorded) and collect its Stage A/B/C table after the combined wait. The CB is
        // not inserted into dcache while profiling: the cached path exists only to skip re-recording.
        let mut prof_rec: Option<Rec> = None;
        let draft_cb = if !(self.prof || self.emu || std::env::var("AUX_NO_REPLAY").is_ok()) && c.dcache.borrow().contains_key(&dkey) {
            c.dcache.borrow()[&dkey].cb
        } else {
            let mut rec = Rec::new(&c.g, false)?;
            rec.begin(&c.g, self.prof)?;
            d.record(c, &self.hp, self.emu, &mut rec, w, true)?;
            rec.end(&c.g)?;
            let cb = rec.cb;
            if self.prof { prof_rec = Some(rec); } else { c.dcache.borrow_mut().insert(dkey, rec); }
            cb
        };
        let verify_cb = self.segment_cb(0, w + 1, w + 1, pl.multi, true, 2, pl.maxkeys,
            pl.qsa, pl.qsa_chain, pl.qsa_union, pl.qsa_union8, pl.runs1, pl.nrun, true, false)?;
        let c = &self.card;
        let mut cbs = Vec::with_capacity(3);
        // R1: peek, never take, across the fallible submit.
        if let Some(r) = self.pending_seal.as_ref() { cbs.push(r.cb); }
        cbs.push(draft_cb);
        cbs.push(verify_cb);
        gpu::submit_many(&c.g, c.g.cq, &cbs, c.fences[0])?;
        // Ok => the seal entered queue order; consume it now, but retire only after the wait proves completion.
        let seal = self.pending_seal.take();
        let wr = gpu::wait(&c.g, c.fences[0], 500_000);
        if let Some(r) = seal {
            match &wr {
                Ok(()) => unsafe { c.g.device.free_command_buffers(c.g.pool, &[r.cb]) },
                Err(_) => self.card.cb_retire.push(r),
            }
        }
        self.reap_cb();
        wr?;
        // B1: the verify pass executed; provisionally invalidate its residents until the accept
        // decision pins the accepted row (spec_after_round / spec_round_commit).
        self.note_sel_rows(&batch, 2, pl.sel);
        if let Some(rec) = prof_rec.as_ref() {
            let c = &self.card;
            let mut p = std::mem::take(&mut self.profile);
            let r = rec.profile(&c.g, &mut p);
            self.profile = p;
            r?;
        }
        self.rewind_armed = false; // ROI #10-C: the round consumed/overwrote ctl[3]
        // L-019a parity with host path: retire ctl[SPEC_REWIND] so a trailing plain spec=1 pass never replays a stale rewind.
        if let Some(d) = &self.card.draft {
            d.ctl.write(3, &[0u32; 1]);
        }
        Ok(SpecRound { seq, w })
    }

    /// Read the 16-word hand block after `spec_round_begin` completed. A missing/stale echo (a fallback
    /// round that never ran H2, or a queued CB that did not complete) is rejected rather than guessed.
    pub fn spec_round_end(&mut self, r: &SpecRound) -> Result<SpecHand> {
        let hand = self.card.mb[0].hand.read::<u32>(0, 16);
        ensure!(hand[0] == r.seq, "handoff seq mismatch: {} != {} (stale hand block)", hand[0], r.seq);
        let w = r.w;
        // The device hand block is the authority for drafts / acc / final token; never slice or commit from
        // an unchecked count. A corrupted or stale H2 word must fail the round instead of reading OOB or
        // feeding a token outside the vocabulary into the sampler.
        ensure!(w < crate::dspark::DBLOCK && 8 + w <= hand.len(), "handoff width {w} out of range");
        let n = self.card.mb[0].hand.read::<u32>(0, 6);
        let (acc, rows, final_tok) = (n[1] as usize, n[3] as usize, n[2] as usize);
        ensure!(rows == w + 1, "handoff row count {} != {}", rows, w + 1);
        ensure!(acc <= w, "handoff accepted {acc} exceeds draft width {w}");
        ensure!(final_tok < self.hp.vocab_used, "handoff final token {final_tok} outside vocab {}", self.hp.vocab_used);
        let drafts = hand[8..8 + w].to_vec();
        Ok(SpecHand { drafts, acc, final_tok: final_tok as u32, rows,
            rewind_next: n[4] != 0, dctx_bail: n[5] != 0 })
    }

    /// ROI #10-C: consume an armed rewind synchronously when the next action will overwrite ctl[3]
    /// (a draft round / handoff round). Dropping the mirror here would lose a pending restore; the
    /// guarded shader reads ctl[3] at replay time, so the flag must be retired explicitly.
    fn consume_armed_rewind(&mut self) -> Result<()> {
        if !self.rewind_armed {
            return Ok(());
        }
        if let Some(sp) = self.spec {
            self.spec_rewind_flush(sp.keep, sp.res)?;
        }
        self.rewind_armed = false;
        if let Some(d) = &self.card.draft {
            d.ctl.write(3, &[0u32; 1]);
        }
        Ok(())
    }

    /// Run the guarded conv rewind once, now (the control block carries keep and, L-014, the owning slot).
    fn spec_rewind_flush(&mut self, keep: usize, res: usize) -> Result<()> {
        self.drain_seal("rewind")?;
        let c = &self.card;
        let d = c.draft.as_ref().unwrap();
        let mut cw = [0u32; crate::dspark::SPEC_WORDS];
        cw[3] = 1;
        cw[4] = keep as u32;
        cw[crate::dspark::SPEC_SLOT] = res as u32;
        d.ctl.write(0, &cw);
        let key = (usize::MAX, 0u8);
        let cb = if !(self.prof || self.emu || std::env::var("AUX_NO_REPLAY").is_ok()) && c.dcache.borrow().contains_key(&key) {
            c.dcache.borrow()[&key].cb
        } else {
            let mut rec = Rec::new(&c.g, false)?;
            rec.begin(&c.g, false)?;
            d.record_rewind(c, &mut rec)?;
            rec.end(&c.g)?;
            let cb = rec.cb;
            c.dcache.borrow_mut().insert(key, rec);
            cb
        };
        gpu::submit(&c.g, c.g.cq, cb, c.fences[0])?;
        gpu::wait(&c.g, c.fences[0], 500_000)?;
        self.reap_cb();
        Ok(())
    }

    /// Phase 3: flush a partial round's conv rewind for one batched slot at job end. The engine's
    /// single-Slot `spec_off` only covers its primary slot; DFly2-KV has no other persistent state.
    pub fn spec_flush_rewind_for(&mut self, res: usize, keep: usize) -> Result<()> {
        self.spec_rewind_flush(keep, res)?;
        if let Some(d) = &self.card.draft {
            d.ctl.write(3, &[0u32; 1]);
        }
        Ok(())
    }

    /// `run` with drafter side passes (see `run_cands_spec`): for committed passes of the attached sequence when
    /// the full logits are wanted.
    pub fn run_spec(&mut self, batch: &Batch, spec: u8) -> Result<Vec<Vec<f32>>> {
        self.run_cb(batch, false, spec)?;
        let nout = batch.outs.len();
        let c = &self.card;
        let lg = &c.mb[0].logits;
        let out = (0..nout).map(|r| lg.read::<f32>(r * self.hp.vocab, self.hp.vocab_used)).collect();
        c.tune.borrow_mut().save();
        Ok(out)
    }

    /// One draft round for the attached sequence: the anchor token at position `pos0` predicts positions
    /// pos0+1..pos0+w; f_rnn comes from tap row `frow` of the last committed pass (the last committed row's
    /// index); when `rewind`, the conv state is first restored to `keep` rows of the last verify batch.
    /// Returns the w draft tokens (element j = draft for position pos0+1+j).
    /// The host-written draft control block and ticks. Shared verbatim by the host and device-handoff paths;
    /// only the anchor embedding moves to H0.
    fn write_draft_ctl(&mut self, anchor: u32, pos0: usize, frow: usize, keep: usize, rewind: bool, _w: usize, res: usize) -> Result<()> {
        let d = self.card.draft.as_ref().unwrap();
        let dflash2 = d.hp.kind == crate::dspark::DraftKind::Dflash2;
        let dfly2kv = d.hp.kind == crate::dspark::DraftKind::Dfly2Kv;
        if !dflash2 && !dfly2kv {
            ensure!(pos0 < d.dctx, "draft context full at pos {pos0} (dctx {})", d.dctx);
        }
        let nch_full = (pos0 + 8 + 255) / 256;
        let lo_swa = if pos0 > d.hp.window { pos0 - d.hp.window } else { 0 };
        let nch_swa = (pos0 - lo_swa + 8 + 255) / 256;
        // DFly2-KV writes the *exact* live chunk counts: ctl[5]/[6] are the shaders' nctx (the intra
        // chunk is c == nctx) and dtick[8]/[12] the grid.x = nch+1. The QSA bound walks the target's
        // 4*kblk selected 4-token blocks plus the exact [kme, p0) window (kme = (p0-qw) & ~31), and
        // the SWA bound the exact [max(0,p0-1023), p0) range; both are upper bounds, never short.
        // B1/B3: word 8 is the sel[] row the last committed pass left valid (u32::MAX = none), word 9
        // bit 0 asks the full-slot pipe for a dense [0, p0) read. Dense is taken when enabled below
        // its cap, or when the selection row is invalid while the whole context still fits the
        // sparse fan-out budget (then it adds no chunks the sparse bound does not already size).
        let srow = self.card.sel_row.get(res).map_or(u32::MAX, |c| c.get());
        let (nch5, nch6, flags) = if dfly2kv {
            let q = self.card.qsa.as_ref().ok_or_else(|| anyhow::anyhow!("DFly2-KV needs --qsa on the target"))?;
            let (kblk, qw) = (q.cfg.kblk as usize, q.cfg.qw as usize);
            let dense = crate::dspark::dfly2kv_dense_round(
                pos0, crate::dspark::dfly2kv_dense_max(), srow, qw,
                q.cfg.k[crate::dspark::DFLY2KV_FULL_SLOT] as usize);
            let nch5 = if dense {
                crate::dspark::dfly2kv_nch_dense(pos0)
            } else {
                crate::dspark::dfly2kv_nch_qsa(pos0, kblk, qw, crate::qsa::exclude_qw())
            };
            // defense-in-depth: the shader clamps `nctx = min(ctl[5], NCTX)` and folds only
            // `dtick[8] = nch+1` chunks, so an out-of-bound host count would silently drop keys.
            let nctx_bound = crate::dspark::dfly2kv_nctx_bound(
                kblk, qw, crate::dspark::dfly2kv_dense_chunks());
            ensure!(nch5 <= nctx_bound,
                "DFly2-KV full-slot chunk count {nch5} exceeds the shader bound {nctx_bound} at pos {pos0}");
            let flags = if dense { crate::dspark::SPEC_FLAGS_DENSE } else { 0 };
            (nch5, crate::dspark::dfly2kv_nch_swa(pos0), flags)
        } else { (nch_full, nch_swa, 0) };
        let res = res as u32;
        d.ctl.write(0, &[anchor, frow as u32, pos0 as u32, rewind as u32, keep as u32,
                         nch5 as u32, nch6 as u32, res, srow, flags, 0, 0, 0, 0, 0, 0]);
        let mut dt = vec![0u32; crate::engine::TICK_WORDS];
        dt[0] = crate::dspark::DBLOCK as u32;
        if dfly2kv {
            // Target-slot proof: LAYER_IDX 17 (SWA ring of visit 20), 3 (full slot of visit 23) and
            // 19 (SWA ring of visit 22) are asserted against the resident visit map and the target's
            // SWA/full/SWA pattern, never assumed from the draft GGUF.
            ensure!(self.hp.swa.get(crate::dspark::DFLY2KV_SLOTS[0]) == Some(&true)
                && self.hp.swa.get(crate::dspark::DFLY2KV_SLOTS[1]) == Some(&false)
                && self.hp.swa.get(crate::dspark::DFLY2KV_SLOTS[2]) == Some(&true),
                "DFly2-KV target slots must be SWA / full / SWA (pattern {:?})", self.hp.swa);
            let visit = |slot: usize| self.card.visits.iter().find(|v| v.slot == slot).map(|v| v.kind);
            ensure!(visit(crate::dspark::DFLY2KV_SLOTS[0]) == Some(Kind::Swa(crate::dspark::DFLY2KV_SWA_RINGS[0]))
                && visit(crate::dspark::DFLY2KV_SLOTS[1]) == Some(Kind::Full(crate::dspark::DFLY2KV_FULL_SLOT))
                && visit(crate::dspark::DFLY2KV_SLOTS[2]) == Some(Kind::Swa(crate::dspark::DFLY2KV_SWA_RINGS[1])),
                "DFly2-KV target slot/ring ids mismatch");
            d.write_dfly2kv_desc(&self.card)?;
            // §5.4: dtick[8..10] is the QSA attention grid, [12..14] the SWA grid, both indirect and
            // re-written every round: grid = (nch+1, 8 kv heads, 8/RWG draft rows). The shader's
            // intra-block chunk is c == nctx (ctl[5]/[6]), so grid.x is always nch+1.
            dt[2] = crate::dspark::DBLOCK as u32;
            dt[8] = (nch5 + 1) as u32; dt[9] = 8;
            dt[10] = (crate::dspark::DBLOCK / crate::dspark::DFLY2KV_RWG_QSA) as u32;
            dt[12] = (nch6 + 1) as u32; dt[13] = 8;
            dt[14] = (crate::dspark::DBLOCK / crate::dspark::DFLY2KV_RWG_SWA) as u32;
            let mut sc = d.sel.get();
            sc[crate::dspark::SEL_ANCHOR] = anchor;
            d.sel_ctl.write(0, &sc);
        } else if dflash2 {
            // §5.4: no full-attention plane; topk's stage grid needs nout=8, attention grid from dtick[12..14].
            dt[2] = crate::dspark::DBLOCK as u32;
            dt[12] = nch_swa as u32; dt[13] = 8; dt[14] = 1;
            let mut sc = d.sel.get();
            sc[crate::dspark::SEL_ANCHOR] = anchor;
            d.sel_ctl.write(0, &sc);
        } else {
            dt[8] = nch_full as u32; dt[9] = 8; dt[10] = 1;
            dt[12] = nch_swa as u32; dt[13] = 8; dt[14] = 1;
        }
        d.dtick.write(0, &dt);
        let mut ot = vec![0u32; crate::engine::TICK_WORDS];
        ot[0] = 1; ot[2] = 1;
        d.otick.write(0, &ot);
        Ok(())
    }

    pub fn spec_draft(&mut self, anchor: u32, pos0: usize, frow: usize, keep: usize, rewind: bool, w: usize) -> Result<Vec<u32>> {
        let res = self.spec.map_or(0, |sp| sp.res);
        self.spec_draft_for(res, anchor, pos0, frow, keep, rewind, w)
    }

    /// Phase 3: one DFly2-KV draft for a slot whose Spec lives outside Engine (B<=4 rounds).
    /// The drafter keeps no KV/conv state, so the only per-slot values are the BAR ctl words
    /// written here; the cached CB replays them live.
    pub fn spec_draft_for(&mut self, res: usize, anchor: u32, pos0: usize, frow: usize, keep: usize, rewind: bool, w: usize) -> Result<Vec<u32>> {
        let w = w.min(crate::dspark::DBLOCK - 1).max(1);
        // anchor row: gain * rmsnorm(target embedding row) (graph_inkling2's `anchors`)
        let mut row = vec![0.0f32; D];
        self.model.embed_row(anchor, &mut row)?;
        let ginfo = self.model.gguf.info("token_embd_norm.weight")?;
        let gain = self.model.gguf.bytes("token_embd_norm.weight")?;
        ensure!(ginfo.ty == bespoke_sdk_weights::gguf::GgmlType::F32 && ginfo.nbytes == D * 4, "unexpected token_embd_norm");
        let s2: f32 = row.iter().map(|x| x * x).sum::<f32>() / D as f32;
        let inv = 1.0f32 / (s2 + self.hp.eps).sqrt();
        for (i, x) in row.iter_mut().enumerate() {
            *x = *x * inv * f32::from_le_bytes(gain[i * 4..i * 4 + 4].try_into().unwrap());
        }
        self.card.draft.as_ref().unwrap().cur.write(0, &row);
        self.write_draft_ctl(anchor, pos0, frow, keep, rewind, w, res)?;
        let c = &self.card;
        let d = c.draft.as_ref().unwrap();
        let dkey = if matches!(d.hp.kind, crate::dspark::DraftKind::Dflash2) { (0usize, 0u8) } else { (w, 0u8) };
        // AUX_PROF: timestamps for the draft Stage A/B/C table; K.prof stays false (production kernels).
        let mut prof_rec: Option<Rec> = None;
        let cb = if !(self.prof || self.emu || std::env::var("AUX_NO_REPLAY").is_ok()) && c.dcache.borrow().contains_key(&dkey) {
            c.dcache.borrow()[&dkey].cb
        } else {
            let mut rec = Rec::new(&c.g, false)?;
            rec.begin(&c.g, self.prof)?;
            d.record(c, &self.hp, self.emu, &mut rec, w, false)?;
            rec.end(&c.g)?;
            let cb = rec.cb;
            if self.prof { prof_rec = Some(rec); } else { c.dcache.borrow_mut().insert(dkey, rec); }
            cb
        };
        gpu::submit(&self.card.g, self.card.g.cq, cb, self.card.fences[0])?;
        gpu::wait(&self.card.g, self.card.fences[0], 500_000)?;
        if let Some(rec) = prof_rec.as_ref() {
            let c = &self.card;
            let mut p = std::mem::take(&mut self.profile);
            let r = rec.profile(&c.g, &mut p);
            self.profile = p;
            r?;
        }
        // L-019a: the draft pass above has now consumed the guarded conv rewind (it is prepended to the
        // draft record and applied first), so retire the device-side flag right here. Every committed /
        // verify pass is recorded with the rewind guard prepended (`record_into`, spec != 0) and obeys
        // whatever `ctl[3]` says at replay time; without this clear the flag survives a fully-accepted
        // round (whose draft wrote it while the round before had rejected) until either the next draft
        // overwrites it or a flush happens. The one window where neither comes first is the speculation
        // worker's room==1 tail: rounds stop (w capped to 0 by the token budget) while the job stays
        // attached, and the final plain decode tick runs as a spec=1 committed pass - it would then
        // replay the stale restore and roll the conv state back to the previous partial round's `keep`,
        // computing this turn's LAST committed K/V row from stale conv taps. That row sits at the last
        // position the next turn reuses (the turn's final token is sampled but never fed), so nothing
        // ever rewrites it: every later turn on the prefix attends over one poisoned K/V row and
        // diverges at the first near-tie (spec-mt deep131072: A2@43 / A3@43 / A4@28, deterministic).
        // The verify pass of the round needs no re-apply: the draft pass ran first and the drafter
        // never writes the target's conv state.
        d.ctl.write(3, &[0u32; 1]);
        let ids = d.dids.read::<u32>(0, w * TOPK);
        c.tune.borrow_mut().save();
        self.reap_cb();
        Ok((0..w).map(|i| ids[i * TOPK]).collect())
    }

    /// L-014: whose sequence's state the drafter's VRAM (context KV + SWA rings) holds right now, and up to
    /// which committed position. Survives `spec_off`: a later turn on that sequence whose reused prefix hits
    /// this exactly resumes speculation with **zero drafter traffic** (the drafter was never touched since).
    pub fn drafter_state(&self) -> Option<(u64, usize)> {
        self.dseq.map(|s| (s, self.ddlen))
    }

    /// DFly2-KV owns no persistent state, so a snapshot is always 0 B and a resumed hot prefix needs no restore.
    /// L-014: (device slice, host offset, length) of every region of a drafter-KV snapshot for a prefix of
    /// `pos` positions, and the snapshot's total byte size. Layout: per drafter layer in order — an SWA layer
    /// is its full K+V ring, a linear layer is K[0..pos] then V[0..pos] of its plane. Taps / f_rnn / chain
    /// state are deliberately **not** snapshotted: a resume always prefills at least one new prompt row under
    /// spec=1 before the first draft round reads them, so they are re-injected fresh every resume.
    fn snap_regions(&self, pos: usize) -> Result<(Vec<(Slice, usize, usize)>, usize)> {
        let d = self.card.draft.as_ref().ok_or_else(|| anyhow::anyhow!("no drafter attached"))?;
        if d.hp.kind == crate::dspark::DraftKind::Dfly2Kv {
            let (kv, conv, snap, scratch) = crate::dspark::dfly2kv_zero_state();
            assert_eq!((kv, conv, snap, scratch), (0, 0, 0, crate::dspark::DFLY2KV_SCRATCH));
            return Ok((Vec::new(), 0));
        }
        let mut out = vec![];
        let mut hoff = 0usize;
        for il in 0..d.hp.n_layer {
            let kv = d.kv[il].as_ref().unwrap();
            if d.hp.swa[il] {
                let len = 2 * d.hp.ring_cells * crate::dspark::KV_POS;
                out.push((kv.sub(0, len), hoff, len));
                hoff += len;
            } else {
                let len = pos * crate::dspark::KV_POS;
                out.push((kv.sub(0, len), hoff, len));
                hoff += len;
                out.push((kv.sub(d.dctx * crate::dspark::KV_POS, len), hoff, len));
                hoff += len;
            }
        }
        Ok((out, hoff))
    }

    /// L-014: per-snapshot host-RAM cap (MiB; 0 disables snapshots). Rings are 4 MiB, the stock linear plane
    /// 2.1 KB/token, so 128 MiB covers ~60k positions.
    fn snap_max_bytes() -> usize {
        std::env::var("CHERRY_DSNAP_MAX_MIB").ok().and_then(|v| v.parse().ok()).unwrap_or(128) << 20
    }

    /// The shared staging slice (host GTT) for a snapshot of `total` bytes; grown in power-of-two steps so the
    /// bump arena never leaks more than a bounded sequence of superseded buffers.
    fn snap_stage(&self, total: usize) -> Result<Slice> {
        let mut st = self.dsnap_stage.borrow_mut();
        if st.as_ref().map_or(true, |s| s.bytes < total) {
            let cap = total.next_power_of_two().max(8 << 20);
            *st = Some(self.host_arena.borrow_mut().alloc(&self.card.g, cap)?);
        }
        Ok(st.unwrap())
    }

    /// L-025 F-B: staging for an in-flight snapshot, kept apart from `snap_stage` so a restore or a blocking
    /// checkpoint can use the shared stage while the worker's DMA is still in flight.
    fn pending_stage(&self, total: usize) -> Result<Slice> {
        let mut st = self.dsnap_pending_stage.borrow_mut();
        if st.as_ref().map_or(true, |s| s.bytes < total) {
            let cap = total.next_power_of_two().max(8 << 20);
            *st = Some(self.host_arena.borrow_mut().alloc(&self.card.g, cap)?);
        }
        Ok(st.unwrap())
    }

    /// L-025 F-B: submit the device->host copy without waiting. The caller owns the returned slot and must
    /// call `drafter_snap_finish` before any other use of the pending stage or at shutdown.
    pub fn drafter_snap_issue(&self, pos: usize) -> Result<Option<PendingSnap>> {
        if self.card.draft.is_none() || pos == 0 {
            return Ok(None);
        }
        if self.card.draft.as_ref().is_some_and(|d| d.hp.kind == crate::dspark::DraftKind::Dfly2Kv) {
            return Ok(None); // 0 B state: no copy, no fence, no staging allocation
        }
        let (regions, total) = self.snap_regions(pos)?;
        if total > Self::snap_max_bytes() {
            return Ok(None);
        }
        let stage = self.pending_stage(total)?;
        let g = &self.card.g;
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        for (dev, hoff, len) in &regions {
            rec.copy(g, dev, &stage.sub(*hoff, *len), *len);
        }
        rec.host_barrier(g);
        rec.end(g)?;
        let fence = g.fence()?;
        if let Err(err) = gpu::submit(g, g.cq, rec.cb, fence) {
            unsafe {
                g.device.destroy_fence(fence, None);
                g.device.free_command_buffers(g.pool, &[rec.cb]);
            }
            return Err(err);
        }
        Ok(Some(PendingSnap { fence, stage, rec, pos, total }))
    }

    /// L-025 F-B: wait for an issued snapshot and copy it out of the staging slice.
    pub fn drafter_snap_finish(&self, p: PendingSnap) -> Result<DraftSnap> {
        let g = &self.card.g;
        // Only destroy fence / free CB after wait proves completion; on timeout/error never UAF an executing DMA.
        gpu::wait(g, p.fence, 0)?;
        let bytes = p.stage.read::<u8>(0, p.total);
        unsafe {
            g.device.destroy_fence(p.fence, None);
            g.device.free_command_buffers(g.pool, &[p.rec.cb]);
        }
        Ok(DraftSnap { pos: p.pos, bytes: std::rc::Rc::new(bytes) })
    }

    /// L-014: snapshot the drafter's KV (linear prefix `0..pos` + full SWA rings) to host memory: one batched
    /// device->host submission into the staging slice, then a memcpy out. Returns None without a drafter, at
    /// pos 0, or when the snapshot would exceed the cap. L-025: the worker uses issue / finish directly; this
    /// wrapper stays for the synchronous checkpoint path.
    pub fn drafter_snap(&self, pos: usize) -> Result<Option<DraftSnap>> {
        match self.drafter_snap_issue(pos)? {
            Some(p) => Ok(Some(self.drafter_snap_finish(p)?)),
            None => Ok(None),
        }
    }

    /// L-014: restore a snapshot taken by `drafter_snap` (the reverse direction; same single submission).
    pub fn drafter_restore(&self, snap: &DraftSnap) -> Result<()> {
        let (regions, total) = self.snap_regions(snap.pos)?;
        ensure!(total == snap.bytes.len(), "drafter snapshot size {} for pos {}", snap.bytes.len(), snap.pos);
        let stage = self.snap_stage(total)?;
        stage.write(0, &snap.bytes);
        let g = &self.card.g;
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        for (dev, hoff, len) in &regions {
            rec.copy(g, &stage.sub(*hoff, *len), dev, *len);
        }
        self.submit_rec(&mut rec)
    }

    /// Bytes of one resident slot's full sequence state (ring set + conv states + tail ring + sealed block).
    /// Snapshots are **window-trimmed** (`save_state_snap`): this is the untrimmed device footprint, used for
    /// budget / log sizing.
    pub fn state_bytes(&self) -> usize {
        let c = &self.card;
        40 * c.kvf.pair_bytes(RING) + 48 * 3 * CONV_C * 4 + c.kvf.ntslots() * 2 * c.tail_cap * 2048 + 8 * 4
    }

    /// The shared CPU-cached staging slice for one trimmed-state / QSA transfer of `total` bytes; grow-only in
    /// 4 MiB steps, so the pinned GTT a full serve session spends on checkpoint staging stays one buffer.
    fn state_stage(&self, total: usize) -> Result<Slice> {
        let mut st = self.state_stage.borrow_mut();
        if st.as_ref().map_or(true, |s| s.bytes < total) {
            let cap = total.next_multiple_of(4 << 20).max(8 << 20);
            *st = Some(self.state_stage_arena.borrow_mut().alloc(&self.card.g, cap)?);
        }
        Ok(st.unwrap())
    }

    /// Pinned GTT the staging arena holds right now (startup log).
    pub fn state_stage_bytes(&self) -> usize {
        self.state_stage_arena.borrow().allocated
    }

    /// The largest same-slot rewind a conv-only (`Short`) checkpoint survives: appends past the checkpoint
    /// write ring cells `[pos, pos + d) mod RING`; the live window at `pos` spans `hp.window` cells ending at
    /// `pos`, so the first overwritten window cell appears at `d = RING - window` (RING's window-plus-slack
    /// design, see the `RING` docs).
    pub fn ring_slack(&self) -> usize {
        RING - self.hp.window
    }

    /// Whether a same-slot rewind of `d` positions from `cpos` leaves the KVarN tail ring's live cells at
    /// `cpos` intact: appends at `[cpos, cpos + d)` cycle through the same ring slots, overwriting the
    /// checkpoint's cells only once `d` exceeds the slack between the live span (`tail_live`) and the cycle.
    /// Sink cells (`pos < 128`) are pinned and never cycled. Without KVarN slots the question is moot.
    pub fn tail_rewind_safe(&self, sealed: &[u32; 8], cpos: usize, d: usize) -> bool {
        if self.card.kvf.ntslots() == 0 {
            return true;
        }
        let (_, tl) = self.tail_live(sealed, cpos);
        d <= self.card.tail_cap - 128 - tl
    }

    /// The KVarN tail cells a snapshot at frontier `pos` must keep, given the slot's `sealed` frontiers:
    /// sink cells `0..min(pos, 128)` are always live (tile 0 is never sealed), and the cycling window
    /// `[t0, t0 + len)` with `t0 = max(min(sealed over the KVarN slots), 128)`: attention reads positions
    /// below `sealed[slot]` from the pool tiles and `[sealed[slot], pos)` from the f16 tail, so the smallest
    /// frontier across the KVarN slots covers every slot's tail reads. Returns `(t0, len)`.
    pub fn tail_live(&self, sealed: &[u32; 8], pos: usize) -> (usize, usize) {
        let c = &self.card;
        if c.kvf.ntslots() == 0 || pos == 0 {
            return (0, 0);
        }
        let smin = (0..8usize)
            .filter(|&s| c.kvf.kfull[s] >= 12)
            .map(|s| sealed[s] as usize)
            .min()
            .unwrap_or(0);
        let t0 = smin.max(128);
        if pos <= t0 {
            (t0, 0)
        } else {
            (t0, (pos - t0).min(c.tail_cap - 128))
        }
    }

    /// (device buffer, device byte offset, staging byte offset, length) + total size of the staging layout of
    /// the trimmed state of resident slot `res` at frontier `pos`:
    /// - **SWA rings**: only the live window `[pos - n_swa, pos)` of each of the 40 layers. A plane stores 8
    ///   kv-head blocks of RING cells (`kv.glsl::bat_data_f`) plus a scale region (`bat_scale_f`); the window
    ///   wraps at most once, so every (plane, head, wrap-run) is one contiguous copy.
    /// - **conv**: all 48 slot conv states, always full (3.66 MiB).
    /// - **tail**: the sink cells `0..min(pos, 128)` and the cycling live window of `tail_live`.
    /// The `sealed` block rides in the snapshot struct (host-visible BAR), not in the staging bytes.
    fn state_regions(&self, res: usize, pos: usize, n_swa: usize, t0: usize, tlen: usize) -> (Vec<(ash::vk::Buffer, usize, usize, usize)>, usize) {
        let c = &self.card;
        let mut r: Vec<(ash::vk::Buffer, usize, usize, usize)> = vec![];
        let mut h = 0usize;
        let mut runs: Vec<(usize, usize)> = vec![];
        if n_swa > 0 {
            let c0 = (pos - n_swa) % RING;
            let l1 = n_swa.min(RING - c0);
            runs.push((c0, l1));
            if l1 < n_swa {
                runs.push((0, n_swa - l1));
            }
        }
        let pair = c.kvf.pair_bytes(RING);
        let kplane = RING * 8 * (fmt_cell(c.kvf.kswa) + fmt_sb(c.kvf.kswa));
        for layer in 0..40usize {
            let lbase = c.rings.off + res * (40 * pair) + layer * pair;
            for (pbase, f) in [(lbase, c.kvf.kswa), (lbase + kplane, c.kvf.vswa)] {
                let (cell, sb) = (fmt_cell(f), fmt_sb(f));
                for kvh in 0..8usize {
                    for &(rc, rl) in &runs {
                        let len = rl * cell;
                        r.push((c.rings.buf, pbase + (kvh * RING + rc) * cell, h, len));
                        h += len;
                    }
                }
                if sb > 0 {
                    for kvh in 0..8usize {
                        for &(rc, rl) in &runs {
                            let len = rl * sb;
                            r.push((c.rings.buf, pbase + RING * 8 * cell + (kvh * RING + rc) * sb, h, len));
                            h += len;
                        }
                    }
                }
            }
        }
        let cper = 3 * CONV_C * 4;
        for slot in 0..48usize {
            r.push((c.conv.buf, c.conv.off + (slot * c.nres + res) * cper, h, cper));
            h += cper;
        }
        let nts = c.kvf.ntslots();
        if nts > 0 {
            let tcap = c.tail_cap;
            let nsink = pos.min(128);
            let mut truns: Vec<(usize, usize)> = vec![];
            if nsink > 0 {
                truns.push((0, nsink));
            }
            if tlen > 0 {
                let i0 = tail_idx(t0, tcap);
                let l1 = tlen.min(tcap - i0);
                truns.push((i0, l1));
                if tlen > l1 {
                    truns.push((128, tlen - l1));
                }
            }
            for ts in 0..nts {
                for kv in 0..2usize {
                    let base = c.tail.off + ((res * nts + ts) * 2 + kv) * tcap * 2048;
                    for &(ci, cl) in &truns {
                        r.push((c.tail.buf, base + ci * 2048, h, cl * 2048));
                        h += cl * 2048;
                    }
                }
            }
        }
        (r, h)
    }

    /// Snapshot the trimmed state of resident slot `res` at frontier `pos` into pageable host RAM: one batched
    /// device->staging submission, then a memcpy out. The bytes a dense / QSA pass can read again
    /// (window rings, conv, live tail cells) are kept bit-exactly; stale cells (outside every read window)
    /// are not worth paging over PCIe.
    pub fn save_state_snap(&self, res: usize, pos: usize) -> Result<StateSnap> {
        let c = &self.card;
        ensure!(res < c.nres, "state snapshot of out-of-range res {res}");
        let n_swa = pos.min(self.hp.window);
        let sealed: [u32; 8] = {
            let v = c.sealed.read::<u32>(res * 8, 8);
            let mut a = [0u32; 8];
            a.copy_from_slice(&v);
            a
        };
        let (t0, tlen) = self.tail_live(&sealed, pos);
        let (regions, total) = self.state_regions(res, pos, n_swa, t0, tlen);
        let stage = self.state_stage(total)?;
        let mut rec = Rec::new(&c.g, false)?;
        rec.begin(&c.g, false)?;
        unsafe {
            for (dbuf, doff, hoff, len) in &regions {
                c.g.device.cmd_copy_buffer(
                    rec.cb,
                    *dbuf,
                    stage.buf,
                    &[vk::BufferCopy::default().src_offset(*doff as u64).dst_offset((stage.off + hoff) as u64).size(*len as u64)],
                );
            }
        }
        self.submit_rec(&mut rec)?;
        Ok(StateSnap { pos, n_swa, tail_start: t0, tail_len: tlen, sealed, bytes: stage.read::<u8>(0, total) })
    }

    /// Restore a trimmed snapshot into resident slot `res`: staging -> device in one submission, then the
    /// sealed frontiers (host-visible BAR). The caller must have truncated / rolled the sequence's pool
    /// pages to `snap.pos` first (`Kv::truncate`), so no live pool cell was rewritten past the frontier.
    pub fn restore_state_snap(&self, res: usize, snap: &StateSnap) -> Result<()> {
        let c = &self.card;
        ensure!(res < c.nres, "state restore of out-of-range res {res}");
        let (regions, total) = self.state_regions(res, snap.pos, snap.n_swa, snap.tail_start, snap.tail_len);
        ensure!(total == snap.bytes.len(), "state snapshot size {} for pos {} (layout changed?)", snap.bytes.len(), snap.pos);
        let stage = self.state_stage(total)?;
        stage.write(0, &snap.bytes);
        let mut rec = Rec::new(&c.g, false)?;
        rec.begin(&c.g, false)?;
        unsafe {
            for (dbuf, doff, hoff, len) in &regions {
                c.g.device.cmd_copy_buffer(
                    rec.cb,
                    stage.buf,
                    *dbuf,
                    &[vk::BufferCopy::default().src_offset((stage.off + hoff) as u64).dst_offset(*doff as u64).size(*len as u64)],
                );
            }
        }
        self.submit_rec(&mut rec)?;
        c.sealed.write(res * 8, &snap.sealed);
        // L-041: a state restore lowers the sealed frontiers (cells that answered as pool tiles are
        // now tail / batch reads, and the truncated prefix is regenerated from the snapshot): bump.
        self.qsa_cache_bump(res);
        Ok(())
    }

    /// The conv-only checkpoint of a **resident** sequence: the whole conv state (3.66 MiB) + the sealed
    /// frontiers + the QSA hidden tail when the indexer stream is armed and `pos` straddles a 4-token block
    /// (`pos % 4 != 0`: the straddling block's rows live only in the 16-slot `kt` ring, which any append
    /// past `pos` overwrites). Valid for a same-slot rewind of at most `RING - window` positions
    /// (`Kv::rollback`): the SWA rings' slack cells and the KVarN tail window are untouched by the rewind's
    /// overwritten positions, so the live windows still hold the checkpoint's cells.
    pub fn save_short_snap(&self, res: usize, pos: usize) -> Result<ShortSnap> {
        let c = &self.card;
        ensure!(res < c.nres, "short snapshot of out-of-range res {res}");
        let cper = 3 * CONV_C * 4;
        let total = 48 * cper;
        let stage = self.state_stage(total)?;
        let mut rec = Rec::new(&c.g, false)?;
        rec.begin(&c.g, false)?;
        unsafe {
            for slot in 0..48usize {
                c.g.device.cmd_copy_buffer(
                    rec.cb,
                    c.conv.buf,
                    stage.buf,
                    &[vk::BufferCopy::default()
                        .src_offset((c.conv.off + (slot * c.nres + res) * cper) as u64)
                        .dst_offset((stage.off + slot * cper) as u64)
                        .size(cper as u64)],
                );
            }
        }
        self.submit_rec(&mut rec)?;
        let conv = stage.read::<u8>(0, total);
        let sealed: [u32; 8] = {
            let v = c.sealed.read::<u32>(res * 8, 8);
            let mut a = [0u32; 8];
            a.copy_from_slice(&v);
            a
        };
        let qsa_tail = if c.qsa.is_some() && self.qsa_stream(res).1 && pos % crate::qsa::QSA_BLK != 0 {
            Some(self.qsa_tail_save(res)?)
        } else {
            None
        };
        Ok(ShortSnap { pos, conv, sealed, qsa_tail })
    }

    /// Rewind a resident slot's conv state (+ sealed frontiers and the QSA hidden tail when saved) in place:
    /// the SWA rings, the KVarN tail ring, the pool pages and the QSA block keys stay as they are.
    pub fn restore_short_snap(&self, res: usize, snap: &ShortSnap) -> Result<()> {
        let c = &self.card;
        ensure!(res < c.nres, "short restore of out-of-range res {res}");
        let cper = 3 * CONV_C * 4;
        let total = 48 * cper;
        ensure!(snap.conv.len() == total, "short snapshot conv size {} != {total}", snap.conv.len());
        let stage = self.state_stage(total)?;
        stage.write(0, &snap.conv);
        let mut rec = Rec::new(&c.g, false)?;
        rec.begin(&c.g, false)?;
        unsafe {
            for slot in 0..48usize {
                c.g.device.cmd_copy_buffer(
                    rec.cb,
                    stage.buf,
                    c.conv.buf,
                    &[vk::BufferCopy::default()
                        .src_offset((stage.off + slot * cper) as u64)
                        .dst_offset((c.conv.off + (slot * c.nres + res) * cper) as u64)
                        .size(cper as u64)],
                );
            }
        }
        self.submit_rec(&mut rec)?;
        c.sealed.write(res * 8, &snap.sealed);
        if let Some(t) = &snap.qsa_tail {
            self.qsa_tail_restore(res, t)?;
        }
        // L-041: rollback rewind lowers the sealed frontiers; the rewound positions are regenerated
        // (their pool cells rewritten) before any later visit re-reads them: bump.
        self.qsa_cache_bump(res);
        Ok(())
    }

    /// Copy the raw hidden tail of all indexers of resident slot `res` (device -> staging -> Vec).
    fn qsa_tail_save(&self, res: usize) -> Result<Vec<u8>> {
        let c = &self.card;
        let q = c.qsa.as_ref().ok_or_else(|| anyhow::anyhow!("qsa buffers absent (--qsa not given)"))?;
        let tend = crate::qsa::QSA_TAIL * crate::qsa::QSA_NEMBD * 4;
        let total = crate::qsa::QSA_NFULL * tend;
        let stage = self.state_stage(total)?;
        let mut rec = Rec::new(&c.g, false)?;
        rec.begin(&c.g, false)?;
        unsafe {
            for i in 0..crate::qsa::QSA_NFULL {
                c.g.device.cmd_copy_buffer(
                    rec.cb,
                    q.kt.buf,
                    stage.buf,
                    &[vk::BufferCopy::default()
                        .src_offset((q.kt.off + (res * crate::qsa::QSA_NFULL + i) * tend) as u64)
                        .dst_offset((stage.off + i * tend) as u64)
                        .size(tend as u64)],
                );
            }
        }
        self.submit_rec(&mut rec)?;
        Ok(stage.read::<u8>(0, total))
    }

    /// Copy a hidden tail Vec back into resident slot `res`'s indexers (Vec -> staging -> device).
    fn qsa_tail_restore(&self, res: usize, bytes: &[u8]) -> Result<()> {
        let c = &self.card;
        let q = c.qsa.as_ref().ok_or_else(|| anyhow::anyhow!("qsa buffers absent (--qsa not given)"))?;
        let tend = crate::qsa::QSA_TAIL * crate::qsa::QSA_NEMBD * 4;
        let total = crate::qsa::QSA_NFULL * tend;
        ensure!(bytes.len() == total, "qsa tail size {} != {total}", bytes.len());
        let stage = self.state_stage(total)?;
        stage.write(0, bytes);
        let mut rec = Rec::new(&c.g, false)?;
        rec.begin(&c.g, false)?;
        unsafe {
            for i in 0..crate::qsa::QSA_NFULL {
                c.g.device.cmd_copy_buffer(
                    rec.cb,
                    stage.buf,
                    q.kt.buf,
                    &[vk::BufferCopy::default()
                        .src_offset((stage.off + i * tend) as u64)
                        .dst_offset((q.kt.off + (res * crate::qsa::QSA_NFULL + i) * tend) as u64)
                        .size(tend as u64)],
                );
            }
        }
        self.submit_rec(&mut rec)
    }

    /// One batched host <-> device transfer (L-011 C2): page copies `pages` (pool page id -> its host slice,
    /// which may live in different arena chunks: one copy command per distinct buffer), recorded into
    /// **a single command buffer with a single fence**. `save` = device to host. Sequence *state* moves run
    /// through the trimmed snapshots (`save_state_snap` / `restore_state_snap`).
    pub fn copy_pages_state(&self, pages: &[(u32, Slice)], save: bool) -> Result<()> {
        let c = &self.card;
        let g = &c.g;
        if pages.is_empty() {
            return Ok(());
        }
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        let pb = c.page_bytes;
        let mut bufs: Vec<(ash::vk::Buffer, Vec<vk::BufferCopy>)> = vec![];
        for &(pg, ref hs) in pages {
            let d = (c.pool.off + pg as usize * pb) as u64;
            let r = vk::BufferCopy::default().size(pb as u64);
            let r = if save {
                r.src_offset(d).dst_offset(hs.off as u64)
            } else {
                r.src_offset(hs.off as u64).dst_offset(d)
            };
            match bufs.iter_mut().find(|(b, _)| *b == hs.buf) {
                Some((_, regs)) => regs.push(r),
                None => bufs.push((hs.buf, vec![r])),
            }
        }
        unsafe {
            for (hbuf, regs) in &bufs {
                if save {
                    g.device.cmd_copy_buffer(rec.cb, c.pool.buf, *hbuf, regs)
                } else {
                    g.device.cmd_copy_buffer(rec.cb, *hbuf, c.pool.buf, regs)
                }
            }
        };
        self.submit_rec(&mut rec)
    }

    fn submit_rec(&self, rec: &mut Rec) -> Result<()> {
        let g = &self.card.g;
        // L-027: every caller of this helper reads the staging / readback slice on the host right
        // after the wait (QSA + state snapshots, the restore verify). Device writes must be made
        // host-visible before the fence (the barrier the drafter path already issues), or the
        // post-wait memcpy reads stale GPU-L2 lines and a snapshot silently captures old bytes.
        rec.host_barrier(g);
        rec.end(g)?;
        let f = g.fence()?;
        gpu::submit(g, g.cq, rec.cb, f)?;
        gpu::wait(g, f, 0)?;
        unsafe {
            g.device.destroy_fence(f, None);
            g.device.free_command_buffers(g.pool, &[rec.cb]);
        }
        Ok(())
    }

    /// Copy pool page `src` to page `dst` (copy-on-write of a shared partial page).
    pub fn copy_page(&self, src: u32, dst: u32) -> Result<()> {
        let c = &self.card;
        let g = &c.g;
        let r = [vk::BufferCopy::default()
            .src_offset((c.pool.off + src as usize * c.page_bytes) as u64)
            .dst_offset((c.pool.off + dst as usize * c.page_bytes) as u64)
            .size(c.page_bytes as u64)];
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        unsafe { g.device.cmd_copy_buffer(rec.cb, c.pool.buf, c.pool.buf, &r) };
        rec.end(g)?;
        let f = g.fence()?;
        gpu::submit(g, g.cq, rec.cb, f)?;
        gpu::wait(g, f, 0)?;
        unsafe {
            g.device.destroy_fence(f, None);
            g.device.free_command_buffers(g.pool, &[rec.cb]);
        }
        Ok(())
    }

    /// Debugging: fill every per-microbatch-slot buffer and every scratch buffer with `v` (32-bit pattern):
    /// a later read of memory a step did not write shows up as a dependence on `v`.
    pub fn fill_all(&self, v: u32) -> Result<()> {
        let c = &self.card;
        let g = &c.g;
        let bb = &c.bufs;
        let mut ps: Vec<Slice> = vec![bb.x, bb.mixp[0], bb.mixp[1], bb.msgs, bb.q, bb.k, bb.v, bb.r, bb.gte, bb.sink, bb.kdyn, bb.vdyn, bb.kpre, bb.vpre, bb.tab, bb.bkv, bb.part, bb.opre, bb.mx, bb.xn, bb.rlog, bb.rw, bb.gu, bb.act, bb.hn, bb.hg, bb.gsplit];
        ps.extend(bb.inp);
        ps.extend(bb.nrm);
        for c3 in &bb.ctl {
            ps.extend([c3.cg, c3.cgate, c3.cgain, c3.cforget]);
        }
        for m in &c.mb {
            ps.extend(m.b);
            ps.extend([m.bank_b12, m.bank_out, m.pre_out]);
        }
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        for sl in ps {
            rec.fill(g, &sl, sl.bytes & !3, v);
        }
        for sl in [bb.ids, bb.plist, bb.pitems, bb.pitems2] {
            rec.fill(g, &sl, sl.bytes & !3, 0);
        }
        rec.end(g)?;
        let f = g.fence()?;
        gpu::submit(g, g.cq, rec.cb, f)?;
        gpu::wait(g, f, 0)?;
        unsafe {
            g.device.destroy_fence(f, None);
            g.device.free_command_buffers(g.pool, &[rec.cb]);
        }
        Ok(())
    }

    /// Debugging: copy `bytes` of a device slice into `host` (a host_alloc slice).
    pub fn read_back(&self, src: &Slice, host: &Slice, bytes: usize) -> Result<()> {
        let g = &self.card.g;
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        rec.copy(g, src, host, bytes);
        rec.host_barrier(g);
        rec.end(g)?;
        let f = g.fence()?;
        gpu::submit(g, g.cq, rec.cb, f)?;
        gpu::wait(g, f, 0)?;
        unsafe {
            g.device.destroy_fence(f, None);
            g.device.free_command_buffers(g.pool, &[rec.cb]);
        }
        Ok(())
    }

    /// Host memory (GTT) for saved state / pages.
    pub fn host_alloc(&mut self, bytes: usize) -> Result<Slice> {
        self.host_arena.borrow_mut().alloc(&self.card.g, bytes)
    }
}

/// ROI #3: pure seal planning. With the shipped KVarN recipe (`seal_lag` 256) a steady-state token
/// step plans no dispatch; the frontier still advances at each tile-0 / tile boundary. The plan is
/// also the single place the ring-window backstop can fire, before any `Rec` exists.
#[cfg(test)]
mod seal_tests {
    use super::{keep_pending, seal_plan, SealJob};

    const LAG: u32 = 256;
    /// `KvCfg::tail_cap()` for the shipped `tail=2304`: 128 + ceil((2304 + 144) / 128) * 128.
    const TAIL: u32 = 2688;

    fn cur(vals: &[(usize, u32)]) -> Vec<u32> {
        let mut c = vec![0u32; 8];
        for &(slot, v) in vals {
            c[slot] = v;
        }
        c
    }

    /// `tslot` maps slot s to 100 + s so the job's compacted ring index is observable.
    fn plan(ks: &[usize], around: &[u32], committed: u32, pass_end: u32) -> (Vec<SealJob>, Vec<(usize, u32)>) {
        seal_plan(0, ks, around, |s| 100 + s, committed, pass_end, LAG, TAIL).unwrap()
    }

    fn dispatches(jobs: &[SealJob]) -> u32 {
        jobs.iter().map(|j| j.ntiles).sum()
    }

    #[test]
    fn fresh_slot_below_first_tile_plans_nothing() {
        // hi = (committed - 256) / 128 * 128 is 0 until committed reaches 384: the common per-token
        // step, which the old code still turned into an empty CB.
        for committed in [0u32, 1, 128, 300, 383] {
            let (jobs, tile0) = plan(&[2], &cur(&[(2, 0)]), committed, committed);
            assert!(jobs.is_empty(), "committed {committed}: empty CB planned");
            assert!(tile0.is_empty(), "committed {committed}: unexpected frontier write");
        }
    }

    #[test]
    fn tile0_announcement_plans_no_dispatch() {
        // seq -> 128: only the tile-0 frontier announcement. `seal_upto_record` returns Ok(None)
        // iff the job list is empty (it records nothing), so no CB / submit / fence wait follows.
        let (jobs, tile0) = plan(&[2], &cur(&[(2, 0)]), 384, 384);
        assert!(jobs.is_empty());
        assert_eq!(tile0, vec![(2, 128)]);
    }

    #[test]
    fn one_tile_seals_from_tile_one() {
        // sealed frontier 128 -> hi 256: tile 1 only. t0 is the sealed tile index, not the token pos.
        let (jobs, tile0) = plan(&[2], &cur(&[(2, 128)]), 512, 512);
        assert_eq!(
            jobs,
            vec![SealJob { slot: 2, idx: 102, t0: 1, ntiles: 1, hi: 256 }]
        );
        assert!(tile0.is_empty());
        assert_eq!(dispatches(&jobs), 1, "Rec::dispatches must equal sum(ntiles)");
    }

    #[test]
    fn one_job_covers_every_crossed_tile() {
        // 128 -> 384: tiles 1 and 2 in a single dispatch (ntiles 2).
        let (jobs, _) = plan(&[2], &cur(&[(2, 128)]), 640, 640);
        assert_eq!(
            jobs,
            vec![SealJob { slot: 2, idx: 102, t0: 1, ntiles: 2, hi: 384 }]
        );
        assert_eq!(dispatches(&jobs), 2);
    }

    #[test]
    fn decision_is_per_slot() {
        // Both slots cross together: two dispatches, each with its own compacted tslot index.
        let (jobs, _) = plan(&[2, 4], &cur(&[(2, 128), (4, 128)]), 512, 512);
        assert_eq!(
            jobs,
            vec![
                SealJob { slot: 2, idx: 102, t0: 1, ntiles: 1, hi: 256 },
                SealJob { slot: 4, idx: 104, t0: 1, ntiles: 1, hi: 256 },
            ]
        );
        // A batch where only one sequence crosses the tile boundary seals only that slot.
        let (jobs, _) = plan(&[2, 4], &cur(&[(2, 128), (4, 256)]), 512, 512);
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].slot, 2);
        assert_eq!(jobs[0].idx, 102);
    }

    #[test]
    fn ring_gap_bails_before_recording() {
        // pass_end is 3840 positions past the sealed frontier, the ring window is 2688 - 128 = 2560.
        let err = seal_plan(0, &[2], &cur(&[(2, 256)]), |s| s, 4096, 4096, LAG, TAIL)
            .expect_err("ring gap must bail");
        let msg = err.to_string();
        assert!(msg.contains("ring window 2560"), "{msg}");
        assert!(msg.contains("3840-position gap"), "{msg}");
    }

    #[test]
    fn rollback_neither_rewrites_nor_plans() {
        // committed behind the sealed frontier: hi < cur, no job and no backwards frontier write.
        let (jobs, tile0) = plan(&[2], &cur(&[(2, 512)]), 384, 384);
        assert!(jobs.is_empty());
        assert!(tile0.is_empty());
    }

    #[test]
    fn pending_seal_survives_an_empty_round() {
        // Handoff mode: a zero-work round returns None; the earlier pending CB must stay queued.
        let mut pending = Some(7u32);
        keep_pending(&mut pending, None);
        assert_eq!(pending, Some(7));
        keep_pending(&mut pending, Some(9));
        assert_eq!(pending, Some(9));
    }
}

#[cfg(test)]
mod pf_chunk_tests {
    use super::{attn_chunk_with_budget, PART_BYTES, PF_ROWKEY_BUDGET};

    fn nch(n: usize, maxkeys: usize, min: usize, budget: usize) -> usize {
        attn_chunk_with_budget(n, maxkeys, min, budget).1
    }

    /// ROI #2 landing arm: with the budget off the pair must equal the pre-change formula everywhere
    /// (decode bit-lock), including the `min == 0 && maxkeys == 0` corner that must not divide by zero.
    #[test]
    fn budget_off_is_the_pre_change_formula() {
        for n in 1..=16usize {
            for &mk in &[0usize, 1, 255, 256, 512, 1024, 2048, 8192, 131072] {
                for &min in &[128usize, 256, 512] {
                    let nch_max = (PART_BYTES / (n * 8 * 392 * 4)).max(1);
                    let ck = mk.div_ceil(nch_max).max(min).next_multiple_of(256).max(256);
                    assert_eq!(
                        attn_chunk_with_budget(n, mk, min, 0),
                        (ck, mk.div_ceil(ck)),
                        "n={n} maxkeys={mk} min={min}"
                    );
                }
            }
        }
        assert_eq!(attn_chunk_with_budget(8, 0, 0, 0), (256, 0), "min == 0 && maxkeys == 0 must stay finite");
    }

    /// ROI #2 budget arm: the chunk stays a 256 multiple, never shrinks below the unbudgeted value,
    /// always covers every key, and the partials still fit PART_BYTES.
    #[test]
    fn budget_invariants() {
        for &n in &[128usize, 256, 512, 1024, 2048, 4096] {
            for &mk in &[128usize, 1024, 2048, 4096, 16384, 32768, 131072] {
                let (ck, chunk) = attn_chunk_with_budget(n, mk, 512, PF_ROWKEY_BUDGET);
                assert_eq!(ck % 256, 0, "n={n} maxkeys={mk}: ck {ck}");
                assert!(ck >= 256, "n={n} maxkeys={mk}: ck {ck}");
                assert!(
                    ck >= attn_chunk_with_budget(n, mk, 512, 0).0,
                    "n={n} maxkeys={mk}: budget shrank the chunk"
                );
                assert!(ck * chunk >= mk, "n={n} maxkeys={mk}: {ck}*{chunk} < maxkeys");
                assert!(
                    n * 8 * chunk * 1568 <= PART_BYTES,
                    "n={n} maxkeys={mk}: {} B partials exceed PART_BYTES",
                    n * 8 * chunk * 1568
                );
            }
        }
    }

    /// ROI #2/RT1 B1: the replay key's `(nchf_key, nchs_key)` must separate shapes that used to collide.
    #[test]
    fn chunk_counts_partition_the_replay_key() {
        // non-KVarN `pfz == 2` collision: 1024 vs 4096 keys at n = 2048 select 1 vs 2 chunks under the budget.
        assert_eq!(nch(2048, 1024, 512, PF_ROWKEY_BUDGET), 1);
        assert_eq!(nch(2048, 4096, 512, PF_ROWKEY_BUDGET), 2);
        // SWA boundary with the budget OFF (control arm, decode-sized nb): 1 vs 2 chunks.
        assert_eq!(nch(8, 256, 256, 0), 1);
        assert_eq!(nch(8, 512, 256, 0), 2);
        // With the budget ON the SWA chunk is pinned at one chunk for both depths (n >= 128).
        assert_eq!(nch(2048, 256, 256, PF_ROWKEY_BUDGET), 1);
        assert_eq!(nch(2048, 512, 256, PF_ROWKEY_BUDGET), 1);
    }
}

#[cfg(test)]
mod handoff_toggle_tests {
    use super::spec_handoff_enabled;

    #[test]
    fn handoff_toggle_is_strict_and_case_insensitive() {
        for on in ["1", "TRUE", " true ", "On"] {
            assert!(spec_handoff_enabled(on), "{on:?} must enable");
        }
        for off in ["", "0", "false", "OFF", "yes please", "junk", "2"] {
            assert!(!spec_handoff_enabled(off), "{off:?} must NOT enable");
        }
    }
}

#[cfg(test)]
mod regx_route_tests {
    use super::pf_gemm_route;

    /// rt3 M4: `o` is called through mmv_l, but prefill visits must reach gemm_inner so the
    /// K=3072 XQ2 plane and replay bit 24 are actually exercised in production.
    #[test]
    fn prefill_o_k3072_reaches_gemm_inner() {
        assert!(pf_gemm_route(true, 2048, false, false, 3072));
        assert!(pf_gemm_route(true, 80, false, false, 3072));
        assert!(!pf_gemm_route(false, 1, false, false, 3072));
        assert!(!pf_gemm_route(true, 2048, true, false, 3072));
        assert!(!pf_gemm_route(true, 2048, false, true, 3072));
    }
}

#[cfg(test)]
mod attn_pf_f16_tests {
    use super::{attn_pf_f16_eff_word, parse_attn_pf_f16};

    #[test]
    fn env_parse_is_strict_and_trimmed() {
        assert_eq!(parse_attn_pf_f16(Some("1")), 1);
        assert_eq!(parse_attn_pf_f16(Some(" 1 ")), 1);
        assert_eq!(parse_attn_pf_f16(Some("2")), 2);
        assert_eq!(parse_attn_pf_f16(Some("2 ")), 2);
        assert_eq!(parse_attn_pf_f16(Some(" 2")), 2);
        assert_eq!(parse_attn_pf_f16(Some("5")), 5);
        assert_eq!(parse_attn_pf_f16(Some(" 5 ")), 5);
        assert_eq!(parse_attn_pf_f16(Some("6")), 6);
        assert_eq!(parse_attn_pf_f16(Some(" 6 ")), 6);
        for off in [None, Some(""), Some("0"), Some("02"), Some("12"), Some("1.0"), Some("true"), Some("junk"), Some("3"), Some("4")] {
            assert_eq!(parse_attn_pf_f16(off), 0, "{off:?} must not arm an FP16 path");
        }
    }

    #[test]
    fn spec2_never_takes_the_pk_fma_arm() {
        assert_eq!(attn_pf_f16_eff_word(2, 2), 1);
        assert_eq!(attn_pf_f16_eff_word(5, 2), 1);
        assert_eq!(attn_pf_f16_eff_word(1, 2), 1);
        assert_eq!(attn_pf_f16_eff_word(0, 2), 0);
        assert_eq!(attn_pf_f16_eff_word(2, 0), 2);
        assert_eq!(attn_pf_f16_eff_word(5, 0), 5);
        assert_eq!(attn_pf_f16_eff_word(5, 1), 5);
        assert_eq!(attn_pf_f16_eff_word(2, 1), 2);
        assert_eq!(attn_pf_f16_eff_word(6, 2), 1);
        assert_eq!(attn_pf_f16_eff_word(6, 0), 6);
        assert_eq!(attn_pf_f16_eff_word(6, 1), 6);
    }
}

#[cfg(test)]
mod pf_ctrl_io_tests {
    use super::{pf_ctrl_io_gate, ARM_PF_CTRL, ARM_PF_CTRL_IO, ARM_PF_MIX_FUSED};

    #[test]
    fn zero_roundtrip_gate_is_prefill_only() {
        assert!(pf_ctrl_io_gate(true, 0, false, false, true));
        assert!(pf_ctrl_io_gate(true, 1, false, false, true)); // draft capture is still plain prefill
        assert!(!pf_ctrl_io_gate(false, 0, false, false, true)); // decode
        assert!(!pf_ctrl_io_gate(true, 2, false, false, true)); // speculative verify
        assert!(!pf_ctrl_io_gate(true, 0, true, false, true)); // emulation
        assert!(!pf_ctrl_io_gate(true, 0, false, true, true)); // AUX_SKIP=ctrl
        assert!(!pf_ctrl_io_gate(true, 0, false, false, false)); // toggle off
    }

    #[test]
    fn replay_bit_15_is_distinct() {
        assert_eq!(ARM_PF_CTRL_IO, 1 << 15);
        assert_eq!(ARM_PF_CTRL_IO & ARM_PF_CTRL, 0);
        assert_eq!(ARM_PF_CTRL_IO & ARM_PF_MIX_FUSED, 0);
    }
}

#[cfg(test)]
mod pf_conv_slide_tests {
    use super::{pf_conv_slide_gate, ARM_PF_CONV_SLIDE, ARM_PF_CTRL, ARM_PF_CTRL_IO, ARM_PF_MIX_FUSED};

    #[test]
    fn gate_is_plain_prefill_64plus_only() {
        assert!(pf_conv_slide_gate(true, 0, false, 64, true));
        assert!(pf_conv_slide_gate(true, 1, false, 2048, true));
        assert!(!pf_conv_slide_gate(true, 0, false, 63, true));
        assert!(!pf_conv_slide_gate(true, 2, false, 2048, true));
        assert!(!pf_conv_slide_gate(false, 0, false, 2048, true));
        assert!(!pf_conv_slide_gate(true, 0, true, 2048, true));
        assert!(!pf_conv_slide_gate(true, 0, false, 2048, false));
    }

    #[test]
    fn replay_bit_22_is_distinct() {
        assert_eq!(ARM_PF_CONV_SLIDE, 1 << 22);
        assert_eq!(ARM_PF_CONV_SLIDE & ARM_PF_CTRL_IO, 0);
        assert_eq!(ARM_PF_CONV_SLIDE & ARM_PF_CTRL, 0);
        assert_eq!(ARM_PF_CONV_SLIDE & ARM_PF_MIX_FUSED, 0);
    }
}

#[cfg(test)]
mod pf_norm_tests {
    use super::{pf_ctrl_norm_gate, ARM_PF_CTRL_NORM};

    #[test]
    fn norm_prologue_gate_is_plain_prefill_only() {
        assert!(pf_ctrl_norm_gate(true, 0, false, false, true));
        assert!(pf_ctrl_norm_gate(true, 1, false, false, true)); // draft capture
        assert!(!pf_ctrl_norm_gate(false, 0, false, false, true)); // decode
        assert!(!pf_ctrl_norm_gate(true, 2, false, false, true)); // speculative verify
        assert!(!pf_ctrl_norm_gate(true, 0, true, false, true)); // emulation
        assert!(!pf_ctrl_norm_gate(true, 0, false, true, true)); // AUX_SKIP=ctrl
        assert!(!pf_ctrl_norm_gate(true, 0, false, false, false)); // toggle off
    }

    #[test]
    fn replay_bit_30_is_ctrl_norm() {
        assert_eq!(ARM_PF_CTRL_NORM, 1 << 30);
    }
}

#[cfg(test)]
mod sel_row_tests {
    use super::note_sel_rows;
    use std::cell::Cell;

    fn rows(v: &[(usize, u32)]) -> Vec<(usize, u32, u32)> {
        v.iter().map(|&(r, p)| (r, p, 0u32)).collect()
    }

    #[test]
    fn plain_pass_records_last_row_per_run() {
        let sel: Vec<Cell<u32>> = vec![Cell::new(7), Cell::new(7)];
        let last = Cell::new(false);
        note_sel_rows(&sel, &last, &rows(&[(0, 10), (0, 11), (1, 20)]), 1, true);
        assert_eq!((sel[0].get(), sel[1].get()), (1, 2));
        assert!(last.get());
    }

    #[test]
    fn verify_pass_invalidates_until_settled() {
        let sel: Vec<Cell<u32>> = vec![Cell::new(5)];
        let last = Cell::new(false);
        note_sel_rows(&sel, &last, &rows(&[(0, 10), (0, 11)]), 2, true);
        assert_eq!(sel[0].get(), u32::MAX);
        assert!(last.get(), "the settle path needs the verify's write");
    }

    #[test]
    fn written_rows_invalidate_only_overlapping_other_residents() {
        let sel: Vec<Cell<u32>> = vec![Cell::new(0), Cell::new(2), Cell::new(9)];
        let last = Cell::new(false);
        // res 0 writes rows 0..4: res 1's saved row 2 was overwritten, res 2's row 9 was not.
        note_sel_rows(&sel, &last, &rows(&[(0, 0), (0, 1), (0, 2), (0, 3)]), 1, true);
        assert_eq!((sel[0].get(), sel[1].get(), sel[2].get()), (3, u32::MAX, 9));
    }

    #[test]
    fn unwritten_pass_leaves_other_residents_untouched() {
        let sel: Vec<Cell<u32>> = vec![Cell::new(0), Cell::new(7)];
        let last = Cell::new(true);
        note_sel_rows(&sel, &last, &rows(&[(0, 0)]), 1, false);
        assert_eq!((sel[0].get(), sel[1].get()), (u32::MAX, 7));
        assert!(!last.get());
    }
}
