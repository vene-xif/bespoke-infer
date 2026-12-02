//! Autotuned kernel choices (bespoke-infer rule: kernels are templates plus tuned parameters). For every distinct
//! mat-vec shape the engine uses, candidates are timed on the card with the real tensor and the fastest is kept.
//! Results persist in a JSON file per device (bundle artifact): `CHERRY_TUNE_DIR` or ~/.cache/cherry-inkling2.

use crate::gpu::{self, Arena, Gpu, Place, Push, Rec, Slice};
use crate::model::{Tensor, SOA_BLOCK};
use anyhow::{ensure, Result};
use std::collections::BTreeMap;

/// Kernel choice for a mat-vec: 0 = mmv (one row per wave, global loads), 1..=64 = mmv3 with that many rows per
/// workgroup, 100 + r = mmv4 (batch 1, x reused across r rows), 1000 + 10 r + i = persistent mmv4 with
/// PERSIST_WGS[i] workgroups looping over the (row block, pair) items; 2000 + 100 * flags + waves = mmv6 with
/// SGN = 1 (the sign bit is inserted into the grid value instead of flipped on x), 3000 + 100 * flags + waves =
/// mmv6 with SGN = 0 (MoE IQ2/IQ3 only for the 2000 range). Both ranges share the flags/waves digits:
/// F32 / BF16 / expert
/// formats IQ2_* / IQ3_XXS / IQ4_NL / NVFP4: 8 lanes
/// per row, a lane per 32-weight group, x padded in shared memory; 2 or 4 lanes per row at K = 64 / 128, and at
/// K % 256 != 0 multiples of 128 (L-004, K = 1152 experts)) with `waves` (1 / 2 / 4 / 8 / 16, decode wave 1) waves
/// per workgroup and specialization flags (decode wave 1): bit 0 = codebook read through the cache instead of copied
/// to LDS (L-004; the legacy `3100 + waves` is exactly flags = 1), bit 1 = x read globally instead of from padded LDS
/// (XLDS = 0), bit 2 = compiler-unrolled superblock loop (UNR = 1; default rolled). 4000 + waves = mmv7.
/// 5000 + NBB * 16 + WAVES = mmv7_q8_dot4 / mmv7_q5_q6_dot4 (NBB = xq rows staged per dispatch, WAVES =
/// waves per workgroup); only the dedicated `dot4` tune key carries this range.
pub type Choice = u32;

pub const PERSIST_WGS: [u32; 3] = [72, 144, 288];
/// (pipeline spec, grid) of an mmv7 choice (4000 + waves; batched decode, dense)
pub fn mmv7_choice(t: &Tensor, nb: u32, c: Choice) -> (Vec<u32>, (u32, u32, u32)) {
    let wv = c - 4000;
    let wgs = t.rows().div_ceil(8 * wv as usize) as u32;
    (gpu::mmv7_spec(t.fmt, nb, t.k(), wv), (wgs.min(32768), wgs.div_ceil(32768), 1))
}

/// Chunk size for a dot4 candidate: the half-chunk is clamped to one row (`nb == 1` -> 1, never 0).
pub fn dot4_nbb(nb: u32) -> u32 {
    (nb / 2).max(1)
}

/// (pipeline spec, workgroup grid) of a dot4 choice (`c = 5000 + NBB * 16 + WAVES`). RPW = 4, SG = 64 and
/// XLD = 1 are fixed (kernel-kb winner config). The K-quant shader needs all NINE words: `t.fmt` at index 8
/// selects the Q4_K / Q5_K / Q6_K extraction arm; dropping it silently runs the Q5_K arm.
pub fn mmv7_dot4_choice(t: &Tensor, c: Choice) -> (Vec<u32>, (u32, u32, u32)) {
    let d = c - 5000;
    let nbb = d / 16;
    let waves = d % 16;
    let mut spec = vec![nbb, (t.k() / 32) as u32, 4, 64 * waves, 64, waves, 1, 0];
    if matches!(t.fmt, 3 | 4 | 5) {
        spec.push(t.fmt);
    }
    let wgs = t.rows().div_ceil(4 * waves as usize) as u32;
    (spec, (wgs, 1, 1))
}
/// True for either mmv6 encoding (`2000..3000` = SGN 1, `3000..4000` = SGN 0).
pub fn mmv6_family(ch: Choice) -> bool {
    (2000..4000).contains(&ch)
}

/// L-025: lower mmv6 WAVES until the decode grid has at least `min_wgs` workgroups (pair-multiplied for MoE).
/// `row0` in mmv6.comp only redistributes rows over waves; per-row reduction order, codebook class and all math
/// are unchanged, so the result is bit-identical. No-op for every non-mmv6 choice and for tile64 BSOA: its
/// fixed RPW=32/WAVES=4 grid must not be lowered (18 tiles x 8 pairs at n=1 is already the measured peak).
pub fn mmv6_min_wgs(t: &Tensor, ch: Choice, pairs: u32, min_wgs: u32) -> Choice {
    if min_wgs == 0 || !mmv6_family(ch) || is_bsoa(t) {
        return ch;
    }
    // decode wave 1 encoding: ch = base + flags * 100 + waves; base 2000 (SGN 1) or 3000 (SGN 0).
    let wv = ch % 100;
    let keep = ch - wv;
    let rpw = gpu::mmv6_rpw(t.fmt, t.k()) as u32;
    // the SITU=1 grid is identical (a wave covers RPW/2 row pairs, so a grid sized for the full rows still fits)
    let wgs = |w: u32| (t.rows().div_ceil((rpw * w) as usize) as u32).saturating_mul(pairs);
    if wgs(wv) >= min_wgs {
        return ch;
    }
    for w in 1..wv {
        if wgs(w) >= min_wgs {
            return keep + w;
        }
    }
    keep + 1
}

/// (pipeline spec, grid) of an mmv6 choice (`c = base + flags * 100 + waves`, `base` 2000 = SGN 1 / 3000 = SGN 0;
/// see `Choice` for the flag bits).
pub fn mmv6_choice(t: &Tensor, moe: bool, c: Choice, pairs: u32, sorted: bool) -> (Vec<u32>, (u32, u32, u32)) {
    mmv6_choice_s(t, moe, c, pairs, sorted, false)
}

/// (pipeline spec, grid) of an mmv6 choice for the fused SiTU epilogue (SITU = 1, MoE gate_up only): the caller
/// pushes the gate row count (`rows / 2`) as M / ldy; the grid is the same as unfused (a wave covers RPW/2 pairs).
pub fn mmv6_choice_situ(t: &Tensor, c: Choice, pairs: u32, sorted: bool) -> (Vec<u32>, (u32, u32, u32)) {
    mmv6_choice_s(t, true, c, pairs, sorted, true)
}

fn mmv6_choice_s(t: &Tensor, moe: bool, c: Choice, pairs: u32, sorted: bool, situ: bool) -> (Vec<u32>, (u32, u32, u32)) {
    let bsoa = is_bsoa(t);
    let wv = if bsoa { BSOA_WAVES } else { c % 100 };
    let base = if (2000..3000).contains(&c) { 2000 } else { 3000 };
    let flags = (c - base) / 100;
    let spec = if bsoa {
        // Silicon-proven tile64 reader: RPW 32 / LPR 2, WAVES 4, SGN 1, TLDS 1, XLDS 2, UNR 0.
        // Every cached choice bit is ignored so the old 3416 (W16/UNR1/SGN0) cannot be replayed.
        gpu::mmv6_spec_bsoa(t.fmt, moe, t.k(), wv, sorted, situ)
    } else {
        gpu::mmv6_spec_full(
            t.fmt,
            moe,
            t.k(),
            wv,
            if flags & 1 != 0 { Some(false) } else { None },
            if flags & 4 != 0 { 1 } else { 0 },
            if flags & 2 != 0 { 0 } else { 2 },
            if base == 2000 { 1 } else { 0 },
            sorted,
            situ,
        )
    };
    let rpw = if bsoa { gpu::MMV6_BSOA_RPW } else { gpu::mmv6_rpw(t.fmt, t.k()) };
    let wgs = t.rows().div_ceil(rpw * wv as usize) as u32;
    // SoA tensors (repacked ffn_gate_up_exps) push the plane flag onto every mmv6 pipeline they use
    let spec = if t.soa.is_some() { gpu::mmv6_spec_soa(spec, t.soa.map_or(0, |s| s.c)) } else { spec };
    (spec, (wgs.min(32768), wgs.div_ceil(32768), if moe { pairs } else { 1 }))
}

/// (pipeline spec, workgroup grid) of an mmv4 choice for `items` (row blocks x pairs) work items
pub fn mmv4_choice(t: &Tensor, moe: bool, c: Choice, pairs: u32) -> (Vec<u32>, (u32, u32, u32)) {
    let (r, persist, npw) = if c >= 1000 { ((c - 1000) / 10, 1u32, PERSIST_WGS[((c - 1000) % 10) as usize]) } else { (c - 100, 0, 0) };
    let sp = gpu::mmv4_spec(t.row_bytes, t.k(), r as usize);
    let nblk = t.rows().div_ceil(r as usize) as u32;
    let grid = if persist == 1 {
        ((nblk * pairs).min(npw), 1, 1)
    } else {
        (nblk.min(32768), nblk.div_ceil(32768), if moe { pairs } else { 1 })
    };
    (vec![t.fmt, moe as u32, sp[0], sp[1], sp[2], persist], grid)
}

#[derive(Default)]
pub struct Tune {
    pub map: BTreeMap<String, Choice>,
    pub path: Option<std::path::PathBuf>,
    pub dirty: bool,
}

fn mk_push(t: &Tensor, x: &crate::gpu::Slice, y: &crate::gpu::Slice, tick: &crate::gpu::Slice, ids: &crate::gpu::Slice, ones: u64, tabs: u64, k: usize, m: usize, n: u32) -> Push {
    Push::new()
        .p(t.addr)
        .p(x.addr)
        .p(y.addr)
        .p(tick.addr)
        .p(ids.addr)
        .p(ones)
        .u(t.row_bytes as u32)
        .u(k as u32)
        .u(m as u32)
        .u(n)
        .u(k as u32)
        .u(m as u32)
        .u(8)
        .u(t.expert_bytes as u32)
        .u(0)
        .u(0)
        .f(1.0)
        .u(0)
        .p(tabs)
}

/// Bump when the candidate set changes, so cached choices are re-tuned.
/// 20: decode wave 1 - mmv6 flags (XLDS / UNR) and WAVES = 16 in the candidate set; `situ` keys for the fused
/// gate_up epilogue get their own tuned choice.
/// 21: mmv7 covers IQ4_NL (fmt 10) -> the 8-row DFlash-2 draft GEMVs and the verify-row drafter inject GEMVs
/// get batched-decode candidates for the first time (v20 had only mmv/mmv3 there).
/// 22: single-row mmv (choice 0) is dropped from the candidate set exactly where mmv7 is a candidate
/// (dense, nb > 1, mmv7_fmt, K % 256 == 0): tune_one's 8 back-to-back dispatches keep the tensor warm in the
/// 128 MB Infinity Cache, which flatters mmv in-tuner although it loses 1.4-3.1x to mmv7 on cold DRAM at the
/// verify shapes. mmv3 and every mmv7 candidate are kept untouched (unlike the rejected L-004 mmv3/mmvs filter).
/// 23: v22's choice-0 exclusion applied to EVERY mmv7-eligible shape, starving the tiny-M matrices on 1-4 WGs
/// out of 80 CUs. The first AUX_PROF=1 verify profile: ctrl_down (f0, m=64, K=4608) picked 4001 -> 1.97 ms @ n=4
/// / 3.38 ms @ n=8, router (f0, m=128, K=2304) picked 4002 -> 1.04 / 1.60 ms, sink (f1, m=24, K=2304) picked
/// 4016 -> 30x, 0.026 -> 0.770 ms @ n=8; mmv7 stays the winner at m >= 512 (k/v/q/o). Fix: keep the hot-IC mmv
/// exclusion only where mmv7 has enough rows to fill the GPU (mmv7_ok && rows >= 512), so m < 512 keeps choice 0;
/// and drop mmv7 from the candidate set entirely below 64 rows (m = 24/32 cannot beat mmv/mmv3 there and must
/// not pick a 1-WG mmv7 by tuner noise).
/// 24: load-time SoA repack of `ffn_gate_up_exps` (IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS, CHERRY_GATE_UP_SOA=1
/// default). The tune key carries `-soa` so a canonical choice can never be replayed against plane bytes; the
/// bump invalidates the cached shapes once (every key gains the version prefix, unchanged shapes re-tune).
/// 25: MoE candidates are timed with the Infinity Cache flushed between reps (256 MiB read sweep;
/// `CHERRY_TUNE_COLD=0` opts out, dense keys keep the warm loop), plus `SGN=1` (sign into the grid value) mmv6
/// arms at `2000 + flags*100 + waves` for MoE fmt 6-9 - bit-identical arms, cold-ranked.
/// 26: `q` / `gate` dense keys are split (`-q` / `-gate` tag), dense >= 512-row weights are ranked with the
/// existing `ic_flush` cold eviction (ROI #8 scratch, no second shader), and the dedicated `-dot4` key sweeps
/// `5000 + NBB*16 + WAVES` chunk/wave choices with synthetic Q8_1 activations.
/// 27: `-dot4` keys clear non-dot4 candidates and sweep ONLY full-batch `NBB = nb` (1 dispatch/batch,
/// `WAVES ∈ {2, 4, 8}`), fixing the v26 bug where half-chunk `dot4_nbb(nb)` was timed as 1 dispatch.
/// Do NOT bump this for the BSOA arm: `-bsoa` segregates the key, and the BSOA choice is now FIXED
/// (`BSOA_CHOICE`) with a forced spec in `mmv6_choice_s`. A global invalidation would silently re-tune
/// every unrelated nb=1 dense/MoE shape: v28 did exactly that and changed n=1 choices (e.g.
/// `f1-m32-nb1` 0 -> 104) that verify (nb>1) rewrites to choice 0, breaking the n=1 <-> spec=2 bit contract.
const CANDIDATES_VERSION: u32 = 27;

/// Fixed decode choice for fmt 6/7/8/9 tile64 BSOA: base 2000 (SGN 1), no flags (TLDS 1 / XLDS 2 /
/// UNR 0), WAVES 4. `mmv6_choice_s` overrides RPW to 32 and builds the spec from these constants.
pub const BSOA_CHOICE: Choice = 2004;
pub const BSOA_WAVES: u32 = 4;

/// True for the four in-place tile64 gate_up formats; their only decode reader is `mmv6` SOA = 2.
pub fn is_bsoa(t: &Tensor) -> bool {
    matches!(t.fmt, 6 | 7 | 8 | 9) && t.soa.is_some_and(|s| s.c == SOA_BLOCK)
}

/// Tune key; `situ` = the fused MoE gate_up SiTU choice (mmv6 SITU = 1 only, so it tunes separately:
/// a non-SITU best choice need not be best with the fused epilogue). `tag` splits only the dense `q` / `gate`
/// roles (and carries the `dot4` family); MoE / prefill / every other role keep the shared key.
pub fn key_t(t: &Tensor, moe: bool, nb: u32, situ: bool, tag: &str) -> String {
    format!(
        "v{CANDIDATES_VERSION}-f{}-k{}-m{}-rb{}-{}-nb{}{}{}{}",
        t.fmt,
        t.k(),
        t.rows(),
        t.row_bytes,
        if moe { "moe" } else { "dense" },
        nb,
        if situ { "-situ" } else { "" },
        if t.soa.map_or(0, |s| s.c) == SOA_BLOCK { "-bsoa" } else if t.soa.is_some() { "-soa" } else { "" },
        if tag.is_empty() { String::new() } else { format!("-{tag}") }
    )
}

pub fn key(t: &Tensor, moe: bool, nb: u32, situ: bool) -> String {
    key_t(t, moe, nb, situ, "")
}

impl Tune {
    pub fn load(card: &str) -> Tune {
        let dir = std::env::var("CHERRY_TUNE_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|_| std::path::PathBuf::from(std::env::var("HOME").unwrap_or_default()).join(".cache/cherry-inkling2"));
        let path = dir.join(format!("tune-{}.json", card.replace(':', "-")));
        let map = std::fs::read(&path)
            .ok()
            .and_then(|b| serde_json::from_slice::<BTreeMap<String, Choice>>(&b).ok())
            .unwrap_or_default();
        Tune { map, path: Some(path), dirty: false }
    }

    pub fn save(&mut self) {
        if !self.dirty {
            return;
        }
        if let Some(p) = &self.path {
            let _ = std::fs::create_dir_all(p.parent().unwrap());
            let _ = std::fs::write(p, serde_json::to_vec_pretty(&self.map).unwrap());
        }
        self.dirty = false;
    }
}

/// Infinity-Cache flush scratch for cold MoE ranking. One 64 KiB tile per workgroup (see `ic_flush.comp`); the
/// sink has one word per workgroup so EVERY WG's load chain ends in an observable store (no lane-0-only guard,
/// which ACO DCEs into 4095 empty workgroups). The sweep is read-only over the scratch, never over model bytes.
/// `_arena` must outlive the returned slices; on any failure it is left empty so the tune falls back to warm.
fn cold_flush(g: &Gpu, arena: &mut Arena) -> Option<(Slice, Slice, u32)> {
    const HEADROOM: u64 = 768 << 20; // desktop + driver reserve: never allocate below this much free VRAM
    const SIZES_MIB: [u32; 3] = [256, 192, 144]; // 144 = 128 MiB IC + 16 MiB margin
    let (used, total) = g.vram_sysfs()?;
    let free = total.saturating_sub(used);
    if free <= HEADROOM {
        eprintln!("tune: no IC flush scratch, warm ranking (free VRAM {} MiB <= {} MiB reserve)", free >> 20, HEADROOM >> 20);
        return None;
    }
    let budget = (free - HEADROOM) >> 20;
    let requested = std::env::var("CHERRY_TUNE_FLUSH_MIB")
        .ok().and_then(|v| v.trim().parse::<u32>().ok()).unwrap_or(SIZES_MIB[0]);
    let mut tried = Vec::new();
    for mib in [requested.min(SIZES_MIB[0]).max(SIZES_MIB[2]), SIZES_MIB[1], SIZES_MIB[2]] {
        if u64::from(mib) > budget || tried.contains(&mib) {
            continue;
        }
        tried.push(mib);
        match arena.alloc(g, (mib as usize) << 20) {
            Ok(src) => {
                let groups = (src.bytes / 4 / 16384) as u32;
                match arena.alloc(g, groups as usize * 4) {
                    Ok(sink) => return Some((src, sink, groups)),
                    Err(err) => eprintln!("tune: IC flush sink allocation failed ({mib} MiB): {err:#}"),
                }
            }
            Err(err) => eprintln!("tune: IC flush scratch allocation failed ({mib} MiB): {err:#}"),
        }
        arena.free_all(g);
    }
    eprintln!("tune: no IC flush scratch, warm ranking");
    None
}

/// Time candidates for tensor `t` (dense with `nb` rows, or expert mode with 8 pairs) and return the fastest choice.
/// `situ` (decode wave 1): only mmv6 candidates, dispatched with SITU = 1 (`M` = gate rows, like the engine's fused
/// gate_up push). An mmv6-ineligible situ tensor returns 0, which makes the engine fall back to mmv_moe + situ.
/// Tile64 BSOA is NOT swept: its choice is fixed at `BSOA_CHOICE` and the spec forced by `mmv6_choice_s`,
/// so a cached 3416 (W16/UNR1/SGN0, slower than canonical at both batch sizes) can never be selected.
pub fn tune_one(g: &Gpu, t: &Tensor, moe: bool, nb: u32, tabs: u64, ones: u64, situ: bool, dot4: bool) -> Result<Choice> {
    if is_bsoa(t) {
        return Ok(BSOA_CHOICE);
    }
    let mut a = Arena::new(Place::DeviceOnly, 0);
    let mut h = Arena::new(Place::Device, 0);
    let k = t.k();
    let m = t.rows();
    let pairs = if moe { 8u32 } else { 1 };
    let x = a.alloc(g, 16 * k.max(64) * 4)?;
    let y = a.alloc(g, (nb.max(pairs) as usize) * m * 4)?;
    let ids = h.alloc(g, 64 * 4)?;
    ids.write(0, &(0..64u32).map(|i| i * 13 % 128).collect::<Vec<_>>());
    let tick = h.alloc(g, 256)?;
    tick.write(0, &[1u32; 4]);
    let fence = g.fence()?;
    let mut best = (f64::MAX, 0u32);
    // mmv6 needs whole 32-weight groups; the superblock-oriented formats need their superblock multiple (L-003:
    // F32 / BF16 / Q8_0 / IQ4_NL also at K % 256 != 0, NVFP4 at K % 64)
    let mmv6_ok = gpu::mmv6_fmt(t.fmt)
        && t.k() <= 8192
        && (t.k() % 256 == 0
            || (matches!(t.fmt, 0..=2 | 10) && t.k() % 32 == 0)
            || (t.fmt == 11 && t.k() % 64 == 0)
            || (moe && t.k() % 32 == 0));
    let mmv6_cand = (nb == 1 || moe) && mmv6_ok;
    // SoA tensors have only mmv6 (mmv / mmv3 / mmv4 / mmv7 decode canonical GGUF bytes, and the driver of the
    // repack is the mmv6 plane layout): every other candidate family is excluded, so the tuned choice is always
    // an mmv6 code (canonical keys 3000-range; a SoA key never gets the SGN=1 2000-range arm) and the engine
    // never falls through to a kernel that would read the planes wrong.
    if t.soa.is_some() {
        ensure!(mmv6_cand, "tune_one: SoA tensor needs an mmv6 candidate (fmt {} k {})", t.fmt, t.k());
    }
    // tried and removed in L-004: dropping the mmv3 / mmv4 candidates where mmv6 (a streaming kernel) is available,
    // because tune_one's 8 back-to-back dispatches run the tensor warm in the 128 MB Infinity Cache and flatter the
    // LDS-staging kernels. It measured 0.2-0.3 ms/step SLOWER in the engine than the open candidate set (the k / v
    // projection asymmetry that motivated it is not a kernel-choice effect: both shapes share one tune key).
    // mmv7 (batched dense) is ON by default on cherry (L-011): the full G3 batched-decode campaign (fresh processes,
    // all shapes) is deterministic and bit-clean here, and the tuner only ever keeps it when it times faster.
    // `CHERRY_MMV7=0` (or the old `AUX_MMV7=0`) opts out; on aux1 the kernel was nondeterministic in-engine
    // (run-to-run different logits on 2+ row batches although bitwise stable alone; cause open - aux LOG L-021).
    // v21: IQ4_NL (fmt 10) joins - the shader's group_w branch is nibble-verified against ggml
    // dequantize_row_iq4_nl; the 8-row DFlash-2 draft GEMVs are the first nb > 1 fmt-10 shapes.
    // v23: mmv7 is a candidate only at rows >= 64: below that the whole shape fits a handful of workgroups,
    // the kernel starves on 1-4 WGs out of 80 CUs and tuner noise can pick it (sink m=24: 30x in-engine).
    let mmv7_ok = !situ && !moe && t.soa.is_none() && nb > 1 && t.rows() >= 64 && gpu::mmv7_fmt(t.fmt) && t.k() % 256 == 0
        && [std::env::var("CHERRY_MMV7"), std::env::var("AUX_MMV7")].iter().flatten().all(|v| v != "0");
    // v22 (narrowed by v23): where mmv7 is a candidate AND the shape has enough rows for mmv7 to fill the GPU
    // (rows >= 512: k / v / q / o / head), single-row mmv (choice 0) is disqualified: its in-tuner win is a
    // warm-cache artifact, see CANDIDATES_VERSION. Below 512 rows (sink m=24, ctrl_down m=64, router m=128)
    // choice 0 stays, or the tiny-M matrices land on starved 1-4 WG mmv7. mmv3 stays everywhere (it beat mmv7
    // on some warm benches and is batched; the L-004 failure came from dropping LDS-staging kernels wholesale).
    let mmv_hot_ic = mmv7_ok && t.rows() >= 512;
    let mut cands: Vec<Choice> = if situ || mmv_hot_ic || t.soa.is_some() { Vec::new() } else { vec![0] };
    if !situ && t.soa.is_none() {
        for r in [4u32, 8, 16] {
            if r as usize * ((t.row_bytes + 7) / 4) <= 8192 {
                cands.push(r);
            }
        }
    }
    if mmv6_cand {
        // decode wave 1: waves up to 16 (needs workgroup size 64 * waves <= maxComputeWorkGroupSize[0], 1024 on the
        // RX 6900 XT) x XLDS (padded-LDS x vs global reads) x UNR (rolled vs unrolled superblock loop) x, for the
        // IQ2/IQ3 formats, TLDS (codebook copied into LDS vs read through the cache, L-004). All bit-identical.
        let tlds_bits: &[u32] = if (6..=9).contains(&t.fmt) { &[0, 1] } else { &[0] };
        for wv in [1u32, 2, 4, 8, 16] {
            if 64 * wv > g.max_wg {
                continue;
            }
            for xbit in [0u32, 2] {
                // flags bits: 1 = TLDS off, 2 = XLDS 0, 4 = UNR 1
                for ubit in [0u32, 4] {
                    for tb in tlds_bits {
                        cands.push(3000 + (xbit | ubit | tb) * 100 + wv);
                        // v25: SGN=1 inserts the sign into the grid value instead of flipping x. Same FMA order,
                        // bit-identical by construction; only canonical MoE IQ2/IQ3 keys get the extra arm.
                        if moe && t.soa.is_none() {
                            cands.push(2000 + (xbit | ubit | tb) * 100 + wv);
                        }
                    }
                }
            }
        }
    }
    if mmv7_ok {
        for wv in [1u32, 2, 4, 8, 16] {
            cands.push(4000 + wv);
        }
    }
    // v26: the dedicated `-dot4` key sweeps chunk/wave specialization of the Q8_1 dot4 family on the real
    // dense tensor. `nb/2` is clamped to one row (nb = 1 must yield NBB = 1, never 0). Only this key carries
    // 5000..6000 choices; the ordinary key keeps its mmv/mmv3/mmv4/mmv6/mmv7 ladder and can never fall through.
    let dense_dot4 = !moe && !situ && t.soa.is_none() && (1..=8).contains(&nb) && t.rows() >= 512
        && (t.fmt == 2 && k % 32 == 0 || matches!(t.fmt, 3 | 4 | 5) && k % 256 == 0);
    let dot4_on = dot4 && dense_dot4 && std::env::var("CHERRY_TUNE_DOT4").is_ok_and(|v| v.trim() == "1");
    let xq = if dot4_on {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64 ^ ((k as u64) << 17) ^ nb as u64;
        let mut bytes = vec![0u8; nb as usize * (k / 32) * 40];
        for b in 0..nb as usize {
            for blk in 0..k / 32 {
                let mut xs = [0f32; 32];
                let (mut mx, mut sum) = (0f32, 0f32);
                for x in &mut xs {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    *x = 0.125 + ((seed >> 40) as f32 / (1u64 << 24) as f32) * 0.5;
                    mx = mx.max(*x);
                    sum += *x;
                }
                let dx = mx / 127.0;
                let off = (b * (k / 32) + blk) * 40;
                for (i, x) in xs.iter().enumerate() {
                    bytes[off + i] = (x / dx).round().clamp(-127.0, 127.0) as i8 as u8;
                }
                bytes[off + 32..off + 36].copy_from_slice(&dx.to_le_bytes());
                bytes[off + 36..off + 40].copy_from_slice(&sum.to_le_bytes());
            }
        }
        let s = h.alloc(g, bytes.len())?;
        s.write(0, &bytes);
        // Dedicated `-dot4` key: sweep ONLY full-batch NBB = nb (1 dispatch/batch) across WAVES 2/4/8.
        cands.clear();
        for w in [2u32, 4, 8] {
            cands.push(5000 + nb * 16 + w);
        }
        Some(s)
    } else {
        None
    };
    if !dot4_on && !situ && t.soa.is_none() && (nb == 1 || moe) {
        for r in [4u32, 8, 16] {
            let sp = gpu::mmv4_spec(t.row_bytes, k, r as usize);
            if (sp[0] * sp[1]) as usize * 4 <= 28 * 1024 && sp[2] <= 4 {
                cands.push(100 + r);
            }
        }
    }
    // v25/v26: cold ranking for MoE keys and eligible dense keys. The flush and the candidate share ONE Rec
    // and ONE submit; `Rec::dispatch`'s full barrier after every ungrouped dispatch orders the two kernels.
    // `ic_flush` (ROI #8 scratch, reused as-is) has its own profile tag, so the candidate timing is looked up
    // by pipeline name below, never by `values().next()`.
    let cold_on = std::env::var("CHERRY_TUNE_COLD").map_or(true, |v| v.trim() != "0");
    let dense_cold = dense_dot4 && cold_on;
    let mut flush_arena = Arena::new(Place::DeviceOnly, 0);
    let flush = if (moe || dense_cold) && cold_on { cold_flush(g, &mut flush_arena) } else { None };
    let flush_pipe = flush.map(|_| g.pipe("ic_flush", &[])).transpose()?;
    let flush_push = flush.map(|(src, sink, _)| Push::new().p(src.addr).p(sink.addr).u((src.bytes / 4) as u32));
    for c in cands {
        let (pipe, grid, push) = if (5000..6000).contains(&c) {
            let Some(xq) = xq else { unreachable!("dot4 choice without an xq region") };
            let (spec, grid) = mmv7_dot4_choice(t, c);
            let pname = if t.fmt == 2 { "mmv7_q8_dot4" } else { "mmv7_q5_q6_dot4" };
            let pipe = g.pipe(pname, &spec)?;
            let push = mk_push(t, &x, &y, &xq, &ids, ones, tabs, k, m, spec[0]);
            (pipe, grid, push)
        } else if c == 0 {
            let pipe = g.pipe("mmv", &[t.fmt, if moe { 1 } else { nb }, moe as u32, 0])?;
            let push = mk_push(t, &x, &y, &tick, &ids, ones, tabs, k, m, if moe { pairs } else { nb });
            (pipe, (m.min(32768) as u32, m.div_ceil(32768) as u32, pairs), push)
        } else if c >= 100 {
            let (spec, grid) = if (4000..5000).contains(&c) {
                mmv7_choice(t, nb, c)
            } else if mmv6_family(c) {
                // tune_one's synthetic ids hold 64 routing entries with no ids[64+] permutation scratch.
                if situ {
                    mmv6_choice_situ(t, c, pairs, false)
                } else {
                    mmv6_choice(t, moe, c, pairs, false)
                }
            } else {
                mmv4_choice(t, moe, c, pairs)
            };
            let pname = if (4000..5000).contains(&c) { "mmv7" } else if mmv6_family(c) { "mmv6" } else { "mmv4" };
            let pipe = g.pipe(pname, &spec)?;
            // situ: M / ldy = the gate row count (rows / 2), like the engine's fused push; the SoA plane offsets
            // follow `tabs` on mmv6 only (constant_id 13 layout), and beta / lb ride last
            let mut push = mk_push(t, &x, &y, &tick, &ids, ones, tabs, k, if situ { m / 2 } else { m }, if moe { pairs } else { nb });
            if mmv6_family(c) {
                push = push.soa(t.soa);
            }
            if situ {
                push = push.f(1.0).f(0.0);
            }
            (pipe, grid, push)
        } else {
            let rw = ((t.row_bytes + 7) / 4) as u32;
            let pipe = g.pipe("mmv3", &[t.fmt, if moe { 1 } else { nb }, moe as u32, c, rw, 1, 0, 0])?;
            let push = mk_push(t, &x, &y, &tick, &ids, ones, tabs, k, m, if moe { pairs } else { nb });
            (pipe, (m.div_ceil(c as usize).min(32768) as u32, m.div_ceil(c as usize).div_ceil(32768) as u32, pairs), push)
        };
        let pname = pipe.name;
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, true)?;
        for _ in 0..8 {
            if let (Some(fp), Some(fp_push)) = (flush_pipe.as_ref(), flush_push.as_ref()) {
                let Some((_, _, groups)) = flush else { unreachable!() };
                rec.dispatch(g, fp, fp_push, (groups, 1, 1));
            }
            rec.dispatch(g, &pipe, &push, grid);
        }
        rec.end(g)?;
        gpu::submit(g, g.cq, rec.cb, fence)?;
        gpu::wait(g, fence, 0)?;
        let mut prof = BTreeMap::new();
        rec.profile(g, &mut prof)?;
        // `ic_flush` rides the same Rec: take the candidate's own named timing, never the first map entry.
        let (ns, cnt) = prof.get(pname).copied().unwrap_or((f64::MAX, 1));
        let per = ns / cnt as f64;
        if per < best.0 {
            best = (per, c);
        }
        unsafe { g.device.free_command_buffers(g.pool, &[rec.cb]) };
    }
    flush_arena.free_all(g);
    unsafe { g.device.destroy_fence(fence, None) };
    a.free_all(g);
    h.free_all(g);
    Ok(best.1)
}

#[cfg(test)]
mod tune_tests {
    use super::*;
    use bespoke_sdk_weights::gguf::GgmlType;

    fn iq3() -> Tensor {
        let rows = 2304;
        Tensor {
            addr: 0,
            ty: GgmlType::IQ3_XXS,
            fmt: 9,
            dims: vec![2304, rows],
            row_bytes: 98 * 72,
            expert_bytes: 98 * 72 * rows,
            soa: None,
        }
    }

    #[test]
    fn sgn_range_decodes_as_mmv6_with_sign_in_grid() {
        let t = iq3();
        let (sgn1, grid1) = mmv6_choice(&t, true, 2104, 8, false);
        let (sgn0, grid0) = mmv6_choice(&t, true, 3104, 8, false);
        assert_eq!(sgn1[7], 1, "2000-range must specialize SGN=1 (constant_id 7)");
        assert_eq!(sgn0[7], 0, "3000-range must keep SGN=0");
        // flags / waves digits are shared: only the sign axis differs
        assert_eq!(&sgn1[..7], &sgn0[..7]);
        assert_eq!(&sgn1[8..], &sgn0[8..]);
        assert_eq!(grid1, grid0);
        assert_eq!(mmv6_choice_situ(&t, 2104, 8, false).0[7], 1);

        let (wide, _) = mmv6_choice(&t, true, 2216, 8, false); // flags 2 (XLDS 0), waves 16
        assert_eq!(wide[7], 1);
        assert_eq!(wide[8], 0);
        assert_eq!((wide[4], wide[5], wide[6]), (16, 1024, 0));
        assert!(mmv6_family(2001) && mmv6_family(3999) && !mmv6_family(1999) && !mmv6_family(4000));
    }

    #[test]
    fn min_wgs_preserves_the_sgn_base() {
        let t = iq3();
        assert_eq!(mmv6_min_wgs(&t, 2116, 8, 1000), 2101);
        assert_eq!(mmv6_min_wgs(&t, 3116, 8, 1000), 3101);
        assert_eq!(mmv6_min_wgs(&t, 4002, 8, 1000), 4002);
    }

    #[test]
    fn bsoa_choice_is_fixed_and_forces_rpw32_w4_sgn1() {
        use crate::model::Soa;
        let mut t = iq3();
        t.soa = Some(Soa { a: 41472, b: 1368576, c: SOA_BLOCK });
        assert!(is_bsoa(&t));
        // A stale tuned 3416 (W16 / UNR1 / SGN0) must not survive: every spec axis is forced.
        let (spec, grid) = mmv6_choice_situ(&t, 3416, 8, false);
        assert_eq!((spec[3], spec[4], spec[5], spec[6], spec[7], spec[8], spec[10], spec[13]),
                   (1, 4, 256, 0, 1, 2, 32, SOA_BLOCK));
        assert_eq!(grid, (2304u32.div_ceil(32 * 4), 1, 8));
        let (plain, grid_plain) = mmv6_choice(&t, true, 3416, 8, false);
        assert_eq!(&plain[..12], &spec[..12], "non-SITU arm must match every axis except SITU");
        assert_eq!((plain[12], grid_plain), (0, grid));
        assert_eq!(mmv6_min_wgs(&t, 2004, 8, 1000), 2004, "BSOA must skip the L-025 wave floor");
    }

    fn q4k() -> Tensor {
        Tensor {
            addr: 0,
            ty: GgmlType::Q4_K,
            fmt: 3,
            dims: vec![2304, 3072],
            row_bytes: 144 * (2304 / 256),
            expert_bytes: 0,
            soa: None,
        }
    }

    #[test]
    fn key_t_appends_only_the_requested_role_tag() {
        let t = q4k();
        let base = key(&t, false, 4, false);
        assert_eq!(base, key_t(&t, false, 4, false, ""));
        assert_eq!(key_t(&t, false, 4, false, "q"), format!("{base}-q"));
        assert_eq!(key_t(&t, false, 4, false, "gate"), format!("{base}-gate"));
        assert_eq!(key_t(&t, false, 4, false, "dot4"), format!("{base}-dot4"));
        assert_ne!(key_t(&t, false, 4, false, "q"), key_t(&t, false, 4, false, "gate"));
        assert_eq!(key(&t, true, 8, true), key_t(&t, true, 8, true, ""));
    }

    #[test]
    fn dot4_choice_encodes_nbb_waves_and_keeps_fmt_at_spec_index_8() {
        let t = q4k();
        for (n, w) in [(1u32, 2u32), (2, 4), (4, 8), (8, 2)] {
            let (spec, grid) = mmv7_dot4_choice(&t, 5000 + n * 16 + w);
            assert_eq!(spec.len(), 9, "the K-quant dot4 shader needs all nine constants");
            assert_eq!((spec[0], spec[3], spec[4], spec[5]), (n, 64 * w, 64, w));
            assert_eq!(spec[8], 3, "t.fmt must never be dropped from the fallback spec");
            assert_eq!(grid, (3072u32.div_ceil(4 * w), 1, 1));
        }
        let q8 = q4k();
        let mut q8 = q8.clone();
        q8.fmt = 2;
        q8.row_bytes = 2304 / 32 * 34;
        assert_eq!(mmv7_dot4_choice(&q8, 5000 + 8 * 16 + 4).0.len(), 8);
        assert!(!mmv6_family(5000) && !mmv6_family(5136));
    }

    #[test]
    fn dot4_half_chunk_never_becomes_zero() {
        assert_eq!(dot4_nbb(1), 1);
        assert_eq!(dot4_nbb(2), 1);
        assert_eq!(dot4_nbb(4), 2);
        assert_eq!(dot4_nbb(8), 4);
    }
}
