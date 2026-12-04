# L-026 RT=42 checklist — attn_pf row tile 21 -> 42 (FP32 bit-identical, LDS <= 32 KiB, 2 WGs/CU)

Target: `bespoke-infer/cores/cherry-inkling2-vulkan/`. Read-only draft; no repo edits.

## A. Shader `engine/shaders/attn_pf.comp`

### A1. constant_id for RT (line 24)
- Replace `#define RT 21u` with `layout(constant_id = 5) const uint RT = 21u;`
- Note: ids 0..3 owned by kv.glsl, id 4 = FP16. RT becomes id 5.
- Ks/Vs/Ks16/Vs16/Tb dimensions use RT; with RT=42: Tb = 3*42 = 126 rows.

### A2. Thread-to-row mapping (lines 69-71 and 98-109, 217-234)
Current:
```
uint qi = t >> 2, sl = t & 3u;   // qi in 0..63
uint ri = qi / 3u, hj = qi % 3u; // ri in 0..20
bool qlive = qi < 3u * RT;       // 63
```
Change per-query body wrapping: outer loop over query passes; only one query's qv/acc/rq live at a time (no VGPR growth).
```
for (uint qp = 0u; qp < RT / 21u; ++qp) {
    uint qi = (t >> 2) + 64u * qp;
    if (qi >= 3u * RT) continue;   // tail slots for RT=42: qi 126,127 invalid
    uint ri = qi / 3u, hj = qi % 3u;
    bool live = qlive && r >= start && r < send;  // recomputed per qi
    ... qv[8] load using r = r_lo + ri ...
    ... q16[8], acc[8], rq[4], snk, m, l ...
    ... bias Tb[qi][key] producer (lines 195-215) reads qi ...
    ... score/PV loop (lines 217-234) reads Tb[qi][key] ...
}
```
- `r = r_lo + ri` with ri in 0..41 => r in r_lo..r_lo+41; r_hi = min(n, r_lo+RT) guards via `live`.
- qlive becomes `qi < 3u * RT` (126). Keep `qlive` defined before loop or as condition.

### A3. Tb dimension (line 44) — already `shared float Tb[3u * RT][KB + 1u];`
- No source change needed; with RT=42 becomes `shared float Tb[126][17];` = 8,568 B.
- Max index: qi up to 125, key up to 15 => 125*16+15 = 2015 < 126*17 = 2142. OK.

### A4. Ks/Vs dimensions (lines 28-33) — unchanged
- `shared vec4 Ks[KB][36];` = 16*36*16 = 9,216 B each; Ks+Vs = 18,432 B.
- Ks16/Vs16 sized `[FP16?KB:1][FP16?36:1]` = 16 B when FP16=0. Keep FP16=0.

### A5. Other LDS arrays (lines 45, 51-53) — unchanged
- `shared uint seg_end;` 4 B.
- `shared float AKS[2][128]; BKS[2][128]; CVS[2][128];` = 3,072 B.

### A6. r_lo/r_hi/segment handling (lines 61-95) — unchanged
- `r_lo = tile * RT`; `r_hi = min(n, r_lo + RT)`. segment logic unchanged.

### A7. part writes (lines 236-252) — unchanged
- `b0 = (r*8+g)*nch` per row; chunks logic unchanged.

## B. Engine Rust `engine/src/engine.rs`

### B1. Add attn_pf_rt() (after line 75, before line 77 pf_fam)
```
pub fn attn_pf_rt() -> u32 {
    std::env::var("CHERRY_ATTN_PF_RT").ok().and_then(|v| v.parse().ok()).unwrap_or(21).max(21) // or exact: 42 if == "42" else 21
}
```
Plan spec: `env CHERRY_ATTN_PF_RT == "42" as u32 + 21`, default 21, escape =21. So:
```
pub fn attn_pf_rt() -> u32 {
    (std::env::var("CHERRY_ATTN_PF_RT").is_ok_and(|v| v == "42") as u32) * 21 + 21
}
```
Wait that gives 42 if "42", else 21. Yes.

### B2. pipe spec append (line 2062)
- Change `g.pipe("attn_pf", &[sp[0], sp[1], sp[2], sp[3], attn_pf_f16()])?` to `&[sp[0], sp[1], sp[2], sp[3], attn_pf_f16(), attn_pf_rt()])`.

### B3. dispatch grid.x (line 2099)
- Change `(k.n.div_ceil(21) as u32, 8, gz)` to `(k.n.div_ceil(attn_pf_rt() as usize) as u32, 8, gz)`.

## C. selftest `engine/src/selftest.rs`

### C1. pipe spec append (line 1606)
- Change `g.pipe("attn_pf", &[f.kf, f.vf, f.kbf, f.vbf, crate::engine::attn_pf_f16()])?` to append `crate::engine::attn_pf_rt()`.

### C2. dispatch grid.x (line 1612) — unchanged `(1, 8, 1)` since n=3 <= RT.

## D. LDS budget (FP16=0, RT=42)
- Ks + Vs: 2 * 16 * 36 * 16 = 18,432 B
- Ks16 + Vs16: 2 * 1 * 1 * 8 = 16 B
- Tb: 3*42 * (16+1) * 4 = 126 * 17 * 4 = 8,568 B
- seg_end: 4 B
- AKS+BKS+CVS: 3 * 2 * 128 * 4 = 3,072 B
- Total: 30,092 B = 29.39 KiB
- 2 WGs: 60,184 B <= 65,536 B. OK.
- With FP16=1: 39,292 B (1 WG/CU) — keep FP16=0.

## E. Zero-OOB proof
- qi max = (t>>2)+64*(RT/21-1) max = 63+64 = 127, but qlive filter qi < 3*RT = 126 => max qi 125.
- ri = qi/3 max = 41 (= RT-1). r = r_lo+ri < r_lo+RT = r_hi bound (live excludes equality? r < send <= r_hi, and send <= r_hi). OK.
- Tb index max = 125*16+15 = 2015 < 126*17 = 2142.
- Ks/Vs sidx unchanged; part writes unchanged.
- n.div_ceil(42) tiles cover all rows exactly once.

## F. Bit-identity / selftest parity
- Each row performs identical FP32 sequence: qv load, 8x dot, subgroupShuffleXor x2, bias, m/l update, acc update, partial write. Only outer row->workgroup mapping changes.
- Expected max|dlogit| = 0 vs RT=21.
- Selftest: pf_case with n=3, grid (1,8,1); append RT spec; expect 0 mismatches.

## G. Gates
- G0 compile glslc + spirv-val for RT=21/42 x FP16=0/1.
- G1 bit identity: cmp short.tokens + deep32768 dumps; selftest 0 FAIL; --filter kv 0; --filter vision 6/6.
- G2 ISA/LDS: shared ~30092, zero spill, no packed instr.
- G3 correctness: paired dumps, nonfinite=0, max|dlogit|=0.
- G4 speed: >=3% median 131k win, no 32k regression >2%, decode bench-depth within +2%.
- G5 default flip: attn_pf_rt() default 42 with CHERRY_ATTN_PF_RT=21 escape; rerun G1.

## Reject rules
- spill (VGPR>128 with 2 waves/SIMD), shared>32KiB, fixture band fail, or 131k gain <3% => revert to RT=21, log dead end. Do not relax KL/selftest bands.
