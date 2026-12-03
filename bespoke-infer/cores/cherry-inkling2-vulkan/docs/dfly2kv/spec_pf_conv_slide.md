# Spec: Prefill Sliding-Window Multi-Row `conv.comp` (`CHERRY_PF_CONV_SLIDE=1`)

## Problem
In `engine/shaders/conv.comp` (`mode == 0u`), each workgroup processes **1 token** (`r = gl_WorkGroupID.y`) and calls `xin(r - k, c)` for `k = 0..3`:
- For the MoE combine conv (`(p.flags & 2u) != 0u`), `xin()` sums `p.k = 8` expert rows from `p.dn` (`151 MB`/visit). Calling `xin()` 4× per token reads **~58 GB** of `b.dn` per 4,096-tok prefill!
- For all other convs, it reads `x` and `w[c][0..3]` 4× redundantly.
- Total `conv` time in `AUX_PROF`: **`57.25 ms`** (384 calls).

## Solution (100% Bitwise Identical, 0 Extra VRAM, Prefill-Only)
Add specialization constant `SLIDE` (`constant_id = 1`, default `0u`; when `SLIDE > 0u`, e.g. `SLIDE = 16u` or `32u`, each workgroup processes a contiguous tile of `SLIDE` tokens `r_base = gl_WorkGroupID.y * SLIDE .. min(n, r_base + SLIDE)`):
1. Load `w[c][0..3]` **once** into 4 registers (`w0, w1, w2, w3`).
2. For the first token `r = r_base` in the tile:
   - Read `seq = row_seq(p.tick, r)`, `r0 = row_r0(p.tick, r)`.
   - Compute `i = int(r - r0)`.
   - Initialize the 3-element sliding window `xs[1], xs[2], xs[3]` (representing `x[t-1], x[t-2], x[t-3]`) from `xin` / `past` (exact same logic as `conv_out`).
3. Loop `s = 0 .. SLIDE - 1`:
   - `uint r = r_base + s; if (r >= n) break;`
   - Check sequence boundary: `uint seq_cur = row_seq(p.tick, r), r0_cur = row_r0(p.tick, r);`
   - If `s > 0u && (seq_cur != seq || r0_cur != r0)`: reset `seq = seq_cur; r0 = r0_cur;` and re-initialize `xs[1..3]` for the new sequence run (handles arbitrary multi-sequence prefill batches bit-identically!).
   - Load ONLY `xs[0] = xin(r, c);` (1 call instead of 4!).
   - Compute `o = xs[3]*w0 + xs[2]*w1 + xs[1]*w2 + xs[0]*w3;` (exact same FMA order `j = 0..3` as `conv_out`!).
   - If `p.hd != 0u`: accumulate `for (lag = 0..3) o += xs[lag] * ldf(p.dyn, ...)` (exact same order!).
   - `res = (xs[0] + o) * p.norm; if ((p.flags & 1u) != 0u) res = ldf(p.y, yi) + res; stf(p.y, yi, res);`
   - Shift window: `xs[3] = xs[2]; xs[2] = xs[1]; xs[1] = xs[0];`

## Dispatch (`engine/src/engine.rs`)
- Gate: `pf_conv_slide()` (`CHERRY_PF_CONV_SLIDE`, default `false` until ABBA-gated, replay bit `22`), active ONLY on `mode == 0 && k.pf() && k.spec != 2 && !self.emu && k.n >= 64`.
- Pipeline: `g.pipe("conv", &[0u32, 32u32])` (`RUNGRID = 0, SLIDE = 32`).
- Grid: `(ch.div_ceil(256) as u32, k.n.div_ceil(32) as u32, 1)`.
  - At `ch = 2304, n = 2048`: `(9, 64, 1)` = **576 WGs** (7.2 WGs/CU across all 80 CUs — full saturation, 32× fewer WG launches, **3.64× fewer `xin()` reads**!).

## Expected Impact
- **Bitwise identical (`KL 0.000000`, identical sha256)** — exact same `xin()` sum order and exact same `j = 0..3` / `lag = 0..3` FMA order!
- **Speedup**: `conv 57.25 ms → ~18–24 ms` (**`-33 to -40 ms`** wall!).
- **Decode**: 0% touched (`mode == 2` and `k.n <= 16` untouched).
