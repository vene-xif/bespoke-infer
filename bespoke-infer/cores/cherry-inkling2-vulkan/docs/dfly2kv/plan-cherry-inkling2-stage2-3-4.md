# Implementation Plan: Stages 2, 3 & 4 (`cherry-inkling2-vulkan` GEMV Roofline, Loop-Control Fusion & Decode Overhead)

## Current State After Stage 1 (`L-003`)
- **Decode (`CHERRY_KV=k6v6`, 1 seq, replay ON, median of 64)**:
  - depth 0: **`12.3 ms/step` (`81.1 tok/s`)** (down from `12.9 ms`)
  - depth 8k: **`13.5 ms/step` (`74.2 tok/s`)** (down from `14.4 ms`)
  - depth 32k: **`14.3 ms/step` (`69.7 tok/s`)** (down from `15.7 ms`)
  - depth 131k: **`17.7 ms/step` (`56.4 tok/s`)** (down from `19.6 ms`)
  - depth 250k: **`21.9 ms/step` (`45.7 tok/s`)** (down from `24.4 ms`)
- **Un-grouped (`AUX_NO_GROUPS=1 AUX_PROF=1`) profile after Stage 1 reveal 4 concrete high-value targets**:
  1. **`k` projection (`[2304 -> 1024]`, 48 slots) takes `0.66 ms/step` while `v` projection (`[2304 -> 1024]`, 48 slots, exact same shape!) takes `0.15 ms/step` (`4.4x` faster!)**:
     - Why? Look at `~/.cache/cherry-inkling2/tune-03-00.0.json`:
       `"v13-f2-k2304-m1024-rb2448-dense-nb1": 104` (`mmv4 R4`), `"v13-f5-k2304-m1024-rb1890-dense-nb1": 0` (`mmv`), and `"v13-f2-k2304-m384-rb2448-dense-nb1": 104` (`rel` projection)!
       Because `tune_one` runs 8 back-to-back iterations on the same 1–2.5 MB tensor, repeats 1..7 hit 100% in RDNA2's **128 MB Infinity Cache**, which tricks `tune_one` into picking `mmv4 R4` (`104`) or `mmv` (`0`) instead of `mmv6` (`3002`/`3004`)! During real decode (3.04 GB/token streaming), the 128 MB Infinity Cache is evicted every 2 slots, so `mmv4 R4` crawls at ~177 GB/s on `k` while `mmv6` runs at ~480 GB/s on `v`!
  2. **`moe_down` (`[1152 -> 2304]`, `IQ4_NL` / `NVFP4`, `1.59 ms/step`) has 50% wave lane divergence on the last superblock**:
     - For `moe_down`, `K = 1152`, so `G = K / 32 = 36` groups of 32 weights.
     - In `mmv6.comp`, `RPW` is currently `(G == 2u) ? 32u : (G == 4u) ? 16u : 8u;`. So for `G = 36`, `RPW = 8` (`LPR = 8` lanes per row).
     - Because `36 % 8 == 4` (not divisible by 8!), lanes `ib = 0..3` run **5 iterations** (`g = 0, 8, 16, 24, 32`) while lanes `ib = 4..7` run **4 iterations** and sit **completely idle on the 5th iteration**!
     - Since `36 % 4 == 0`, using `RPW = 16u` (`LPR = 4u`, 4 lanes per row, 16 rows per wave) whenever `(G % 8u != 0u && G % 4u == 0u)` gives all 4 lanes an exact 9 iterations with **zero SIMT divergence** and doubles rows per wave!
  3. **Loop Controls (`ctrl` `1.07 ms` + `ctrl_gf` `0.63 ms` + `ctrl_down` `0.62 ms` = `2.32 ms/step`, 480 dispatches/token)**:
     - `ctrl.comp` mode 0 (96 dispatches/token, `~0.53 ms/step`) norms both `cur` and `msg` in 1 single workgroup per row with 2 sequential `wg_sum` calls (4 workgroup barriers!). Splitting mode 0 across `grid = (k.n, 2, 1)` (`gl_WorkGroupID.y == 0` norms `cur -> g[0..D-1]`, `y == 1` norms `msg -> g[D..2D-1]`) halves register pressure, uses 1 `wg_sum` instead of 2 sequential ones, and doubles workgroup parallelism.
     - `ctrl_gain` (`[64 -> 2304]` F32) and `ctrl_forget` (`[64 -> 2304]` F32) (192 dispatches/token, `0.63 ms/step`) both read the **exact same 64-float vector `cgate`**, write `cgain` and `cforget` to VRAM, hit a barrier, and then `ctrl.comp` mode 1 (`0.54 ms/step`, 96 dispatches of **1 single workgroup** on an 80-CU GPU!) reads `cgain`, `cforget`, `cur`, `msg` back from VRAM to compute `(cur - tanh(forget)*cur) + tanh(gain)*msg` and RMSNorm it!
     - Fusing `ctrl_gain` + `ctrl_forget` + the `(cur - tanh(forget)*cur) + tanh(gain)*msg` epilogue into a single 72-workgroup kernel **`ctrl_post.comp`** (32 rows/wave, 2 lanes/row, staging `cgate[0..63]` in LDS once, dotting both `W_gain` and `W_forget` in registers, applying the `tanh` gate on `ib == 0`, followed by `rmsnorm.comp` when `norm.is_some()`) eliminates **96 dispatches/token**, eliminates `cgain`/`cforget` VRAM traffic, and parallelizes the 2,304 `tanh` pairs across 72 workgroups instead of 1 workgroup!
  4. **`attn3.comp` Small-`nk` Regression at Depth 0 (`0.39 ms` → `0.46 ms`)**:
     - At depth 0 (and on SWA slots when `nk <= 64`), a chunk has at most 64 keys, so Phase 3's new 16-group shared-memory reduction adds ~0.07 ms/step compared to `attn3_v0`'s 2-group (`half_ = t >> 7, d = t & 127`) reduction.
     - Adding an `if (nk <= 64u)` branch in Phase 3 of `attn3.comp` to use the 2-group reduction for `nk <= 64u` and the 16-group coalesced `kv_load8` reduction for `nk > 64u` gets the best of both worlds (`0.39 ms` at depth 0 AND `9.04 ms` at 250k)!

---

## Step-by-Step Implementation Plan

### Step 1: Stage 2A — `mmv6` 4-Lane Row Alignment for `G % 8 != 0` (`moe_down` `K = 1152, G = 36`) & `TLDS` / `UNR` Candidates
1. In `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/mmv6.comp`:
   - Change `RPW` to:
     ```glsl
     const uint RPW = (G == 2u) ? 32u : ((G & 7u) != 0u && (G & 3u) == 0u) ? 16u : 8u;
     const uint LPR = 64u / RPW;
     ```
     (When `K = 1152`, `G = 36`: `36 & 7 == 4 != 0` and `36 & 3 == 0`, so `RPW = 16u` and `LPR = 4u`!).
2. In `engine/src/gpu.rs`:
   - Update `pub fn mmv6_rpw(k: usize) -> usize`:
     ```rust
     pub fn mmv6_rpw(k: usize) -> usize {
         let g = k / 32;
         if g == 2 {
             32
         } else if g % 8 != 0 && g % 4 == 0 && std::env::var("CHERRY_NO_MMV6_G36").is_err() {
             16
         } else {
             8
         }
     }
     ```
   - Notice: if `CHERRY_NO_MMV6_G36=1` is set, we need the shader specialization constant to match `mmv6_rpw(k)`. To make the toggle clean without recompiling shaders, pass `RPW` (or let `mmv6_rpw` always return `16` for `g % 8 != 0 && g % 4 == 0` after A/B testing it in `bench-mmv` and `bench-depth`).
3. **Fix Cold-Cache Autotuning in `engine/src/tune.rs` (Toggle: `CHERRY_TUNE_WARM=1`)**:
   - Why did `k` (`Q8_0` `2304->1024`, 2.4 MB) and `rel` (`2304->384`, 0.7 MB) pick `mmv4 R4` (`104`) or `mmv` (`0`) instead of `mmv6` (`3002`/`3004`), costing **`0.50+ ms/step`** in real decode?
   - Because in `tune_one`, `mmv3` and `mmv4` stage whole weight rows in LDS, which only wins when the weight tensor is already sitting in the 128 MB Infinity Cache across the 8 back-to-back benchmark dispatches, and loses badly in real 3 GB/token decode!
   - Furthermore, for `Q6_K` (`fmt == 5`), look at why `v13-f5-k2304-m1024-rb1890-dense-nb1` (`k` projection on `Q6_K` layers!) and `v13-f5-k2304-m384-rb1890-dense-nb1` (`rel` projection on `Q6_K` layers!) picked `0` (`mmv`) in `tune-03-00.0.json`:
     Because `mmv6` WAS FASTER than `mmv` on `Q6_K` (`m = 3072` picked `3002`, `m = 2304` picked `3004`), why did `m = 1024` and `m = 384` pick `0` (`mmv`)?
     Because in `tune_one` (lines 147–199 of `tune.rs`), `c = 0` (`mmv`) runs FIRST (warming the tensor into the 128 MB Infinity Cache on its 1st of 8 dispatches), and for `m = 384` (`384 / (8 * wv)` workgroups), with `wv = 4` or `8`, `384 / 32 = 12` workgroups is too few workgroups to fill 80 CUs, while `wv = 1` (`3001`, `384 / 8 = 48` workgroups) or `wv = 2` (`3002`, `1024 / 16 = 64` workgroups) is much better!
   - In `tune_one`:
     - When `gpu::mmv6_fmt(t.fmt)` and `mmv6_ok` holds for a quantized tensor (`t.fmt >= 2`) and `std::env::var("CHERRY_TUNE_WARM").is_err()`:
       Do NOT include `mmv3` (`1..=16`) or `mmv4` (`100 + r`) candidates (which stage whole rows in LDS and lose in cold-DRAM streaming on RDNA2, as documented in `hardware/gfx1030/membw_and_matvec_baseline.md`), and for `m >= 1024` with `t.fmt >= 2` prefer `mmv6` (`3001..3008`)!
     - Also test `TLDS = 0` vs `TLDS = 1` in `mmv6` (by allowing `3000 + wv` with `TLDS = 1` and `3100 + wv` with `TLDS = 0`, where `mmv6_choice` sets `spec[3] = 0` when `c >= 3100`!).
     - Bump `CANDIDATES_VERSION` to `14`.

### Step 2: Stage 3A — Loop Control Fusion (`ctrl.comp` Parallel Mode 0 + `ctrl_post.comp` Fused Gain/Forget/Tanh)
1. **Parallelize `shaders/ctrl.comp` Mode 0**:
   - In `shaders/ctrl.comp`, when `p.mode == 0u`:
     Support `gl_WorkGroupID.y` (`0` = norm `cur` into `g[0..D-1]`, `1` = norm `msg` into `g[D..2D-1]`) when dispatched with `grid.y == 2`!
     ```glsl
     if (p.mode == 0u && gl_NumWorkGroups.y == 2u) {
         uint half_ = gl_WorkGroupID.y;
         F32 src = F32((half_ == 0u ? p.cur : p.msg) + uint64_t(r) * (half_ == 0u ? p.ldc : p.ldm) * 4u);
         float x[12];
         float a = 0.0;
         for (uint j = 0u; j < 12u; ++j) {
             uint i = t + 256u * j;
             x[j] = i < p.D ? src.v[i] : 0.0;
             a += x[j] * x[j];
         }
         a = wg_sum(a);
         float sa = 1.0 / sqrt(a / float(p.D) + 1e-6);
         F32 g = F32(p.g + (uint64_t(r) * 2u + half_) * p.D * 4u);
         for (uint j = 0u; j < 12u; ++j) {
             uint i = t + 256u * j;
             if (i < p.D) g.v[i] = x[j] * sa;
         }
         return;
     }
     ```
     And in `engine.rs` `control_stages`, dispatch `ctrl` mode 0 with `(k.n as u32, 2, 1)`! (Bit-identical math, half the registers per workgroup, 1 `wg_sum` barrier instead of 2 sequential `wg_sum` barriers, 2x workgroups!).
2. **Create `shaders/ctrl_post.comp` (Toggle: `CHERRY_NO_CTRL_POST=1`)**:
   - Fuses `loop_*_ctrl_gain.weight` (`[64 -> 2304]` F32) + `loop_*_ctrl_forget.weight` (`[64 -> 2304]` F32) + `(cur - tanh_s(forget)*cur) + tanh_s(gain)*msg` into ONE kernel!
   - `layout(local_size_x = 128) in;` (2 waves of 64 threads = 64 output rows per workgroup, `2` lanes per row: `row = gl_WorkGroupID.x * 64u + (t >> 1), ib = t & 1u`; grid `(D.div_ceil(64) as u32, k.n as u32, 1)` = `(36, k.n, 1)` workgroups!).
   - Push constants:
     ```glsl
     layout(push_constant, scalar) uniform P {
         uint64_t w_gain, w_forget, cgate, cur, msg, out_, tick;
         uint D, ldc, ldm;
     } p;
     ```
   - Shared memory: `shared vec4 XS[16];` (the 64 floats of `cgate` for batch row `r = gl_WorkGroupID.y`).
   - Load `XS`:
     ```glsl
     uint r = gl_WorkGroupID.y;
     if (r >= tick_n(p.tick)) return;
     uint t = gl_LocalInvocationID.x;
     if (t < 16u) XS[t] = V4(p.cgate + uint64_t(r) * 64u * 4u).v[t];
     barrier();
     uint row = gl_WorkGroupID.x * 64u + (t >> 1), ib = t & 1u;
     float ga = 0.0, fo = 0.0;
     if (row < p.D) {
         V4 wg = V4(p.w_gain + (uint64_t(row) * 64u + ib * 32u) * 4u);
         V4 wf = V4(p.w_forget + (uint64_t(row) * 64u + ib * 32u) * 4u);
         uint xo = ib * 8u;
         for (uint i = 0u; i < 8u; ++i) {
             vec4 xv = XS[xo + i];
             ga += dot(wg.v[i], xv);
             fo += dot(wf.v[i], xv);
         }
     }
     ga += subgroupShuffleXor(ga, 1u);
     fo += subgroupShuffleXor(fo, 1u);
     if (ib == 0u && row < p.D) {
         float x = F32(p.cur + uint64_t(r) * p.ldc * 4u).v[row];
         float m = F32(p.msg + uint64_t(r) * p.ldm * 4u).v[row];
         float y = (x - tanh_s(fo) * x) + tanh_s(ga) * m;
         F32(p.out_ + uint64_t(r) * p.ldc * 4u).v[row] = y;
     }
     ```
   - In `engine.rs` `control_stages`:
     When `!k.pf() && !self.emu && std::env::var("CHERRY_NO_CTRL_POST").is_err()`:
     - Instead of dispatching `ctrl_gain` + `ctrl_forget` (2× `mmv_l`) and then `ctrl` mode 1:
       1. Inside `rec.group_begin_t("ctrl_post")` / `rec.group_end(g)`:
          For each `(i, &(_, cur, msg, norm))` in `cs.iter().enumerate()`:
          Let `c = set(i);` and `let dst = norm.map_or(cur, |(out, _)| out);` (note: writing to `out` when `norm.is_some()` doesn't touch `cur`!).
          Dispatch `ctrl_post` with `(w_gain, w_forget, c.cgate.addr, cur, msg, dst, k.tick, D, D, D)` and grid `(D.div_ceil(64) as u32, k.n as u32, 1)`!
       2. If any item in `cs` has `norm.is_some()`:
          Inside `rec.group_begin_t("ctrl_norm")` / `rec.group_end(g)`:
          For each `&(_, _, _, Some((out, w)))` in `cs`:
          Dispatch `rmsnorm` in-place on `out` with weight `w` (`let push = Push::new().p(out).p(out).p(w).p(k.tick).u(0).u(D as u32).u(D as u32).u(D as u32).f(self.hp.eps); rec.dispatch(g, &prms, &push, (k.n as u32, 1, 1));`)!
     - Check how clean that is:
       - Replaces 192 `ctrl_gf` dispatches + 96 slow 1-workgroup `ctrl` mode 1 dispatches with 96 fast 36-workgroup `ctrl_post` dispatches + 96 `0.5 µs` `rmsnorm` dispatches!

### Step 3: Stage 3B — `attn3.comp` Hybrid Phase 3 (`nk <= 64` 2-group vs `nk > 64` 16-group)
- In `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/attn3.comp`:
  In Phase 3 (`V` accumulation):
  - When `nk <= 64u`, run the 2-group (`uint d = t & 127u, half_ = t >> 7;`) loop (which has minimal final-reduction overhead for short contexts and SWA chunks with `<= 64` keys, restoring the `0.39 ms/step` depth-0 speed!).
  - When `nk > 64u`, run the 16-group (`uint l = t & 15u, grp = t >> 4;`) coalesced `kv_load8` loop (keeping the `9.04 ms/step` 250k speed!).

### Step 4: Stage 4 — Zero-Clone Serve Sampling & Pre-Allocated Host Logit Buffer
- In `bespoke-infer/cores/cherry-inkling2-vulkan/src/serve.rs` line 271:
  Change `let logits = match e.run_many(&batches) ...` to `let mut logits = ...` and `let mut lg = std::mem::take(&mut logits[m][k]);` instead of `logits[m][k].clone()` (eliminates an 800 KB allocation + memcpy per token in `serve`).

---

## Verification, Benchmarking & Recording
1. Build release binary (`cargo build --release -p cherry-inkling2-vulkan`).
2. Run G1 (`selftest`), G2 (`short` & `long` at `k8v8` and `k6v6` via `cmp_logits.py`), G3 (`multi-check`, `decode-check`), and G4 (`state-check`).
3. Run paired interleaved A/B `bench-depth --depths 0,8192,32768,131072,250000 --seqs 1 --steps 64` with `CHERRY_KV=k6v6` (and `AUX_NO_GROUPS=1 AUX_PROF=1` at depth 0 and 250k) testing each toggle (`CHERRY_NO_MMV6_G36=1`, `CHERRY_TUNE_WARM=1`, `CHERRY_NO_CTRL_POST=1`, `CHERRY_ATTN_V1=1`).
4. Keep every optimization that wins or is neutral-clean; delete any that loses.
5. Record `L-004` in `bespoke-infer/cores/cherry-inkling2-vulkan/engine/LOG.md`, add records in `bespoke-infer/kernel-kb/records/2026-11-25_*.md` + `index.md`, update `SPEC.md`, and run `deploy/install.sh`.
