# M5 Kernel Optimization Plan: `cherry-inkling2-vulkan` (`gfx1030` RDNA2)

## Current Baseline (Measured with Replay On, `CHERRY_KV=k6v6`, 1 sequence, median of 32 steps)
- **depth 0**: `12.9 ms/step` (**77.6 tok/s**)
- **depth 8192**: `14.4 ms/step` (**69.5 tok/s**)
- **depth 32768**: `15.7 ms/step` (**63.7 tok/s**)
- **depth 131072**: `19.6 ms/step` (**50.9 tok/s**)
- **depth 250000**: `24.4 ms/step` (**41.0 tok/s**)
- **Un-grouped (`AUX_NO_GROUPS=1 AUX_PROF=1`) per-kernel GPU time at depth 0 (`15.48 ms` kernel sum)**:
  - `moe_gate_up`: `2.20 ms`, `moe_down`: `1.58 ms`
  - `router` (`ffn_gate_inp` F32 mat-vec + `router.comp`): `1.23 ms`
  - `ctrl` (`1.06 ms`) + `ctrl_gf` (`0.59 ms`) + `ctrl_down` (`0.58 ms`) = `2.23 ms`
  - `gate` (`1.05 ms`), `o` (`0.99 ms`), `q` (`0.96 ms`), `k` (`0.67 ms`), `head` (`0.64 ms`)
  - `mix_b` (`0.53 ms`) + `mix_a` (`0.44 ms`) = `0.97 ms` (242 dispatches, 97 barriers/token)
  - `conv`: `0.87 ms`
  - `softcap`: `0.13 ms` (reads & writes 800 KB `mbb.logits` over PCIe 3.0 x16 in `Place::Readback`)
- **At depth 250000 (`26.37 ms` kernel sum)**:
  - `attn3`: `10.08 ms/step`
  - `attn_merge`: `2.19 ms/step`

---

## Ground Rules (Bespoke-Infer & Kernel-KB)
1. **Every optimization must have an env-var toggle** (ledger rule) so it can be A/B tested and disabled if needed.
2. **Every optimization must pass G1 (`selftest`), G2 (`short` & `long` KL vs golden reference), G3 (`multi-check` & `decode-check` bit-identity), and G4 (`state-check` bit-identity)**.
3. **Every kernel attempt (adopted or rejected) must be recorded** in:
   - `bespoke-infer/cores/cherry-inkling2-vulkan/engine/LOG.md` (`L-003`, `L-004`, ...)
   - `bespoke-infer/kernel-kb/records/2026-11-25_<operator>_<attemptNN>.md` (with the exact YAML frontmatter from `bespoke-infer/kernel-kb/README.md`) and indexed in `bespoke-infer/kernel-kb/index.md`.

---

## Optimization 1: Extend `mmv6` to `F32 (FMT=0)` and `BF16 (FMT=1)` + `K=64` Fast Path (`router`, `ctrl_down`, `ctrl_gf`, `sink`, `kdyn`, `vdyn`)

### Why
- Currently `gpu::mmv6_fmt(fmt)` is `(2..=11).contains(&fmt)`, which excludes `FMT_F32 (0)` and `FMT_BF16 (1)`.
- That forces `router` (`[2304 -> 128]` F32), `ctrl_down` (`[4608 -> 64]` F32), and `ctrl_gf` (`[64 -> 2304]` F32, 192 dispatches/token) onto `mmv.comp` (1 wave of 64 threads per row, no LDS staging of `x`).
- Worse, for `ctrl_gf` (`K = 64, M = 2304`), `units = K / 8 = 8`, so `mmv.comp` launches 2,304 workgroups of 64 threads where **56 out of 64 threads per workgroup do nothing (`u >= 8`)**!

### What to Change
1. In `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/mmv6.comp`:
   - In `group_dot(uint64_t row, uint g)`, add branches for `FMT == 0u` (`F32`, 32 floats = 128 bytes = 8 `vec4`s per group) and `FMT == 1u` (`BF16`, 32 bf16s = 64 bytes = 16 `u32`s per group):
     ```glsl
     if (FMT == 0u) {           // F32: 32 floats (8 vec4) per 32-weight group
         uint64_t blk = row + uint64_t(g) * 128u;
         for (uint i = 0u; i < 8u; ++i) r += dot(V4(blk).v[i], xv(xo + i));
     } else if (FMT == 1u) {    // BF16: 32 bf16 (16 u32) per 32-weight group
         uint64_t blk = row + uint64_t(g) * 64u;
         for (uint i = 0u; i < 8u; ++i) {
             uint w0 = U32(blk).v[2u * i], w1 = U32(blk).v[2u * i + 1u];
             vec4 wv = uintBitsToFloat(uvec4(w0 << 16, w0 & 0xFFFF0000u, w1 << 16, w1 & 0xFFFF0000u));
             r += dot(wv, xv(xo + i));
         }
     } else if (FMT == 8u) { ...
     ```
   - **Fast path when `G == 2u` (`K == 64`, e.g. `ctrl_gain` and `ctrl_forget`)**:
     When `G == 2u`, there are only two 32-weight groups per row (`g = 0` and `g = 1`). With 8 lanes per row, 6 of 8 lanes would have `g >= 2` and be idle.
     Instead, when `G == 2u`, assign **2 lanes per row** (`32` rows per 64-lane wave instead of 8!):
     ```glsl
     const uint RPW = (G == 2u) ? 32u : (G == 4u) ? 16u : 8u;
     const uint LPR = 64u / RPW;   // lanes per row: 2 when G==2, 4 when G==4, 8 otherwise
     ```
     In `main()`:
     - `uint row0 = ((gl_WorkGroupID.x + gl_WorkGroupID.y * 32768u) * WAVES + wave) * RPW;`
     - `uint row = row0 + (lane / LPR), ib = lane & (LPR - 1u);`
     - Loop `for (uint g = ib; g < G; g += LPR) acc += group_dot(wr, g);`
     - Reduction:
       ```glsl
       if (LPR >= 8u) acc += subgroupShuffleXor(acc, 4u);
       if (LPR >= 4u) acc += subgroupShuffleXor(acc, 2u);
       if (LPR >= 2u) acc += subgroupShuffleXor(acc, 1u);
       ```
     - Note: for `XLDS == 2u` when `G == 2u`, `G * 8u = 16` `vec4`s (`i >> 3` is `0..1`, `XP` size `G * 17u = 34` `vec2`s), which works seamlessly without any change to `xv()`!
2. In `engine/src/gpu.rs` and `engine/src/tune.rs`:
   - In `gpu::mmv6_fmt(fmt: u32) -> bool`: allow `fmt <= 11` (unless `std::env::var("CHERRY_NO_MMV6_F32").is_ok()`, which restricts back to `(2..=11).contains(&fmt)` as the ledger toggle!).
   - Helper `pub fn mmv6_rpw(k: usize) -> usize { match k / 32 { 2 => 32, 4 => 16, _ => 8 } }`.
   - In `tune::mmv6_choice(t: &Tensor, moe: bool, c: Choice, pairs: u32)`:
     ```rust
     let wv = c - 3000;
     let rpw = gpu::mmv6_rpw(t.k());
     let wgs = t.rows().div_ceil(rpw * wv as usize) as u32;
     ```
   - In `tune::tune_one`: allow `mmv6` candidates (`3001, 3002, 3004, 3008`) whenever:
     ```rust
     let mmv6_ok = gpu::mmv6_fmt(t.fmt) && t.k() <= 8192 && (
         t.k() % 256 == 0
         || (matches!(t.fmt, 0..=2 | 10) && t.k() % 32 == 0)
         || (t.fmt == 11 && t.k() % 64 == 0)
         || (moe && t.k() % 32 == 0)
     );
     if (nb == 1 || moe) && mmv6_ok { ... }
     ```
   - Also update `selftest.rs` to test `mmv6` on `F32`/`BF16` and use `gpu::mmv6_rpw(k)`.
   - Bump `CANDIDATES_VERSION` in `tune.rs` to `13`.

---

## Optimization 2: Fuse `softcap` into `head` (`acc == 2`) + Fast Parallel `router.comp`

### 2A. Fuse `softcap` into `head` (Toggle: `CHERRY_NO_FUSED_SOFTCAP=1`)
- **Why**: `mbb.logits` is in `Place::Readback` (system RAM over PCIe 3.0 x16). Having `head` write `201,024` floats over PCIe and then launching `softcap.comp` to read `200,058` floats back over PCIe and write `200,058` floats over PCIe again wastes `0.13 ms/step` and 1.6 MB of PCIe traffic.
- **How**:
  - In `shaders/mmv.comp`, `shaders/mmv3.comp`, `shaders/mmv4.comp`, `shaders/mmv6.comp`, and `shaders/mmv7.comp`:
    When writing output `o`:
    ```glsl
    float raw = acc * escale; // (or v * escale / s)
    float o = (p.acc == 2u) ? (p.alpha * tanh_s(raw / p.alpha)) : (p.alpha * raw);
    if (p.acc == 1u) o += F32(ya).v[0];
    F32(ya).v[0] = o;
    ```
  - In `engine.rs` `record_into` (when `nout > 0`):
    If `std::env::var("CHERRY_NO_FUSED_SOFTCAP").is_err()`:
    In the `head` dispatch push constants, pass `.u(2)` for `acc` (instead of `.u(0)`) and `.f(self.hp.softcap)` for `alpha` (instead of `.f(1.0)`), and skip dispatching `softcap`!

### 2B. Parallel Top-8 Gather in `shaders/router.comp`
- **Why**: In `router.comp`, after 128 threads compute `rk` (`rank[e]`), thread 0 runs a serial 128-step loop (`for (o = 0; o < 128; ++o) if (rank[o] < k) ...`) while 127 threads sit idle.
- **How**:
  In `shaders/router.comp`:
  ```glsl
  shared uint top_id[16];
  shared float top_pr[16];
  ...
  if (rk < p.k) {
      top_id[rk] = e;
      top_pr[rk] = pv;
  }
  barrier();
  if (e < p.k) {
      float s = 0.0;
      for (uint i = 0u; i < p.k; ++i) s += top_pr[i];
      float inv = 1.0 / (s + p.eps);
      U32(p.ids).v[r * p.k + e] = top_id[e];
      F32(p.w).v[r * p.k + e] = top_pr[e] * inv * p.wscale;
  }
  ```

---

## Optimization 3: Fuse `mix_a` + `mix_b` into Single-Pass `mix_fused.comp` (Toggle: `CHERRY_NO_MIX_FUSED=1`)

### Why
- `K::mixes` runs **121 times per token** (242 dispatches, 97 full pipeline barriers, `0.97 ms/step`).
- `mix_a` reads up to 6 state vectors (`[2304]` f32) from VRAM across 9 workgroups to write partial Gram sums to `mixp`, hits a barrier, and `mix_b` reads `mixp` and re-reads all 6 state vectors (`[2304]` f32) from VRAM a **second time**!
- Since `D = 2304 = 9 * 256`, a single workgroup of `256` threads per `(row, mix_item)` (`grid = (self.n as u32, ms.len() as u32, 1)` or 1 dispatch per mix in a `group_begin`/`group_end` block) can hold all 9 slices (`v[6][9]` = 54 floats per thread) in registers!

### What to Change
1. Create `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/mix_fused.comp`:
   - `layout(local_size_x = 256) in;`
   - Same push constant struct as `mix_b` (`st[6], q, dst, tick, part, nw[3], ns, nq, D, ostride, eps`).
   - Thread `t = gl_LocalInvocationID.x`, row `r = gl_WorkGroupID.x`.
   - Load all 9 slices (`sl = 0..8`, `i = sl * 256u + t < p.D`) of `st[0..5]` into registers `float vs[9][6];` and accumulate `float a[60]` (initialized to `0.0`) across `sl = 0..8`!
     - **Important for numerical accuracy**: To match `mix_a` + `mix_b` accuracy, accumulate `a[60]` across the 9 slices per thread, then reduce each `a[k]` (`k in 0..59`) across the 256-thread workgroup into `shared float tot[60]`:
       ```glsl
       shared float red[8][60];
       shared float tot[60];
       shared float coef[4][6];
       shared float osc[4];
       ```
       For `k = 0..59`: `float s = subgroupAdd(a[k]); if (subgroupElect()) red[gl_SubgroupID][k] = s;`
       `barrier();`
       `if (t < 60u) { float s = 0.0; for (uint w = 0u; w < gl_NumSubgroups; ++w) s += red[w][t]; tot[t] = s; }`
       `barrier();`
     - Then run lines 33–54 of `mix_b.comp` (computing `coef[qi][s]` and `osc[qi]` for `t < p.nq`, followed by `barrier()`).
     - Finally, loop `for (uint sl = 0u; sl < 9u; ++sl)` (`uint i = sl * 256u + t; if (i >= p.D) break;`), using the already-loaded `vs[sl][0..5]` in registers to compute and store `dst`!
2. In `engine/src/engine.rs` `K::mixes`:
   - If `std::env::var("CHERRY_NO_MIX_FUSED").is_err()`:
     Dispatch `mix_fused` with grid `(self.n as u32, 1, 1)` for each mix in `ms` inside a single `rec.group_begin_t("mix_fused")` / `rec.group_end(self.g())` block (only **1 barrier** instead of 2, **half the dispatches**, and **half the VRAM reads**!).

---

## Optimization 4: Deep-Context Attention (`attn_merge.comp` & `attn3.comp`) (Toggle: `CHERRY_ATTN_V1=1`)

### 4A. Parallel Chunk Reduction in `shaders/attn_merge.comp`
- **Why**: At 250k depth (`chunks = 489`), `attn_merge.comp` launches only 24 workgroups of 128 threads (`d = 0..127`), and every thread loops **sequentially 489 times** to find `M`, then loops **sequentially 489 times again** evaluating `exp()` and summing `L` and `A` using `GF32` (`coherent` `glc` cache-bypassing loads). That takes **`2.22 ms/step`** at 250k!
- **How**:
  In `shaders/attn_merge.comp`:
  - Keep `layout(local_size_x = 128) in;` (128 threads, `t = gl_LocalInvocationID.x`, which is also `d = t`).
  - Add shared memory for the chunk scalars (`chunks <= 1024`):
    ```glsl
    shared float cm[1024];
    shared float ce[1024];
    ```
  - **Step 1 (Parallel load of chunk maxes & workgroup max `M`)**:
    Instead of all 128 threads reading all `chunks` maxes:
    ```glsl
    float mloc = 0.0; // sink logit = 0.0
    for (uint c = t; c < chunks; c += 128u) {
        float mc = F32(p.part).v[(b + c) * 392u + j];
        cm[c] = mc;
        mloc = max(mloc, mc);
    }
    float M = wg_max(mloc);
    ```
    (Only `4` loads per thread at 250k instead of `489`!)
  - **Step 2 (Parallel `exp(cm[c] - M)` & workgroup sum `L`)**:
    ```glsl
    float lloc = 0.0;
    for (uint c = t; c < chunks; c += 128u) {
        float e = exp(cm[c] - M);
        ce[c] = e;
        lloc += F32(p.part).v[(b + c) * 392u + 3u + j] * e;
    }
    float L = exp(-M) + wg_sum(lloc);
    barrier();
    ```
    (Only `4` `exp()` calls per thread at 250k instead of `489 * 128 = 62,592` redundant `exp()` evaluations per head!)
  - **Step 3 (Coalesced accumulation of `A` using precomputed `ce[c]` from shared memory and cached `F32` loads)**:
    ```glsl
    float A = 0.0;
    uint64_t base_d = b * 392u + 8u + j * 128u + d;
    for (uint c = 0u; c < chunks; ++c) {
        A += F32(p.part).v[base_d + c * 392u] * ce[c];
    }
    ```
    (Reads `ce[c]` from LDS broadcast and uses cached `F32` instead of `GF32` `glc`, since a full pipeline barrier already separates `attn3` and `attn_merge`!).

### 4B. Optimize `shaders/attn3.comp` (Page-Level Addressing & Coalesced V Accumulation)
- **Why**: At 250k depth, `attn3.comp` takes `9.55 ms/step`:
  1. It allocates `shared uint64_t VA[512]; shared uint VC[512];` (`6 KiB` of LDS per workgroup, capping occupancy) and computes `cache_loc` (page-table walk) per key even though full-attention chunks are 256-token page-aligned (`u = 0` is 1 page, `u = 1` is 1 page!).
  2. In Phase 3 (`V` accumulation), `d = t & 127u, half_ = t >> 7` has `128` threads reading the same key's `V` row at once, where 8 adjacent threads (`d >> 3` identical) issue **8x redundant `U32` (`lo4`) and `U16` (`hi`) loads to the exact same address** and only process 2 keys in parallel across the 256-thread workgroup (`256` loop iterations per thread)!
- **How**:
  In `shaders/attn3.comp` (or `attn3_fast.comp` selected when `CHERRY_ATTN_V1` is not set):
  1. Replace `shared uint64_t VA[KMAX]; shared uint VC[KMAX];` (`6 KiB` LDS) with page-aligned lookup or compact V plane resolution:
     Wait: when `k0 + 256u * u + 256u <= base && p.kind == 0u` (which is true for all cached full-attention pages!), all 256 keys of iteration `u` live in the **single page** `uint page = U32(pt).v[(k0 >> 8) + u];` with `idx = t`!
     Even better: if we store `shared uint64_t VPL[KMAX / 256u];` (just `2` `uint64_t`s = 16 bytes for `KMAX = 512`!) for the cached full-attention fast path (`bool all_paged = (p.kind == 0u && k1 <= base && (k0 & 255u) == 0u);`), then for any key `j in 0..nk-1`:
     - `uint64_t vpl = VPL[j >> 8]; uint idx = j & 255u;`
     - `uint64_t vd = kv_data(vpl, 256u, 1u, g, idx);`
     - `uint64_t vs = kv_scale(vpl, 256u, 1u, g, idx);`
     And only when `!all_paged` (sliding window or the tail chunk straddling `base`), compute `vpl, cap, idx` via `cache_loc` / `batch_plane`!
     That eliminates `shared uint64_t VA[KMAX]` and `shared uint VC[KMAX]` (**saving 6,144 bytes of LDS per workgroup**)!
  2. In Phase 3 of `attn3.comp`, process **8 dimensions per thread (`l = t & 15u`, dims `8*l .. 8*l+7`) and 16 keys in parallel across the 256-thread workgroup (`grp = t >> 4` in `0..15`)**:
     - Thread `(grp, l)` (`grp = t >> 4` in `0..15`, `l = t & 15u` in `0..15`) owns dims `8*l .. 8*l+7` (`8` floats per head × `3` heads = `24` float accumulators `vec4 a0_lo, a0_hi, a1_lo, a1_hi, a2_lo, a2_hi`).
     - Loop `for (uint j = grp; j < nk; j += 16u)` (only **32 iterations** for 512 keys instead of 256 iterations!):
       - Resolve `(vpl, cap, idx)` for key `k0 + j` (using `VPL[j >> 8]` and `j & 255u` when `all_paged`).
       - Load `float vf[8]` via `kv_load8(1u, kv_data(vpl, cap, 1u, g, idx), l, vf)` (1 dword `lo` + 1 u16 `hi` per thread — **zero redundant loads across threads!**) and `float vs = f16_at(kv_scale(vpl, cap, 1u, g, idx) + (l >> 2) * 2u);`.
       - Load `float s0 = S[0][j] * vs, s1 = S[1][j] * vs, s2 = S[2][j] * vs;` from LDS and accumulate `a[0..2][0..7] += s_h * vf[0..7]`!
     - After the loop (only 32 iterations!), reduce `a[0..2][0..7]` across the 16 groups (`grp = 0..15`, which all share the same `l = t & 15u`):
       - Within each 32-lane wave (or 64-lane wave), first reduce across `subgroupShuffleXor(..., 16u)` (and `32u` if `gl_SubgroupSize == 64u`)!
       - Store each remaining group's partial (`16 / (gl_SubgroupSize / 16)` groups = at most 8 groups) into `shared vec4 red_v[8][16][2]` (reusing `S[3][KMAX]` memory after a `barrier()`!) and sum on `grp == 0` (`t < 16u`) to write `dst.v[8u + h * 128u + l * 8u + e]`!

---

## Step-by-Step Verification & Reporting Procedure
1. Implement Optimizations 1, 2, 3, and 4 cleanly in `bespoke-infer/cores/cherry-inkling2-vulkan/`.
2. Remove stale `~/.cache/cherry-inkling2/tune-03-00.0.json` (or let `CANDIDATES_VERSION = 13` re-tune) and run:
   - `cargo build --release -p cherry-inkling2-vulkan`
   - `selftest` (must pass 100% of kernel checks including the new `F32`/`BF16`/`K=64` `mmv6` cases!)
   - `forward` on `short.tokens` and `long.tokens` (both `k8v8` and `CHERRY_KV=k6v6`) scored with `cmp_logits.py` against `short.ref.f32` and `long.ref.f32` (must pass G2 gate!)
   - `state-check`, `multi-check`, `decode-check` (must pass G3 & G4 bit-identity!)
3. Run A/B benchmarks with `CHERRY_KV=k6v6` `bench-depth --depths 0,8192,32768,131072,250000 --seqs 1 --steps 32` (both with replay ON for true tok/s and with `AUX_PROF=1` / `AUX_NO_GROUPS=1 AUX_PROF=1` for per-kernel times), comparing each toggle (`CHERRY_NO_MMV6_F32=1`, `CHERRY_NO_FUSED_SOFTCAP=1`, `CHERRY_NO_MIX_FUSED=1`, `CHERRY_ATTN_V1=1`) against all optimizations enabled.
4. Append the measured results to `bespoke-infer/cores/cherry-inkling2-vulkan/engine/LOG.md` (`L-003` ..), write the structured records in `bespoke-infer/kernel-kb/records/2026-11-25_*.md` + update `bespoke-infer/kernel-kb/index.md` and `SPEC.md`.
5. Run `bespoke-infer/cores/cherry-inkling2-vulkan/deploy/install.sh` so `/mnt/dura/inkling/bin/cherry-inkling2-vulkan` has the new optimized binary.
