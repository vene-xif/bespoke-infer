# Spec: Zero-Roundtrip Prefill Loop Controls (`CHERRY_PF_CTRL_FUSE_IO=1`)

## Goal
Eliminate **58.0 GB** of unnecessary VRAM round-trips per 4,096-token (`--chunk 2048`) prefill across the loop-control path (`ctrl` + `ctrl_down` + `ctrl_gf`), targeting **-60 to -95 ms** wall time with **zero quality loss** (exact F32 math, `KL ~ 0.000000`, `0/128` `spec-check`, zero decode change).

## Two Independent Fusions (Gated by `CHERRY_PF_CTRL_FUSE_IO`, replay bit `15`, default `false` until ABBA-gated)

### Fusion A: `gemm2_gf_post.comp` (Eliminates `cgain` + `cforget` = 29.0 GB VRAM round-trip)
Currently on prefill (`engine/src/engine.rs:5488-5528`):
1. `gemm2_gf.comp` computes `cgain[tok][m]` (half 0) and `cforget[tok][m]` (half 1) in separate workgroups, writing `2 * n * D * 4` B (`37.7 MB` per call × 384 calls = `14.5 GB`) to VRAM.
2. `ctrl.comp` mode 1 reads `cur`, `msg`, `cgain`, `cforget` (`14.5 GB` read back), computes `yv = (x - tanh_s(f) * x) + tanh_s(g) * xm`, and either writes `cur` (when `eps == 0`) or RMS-norms into `out_`.

**Replacement (`gemm2_gf_post.comp`)**:
- Tile: `local_size_x = 256`, `TX = 16`, `TY = 16`, `RM = 4` (`TM = 64` rows), `RN = 8` (`TN = 128` tokens), `TK = 16` (`K = 64`, 4 loop steps).
- Each thread holds BOTH `acc_g[4][8]` (32 floats) AND `acc_f[4][8]` (32 floats) = 64 accumulators (same VGPR footprint as `gemm2_gf`'s `acc[8][8]`).
- Shared memory: `Wt_g[16][16]` (`4 KiB`), `Wt_f[16][16]` (`4 KiB`), `Xt[16][32]` (`8 KiB`) = **`16 KiB` total** (fits 4 WGs/CU in LDS!).
- `Xt` (`cgate[128, 16]`) is loaded **once** per WG instead of twice.
- Epilogue: for each `(i, j)` in `RM x RN`, compute `(m, tok)`; if `m < p.M && tok < n_tok`:
  ```glsl
  uint64_t off_c = uint64_t(off + tok) * uint64_t(p.ldc) + m;
  uint64_t off_m = uint64_t(off + tok) * uint64_t(p.ldm) + m;
  float x  = F32(p.cur + off_c * 4u).v[0];
  float xm = F32(p.msg + off_m * 4u).v[0];
  float yv = (x - tanh_s(acc_f[i][j]) * x) + tanh_s(acc_g[i][j]) * xm;
  F32(p.dst + off_c * 4u).v[0] = yv;
  ```
- Grid: `(D / 64, ceil(n / 128), 1)` = `(36, 16, 1)` = 576 WGs (exact `D = 2304 = 36 * 64`).
- Push layout (112 B, fits <= 128 B):
  - `u64`: `wg, wf, x (cgate), cur, msg, dst, tick` (56 B)
  - `u32`: `row_bytes, K, M, n, ldx, ldc, ldm, pad` (32 B) → total `88 B`!
- In `engine.rs` (`pf_ctrl && pf_ctrl_fuse_io()`):
  - For each `(i, &(j, cur, msg, norm))` in `cs`:
    - `dst = norm.map_or(cur, |(out, _)| out)`.
    - Dispatch `gemm2_gf_post` (tag `"ctrl_gf_post"`).
  - If any `norm.is_some()`:
    - Collect `norms: Vec<(u64, u64, u64)> = cs.iter().filter_map(|c| c.3.map(|(out, w)| (out, out, w))).collect();`
    - Dispatch existing `k.rmsnorm_n(rec, &norms, D, if norms.len() == 3 { xq } else { None })` (exact same pattern as `ctrl_post` at `engine.rs:5464-5480`!) and return `Ok(emitted_xq)`!
  - Note: when `norm.is_none()`, `dst == cur` (safe because `gemm2_gf_post` reads `cur[tok][m]` and writes `cur[tok][m]` in the same thread — zero cross-thread aliasing!).

### Fusion B: `ctrl_inv_rms` + `gemm2_ctrl_down.comp` (Eliminates `c.cg` = 29.0 GB VRAM round-trip)
Currently on prefill (`engine/src/engine.rs:5316-5421`):
1. `ctrl.comp` mode 0/2 computes `sa_cur = rsqrt(mean(cur^2) + 1e-6)` and `sa_msg = rsqrt(mean(msg^2) + 1e-6)` and writes `c.cg[tok][0..D] = cur * sa_cur` and `c.cg[tok][D..2D] = msg * sa_msg` (`14.5 GB` written to VRAM).
2. `ctrl_down` (`gemm2`) reads `c.cg` (`14.5 GB` read back) and computes `cgate[tok][64] = W_down[64, 4608] * c.cg[tok, 4608]`.

**Replacement**:
1. Add `mode == 3u` (single) and `mode == 4u` (batched 3-control) to `ctrl.comp`: computes the exact same `sa = 1.0 / sqrt(wg_sum(a) / float(p.D) + 1e-6)` and writes ONLY **1 float** `inv_rms[r * 2 + half_]` into the first `n * 2 * 4` bytes of `c.cg` (reuses `c.cg` buffer — 0 extra VRAM, `16 KiB` written instead of `37.7 MiB`!).
2. New shader `gemm2_ctrl_down.comp`: identical to `gemm2.comp` F32 (`M = 64`, `K = 2*D = 4608`, `RM = 4`, `RN = 8`, `TX = 16`, `TY = 16`, `TM = 64`, `TN = 128`, `TK = 16`), EXCEPT when loading `Xt[TK][TN/4]`:
   - `inv_rms` for the 128 tokens in the tile (`sa_cur[128]` and `sa_msg[128]`, `1 KiB` total in LDS) are loaded ONCE before the K-loop.
   - For `k0 < p.D`: read `cur[tok][k0..k0+16]` and multiply by `sa_cur[tok]`.
   - For `k0 >= p.D`: read `msg[tok][(k0 - p.D)..(k0 - p.D) + 16]` and multiply by `sa_msg[tok]`.
   - Since `D = 2304` is an exact multiple of `TK = 16` (`2304 / 16 = 144`), the `k0 < D` branch is **100% WG-uniform** (zero divergence!).
   - Push layout: `u64`: `w, cur, msg, inv_rms, y (cgate), tick` (48 B) + `u32`: `row_bytes, D, M, n, ldc, ldm, ldy, pad` (32 B) = `80 B`.
   - Grid: `(1, ceil(n / 128), 1)` — or better, **split-K (`KS = 8`)**? Wait: `1 × 16 = 16` WGs is only 16 WGs on an 80-CU GPU!!
   - **CRITICAL OCCUPANCY FIX**: `M = 64, N = 2048` with `TM = 64, TN = 128` only launches `1 × 16 = 16` WGs (leaving 64 of 80 CUs IDLE!!). With `TM = 64, TN = 32` (`RM = 4, RN = 2`, `TX = 16, TY = 16`) it launches `1 × 64 = 64` WGs (or `KS = 4` with atomic/reduce or `TM = 32, TN = 64` → `2 × 32 = 64` WGs, or `TM = 32, TN = 32` → `2 × 64 = 128` WGs = **1.6 WGs/CU across all 80 CUs**!). Let's use **`TM = 32, TN = 64` (`TX = 8, TY = 32`, `RM = 4, RN = 2` or `TX = 16, TY = 16`, `RM = 2, RN = 4`) → `2 × 32 = 64` WGs** or **`TM = 32, TN = 32` (`RM = 2, RN = 2`) → `2 × 64 = 128` WGs**! Since `W_down` is `[64 × 4608]` (`1.18 MB`, fits 100× in 128 MB Infinity Cache!), `TM = 32, TN = 32` (`128` WGs) saturates all 80 CUs while keeping `cur`/`msg` reads 100% coalesced!

## Gates
- `CHERRY_PF_CTRL_FUSE_IO=0` must be 100% byte-identical to HEAD.
- `CHERRY_PF_CTRL_FUSE_IO=1` must pass:
  - `glslc` + `spirv-val`, `cargo build --release -p cherry-inkling2-vulkan`, `cargo test`
  - Paired ABBA prefill (`pf_bench_gate.sh ab`) with `KL(A||B) <= 1e-5` (F32 FMA order)
  - `short.ref.f32` KL ≤ baseline `0.003506`
  - `bench-ram 32768` + `spec-check --widths 0,1,3,7` (`0/128` mismatches)
