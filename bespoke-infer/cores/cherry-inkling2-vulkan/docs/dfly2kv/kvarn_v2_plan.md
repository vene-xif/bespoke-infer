# KVarN v2 Implementation Plan — True BeeLlama Parity + Clean f16/Tile-0/WHT Architecture

Workspace: `/home/vene/Projects/Bespoke-inkling/bespoke-infer/cores/cherry-inkling2-vulkan`
BeeLlama reference files: `/home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/beellama-kvarn/{kvarn.cu,kvarn.cuh,fattn-kvarn-portable.cuh}`

## Goal
Upgrade our KVarN implementation to true `Anbeeld/beellama.cpp` parity (fixing all 7 confirmed discrepancies from Audits K1 & K2) while keeping zero GPUVM faults, zero LDS overflow (<= 64 KB on RDNA2), and 0.00e0 `spec=2` verify-vs-plain drift.

## 1. Exact BeeLlama Dual-Axis Variance Balancer (`engine/shaders/kvarn_seal.comp`)
Read `scratch/beellama-kvarn/kvarn.cu` (lines 580-780 and 950-1010) first to verify every constant and formula verbatim, then update `engine/shaders/kvarn_seal.comp`:
1. **Immutable `f16` source tile in LDS**:
   - Load the 128x128 tile ONCE from the `f16` tail ring into `shared uint16_t M[128][129]` (33,024 B).
   - **NEVER** overwrite `M` during balancing (eliminates 32x compounding f16 re-rounding).
   - Total LDS budget must stay well under 64 KB (e.g., `M[128][129]` = 33 KB + `log_col[128]`, `log_row[128]`, `best_log_col[128]`, `best_log_row[128]`, `inv_col[128]`, `inv_row[128]`, `AUX[4][128]`, scalars ≈ 38.5 KB).
2. **Exact BeeLlama mean-centered unbiased std + log-domain clamping + best-iterate selection**:
   - Initialize `log_col[i] = 0.0`, `log_row[i] = 0.0`, `best_log_col[i] = 0.0`, `best_log_row[i] = 0.0`, `inv_col[i] = 1.0`, `inv_row[i] = 1.0`.
   - At iter 0 (identity scales), compute column stds and row stds using `x = hunpack(M[r][c]) * inv_row[r] * inv_col[c]`:
     - `mean = sum / 128.0`
     - `var = max((sum_sq - 128.0 * mean * mean) / 127.0, 0.0)`
     - `std = sqrt(var)`
     - Compute `imbalance = col_max / max(col_min, eps) + row_max / max(row_min, eps)` matching `kvarn.cu`'s exact imbalance formula and epsilon.
     - Store `best_imb = imbalance`.
   - Run up to 16 alternating Gauss-Seidel iterations matching `kvarn.cu`:
     - Column pass: compute `std_c` of `M[r][c] * inv_row[r] * inv_col[c]`, clamp `std_c` to `[1e-3, 1e3]`, update `log_col[c] = clamp(log_col[c] + log(std_c), -0.3, 10.0)`, refresh `inv_col[c] = exp(-log_col[c])`.
     - Row pass: compute `std_r` of `M[r][c] * inv_row[r] * inv_col[c]`, clamp `std_r` to `[1e-3, 1e3]`, update `log_row[r] = clamp(log_row[r] + log(std_r), -0.3, 10.0)`, refresh `inv_row[r] = exp(-log_row[r])`.
     - Recompute imbalance of the current `(inv_row, inv_col)` state; if strictly `< best_imb`, update `best_imb` and snapshot `best_log_col` / `best_log_row`.
     - Match any early-exit convergence condition in `kvarn.cu` (make sure all threads in the workgroup take the same branch before any `barrier()`!).
   - After the loop: compute final `col_s[c] = exp(best_log_col[c])`, `row_s[r] = exp(best_log_row[r])`, `inv_col[c] = exp(-best_log_col[c])`, `inv_row[r] = exp(-best_log_row[r])`.
   - Keep `if (p.gauge != 0u)` optional gauge centering working (default off).
3. **Single-pass quantization + BeeLlama rounding & scale floor**:
   - Compute `x = hunpack(M[r][c]) * inv_row[r] * inv_col[c]` ONCE during min/max and ONCE during `qcode`.
   - Use `max((mx - mn) / float(mask), 1e-10)` scale floor (when `mx > mn`; emit 0 if `mx <= mn`) and GLSL `roundEven(y)` (IEEE round-to-nearest-even, matching CUDA `roundf`/`rint`).
   - Keep the existing 1024-B axis block (`Ak` f32, `Bk` f16, `Ck` f16 for K; `Cv` f32, `Av` f16, `Bv` f16 for V) and existing split-bitplane (N=5,6) / contiguous (N=2,3,4,7,8) packers unchanged.

## 2. Lossless Tile 0 (First 128 Sink Tokens) Preserved Permanently in `tail`
1. Add shared helper to `engine/shaders/kv.glsl`:
   ```glsl
   uint tail_idx(uint pos, uint tail_cap) {
       return (pos < 128u || tail_cap <= 128u) ? (pos % tail_cap) : (128u + (pos - 128u) % (tail_cap - 128u));
   }
   ```
2. Use `tail_idx(...)` in EVERY shader that addresses `tail`:
   - `engine/shaders/kv_tail.comp`
   - `engine/shaders/kvarn_seal.comp`
   - `engine/shaders/attn3.comp`
   - `engine/shaders/attn_pf.comp`
   - `engine/shaders/attn_qsa.comp`
   - `engine/shaders/attn_qsa_u.comp`
   - Check `engine/shaders/attn2.comp` (update if it touches `tail` or `kvn_fmt`).
3. Update `engine/src/engine.rs`:
   - `KvCfg::tail_cap()`: reserve 128 permanent slots for Tile 0 when KVarN is active, e.g., `128 + (self.tail + 144).next_multiple_of(128)` so the ring portion `[128, tail_cap)` keeps full capacity.
   - `seal_after()`: NEVER seal tile 0!
     - `let cur_eff = cur.max(128);`
     - Only seal if `hi > cur_eff`: `t0 = cur_eff / 128`, `ntiles = (hi - cur_eff) / 128`.
     - Ring overflow check uses `ring_cap = tail_cap.saturating_sub(128)` and `oldest = cur_eff`.
     - Write `hi` into `c.sealed`.
   - Check `preseal_for_bench()` and any audit/dump paths in `engine.rs` that index `c.tail` to use the same `tail_idx` mapping.
4. Update KVarN pool-vs-tail routing in `attn3.comp`, `attn_pf.comp`, `attn_qsa.comp`, `attn_qsa_u.comp` (and `attn2.comp` if applicable):
   - For KVarN planes (`kvn_fmt(KQ)` / `kvn_fmt(VQ)`):
     - Pool tile read: `key >= 128u && key < sealed` (NOT `key < sealed`!)
     - Tail exact read: `key < base` (covers both `key < 128u` AND `sealed <= key < base`!)
     - Tile-axis staging (`attn3.comp`, `attn_pf.comp`): only stage pool axes when `tk >= 128u && tk < sealed` (skip tile 0).

## 3. Upgrade `tail` and KVarN `bkv` from `bf16` to `f16` (10-bit Mantissa)
1. In `engine/shaders/kv.glsl`:
   - Add `f16_pack(float x)`: `uint(packHalf2x16(vec2(clamp(x, -65504.0, 65504.0), 0.0)) & 0xFFFFu)`
   - Add `f16_unpack8(uvec4 w, out float v[8])` using `unpackHalf2x16` on `w.x, w.y, w.z, w.w`.
   - Update `tail_row8(uint64_t row, uint l, out float v[8])` to load ONE `uvec4` (`U4(row + l * 16u).v[0]`) and call `f16_unpack8`.
   - Add format `7u` = `f16` to `kv_row8`, `kv_row32`, `kv_plane_bytes` / `bat_data` / `batch_plane` (same 2 B/elem, 0 scale bytes as `f == 0u` `bf16`).
2. In `engine/shaders/kvq.comp`:
   - Add `if (fmt == 7u)` branch packing pairs of floats with `packHalf2x16(clamp(vec2(lo, hi), vec2(-65504.0), vec2(65504.0)))`.
3. In `engine/shaders/kv_tail.comp`:
   - Write `uint16_t(f16_pack(x))` instead of `uint16_t(bf16_pack(x))`.
4. In `engine/shaders/kvarn_seal.comp`:
   - Load `f16` directly from `tail` into `uint16_t M[r][c]` (no bf16-to-f32-to-f16 conversion!).
5. In `engine/src/engine.rs`:
   - In `KvCfg::spec()`: set `kb = if self.kfull[i] >= 12 { 7 } else { self.kfull[i] }` and `vb = if self.vfull[i] >= 12 { 7 } else { self.vfull[i] }` so in-flight `bkv` rows match the `f16` `tail` bit-for-bit (`0.00e0` spec=2 verify drift).
   - Update all format-size helpers in `engine.rs` (`pool_plane_bytes`, `batch_cell_bytes`, `fmt_name`, etc.) so `7` = `f16` (256 B/row data, 0 B scales, identical size to `0` = `bf16`).

## 4. Enable WHT (Hadamard Rotation) by Default for KVarN
- In `engine/src/engine.rs::KvCfg::rot_mask`:
  - `let bit = |f: u32| if (2..=6).contains(&f) || f >= 12 { 1 } else { 0 };`
  - Keep `CHERRY_KV_ROT` / `AUX_KV_ROT` override intact (so `CHERRY_KV_ROT=0` still disables WHT for A/B testing).
- Verify inverse WHT (`p.rot & 4u`) is wired in `attn_merge.comp` AND `attn_qsa_merge.comp` (already present — verify push constants pass `rot` in all dispatch sites in `engine.rs`).

## 5. Update Selftests & Validate Everything
1. Update `engine/src/selftest.rs` KVarN fixtures and tests (`kv_tail`, `kvarn_seal`, `attn3`, `attn_pf`, `attn_qsa`, `attn_qsa_u`) to match:
   - `f16` tail & `bkv` (`fmt = 7`)
   - `tail_idx` with lossless tile 0 (`pos < 128`) and sealed tile 1 (`pos 128..255`, `sealed = 256`, `nk >= 288`, `tail_cap >= 384`)
2. Compile EVERY modified `.comp` shader with `glslc --target-env=vulkan1.2 -O` and validate with `spirv-val --target-env vulkan1.2` (zero errors).
3. Run `cargo build --release` and verify zero errors/warnings.
4. Do NOT run GPU tests or touch `inkling2-bespoke.service` (coordinator will stop the service and run GPU selftests & benchmarks).
