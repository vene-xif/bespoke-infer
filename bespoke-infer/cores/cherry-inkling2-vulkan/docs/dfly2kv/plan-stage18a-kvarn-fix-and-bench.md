# Stage 18a-final (`L-018a`): Clean Up Temp Diag, Unify Odd-N Fast Path, Run KL + Speed Tables

**Target duration**: ~15–20 minutes. Run ALL commands synchronously in foreground (NEVER use `bg_*` background jobs). Always build with `--release`. Avoid emitting raw Qwen special tokens in prose.

## Current State (Already Verified!)
- `kv.glsl` has been fixed (`V4` instead of `U4`, full 32B/16B axis strides, and clean single-`uvec4` `kvn_codes8`/`kvn_unpack8` that handles ALL `N = 2, 3, 4, 5, 6` with zero extra continuation dword!).
- `selftest --filter kv` ALREADY PASSED **all 8 `kvarn_rt` tests** (`q4` 23.5–23.6 dB, `q6` 34.5–34.6 dB), **all 9 KVarN attention tests** (`attn2`/`attn3`/`attn_pf` for `fmt 12`, `14`, `16` — 0 mismatches!), and **all 35 block-format tests**.
- The ONLY failing item was the temporary `micro` debug test in `selftest.rs`.

## Step-by-Step Instructions

1. **Clean up temporary debug code**:
   - Remove the temporary `micro` test and any `KVDBG_*` debug code from `engine/src/selftest.rs` (keep `kvarn_rt` and the proper KVarN attention unit tests!).
   - Remove the temporary `if ((p.spm & 8u) != 0u ...)` diagnostic blocks from `engine/shaders/attn3.comp`.
   - Delete stray untracked file `bespoke-infer/cores/cherry-inkling2-vulkan/engine/kv.glsl` if it exists.
   - **Unify odd-N (`kvarn5`, `N=5`) onto the fast path**: Since `kvn_codes8`/`kvn_unpack8` now works identically for ALL `N in 2..=6`, remove the `if (kvodd) kvn_row8(...)` slow-path branches in `attn3.comp` (Phase 1 and Phase 3) and `kv.glsl` (`kvn_row8`) so `kvarn5` also uses the fast LDS-staged + single-`uvec4` path! (Keep `selftest` testing `fmt 12, 14, 15, 16` or `12, 14, 16` — adding `fmt 15` (`kvarn5`) to the KVarN attn selftest is a 1-line check!)

2. **Build & Verify Unit Gate**:
   - `cargo build --release -p cherry-inkling2-vulkan`
   - Run `selftest --filter kv` and confirm **ALL checks PASS (0 failures)**.

3. **Run KL Audit (streaming compare-and-delete on `/mnt/dura/tmp_kvnaudit/`)**:
   - Compute exact KL (`mean KL`, `p50 KL`, `p95 KL`, `top-1%`) vs same-engine `bf16` reference for:
     - `short` (`kl_shortlong.sh`)
     - `long` (`kl_shortlong.sh`)
     - `deep32k` (`kl_deep.sh`, strided)
   - Across formats: `q8_0`, `q6_0`, `balanced`, `kvarn6`, `kvarn5`, `kvarn4`.
   - Delete `.f32` dumps immediately after comparing so disk stays clean.

4. **Run Decode Speed Parity Benchmarks (`bench_speed.sh` or equivalent)**:
   - Measure dense decode latency (`ms/step`, `tok/s`, `% vs q6_0`, `% vs balanced`, `KV pages`) at **`32k`** and **`131k`** (and **`250k`** if VRAM fits; otherwise note max depth / page count) for:
     - `balanced`, `q8_0`, `q6_0`, `kvarn6`, `kvarn5`, `kvarn4`.
   - Also compute the theoretical memory-bandwidth roofline (bytes/tok read per decode step at 131k on RX 6900 XT ~512 GB/s) and report the achieved % of roofline for `kvarn6` vs `q6_0`!

5. **STOP HERE (do NOT commit or deploy yet)** — return both full Markdown tables (KL table + Decode Speed Parity table) and `git diff --stat` for Architect review.
