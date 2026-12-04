# Stage 17b (`L-017b`): QSA & RAM-Paged KV Roofline Optimization (Zero Slowdown Target)

## Objective
Push `L-017`'s QSA sparse attention and RAM-paged KV from "working prototype" (`15.67 ms` @32k, `16.93 ms` VRAM / `19.22 ms` RAM @131k, `21.41 ms` RAM @512k) to **≥ 80% of hardware roofline**, achieving **zero slowdown (net speedup over VRAM dense)** for both VRAM-QSA and RAM-paged KV at depth, while keeping `top-1 ≈ 1.000` and low KL.

## Hardware Roofline Targets (RX 6900 XT, ~420 GB/s VRAM, ~13.3 GB/s PCIe 3.0 ×16)
- Baseline shallow dense decode (`0–4k`): `~13.3–13.5 ms/step`
- Dense 32k: `14.35 ms/step` | Dense 131k: `18.37 ms/step` | Dense 250k: `~22.4 ms/step`
- **Target `L-017b` VRAM-QSA (`K=512..1024`)**:
  - 32k: **`<= 14.5 ms/step`** (≤ +0.2 ms vs dense 32k!)
  - 131k: **`<= 14.8 ms/step`** (**~3.6 ms/step FASTER than dense 131k!**)
  - 256k: **`<= 15.2 ms/step`** (**~7.2 ms/step FASTER than dense 256k!**)
- **Target `L-017b` RAM-Paged KV + QSA (`K=512..1024`)**:
  - 131k: **`<= 16.0 ms/step`** (**> 2 ms/step FASTER than VRAM dense 131k!**)
  - 256k: **`<= 16.5 ms/step`** (**~6 ms/step FASTER than VRAM dense 256k!**)
  - 512k: **`<= 17.5 ms/step`** (straight from pinned host RAM!)

## Ground Rules
- LKG snapshot `/mnt/dura/inkling/lkg-L013/` and git tag `lkg-L013` untouched.
- **SAFETY (NO GPU HANGS!)**:
  - Keep the contiguous pinned `Place::Host` arena (NEVER use `U64` indirect tables in `kv.glsl` — kernel-kb deadend).
  - Test EVERY new/edited shader on a tiny `prompt=256 steps=2` probe BEFORE running 32k/131k/256k/512k!
  - Never exceed Linux `amdgpu` 10s TDR per submission.
- Always build and test with `--release`, pinning `CHERRY_KV=balanced CHERRY_KV_TAIL=0 CHERRY_TUNE_DIR=/home/vene/.cache/cherry-inkling2 CHERRY_RESERVE_MIB=768`.
- Keep QSA opt-in (`--qsa <path>`); default dense path must remain 100% bit-identical (`1088` KV pages with drafter).
- NEVER put benchmarks in background `bg_*` jobs and NEVER yield early — run synchronously. Avoid raw Qwen special tokens in prose.

## Engineering Plan

### 1. Per-Kernel Roofline Profile of Current `L-017` Chain (32k & 131k)
Measure exact GPU time (in microseconds/step across all 8 full slots) of each stage in `L-017`:
- `qsa_k` (currently only 1 token/step at decode!)
- `qsa_q`
- `qsa_score`
- `qsa_sel`
- `qsa_mask`
- `attn3` (sparse mask mode) + `attn_merge`
Compare each kernel's measured ms/step against its theoretical bytes / bandwidth roofline (VRAM `420 GB/s`, PCIe `13.3 GB/s`) to expose every kernel below 80% roofline.

### 2. Replace Bitmask Scan with Compact Block-ID Gather Attention (`attn_qsa.comp`)
- **Eliminate `attn3.spm` chunk-over-whole-context launch + `qsa_mask.comp`** on the QSA decode path!
- Write `attn_qsa.comp`: takes the compact list of `n_sel` selected 4-token block IDs (`sel[0..n_sel]` emitted directly by `qsa_sel.comp`, including sink + top-K remote + local blocks, plus the 0..3 exact tail tokens) and computes GQA attention over ONLY those `n_sel` blocks!
- Launch only `n_splits` (e.g., `4` or `8` splits covering `n_sel` blocks) × `8` KV heads = `32–64` workgroups per full slot (constant `O(K)` regardless of whether context is 32k, 131k, 256k, or 512k!) + tiny `n_splits`-way merge (or single-split no-merge when `n_sel <= 512`).
- **Coalesced wave32 loads for PCIe latency hiding (RAM-paged KV)**:
  - Each 4-token block in our block-32/quantized KV layout is contiguous within a page. Ensure `attn_qsa.comp` reads each selected block with coalesced `uvec4`/`vec4` wave32 loads and enough active waves per CU (`n_splits` tuned for PCIe latency hiding!) to saturate PCIe 3.0 ×16 (`>= 80%` of 13.3 GB/s = `>= 10.6 GB/s`, i.e., `< 1.0–1.5 ms/step` for `K=512..1024`!).
- **Verify bit-exactness / KL parity** against `L-017`'s `attn3.spm` on `prompt=256`, `32k`, and `131k` (`top-1 = 1.000`, same or better KL!).

### 3. Optimize Indexer Chain (`qsa_k`, `qsa_q`, `qsa_score`, `qsa_sel`) to ≥ 80% Roofline
- `qsa_k` + `qsa_q`: at decode (`1` token), fuse or parallelize across all 80 CUs with vectorized `uvec4` FP16 loads so total `wq + wk` across all 8 slots is **`<= 0.10 ms/step`** (23.6 MB / 420 GB/s = 0.056 ms roofline).
- `qsa_score`: vectorized `vec4` / `f16vec4` loads over `k_comp` (`64 B/tok/slot` = 67 MB at 131k → `0.16 ms` roofline), high occupancy across all `n_blocks`, targeting **`<= 0.25 ms/step` at 131k** and **`<= 0.50 ms/step` at 256k**.
- `qsa_sel`: fast single-pass or 2-pass LDS histogram/radix top-K outputting compact `u32 sel[K]` block IDs directly (no `qsa_mask.comp` needed!), targeting **`<= 0.15 ms/step`**.
- **Optional (measure KL & speed)**: test `CHERRY_QSA_REUSE=R` (`R=1` default, also test `R=2, 4` cross-step remote-block reuse while always attending exact local + sink) — report whether `R=2` or `R=4` gives extra free speedup at `<= 0.002` extra KL.

### 4. True VRAM-Freeing RAM-KV Mode (`--ram-kv`)
- When `--qsa <path> --ram-kv` is passed, allocate the full-attention KV pool **directly in pinned `Place::Host` RAM** (skipping the ~3.1–3.4 GiB VRAM pool allocation!) while keeping SWA rings + QSA indexer in VRAM.
- Log exact VRAM freed at boot (should drop VRAM usage by ~3.1–3.4 GiB!).

### 5. Full Benchmark Table, Regression Gates & Deploy
- Run the complete before (`L-017` v1) vs after (`L-017b`) table at `32k`, `131k`, `256k`, and `512k` for:
  - Dense VRAM
  - QSA VRAM (`K=512`, `K=1024`)
  - QSA RAM-KV (`K=512`, `K=1024`)
  with exact `ms/step`, per-kernel breakdown, `KL mean/med/p90`, `top-1`, and VRAM/RAM usage.
- Verify default dense path (`--qsa` omitted) is 100% bit-identical: G1 `selftest` + vision 6/6, G3 `decode-check` ×2 + `multi-check`, G4 `state-check` + `park-check`, `spec-check` + `spec-mt`, exact `1088` KV pages with drafter.
- Log `L-017b` in `engine/LOG.md` and `bespoke-infer/cores/cherry-inkling2-vulkan/plans/inkling2-qsa-ram-kv.md`, commit cleanly on `inkling/aux`, run `deploy/install.sh`, restart `inkling2_bespoke` so `:8088` is live and healthy, and return the concise report.
