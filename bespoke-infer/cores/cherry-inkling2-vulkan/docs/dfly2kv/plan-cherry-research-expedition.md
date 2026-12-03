# CHERRY Research Expedition: High-ROI Graftable Techniques for RX 6900 XT + Inkling-2-Mini

## Strict Isolation Rules
- **DO NOT touch the GPU**, run `cargo`, run `git commit`/`git add`, or edit any existing files (`omp-worker` is actively running `L-020a3` on the RX 6900 XT).
- You MAY read any repo files read-only (especially `bespoke-infer/cores/cherry-inkling2-vulkan/engine/LOG.md`, `bespoke-infer/kernel-kb/`, and `docs/research/`).
- Write your final report ONLY to one new file:
  `docs/research/2026-11-28-cherry-rdna2-inkling2-survey.md`
- Use web search actively to find real, concrete 2024–2026 papers, Vulkan/RADV/RDNA2 shader techniques, and inference-engine tricks.

## Exact Hardware & Engine Reality (Ground Truth — Do NOT Hallucinate)
- **GPU**: AMD Radeon RX 6900 XT (`gfx1030`, RDNA2, 80 CUs, 16 GiB VRAM, 507 GB/s DRAM, 128 MB Infinity Cache @ ~1.9 TB/s, Vulkan / Mesa RADV ACO, PCIe 3.0 ×16 @ ~13.3 GB/s). **No matrix/MFMA/FP8 tensor cores** — peak compute is FP32 (`v_fmac_f32`), packed FP16 (`v_pk_fma_f16` 2× rate), and `v_dot2_f32_f16` / `v_dot4_i32_i8`.
- **Model**: Inkling-2-Mini (`UD-IQ3_XXS`, 11.66 GB, `inkling2_loop`: 24 physical layers visited TWICE = 48 visits: 8 full-attention slots + 40 SWA 1,056-token rings, MoE, GQA 32Q:8KV, `head_dim=128`, `hidden=2304`, `vocab=200058`).
- **Measured Baselines on CHERRY**:
  - `n=1` decode: `~13.5 ms` (0k), `~14.1 ms` (32k), `~17.0–17.7 ms` (131k dense), **`17.45 ms`** (131k QSA + `--ram-kv`), **`18.54 ms`** (512k QSA + `--ram-kv`).
  - `n=4` verify (DSpark `W=3`): `~25 ms` `mmv7_moe` (~550 GB/s via IC) → `~28–31 ms` full verify round. `n=8` `mmv7_moe`: `~31.9 ms`.
  - **Prefill (VERY IMPORTANT)**: 131k prefill takes `~311–349 s` (`~380–420 tok/s`) with `--chunk 512` (`gemm2` + `mm_moe` + `attn_pf`).
  - QSA indexer chain (all 8 slots): `0.65 ms/step` (`attn_qsa` + merge `0.28 ms`, total `0.93 ms/step`).
- **Already Built (DO NOT re-suggest)**:
  - Wave64 forced on all pipelines (`gpu.rs`), `dcache` command-buffer replay, `mmv6`/`mmv7`/`mmv7_moe`, `gemm2`, GQA-grouped `attn3`, key-split + LDS-staged `attn_pf`, on-device `topk`.
  - KVarN 4/5/6/8 + block-32 mixed-precision AutoQuant.
  - Trained QSA sparse attention (`attn_qsa`) + `--ram-kv` host-RAM full KV.
  - Intuit DSpark `W=3` with multi-turn/prefix-cache `DraftSnap`.
  - RAM-resident streaming vision tower (`0 MiB` persistent VRAM).
- **Already Parked in Future Roadmap (DO NOT re-suggest)**:
  - Inkling-2-Mini DFlash 2 block-diffusion drafter.
  - Selective Wave32 A/B on VGPR-heavy RDNA2 kernels (`gemm2`, `attn3`, `mmv6`/`mmv7`).
  - Prefill `gemm2` / `mm_moe` workgroup tile swizzling for Infinity Cache.
- **Already Rejected / Deadends (DO NOT re-suggest)**:
  - Full persistent megakernel on Vulkan/RADV (VGPR ceiling + spin-barrier deadlock risk + ~1 ms ceiling).
  - Infinity Cache tiling for `n=1` decode KV (weights evict 128 MB IC ~50×/step; attention is only ~5% of 32k decode).
  - IndexCache on CHERRY 131k decode (entire QSA indexer chain is already `0.65 ms/step`).
  - FP8 KV (no native FP8 on `gfx1030`).

## Research Areas to Investigate (Focus on High-ROI, Graftable Wins)
Read `bespoke-infer/cores/cherry-inkling2-vulkan/engine/LOG.md` (tail/overview) and `bespoke-infer/kernel-kb/deadends.md` (if present) first so you don't duplicate existing knowledge, then search the web across these 4 high-leverage areas:

1. **Long-Context Prefill & TTFT Acceleration (Top Priority)**:
   - **Sparse Prefill** (`MInference`, `FlexPrefill`, `XAttention`, `SeerAttention`, `Vertical-Slash`, or reusing our *already-trained* QSA indexer during prefill chunks!): how much of 64k–131k prefill is `attn_pf` vs `gemm2`/`mm_moe`, and which sparse-prefill method grafts cleanly with zero/low KL regression?
   - **RDNA2 / Vulkan `IQ3_XXS` / low-bit Prefill GEMM & `mm_moe` acceleration**: packed FP16 (`f16vec2` / `v_pk_fma_f16` 2× throughput on RDNA2!), `v_dot2_f32_f16` / `SPV_KHR_integer_dot_product` (`dotPacked4x8EXT`), subgroup-level K-tiling, MoE token-padding / expert-sorting / grouped-GEMM tricks for non-tensor-core GPUs.
2. **Speculative Decoding & MoE Verify Efficiency**:
   - **Adaptive draft length / confidence-gated stopping** (`AdaSD`, entropy/confidence cutoff, dynamic `W`) specifically for MoE where `n=4` verify costs ~2× `n=1` decode!
   - **Tree verification / multi-branch drafting** vs linear chain on MoE (`n=4..8` budget): does a tiny width-4 tree beat a length-4 chain?
   - **Looped-transformer / self-speculation**: e.g. using Pass 1 (first 24 visits) or early-exit / layer-skip as a zero-VRAM drafter or confidence-gated pass-2 skip (check recent 2024–2026 looped-LLM / Ouro / Inkling / LayerSkip / Draft&Verify literature).
3. **Decode Bandwidth Reduction (Single-Token `n=1` is ~85% Weight Reads)**:
   - **Dynamic MoE top-k pruning / confidence-based expert skipping** (e.g., `MoE-I²`, `DynMoE`, `OD-MoE`, `Not All Experts Are Equal`, `Top-P routing` at inference time — skipping low-weight tail experts when top-2/top-4 capture >95% of router mass). Quantify expected bytes saved vs KL risk!
   - **RDNA2-specific Vulkan/SPIR-V dequant & memory-latency tricks** (e.g., `buffer_load` vectorization, LDS vs register LUT for IQ3_XXS, `dotPacked4x8EXT` for Q8_0/IQ3).
4. **Ultra-Long Context (256k–1M) & `--ram-kv` / PCIe Overlap**:
   - Overlapping PCIe host-RAM KV gathers with adjacent compute (e.g. async DMA / prefetch next slot's QSA blocks while current slot's FFN/MoE runs — or coarse-to-fine 2-stage QSA indexing for 512k–1M).

## Deliverable Format (`docs/research/2026-11-28-cherry-rdna2-inkling2-survey.md`)
For each technique (aim for 8–12 concrete, well-vetted candidates — quality over quantity):
- **Mechanism & Source** (paper/arXiv/codebase link).
- **RX 6900 XT Roofline / Impact Estimate** (explicit math against our real baselines: `13.5–17.5 ms` decode, `~30 ms` `n=4` verify, `~311–349 s` 131k prefill).
- **Compatibility with CHERRY** (`inkling2_loop`, `IQ3_XXS`, Vulkan/RADV, QSA/`--ram-kv`, DSpark).
- **Effort & Risk** (`Low`/`Med`/`High`; `Lossless` vs `KL-gated`).
- **Verdict**: `TOP PICK` / `PROMISING` / `SKIP`.

Start the document with an **Executive Summary: Top 5 Ranked Graftable Candidates** table sorted by ROI (expected speedup / effort). Return that Top 5 table in your final response.
