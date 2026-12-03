# Stage 15 (`L-015`): Profile & Optimize Vision Encoding Latency

## Objective
Diagnose why real images feel slow to encode in `cherry-inkling2-vulkan`'s RAM-resident vision tower (`vision.rs` + `serve.rs`), eliminate the actual bottlenecks while preserving **0 MiB persistent VRAM** (`1088` KV pages with drafter, `CHERRY_RESERVE_MIB=768`) and `6/6` `mtmd_golden` parity (`selftest --filter vision`), and measure the exact before/after speedup across image sizes (`320x240`, `640x640`, `1280x1280` / real 1080p screenshot).

## Ground Rules
- LKG snapshot is at `/mnt/dura/inkling/lkg-L013/` and git tag `lkg-L013` (do not touch it).
- Stop `inkling2_bespoke` cleanly before standalone GPU benchmarks/tests; restart cleanly after `deploy/install.sh` once all gates pass.
- Always build and test with `--release`, pinning `CHERRY_KV=balanced CHERRY_KV_TAIL=0 CHERRY_TUNE_DIR=/home/vene/.cache/cherry-inkling2 CHERRY_RESERVE_MIB=768`.
- Preserve exact `1088` KV pages (with drafter) and `0 MiB` persistent VRAM for vision.
- Preserve `selftest --filter vision --mmproj /mnt/dura/models/inkling2/mmproj-Inkling-2-Mini-Q8_0.gguf` `6/6` PASS (same cosine similarity floors and `0` preproc bit-mismatches).
- Avoid emitting raw Qwen special tokens in prose. Do NOT yield while waiting on background jobs — wait for them to finish or run synchronously.

## Phase 1: End-to-End Profiling (Before Any Edits)
1. Inspect `bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/vision.rs`, its shaders (`vision_*.comp` / `mm_*.comp`), and `serve.rs` image admission path.
2. Add lightweight timing breakdown (gated by `CHERRY_VISION_TIME=1` or printed in a quick bench subcommand) breaking down a full image encode (`320x240`, `640x640`, `1280x1280`, and a `1920x1080` PNG) into:
   - Base64 decode + PNG/JPEG decode (`image` crate)
   - Resize + RGB normalize + patchify preprocessing (CPU)
   - Patch embedding + pos emb
   - 23 ViT transformer blocks: split into **host-to-device weight read / PCIe streaming** vs **GEMM (QKV/O/FFN)** vs **attention** vs **LayerNorm/RoPE/elementwise** vs **per-block/per-op fences & queue submits**
   - Merger / projector
   - Disk cache read/write + host-to-device embedding upload + text-model prefill of the image tokens!
3. Identify the dominant bottleneck(s) with exact millisecond numbers (e.g., is it CPU resize/decode? Synchronous per-block `vkQueueSubmit` + `vkWaitForFences` stalls? Unoptimized Q8_0 host-memory GEMM reading PCIe repeatedly instead of staging each block's weights into VRAM scratch once per block? Attention O(N²) shader? Slow PNG decoding?).

## Phase 2: Targeted High-Impact Optimizations
Based on the Phase 1 profile, implement the highest-leverage clean fixes (only keep what measurably speeds up real encoding without regressing parity or VRAM):
- **Candidate 1: Stage-per-block into VRAM scratch (or double-buffered DMA prefetch)** — if GEMM shaders currently read `Place::Host` Q8_0 weights directly over PCIe multiple times per block (once per tile/workgroup!), staging each block's ~14 MiB weights via a single `vkCmdCopyBuffer` into existing VRAM scratch (reusing scratch, 0 extra persistent VRAM!) and running GEMMs from VRAM could yield a **3–10× speedup**!
- **Candidate 2: Single-command-buffer / batched submission** — eliminate redundant per-layer `vkQueueWaitIdle` / fence stalls during the 23-block forward pass.
- **Candidate 3: Shader / GEMM tile efficiency** — ensure vision Q8_0 GEMMs use our fast RDNA2 tiled GEMM path (or optimal workgroup/K-tiling) instead of a slow fallback.
- **Candidate 4: Fast CPU image decode & resize** — avoid slow generic pixel loops or redundant allocations/conversions in PNG/JPEG decode + bilinear/bicubic resize + patchify (e.g., fast integer/SIMD-friendly separable resize if CPU preproc is a significant fraction).
- **Candidate 5: Ensure `serve.rs` doesn't block or redundantly re-encode** — check whether `bespoke-shell` or `serve.rs` re-encodes or re-decodes base64 unnecessarily on multi-turn vision chats.

## Phase 3: Verification, Logging & Deploy
- Re-run the exact same Phase 1 timing breakdown on `320x240`, `640x640`, `1280x1280`, and `1920x1080` to measure exact before/after ms.
- Run full gates on the final `--release` binary:
  - `selftest --filter vision --mmproj /mnt/dura/models/inkling2/mmproj-Inkling-2-Mini-Q8_0.gguf` (**6/6 PASS**, exact cosine floors & 0 preproc bit-mismatches)
  - G1 `selftest`, G3 `multi-check` + `decode-check` ×2, G4 `state-check` + `park-check`, `spec-check --widths 0,3`, `spec-mt`
  - Verify exact `1088` KV pages with drafter & `0 MiB` persistent vision VRAM.
- Log `L-015` in `bespoke-infer/cores/cherry-inkling2-vulkan/engine/LOG.md` with full before/after breakdown table.
- Commit cleanly on `inkling/aux`, run `deploy/install.sh`, restart `inkling2_bespoke`, and verify a live vision request over `:8088` (cold + cached).
- Return a concise final report with exact before/after latencies.
