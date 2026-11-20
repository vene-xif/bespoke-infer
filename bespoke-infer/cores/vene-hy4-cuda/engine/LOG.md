# LOG: vene-hy4-cuda (Hy4-Flash on VENE's RTX 3090)

Technical log, H-numbered. Plan: `docs/plans/hy4-core.md`. Kernel attempts also go to `bespoke-infer/kernel-kb/`.

## H-001 · P0.1 file placement: the model and the Engram table copied to /mnt/barbara (2026-11-20)
- fio 4 KiB random reads, iodepth 64 × 4 jobs: ntfs-3g on the SN850X (`/mnt/chonker`) **12.8k IOPS**; btrfs on the
  NV2 (`/mnt/barbara`) **190k IOPS** (O_DIRECT). Sequential read on ntfs-3g 2.8 GB/s.
- Decision: shard 1 (68.4 GB) and the Engram table shard (63.4 GB) copied to
  `/mnt/barbara/bespoke/models/Hy4-Flash-Maya-M/` (+ Tencent's tokenizer.json, chat_template.jinja, configs). A Maya
  pack pointing there: `.../maya-pack` (MTP and vision files still on chonker, absolute paths).

## H-002 · P0.3 KL references from Maya; Maya's own noise floor (2026-11-20)
- Base: `tools/hy4/kld_base.py` → `/mnt/barbara/bespoke/refs/hy4/base-4x4096.kld` (4 chunks × 4,096 tokens: wikitext
  prose, Rust code, a templated tool-calling chat with thinking, markdown). First half of each chunk is the prompt;
  2,047 positions per chunk scored on windows (the token path); positions ≥ 2,048 exercise the indexer's top-k.
- `maya-c4096.kld`: Maya, MTP off, q8 KV, prompt chunk 4,096 (its cuBLAS F16 prompt path). PPL 29.72.
- `maya-c16.kld`: Maya with `--chunk 16` — the prompt through its token path too (int8 GEMVs; the numerics our P1
  core uses). PPL 30.09.
- **Maya against itself:** c1024 vs c4096 on chunk 0: KL 0.248, top-1 86.96 %; c16 vs c4096 over 4 chunks: KL 0.170
  (median 0.0098), top-1 89.90 %. The model is sensitive: near-tie positions swing by KL 10-20 with prompt-path
  numerics alone.

## H-003 · P1 token-path core: first end-to-end run, KL at Maya's noise floor (2026-11-20)
- What: `vene-hy4-cuda` (engine `bespoke-hy4-cuda`): dense weights in VRAM; routed experts in a 60.6 GB pinned host store
  with an even per-layer VRAM-resident subset (5,412 of 20,992 at 8k context, lowest ids — no profile yet) and
  zero-copy reads for the rest; caches q8 latent (672 B rows), F16 indexer rows; Engram rows by O_DIRECT reads.
  Kernels `engine/kernels/hy4.cu` (port of Maya's math) + the Flash Next `gguf.cu` (gq_quant, gq_gemv, gq_moe_dn)
  included unchanged. The prompt runs through the same 8-row windows (no GEMM path yet).
- **KL vs Maya's token path (maya-c16), chunks 0-1:** mean 0.147, median **0.0047**, top-1 92.40 %, PPL 16.14 vs 16.46.
  Chunk 0 alone 0.268 — the same as Maya c16 vs c4096 on chunk 0 (0.272); per-position correlation with Maya's own
  path-to-path KL 0.70, 31 of the top-50 positions shared → the tail is the model's sensitivity, not a bug. Our median
  is half of Maya's own path-to-path median: G1's KL criterion (≤ 1.5 × Maya's floor) holds.
- Speed (untuned, eager launches, no residency profile): prompt 21-22 tok/s, decode **10.5 tok/s** (64 greedy tokens);
  Maya on the same machine: ~10-12 tok/s without MTP. Output coherent (two-sentence sky answer with thinking).
