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

## H-004 · Routing locality: static residency is weak, an adaptive cache is strong (2026-11-20)
- Profile: `--profile-out` over the KL base corpus (16k tokens) → `refs/hy4/prof-base4.u32`. In-sample static hit rate
  (each layer keeps its top N): 21 % → **0.53**, 30 % → 0.64, 50 % → 0.82 — far flatter than Flash Next (~0.88 at 33 %).
- Decode trace (`HY4_TRACE`, 600 greedy tokens of a coding answer) through `tools/hy4/cache_sim.py`: at 21 % residency
  static (out of sample) 0.38, LRU 0.73, decayed frequency 0.98 → 0.754, 0.95 → **0.758**; at 31 %: 0.84. Strong
  temporal locality within a reply: the cache must adapt during decode.

## H-005 · Adaptive expert cache on the GPU (graph-safe), staged fetches (2026-11-20)
- `hy_plan2`: per window, dedup picks, decay scores (0.95 per row) and bump, stamp resident uniques; each miss takes the
  lowest-score slot not used by the window if it scores higher (admission), else a staging slot (32), else zero-copy.
  `hy_fetch` copies the missed blobs host → VRAM with 16-byte loads (22 GB/s measured: 10.8 MB in 486 µs). Window counter
  on the device (`hy_tick`), so the whole step replays as a CUDA graph.
- Decode (200 greedy tokens, LRU-cache prompt): 9.72 → **27.15 tok/s** (2.8×); prompt 19 → 36 tok/s. nsys: fetch 20 ms /
  token (PCIe-bound), dense GEMVs 9 ms / token (~800 GB/s, 85 % of peak).
- CUDA graphs alone gained nothing measurable while misses dominated (10.60 vs 10.54 tok/s); kept (needed later).

## H-006 · CPU expert tier (crates/cpu kernels + the SwiGLU clamp), split PCIe / CPU (2026-11-20)
- `hy_plan2` hands the last M − floor(M · pcie) misses (cap 16) to a host worker via mapped memory (jobs + latent rows);
  `bespoke_cpu::gguf::forward` computes them from the pinned store (clamp via the new `set_swiglu_limit`, default 0 —
  every other model unchanged); `hy_cpu_wait` adds the sum before `ffn_routed_up`. The shared expert now runs before the
  routed experts (overlap). Teardown order fixed (an explicit `Drop`: CPU tier, graphs, then the device).
- Teacher-forced bench (`vene-hy4-cuda bench`, `sim/hy4/bench.sh`, 256 forced tokens): CPU off 26.79 tok/s; pcie 0.5 /
  0.6 / 0.7: 28.76 / 28.72 / 28.63; blocking host sync (HY4_SCHED, default block) + 4 workers: **29.21 tok/s**
  (34.2 ms / token).
- CPU cost 175-229 µs per expert (2.71 MB IQ3_XXS) under load vs ~75 µs at the DDR4 floor: CPU dots and PCIe fetches
  read the same host DRAM (~40 GB/s total), so the split only moves the bottleneck. Misses (~4 per layer at ~75 %
  hits) are a host-DRAM budget of ~11.5 ms per token. Further decode gains need fewer misses (policy, more slots,
  prefetching predicted experts behind attention) and DFly2 (P4).
