# LOG: vene-hy4-cuda (Hy4-Flash on VENE's RTX 3090)

Technical log, H-numbered. Plan: `bespoke-infer/cores/vene-hy4-cuda/plans/hy4-core.md`. Kernel attempts also go to `bespoke-infer/kernel-kb/`.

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

## H-007 · Prompt path v1 (GEMMs, streamed experts); a fetch-grid bug in the adaptive cache found and fixed (2026-11-20)
- Prompt path (`engine/src/prompt.rs`): chunks of 4,096; per layer: dense Q8_0 → f16 (`gg_deq_f16_q8_0`) + Flash Next's
  `gg_hg7_256/128` GEMMs (attention in 1,024-token sub-batches, per-head k_b / v_b GEMMs), attention by the token-path
  kernels in 64-token micro-batches (kc 128), routed experts by `gg_moe_hg8_*` over (expert, ≤128 rows) items (gate | up
  N = 3,072, clamp-SwiGLU → f16, down), a deterministic per-token combine; non-resident experts DMA-copied on a copy
  stream into one half of a staging pool while the other half computes. Residency is solved at load so the two halves
  fit (3,526 resident experts at 8k instead of 5,412 — decode pays for it until slots are lent; next).
- Component checks (`vene-hy4-cuda selftest`): hg7 dense rel err 2.7e-4, hg8 gate|up 2.1e-4, down 2.0e-4 (f16
  rounding); CPU-tier expert forward 1.4-1.7e-2 vs f64 (int8 activations). Identical-input checks inside a real prompt
  (`HY4_PF_CHECK`, `HY4_EG_CHECK`): FFN update 0.7-1.1e-2 with 0 routing flips over 32,768 picks; Engram 4-6e-3.
- **Bug (H-005's cache):** `hy_fetch` ran `min(32, nq)` job rows while `hy_plan2` may admit up to `nq` misses per
  window; with 8-row windows (prompt windows, KL scoring) admitted slots beyond the 32nd were never filled — slot
  tables pointed at stale blobs. Decode (≤ 16 misses per window) never hit it. Fixed (grid = nq). The H-005 / H-006
  decode speeds are unaffected (t = 1).
- **KL (chunk 0, vs Maya's prompt path `maya-c4096`):** token path with the adaptive cache 0.2238 (bit-identical to the
  static cache), prompt path 0.272 (CPU tier off) / 0.222 (on); Maya's own c1024 / c16 vs c4096: 0.248 / 0.267 → at the
  floor. Prompt 2,048 tokens: **372-392 tok/s** (Maya 148).

## H-008 · Prompt path to 1,448 tok/s (3,775-token prompt) (2026-11-20)
Each step on a 3,775-token prompt (`bench --prompt-file p4k.txt --raw`), KL re-checked on chunk 0 after each (0.243-0.261,
floor 0.25-0.27):
- Tensor-core attention (Maya's prompt-path form): per 64-token micro-batch, latent rows → f16 K / Vᵀ (`hy_kv_f16`),
  S = Q·Kᵀ (hg7), masked softmax with sinks (`hy_attn_softmax`, the indexer's picks as a mask below 16k keys), O = P·V
  (hg7). Attention 3.43 s → ~0.2 s; **385 → 557 tok/s**.
- Batched per-head k_b / v_b GEMM (`hy_bgemm`, WMMA, one launch for all heads; weights dequantized once per layer),
  run-coalesced staging copies (one `cuMemcpyHtoDAsync` per contiguous run), async uploads through a pinned arena, f16
  copies of the F32 router / indexer weights on hg7 (exact: BF16 in the checkpoint) → 575 tok/s (hidden behind the
  real bottleneck below).
- **Engram reads were the bottleneck** (`HY4_PF_TIME`): 3.3 s of 5.7 s — ~241k random 4 KiB reads at ~73k IOPS
  (rayon's 12 threads). Deduplicated rows on 128 threads (`read_rows_many`, HY4_EG_THREADS) and modules read on a
  background thread while the first layers run: inputs + Engram 3,280 → 80-93 ms; **1,127 tok/s**.
- f16 copies of a layer's normed inputs made once per layer, the router's picks read back through pinned memory with
  an event (the host builds expert items while the GPU runs the shared expert), queries written in f16 by the batched
  GEMM (no per-micro-batch conversion), hc_part over 4 tokens per block (8 spilled: slower): **1,448 tok/s** with the
  expert copies, 1,486 without — the ~50 GB of staging copies (2.05 s at the measured 24.4 GB/s) now hide behind ~2.5 s
  of compute.
- Not yet covered: prompts whose indexed layers see > 16k keys fall back to the per-token CUDA-core kernel (next:
  gathered tensor-core attention).

## H-009 · Depth inputs; gathered tensor-core attention for indexed layers at long context (2026-11-20)
- `tools/hy4/depth_ids.py` → `/mnt/barbara/bespoke/sim/hy4/depth/{8k,32k,128k,256k}.ids` (code from deep200k + repo
  Rust for 256k, one templated user turn, thinking on); `bench --prompt-ids`.
- First depth runs: 8k 913 tok/s (chunk 2 5.5 s vs chunk 1 3.3 s), 32k 762 tok/s; decode 22-24 tok/s (fewer residents:
  3,239 — the prompt path's staging halves).
- Indexed layers with more than 4,096 visible keys (`HY4_PF_GATHER_MIN`): each token's selected rows gathered
  (`hy_gather_k`, K rows only) and two batched WMMA GEMMs per token — S = Q·Kᵀ (32-row tiles, `hy_bg32_nt`) and O = P·V
  with V read row-major from the same K rows (`hy_bg32_nn`, no transposed copy). The first version wrote Vᵀ with
  uncoalesced 2-byte stores (1.89 s per 8k prompt); the NN form removed it. The dense masked path's PV moved to the NN
  GEMM as well. 8k: **1,110 tok/s** (chunk 2 3.8 s); KL chunk 0 0.247.

## H-010 · Staging ring; f16 router weights flip routes (reverted to exact f32) (2026-11-20)
- The two per-layer staging halves (~3.2 GB) replaced by a ring of 448 expert slots (`HY4_PF_RING`, 1.7 GB) in groups
  of 32: the copy stream fills group slots as soon as compute frees them; each MoE layer runs its resident experts
  first, then each group after its copy lands. Buffers only the retired attention paths used were dropped and the
  masked dense attention capped at 4,096 keys (gathered beyond). Residents at 40k context 3,239 → 3,977. 8k prompt
  1,110 → **1,213 tok/s**, 32k **1,092 tok/s**; decode 24.9 / 26.7 tok/s at 8k / 32k.
- KL rose to 0.37-0.39: the f16 copies of the F32 router / indexer weights (exact as weights, but with f16 activations)
  flip 3-6 routes per layer on identical input (`HY4_PF_CHECK`; 0 before). `HY4_PF_F32=1` gave 0.247. Replaced by an
  exact f32 tiled GEMM (`hy_sgemm`, 64 × 64 tiles) — KL **0.261**, 8k prompt 1,181 tok/s. The f16 copies stay behind
  `HY4_PF_W16=1`.

## H-011 · Serving; an out-of-bounds write since H-010 found by compute-sanitizer (2026-11-20)
- Serving: the serve SDK got a Hy4 dialect (parser markup `<think:opensource>` / `<tool_call:opensource>NAME<arg_key…>`,
  end-of-turn ids `<｜hy_end:opensource｜>` / `<｜hy_EOT｜>`, `reasoning_effort` mapped to Hy4's high | max | no_think,
  open-reasoning detection), chosen per process from the tokenizer; Qwen unchanged (15 tests pass). `vene-hy4-cuda
  serve` (Backend: step / prefill / restore with a ring-safe prefix rollback), `configs/shell-vene-hy4.toml`.
- The first served request failed (CUDA illegal address at 256k context). compute-sanitizer: `hy_to_f16` wrote the
  attention output (S × h × 512 halves) into `p16`, sized for the masked-attention probabilities — too small since
  H-010 capped DENSE_MAX at 4,096. It overran silently at ≤ 128k (KL unaffected: 0.261 before and after). Own buffer
  `o16`; sanitizer clean on a 4,500-token prompt at 262k.
- At max context 262,144 (served configuration): 8k prompt 1,177 tok/s, 32k 1,046; decode 26.6 / 26.0 tok/s.

## H-012 · Constrained decoding in the Hy4 dialect; serve matrix all pass (2026-11-20)
- `constrain.rs` picks Hy4 markup when the tokenizer has `</think:opensource>`: calls are
  `<tool_calls:opensource>` (`<tool_call:opensource>`NAME (`<arg_key>`k`</arg_key><arg_value>`v`</arg_value>`)*
  `</tool_call:opensource>`)+ `</tool_calls:opensource>`, every marker one token; string values plain `/(.|\n)*/` up to
  the closing token (a `[lazy]` regex there trips llguidance's `has_lowest_match` assertion). `tool_choice: none` bans
  both call-start tokens. Real-tokenizer test (`BESPOKE_TEST_TOKENIZER_HY4`) added; Qwen grammar unchanged.
- First run: thinking + `tool_choice: required` hit max_tokens with no call. The model closed its reasoning and, not
  wanting to call, spent 370 tokens on the unbounded `ws` gap (newlines). Hy4's template has no gap: `ws` is
  `[ \n]{0,2}` for Hy4, which forces the call. `tools/serve_matrix.py` (Qwen-only template checks generalized): **all
  pass** on the served Hy4 core.

## H-013 · Decode misses: VRAM lending (kept), CPU pinning (kept), pre-gating prefetch (rejected) (2026-11-20)
- Counters in `hy_plan2` (bench prints hit rate per pick, misses, CPU share). At 8k context: 4,059 residents, hit 0.725,
  180 misses per token (≈ 520 MB). nsys: GPU work ≈ 15 ms per token (Q8_0 GEMVs 9.3, plan 1.3, rest 4-5), misses ≈ 16 ms
  on top, serially — host DRAM (~40 GB/s, PCIe + CPU tier) is the limit; the fetch kernel already runs PCIe at ~22 GB/s
  (grid / ILP variants: no change).
- CPU tier pinned one participant per physical core by default (`distinct_core_cpus`): unpinned runs were bimodal
  (119 vs 155-190 µs per expert). The owner's desktop load still adds noise: A/B runs interleaved and repeated.
- **VRAM lending (`HY4_LEND`, default on):** the prompt path's buffers come from one 3.7 GB arena; between prompts it holds
  31 extra cache slots per MoE layer (emptied + cleared before each prompt, refilled by admission). Residents 4,059 →
  5,330, hit 0.741 → 0.789, decode −3.7 / −4.0 ms in interleaved pairs; KL vs Maya 0.1206 vs 0.1200 (2 chunks).
- **Pre-gating prefetch (rejected, removed after 6252634):** layer L+1's router on layer L's FFN input; recall ~10 % at
  60 % precision (top-4 picks), 40 % at 35 % (all 16); the prediction costs 1.1 ms/token; net 0.97×.
- Decode now 31.0 ms/token (32.3 tok/s) with a noisy CPU, ~28-29 ms quiet.

## H-014 · CPU-tier pipe chunks for 1536² experts (kept); dropping low-weight misses (rejected) (2026-11-20)
- `bespoke_cpu::gguf::set_pipe_chunks` (default Flash Next's 4 / 256, unchanged there); Hy4 sets gate/up 8 units, down
  96 rows: cpu_gguf_bench BENCH_HY4 111 → 102 µs per expert at 5 pinned threads. The kernel is compute-bound (1 thread
  441 µs = 6 GB/s per core; 2 / 5 threads 241 / 102 µs).
- `HY4_SKIP_W` (off): missed experts with routing weight below w (weights sum to 3.998) get no fetch / CPU work.
  Skipped picks per token / decode ms / KL vs Maya (2 chunks, base 0.120): 0.12 → 13.8 / −1 / 0.144; 0.16 → 54.6 / −3.5 /
  0.177; 0.20 → 119 / −5 / 0.304 (median KL 0.0048 → 0.0082 / 0.0138). Too lossy for the gain; stays off.

## H-015 · KL against a BF16 reference; the Engram gate's key / query norm eps (2026-11-20)
- Reference: `hy4flash-bf16-base.kld` (huggingface jesdga/basalt-kld-bases; Tencent's BF16 checkpoint through llama.cpp
  0a054d0b0 `llama-perplexity`, wikitext-2, 100 × 512 tokens, rows 256-510, BOS at position 0; its Engram key/query norm
  eps patched to vLLM's), in `/mnt/barbara/bespoke/refs/hy4/`. Our `kld` reads it as is (base = reference).
- vLLM's Engram gate norms (`norm_key`, `norm_query`) are `nn.RMSNorm` without an eps → the activation dtype's machine eps,
  BF16's 0.0078125 in the release; the lookup and value norms set FP32's explicitly. Maya (and we, copying it) used FP32's
  for all. Every other norm in vLLM's Hy4 sets its eps explicitly and matches ours.
- KL vs the BF16 base (25,500 rows): ours FP32 eps **0.958** (top-1 73.9 %, PPL 19.42); ours BF16 key/query eps **0.454**
  (top-1 80.5 %, PPL 20.21); Maya-hy4 (FP32) **0.965** (73.6 %, PPL 19.37); reference PPL 18.57. Default now BF16's
  (`HY4_ENGRAM_EPS_QK` overrides). Calibration: AtomicChat's llama.cpp Q8_0 vs their BF16 base scores 0.136 (4096-token
  chunks) — the model is unusually sensitive. The remaining 0.45 is not explained yet (llama.cpp port vs ours).

## H-016 · Other publishers' quants on our engine, KL vs the BF16 base (2026-11-20)
- Loader: Q3_K / Q4_K / Q5_K / Q6_K experts through generic float kernels (`hy_moe_{gu,dn}_f_*`, Q3_K deq8 checked
  exact against gguf-py), IQ4_NL Engram rows (slots of 96 B, file stride 54 B), BF16 / F16 heads; prompt path and CPU
  tier stay Maya-M-only (these run through the token windows). Xylolabs' Engram file is byte-identical to Maya-M's
  shard 2 (first 1 GiB compared; both converted from Tencent's FP8 release), so only their trunk was downloaded
  (`/mnt/barbara/bespoke/models/Hy4-flash-Xylolabs-Q3_K_M/`, loaded with Maya's shard 2).
- Wikitext-2, 100 × 512, 25,500 rows, BF16 Engram key/query eps:

| Quant | Trunk | Experts | KL | top-1 | PPL (ref 18.57) |
|---|---|---|---|---|---|
| Maya-M (IQ3_XXS + IQ4_XS ×7) | 68.4 GB | 60.6 GB | 0.454 (token path only: 0.456) | 80.5 % | 20.21 |
| nace-ai Q3_K_M (Q3_K, from FP8, imatrix) | 71.9 GB | 63.8 GB | 0.488 | 79.8 % | 16.35 |
| Xylolabs Q3_K_M (gate/up Q3_K, down Q4_K ×40 + Q5_K ×1, from BF16, imatrix) | 78.6 GB | 70.6 GB | **0.397** | **82.6 %** | 16.91 |

- Residents at 8k context without the prompt arena: Maya-M 5,330, Xylolabs 4,510 (−15 %), each miss +16 % bytes.

## H-017 · Correctness audit against Tencent's own reference; the Engram norm eps is the open question (2026-11-24)
- References read: Tencent's eager Transformers implementation (huggingface/transformers PR 50903, the one the
  checkpoint's finetune README requires: `modeling_hy_v4_flash.py`) and vLLM main `hy_v4_flash` (e4ac61ae4, 2026-11-24).
- Checked equal to ours (no bug found): checkpoint → GGUF tensor mapping incl. the sandwich norms (post_proj_norm →
  post_attention_norm, post_attention_layernorm → ffn_norm, combine_output_norm / post_fc2_norm → post_ffw_norm); iHC
  pre / post / head (norm eps 1e-5, magnitude 2, hc_eps); embedding broadcast to 4 streams; interleaved RoPE on the
  trailing 64 dims (main and indexer), bases 1e7 / 1e4; MLA scale 256^-0.5; sinks; sigmoid output gate; SWA window 512
  keys incl. self; compressed indexer (dense ≤ 2,048 keys, else the 511 best complete groups + the own group; pooling
  softmax over 4 slots + APE, key_norm, RoPE at the group's first position; head weights · 16^-0.5 · 128^-0.5; relu);
  router (sigmoid, bias for choice only, normalized, × 3.998); routed clamp only (gate ≤ 10, |up| ≤ 10); latent MoE
  order (experts → routed_up → + shared → combine norm); Engram placement (before the layer's attention HC, layers
  1 / 11 / 21 / 31 = config ids − 1), hash (pad for history before the start), no dead tokens in the map (special
  tokens get lookups), stored rows unscaled FP8 (absmax 448 each; the lookup norm is scale-free, its eps moot).
- **Open: the eps of the Engram gate / value norms.** Tencent's eager code uses bare `nn.RMSNorm` for all four Engram
  norms (lookup, key, query, value) on BF16 activations → BF16's eps 0.0078125 for key, query and value. vLLM: bare
  `nn.RMSNorm` for key / query until 1bdc43740, FP32's eps everywhere since e4ac61ae4 (its new test asserts FP32's).
  Ours since H-015: key / query BF16's, value FP32's — a mix neither reference uses. H-015 picked BF16 key / query by KL
  against a llama.cpp BF16 base patched the same way (circular); its perplexity went the other way (19.42 → 20.21).
- New toggle `HY4_ENGRAM_EPS_V` (default FP32's, unchanged). To measure when the GPU is free: KL / PPL for (FP32 all),
  (QK BF16, V FP32: current), (QK + V BF16: Tencent eager) on wikitext and a chat / tool sample.

## H-018 · The Engram gate eps settled against an independent BF16 reference: FP32's (H-015 reverted) (2026-11-24)
- Reference: Grawnch/Hy4-Flash-BF16-Reference-Logits (pure-BF16 teacher, FP32-exact factorization: final hidden states
  · the BF16 head; not llama.cpp). Converted to our `kld` layout (`refs/hy4/grawnch/conv.py`): `grawnch-2k.kld` (8 ×
  2,048: WikiText-2 prose ×2, held-out code ×2, self-generated math / code ×4) and `grawnch-8k.kld` (2 × 8,192
  WikiText-2, indexer active). Scored: each chunk's second half.
- Maya-M, Engram key/query/value eps (KL mean / median / top-1):

| eps (QK, V) | 2k | 8k |
|---|---|---|
| FP32, FP32 (vLLM e4ac61ae4) | **0.545** / 0.0069 / 84.4 % | **0.573** / 0.071 / 78.8 % |
| BF16, FP32 (H-015) | 1.416 / 0.0155 / 77.8 % | 1.508 / 0.146 / 70.5 % |
| BF16, BF16 (Tencent eager, literal) | 1.418 / 0.0148 / 77.6 % | — |

  Against the llama.cpp base (patched to BF16 QK) the order is reversed (0.962 vs 0.454): that base shares the
  assumption, so H-015's test was circular. Default back to FP32's.
- The remaining mean is a tail (p99 11, max 32): 247 of 8,184 rows have KL > 5 (spread over all chunks, most in code).
  On those rows our argmax is the actual next token 57 times, the reference's 24 times; per-chunk next-token top-1 is
  equal (ours 0.479 / ref 0.479 …). The reference's own metadata reports batch-invariance cos 0.975. Read: the tail is
  mostly the reference's, not a defect here.

## H-019 · Xylolabs IQ4_XS as the served quant; decode / prefill retuned for it; slot address tables + KV-tail lending (2026-11-24)
- **Quant:** Xylolabs `Hy4-flash-IQ4_XS-E4` trunk (86.9 GB: all experts IQ4_XS, trunk Q8_0, F16 head, Q8_0 indexer q/k)
  with Maya-M's FP8 Engram shard (`/mnt/barbara/bespoke/models/Hy4-flash-Xylolabs-IQ4_XS/`, tokenizer files linked).
  KL vs Grawnch BF16 (FP32 eps): 2k **0.362** (median 0.0027, top-1 88.3 %) / 8k **0.362** (median 0.027, 84.6 %) — Maya-M
  0.545 / 0.573. Expert store 78.9 GB pinned. Prompt path: Q8_0 indexer projections now go through the Q8_0 GEMM.
- **Decode on IQ4_XS** (bench, 8k depth, 262k max ctx): 53.8 → ~41 ms with the old split; profile: `hy_fetch` ~22 ms of a
  token (zero-copy at ~12-17 GB/s), dense GEMVs 8.5 ms. CPU-tier microbench (cpu_gguf_bench BENCH_TY=iq4_xs): IQ4_XS
  102 µs per expert at 5 threads (IQ3_XXS 111) — in-engine 136-230 µs (DRAM shared with the fetches). Sweep: 5 threads
  (6 collapses, 247 ms/token: the main thread is starved), PCIE_FRAC 0.35-0.45 ≈ 41.0-41.6 ms; 0.6 / 4 threads 43.3.
- **Slot address tables:** every cache slot's address from a per-layer device table (`hy_slot_addr` reads it; the prompt
  path's residents too) — slots no longer need to be contiguous.
- **KV-tail lending** (`HY4_KV_LEND_FROM`, default 65,536): the 12 sparse layers' latent rows past that position hold
  expert slots (10 per MoE layer at 262k: 3,403 → 3,813 residents); returned (emptied, left out of the cache, graphs
  rebuilt) when a sequence nears it, lent again after a reset. Decode 40.8 → 39.8 ms (hit 0.661 → 0.682), both pairs.
- Rejected: greedy per-layer slot allocation from the profile (static hit 0.464 vs 0.465 even); huge pages (Flash Next:
  DRAM-bound); `hy_fetch` 4-way unrolled loads alone (noise); prompt lookup drafts (neutral, kept behind BESPOKE_LOOKUP=1).
- `HY4_FETCH_BX` (blocks per zero-copy job): 128 vs 32: 37.5 → 36.9 ms; PCIe-only 51.9 → 47.3.

## H-020 · DMA fetch tier (2026-11-24)
- `HY4_DMA=1`: after a layer's plan, `hy_dma_post` writes its fetch jobs to mapped host memory; the `hy4-dma` thread issues
  them as `cuMemcpyHtoDAsync` on its own stream plus a 4-byte copy of the post's sequence into a device flag;
  `hy_dma_wait` replaces `hy_fetch`. Greedy output bit-identical to zero-copy. Decode 38.3-39.6 → **36.2-38.2 ms**
  (PCIe 0.4); PCIe-only 47.3 → 45.8. Raw H2D on this box: 24.2 GB/s (2 GiB), 23.0 (4 MiB), 24.0 random 3.76 MB blobs
  in a 48 GiB pinned region — decode's per-layer fetches stay ~17.5 GB/s (latency per layer, DRAM shared with the CPU).

## H-021 · Prefill: 16k chunks, tensor-core indexer scores (2026-11-24)
- `HY4_PF_CHUNK=16384` (residents unchanged, the arena is lent): 8k 858 → **1,149 tok/s**, 32k 830 → 1,124; safe for
  the SWA ring (keys written per 1,024-token sub-batch). 8k profile: compute-bound (expert GEMMs ~45 TFLOP/s, 28 %; dense
  hg7 21 %); staging copies run at 24 GB/s and hide; GPU idle ~1.1 s of 7.1 s, mostly Engram reads (272 + 206 ms).
- `hy_ix_score_tc` (WMMA, 6 queries × 64 groups a block, the 16 heads' ReLU-weighted sum fused): KL equal (8k ref
  0.401 → 0.396), 32k 1,124 → 1,154, **128k 959 → 1,028 tok/s**. Default (HY4_IX_TC=0: the f32 kernel).
- Rejected: dense attention over each micro-batch's union of selected keys (union 5k keys at 8k, 12k at 32k per 64
  queries: 2.5-6× the gathered work); `hy_hc_part8_m8` and the hg7 256-tile threshold (noise at 32k).

## H-022 · Next-layer expert prediction on Hy4: in-domain looks great, cross-domain does not (2026-11-24)
- Data: `HY4_DUMP_RT` over grawnch-2k (16,376 tokens × 41 layers: FFN inputs, attention inputs, routed ids),
  `/mnt/barbara/bespoke/sim/hy4/rt/`. Scripts `tools/hy4/rt_analyze.py`, `rt_analyze2.py`; results in
  `docs/research/hy4-routing-prediction-*.txt`. Papers: `docs/research/moe-speculation-papers.md`.
- Recall@16 of layer L+1's 16 experts from layer L's FFN input. Split by last quarter (test = chunks 6-7, in-domain):
  Fate (frozen next router) 0.573, attention-input router 0.496, MLP 3072→1024→512 (ProMoE) **0.876** (@32 0.947).
- **Cross-domain split** (train prose + math, test held-out code): Fate **0.542** (@32 0.696); MLP 1024 0.389, MLP 256
  0.367; router prior + low-rank residual (SpecPrefetch / PROBE style) 0.46 (r16) / 0.45 (r64); previous layer's experts
  → next (affinity) 0.312. Two layers ahead: Fate 0.442, low-rank 0.436, MLP 0.360.
- Read: with ~12k training tokens the learned predictors memorise the domain; the papers train on millions of routing
  samples. The frozen-router heuristic generalises but at 54 % @16 / 70 % @32 a prefetch would waste most of the
  bandwidth it uses (precision @32 ~35 %).
- Also found: the DMA fetch tier (H-020) deadlocks with HY4_GRAPHS=0 (eager); graphs (served) are fine. To fix.

## H-023 · Idle spinning removed; one DMA poller (2026-11-24)
- An idle server had six threads at ~91 % CPU (the DMA poller, the CPU tier's coordinator and its 4 pool workers); a
  co-scheduled CPU benchmark ran 1.9× slower. `bespoke_cpu` doze mode (opt-in; Flash Next keeps pure spinning): the
  engine stamps "awake" every window (1 s span); idle participants spin while awake, else park until the next stamp (no
  lost wake-ups: announce, re-check). Two broken versions on the way (a clock read per poll; a 50 ms span stamped per
  forward — threads parked mid-token, means 130-147 ms with medians 43). Final: idle server 0 % CPU; the IQ4_XS CPU
  kernel standalone with the server up 98-100 µs (= without); decode unchanged (3 interleaved pairs 35.7-36.0 ms).
- The DMA posts were polled by the CPU tier's thread for a while (H-023), back on their own thread in H-026.

## H-024 · Decode noise explained: the main thread on a tier CPU; RAM bandwidth is the miss ceiling (2026-11-24)
- RAM: 4 × 32 GB DDR4-2666 dual-rank, 2 per channel. CPU expert kernel alone 100 µs per 3.76 MB expert ≈ 37 GB/s (the
  practical bus limit); with a saturating H2D copy 297 µs (CPU ~13 GB/s + DMA 24 GB/s): misses share one ~37 GB/s bus,
  whichever path serves them. Without DMA traffic the in-engine kernel runs at 103-106 µs (= standalone).
- Fresh-process benches swung 35-44 ms per token. Long-lived servers are stable to ~2 % per request
  (`tools/hy4/bench_server.py`: ABAB arms, warm-up, identical greedy requests, a /proc/vmstat + GPU monitor). The slow
  instances had their main thread on one of the CPU tier's pinned CPUs (2, 4, 6, 8, 10): it time-shared with a
  spinning participant for the process's life. Not: swap / reclaim (quiet during decode), power limits (unlimited,
  4 GHz), IOMMU (off), DIMM layout (symmetric), the GPU's poll interval (~2 %).
- Fix: `Model::load` restricts the main thread (and what it spawns) to the other CPUs. A/A/A × 2: all six instances
  36.4-36.5 ms median (max 37.0).

## H-025 · Next-layer expert prefetch (2026-11-24)
- `HY4_PF_NEXT=budget` (`HY4_PF_TOPM` candidates): after layer L's plan, L+1's router on L's FFN input; up to `budget`
  confident non-resident picks admitted into L+1's cache (the planner's victim rule, +1 for the expected pick, slot
  stamped) and copied on a prefetch channel behind L's fetches; `hy_pf_wait` before L+1's experts. Bit-identical output
  (CPU tier off). Harness: base 36.72, budget 1 36.11, budget 2 35.50 ms. Counters: budget 2 → 24 prefetched / token,
  misses 165 → 145 (82 % used); budget 4 / top-8 → 61, misses 125 (66 % used), only −1.4 ms: the copies queue FIFO
  behind L's own fetches and then delay L+1's.

## H-026 · Prefetch copies at low priority; own-layer prefetch rejected (2026-11-24)
- Prefetch copies chunked (512 KB) on their own stream, one in flight, issued only while the fetch stream is idle; the
  DMA thread back on its own CPU (1; the main thread kept off it) since the CPU tier's thread cannot pump while it
  computes; one landed flag per layer. Output bit-identical (CPU tier off: base / next / self md5 equal).
- Harness: base 36.41; next-layer budget 2 **34.68** (was 35.50 FIFO); own-layer from the attention input
  (`HY4_PF_MODE=self`, top-2 precision 87 % offline) budget 2 36.71, budget 4 39.08 — the layer's plan follows ~0.2 ms
  later, its fetches pre-empt the prefetch, and the layer then waits for it. Next-layer budget 2 / 3 / 4: 34.87 /
  35.02 / 35.04 (plateau). Served: `HY4_PF_NEXT=2`.
