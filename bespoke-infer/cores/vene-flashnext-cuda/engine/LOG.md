# LOG: cuda (EXL3 kernels on sm_86)

> Progress artifact (DESIGN §5.4a). Append-only.

## Summary of closed paths

None.

---

## L-001 · Plain EXL3 reconstruct + reference matvec vs the CPU decoder

- **Date:** 2026-11-06
- **Change:** First kernels: `exl3_reconstruct` (one block per tile, one thread per trellis step, any K incl.
  half-integer, all three codebooks), `hadamard128_f32`, `gemm_f16w_naive`. Loaded via cudarc from nvcc cubins.
- **Hypothesis:** reconstruct is bit-identical to the CPU LUT decoder; matvec equal up to f32 rounding.
- **Setup:** `vene` RTX 3090 (280 W), CUDA 13.2, driver 610.57; pinned quant shards 1–3; commit 3019bb6.
- **Result:** 0 mismatching f16 values out of 78.6 M across 7 tensors (K = 7 dense / attention / indexer, K = 4
  experts in layer 1). Matvec relative error 2.2e-7 … 3.5e-7 vs the CPU reference.
- **Verdict:** ADOPTED (as the GPU correctness reference; speed not measured, these kernels are not meant to be fast)
- **Why:** bit-exact decode; matvec error is f32 accumulation order.
- **Reopen if:** never; tuned kernels are new entries tested against this one.
- **Commit:** 3019bb6

## L-002 · GPU engine v0 (plain kernels, token by token) vs the CPU reference

- **Date:** 2026-11-06
- **Change:** `flashnext::Engine`: every op as a plain kernel (`kernels/flashnext.cu`): EXL3 GEMV decoding on the
  fly (one block per 16-column tile column), Hadamard stages, dense f16/bf16 GEMV (warp per row), grouped RMSNorm,
  HC mix/inject, conv4 with rolling state, GDN recurrent step (block per value head), attention prep (norm + RoPE +
  KV write), attention over selected positions, QSA indexer + threshold top-k selection, router softmax/top-10, PLE
  gate + dilated conv with history. Non-expert weights uploaded once; experts uploaded on first use into a FIFO VRAM
  cache (12 GB). One `step()` per token: the decode path and all state handling are exercised.
- **Hypothesis:** equal to the CPU reference up to f32 rounding.
- **Setup:** `vene` 3090 at 280 W, commit after 3bb0c42 (`run_gpu_forward.sh arithmetic_65,en_prose_129`).
- **Result:** vs CPU reference: mean KL 2.0e-12, max 1.3e-11, EAR 0.9999993, top-1 1.000; max |logit diff| 3.2e-5
  (logit RMS 2.49). vs BF16 references: identical to the CPU reference to 6 digits (KL 0.0415, top-1 0.853,
  EAR 0.916). Speed: 1.77 t/s (55 + 129 tokens, cold expert cache).
- **Verdict:** ADOPTED (correct baseline engine for speed work)
- **Why:** agreement is f32 rounding level.
- **Reopen if:** never; faster versions are new entries checked against this one.
- **Commit:** (this commit)

## L-003 · Speed round 1: from 1.77 to 26.4 t/s decode (en_prose_129, warm-ish cache)

- **Date:** 2026-11-06
- **Change / result, in order** (BESPOKE_PROF per-category timing; every step re-checked vs the CPU reference:
  KL 0.000000, top-1 1.000, unchanged fidelity vs BF16):

  | step | change | t/s | finding |
  |---|---|---|---|
  | a | profiling | 1.70 | embedding lookup 426 ms/token |
  | b | `row_f32` decodes one row instead of copying the misaligned 1.27 GB table | 6.19 | MoE 100 ms + expert upload 38 ms |
  | c | experts in 50.8 GiB pinned device-mapped host memory, batched MoE kernels (zero-copy reads) | 7.29 | zero-copy u16 reads over PCIe are slow |
  | d | VRAM expert cache, 7,525 slots × 2.36 MiB (17.4 GiB), DMA miss copies, decayed-frequency eviction | 11.95 | hit rate 77.5 % (55 tok) → 85.5 % (129 tok) |
  | e | warp-cooperative EXL3 GEMV (coalesced u32 tile loads, shuffled windows, 2 accumulators/lane) for all linears | 8.92 → 11.22 | first version recomputed step windows per tile; hoisted → small gain only |
  | f | O(log n) cache bookkeeping (lazy decay in time-invariant units) | 12.56 | not the bottleneck |
  | g | split MoE profile | — | **router top-k 42 ms/token** (serial loop on one thread) |
  | h | parallel top-k (10 block-argmax rounds) | **26.40** (unprofiled; 25.5 profiled) | |

- **Profile at h (ms/token):** GDN 8.9, MoE compute 9.9, HC 6.7, miss copies 6.0, attention 4.1, other 3.2,
  head 1.9, routing 1.6.
- **Verdict:** ADOPTED (all steps)
- **Next:** dense descriptors built once on the device (each EXL3 call currently does a synchronous pageable H2D
  copy), preallocated scratch instead of per-call allocations, then fusion and a CUDA graph.
- **Reopen if:** —
- **Commit:** see git log 2026-11-06 ("Router: parallel top-k")

## L-004 · Speed round 2: 26.4 → 39.4 t/s (sql_code_1025, 1,025 tokens; short cases 36.4 t/s)

- **Date:** 2026-11-07
- **Changes and measurements** (W = sql_code_1025 unless noted):

  | step | change | t/s | finding |
  |---|---|---|---|
  | a | device-resident dense descriptors, pinned MoE descriptor ring, uninitialized temporaries | 28.5 (short) | fewer sync copies |
  | b | device-side residency table + descriptor build, zero-copy misses, cache update between tokens (no per-layer sync) | 26.7 (short) | misses now cross PCIe twice (zero-copy + admission) |
  | c | GEMV v3: 3 shuffles per tile, next-tile prefetch | 29.6 (short) | only −16 % GEMV time; Nsight: GEMV 68 % of GPU time, dense at ~400 GB/s, MoE PCIe-bound on misses |
  | d | dense GEMV v2 (16-byte loads, block-per-row for few long rows) | 31.6 (short) | |
  | e | first long run | 27.8 | attention grew with context (per-key block reductions); admissions 5.2 ms/token |
  | f | split-K flash-decoding attention (64-key chunks, in-order merge), parallel QSA scoring past the budget | 32.0 (short) | |
  | g | admission cap per token (BESPOKE_ADMIT), sweep 16/32/96 → 30.2/31.3/31.5 | 31.5 | cap barely matters; default 64 |
  | h | misses staged into VRAM by a device copy kernel (16-byte loads), admissions D2D from staging | 32.8 | staging runs at ~27.7 GB/s (PCIe limit) |
  | i | **GEMV v4 (mul1): pairwise half2 decode, half2 accumulation within a tile, f32 across tiles** | **39.4** | short cases 36.4 |

- **Fidelity:** unchanged through a–h (bit-for-bit vs the CPU reference). With v4: vs BF16 references, W KL 0.1157
  (was 0.1161), p99 1.29 (was 1.85), top-1 0.904; short cases KL 0.0405 (was 0.0415). **vs the exact CPU reference KL
  0.0032, top-1 0.973:** half-precision rounding inside tiles flips some MoE routing decisions; the divergence is
  the noise-floor effect (CARRYOVER R3), not a loss: fidelity vs BF16 is equal or better. Still deterministic. The
  exact path stays selectable (BESPOKE_GEMV=3) as the ledger's off state.
- **Held-out read:** sql_code_1025 (logged in oracle-sets/held-out-reads.log).
- **Verdict:** ADOPTED (all), v4 as default.
- **Next:** remaining gaps (host launch overhead ~6 ms/token: CUDA graph), dense f16 GEMV (HC weights 1.26 GB/token),
  GDN and HC fusion, router.
- **Commit:** see git log 2026-11-07 ("EXL3 GEMV v4")

## L-005 · First runs after VENE's return: CUDA graph, prefill bugs, QSA past 2,048 tokens

- **Date:** 2026-11-07
- **Setup:** `vene`, tune cases only (arithmetic_65, en_prose_129, wiki2_r0..9), CPU reference run `ref-short2`.
- **CUDA graph decode (written in the outage):** logits bit-identical with `BESPOKE_GRAPH=0`; en_prose_129
  37.3 → 40.3 t/s, arithmetic_65 27.3 → 28.6 t/s. Fidelity vs BF16 KL 0.0405 (CPU ref 0.0415). ADOPTED.
- **Batched prefill (written in the outage), bugs found and fixed:**
  1. First run: KL 7 vs everything. `BESPOKE_LAYERS=n` (debug limit, decode and prefill) showed the mismatch
     already at 0 layers; `gpu-selftest` (prefill primitives vs the decode path on random rows) isolated
     `gated_residual_rows`: the row RMSNorm indexed the weight by `g * group` with g over rows × streams, reading
     past the `hc × h` weight for every row after the first. Fix: weight groups repeat (`g % wgroups`).
     After: every primitive within f16-input precision (≈2e-4), prefill vs decode KL 0 for 0–8 layers.
  2. 4,096 tokens: illegal address in `qsa_select_rows` (compute-sanitizer). The top-k threshold search
     computed `hi - lo + 1` in 32 bits — 0 on the first step — so it never moved, every block was selected and the
     selection overran its buffer. **The decode kernel `qsa_select` had the same bug**: decode past 2,048 tokens
     (QSA sparse) was wrong too; it had only been run on ≤ 1,025 tokens. Fix: 64-bit midpoint, both kernels.
- **Result:** prefill fidelity vs BF16 on short cases 0.0408 (decode 0.0405). wiki2_r0 (2,103 tokens, crosses
  the QSA budget): decode 0.1051, prefill 0.1123; past position 2,048 both ≈ 0.09 (sparse path consistent).
  Prefill speed: 2,103 tokens 190 t/s, 4,096 tokens 212 t/s (U=1024; U=2048 runs out of memory) vs 44 t/s token
  by token. M0 wants ≥ 500.
- **Finding (oracle):** prefill and decode drift apart with depth (no single bad layer; KL 2e-4 at 18 layers,
  7e-3 at 48 on 512 tokens) and in bursts at specific positions (near-tie routing flips that the recurrent state
  carries forward). A dense GEMM with f32 activations matches the decode path to 1e-6 per op yet scores *worse*
  vs BF16 on wiki2_r0 (0.143 vs 0.112) — a single long case is too noisy to rank numerically close variants.
  Comparisons need the 10 wiki2 cases at least (running).
- **Commits:** 0c5f… (debug limit), selftest, RMSNorm fix, QSA fix, dense f32 toggle.
- **Addendum (10 wiki2 cases, 21,030 positions):** decode KL 0.0716, prefill (f16 dense) 0.0739, prefill (f32
  dense) 0.0766. f32 activations are consistently *further* from the BF16 references — plausibly because the
  references were computed by exllamav3 with f16 activations. Default back to f16 (tensor cores);
  `BESPOKE_PF_DENSE=f32` keeps the CUDA-core path.

## L-006 · Prefill speed: 212 → 597 t/s at 4,096 tokens

- **Date:** 2026-11-07
- **Setup:** vene; `design_4096` (DESIGN.md tokens, 8 scored positions) and `w2103` (wiki2_r1 tokens, last
  position); `BESPOKE_MARGIN_MIB=3072` (expert cache 15.6 GiB instead of 17.1) for 4,096-token passes.
- **Steps (t/s at 2,103 / 4,096 tokens):**
  | change | 2,103 | 4,096 |
  |---|---|---|
  | start (after the fixes of L-005) | 197 | 212 |
  | dense GEMM v2: coalesced weight loads, split-K + deterministic reduce | 220 | — |
  | expert staging double-buffered on the copy stream | 248 | — |
  | layer-major passes (each layer's MoE once per pass; experts cross PCIe once) | 331 | 353 |
  | GDN scan column-parallel (state in registers, 4× the blocks) + gated-norm kernel | 349 | 364 |
  | attention GQA-shared (K/V read once for the 12 query heads, online softmax) | 337 | 384 |
  | timing fix: logits only at scored positions (`prefill_at`) | — | **597** |
  The last row is a measurement fix: `--prefill` used to run the 248k-vocab head over every row and copy 4 GB
  of logits back. Serving always computed the last row only.
- **Fidelity:** short cases vs BF16 KL 0.0395 (decode 0.0405); GDN and attention rewrites vs the previous
  kernels KL 1.9e-4 / 8.6e-5 at the last position (summation order).
- **Profile at 4,096 (before the timing fix):** mixers 4.35 s, MoE 3.32 s. Kernels: dense EXL3 GEMM 2.26 s,
  grouped expert GEMM 1.68 s, attention 1.71 → ~0.6 s, dense GEMM 1.19 s.
- **Verdict:** ADOPTED (all; old paths behind BESPOKE_PF_PASS=0, BESPOKE_PF_GDN=1, BESPOKE_PF_ATTN=1,
  BESPOKE_PF_DENSE=v1). M0 prefill bar (≥ 500) met at 4k; Strata's ~1,130–1,260 not yet.
- **Next:** EXL3 GEMMs (dense and grouped) on tensor cores at a higher fraction of peak; the expert cache vs
  prefill memory trade (margin) as a bundle parameter.

## L-007 · MTP layer on the decode path; teacher-forced acceptance

- **Date:** 2026-11-07
- **Change:** `BESPOKE_MTP=1` loads the checkpoint's MTP layer as layer index 48 (expert store +1 GB pinned,
  expert cache and routing tables cover it; its own attention KV + QSA indexer). `Engine::mtp_step(next)`:
  e2 = fc_embedding(RMSNorm₁₊w(embed(next))); per stream s: R_s = fc_hidden(hn_s) + e2 with hn = RMSNorm₁₊w of the
  step's final 4-stream hidden state (one RMS over 10,240, or per stream with `BESPOKE_MTP_HNORM=stream`); then
  attention HC + attention (its own K/V at the step's position) + MoE HC + MoE (512 experts, top-10) + its own
  mixer + the shared head. The forward was read from Strata (MIT, src/core/mtp.cpp; NOTICE). The main step's
  cache update skips the MTP layer; the MTP step updates only its layer.
- **Setup:** `gpu-mtp-eval`: decode over a case, at each position the draft for t+2 from (hidden_t, true token
  t+1); acceptance = draft == the main model's argmax at t+2 (greedy). en_prose_129, arithmetic_65, wiki2_r0
  (first 256 positions), 436 drafts.
- **Result:** acceptance 0.638 (one RMS) / 0.661 (per stream); wiki2 0.71, prose 0.55–0.61, arithmetic
  0.51–0.53. vs the text: 0.54. MTP step 1.8–2.6 ms vs main step 24–29 ms.
- **Verdict:** ADOPTED as the drafter (variant left open: per-stream slightly ahead, within noise).
- **Next:** speculation needs a batched decode step (T ≤ 5 rows, every weight read once for all rows); a
  T=2 verify through the prefill path costs more than it saves.

## L-008 · Batched decode step, first cut: correct, but launch-bound

- **Date:** 2026-11-07
- **Change:** `batch_gemv4_rows` + `lin_rows`: the v4 GEMV with T ≤ 8 rows, weights decoded once per tile for all
  rows — bit-identical to per-row `lin` (selftest, T = 2 / 5). `step_multi(tokens)`: prefill row kernels for
  HC / mixers / head, MoE per row through the decode path. `gpu-multi-bench`: step_multi vs sequential steps.
- **Result (wiki2_r0 after a 64-token prefill):** step_multi costs 112 / 116 / 119 / 119 / 129 ms per call for
  T = 1..5 vs 20–35 ms for a (graph-captured) single step — a fixed ~100 ms of host / launch overhead, flat in T.
  KL(sequential || multi) 3e-3 … 1e-2 per row (the prefill row kernels round activations to f16 for the tensor
  cores; the decode GEMV pairs products in half precision — different rounding, compounded over 48 layers).
- **Verdict:** KEEP as the correctness scaffold; not usable for speculation yet.
- **Next:** graph-capturable step_multi (descriptor copies prebuilt per T, inputs through pinned staging, one
  graph per (T, QSA bucket)), `lin_rows` instead of the tensor-core GEMM inside the mixers for T ≤ 8, then the
  speculative loop with GDN-state replay for rejected rows.
- **Addendum:** for T ≤ 8, `exl3_rows` / `dense_rows` now route to the multi-row decode kernels (`lin_rows`, new
  `gemv_rows_vt`: dense weights read once, f32 activations). step_multi 112–129 → **40 / 45 / 51 / 55 / 67 ms**
  for T = 1..5, KL vs sequential steps 5.8e-4 … 9.5e-4 (SPEC gate ≤ 1e-3 met). A warm graph-captured single step
  is ~20–25 ms, so a T = 2 verify (45 ms) does not pay yet: ~20 ms of the T = 1 cost is ungraphed launches and
  small-T inefficiencies (attention runs T × 2 blocks). Next: graph capture / fewer launches, batched MoE.

## L-009 · Graph-captured batched decode step (step_multi2); warm decode 17.4 ms

- **Date:** 2026-11-07
- **Change:** decode attention / GDN / PLE split into projection + per-row cores (`attention_core` with a
  per-row device scalars pointer, `gdn_core`, `ple_core`); `step_multi2(tokens)`: multi-row GEMVs for every
  projection, per-row cores, HC row kernels, MoE per row through the decode path; pinned staging for 8 rows;
  CUDA graph per (T, QSA bucket); shared `cache_update_main`. Multi-row GEMVs instantiated per T at compile
  time (`batch_gemv4_rows_N`, `gemv_rows_vt_N`); T = 1 uses the single-row kernels.
- **Bench fix:** `gpu-multi-bench` now reports a second, warm pass (the first pass measured cold expert caches
  and confounded the T rows).
- **Result (wiki2_r0, positions 64+, warm):** single step **17.4 ms (57 t/s)**; step_multi2 T = 1..5:
  17.9 / 27.4 / 37.8 / 48.0 / 59.4 ms — **bit-identical to sequential steps** for T ≤ 4 (KL 0; T = 5: 7.6e-4).
  ~10 ms per extra row: with one MTP draft (acceptance ~0.66) speculation is break-even (1.66 tokens per
  27.4 + 2 ms vs 17.4 ms per token).
- **Verdict:** ADOPTED (step_multi2 replaces step_multi as the verify step).
- **Next:** the marginal row cost (MoE per row, per-row cores) must fall to ≲ 5 ms: batched MoE over the T rows
  (one routing / staging / descriptor batch), per-row attention / GDN kernels batched into single launches.
  Also: warm decode is ~57 t/s at shallow depth — re-measure M0's decode bar on W1–W5 through the server.

## L-010 · Decode attention GQA-shared; where the decode time goes

- **Date:** 2026-11-07
- **Change:** `attn_partial_gqa`: decode attention partials with one block per (kv head, 64-key chunk), K / V
  read once for the 12 query heads (attn_partial read them 12 times). Default (BESPOKE_ATTN_GQA=0: old).
- **Result:** design_4096 after a 3,900-token prefill: step 24.7 → 24.8 ms, step_multi2 T = 2 36.7 → 36.6 ms —
  neutral at this depth (2,064 selected keys mostly hit L2). Expected to matter at much longer depths.
- **Analysis (for the plan):** the MoE is per token (top-10 of 512; consecutive tokens share few experts), so a
  verify row costs roughly a token's expert traffic (~10–15 ms with misses) and speculation only amortizes the
  dense share (~40 % of a step here): with one MTP draft at ~0.66 acceptance the ceiling is ~1.2×. Expert
  traffic — cache hit rate (misses go over PCIe), expert GEMV efficiency — is the larger lever before MTP pays
  like it does for Strata.
- **Verdict:** ADOPTED (neutral, kept for long contexts).

## L-011 · Decode GEMV bandwidth on real tensors

- **Date:** 2026-11-07
- **Setup:** `BESPOKE_GEMV_BENCH=1 bespoke gpu-selftest`: 100 back-to-back `lin` calls (rot_in + GEMV v4 +
  rot_out) per tensor, trellis bytes / time.
- **Result:** q_proj [2560×12288] 64 µs = 428 GB/s; in_proj_qkv [2560×10240] 50 µs = 463 GB/s; out_proj
  [6144×2560] 39 µs = 357 GB/s; shared expert gate [2560×640] 13 µs = 111 GB/s (launch-bound: 3 tiny
  dispatches); lm_head 1.06 ms = 451 GB/s. ~45–50 % of the 3090's 936 GB/s on large shapes.
- **Use:** per-token traffic ≈ 5.2 GB (dense EXL3 7-bit 2.5, HC f16 1.26, experts 1, head 0.5) → the plain
  decode ceiling is ~125 t/s at 70 % efficiency; see STATUS "Decode risk".

## L-012 · Decode time follows the expert-cache hit rate, not depth

- **Date:** 2026-11-07
- **Setup:** `bespoke gpu-depth` (new): prefill `depth` tokens of design_4096, decode 200, second pass
  reported; BESPOKE_MARGIN_MIB=3072 (cache 15.6 GiB). Also: GEMV v5 (prefetch depth 4) vs v4: no change
  (427–483 GB/s either way) — the GEMV is not limited by loads in flight.
- **Result:**
  | depth | ms/token | hit rate | misses/token |
  |---|---|---|---|
  | 64 | 25.0 | 77.5 % | 108 |
  | 1,024 | 29.7 | 66.5 % | 161 |
  | 2,048 | 27.0 | 75.8 % | 116 |
  | 3,600 | 23.1 | 89.2 % | 52 |
  A miss is a 2.36 MB expert over PCIe (~25 GB/s): 100 misses ≈ 9.4 ms per token, only partly hidden.
  wiki2 (prose) decodes at 88.8 % hits / 17–24 ms; this code/markdown text starts much colder.
- **Conclusion:** the M0 decode bar at depth (W1: 34 t/s at 8.8k) is a cache problem. Levers, in order:
  (1) cache size — the 3 GB prefill margin alone costs ~650 slots (lend cache slots to prefill instead of a
  fixed margin; KV in f16 at long contexts), (2) admission / eviction policy (adapt faster to a new text;
  seed from a routing profile like Strata's `--expert-profile`), (3) MTP: draft routing could prefetch.
- **Verdict:** finding (no code change adopted; v5 kept behind BESPOKE_GEMV=5 for reference).

## L-013 · Expert-cache policy sweep; margin vs prefill pass

- **Date:** 2026-11-07
- **Change:** `BESPOKE_DECAY` (score decay per token, default 0.98; renormalization period scales with it).
- **Result (gpu-depth, design_4096, depths 1,024 / 3,600):**
  - admit 64 / decay 0.98 (default): 29.6 / 22.9 ms, 66.7 / 89.2 % hits. admit 256: same (the cap does not
    bind — candidates must beat the weakest resident). decay 0.9: worse (31.5 / 24.9 ms). admit 512 / decay
    0.95: worse. The cache is capacity-limited (long tail), not policy-limited.
  - Capacity: margin 1,536 MiB + 2,048-token passes vs 3,072 MiB + 4,096: decode 28.6 / 22.6 vs 29.8 / 23.4 ms
    (hits 69.6 / 91.6 vs 66.7 / 89.2 %); prefill (4,096 tokens) 498 vs 592 t/s.
- **Verdict:** policy unchanged; pass size now follows the margin (2,048 at the default 1.5 GB, 4,096 at ≥ 3 GB).
  The margin / pass pair is a bundle parameter for the tuner (decode-heavy vs prefill-heavy workloads).

## L-014 · Hyper-connection matrices in int8 per row — REJECTED (fidelity)

- **Date:** 2026-11-07
- **Change:** `BESPOKE_HC_Q8=1`: HC mixing matrices quantized to int8 with f32 row scales at load (scales appended
  to the buffer; gemv / multi-row / prefill GEMM read them). Halves 1.26 GB of reads per token and frees ~0.6 GB
  of VRAM for the expert cache.
- **Result:** 4 short tune cases: KL 0.0520 → 0.0479, top-1 0.898 → 0.893 (looked neutral). Speed: cache 7,476 →
  7,666 slots, decode at depth 1,024 / 3,600: 28.6 → 27.3 / 22.6 → 21.8 ms (+3–5 %).
  **10 wiki2 cases (21,030 positions): KL 0.0716 → 0.0930 (+30 %), top-1 0.919 → 0.914, EAR 0.919 → 0.912.**
- **Verdict:** REJECTED as a default (toggle kept, off). The 4-case read was misleading — small sets cannot rank
  fidelity changes of this size; use the 10 wiki2 cases.
- **Reopen if:** a finer scheme (per-group scales, or int8 only for the down / inject matrices) holds KL within
  noise on the 10 wiki2 cases.

## L-015 · Attention KV cache in f16

- **Date:** 2026-11-07
- **Change:** K / V caches stored as f16 (decode `attn_prep` / `attn_partial(_gqa)`, prefill `attn_prep_rows` /
  `attn_rows(2)`; 8-value 16-byte vector loads). Halves KV memory: at the server's ctx 32k, 12 layers × 32k × 2 ×
  256 × 2 × 2 B ≈ 0.8 GB freed for the expert cache (~340 slots); at long contexts it also halves attention reads.
- **Result (10 wiki2 cases, 21,030 positions):** KL 0.0716 → 0.0743 (+3.7 %), top-1 0.919 → 0.917, EAR 0.919 →
  0.918. Same size as other benign numeric perturbations on this set (prefill vs decode path: 0.0739).
- **Verdict:** ADOPTED (standard practice — Strata runs fp16 KV; the capacity matters more than 0.003 KL here).
- **Reopen if:** long-context cases (> 32k, W5) show a larger fidelity loss than the wiki2 set.

## L-016 · Speculative decoding end to end (greedy); batched MoE; where the verify cost goes

- **Date:** 2026-11-07
- **Change:** chained MTP drafting (`mtp_step_off`: the MTP layer's output hidden feeds the next draft; p-min gate);
  verify with `step_multi2`; rollback by restoring a device snapshot of the recurrent state (taken inside the graph)
  and replaying the kept rows through the GDN / PLE recurrences from per-row inputs saved during the verify
  (`spec_rollback`); `moe_multi` (one routing / descriptor / staging / GEMV batch for all rows: route_topk and
  moe_build_desc take rows from blockIdx.x, batch_rot_in a row divisor); `gpu-spec-eval` (greedy speculative vs
  plain greedy). Next-layer expert prediction study (`BESPOKE_PREFETCH_EVAL`).
- **Results (wiki2_r0 / design_4096, prompt 512, 256 tokens):**
  - Speculative output **identical** to plain greedy in every run (256/256) — snapshot + replay rollback is exact.
  - k = 1, p-min 0: acceptance 0.69 (wiki2) / 0.72 (code), 1.69 tokens per round; speed 0.95× → **1.03×** with
    moe_multi. k = 3 with p-min 0.5 / 0.8: fewer drafts, 0.86–0.90× (each round pays MTP calls + rollback).
  - step_multi2 with moe_multi: T = 2 / 3 / 4: 26.3 / 34.9 / 43.0 ms (was 27.4 / 37.8 / 48.0); still bit-identical.
  - Phase timing (synchronized, ungraphed): T = 1 → 2: MoE 18.3 → 41.1 ms, attention 8.0 → 12.4, GDN 6.7 → 8.1,
    HC flat. The MoE dominates the extra row, and it is out of proportion to its bytes (experts ~1.1 GB of ~5.2 GB
    per token): ~20 kernels per layer, each a GPU drain.
  - Expert overlap: 5 consecutive tokens use 31.3 distinct experts of 50 per layer (dedup could save ~37 %).
    Next-layer prediction (layer l+1's router on layer l's MoE input): recall 0.645, of misses 0.567.
- **Next:** fewer kernels per token (decode has ~1,500: rot_in / gemv / rot_out ×361, dense GEMV ×460, …) — fuse the
  input rotation into the EXL3 GEMV, then the MoE pipeline; then expert dedup in moe_multi.

## L-017 · Input rotation fused into the EXL3 GEMV — REJECTED

- **Date:** 2026-11-07
- **Change:** `batch_gemv4f`: each GEMV workgroup rotates its 128-aligned k-range of raw x in shared memory (no
  batch_rot_in pass; 361 fewer kernels per token).
- **Result:** gpu-depth (design_4096, depth 1,024, warm): 20.3 → 22.7 ms/token. Every workgroup (768 for q_proj)
  redoes the Hadamard of its range — more than the saved launches. KL on 2 short cases 0.042 → 0.041 (noise).
- **Verdict:** REJECTED (behind BESPOKE_FUSE_ROT=1). Kernel count is better cut where the work is not duplicated:
  the MoE chain and the HC chain.

## L-018 · Elastic expert cache

- **Date:** 2026-11-07
- **Change:** the cache keeps a device slot→address table (moe_build_desc reads it, so graphs survive pool
  changes); after each prefill the free VRAM minus a 512 MB reserve becomes extra slots, evicted and freed
  before the next prefill (`elastic_grow` / `elastic_shrink`; BESPOKE_ELASTIC=0 off).
- **Result (gpu-depth, design_4096):** 7,449 → 7,851 slots; depth 1,024 (cold text) 28.1 → 26.8 ms/token (hit rate
  70.0 → 73.7 %); depth 3,600 (warm) 21.9 → 22.0 ms (hits 91.8 → 92.9 %).
- **Verdict:** ADOPTED (default on).

## L-019 · EXL3 GEMV v9: bit width as a template parameter

- **Date:** 2026-11-07
- **Finding first:** a load-only twin of the GEMV (`batch_gemv_stream`, same loads and grid, no decode) reaches ~720 GB/s
  once there are enough blocks, while v4 stays at ~470 GB/s: the decode GEMV is instruction-bound, not memory-bound.
  Most of the per-tile work is cutting the 8 bit windows (runtime select + 64-bit shift each).
- **Change:** `batch_gemv9`: KA / half-k are template parameters (switch per descriptor, uniform per block), so a
  lane's 8 windows sit at compile-time offsets from one funnel-shifted word triple; x staged as half2 pairs.
  Bit-identical to v4 (logits cmp-equal on w512). Default (`BESPOKE_GEMV=4` for the old one).
- **Result (probe, gemv alone):** q_proj 56.9 → 51.0 µs, in_proj_qkv 44.7 → 36.5, o_proj 31.5 → 28.4, lm_head
  1027 → 884. gpu-depth design_4096: depth 3,839 22.4 → 21.1 ms/token, depth 512 24.4 → 23.3.
  An 8-warp variant (`9w`) wins only on q_proj and changes the reduction order: not used.
- **Verdict:** ADOPTED.

## L-020 · Fused hyper-connection chain (T = 1)

- **Date:** 2026-11-07
- **Change:** per HC block 7 kernels → 3: `hc_inject_norm` (previous sublayer's inject + RMSNorm, 4 blocks),
  `hc_down_inj` (down + inject rows, silu in the epilogue), `hc_up_mix` (up GEMV + sigmoid mix in the epilogue).
  Same reduction orders: bit-identical. BESPOKE_HC_FUSE=0 off.
- **Result:** 20.9 → 20.7 ms/token (depth 3,839). Small: the HC time is the GEMVs (~550 GB/s), not launches.
  Hoisting all weight loads ahead of the sums in down / up: slower (1.13 → 1.42 ms/token, register pressure) —
  reverted; kept for the norm (1.04 → 0.90).
- **Verdict:** ADOPTED.

## L-021 · Verify MoE: expert dedup; the cache learns every verify row

- **Date:** 2026-11-07
- **Change:** (1) `moe_multi_dedup`: the distinct experts of a layer over the T rows (+ shared) are read once and
  applied to all rows (`moe_desc_uniq`, `batch_gemv9_rows_T`, rows-aware rot / swiglu / combine); bit-identical
  per row. (2) The cache update after a T-row step sees every row's experts (was: last row only), and (3) its
  admission cap scales with T (it is per token).
- **Result (gpu-depth --rows T, design_4096 depth 3,000, ms per step_multi2 call):** T = 4: 82.8 → 79.2 (dedup)
  → 67.0 (all rows) → 55.0 (admission ×T); hit rate 81.8 → 93.6 % (T = 1: 95.3 %). T = 2 / 3: 31.5 / 49.5 → 30.7 /
  42.6. Dedup alone is small: bytes are not what makes rows expensive.
- **Verdict:** ADOPTED (dedup BESPOKE_MOE_DEDUP=0, all-rows BESPOKE_CACHE_ALLROWS=0 off).

## L-022 · QSA selection v2

- **Date:** 2026-11-07
- **Change:** `qsa_select2` / `qsa_select_rows2`: 4-pass radix select for the threshold (was 33 barrier-separated
  binary-search passes) and a scan-based parallel output (was one thread writing up to 2,048 positions).
  Same selection: logits cmp-equal past 2,048 tokens, decode and prefill. BESPOKE_QSA_SEL=1: old.
- **Result:** QSA 1.46 → 0.29 ms/token; decode depth 3,855 20.6 → 19.2 ms/token, depth 3,000 22.4 → 21.2.
- **Verdict:** ADOPTED.

## L-023 · MTP layer KV fill

- **Date:** 2026-11-07
- **Change:** the draft layer's own attention context was only written at positions where a draft was made (none
  for the prompt). `mtp_kv_rows` writes its K / V and indexer keys for prompt rows after each prefill pass and for
  kept verify rows on rollback (input branches + attention HC + attention, output unused). BESPOKE_MTP_FILL=0 off.
- **Result (gpu-spec-eval design_4096, prompt 3,000):** acceptance k = 1 0.55 → 0.57, k = 3 0.30 → 0.35; speed
  unchanged within noise. Draft quality is not where the gap to Strata is; per-stream hidden norm: same (0.58).
- **Verdict:** ADOPTED (correct context, cheap).

## L-024 · Several 16-column tiles per GEMV block — REJECTED

- **Date:** 2026-11-07
- **Change:** v9 / v9-rows blocks loop over NTB tiles reusing the staged x (x staging is 10 KB per block vs 18 KB
  of expert weights).
- **Result:** NTB 2 / 4 / 8: T = 1 19.3 → 19.5 / 21.1 / 27.9 ms/token; T = 4 flat. Even NTB = 1 (the loop alone)
  slowed lm_head 863 → 986 µs.
- **Verdict:** REJECTED (reverted). Reopen if a kernel becomes latency-bound on x staging.

Tooling: BESPOKE_PROF=ev — event-timed phases without synchronizing (`mark_ev` usable from `&self` code);
gpu-depth `--rows T` (decode in T-token step_multi2 chunks = all-accepted verify cost), probe `gemv alone`
timing, BESPOKE_STAGE_SKIP=1 (timing only).

## L-025 · Tensor-core GEMV (v11), expert-cache clock fix, small kernels

- **Date:** 2026-11-07
- **GEMV v11:** `rot_in_xb` writes the rotated input straight into the mma B-fragment layout (half); `batch_gemv11`
  decodes each 16×16 tile as the A fragment and issues one `mma.m16n8k16` for up to 8 rows (f32 accumulation).
  Used for every EXL3 GEMV: single-row lin / MoE, `lin_rows`, dedup MoE — so a verify row and a single step run the
  same arithmetic (speculative output identical to plain greedy, 256/256 on 6 cases). Probe (gemv alone): q_proj
  v9 47.2 → v11 43.5 µs at T = 1, 44.3 at T = 4, 45.1 at T = 8 (v9-rows T = 4: 73 µs); lm_head 884 → 870 (T = 1),
  962 (T = 8). KL vs BF16 on 7 short cases 0.0887 → 0.0870 (f32 accumulation).
  Dead ends on the way: v10 (x staged in shared memory: T rows × 5 KB per block cut occupancy), v10g (B fragments
  from f32 x through L1: x traffic ~ weight traffic at T = 8), unrolling the k-loop by the ring depth (slower),
  MoE-only k-splits 2 / 4 (slower).
- **Expert cache decay clock (bug):** the decayed-frequency scores used the sequence position as their clock. It
  resets with every prompt (and jumps by T on verify steps, skipping renormalizations), so after a new prompt every
  resident looked (1/d)^Δ times more valuable than any newcomer and admissions froze. Fresh short-prompt
  generations ran at 51–58 % hits. Now a monotonic clock (+1 per update). Same 3 cases: hits 84–86 % at d = 0.98;
  decay re-tuned: 0.995 / 0.998 / 0.9995 → 87–89 / 87–89 / 84–88 %, plain 52.6 / 52.8 / 50.4 t/s (0.98: 49.7, before
  the fix 34.8). Long design text: 0.998 best too (17.3 vs 17.7 ms at depth 3,000). Default decay 0.997.
- **Small kernels (bit-identical):** `moe_mid` (gate / up rot_out + swiglu + down rot_in in one kernel),
  `route_topk2` (per-warp top-k + one warp merge, no block barriers per round: 12 → ~3 µs), float4 x fill and a
  4-deep tile prefetch ring in v9. HC RMSNorm at 1024 threads per stream on every path (changes rounding: T = 1, rows
  and prefill all use the same order).
- **Result:** gpu-depth design_4096 depth 3,000: 17.6 → 16.2 ms/token (T = 1), verify T = 4 50.8 → 35.2 ms per call.
  nsys (graph node trace, now usable: `BESPOKE_CUPROF=1` + `--capture-range=cudaProfilerApi`): per token 8.9 ms in
  EXL3 GEMVs, of which the 3.5-bit expert GEMVs are 4.4 ms at ~260–400 GB/s (dense shapes 600–770 GB/s).
- **Verdict:** ADOPTED (BESPOKE_GEMV=4/9 keep the old kernels, BESPOKE_MID_FUSE=0, BESPOKE_ROUTE=1).

## L-026 · Speculative serving, W1 baseline, prefill passes over the whole prompt, small decode kernels

- **Date:** 2026-11-07
- **Serve:** `Backend` gains spec_k / draft / verify / accept; `run_job` drafts (MTP chain, graph-captured, device-side
  argmax), verifies [tok, drafts] in one step_multi2 and samples every verified row with the job's sampler (seeded per
  position); a draft is kept only if it equals the sampled token, so output = plain decoding at any temperature.
  Responses carry llama.cpp-style `timings` (prompt / predicted n and ms, draft_n, draft_n_accepted); logit_bias and
  reasoning_effort "none" are honoured — the owner's W1–W5 harness runs unchanged.
- **W1 pass 1 (bench_ab.py, 4 × 7.3–8.8k-token prompts, 5,000 tokens, temp 1, EOS bias):** prefill ~384 t/s, decode
  ~51 t/s (2.1–2.4 tokens per round, acceptance 57–70 %). Strata: ~1,260 / ~89 t/s.
- **Prefill:** the MoE kept every expert output row (t × 10 × 2,560 f32: 0.84 GB at 8k tokens) for one final
  combine, which capped passes at 2,048 tokens — and every pass streams ~2/3 of all experts over PCIe. Now each expert
  chunk combines into the output right away (`moe_combine_chunk`, rank order within a chunk) and resident experts are
  chunked too; default pass 8,192 tokens (16,384 with a 3 GB margin). 8k-token prompt: 406 → 590 t/s (MoE 10.0 →
  5.2 s; mixers now 8.4 s). KL on wiki2_r0 0.121 → 0.126, inside the spread the pass size alone gives (0.115–0.131).
- **Decode kernels (bit-identical):** `qsa_index2` (4 heads in parallel, rotary angles once instead of per head in
  double), parallel first-occurrence dedup in `moe_desc_uniq`. depth 3,000: 16.5 → 16.3 ms (T = 1), 35.2 → 34.0 ms (T = 4).
- **Probes / tooling:** batched v11 probe (`--tensor a,b,c`), gpu-spec-eval over several cases with totals and hit
  rates. Expert GEMVs batched in isolation: gate/up 22 × [2560×640] 35 µs (511 GB/s), down 11 × [640×2560] 21 µs
  (437 GB/s), T-independent. MoE-only splits, launch bounds 10 / 12 per SM: no gain (12 spills).
- **Verdict:** ADOPTED.

## L-027 · Prefill on tensor cores; expert pool during the mixers

- **Date:** 2026-11-07
- **Change:** (1) `exl3_gemm2` / `exl3_gemm2_grouped`: each warp decodes its 16×16 EXL3 tile once per k-tile straight
  into the mma A fragment (v11 decode) and applies it to 64 tokens; activations staged 64 k at a time (was: WMMA via
  shared-memory weight tiles, scalar activation loads, 2 barriers per 16 k). (2) `dense_gemm3`: f16 weight rows read
  as A fragments, x staged as f16 with float4 loads (was: element-wise, transposed shared stores). (3) Expert pool:
  each layer's non-resident experts are copied into a VRAM pool on the copy stream while its mixers run (long passes
  use nearly every expert); the MoE reads them in place, the rest still double-buffers. Pool = free VRAM minus
  400 MB + 30 KB/token, freed before the head. (4) Head rows in chunks of 256 (all-position logits OOMed).
- **Result (8,194-token prompt, fresh engine):** 590 → 736 (GEMM v2) → 825 (grouped) → 1,029 (dense v3) → ~1,100–1,135
  t/s (pool: MoE 3.18 → 2.40 s with 198–215 slots). nsys now: attention `attn_rows2` 1.65 s of 5.7 s kernel time
  (SIMT, per-token key lists) is the largest item; ~2 s of the 7.4 s wall is outside kernels.
- **Fidelity (10 wiki2 cases, 21,030 positions):** KL 0.0761 (pool off) / 0.0755 (pool on), top-1 0.918 / 0.917.
  This morning's prefill measured 0.0716–0.0743: today's prefill rounding changes (chunked combine, larger passes)
  cost a few percent; single-case KL moves ±10 % with any rounding change (QSA / routing flips), so only multi-case
  numbers are meaningful.
- **Verdict:** ADOPTED (BESPOKE_PF_GEMM=1 old GEMMs, BESPOKE_PF_POOL=0 no pool).

## L-028 · Prefill in the server: pool sizing, slot borrowing, pass length; W1 re-run

- **Date:** 2026-11-07
- **Found in serving (W1):** (1) first long prompt OOMed: MoE chunk buffers scale with chunk rows (popular experts) —
  chunks are now capped at 4,096 rows as well as 80 experts; (2) prompts over 8,192 tokens ran two passes (experts
  streamed twice): default pass 16,384; (3) after a decode, free VRAM was ~1 GB (graphs and speculative buffers
  allocated after the elastic grow) so the pool got 0–26 slots: the pool now tops up to 320 slots by borrowing the
  cache's lowest-score slots for the pass (evicted; returned empty, refill during decode); (4) sizing the pool after
  trimming the mempool made every later temporary allocation go back to the driver (mixers 4.5 → 8.9 s over 4
  requests): the mempool's spare reservation is now counted as available instead; (5) job errors are logged.
- **W1 pass 1 (owner's harness, unchanged; speculative decoding k = 2):** prefill 942 / 970 / 939 / 933 t/s (mean
  ~946; morning ~384; Strata ~1,260), decode 52.5 / 69.7 / 47.1 / 56.7 t/s (mean ~56.5; morning ~51; Strata ~89),
  draft acceptance 63–84 %. Per prompt: mixers ~4.9 s (attention ~1.6 s of it), MoE ~2.4 s.
- **Verdict:** ADOPTED.

## L-029 · Next-layer expert prefetch in decode — REJECTED

- **Date:** 2026-11-07
- **Why tried:** nsys at depth 7,900 on fresh code (c8k), verify T = 3: 38.9 ms per call, ~27 ms of main-stream kernels;
  the rest is waiting for misses (~175 per call at 85 % hits, `moe_stage` 12.3 ms per call on the copy stream).
  Staging slots 160 → 320: 38.9 → 37.6 ms (overflow is not the issue).
- **Change:** layer l+1's router on layer l's MoE input predicts its experts (all rows); non-resident predictions take a
  staging slot and are copied right away (`pf_plan`, PF_FLAG staging records, desc kernels reuse them).
- **Result:** T = 3: 12.9 → 15.4 ms/token (wrong predictions add PCIe traffic; the link is the constraint, not the
  overlap); T = 1 hit an illegal address (not chased).
- **Verdict:** REJECTED (reverted; BESPOKE_N_STAGE knob kept). Reopen if prediction precision improves a lot (e.g. a
  trained predictor) or misses become rarer than PCIe idle time.

## L-030 · Verify HC rows fused; speculative identity test from one prefill; reproducibility caveat

- **Date:** 2026-11-07
- **HC rows (verify, T <= 8):** `hc_down_inj_rows` / `hc_up_mix_rows` read the HC weights once for all rows, each row
  summed in the single-row kernels' order (bit-identical). depth 7,900, T = 3: 33.5 → 33.2 ms per call (small: the
  f16 HC GEMVs were already near their bytes). Kept (fewer kernels); BESPOKE_HC_FUSE=0 off.
- **Identity test:** gpu-spec-eval showed "identical prefix 2/40" — bisected to L-026's chunked prefill combine: since
  then the prefill's rounding depends on which experts are resident (chunk composition sets the combine order), and
  the plain and speculative runs start from different cache states. Verify ≡ step still holds: the eval now runs
  both from one prefill (state checkpoint) — 200/200 on code_4097, agent_code_513, natural_4097; speculative 1.30×
  (70.2 vs 53.9 t/s, 2.54 tokens per round).
- **Caveat (open):** the same prompt can prefill to slightly different logits depending on cache contents. A
  residency-independent combine (fixed bucket order, or order-independent fixed-point accumulation) would restore
  run-to-run reproducibility of prefill.

## L-031 · Prefill reproducible across cache states

- **Date:** 2026-11-07
- **Change:** the prefill MoE forms chunks by expert id (then the 80-expert / 4,096-row caps), whatever is resident;
  a chunk mixes resident, pooled and staged experts (staged ones still double-buffered). The combine order now depends
  on the routing only (was: resident chunks first — order set by cache contents, L-030 caveat).
  BESPOKE_PF_CHUNK_BY_RESIDENCY=1: old order.
- **Result:** re-prefilling the same prompt after a decode changed the cache: old order "identical prefix" 2/60 and
  0/60 (agent_code_513, code_4097), new 60/60 and 60/60. Speed unchanged (8k prompt ~1,100 t/s).
- **Verdict:** ADOPTED (closes the L-030 caveat).

## L-032 · Prefill attention scores on tensor cores; n-gram rows gathered once

- **Date:** 2026-11-07
- **Change:** (1) `attn_rows3`: per (token, kv head) block, each warp scores its 8 keys for all 12 query heads with
  mma (Q padded to 16 rows as A, K rows as B), Q split into f16 hi + lo (both in shared memory, two mma per k-step:
  ~f32 precision on Q; K is f16 in the cache); softmax and P·V unchanged. Q fragments held in registers spilled
  (mixers 3.7 → 11.8 s): hence shared memory. BESPOKE_PF_ATTN=2: old SIMT scores. (2) The PLE blocks re-read the
  same n-gram rows per layer, one pread at a time through ntfs-3g; now gathered once per pass with 6 threads.
  (3) The prefill MoE uploads all chunk metadata in one copy per layer (was 8 small synchronous uploads per chunk;
  no measurable change, kept for fewer driver calls).
- **Result (8,194 tokens):** 1,110 → ~1,230 t/s, stable over runs (mixers 4.6 → 3.7 s; the run-to-run swings to
  12 s mixers seen before were the per-row n-gram reads when the table fell out of the page cache).
  KL 10 wiki2 cases: f16-Q scores 0.0786, hi/lo 0.0735 (SIMT scores 0.0775 in the same session).
- **Verdict:** ADOPTED.

## L-033 · Serving prefill: full-size pool, batched prompt tails

- **Date:** 2026-11-07
- **Change:** (1) with expert-id chunks (L-031) any expert still staged mid-MoE stalls its chunk (resident chunks
  no longer run first): the pool target is now 448 slots — a layer's whole non-resident set in serving (~410–430) —
  topped up by borrowing low-score cache slots. W1 prefill 683 → ~1,150 t/s. (2) Prompt tails after the turn-start
  checkpoint (< 32 tokens) go through step_multi2 in rows of up to 8 (bit-identical to single steps) instead of one
  decode step each: 7-token tail 220–330 → 118–193 ms; the pending prefill row and the tail rows get their MTP KV.
- **W1 (owner's harness, latest):** prefill 1,111–1,217 t/s (Strata ~1,260); decode 47–58 t/s (Strata ~89).
  Two slow prefills (642 / 741 t/s, ~4–6 s outside the pass) seen once after long decodes did not reproduce with
  per-phase timing — noted, not explained.
- **Verdict:** ADOPTED.

## L-034 · HC matrices int8 with per-32 scales — REJECTED as default (toggle)

- **Date:** 2026-11-07
- **Change:** `BESPOKE_HC_Q8=g` (L-014's reopen condition): HC mixing matrices int8 with one f16 scale per 32 weights
  (wtype 3; load_w8, fused HC kernels and dense_gemm3 read it).
- **Result:** cache 7,859 → 8,103 slots, decode depth 3,000 16.0 → 15.6 ms/token. KL: 10 wiki2 cases (prefill path)
  0.0735 → 0.0748 (+1.7 %, top-1 0.915 → 0.918); 7 short mixed cases (code / zh / structured) decode path 0.0849 →
  0.0984 (+16 %, top-1 0.921 → 0.914), prefill path 0.0902 → 0.0990 (+10 %).
- **Verdict:** REJECTED as a default — fine on prose, not on code (the workload). Toggle kept. Reopen if: finer
  groups or int8 for the down / inject matrices only hold the mixed-case KL within ~3 %.
- **Also measured:** server `--ctx 16384` vs 32,768 frees ~0.55 GB (+231 slots): W1 decode +3–4 %, prefill 1,241–1,318
  t/s. Demand-grown KV would give that without a context cap (not built yet).

## L-035 · Demand-grown attention KV; prefill pass fitted to free VRAM

- **Date:** 2026-11-07
- **Change:** (1) attention K / V and indexer keys are allocated for `kv_cap` positions (BESPOKE_KV_INIT, default
  16,384) and grown on demand (`ensure_kv`: doubling, capped at max_ctx; elastic slots released first, contents
  copied, captured graphs dropped). A large --ctx no longer costs expert-cache VRAM up front (32k → 16k initial:
  +231 slots, W1 decode +3–4 %). (2) The pass length is fitted to free VRAM (~80 KB per token + 600 MB reserve,
  mempool spare counted) instead of a fixed 16,384 (an 18.5k prompt OOMed after the KV grew).
- **Result:** 8,194-token prompt 1,259 t/s (one pass); 18,491 tokens 1,264 t/s (passes 11,172 + 7,319, KV grown
  16,384 → 18,500). Speculative identity 100/100 on 2 cases.
- **Verdict:** ADOPTED.

## L-036 · Speculative sampling (temperature > 0)

- **Date:** 2026-11-07
- **Change:** with temperature > 0, drafts are drawn from the drafter's filtered distribution q (device top-32 of the
  MTP logits, `topk32_vocab`, then the job's temperature / top-k / top-p / min-p on the host), accepted with
  probability min(1, p/q) against the target's filtered distribution p, and a rejection is resampled from
  max(0, p − q) — the output distribution is exactly the sampler's (was: exact match of greedy drafts, acceptance =
  p(argmax q)). Greedy keeps exact match (bit-identical to plain). Sampler refactored into `dist` / `draw`
  (`sample` unchanged). BESPOKE_SPEC_SAMPLE=0: old acceptance.
- **Result (W1, owner's harness, k = 2):** acceptance 0.64–0.72 → 0.74–0.81, tokens per round ~2.3 → 2.49–2.61;
  decode 55.3 / 62.5 / 66.7 / 58.6 t/s (mean ~60.8, was ~57.6); prefill 1,088–1,207 t/s.
- **Verdict:** ADOPTED.
- **Addendum (k = 3 with speculative sampling, W1):** 2.79–2.86 tokens per round but decode 50.8–53.6 t/s (k = 2:
  55–67): the 4-row verify costs more than the extra token. Default stays k = 2.

## L-037 · CPU expert compute for EXL3 — measured, deferred

- **Date:** 2026-11-07
- **Why:** W1 decode (misses), small-batch prefill (W3 deltas, W4) and Strata's design all point at computing missing
  experts on the CPU instead of copying 2.36 MB over PCIe (~94 µs each).
- **Built:** `bespoke_exl3::CpuGemv` (scalar; mul1 values from a 1,021-entry table indexed by the byte sum of
  `w · MUL1_MULT`, f16-exact weights) and `bespoke cpu-gemv-bench`. Check vs the reference reconstruction: max rel diff
  1.5e-3 (f32 accumulation order).
- **Result (one 3.5-bit expert = gate + up + down, i5-12400F):** 3.1 ms on 1 thread (1.56 G weights/s), 2.4 ms on 6
  (per-call thread spawning; ideal 6-core scalar ≈ 0.5 ms). PCIe staging of the same expert: ~0.094 ms.
- **Read:** scalar CPU compute is 5× slower than PCIe per expert; even an AVX2 kernel (est. ~4×) would add at most
  ~70 % miss throughput in parallel with PCIe, for substantial work (SIMD bit-window decode, a persistent thread
  pool, graph host nodes for the hand-off). Strata's IQ3_S format is far cheaper to decode on a CPU.
- **Verdict:** DEFERRED (code kept for the bench). Reopen if: an AVX2 prototype reaches ≤ 0.15 ms per expert.

## L-038 · n-gram rows read ahead while drafting

- **Date:** 2026-11-07
- **Why:** a verify step's host prep reads its rows' n-gram entries (16 per token) through ntfs-3g: 3.2–3.5 ms per call
  in serving on fresh text (0.09 ms cached), ~8 % of a W1 round.
- **Change:** `NgramTable::prefetch` reads given rows on a background thread into a small read-ahead cache that
  `row` consults; the server's `draft_topk` prefetches each coming verify row's entries as soon as its token is
  known (the current token, then each draft), overlapping the reads with the GPU drafting.
- **Result:** verify host prep 3.2–3.5 → ~1.0 ms (the last draft's row is still read inline).
- **Verdict:** ADOPTED.

## L-039 · Prefill n-gram gather: distinct rows, file order, 32 threads; table on native NVMe

- **Date:** 2026-11-08
- **Why:** a fresh 7–8k prompt read its ~120K n-gram rows (320 B random reads) through ntfs-3g in 4.6–7.6 s
  (6 threads, per token, duplicates included) before any GPU work: W2 prefill ~650 t/s.
- **Change:** `gather_ngram` reads each distinct row once, sorted by file offset, on `BESPOKE_NG_THREADS` (default
  32) threads, then scatters. The model and table were copied to `/mnt/barbara` (native btrfs on NVMe) and the serve
  script now defaults to that copy.
- **Result (6 fresh W2-style prompts, 7.1–8.2k tokens, page cache dropped with `posix_fadvise(DONTNEED)` before
  each leg; inputs `backends-ab` cases 1000000..1200000 step 40000):**

  | table location / code | gather time | prompt prefill |
  |---|---|---|
  | ntfs-3g (FUSE), old | 4.6–7.6 s | 538–689 t/s |
  | ntfs-3g (FUSE), new | 4.2–8.4 s | 517–707 t/s |
  | native btrfs, old | 2.0–3.2 s (one 7.4 s) | 561–946 t/s |
  | native btrfs, new | 0.5–2.4 s (median ~0.9 s) | 889–1,084 t/s |

  ntfs-3g serialises reads, so more threads don't help there.
- **Verdict:** ADOPTED. Reopen: gather still runs before the first layer; overlap it with the layer passes, or read
  per layer, if cold-prompt prefill still trails Strata (WORKPLAN 2.7).

## L-040 · Checkpoint export / import (multi-conversation prompt cache)

- **Date:** 2026-11-08
- **Change:** `Engine::export_checkpoint(pos)` serializes a checkpoint's recurrent state (the pinned snapshot) plus
  every layer's attention K/V (f16), indexer raw keys and complete block keys for positions `[0, pos)`;
  `import_checkpoint` grows KV if needed, resets, copies them back, sets `pos` and re-registers the checkpoint.
  Layout: u64 pos, u64 section count, (u64 length, bytes) per section. Valid only for the same build and model.
- **Result:** ~52 KB/token (6.4k tokens: 325 MiB); export ~115 ms, import ~150 ms (pageable copies). Serve LOG L-006.
- **Verdict:** ADOPTED. Reopen: pinned staging or async copies if save/load time matters at 32k+ contexts
  (~1.7 GB, ~0.6 s each way at current rates).

## L-041 · Expert cache in chunks: long prefills and KV growth borrow VRAM

- **Date:** 2026-11-08
- **Why (depth sweep, WORKPLAN 2.1):** a 16k prompt ran as 8 passes of 2,140 tokens (735 t/s): after KV growth only
  ~2k tokens of activations fit beside the expert cache, and every pass re-streams the non-resident experts (~1 s).
  A 32k prompt failed: KV doubling to 64k cells had no VRAM.
- **Change:** the base pool is allocated in chunks of 128 slots (`BESPOKE_CACHE_CHUNK`). `release_chunks` frees the
  chunks with the lowest resident score (residents evicted, scores kept in the history); `restore_chunks`
  re-allocates them (empty) while a margin stays free. Prefill borrows chunks for passes up to 16,384 tokens (floor
  half the base slots; `BESPOKE_PF_BORROW=0` off) and restores them after (1.5 GB margin); `ensure_kv` releases
  chunks when the new KV buffers don't fit (floor a quarter). Measured activation memory (`BESPOKE_PF_MEM`, pool
  off, 8k prompt): ~300 MB + ~59 KB per token; the prefill expert pool's reserve is now 320 MB + 64 KB per token (the
  old 450 MB + 16 KB per token ran a 16k pass out of memory).
- **Result (`tools/depth_sweep.py`, ctx 98304):** 8k 1,075–1,087 t/s, 16k 1,065–1,125 (was 735), 32k 1,033–1,049
  (was OOM), 60k 1,020–1,026. Same manifest on Strata (gsq-iq3s, official model): 8k 762/1,479, 16k 1,040/2,040,
  32k 1,106/1,427, 60k 1,393/1,983 (first number cold).
- **Verdict:** ADOPTED.

## L-042 · Prefill MoE combine touches only each chunk's rows

- **Date:** 2026-11-08
- **Why:** nsys on a 16k prefill (`BESPOKE_CUPROF_PREFILL=16000`, nsys `--capture-range=cudaProfilerApi
  --capture-range-end=stop-shutdown`): 12.07 s of kernels; `moe_combine_chunk` 1.78 s (14.8 %): each expert chunk
  scanned all T tokens × k ranks. Others: exl3_gemm2 1.79 s, attn_rows3 1.77 s, exl3_gemm2_grouped 1.44 s,
  dense_gemm3 1.09 s, rot_rows_in_g 0.78 s, gdn_seq2 0.65 s, rot_rows_out_g 0.51 s, rot_rows_out/in 0.53 s.
- **Change:** `moe_combine_csr`: per chunk, its rows grouped by token in ascending rank (CSR built with the chunk plan,
  in the per-layer metadata upload); same summation order, so bit-identical. `BESPOKE_PF_COMBINE=scan` keeps the old.
- **Result (16k prompt, greedy, 64 tokens):** identical output; MoE phase 5,664 → 4,413 ms; prefill 1,161 →
  1,268 t/s.
- **Verdict:** ADOPTED.

## L-043 · Drafter never stalls (skip non-resident draft experts) — REJECTED; draft-layer score boost — no gain

- **Date:** 2026-11-08
- **Change tried:** `route_skip_missing` after routing the MTP layer: non-resident selected experts replaced by a
  resident one of the selection at weight 0, kept weights rescaled to the original total (no copies; verify keeps
  output exact). `BESPOKE_MTP_BOOST=f`: the draft layer's uses add f × score in the expert cache (its experts are
  updated once per round vs every row for main layers).
- **Result:** gpu-spec-eval (512 tokens, k=2): acceptance 0.75 → 0.43 (wiki), 0.73 → 0.56 (code); speculative
  speed 73 → 52 / 68 → 57 t/s. Server W1 (2 cases × 1,500 tokens, sampled): skip 47–49 t/s vs 59–62 t/s, acceptance
  0.47–0.57 vs 0.67–0.77. Boost 16: no change alone; with skip, partial recovery (53–54 t/s). Boost 1e12 (pins drafter
  experts once used): no change alone (56–61 t/s); with skip still 47–50 t/s even at 0.74 acceptance — the
  substitution itself costs time (not investigated).
- **Read:** the drafter's misses are frequent and those experts matter for acceptance; residency doesn't settle for
  them under shared LFU even when boosted.
- **Verdict:** REJECTED (`BESPOKE_MTP_SKIP=1` / `BESPOKE_MTP_BOOST` kept as opt-in). Reopen if: a quantized drafter
  (WORKPLAN 3.8) small enough to be fully resident, or a drafter-specific cache.

## L-044 · GPU ↔ CPU handoff latency (CPU expert tier, WORKPLAN 3.2)

- **Date:** 2026-11-08
- **Probe:** `bespoke cuda-handoff-probe`: a kernel writes n floats into pinned mapped host memory, fences
  (`__threadfence_system`) and raises a flag; a busy-polling CPU thread copies an answer into host memory and raises
  its flag; the stream waits with `cuStreamWaitValue32_v2` on the host flag (works on the 3090 / this driver, also
  inside a captured graph) and a kernel reads the answer.
- **Result:** n = 2,560 (one hidden row): 17.6 µs per round trip with plain launches, **15.6 µs** in a graph of 48
  (one per layer). n = 12,800 (5 rows): 56.9 / 55.3 µs — the single-block copy to/from mapped memory dominates;
  widen it (more blocks, vector stores) or send int8 activations (the CPU kernel quantizes to int8 anyway) when it
  matters.
- **Verdict:** handoff is affordable next to ~89 µs of CPU work per expert (bespoke-cpu LOG L-001) and overlappable
  with the GPU's resident experts. The CPU tier is viable; integration needs CPU-format experts (quant kit 3.4/3.5).

## L-045 · Calibration statistics from prefill (`BESPOKE_STATS`, `gpu-stats`)

- **Date:** 2026-11-08
- **Change:** `moe_stats_sq` accumulates, per (layer, expert), sums of squares of the gate/up input features (the MoE
  input rows routed to it) and of the down input features (SwiGLU outputs), with routed row counts, during prefill
  MoE chunks (atomics; statistics only). `Engine::stats_dump` writes `gu_sq.f32` [48][512][2560], `dn_sq.f32`
  [48][512][640], `counts.json`. CLI `gpu-stats --text FILE --chunk N --max-chunks M --out DIR`. VRAM ~315 MB when on.
- **Result:** 524k tokens in 447 s. Used by quant LOG L-002.
- **Verdict:** ADOPTED (off unless BESPOKE_STATS=1 / gpu-stats).

## L-046 · CPU expert tier in single-row decode — first run

- **Date:** 2026-11-08
- **Change:** `BESPOKE_CPU_TIER=<dir>` loads `L*.q4l` (bespoke-quant encode-q4l; v0 = coldest 40 % per layer by
  calibration counts, 9,840 experts, 27.2 GB in RAM beside the 51 GB EXL3 store). `moe_build_desc` gives a
  non-resident CPU-tier expert phase 2 (no staging, no GPU compute); `cpu_post` writes the row and the CPU list to
  mapped host memory and bumps a device sequence; a spinning worker (bespoke-cpu SpinPool, `BESPOKE_CPU_THREADS`
  default 6) computes them; `cpu_gather` (after the GPU experts, before the combine) spins on the done sequence and
  copies the outputs into yd. Graph-safe (sequence lives on the device). Single-row MoE only (plain decode, the MTP
  layer excluded); verify (multi-row dedup MoE) not yet.
- **Result (plain decode, BESPOKE_MTP=0, W1 cases 1800000 / 2040000, 1,000 tokens):** without 47.1 / 44.6 t/s, with
  47.4 / 48.4 t/s (+0.5 % / +8.5 %); warm-up case 44.6 → 33.8 t/s. Output coherent; quality not yet measured.
- **Next:** count CPU experts per layer and the gather wait; widen the tier to cover the non-resident band (RAM
  permitting) and compute a layer's CPU experts in parallel across the pool (one expert per thread group) rather
  than one after another; then the verify path; then KL vs BF16 refs.
- **Verdict:** KEEP (opt-in) — in progress.
- **Addendum (cap, statistics):** `BESPOKE_CPU_CAP` limits CPU-tier experts per layer per token (shared counter in
  `moe_build_desc`); `BESPOKE_CPU_STATS=1` prints worker counters. Plain decode, W1 2 cases × 1,000 tokens:
  no tier 47.1 / 44.6 t/s; cap 1 **50.0 / 49.0** (+6 % / +10 %; 0.29 CPU experts per layer-token, 41 µs busy per
  post); cap 2 49.5 / 49.3 (0.39, 50 µs); cap 3 47.3 / 47.7 (0.41, 63 µs). Per CPU expert ≈ 140 µs in the engine vs
  89 µs in the benchmark (contention with the engine's host thread; single-threaded activation quantization / SiLU).
  Default cap 2 → change to 1. Coverage is the limit: the v0 tier (coldest 40 % by calibration counts) catches only
  ~0.3 of ~1.4 misses per layer-token.
- **Addendum (verify path, serving, quality — 2026-11-08):** CPU tier also in the dedup multi-row MoE
  (`cpu_post_rows` / `cpu_gather_rows`, T-row host layout; `BESPOKE_CPU_ROWS=0` keeps verify on the GPU).
  Serving (MTP spec, W1 2 cases × 1,000 tokens): none 65.4 / 61.7 t/s; v0 (40 %) 60.5 / 62.0 (0.54 CPU experts per
  layer-post, 119 µs busy); v1 (60 %, 38 GB) 53.8 / 48.3 (395 µs busy: 12 GB swapped — 51 GB pinned EXL3 + 38 GB Q4L
  is too much RAM). **Quality (KL vs BF16 refs, decode path, 4 cases / 1,412 positions):** no tier 0.0784 (top-1
  0.9285); v0 0.0856 (+9 %, top-1 0.9214); v0 with f32 activations (`BESPOKE_CPU_REF=1`) 0.0828. So of +0.0072 KL,
  ~0.003 is int8 activations and ~0.0044 the Q4L RTN weights — in output terms they're worse than the 3.5-bit EXL3
  experts despite lower (diagonal-weighted) weight error: EXL3 uses full-Hessian error feedback.
- **Verdict:** the CPU tier stays opt-in, OFF by default. Needed before it pays: GPTQ-style encoding into the Q4L
  grid with pooled per-layer Hessians (quant kit), better activation precision (Hadamard-rotated or int16
  activations), and RAM (drop CPU-tier experts from the pinned EXL3 store).

## L-047 · Pooled per-layer Hessians in statistics collection

- **Date:** 2026-11-08
- **Change:** `hess_accum` (32×32 tiles, rows through shared memory) adds XᵀX per layer: gate/up input over the layer's
  MoE input rows (each token once), down input over routed SwiGLU rows. `BESPOKE_HESS=1` with `gpu-stats` (needs
  `BESPOKE_MARGIN_MIB=3200`: the 1.3 GB of buffers are allocated after the expert cache); dumps `hess_gu.f32`
  [48][2560][2560], `hess_dn.f32` [48][640][640], `hess_rows.json`.
- **Result:** 64 chunks × 4,096 tokens in 302 s → `/mnt/barbara/bespoke/stats/calib-v0h`. Used by quant LOG L-003.
- **Verdict:** ADOPTED (opt-in).

## L-048 · Prefill Hadamard rotations by warp shuffles

- **Date:** 2026-11-08
- **Change:** `rot_rows_in_w` / `rot_rows_out_w` / `rot_rows_in_g_w` / `rot_rows_out_g_w` (prefill.cu): one warp per
  128-element block (element i = lane·4 + e; stages h = 1, 2 in registers, h = 4..64 by `shfl_xor`), 4 blocks per
  128-thread CUDA block, float4 / half4 vector loads and stores, no `__syncthreads` (the originals: 128 threads per
  block, 2 barriers per stage, scalar accesses). Explicit `__fadd_rn` / `__fsub_rn` / `__fmul_rn` stop FMA contraction
  so the arithmetic matches the shared-memory versions. `BESPOKE_ROT_W=0` restores the originals.
- **Result:** prefill logits **byte-identical** (`gpu-forward --prefill`, code_4097 + agent_code_513). code_4097
  prefill passes (2 prefills per run, 2 runs each, interleaved): 3,950 / 3,711 / 3,753 / 3,727 ms → 3,573 / 3,547 /
  3,574 / 3,549 ms (median −4.8 %); MoE phase −120 ms, mixers −50 ms.
- **Side finding:** a first version that let nvcc contract products into FMAs was *closer* to BF16 (KL 0.142 vs
  0.163 on the two cases; 0.049 between the variants) — prefill rounding matters for quality; candidate quality
  toggle later (fewer roundings in rotations / GEMM prologues).
- **Verdict:** ADOPTED (default on).

## L-049 · Decode warp rotations — REJECTED (neutral)

- **Date:** 2026-11-08
- **Change tried:** warp-shuffle versions of `rot_in_xb` / `batch_rot_out` / `rot_out_rows` (same grids; warp 0 does
  the block's H128). Byte-identical decode logits (gpu-forward, en_prose_129 + rust_code_257).
- **Result:** code_4097 spec, interleaved: 63.1 / 62.2 t/s (old) vs 62.6 / 62.3 (warp) — no gain; decode rotations
  are a few µs per call inside graphs (latency-bound), unlike prefill's big row batches (L-048).
- **Verdict:** REJECTED, code reverted. Reopen if: decode rotations are fused into neighbouring kernels (the launch /
  latency is the cost, not the barriers).

## L-050 · Prefill: batched pool copies; 128-row EXL3 GEMM tiles — both REJECTED; undisturbed prefill timing

- **Date:** 2026-11-08
- **Measurement fix:** `BESPOKE_PF_TIME=1` synchronises after every layer's mixers and MoE, which stalls the GPU
  between layers (~15 % on a 4k prefill). `BESPOKE_PF_TIME=total` times only the whole prefill. Undisturbed:
  code_4097 ~3,090 ms (~1,330 t/s, was read as ~3,560 with per-layer syncs); c8k (8,194 tokens) ~5,450 ms
  (~1,500 t/s). nsys of one undisturbed prefill (`BESPOKE_CUPROF_PREFILL=N`, `--capture-range=cudaProfilerApi`):
  4k cold cache: span 3,028 ms, kernels 2,354, stall 648 (579 = MoE waiting on the expert pool: 54 GB streamed at
  ~24 GB/s); 8k: span 5,217 ms, kernels 4,875 (93 % busy): per token dense EXL3 GEMM 111 µs, attention 104, grouped
  expert GEMM 93, f16 dense GEMM 68, DeltaNet 41, rotations ~50, misc ~120.
- **Tried, rejected:** (1) one `cuMemcpyBatchAsync_v2` per layer for the prefill pool instead of ~450
  `cuMemcpyHtoDAsync` — identical output, no gain (the per-layer gap was the timing syncs, not copy issue);
  (2) 128-token row tiles for `exl3_gemm2` / `exl3_gemm2_grouped` (decode each weight tile once per 128 tokens) —
  bit-identical, but 8k prefill 5,450 → 5,700 ms (+4.6 %): doubled accumulators / half the blocks cost more latency
  hiding than the halved decode saves. Prefill GEMMs are not decode-bound like decode GEMVs. Both reverted.
- **Reopen if:** (2) with a different split (e.g. 2 warps per 16-column tile sharing the decode through shared
  memory, keeping 64-row accumulators per warp).

## L-051 · dense_gemm3 128-token tiles — REJECTED

- **Date:** 2026-11-08
- **Tried:** f16 dense prefill GEMM with 128-token blocks (weights re-read half as often), same k partitioning;
  byte-identical logits. c8k prefill, interleaved: 64-token 5,733 / 5,535 / 5,569 / 5,580 ms vs 128-token 5,615 /
  5,711 / 5,646 / 5,678 ms (median +1.5 %). Weight re-reads are served by L2; the limiter is elsewhere (occupancy /
  latency) and can't be seen without ncu (admin-only on VENE). Reverted.
- **Note:** three bit-identical tiling changes (L-050, L-051) didn't pay; next prefill work targets attention, whose
  K / V traffic (~412 GB per 8k prefill at ~480 GB/s) follows from its one-block-per-query structure (WORKPLAN 2.19).

## L-052 · Prefill attention on query tiles (`attn_tile`)

- **Date:** 2026-11-08
- **Change:** prefill attention by blocks of (4 consecutive rows × 12 query heads = 48 rows, KV head): keys in chunks of
  32 positions, each chunk's K and V loaded once for all 48 rows (`attn_rows3` loaded them once per row: ~412 GB per
  8k prefill); QSA selections become per-row bitmaps (`attn_bitmap`, bit k = key k; dense rows / no-sel = causal
  mask), chunks nobody selects are skipped without a barrier; QK and PV on mma (f16 in, f32 accumulate, P rounded to
  f16, single-f16 Q), V^T B-fragments by `ldmatrix.x2.trans` from a row-major V tile, online softmax per row; ~44.5 KB
  static shared memory. Specialised for hd = 256, 12 query heads per KV head (falls back otherwise).
  `BESPOKE_PF_ATTN=3` restores `attn_rows3`.
- **First version** (serial 4-thread mask walk over the sorted `sel` lists + transposed V stores with 32-way bank
  conflicts): attention 929 ms vs 852 (slower). v2 (bitmaps + ldmatrix.trans): same numerics as v1 (KL 0 between them).
- **Result:** attention kernel 852 → 394 ms per 8k prefill (+4 ms bitmaps). c8k prefill (interleaved, undisturbed):
  5,496 / 5,418 / 5,417 / 5,447 ms → 5,079 / 4,980 / 4,969 / 4,990 ms (**−8.2 %, ~1,640 t/s**); c20k (18,491
  tokens): 13,851 / 13,745 → 13,115 / 13,276 ms (−4.4 %, ~1,400 t/s). Quality (prefill logits, code_4097 +
  agent_code_513): KL vs BF16 0.1628 → **0.1501**, top-1 0.9223 → 0.9236 (KL 0.049 vs the old kernel: prefill is
  sensitive to rounding).
- **Verdict:** ADOPTED (default).

## L-053 · Grouped EXL3 GEMM with 128-row work items — REJECTED

- **Date:** 2026-11-09
- **Tried:** only the grouped (expert) prefill GEMM with 128-row work items (an expert's ~160 rows in 2 blocks instead
  of 3; dense GEMM unchanged). c8k prefill, interleaved: 64-row 4,944 / 4,970 / 4,972 / 5,001 ms vs 128-row 5,125 /
  5,157 / 5,145 / 5,187 ms (+3.6 %). Same lesson as L-050: larger row tiles in the EXL3 GEMMs cost more (registers,
  occupancy) than the saved trellis decodes. Reverted.
- **Note:** further EXL3 GEMM work needs hardware counters (Nsight Compute; admin-only on VENE, STATUS request).

## L-054 · Pruned draft vocabulary — REJECTED (neutral)

- **Date:** 2026-11-09
- **Tried:** `BESPOKE_MTP_VOCAB=N`: the MTP draft head computes only token ids < N (exact first-N outputs; the output
  Hadamard is per 128-column block). code_4097 spec, interleaved (t/s, acceptance, ms per round): full 69.1 / 67.6,
  0.79, 37.4 / 38.3; 131072 → 68.7, 0.79, 37.6; 65536 → 68.8 / 68.3, 0.77, 36.8 / 37.1; 32768 → 66.3 / 65.7, 0.70,
  36.3 / 36.6. Smaller vocabularies lose acceptance faster than they save head time. Reverted.
- **Note:** full-vocabulary acceptance on this case is now 0.79 (was 0.71): L-052 changed prefill rounding, so the
  generated text differs — compare speculative runs only within one session.

## L-055 · Single-pass prefill with mid-pass checkpoints — REJECTED (no gain); prefill depends on pass length

- **Date:** 2026-11-09
- **Motivation:** the server prefills in segments to take state checkpoints at the previous / last turn starts; each
  big segment is its own pass and re-streams every non-resident expert (W1 case 8,797 tokens: 3,693 + 5,097).
- **Tried:** `Engine::prefill_ckpt` + `Backend::prefill_ckpt`: `conv4_seq` / `gdn_seq2` / `ple_conv_seq` write their
  state when the scan crosses a checkpoint row (first into VRAM shadows, then straight into mapped pinned snapshot
  slots), the server prefills once. Verified with a `gpu-ckpt-check` tool: a checkpoint at the end of the prompt is
  byte-identical to the final state; an interior one is far closer to a segmented snapshot at the same position
  (relative L2 0.19) than at ±1 (0.70 / 0.68), so indexing was right.
- **Result (W1, 3 cases, same build, feature off vs on):** 4.98 / 6.19 / 5.06 s vs 5.28 / 6.14 / 5.17 s. No gain even
  where a whole pass is removed: at 7–9k tokens the extra expert streaming hides behind compute (prefill is
  compute-bound there, L-050). The on-path is slightly slower (strided state stores; with VRAM shadows the pool
  shrank). Reverted (code, server change and tool).
- **Finding (kept):** prefill output depends on the pass length beyond rounding noise: logits of positions < 2,000 from
  a 2,000-token pass vs a 4,097-token pass differ by mean KL 0.034 (worst 4.6), none identical; same pass length is
  bit-reproducible. With L-048's FMA side finding (KL 0.049 from rotation rounding) this says prefill numerics amplify
  small rounding differences strongly. Quality is not worse than the decode path (code_4097 vs BF16: decode 0.177,
  prefill 0.161). Worth understanding (which op makes per-row results depend on T: dense k-splits follow the block
  count; MoE chunking) — a deterministic-per-row prefill would make checkpoints and caching exact.
- **Reopen if:** prompts long enough that streaming isn't hidden (multi-pass at 16k+), or a W1-like workload where
  segmentation costs measurably.

## L-056 · Prefill RoPE angles once per row

- **Date:** 2026-11-09
- **Change:** `attn_prep_rows` computed `pos / pow(theta, 2i / rot)` and its sin / cos in double precision for every
  (row, head) block (FP64 is 1/64 rate on the 3090; 26 heads × 12 layers recompute the same angles). New
  `rope_cs_rows` computes the table [row][freq] = (cos, sin) once per call with the identical double expression;
  `attn_prep_rows` reads it (`BESPOKE_PF_ROPE_TAB=0`: old path).
- **Result:** prefill logits byte-identical (code_4097, agent_code_513). c8k prefill, interleaved: 4,972 / 4,959 /
  4,991 ms → 4,861 / 4,887 / 4,869 / 4,901 ms (**−1.9 %**). Decode's `attn_prep` (~0.26 ms per round) left as is.
- **Verdict:** ADOPTED (default).
- **Addendum (2026-11-09):** prefill HC RMSNorm with 256 instead of 1,024 threads per group (no bit-identity needed
  in prefill): c8k 4,907 / 4,920 / 4,928 / 4,945 ms (1,024) vs 4,907 / 5,097 / 4,897 / 4,928 ms (256) — no gain,
  toggle removed.

## L-057 · Xid 31 (copy-engine MMU fault) on a later prefill with elastic slots + prefill pool + borrowing — FIXED (2026-11-10)
- **Symptom (2026-11-09):** `gpu-spec-eval --case A,B --prompt 1024` dies on case B's prefill with
  `CUDA_ERROR_LAUNCH_FAILED`; dmesg `Xid 31 … MMU Fault: ENGINE CE2 HUBCLIENT_CE0 … FAULT_PDE ACCESS_TYPE_VIRT_WRITE`.
  Deterministic (every run; decay irrelevant). Case A's two passes (same reset → prefill → snapshot → decode →
  restore → speculative sequence) pass.
- **Bisection (2 cases, n 64):** passes with `BESPOKE_ELASTIC=0`, `BESPOKE_PF_POOL=0`, `BESPOKE_PF_POOL_SLOTS=0` (pool
  allocated, nothing borrowed), `BESPOKE_PF_POOL_RESERVE_MIB=30000` (borrowing only, no allocated pool), and with
  `CUDA_LAUNCH_BLOCKING=1`. Fails with `BESPOKE_GRAPH=0` and `BESPOKE_PF_POOL_SYNC=1` (earlier: in case A),
  `BESPOKE_PF_BORROW=0`, and with a sync right after the pool allocation. Needs: elastic slots + allocated prefill pool
  + borrowed cache slots in the same pass.
- **Addresses (`BESPOKE_DBG_VA=1`, new):** fault @ 0x8_a4000000, inside case B's prefill pool
  (0x88b55f400..0x8bfbe7500, 355 slots; ~slot 167) and inside the elastic range freed just before that prefill
  (0x88795b400..0x8b3b9cd00): the pool is carved from memory the stream-ordered pool kept after the elastic free
  (`pool_spare`). Borrowed slots (93) are base slots 7262–7447 with valid addresses, no duplicates.
- **Changes kept (hygiene, did not fix it):** the main stream waits for the copy stream before the prefill pool is freed
  / borrowed slots return; `elastic_grow` synchronizes the copy stream before trimming the memory pool.
- **Not seen in serving yet** (three W1 runs today, 5 requests each, same path); risk is real. Workarounds:
  `BESPOKE_ELASTIC=0` or one case per eval process.
- **Next:** test whether the pool copies race the stream-ordered reuse of the freed elastic memory (allocate the pool
  with `cuMemAlloc` outside the memory pool, or free the elastic pool with a synchronous free); then ncu / sanitizer.

## L-058 · Expert-cache decay 0.997 → 0.98 (found with the placement simulator)
- **Why:** the decay counts cache updates and a verify round (T = 3 rows) is one update, so 0.997 (L-025, tuned when
  updates were per token) keeps a ~2.5× longer horizon than intended. `tools/placement_sim.py` (WORKLOG "Step 1")
  predicted, on the W1 trace, 84.9 → 87.7 % hits and verify −7 % at 0.98–0.99; on independent traces better or neutral.
- **Held-out test (deterministic, greedy `gpu-spec-eval`, one case per process, 5 cases never used for calibration or
  for choosing the decay, 1,024-token prompts, 1,024 tokens, arms interleaved ×2; `/mnt/barbara/bespoke/sim/
  decay-det2`):** verify per round −5.7 / −4.4 / −10.1 / −9.2 / −0.5 % (simulator: −5.8 / −4.3 / −9.5 / −9.7 /
  −0.5 %); drafting per round +1.7 / +0.5 / +0.8 / +0.1 / +0.2 ms (simulator wrongly predicted cheaper drafting:
  draft-layer experts are evicted faster and chained drafts aren't in the trace); **total per round −1.1 / −2.4 /
  −6.7 / −6.9 / −0.1 % (all cases −3.5 %)**. Outputs unchanged (cache policy only; greedy prefixes identical).
- Sampled W1 A/B (4 cases × 2 runs per arm): too noisy to resolve (same case 34–51 ms/round run to run). Sampled
  held-out W1 p2 / W2: ms/round 41.6 vs 43.0, 40.7 vs 41.3, 41.0 vs 41.1 (0.98 vs 0.997) — consistent, small.
- **Verdict:** ADOPTED (default 0.98; `BESPOKE_DECAY` overrides). Next: recover the drafting loss (MTP-layer boost,
  `BESPOKE_MTP_BOOST`, or a slower decay for the draft layer only).
- **Addendum (MTP-layer boost at decay 0.98, `sim/boost.sh`, greedy, 3 cases, boost 1 / 3 / 10 interleaved ×2):**
  drafting −0.3 / −0.4 ms (sql_code_1025 7.0 → 6.7 / 6.6), verify +0.1–0.9 ms, totals per round unchanged
  (sql 44.3–45.0 all arms; wiki2_r3 39.1–39.2; wiki2_r5 40.8–40.9). Boost REJECTED (stays opt-in, default off): the
  draft layer's experts displace main-layer ones one for one. Absolute times drift between sessions (sql at 0.98:
  43.1 earlier vs 44.3–45.0 now): compare interleaved arms only.

## L-059 · CPU tier handoff: no round trip for empty layers, many-block copies (WORKPLAN 3a/3b)
- **Diagnosis (3a, `/mnt/barbara/bespoke/sim/cpu3a`, greedy gpu-spec-eval, one case per process, tier v0g30-full):**
  verify per round off / cap 1 / cap 2 / cap 4 / cap 4 dry (no compute, wrong output): wiki2_r5 31.8 / 34.5 / 30.5 /
  31.6 / 32.4 ms, sql_code_1025 33.4 / 39.1 / 42.0 / 41.5 / 37.4 ms; drafting +1.5–3 ms with the tier, also dry.
  64 % of posts carried 0 experts: `cpu_post` published every layer and `cpu_gather` waited for a CPU round trip
  regardless; the handoff copies ran in one thread block (multi-row round trip ~55 µs, L-044).
- **Change 1:** posts count first; 0 experts → no input copy, no sequence bump, the wait returns at once.
  Result (`sim/cpu3b`): no empty posts left; dry overhead remains (+0.6–3.6 ms verify, +2 ms drafting).
- **Change 2:** `cpu_copy_in` (≤ 64 blocks) before a one-thread `cpu_post*`; one-thread `cpu_wait` then `cpu_copy_out`
  (≤ 96 blocks) replace the single-block `cpu_gather*` (removed). **Logits byte-identical** to the pre-L-059 binary
  (gpu-forward with the tier, 4 cases, decay 0.997: KL 0, all files identical). Timing: `sim/cpu3c` (pending).
- **Finding:** in place, a Q4L expert takes 140–157 µs (1 row) to ~210 µs (4 rows) — 1.3–1.5× the standalone
  microbenchmark (91 µs; 116 µs while the engine decodes: DDR shared with PCIe staging, ~25 % at 1 row); input / output
  copies ~1 µs. A PCIe-staged miss costs ~107 µs (simulator fit): a CPU-computed miss only pays where the CPU runs
  in parallel with a GPU layer that has other work — i.e. a balanced per-layer split, not a fixed cap.
- **KL note:** tier KL now 0.0927 (decay 0.997) / 0.0856 (0.98) on the 4 cases vs 0.0815 on 2026-11-08 with the same
  tier: residency (and so which experts run in Q4L) changed with later engine changes — step 4 measures Q4L cleanly.
- **Update (many-block handoff):** `cpu_copy_in` / `cpu_wait` / `cpu_copy_out` (byte-identical) were **slower** than
  one block: sql_code_1025 cap 2 verify 48.0 vs 39.2 ms, dry 42.8 vs 34.3 ms (extra launches per layer, mapped
  writes from many blocks; a first version also read the slot index over PCIe per element and fenced per thread).
  **Reverted** (commit f9dee51); the empty-layer skip stays.

## L-060 · Balanced per-layer CPU split + staged-only admission — REJECTED for VENE (opt-in toggles kept)
- **Change:** `BESPOKE_CPU_FRAC=f`: the CPU takes min(cap, round(f · misses)) of a layer's CPU-tier misses, fewest rows
  first (single-row and dedup multi-row descriptor kernels); `BESPOKE_ADMIT_STAGED=1`: only experts staged this step
  are admitted to the VRAM cache. Default off (old behaviour unchanged).
- **Result (`/mnt/barbara/bespoke/sim/cpu3d`, greedy gpu-spec-eval, one case per process, tier v0g30-full; total ms
  per round):** wiki2_r5 off 40.0 / cap 2 43.1 / f 0.4 43.9 / f 0.4 + staged 46.1 / f 0.3 + staged 31.5;
  sql_code_1025 41.7 / 50.8 / 50.5 / 48.7 / 54.4; wiki2_r7 (held out) 34.1 / 34.3 / 38.3 / 38.0 / 39.9. The tier
  changes the text (Q4L numerics), so arms follow different routing / acceptance; the single good arm (wiki2_r5 f 0.3)
  is not repeated on the other cases. CPU busy per post 213–1,079 µs for ~1.4–1.7 experts: the in-place CPU expert
  cost is 150–700 µs and erratic, against ~107 µs per PCIe-staged miss.
- **Verdict:** REJECTED for VENE now. The Strata-style CPU path can't pay while a CPU expert costs more than a staged
  one; the simulator agrees once fed in-place costs (it needs ≲ 110 µs and a balanced split for +8 %).
  **Reopen if:** the in-place CPU expert drops to ≲ 100 µs at 1–4 rows and stops varying (worker pinning to physical
  cores away from the engine's host / n-gram threads, a smaller CPU format such as ~3.5 bits, prefetch of the next
  expert's weights) — measure with `BESPOKE_CPU_STATS=1` (forward time by rows).

## L-061 · Prefill dense GEMM split-K target 164 → 492 blocks (found with ncu)
- **Evidence (ncu, 8k prefill, step 5):** `dense_gemm3` grid (5,16,2) — the hyper-connection mix projection
  [1,024 rows × K 10,240 → 320] — 776 launches, 278 ms (6.4 % of prefill kernel time) at 16 % achieved occupancy,
  21 % SM / 17 % DRAM throughput: 160 blocks of 4 warps ≈ 8 warps per SM. `exl3_gemm2` for comparison runs at
  78–79 % SM throughput (compute-bound on EXL3 decode).
- **Change:** `BESPOKE_PF_DENSE_TARGET` (split-K aims at this many blocks in all), default 492 (6 per SM).
- **Result (c8k prefill passes, gpu-spec-eval, 2 rounds):** 164: 4,862 / 4,864 / 4,888 / 4,920 ms; 328: 4,784 /
  4,787 / 4,791 / 4,817; **492: 4,758 / 4,775 / 4,772 / 4,805 (−2.2 %)**; 656: 4,801 / 4,823 / 4,806 / 4,840.
  Prefill KL (gpu-forward --prefill, wiki2_r0 / r1, natural_4097, code_4097, 12,400 positions): 164 0.097587, 492
  0.093842 (summation order; not worse).
- **Verdict:** ADOPTED (default 492).

## L-062 · Prefill: gate + up expert GEMMs in one launch
- **Evidence (ncu, 8k prefill):** `exl3_gemm2_grouped` gate / up launches (grid 10 × ~70) ran 1.18–1.29 waves per
  SM at 58–62 % SM throughput; the down launch (40 × 68, 4.7 waves) 75 %. Wave quantization, not the kernel.
- **Change:** `exl3_gemm2_grouped_gu` (grid 2 · N/64 × n_work): first half of the blocks = gate, second half = up, same
  body and tiles as the separate launches; both input rotations first, both output rotations after.
  `BESPOKE_PF_GU_FUSE=0`: two launches.
- **Result:** prefill logits byte-identical (gpu-forward --prefill, wiki2_r0, code_4097). c8k prefill passes, 2 rounds
  interleaved: separate 4,750 / 4,782 / 4,754 / 4,782 ms (one cold 5,513 dropped), fused 4,693 / 4,713 / 4,717 /
  4,724 ms (**−1.0 %**).
- **Verdict:** ADOPTED (default). Next prefill levers from the same profile: Hadamard rotation kernels ~11 % of
  prefill kernel time (rot_rows_in_g_w 173 ms, rot_rows_out_g_w 154, rot_rows_out_w 88, rot_rows_in_w 56 at 8k) —
  fuse into the GEMM loaders or at least rotate x once for gate + up; `exl3_gemm2` is compute-bound (78–79 % SM).

## L-063 · Prefill: gate / up output rotations + SwiGLU + down input rotation in one kernel
- **Change:** `gu_swiglu_rot_g_w` (per assignment row and 128-chunk: the exact operation sequence of rot_rows_out_g_w
  ×2, swiglu_flat, rot_rows_in_g_w) replaces four kernels and three f32 round trips per expert chunk when calibration
  stats / Hessians are off. `BESPOKE_PF_GU_CHAIN=0`: separate kernels.
- **Result:** prefill logits byte-identical (wiki2_r0, code_4097 vs the pre-L-062 run). c8k prefill passes, 2 rounds
  interleaved: separate 4,718 / 4,749 / 4,758 (one cold 5,710 dropped), chained 4,690 / 4,669 / 4,672 / 4,681 ms
  (**−1.1 %**).
- **Verdict:** ADOPTED (default). With L-061 / L-062: 8k prefill passes ~4,880 → ~4,680 ms today (−4 %).

## L-064 · Prefill is independent of the pass length (WORKPLAN step 8)
- **Sources found** (test: logits of positions 0–1,999 of code_4097 from a 2,000-token pass vs a 4,097-token pass,
  `sim/passlen.py`): before, mean KL 0.0277, no identical row (L-055 measured 0.034). Dense split-K off alone: still
  no identical row (KL 0.045). (1) **MoE combine order:** `moe_combine_csr` summed a token's experts inside a chunk in
  rank order into a local sum, then added it to `out` — grouping and order followed the chunk partition, which depends
  on T. (2) **Dense split-K:** the K-split count followed the row-tile count; the last micro-batch of a pass has fewer
  rows.
- **Change:** combine entries per token in chunk-local row order (= ascending expert id), accumulated sequentially into
  `out` across chunks (chunks are in expert-id order): every token sums its experts in expert-id order for any
  partition (`BESPOKE_PF_COMBINE_ORDER=rank`: old order within a chunk). Dense split-K computed at 1,024 rows (the
  micro-batch) from the weight shape only.
- **Result:** 2,000 of 2,000 rows identical (KL 0) between pass lengths, with split-K on (default target 492).
  Prefill KL vs BF16, 12 cases (wiki2_r0–r9, natural_4097, code_4097; 29,224 positions): expert-id order 0.0834
  (p99 1.18), rank order 0.0806 (p99 1.03), f64 accumulation in expert-id order 0.0841 (an almost exact sum is no
  better: the rank-order difference is rounding variation, which prefill amplifies — L-048 / L-055). f64 accumulation
  (+1.5 % time) deleted. c8k prefill passes 4,593–4,631 ms (warm), unchanged or faster.
- **Verdict:** ADOPTED (default). Prefill checkpoints at any position are now exact: a prompt prefilled in segments
  gives the same logits as in one pass (enables exact mid-pass checkpoints / caching, L-055 reopen).

- **Fix (2026-11-10):** a single-case reproducer appeared (`BESPOKE_PROF=ev`, one case, 1,024-token prompt; also
  `BESPOKE_GRAPH=0`). `BESPOKE_DBG_VA=1` now also logs every raw async copy's destination (`[cp]` lines). The faulting
  write (0x8_dc000000) was a prefill-pool copy (copy stream) straddling a boundary inside the *live* pool allocation
  (0x8bb376000..0x8f82fdf00, 975 MiB): the stream-ordered allocator, asked right after the elastic slots'
  stream-ordered free and sized counting that not-yet-released memory, gave a fresh range whose upper part was not
  mapped (FAULT_PDE) when the copies reached it. Fix: drain both streams, trim the stream-ordered pool, size the pool
  from the real free memory (the "spare" accounting removed), and allocate it with a synchronous `cuMemAlloc`; its
  guard synchronizes the context before `cuMemFree`. A first version sized the pool before the trim → intermittent OOM
  in a later temporary (fixed by sizing after the trim).
- **Verified:** the profiler reproducer ×2, the 5-case multi-case reproducer ×2, graphs off: all complete, no Xid;
  prefill logits byte-identical (wiki2_r0, code_4097); API matrix and the full depth sweep through the shell, no Xid
  (prefill 1,191–1,460 t/s). Cost: warm c8k prefill 4,621–4,674 vs 4,593–4,631 ms (≤ +1 %); the first prefill after
  load was 7.8 s vs 5.2–5.7 s cold before (not investigated).

## L-065 · Mid-pass prefill checkpoints (W1 step 7 tail) · 2026-11-11
- **Problem:** the server prefilled in segments to take state checkpoints at the previous / last turn start: a fresh
  prompt took three passes (to the previous turn start, to the last turn start, then a ≤ 8-token tail), and a cached turn
  two (to the turn start, then the tail). Each pass re-streams the non-resident experts; the tail alone measured
  75–216 ms per request.
- **Change:** `prefill_ckpt(tokens, cks)` with up to two checkpoint rows per pass. `conv4_seq`, `gdn_seq2` and
  `ple_conv_seq` take `(ck, shadow, ck2, shadow2)` and write the state *before* row ck into the shadow buffers (or after
  the loop when ck == T). Attention KV needs nothing. The snapshots land in the existing `snaps` slots, as if
  `state_snapshot` had run there. SDK `Backend::prefill_ckpt` defaults to the old segmented path; the server builds
  `cks` from `prev_turn_start` (when it is more than 256 past the reuse point) and `turn_start`, then prefills once.
  `BESPOKE_PF_CKPT=0` restores the old path. `gpu-ckpt-check` (`--back`, `--back2`) compares a mid-pass checkpoint with
  a segmented one.
- **Identity:** the main model's checkpoint is byte-identical to the segmented one (5 cases, one and two checkpoints;
  relies on L-064). Only the MTP layer's last row before each checkpoint differs. That row is filled after the next
  token is known, by a different numeric path; drafts can change, the main model cannot.
- **Timing** (`tools/pcache_test.py` through the shell, 2 conversations × 3 turns, arms interleaved):
  - Prompt time from the client, 3 rounds: fresh ~6.5k prompts 4,049–4,790 → **3,757–3,952 ms**. Cached turns with the
    same input: 39x–42x ms → 399–41x ms (≈ −10 ms).
  - Server prefill time (`BESPOKE_PF_TIME=1`, 2 rounds): fresh 4,527–5,134 → **4,238–4,443 ms**; cached 75-token turns
    411–431 → **370–391 ms**.
  - The cached-turn gain is smaller than the old tail cost: one 75-token pass touches about as many experts as 68 + 7
    tokens did in two.
- **Verdict:** ADOPTED (default).

## L-066 · MTP layer experts pinned (BESPOKE_MTP_PIN) — REJECTED; L-067 draft-head subset (BESPOKE_MTP_DHEAD) — opt-in
- **Why (Strata parity, WORKPLAN N.3a):** Strata's drafter has a dedicated 868 MiB VRAM region (all draft-layer experts
  resident) and a draft head over a frequency-chosen 106,299-token subset (`rt/draft_vocab.bin`, 212.9 MiB); its draft
  step costs 0.6 ms (STRATA_MTP_PROFILE), ours ~1.6–1.9 ms GPU + ~1 ms host per call. L-054 had tried "ids < N" — not
  Strata's method (frequency subset).
- **Built:** `ExpertCache::pin_layer` (infinite score, chunks never released); `make-draft-head` (head rows for the
  subset, reconstructed from EXL3, int8 + f16 scale per 32, 275.7 MiB) + `BESPOKE_MTP_DHEAD` (greedy drafts over the
  subset via gemv wtype 3, ids mapped back).
- **Result (`sim/n3a2`, clean, 5 cases × 2, interleaved, ms/token):** base 15.75, PIN 15.84 (+0.6 %: drafting −0.2 ms,
  verify +0.5 ms from the 512 lost slots), PIN + DHEAD 15.55 (−1.3 %: drafting −1.3 ms per round, acceptance
  2.37 vs 2.40 tok/round). With Strata's draft settings (L-068): k4p7 14.52 vs k4p7 + DHEAD 14.44 (−0.5 %, noise).
  Output identical in every run.
- **Verdict:** PIN REJECTED (the drafter's cost is not its expert misses). DHEAD kept opt-in (within noise for 276 MiB
  of VRAM); reopen with a smaller int4 subset head or a device-side draft chain.

## L-068 · Draft settings: 4 drafts cut at p < 0.70 (Strata's --spec 4 --spec-min-p 0.70) — ADOPTED
- **Method parity:** Strata drafts up to 4 MTP tokens while the draft layer is ≥ 70 % sure (~1.4 drafts per window);
  our server drafted k = 2 always (BESPOKE_SPEC_K default 2, PMIN 0), while gpu-spec-eval defaults to k = 3, pmin 0.5
  (so earlier A/Bs did not measure the server's setting).
- **Result (`sim/n3k`, 5 cases × 2, interleaved, ms/token):** k2p0 (server) 15.97, k3p5 (tool) 15.81, **k4p7 14.52
  (−9.1 % vs the server)**, k3p5 + DHEAD 15.50, k4p7 + DHEAD 14.44. Verify 29.0 → 27.1 ms per round (fewer rows on
  average: fewer distinct experts), 2.24 → 2.33 tokens per round. Spec output identical to plain decoding in all runs.
- **Verdict:** ADOPTED: BESPOKE_SPEC_K default 4, BESPOKE_SPEC_PMIN default 0.7 (server and core).

## L-069 · In-prompt checkpoints every 16,384 fresh tokens (BESPOKE_PCACHE_EVERY) — ADOPTED
- **Strata parity:** `--prompt-cache-every 16384` (default): its W5 64k cases resumed 16,384 cached tokens, its 60k
  depth case 49,152; ours resumed only at turn starts.
- **Built:** passes end at 16,384-token boundaries of the read (prefill is pass-length independent, L-064) and the
  state is snapshotted there (snapshot slots 4 → 8, BESPOKE_SNAPS); exported checkpoints carry the earlier states in
  a trailer (KV once: a prefix of the checkpoint's); the prompt cache keeps each entry's points and resumes at the
  largest one inside a shared prefix (`import_checkpoint_at`; unit test).
- **Result (`sim/ckin`, W5 code-1 32k then its 64k variant, greedy 48 tokens):** the 64k prompt resumes 16,384 tokens
  (`cache_n` 16384) and its output is identical to a run without in-prompt checkpoints (md5 a5c3f1189d); 64k prompt
  time 51.1 → 40.8 s (−20 %); 32k unchanged (21.7–21.9 s).
- **Verdict:** ADOPTED (default on). The live path resumes at the snapshot without the prompt cache as well.

## L-070 · Shared expert launched before the routing round trip (BESPOKE_PF_SHARED_EARLY) — REJECTED
- **Why:** the prefill MoE's host planning per layer (routing DtoH → grouping → 5 MiB metadata upload, ~7 ms per
  layer per 16k pass) leaves the GPU idle; the shared expert does not depend on the routing.
- **Result (`sim/ckin`):** 32k prefill 21.80 vs 21.85 s (default) — no gain (the GPU work it moves is too small, or
  the planning is not the critical path any more). Removed from consideration; code kept opt-in.

## L-071 · Next pass's n-gram rows warmed during the current pass (BESPOKE_PF_WARM) — ADOPTED (default on)
- **Why:** the 32k profile showed ~1.2 s of GPU idle between passes while 16k tokens' n-gram rows were read (random
  NVMe reads). **Test so far invalid:** the ckin arms repeat the same prompts, so the rows were page-cache hot after
  the first arm (on 21.85 / nowarm 21.77–21.86 s at 32k).
- **Cold-row test (`sim/warm`, a different W5 32k case per arm, BESPOKE_PF_TIME gather times):** second pass's
  gather 1,296 ms with warming off vs 120 / 169 ms with it on (first pass 1.1–1.4 s either way: nothing to overlap);
  later repeats are page-cache hot (117–261 ms both). ~1.15 s saved per extra 16k pass on cold rows.

## L-072 · CPU share of decode misses with method parity (same EXL3 weights, AVX2) — measured, not viable now
- **Method parity:** Strata computes ~3/4 of its decode misses on the CPU from the GPU's own weights (~85 µs per IQ
  expert, 25 GB/s); our L-060 used a separate 4-bit encoding (different, larger). Built the parity version: an AVX2
  kernel over the pinned EXL3 store itself (bespoke-cpu `exl3.rs`: 8 trellis states per 64-bit load, exact f16 values
  via F16C, sequential tile order; matches the reference at K = 3 / 3.5).
- **Speed (VENE i5-12400F, `cpu_exl3_bench`, 64 distinct experts):** 547–645 µs per expert on 6 threads (2.7–3.1 ms
  on 1); same on cherry (Ryzen 5 5500). The trellis decode alone is ~2.6 ns per 8 weights per core (microbenchmark):
  ~0.25 ms per expert is the floor, 3× Strata's IQ cost. A token's ~48 misses would need ~26 ms of the pool per token.
- **Upper bound of the miss path (`sim/n3skip`, BESPOKE_STAGE_SKIP=1, wrong output, timing only):** plain decode
  17.41 → 15.24 ms per token (−12.5 %); verify per round 29.4 → 23.9 ms (spec numbers not comparable: the skipped
  experts change the text).
- **Verdict:** NOT VIABLE NOW: at ≤ ~1/3 of misses the CPU share is worth ≤ ~4 % and competes with the staging copies
  for DDR. Kernel kept. **Reopen if:** a CPU-friendly encoding of equal KL for the cold experts (quant kit), or a CPU
  with much higher SIMD throughput.

## L-073 · Decode attention v2 (BESPOKE_ATTN_V2): 32-key chunks + one butterfly for all heads — opt-in (KL slightly worse)
- **Why (Strata's attn_chunk):** our partial kernel ran ~64 blocks per row on 82 SMs and reduced each key's dot for
  each of the G = 12 heads separately (60 shuffles per key); v2: ~130 blocks, one transposed reduction (16 shuffles).
- **Result (`sim/n3attn`, 5 cases × 2):** plain decode 17.45 → 17.22 ms/token (−1.3 %); spec numbers not comparable
  (the summation order changes the greedy text). KL (owner's method, 9 cases, decode path, `sim/attnkl`): 0.0965 vs
  0.0948, top-1 89.86 vs 90.28 % — slightly worse for −1.3 %: not adopted (quality first). Reopen with the same
  per-head reduction order as v1 (identical numerics) or as part of a fused verify attention.

## L-074 · f16 slab accumulation in the prefill EXL3 GEMMs (BESPOKE_PF_H16ACC) — REJECTED
- **Hypothesis:** the GEMMs are capped by GA102's f16-in / f32-accumulate tensor rate (~35 TFLOPs), f16 accumulation
  runs 2×. **Result (`sim/n3c`):** prefill KL 0.1689 vs 0.1683 (12 cases, neutral), but 32k 22.5 vs 21.9–22.8 s and
  64k 41.4 vs 39.8–40.7 s: no gain — the EXL3 GEMMs are not tensor-pipe bound (decode / issue / latency; ncu next).

## L-075 · QSA block scores on tensor cores (BESPOKE_PF_QSA_TC) — ADOPTED (default on)
- **Why (Strata's block_scores_tc):** `qsa_score_rows` (a warp per query × block, 4 shuffle-reduced dots) took 0.96 s of
  a 32k prefill (Strata 0.22 s); the work is quadratic in the prompt. Built a WMMA kernel: 64 queries × 64 blocks per
  CTA, one f16 GEMM per indexer head (f32 accumulate), relu + head sum in registers, causal mask on store.
- **Result (`sim/n3c`):** prefill KL 0.1674 vs 0.1683 (12 cases); 32k 20.87–21.06 vs 21.88–22.83 s (−5 %), 64k
  (16k resumed) 37.0–37.2 vs 39.8–40.7 s (−8 %); greedy output identical (md5) on both prompts.

## L-076 · Verify GDN over all rows in two launches (BESPOKE_GDN_ROWS) — REJECTED for now (not bit-identical)
- **Built:** conv4_rows + gdn_rows (state column in registers across the rows, gdn_step's per-row arithmetic).
- **Result (`sim/n3gdn`, k4p7, 5 cases × 2):** spec output no longer equals plain decoding (identical prefix 77–474 of
  512 on 4 of 5 cases; base 512/512 everywhere), so the timing (14.18 vs 14.51 ms/token) is confounded by different
  text. Cause not found (arithmetic intended identical; rollback path recomputes with gdn_step). Opt-in kept.
- **Reopen:** find the divergence (compare one verify's state against T gdn_step launches on the same inputs).
- **L-068 update (sampled serving):** the W1–W5 re-run with k = 4 / 0.70 lost on sampled W1 (63.8 vs 68.2 t/s): the
  sampled path cut only from the second draft. Cut from the first draft (as Strata and the greedy path): shell A/B
  (`sim/samp`, W1 4 cases × 2,000 tokens + W2 6 prompts, owner's sampling, 2 reps interleaved): k2p0 61.8 / 61.9 t/s,
  **k4p7 64.6 / 63.2**, k4p7 with the old rule 62.4 / 61.0; W2 median 64.9 / 62.9 vs 65.2 / 64.5 vs 61.6 / 63.6.
  Adopted (+~3.5 % on sampled W1); acceptance 0.73–0.78 vs 0.66–0.70, drafts per token 0.77–0.80 vs 0.83–0.86.

## L-077 · Two-phase draft picks, only the one the caller reads (BESPOKE_PICK2) — ADOPTED (default on)
- **Why (Strata: argmax + prob 0.013 ms per draft step):** our one-block `topk32_vocab` (0.13 ms) and `argmax_prob`
  (0.09 ms) ran over the 248k-token head on every draft, both of them, while the greedy path reads only the argmax
  and the sampled path only the top-32. Built `argmax_part` / `argmax_final` (online softmax per block, ties to the
  lower id) and `topk32_part` / `topk32_merge` (per-block top-32 from per-thread top-4, then a 2,048-candidate merge);
  the MTP graph is captured per pick mode.
- **Result (`sim/n3pick`, k4p7, 5 cases × 2):** drafting 5.2 → 4.7 ms per round, 14.55 → 14.38 ms per token (−1.2 %);
  spec output identical to plain decoding on every case.

## L-078 · Prefill EXL3 GEMM v3 with shared decode (BESPOKE_PF_GEMM3) — REJECTED
- **Change (L-050 reopen condition):** 8 warps over 32 columns × 256 tokens, each warp decodes one of the slab's 8
  weight tiles into shared memory, every warp applies one tile to its 64 tokens: 1/4 of gemm2's decode per token, same
  per-output mma order. **Result (`sim/g3`):** logits byte-identical (code_4097, natural_4097); 32k 22.9 / 23.2 vs
  23.0 / 22.3 s, 64k 40.0 / 40.2 vs 37.9 / 38.1 s — no gain (slower at 64k). The decode is not the GEMMs' limit at
  these shapes either (with L-074: neither the tensor pipe nor the decode); ncu next.

## L-079 · Prompt-cache RAM 24 GiB (Strata keeps 40 GiB) — REJECTED, 8 GiB kept
- **Why:** with 8 GiB, the W5 / depth-sweep 32k–64k checkpoints (1.2–2.3 GB each) spill to disk and resuming them takes
  1.35–1.8 s vs Strata's ~0.8 s.
- **Result (`sim/arena`, W5 code-1 32k then 64k, interleaved ×2):** 32k prefill 20.9 / 21.0 s (8 GiB) vs 22.4 / 21.9 s
  (24 GiB), 64k (resumed 16k) 37.7 / 37.3 vs 37.4 / 37.1 s. The page-locked arena leaves less page cache for the
  n-gram rows (available 68 → 51 GB), so fresh prompts read more of them from disk. Reopen with a cheaper resume from
  disk (pinned bounce reads) or the n-gram table in a dedicated RAM cache.

## L-080 · Sampling candidates on the device (BESPOKE_CANDS, top-32 per verified row) — ADOPTED (default on)
- **What:** in sampled serving, each verified row returns its top-32 (logit, id) pairs instead of the full logits
  whenever the sampler's distribution is fully determined by them (`cands_exact`: top-k ≤ 32, or min-p / top-p mass
  inside the 32); otherwise the full row as before. Unit test: same distribution as the full-logit path.
- **Result (`sim/cands`, through the shell, owner's sampling, W1 4 × 2000 tokens + W2 6 prompts, interleaved ×2):**
  W1 68.4 / 63.2 t/s (off) vs 68.5 / 64.3 (on), W2 median 65.1 / 62.7 vs 64.5 / 65.1. +0.9 % W1, +1.4 % W2 — within
  run-to-run noise but never worse; it removes ~1 MB of DtoH per verify round. Kept on.

## L-084 · Prefill GDN scan v3 (BESPOKE_PF_GDN3=1: per-token prep for all tokens, barrier-free recurrence) — REJECTED
- **What:** `gdn_prep` computes the q / k normalization, beta and decay of every token up front; `gdn_seq3` runs the
  recurrence with gdn_seq2's arithmetic and no per-token barriers.
- **Result (`sim/gdn3`):** prefill logits bit-identical (code_4097, natural_4097). W5 code-1 32k / 64k (16k resumed),
  interleaved ×2: v2 23.3 / 37.9 s and 21.6 / 38.7 s; v3 23.0 / 40.4 s and 23.0 / 40.6 s. No gain at 32k, +5 % at
  64k (the prep pass is an extra full read / write of the gate inputs). Kept opt-in. Strata's tensor-core chunked scan
  (0.50 vs our 1.81 s per 32k) is the method to copy instead; reopen as that.

## L-081 · Prefill EXL3 GEMM: cp.async double-buffered activation slabs — KEPT (neutral, identical)
- **Why (ncu, `exl3_gemm2`, 1k-token chunk):** 56.8 % SM, 9.6 % DRAM, issue busy 36 %, 0.77 eligible of 4.82 active
  warps, 12.4 cycles per issue; top stall long scoreboard (4.45 per issue), the synchronous slab load before each
  barrier. Built: the next 64-k slab streams in by cp.async while this one is used (sX 2 × 64 rows, 18 KB).
- **Result (`sim/slab`):** prefill logits bit-identical (code_4097, natural_4097). W5 code-1 32k 23.1 / 21.6 s, 64k
  (16k resumed) 38.4 / 38.8 s vs the same build's predecessor 23.3 / 21.6 and 37.9 / 38.7 (sim/gdn3 base arm): no
  end-to-end change above the ±4 % run-to-run spread. Kept (identical, never slower); the stall moved, the kernel
  stays latency-bound on the trellis decode + shuffles. A kernel-time comparison (nsys) is needed for the next GEMM
  step, end-to-end prefill is too noisy for single-kernel changes.

## L-082 · `exl3_gemm2_lb8`: 64 registers, 8 blocks / SM (BESPOKE_PF_G2LB=1) — REJECTED (opt-in)
- **Why:** 72 registers → 7 blocks of 128 threads per SM: a 1k-token chunk's 640 blocks over 82 × 7 = 574 slots run
  as 1.1 waves. `__launch_bounds__(128, 8)`: 64 registers, 48 B of spills.
- **Result (`sim/slab`, interleaved with L-081):** identical logits; 32k 22.0 / 22.1 s, 64k 39.2 / 39.3 s vs 23.1 /
  21.6 and 38.4 / 38.8: no gain (the spills and the tail cancel). Reopen with a re-tiled kernel that fits 64
  registers without spilling.

## L-083 · Verify attention batched over the draft rows (attention_rows_core) — ADOPTED (default on)
- **Why:** the verify step ran the whole decode attention once per row (prep, indexer, block scores, selection,
  GQA partials, merge: ~6 launches a row, grids of nkv × chunks, a fraction of the 82 SMs). Strata's decode
  attention is 0.38 s per 512 tokens at 8k vs our 1.07 s.
- **What:** the same kernels with the row as an extra grid dimension (`*_r` wrappers over shared `__device__`
  bodies: per-row pointers and scalars, identical arithmetic); the indexer stays per row (a block completing at row r
  reads the raw keys of earlier rows). Falls back to the per-row loop when the rows straddle the QSA budget or a
  non-default attention kernel is selected. BESPOKE_ATTN_ROWS=0 restores the loop.
- **Result (`sim/slab`, greedy gpu-spec-eval, k 4 / pmin 0.7, interleaved ×2):** speculative output identical to
  plain decoding in all 28 runs; 1k prompts (dense) 14.93 vs 15.16 ms/token (−1.5 %), 4k prompts (QSA) 12.20 vs
  12.54 (−2.7 %; verify 35.5 vs 36.8 ms per round). The gain grows with depth (more QSA work per row).

## L-085 · Chunked tensor-core GDN prefill scan (gdnc_prep + gdnc_scan) — ADOPTED (default from 128 tokens)
- **Why (Strata's gdn_tc_scan, method parity):** our token-sequential `gdn_seq2` took 1.81 s of a 32k prefill vs
  Strata's chunked tensor-core scan 0.50 s.
- **What:** the WY form of the gated delta rule in 32-token chunks (T = (I + A)^-1 by forward substitution, P, D =
  T Y; see the kernel comment). `gdnc_prep`, a block per (chunk, key head): normalized k / q, T, P, per-token
  scalars. `gdnc_scan`, a block per value head (8 warps × 16 value columns): the state S^T in m16n8 accumulators,
  every product an m16n8k16 bf16 mma whose A operand comes straight from the previous accumulators; k / q images
  double-buffered by cp.async, v / T / P staged for the next chunk after their last read (97.8 KB of shared memory).
  Own numerics instead of Strata's power-of-two-scaled f16 hi / lo split: bf16 hi / lo split (bf16 keeps f32's
  exponent, so nothing to scale), three products (hi.hi + hi.lo + lo.hi), f32 accumulation. Super-blocks of 2,048
  tokens; the call splits at mid-pass checkpoint positions (the scan ending there writes the snapshot).
  BESPOKE_PF_GDNC=0 restores gdn_seq2.
- **Result (`sim/gdnc`, `sim/gdnk`):** KL vs BF16 on 12 cases 0.16699 vs 0.16738 (top-1 0.9003 vs 0.9006), no NaN,
  mean |Δlogit| 0.09–0.16 (reordered sums in a 3-bit model). Kernel time (nsys, code_4097 + natural_4097): 382 ms
  gdn_seq2 → 152 ms (scan 102 + prep 50), −60 %; all kernels 4,234 → 4,006 ms. W5 code-1 through the shell,
  interleaved ×2: 32k 21.0 / 21.1 s vs 22.8 / 21.8 (−5.6 %), 64k (16k resumed) 36.8 / 37.5 vs 36.8 / 38.5 (−1.4 %);
  greedy output identical (md5) at both depths. Remaining vs Strata (~0.72 vs 0.50 s per 32k, extrapolated): the
  prep (a third of the time; Strata folds k / q images into one prep pass with T / P as we do) and the scan's
  single-buffered v / T / P.

## L-086 · int4 draft head over Strata's 106k-token subset — ADOPTED (VENE config); MTP pin re-checked — REJECTED
- **Why (draft step, nsys node trace, code_4097 at 4k):** 1.38 ms of kernels per MTP call vs Strata's 0.6 ms per
  step: the EXL3 lm_head GEMV 642 µs (248k rows), the missed-expert copy `moe_stage` on the critical path 234–304 µs
  (the hit experts finish in 66 µs and wait), the rest ~0.45 ms (~70 small kernels).
- **Built:** `make-draft-head --bits 4` (BDH4: int4 + f16 scale per 32, 146 MiB for 106,299 rows; `--vocab all` for
  the whole vocabulary, 341 MiB) and `gemv_q4_rows` (16-byte loads, 4 rows a warp, x in padded shared memory;
  BESPOKE_Q4_GEMV=0 → the generic gemv).
- **Result (`sim/dh4`, `sim/dh4b`, greedy gpu-spec-eval k4p7, 5 cases × 2, ms/token):** EXL3 head 14.35 / 13.97;
  int8 106k 14.29; int4 106k 14.11 (generic gemv) / 13.67 (gemv_q4: −2.1 %, drafting 4.7 → 3.5 ms per round,
  acceptance 2.34 → 2.29 tok/round); int4 full vocabulary 14.41 / 13.84 (no acceptance loss, but 2.3× the bytes).
  Output identical to plain decoding in all 40 runs. Sampled through the shell (`sim/dhs`, W1 4 × 2000 + W2 6, ×2):
  W1 65.8 / 67.7 (off) vs 66.7 / 65.9 (on), W2 median 67.5 / 67.7 vs 69.1 / 68.8.
- **MTP pin with the int4 head (`sim/pin2`):** the pin works (draft kernels 931 → 674 µs per call, moe_stage 239 →
  1 µs), but verify +0.5 ms per round from the 540 MB of lost cache slots: 13.83 vs 13.70 ms/token. Stays rejected;
  the L-043 reopen condition (a drafter small enough to be resident) still holds.

## L-087 · Prefill EXL3 GEMM: trellis words staged in shared memory — ADOPTED for the dense GEMM
- **Why (ncu, L-081):** after the activation slab went async, the remaining long-scoreboard stalls are the trellis
  word loads (a one-k-tile register prefetch, then 3 shuffles a lane per k-tile).
- **What:** each 64-k slab's words for the warp's 4 tiles are staged by cp.async with the activations (double
  buffered, 8 KB) and read from shared memory (no shuffles). 26.6 KB of shared memory a block (3 blocks per SM vs 5).
- **Result (`sim/g2sw`, nsys, gpu-forward --prefill code_4097 + natural_4097):** logits bit-identical. exl3_gemm2
  1,101 → 1,059 ms (−3.8 %); grouped_gu 568 → 591 ms (+4 %), grouped 290 → 306 ms (+5.5 %): the expert GEMMs lose
  more to occupancy than they gain. Default: the dense kernel only (BESPOKE_PF_G2SW=0 off, =all also the grouped).
- Note: L-081's double-buffered slab (18.4 KB) already cut residency from 7 to 5 blocks per SM; a smaller slab
  padding or dynamic shared memory sized by the tensor's KA would recover occupancy for both.

## L-088 · n-gram rows warmed at pass start, gathered at the PLE layer — REJECTED (reverted)
- **Why:** the pass's n-gram rows are first needed at layer 2 (`ple_layer_ids` [2]); the eager gather at pass start
  (cold NVMe reads, ~1.2 s per 16k pass) stalls the GPU. Warm them in background threads at pass start, gather at
  the PLE layer, so the reads overlap the embedding upload, the pool setup and layers 0–1.
- **Result (`sim/nglazy`, W5 code-1, page cache of the n-gram file dropped before each run, interleaved ×2):** 32k
  21.61 / 21.88 s (eager) vs 21.70 / 21.68 (lazy); 64k 35.1 / 37.1 vs 36.7 / 37.2. Neutral: layers 0–1 are too short
  to hide the reads. Reverted. The remaining lever is a smaller first pass (warm the rest during it) or an n-gram RAM
  cache.

## L-089 · Expert prefetch for verify steps (next layer's router on this layer's MoE input) — REJECTED (reverted)
- **Why:** BESPOKE_STAGE_SKIP bound (`sim/sblk`, k4p7, 5 cases): verify 29.2 → 22.0 ms per round, drafting 4.0 →
  1.8 ms without the missed-expert copies — misses now cost ~25 % of decode. PCIe is busy only ~16 % of a round;
  the cost is serialization (a layer's copies start at its own routing and the layer waits for them). More copy
  blocks per expert: 4 −2.6 %, 8 −1.9 % (one rep, noise level). Our own method (Strata hides misses with its CPU
  share instead): predict layer l+1's experts from layer l's MoE input (recall ~0.57 of misses, measured earlier)
  and stage them while layer l's MoE and layer l+1's mixer run.
- **Built:** on a side stream after layer l's staging copies: layer l+1's router GEMV + top-k, `pf_plan` (predicted
  non-resident experts get staging slots from the shared counter, `pf_tab[l+1][e]`), `moe_stage` copies;
  `moe_desc_uniq` of layer l+1 takes a prefetched slot as staged (phase 1, no copy), records it as slot + 0x100000
  (host admission D2D as for staged experts). v1 on the copy stream, all 10 picks a row; v2 on its own stream, each
  row's top K picks.
- **Result (greedy gpu-spec-eval, 5 cases, interleaved; output identical to plain decoding in every run):** v1 15.46
  vs 14.71 ms/token (+5 %; verify +0.9, drafting +1.0 ms per round). v2 (sql_code, one rep): verify 30.5 (off) vs
  32.5 (K 4), 32.8 (K 2), 34.4 (K 10) ms per round; drafting 4.7 vs 5.5–7.6 ms. The extra router / plan / copy
  work and the wrong guesses' PCIe traffic cost more than the hidden latency. Reverted.
- **Reopen if:** a much better predictor (recall at small K), or copies by the copy engine without SM work.

## L-090 · CPU share of misses on the EXL3 store, integer kernel (BESPOKE_CPU_TIER=exl3) — IN PROGRESS (opt-in)
- **Why (N.5a):** misses cost ~25 % of decode (STAGE_SKIP bound); per verify round we take ~100–160 distinct misses
  (~250 MB over PCIe, BESPOKE_STAGE_STATS) where Strata takes ~175 but copies only ~44 — its CPU computes the rest
  at ~85 µs per expert. L-072 (CPU EXL3 decoding to f16: 547–645 µs per expert) had called this a format no-go;
  nasone32/Strata-EXL3-fork (owner's pointer) shows it is not: a mul1 weight is linear in the byte sum of
  state · 0x83DCD12D, so Σ w·x is integer byte sums times int8 activations — no float decode at all.
- **Built (bespoke-cpu `exl3.rs`):** `gemv_inner_q8r` for integer rates (84 % of the 3.18 quant's expert
  projections are K = 3, the rest 3.5 → the step kernel `gemv_inner_q8`): per tile row two 8-lane half-rows; the
  tile's words rearranged to planar order in registers (vpermd + blend, no store-forwarding stalls) so each
  half-row's window words are one vpermd (none when the lanes are in order) and one constant shift; one AVX-VNNI
  vpdpbusd per 8 weights; int8 activations per 128-input (Hadamard) block, integer accumulation, exact −510·Σq
  correction (rel. L2 vs the f32 kernel ≤ 1 %). The row plan is a compile-time constant per K and all 32 half-rows
  are expanded with literal indices (macro) — the decisive step: 235 → 130 µs per 2560×640 GEMV on one core
  (0.35 cycles a weight). Engine: `CpuTier::open_exl3` points every main-layer expert at the pinned store in place.
- **Numbers (VENE i5-12400F, 6 cores, AVX-VNNI):** one expert (gate + up + down, 1 row) 1 thread 437 µs, 5 threads
  149 µs cold (bench) / 232 µs inside the engine; Strata 85 µs. Engine A/B (`sim/cpux2`, greedy k4p7, 5 cases):
  GPU only 13.64 ms/token; one CPU expert per layer 16.18; two 19.98; 25 % split 17.50 — still a loss (each layer
  waits for its CPU expert; break-even needs ≤ ~150 µs inside the engine).
- **Next:** parallel input prep / output rotation (≈ 30 µs serial per expert now), worker placement vs the engine's
  host thread, multi-row cost (T5 516 µs).
- **L-090 (cont., 2026-11-13):** kernel work, single core, one 2560×640 GEMV: K a const generic (no runtime
  divisions) 520 → 403 µs; planar build in registers + row-pair accumulators 403 → 228 µs; all 32 half-rows
  expanded with literal indices into the compile-time plan 235 → 130 µs. Whole expert, 5 threads: 745 → 120 µs
  (bench); batched posts (`forward_q8_batch`, every phase split by 128-block) ~118 µs per expert at 3 a batch.
  Per core our kernel (437 µs / expert) matches Strata's (≈ 510 µs: its 85 µs is 6-thread throughput at ~1.14 rows).
- In the engine an expert first cost ~195 µs: 16 % of experts are half-integer rate and fell to the step kernel
  (~600 µs) — the tier now takes integer-rate experts only (139 µs in the engine). Engine contention ruled out (the
  bench runs 119 µs while the engine decodes), as were PCIe contention (STAGE_SKIP: −7 %) and page size.
- Quality: every integer-rate expert forced onto the CPU (84 % of expert compute): KL vs BF16 0.1198 vs 0.1116;
  50 % of misses (≈ 5 % of compute): int8 0.1167, f32 activations 0.1153; a GPU-only control with another summation
  order 0.1134 (KL vs the GPU run 0.016, larger than the CPU runs' 0.010) — within run-to-run noise of this
  recurrent 3-bit model.
- Why every CPU share lost: (1) the GPU spins ~44 µs per verify layer in cpu_gather_rows + 7.6 µs per post; (2) far
  more: CPU-computed misses were admitted into the cache by HtoD copies on the main stream (17–41 per round, ~2 MB
  each) and the churn raised misses per round from ~50 to 78–137 (BESPOKE_STAGE_STATS). Strata does not upload what
  its CPU computes. Testing BESPOKE_ADMIT_STAGED=1 with the CPU shares.
- **L-090 result (2026-11-13, sampled shell A/B `sim/cpuw`, W1 4 × 2000 + W2 6, ×2):** GPU only W1 64.4 / 68.3,
  W2 68.3 / 68.7; staged-only admission (L-092) 67.9 / 69.9, 68.8 / 70.9; + CPU 30 % of misses 65.5 / 65.8,
  66.7 / 66.8; 50 % 57.2 / 57.7, 60.1 / 57.9. The CPU share still loses ~5 % against staged-only admission. Read: a
  layer's 2–3 staged copies run in parallel and are partly latency-bound (2 blocks an expert), so moving one expert
  to the CPU barely shortens the GPU's phase-1 wait, while the CPU's answer (120–140 µs at 1 row, more with rows)
  arrives after the copies would have. Kept opt-in (correct: forced CPU in plain and verify gives identical output;
  quality within noise). Reopen: copies made bandwidth-bound (then fewer copies = shorter wait), or a CPU fast enough
  to take a layer's every miss.

## L-092 · Staged-only expert admission (BESPOKE_ADMIT_STAGED=1) — ADOPTED (VENE config)
- **Why (N.5a counters):** besides the D2D admissions from staging slots, misses that were not staged (staging
  overflow; the CPU tier's) were admitted by HtoD copies on the main stream (~2 MB each, ~100 µs of PCIe), and
  admissions churn the cache.
- **Result:** greedy k4p7 (5 cases × 2): 13.53 vs 13.67 ms/token (drafting 2.7 vs 3.5 ms per round); sampled shell
  W1 67.9 / 69.9 vs 64.4 / 68.3 t/s (+3.8 %), W2 median 68.8 / 70.9 vs 68.3 / 68.7 (+2 %). Output unchanged in kind
  (residency only).

## L-091 · Decode attention v3 (Strata's attn_chunk_kernel_pre75 method; BESPOKE_ATTN_V3=1) — opt-in (neutral at 1k / 4k)
- **What:** same blocks and layout as attn_partial_gqa; q heads in shared memory (attn_partial_gqa: 134 registers, one
  block an SM), two keys a step, one transposed butterfly for all heads, key-major probabilities (three float4 reads
  a key), four value loads in flight. Single-row and verify-row kernels share the body (verify stays identical).
- **Result (`sim/attn3`, greedy k4p7, ×2):** 1k 13.65 vs 13.67 ms/token, 4k 12.34 vs 12.31; output identical to plain
  decoding in all 28 runs. At these depths partial attention is ~2 % of decode. Recheck at 8k–32k.
- **Also (bespoke-cpu, L-090):** the half-integer gather kernel: 3.5-bit GEMV 595 → 239 µs, expert 180 µs (5
  threads); tests pass (K 2.5 / 3.5).

## L-093 · Refill the expert cache after a prompt (BESPOKE_PF_REFILL=1) — opt-in (neutral)
- **Why (Strata "lent slots refilled", SlenderEngine's parallel refill):** slots a prompt borrows or releases come
  back empty and refill on demand during decode; refill them at once with the best evicted experts (scores in hist).
- **Result (`sim/refill`, depth sweep through the shell, ×2):** decode aggregate 62.1 / 64.7 (on) vs 64.2 / 64.1
  (off); prompt time sum 174.3 / 172.9 vs 174.6 / 174.3 s. Neutral: with staged-only admission (L-092) and the
  pass sizes here the prompt empties too little of the cache to matter. Depth-sweep decode is now ~64 t/s
  aggregate (1112d: ~55).

## L-094 · Prefill EXL3 GEMMs: activation fragments by ldmatrix.x4 — ADOPTED
- **Why (ncu `exl3_gemm2_sw`, after L-081 / L-087):** long-scoreboard stalls now minor; the top stalls are wait and
  short scoreboard (shared-memory loads), with 3 blocks an SM (theoretical occupancy 25 %, 2.69 active / 0.57
  eligible warps a scheduler); tensor pipe active 42 %, issue slots busy 43 %. The B fragments were 16 LDS.32 per
  k-tile per warp.
- **What:** one ldmatrix.m8n8.x4 delivers two token groups' b0 / b1 (4 LDSM per k-tile). Same values, same mma order.
- **Result (`sim/ldsm`, nsys, gpu-forward --prefill code_4097 + natural_4097):** logits bit-identical; exl3_gemm2_sw
  1,059 → 988 ms (−6.7 %), grouped_gu 568 → 506 (−11 %), grouped 290 → 266 (−8 %); all kernels 3,960 → 3,757 ms.

## L-095 / L-096 · Prefill EXL3 GEMMs with 8 warps a block (128 columns sharing one activation slab) — ADOPTED
- **Why (ncu, L-094):** the staged-word dense kernel ran 3 blocks of 4 warps an SM (shared memory 26.6 KB a block),
  its stalls short latencies (wait, short scoreboard) that more warps hide. 8 warps sharing the slab: 34.6 KB for 8
  warps (16 warps an SM instead of 12); the grouped kernels (register prefetch) 18.4 KB for 8 warps.
- **Result (nsys, gpu-forward --prefill code_4097 + natural_4097, logits bit-identical in every arm):** dense
  exl3_gemm2_sw 988 → exl3_gemm2_sw8 741 ms (−25 %); grouped gate + up 500 → 477 (−4.7 %), grouped down 263 →
  244 (−7 %); all kernels 3,757 → 3,438 ms. With L-094: 3,960 → 3,438 ms (−13 %) since this morning.
  BESPOKE_PF_G2W8=0 / BESPOKE_PF_GRP8=0 restore the 4-warp kernels.

## L-097 · Prefill attention over the compacted union of the selected keys (attn_tile_cq) — ADOPTED
- **Why (nsys pf64k, prof/bespoke-1113pf64):** attn_tile was 9.58 s, 31.6 % of kernel time at 64k, 196 µs a token
  at 16–65k context against 118 at 0–32k. The tile (4 queries × 12 heads) walked every 32-key window up to the
  diagonal and computed every window any of its rows selected; QSA picks 4-key blocks scattered over the context
  (budget 2048, ratio 4), so at depth nearly every window was touched and the walk was close to dense. Strata's
  prompt_attn_kernel gathers each row's ids, so its cost per token does not grow with depth.
- **Change:** attn_tile_cq walks the compacted union of the tile's selected keys instead: warp 0 refills a ring of
  (key | 4-bit row mask << 28) entries from the bitmaps 16 words at a time (popc + warp scan), each chunk takes
  the next 32 entries and gathers their K / V rows; score masks come from the entry's row bits. The dense
  (non-selected) rows keep attn_tile. BESPOKE_PF_ATTN_CQ=0 restores the window walk.
- **Quality:** code_4097 + natural_4097 KL vs BF16 0.17907 (window walk 0.17911), cq vs window 0.0032 (summation
  order; the L-090 control was 0.01); greedy W5 code-1 32k / 64k outputs identical (md5 f7b77b97c0 / a5c3f1189d).
- **Speed:** 4k cases: attention 229 → 155 ms (−32 %). Serving W5 code-1: 64k (48,949 new tokens on 16k reused)
  32.0–32.9 → 26.4–26.6 s (~1,845 t/s, Strata ~1,936: 0.95); 32k 18.6–19.8 → 16.5–18.3 s (1,780–1,970 t/s,
  Strata 1,647).

## L-098 · HC up projection fused with the mix (hc_upmix); ksplit-1 dense GEMMs write y directly — ADOPTED
- **Why (nsys pf64k after L-097):** per sublayer the HC up projection [T, 320] → [T, 10,240] (dense_gemm3, ksplit 1)
  wrote 40 MB a micro-batch that dense_reduce then copied (0.48 s at 64k) and hc_mix_rows read once (0.53 s).
  SlenderEngine fuses the same pair (HC_UPMIX).
- **Change:** hc_upmix: warp s of a block computes rows s*h + i0 .. +15 for 64 tokens as dense_gemm3 does, the
  sigmoids meet in shared memory, the mean in hc_mix_rows' order; the up tensor is never written. dense_rows with one
  split writes y directly. BESPOKE_PF_UPMIX=0 / BESPOKE_PF_DENSE_COPY=1 restore the old path.
- **Result (gpu-forward --prefill code_4097 + natural_4097):** logits bit-identical; up + reduce + mix 317 → 269 ms;
  all kernels 3,408 → 3,342 ms (−2 %).

## Note · VENE's 3090 runs gpu-unlock (f16/bf16 MMA with f32 accumulate at full rate, ~125 TF)
- Roofline numbers here use the unlocked ceiling. The dense EXL3 GEMM (GDN qkv, 1,024 × 2,560 → 10,240) at 0.88 ms
  is ~61 TF, ~50 % of it. ncu (prof/ncu-sw8, clocks locked 1.67 GHz): exl3_gemm2_sw8 tensor pipe active 61 % of
  cycles, occupancy 30 % (2 blocks of 8 warps), stalls wait 6.9k / math-pipe throttle 6.0k / barrier 3.1k samples;
  exl3_gemm2_grouped_gu8 pipe 64 %, occupancy 47 %, math-pipe throttle 10.2k / wait 6.2k / barrier 4.3k. L-074's f16
  accumulation cannot gain on this card (the unlock already gives f32 accumulation the f16 rate).

## L-099 · 128-token dense EXL3 GEMM tiles (exl3_gemm2_sw4t, BESPOKE_PF_G2T=128) — REJECTED (third time)
- **Why retried:** after L-087/L-094/L-095 the tensor pipe is 61 % active with math-pipe-throttle stalls; halving the
  trellis decodes per token (16 mma per decoded tile instead of 8) looked worth one more test.
- **Result:** bit-identical; exl3_gemm2_sw4t 896 ms vs exl3_gemm2_sw8 734 ms (+22 %) on code_4097 + natural_4097.
  As L-050: the dense GEMM is not decode-bound. The kernel stays behind the opt-in switch for reference.

## L-100 · N.5a measurement: the staged miss copy is already overlapped in decode — exposed wait is small
- **Harness:** `sim/misswait.sh`, deterministic greedy `gpu-spec-eval` with `BESPOKE_PROF=ev`. The single-token `moe`
  path already marks `moe_p0 → s.wait(staged) → moe_wait`, so `moe_wait` (+ the dedup path's `u_wait`) is the exact
  per-round time the main stream blocks on the miss copy, summed over 48 layers. No code change needed to measure.
- **Result (natural_4097, 128 greedy tokens, ms/round):**

  | prompt | STAGE_BLOCKS | exposed miss-wait (moe_wait+u_wait) | round | spec t/s | hit rate |
  |---|---|---|---|---|---|
  | 1024 | 1 | 0.29 | 26.8 | 62.2 | 98.4 % |
  | 1024 | 2 (default) | 0.15 | 26.9 | 61.9 | 98.4 % |
  | 1024 | 4 | 0.07 | 27.8 | 60.0 | 98.4 % |
  | 4096 | 1 | 3.5 | 44.9 | 86.7 | 91.2 % |
  | 4096 | 2 | 1.4 | 46.1 | 84.5 | 91.2 % |
  | 4096 | 4 | 0.08 | 45.9 | 84.8 | 91.2 % |

- **Finding:** the exposed miss copy is 0.1–3.5 ms of a 27–45 ms round, not the ~21 % the stale `moe_stage`
  kernel-time figure implied — that 21 % is the copy's duration on the copy stream, which overlaps phase-0 compute.
  The decode round is dominated by compute: attention projections `a_proj` ~7 ms, GDN `m_gdn` ~6.7 ms, expert GEMVs
  `v_gu_gemv`+`v_dn_gemv` ~8.5 ms, hyper-connections `m_hc` ~4 ms, attention core `m_attn` ~3.8 ms (prompt 4096).
- **STAGE_BLOCKS=1 candidate:** fewer copy blocks = less SM contention with the GEMVs. At 4k the copy-wait grows
  (3.5 vs 1.4 ms) but the GEMVs speed up more (`v_gu_gemv` 5.31 vs 5.86), net round 44.9 vs 46.1, spec 86.7 vs 84.5.
  The sweet spot V.2 overshot by going to DMA (0 SMs, 23 vs 29 GB/s copy). Single run; reps + depth pending.
- **Caveat:** measured at 91–98 % hit rate (1k / 4k). 32k / 64k (where the parity decode gap is worst) pending.

## L-100 (cont.) · N.5a confirmed at 32k / 64k: miss copy stays overlapped, decode is compute-bound
- **Result (`sim/misswait_deep.sh`, tokenized depth-sweep docs, 96 greedy tokens, 2 reps, ms/round):**

  | case | hit | STAGE_BLOCKS | exposed (u_wait+moe_wait) | round | spec t/s | accept |
  |---|---|---|---|---|---|---|
  | 32k | 92.8 % | 1 | 3.1 / 3.0 | 39.0 / 40.7 | 61.7 / 59.2 | 0.64 |
  | 32k | 92.8 % | 2 | 1.4 / 1.4 | 39.5 / 40.3 | 61.0 / 59.7 | 0.64 |
  | 64k | 91.4 % | 1 | 2.7 / 2.7 | 36.1 / 37.3 | 56.8 / 54.9 | 0.63 |
  | 64k | 91.4 % | 2 | 1.2 / 1.2 | 37.2 / 37.5 | 55.1 / 54.7 | 0.63 |

- **Confirmed:** the exposed miss copy stays small at depth — 1.2–3.1 ms of a 36–41 ms round (3–8 %). Hit rate holds
  at 91–93 % because the cache is large (8,460 slots, 17 GiB) and decayed-LFU keeps the hot experts resident. The
  miss path is **not** the decode bottleneck at any depth 1k–64k. **This retires the premise that the miss path is
  the largest decode gap.**
- **STAGE_BLOCKS=1 vs 2:** a wash at depth (within run-to-run noise; the 4k edge does not carry to 32k / 64k). Not
  adopted — kept at the default 2.
- **Two real decode gaps, both not the miss path:**
  1. **Compute per round** (all depths): `a_proj` (attention EXL3 GEMVs) ~6 ms, `m_gdn` ~5.5 ms, expert GEMVs
     `v_gu_gemv`+`v_dn_gemv` ~6 ms, `m_attn` ~3.3 ms, `m_hc` ~3.3 ms. This is the bulk of the round.
  2. **Draft acceptance collapses with depth:** 0.96 at 4k (spec 1.80×) → 0.64 at 32k (1.26×) → 0.63 at 64k (1.18×).
     Strata holds ~0.77 in W1. Falling acceptance cuts tokens/round, a large part of the decode-at-depth t/s gap,
     independent of the miss path.

## L-101 · CONTEXT CORRECTION: the expert cache collapses at long context; L-100 was benched at an unfair 65k
- **Trigger (owner):** our parity / decode benches run `--ctx 65536`; the owner runs Strata with a **512k fp16 KV
  cache**. Not apples-to-apples. KV+indexer is 31.5 KiB/token (12 full-attn layers × (2 KV f16 + raw_keys f32 +
  block_keys f32); flashnext.rs ensure_kv per_pos), grown elastically from the expert cache.
- **Measured expert cache vs context (serve startup, BESPOKE_KV_INIT=ctx):**

  | context | KV+indexer | expert cache |
  |---|---|---|
  | 65536 | ~2 GiB | 14.8 GiB (7,300 slots) |
  | 262144 (native max) | ~8 GiB | 8.3 GiB (4,130 slots) |
  | 524288 (Strata's run ctx) | ~17 GiB | **0 slots — "expert cache budget too small", engine won't start** |

- **Consequence:** at 512k our architecture cannot keep *any* expert resident; pure PCIe streaming would be ~175
  misses/round with no resident experts to overlap the copies behind — catastrophic. So at the context the owner
  actually runs, **CPU expert compute (or equivalent off-GPU expert streaming) is mandatory, not optional** — exactly
  Strata's `--pcie-frac 0.35` design. L-100's "miss path is cheap, decode is compute-bound" holds only at ≤~128k
  where the cache is large; it does **not** describe the 512k regime. The decode-at-depth parity gap is the expert
  cache collapsing under KV, and CPU compute is the enabling fix.
- **Levers this exposes:** (1) a cheap CPU expert format (~85 µs/expert like Strata's GGUF; our EXL3 CPU path is
  652 µs — the real blocker, a Phase-3 quant-kit build); (2) indexer keys are f32 (640 B/layer/token, ~24 % of KV
  budget) — f16 would save ~2 GiB at 512k; (3) KV paging to RAM (Strata's `--kv-resident` + conversation cache).
- **Next:** re-baseline parity at matched context (256k where we fit, and document 512k as not-yet-runnable); treat
  CPU expert compute as the long-context enabler, not a decode micro-opt.

## L-102 · CORRECTION to L-101: the 512k enabler is KV paging (QSA sparsity), not CPU expert compute
- **L-101 assumed Strata holds 512k KV in VRAM. It does not.** Strata's config: `--kv-resident 32768`
  `--conversation-cache-mib 40960` — it keeps a 32k KV window in VRAM and pages the full 512k KV to 40 GiB of RAM,
  streaming in the QSA-selected blocks. Its VRAM KV footprint is ~0.75 GiB, so its expert cache stays large *and* it
  runs 512k.
- **Verified on our side:** no KV paging exists (no host/RAM/offload backing for kcache/vcache; grown elastically
  from the expert cache, all resident). Decode attention is already sparse (qsa_select, budget 2048) — each query
  reads ~2048 selected blocks out of the whole context, yet we keep every position resident in VRAM. That is the
  waste: at 512k the resident KV crushes the expert cache to 0 (L-101's measurement), purely because we don't page.
- **Corrected conclusion:** the long-context / decode-at-depth gap is **KV paging to RAM exploiting QSA sparsity**
  (Strata's kv-resident window + conversation cache), not CPU expert compute. With paging our expert cache stays
  large at 512k, misses stay cheap (the L-100 regime holds), and CPU expert compute is a secondary optimization, not
  the enabler. L-101's cache-collapse numbers stand; its "CPU compute is mandatory" reading is wrong.
- **What KV paging needs here:** keep block_keys resident for QSA scoring (~0.8 GiB at 512k, 1/ratio density), keep
  full K/V + raw_keys in RAM, gather the selected ~2048 blocks' K/V into a VRAM working buffer per step. Tractable;
  the attention already consumes a gathered/selected set.
- **Next:** scope KV paging as the long-context work; re-baseline parity at matched context once it exists.

## L-103 · KV streaming, decode + prefill (Phase K.1 / K.2; BESPOKE_KV_RESIDENT=N) — WORKS, bit-identical (opt-in)
- **Method (Strata's, read from source: kv_stream.hpp / kv_stream.cu, layer.cpp kv_plan, prefill.cpp staging pool):**
  the authoritative K / V of every attention layer (13 incl. MTP) in pinned device-mapped RAM, identity layout; the
  layer's kcache / vcache become a pool of 4-cell pages; page table = residency map. Decode: `kv_resolve` (one
  1,024-thread block: hits stamped + clock bit, misses claimed once by CAS, victims by a CLOCK sweep that never takes a
  page this call uses) then `kv_copy` (zero-copy from RAM), between the selection and the attention. Appends
  (attn_prep / attn_prep_r) write the host copy always, the page only if resident. Prefill: per layer a full-layer
  identity staging copy, prefix staged in once per pass (reused across the layer's micro-batches), each micro-batch's
  cells published to RAM (DMA) and to resident pages (`kv_publish`).
- **Ours on top:** resolve also emits each row's selection remapped to slot rows, so the decode attention kernels run
  unchanged. MTP KV catch-up rows are append-only (no attention: its output was discarded anyway) and stage only the
  touched page (was the whole MTP prefix per speculative round: 3.3 GB at 24k, ~1 GiB per round at 512k).
- **Also fixed:** prefill `qsa_blocks` cloned the layer's whole raw-key buffer (a device copy) every micro-batch to
  dodge a borrow; now a pointer (bit-identical; part of the 240 GB DtoD in the pf64k profile).
- **Gate (`sim/kv1.sh`, greedy plain + speculative 256 tokens, token-stream fingerprints):** deep32k @24,576 and
  deep64k @49,152 (2 / 3 prefill passes), streamed arm at the minimum window (16,480 cells): fingerprints identical to
  resident (71a2c785… / c5f2773f…), overflow 0. Page hit 96–97.5 % (24k) / 91–93 % (49k), 20–63 pages per resolve.
  Speed at that minimum window: plain 52.4 → 51.5, 51.5 → 51.6 t/s; speculative 69.6 → 68.8, 56.4 → 57.2 (≤ 2 %).
- **Measurable events:** device counters per layer (resolves, page lookups, misses, evictions, max per call, overflow,
  prefill slot refreshes), host totals (MB staged in / published), CUDA-event ms of stage-in and publish, BESPOKE_PROF=ev
  marks kv_resolve / kv_copy; `BESPOKE_KV_STATS=1` (=2 per layer) prints at each reset, gpu-spec-eval after each run.
- **Open (measured):** prefill stage-in runs at ~1.4 GB/s (1.2 GB in 0.85 s at 49k): it queues on the H2D copy
  engine behind the layer's expert-pool copies. Next: prefetch the next attention layer's prefix on the copy stream
  (Strata's kv_prefetch_after) — K.2b. K.3 checkpoints / prompt cache, K.4 raw-key tail, K.5 VRAM at 512k.

## L-104 · KV streaming at 512k: K.2b prefetch, K.3 checkpoints, K.4 raw keys in RAM, K.5 VRAM — ADOPTED (VENE config)
- **K.2b (Strata's kv_prefetch_after):** at each layer start, after the pool copies are queued, the next streamed
  attention layer's prefix [0, p0) is staged on the copy stream into its staging copy (one in VRAM at a time); the
  attention waits on its event. 49k prompt: blocking stage-in 845 ms → 0.1 ms; prefetch 49 ms on the copy stream
  (~24 GB/s), 0.1 ms of it waited for. Remaining exposed: publish D2H ~68 ms per 49k prompt.
- **K.3:** a streamed layer's checkpoint K / V sections are its host copy (device-mapped, identical layout): prompt
  cache entries move freely between streamed and resident engines; import goes into the host copy after reset().
- **K.4:** streamed layers keep the indexer raw keys (f32, 512 B / cell / layer; only read when a block completes) in
  pinned mapped RAM: −3.3 GiB VRAM at 512k, kernels unchanged.
- **K.5, expert cache vs context (serve startup, full context allocated up front, window 32,768):**
  64k 16.0 GiB (resident 14.8), 256k 15.7 GiB (resident 8.3), **512k 15.3 GiB (resident: 0 slots, engine would not
  start, L-101)**. Host RAM pinned at 512k: 16.25 GiB (K / V + raw keys). Left per context in VRAM: block keys only.
- **Identity:** greedy token fingerprints identical to resident on deep32k / deep64k (gate after every step); shell
  ckin at ctx 524288 + window 32,768: md5 f7b77b97c0 / a5c3f1189d, same as resident.
- **Cost (`sim/kvab.sh`, ckin through the shell, interleaved ×2, prompt ms):** A resident 64k ctx 16,174 / 16,476
  (32k), 26,318 / 27,005 (64k on a 16k checkpoint); B streamed 64k ctx 16,388 / 16,493, 26,898 / 27,079 (+0.3–2 %);
  C streamed 512k ctx 18,678 / 16,949, 27,889 / 27,249 — the first request after start pays for 16 GB more pinned
  RAM (page cache for the n-gram rows, as L-079); the second is within 3 %.
- **Adopted:** shell-vene.toml `--ctx 524288`, BESPOKE_KV_RESIDENT=32768 (Strata's setup default), BESPOKE_KV_STATS=1
  (a per-job [kv] line in the core log). **Open (K.6, owner):** positions past 262,144 (native max) use plain RoPE;
  Strata runs YaRN ×2 there. Nothing in the benches goes past 64k.

## L-105 · KV streaming hardening (pass-fit OOM, on-demand pinning, chunk-split copies) + YaRN ×2 measured — YaRN OFF
- **512k parity run (parity/bespoke-1113kv, vs strata-1111):** prefill W1 1.74×, W2 1.64×, W5 32k 1.07×, depth 0.86–1.44×,
  W3 4k turn-0 1.60×; decode W1 0.70, W2 0.79, W4 0.90, depth 0.69–0.85. W5 64k did not finish: OOM in the MoE of the
  second case — the prefill pass fit (free VRAM / 80 KB per token) did not know the KV staging copy (one layer up to
  the prompt end, ~2 KiB / cell). Fix: the fit reserves it.
- **First request after a restart:** pinning the 16 GiB host copy at start pushed n-gram rows out of the page cache
  (+15 % on the first 32k). Now reserved whole (anonymous, no RSS) and page-locked on demand with cuMemHostRegister in
  64k-cell chunks as ensure_kv grows (UVA: device address = host address, one contiguous range; BESPOKE_KV_PIN_ALL=1
  pins everything at start). Growth costs 25–180 ms per layer per new chunk (~0.5 s in all, once per crossing).
  CUDA rejects an async copy spanning two registrations (CUDA_ERROR_INVALID_VALUE, seen on the W5 64k set): every
  host-copy transfer (stage-in, prefetch, publish, checkpoint export / import) is cut at 32 MiB multiples (chunk
  boundaries are 64k-cell multiples).
- **A/B through the shell (`sim/k7.sh`, ckin, ×2):** resident 64k ctx 17,735 / 18,200 (32k), 25,594 / 27,169 (64k);
  streamed 512k ctx 16,424 / 16,934, 26,741 / 28,407 — first request no slower, 64k +4.5 % (resident's own reps differ
  6 %). W5 64k set completes (both reps); md5s identical throughout.
- **YaRN (ggml rope_yarn as Strata: ×2, betas 32 / 1, orig 262,144, mscale 1 + 0.1 ln 2) at all eight RoPE sites**
  (q / k prep decode + prefill + cos/sin table, indexer queries and block keys decode + prefill; `g_rope` constants,
  BESPOKE_ROPE_SCALING=yarn). Off: bit-identical (identity gate). **On, KL vs BF16, 9 reference cases (65–4,097
  tokens): prefill 0.1651 → 0.1931 (+17 %), decode 0.1684 → 0.1849 (+10 %), top-1 0.907 → 0.902.** Qwen3-Next's model
  card: static YaRN is "potentially impacting performance on shorter texts"; recommends factor 2 for 524,288 tokens and
  enabling it only when long contexts are needed. Kept **off** (quality first) pending the owner; DCA (WORKPLAN K.8)
  is the exact-below-262k alternative.

## L-106 · Decode D.1: output rotation fused into the v11 GEMV (batch_gemv11o) — REJECTED (BESPOKE_GEMV_OUT=1 opt-in)
- **Why (Phase D profile, prof/{bespoke,strata}-1113dec):** per verify round ours 36.3 vs Strata 23.8 ms at 8k with the
  same rounds per text; GEMV work at parity (15.7 vs 15.1 ms); ~2,085 serial kernels per round, ~240 of them
  batch_rot_out / rot_out_rows. Input-rotation fusion stays rejected (L-017: every block would redo it).
- **What:** the block completing a 128-output chunk (arrival counter per (descriptor, chunk), reset by that block) sums
  the splits, applies H128 and svh, writes y; same arithmetic and order as batch_rot_out / rot_out_rows. Used for dense
  single-row (exl3_batch), dense verify rows (lin_rows), expert down (single and dedup). Tail v2: in-register warp
  Hadamard (h128w), one row per warp.
- **Result (`sim/kd.sh`, greedy deep32k @8,192 / @32,768, 384 tokens, interleaved ×2):** fingerprints identical; ms per
  verify round base 36.4 / 37.2 (8k), 38.1 / 38.1 (32k) vs fused 37.6 / 37.8, 38.6 / 38.7 (v1 shared-memory tail was
  similar). 2–3 % slower: in a CUDA graph a launch gap is ~1 µs, while every GEMV block now pays a device-scope fence
  and an atomic, and the finishing block's tail is serial. Lesson: per-round cost is the work inside the small
  kernels, not their count.

## L-107 · Decode D.2: hyper-connection row kernels restructured — REJECTED (BESPOKE_HC_ROWS2=1 opt-in)
- **What:** hc_down_inj_rows2 (4 output rows per block so the T x rows are read once per 4 rows) and hc_up_mix_rows2
  (the hc rows' weight loads issued together); per-output arithmetic unchanged (fingerprints identical).
- **Result:** kd.sh ms per round 36.2 / 37.3 → 38.1 / 38.2 (8k), 37.9 / 38.2 → 39.0 / 39.1 (32k). nsys (kernel level,
  deep32k @8k, 128 tokens): hc_up_mix_rows 16.5 → 23.1 µs, hc_down_inj_rows 15.7 → 22.5 µs. 81 blocks with ~70 live
  floats per thread: lower occupancy and longer latency outweigh the saved L2 reads. Floor: the weights are ~6.5 MB
  (~7 µs); single-row hc_* take ~10.5 µs. Next: Strata's method (gr_* kernels) before more guessing.

## L-108 · GEMV harness with ceilings; batch_gemv12 (loop-overhead cut) — REJECTED (BESPOKE_GEMV12=1 opt-in)
- **ncu, steady-state verify (application replay, capture = the speculative loop):** expert gate/up (40,82,1) 62 µs,
  24.8 MB, issue active 71.5 %; down (160,41,1) 38 µs, issue 69 %; dense ~52 %. SASS of the v11 loop: ~190 instructions
  per k-tile per lane (8 weights), ~55 of them decode + mma; the rest prefetch-ring register moves, 64-bit address
  arithmetic, divergence blocks, generic loads.
- **batch_gemv12:** static prefetch ring, running pointers, uniform tail predicates, __ldg; bit-identical. kd.sh: no
  gain (37.2–38.3 vs 36.2–38.1 ms per round); nsys: expert gate/up 72.0 vs 68.7 µs. Rejected.
- **GEMV harness (`gpu-gemv-bench`, docs/recipe/KERNEL-TUNING.md):** real weights (25 experts of layer 10 in VRAM, one
  dense tensor per shape), T = 1 / 3, bitwise check; ceilings: load-only (same loads, no compute), decode-only (decode
  + mma from registers, no DRAM), stream (contiguous read of the same bytes). Results (µs, T = 1):

  | shape | gemv11 | load-only | decode-only | stream | % of stream |
  |---|---|---|---|---|---|
  | experts gate+up x50 (2560->640) | 78.3 | 61.7 | 46.3 | 37.4 | 48 % |
  | experts down x25 (640->2560) | 49.2 | 30.4 | 34.0 | 20.2 | 41 % |
  | dense 2560->10240 | 32.7 | 31.8 | 20.2 | 28.4 | 87 % |
  | dense 2560->12288 (q_proj) | 44.2 | 44.6 | 25.0 | 33.9 | 77 % |
  | lm_head 2560->248320 | 886.7 | 565.9 | 457.8 | 540.3 | 64 % |
  | small 2560->640 / 512 | 5.3–6.0 | 4.3–4.9 | 5.0–5.7 | 2.7–2.9 | ~50 % |

- **Reading:** the expert GEMVs are bound first by the access pattern (load-only 62 µs vs stream 37: each warp fetches
  one ~96-byte tile then strides a whole tile row), second by decode (46 µs). Dense GEMVs sit at their load-only
  ceiling. Headroom to the hardware: ~2x on experts, ~1.5x on lm_head; small GEMVs latency-bound. Next: search the
  work assignment / layout with the load-only bracket (contiguous chunks across concurrent warps), then the decode.

## L-109 · GEMV recipe round: load-pattern probes, bracket split, SASS — gemv13 / gemv14 rejected, gemv15 candidate
- **Load-pattern probes** (GB/s reading the same trellis bytes; P0 today's tile walk, P1/P2 4 n-tiles per warp 4/16-byte
  loads, P3 repacked [nt][kt] contiguous streams): experts gate+up 745 / 643 / 755 / 774, down 691 / 557 / 639 / 707,
  dense 2560->10240 790 / 472 / 632 / 788, lm_head 886 / 875 / 882 / 888. **Layout is not the limit**: today's walk
  already reads at ~80 % of stream; a repack buys ≤4 %. Rejected as the lever.
- **gemv13** (each warp's tiles staged into shared memory by cp.async, 8 deep; bit-identical): gate+up 80.8 vs 78.3 µs,
  down 48.3 vs 49.1. Rejected: more bytes in flight is not what the kernel lacks.
- **Bracket split** (load-only without the x-fragment loads; PD 8): gate+up load 62.3 → 51.9 without x; PD 8 worse
  (76.8: 92 registers). gemv12 at PD 2 / 4 / 8: 82.8 / 92.4 / 122.3 µs at 63 / 80 / 109 registers — gemv12's loss
  (L-108) was occupancy, not its idea.
- **ncu (gate+up, harness):** v11 issue-bound — 0.75 issued warps per scheduler-cycle, DRAM 52 %, 64 registers →
  8 blocks / 67 % theoretical occupancy (60 % achieved).
- **Occupancy is steep:** the same v11 body compiled at 72 registers (7 blocks) runs gate+up 85.6 vs 74.2 µs; forcing
  10 / 12 blocks spills (86.6 / 99 µs).
- **SASS (v11 KA 3 loop):** ~88 instructions per k-tile per lane (L-108's ~190 was wrong): ~35 recompute the prefetch
  addresses (64-bit IMAD.WIDE chains, predicates, branch), ~45 decode (per weight: SHF + LOP mask + IMAD + IDP4A, per
  pair PRMT + HFMA2), 3 SHFL, 1 HMMA; the weight load is a generic LD, not LDG.
- **gemv14** (x fragments staged in shared memory once per block): gate+up 74.5, down 47.0 (v11 51.6). Not kept (gemv15
  is better on every shape).
- **gemv15** (v11 with running pointers + __ldg; 72 registers; bit-identical), best of 3 interleaved passes, µs:
  gate+up 74.0 (v11 74.2), down 43.5 (51.6), lm_head 864.6 (899.9), 2560->10240 37.3 (39.3), q_proj 44.4 (43.6),
  fc_embedding 10.3 (11.6); capped at 64 registers it spills (gate+up 76.0). The instruction cut is real (same code at
  72 registers is 85.6 µs) but eaten by occupancy on gate+up.
- **gemv16** (cp.async ring per warp + running pointers + the three window words read from shared memory, no shuffles;
  56 registers; bit-identical): best on dense — ring 2: lm_head 727 vs 905 µs, 2560->10240 32.5 vs 39.8, small GEMVs
  -10–15 %; deeper rings (4 / 8 / 12) no better. Expert gate+up unmoved (72–82).
- **Split-K** forced 2 / 4 (wave-quantization hypothesis: 2,000 long blocks at 8 per SM): no gain, decode bracket grows
  (52 → 56 → 66). Rejected.
- **Decode floor:** per weight SHF + LOP (window) + IMAD + IDP4A + ½ PRMT + ½ HFMA2; no bit-exact algebra found that
  removes one (the byte sum needs the masked 16-bit product). Expert gate+up = decode ceiling (52) + imperfect overlap
  with the load pattern (62).

## L-110 · Per-shape GEMV choice: batch_gemv15 (expert gate+up) + batch_gemv16 (rest), bit-identical, default
- Bracket table, best of 3 interleaved passes, µs (v11 → chosen):

  | shape | T | v11 | chosen |
  |---|---|---|---|
  | experts gate+up x50 2560->640 | 1 / 3 | 74.3 / 97.0 | 68.2 / 69.5 (g15) |
  | experts down x25 640->2560 | 1 / 3 | 52.1 / 52.5 | 41.4 / 42.5 (g16) |
  | lm_head 2560->248320 | 1 | 904.8 | 727.0 (g16) |
  | in_proj_qkv 2560->10240 | 1 / 3 | 39.8 / 39.2 | 32.5 / 33.0 |
  | q_proj 2560->12288 | 1 / 3 | 43.7 / 47.2 | 43.9 / 44.9 |
  | out_proj 6144->2560 | 1 / 3 | 24.8 / 25.5 | 23.5 / 24.1 |
  | shared expert / k_proj / fc_embedding | 1 / 3 | 5.2–10.9 | 4.5–9.0 |

- Selection `gemv_k`: count > 1 && k >= 4n → batch_gemv15, else batch_gemv16. BESPOKE_GEMV_V11=1 restores v11.
- **End to end (kd.sh, greedy, interleaved x2, serving config):** fingerprints identical (8k 37261ee9…, 32k
  897d5e55…). Plain decode 57.9 / 56.2 → 59.9 / 59.4 t/s (8k), 51.8 / 51.1 → 53.7 / 53.5 (32k); speculative ms per
  round 35.98 / 37.10 → 35.55 / 35.79 (8k), 37.68 / 38.11 → 37.15 / 37.33 (32k). Kept (default).

## L-111 · Rotations one warp per 128-chunk (rot_in_xb_w / rot_out_rows_w) — NO GAIN (BESPOKE_ROT_W=1 opt-in)
- h128w shuffle butterfly instead of 14 __syncthreads per chunk, 32-thread blocks, same grid; fingerprints identical.
- kd.sh ms per round (old / warp): 8k 35.23, 35.93 / 35.55, 35.69; 32k 37.15, 37.39 / 37.09, 37.15 — noise. The rotation
  gap is not the butterfly's synchronization; next step is a per-kernel nsys breakdown of the rotation launches (count
  and µs per round vs Strata) before another change (recipe step 1 skipped here — the lesson).

## L-112 · Speculation rollback captured as a graph per (rows, kept rows) — NO GAIN (kept; BESPOKE_RB_GRAPH=0 eager)
- Graph-level nsys (8k greedy spec-eval): per round verify graph 31.1 ms; between verifies 6.0 ms = MTP draft graphs
  2.6 (2.9 × 0.88 ms) + copies 1.1 (124 D2D restore + 13 D2H) + GPU idle 2.3. Node-level tracing had inflated the
  idle (5.8 ms) and graph launch host time (0.78 ms; 0.006–0.019 ms without nsys).
- Rollback graph: fingerprints identical; kd.sh 35.46 / 35.79 vs eager 34.78 / 35.69 ms per round (8k), 37.04 / 37.27
  vs 36.81 / 37.33 (32k) — noise. The rollback's cost is GPU work, not launch latency.

## L-113 · D.S W1.1: host gaps on sampled serving; n-gram rows fetched in parallel; cache update deferred
- Harness `sim/ks.sh TAG [ENV…]`: the shell at the serving config, prof_points' sampled requests (temperature 1.0,
  top-p 0.95, top-k 20) without nsys, ms per output token at 8k / 32k. Sampled runs vary ±10 % run to run.
- BESPOKE_HOST_TIME per verify: host prep 1.1–1.5 ms (embedding 0.01, **n-gram rows 1.0–1.5**: 16 ids per row read
  one pread at a time from the 102 GB table on NVMe), cache update 0.7–0.9 ms after the verify, logits copy 0.33 ms,
  MTP draft 1.3 ms wall vs 0.88 GPU.
- N-gram rows of all verify rows in one parallel batch (`NgramTable::rows`), prefetch reads in parallel: host prep
  1.1 → 0.16 ms per verify (steady state). Exact (same bytes).
- Expert-cache update after a verify deferred to just after the rollback launch (`cache_update_deferred` /
  `flush_cache`; every staging path flushes first). Greedy kd.sh A/B: 36.12–36.41 vs 36.12–36.26 ms per round at 8k —
  neutral there (the greedy harness has little rollback); fingerprints identical. Kept (exact); sampled A/B pending.
- Note: a concurrent 84 GB download on the same NVMe slowed speculative decode ~6 % (n-gram reads) — no A/B during
  heavy disk I/O.

## L-114 · GDN rows (L-076 reopen): pinned arithmetic + one kernel family for 1..T rows — BUILT, NOT YET GATED (opt-in)
- Cause hypothesis for L-076's spec ≠ plain: under `--use_fast_math` (fmad) the compiler may contract a product into a
  neighbouring add differently in `gdn_step` (state via global memory) and `gdn_rows` (state in registers), and in
  `bsum(x*x)` next to the shuffle adds. Source-level arithmetic is identical; SASS op counts are equal.
- Fix: every float op in `conv4_rows` / `gdn_rows` pinned (`__fmul_rn` / `__fmaf_rn` / `__fadd_rn` / `__fsub_rn`);
  with BESPOKE_GDN_ROWS=1, `gdn_core` (plain decode, small prefill chunks) runs `gdn_core_rows(…, 1)` and the rollback
  replays the kept rows in one launch → the verify, plain decode and replay share one compiled arithmetic (identity by
  construction). `gdn_rows` spills 22 registers (was 31). Single-row kernels unchanged (default path bit-identical).
- Gate (needs the GPU): spec_eval identical prefix 100 %, kd.sh fingerprints plain == spec, KL vs BF16 within noise,
  ms per round (expected −0.5 … −0.7). Then default on.

## L-115 · Dense packing (wtype 5, D.S.W0c + W0d) gated — EXACT, NO SPEED GAIN (BESPOKE_HC_PACK=1 opt-in)
- kd.sh at the serving config (3.18, q8 KV, 256k native RoPE, KV streaming), build 764eb71, pack off vs on × 2:
  fingerprints identical in every run (8k 6dcb66aac862409e, 32k 70a67ea9266ea044).
- ms per round 8k 39.81 / 40.51 off vs 40.45 / 40.51 on; 32k 39.87 / 40.21 off vs 40.10 / 40.50 on (≈ +0.3 on, run noise
  ≈ 0.7); plain t/s lower with packing in all four pairs (−1 … −3 %). VRAM −250 MB → +124 expert slots, hit rate +0.3 pt.
- Reading: the HC / router / gate kernels are latency- and L2-bound (c66253c), not DRAM-bound, so 17 % fewer bytes buy
  nothing while the decode adds ALU. Default off; re-measure once W0e reworks the HC rows kernels.

## L-116 · W0f gate: GDN rows family for verify + plain + replay (L-114) — PASSED, default on (BESPOKE_GDN_ROWS=0 off)
- sim/gdnr.sh (build 510ef3d, serving config 3.18 / q8 KV / 256k / pk12): kd.sh greedy rows0 vs rows ×2 — token
  fingerprints identical in every run (8k 6dcb66aa…, 32k 70a67ea9…), identical prefix 384/384 in all eight.
- ms per round: 8k 39.58 / 40.33 → 39.30 / 39.64; 32k 39.87 / 40.21 → 39.19 / 39.41 (−0.3 … −0.8); plain t/s −1 %
  (single-row decode now runs the rows kernel at T = 1). Speculative serving is the target → default on.
- KL vs BF16, all 21 cases (32,359 positions), rows = 1: decode 0.166438, prefill 0.158477 — identical to the last
  digit with rows = 0 (q4-kl-3.18-*.kl).

## L-117 · Batch gate b1 (G1, M1, M3, G2, M4) — M3 / G2 / M4 kept, M1 no gain (opt-in), G1 not exact yet (fixed, regating)
- sim/b1gate.sh, build f93eab9, kd.sh greedy, arms cumulative over base (GDN rows on everywhere), ×2 interleaved.
- Fingerprints identical to base (8k 6dcb66aa…, 32k 70a67ea9…), plain == speculative, identical prefix 384/384 in every
  run of m1, m13; G1 arms consistent among themselves (plain == spec, 384/384) but a different text
  (4aa78e57… / 23da00d4…): with the commit path on, plain decode ran `ple_conv_v` (pinned ops) instead of `ple_conv`
  (contracted fmas) → different rounding. Fixed: `ple_conv_v` now uses ple_conv's expressions; G1 regated in b2.
- ms per round (8k / 32k, two runs each): base 38.96 39.75 / 39.25 39.58; M1 39.24 39.47 / 39.25 39.36 (no gain →
  opt-in BESPOKE_P1_COMPACT=1); +M3.1 39.07 39.13 / 39.81 39.08 (neutral, kept: fewer copies); G1 text differs (not
  comparable); +G2 ab 39.00 39.06 / 33.60 33.73 vs G1 39.00 39.12 / 33.69 33.73 (neutral); +G2 qz 38.65 38.71 / 33.38
  33.47 (−0.3); +M4 relabel + M3.2 merged router 37.79 37.84 / 32.62 32.66 (**−0.85**). M4 / M3.2 / G2 default on;
  M4's long-prompt chunk-borrowing / Xid check in b2.

## L-118 · Batch gate b2 (greedy part): G1 exact and kept, W0b kept, HC v3 and MTP pin rejected
- sim/b2gate.sh, build b96e464 (b1 defaults: GDN rows, M3, M4, G2), kd.sh greedy ×2.
- def 37.79 / 38.42 (8k), 38.43 / 38.49 (32k) ms per round; fingerprints 6dcb66aa… / 70a67ea9…, 384/384 everywhere.
- **W11 G1 (GDN commit), after ple_conv_v was made to round like ple_conv:** fingerprints identical, plain == spec;
  36.98 / 36.98 and 37.05 / 37.10 → −0.8 … −1.4 ms per round. Default on (BESPOKE_GDN_COMMIT=0 off). The 113 MB snapshot
  buffer is no longer allocated.
- **W0b (device embedding gather):** identical fingerprints; off-arm 38.42 / 38.53, 38.38 / 38.49 → neutral to −0.3.
  Kept (exact; enables device-side draft chains).
- **W0e HC v3 (split-K down + 4-stream up-mix):** different text (expected: new summation order), plain == spec, but
  39.07 / 39.13, 39.35 / 39.30 → +1 ms per round. Rejected (opt-in BESPOKE_HC_V3=1 for the ledger). The last-block
  reduce and the 16-float4 activation arrays cost more than the L2 re-reads they save on this card.
- **W2 MTP experts pinned (BESPOKE_MTP_PIN=1):** identical text, 39.19 / 39.30, 39.25 / 39.25 → +1 ms per round: the
  512 pinned MTP experts take ~1 GB of cache from the main layers. Rejected.

## L-119 · W13 A2.1 / A1.1 first measurements (deep64k, 61,440 tokens; serving config)
- gpu-nll (prefill path, stride 128, 4,096-position bins): mean NLL per bin 3.16, 2.27, 2.85, 1.88, 1.52, 1.54, 1.55,
  2.72, 0.73, 1.84, 1.77, 2.32, 1.09, 1.68, 1.20 — content-driven, no rise with depth up to 61k: no correctness red
  flag on the prefill path. Decode path over the next 256 tokens: 2.08 (other positions; a same-positions prefill vs
  decode comparison is the next tool option).
- gpu-mtp-eval --from N --max 512 (teacher-forced, acceptance vs the model's argmax / vs the text): 1k 0.713 / 0.619,
  8k 0.631 / 0.484, 32k 0.846 / 0.787, 57k 0.756 / 0.631 — tracks content, not depth, on this document; MTP step
  1.4 → 1.6 ms, main step 18.1 → 21.1 ms from 1k to 57k. No evidence yet that our QSA drafter degrades at depth;
  W5's lower acceptance at 32k needs the same measurement on W5's own documents before A1.2 (drafter attention arms).

## L-120 · Batch gate b2 (rest): M4 long prompts clean, W4 lookup rejected, W6 40k head neutral (not default)
- M4 under prefill chunk borrowing (ks.sh through the shell, 8k + 32k prompts, relabel on): dec8k 12.51 ms per token,
  dec32k 13.67; no new Xid. (dmesg holds one Xid 8 from 2026-11-14 00:09, pid 1739128 — before today's changes, during
  the evening's KL / gate runs; to be watched, not attributed.) M4 closed.
- Sampled ks.sh ×2 (noisy: default 8k 13.34 vs 11.51 between runs): default 13.34 / 11.51 (8k), 14.28 / 12.98 (32k);
  lookup (BESPOKE_LOOKUP=1) 13.41 / 15.53, 15.02 / 15.57 — shorter windows, more rounds: rejected (W4).
  40.5k head (Strata's draft_vocab_en): 11.74 / 11.50, 13.28 / 13.28 — means −0.8 / −0.35 ms per token vs default,
  inside the noise; exact either way; it cannot draft CJK (the reference set has Japanese / Chinese cases). Kept as a
  config option (BESPOKE_MTP_DHEAD=…/strata-en40k-q4.bdh), default stays 106k (W6).

## L-121 · Batch 3: defaults verified, between-verify profile, A2 prefill vs decode
- Defaults (build c023b5a: GDN rows + commit, M3, M4, G2, W0b): kd.sh fingerprints 6dcb66aa… / 70a67ea9…, 36.30 /
  36.88 ms per round (8k), 36.95 / 37.00 (32k) — this morning's build 39.6 / 39.9.
- Graph-level nsys, greedy spec-eval 8k (prof/b3/g8k): per round verify graph 34.4 ms (under the profiler); between
  verifies 5.46 ms = MTP drafts 2.74 (2.95 × 0.93) + commit graph 0.34 + copies 0.26 + eager kernels 0.19 + idle 1.56.
  Idle by transition: ~1.13 ms per round after the full-logits D2H at the end of a verify (the greedy harness's CPU
  argmax over 248k logits per row — sampled serving reads 32 device candidates per row instead), ~0.45 ms spread over
  draft / verify transitions (0.1–0.15 ms each). → W1 4b (device draft chain with conditional nodes, needing the whole
  MTP path on persistent buffers since conditional bodies cannot hold memory-allocation nodes) would remove ~0.4–0.6 ms
  per round of serving idle: deferred behind cheaper items.
- A2 (gpu-nll --decode, deep32k positions 16,383..16,639): prefill-path NLL 1.7914, decode-path 1.8093, argmax agree
  248 / 256, max |ΔNLL| 1.51 at one position — the two paths' intended numerics difference (f16 prefill GEMMs), no
  divergence at depth.

## L-122 · Batch 4: W3 cost rule by depth (default `auto`), D.4-lite vs Strata at 256k / int8 KV
- Sampled ks.sh ×2 (ms per token): default 11.38 / 11.27 (8k), 13.76 / 14.06 (32k); cost rule θ 0.36 (cumulative gate
  probability) 11.81 / 12.50, 12.64 / 12.37 — longer windows (2.7–3.0 drafts) lose at 8k, win −1.4 ms per token at 32k.
  New default BESPOKE_SPEC_RULE=auto: pmin cut below 24,576 tokens of context, cost rule from there (Strata buckets its
  policy by context too). Exact (window length only). `pmin` / `cost` force one rule.
- Calibration (sim/calib-1114.txt, 2,392 drafts, q-sampled): the top-32 gate estimate is over-confident — p 0.70–0.95 →
  accepted 0.49–0.62, p ≥ 0.95 → 0.81; by draft index 0.85 / 0.74 / 0.65 / 0.56. A calibrated map a(p) is the next
  refinement of the rule (with the full-vocab gate probability, plan step 1).
- D.4-lite, Strata 0.1.56 at `--kv int8 --max-context 262144` (parity/wrap/strata-plain.json), same prof_points requests:
  decode 8k 11.33 / 10.77, 32k 11.51 / 12.68 ms per token; prefill pf8k 1,104 t/s, pf32k 1,175. Ours: decode 8k
  11.27–11.38 (≈ parity, −2 … −4 %), 32k 13.8–14.1 (−15 %; with the depth rule ≈ 12.4–12.6, −5 %); prefill pf8k
  1,880–2,010 t/s, pf32k 1,845–1,910 (+60 … +70 %).

## L-123 · Seeded A/B: window rule default back to `pmin`; post-prompt refill stays opt-in
- Sampled ks.sh ×2 with PROF_SEED=1234 (same text in every arm; sim/b6-1114.log), ms per token 8k / 32k:
  pmin 12.11 / 12.88, 12.08 / 13.03; cost 12.06 / 13.37, 12.05 / 13.14; auto 12.08 / 13.30, 12.10 / 13.31;
  auto + BESPOKE_PF_REFILL=1 12.04 / 13.23, 12.05 / 13.29. At 32k the cost rule runs 191 rounds × 2.73 drafts
  (accept 0.62, 35.5 ms per round) vs pmin 234 × 1.69 (accept 0.70, 28.4 ms): +0.3 ms per token. At 8k equal.
- L-122's "cost rule −1.4 ms per token at 32k" came from unseeded requests (a different text per arm). Default
  BESPOKE_SPEC_RULE back to `pmin`; `cost` / `auto` stay selectable. The calibrated a(p) map (gate over-confident,
  L-122) is the remaining lever for the rule; without it longer windows don't pay on this hardware.
- Post-prompt refill (W13 A5's coarse arm, L-093): −0.04 ms per token, inside run-to-run spread → stays opt-in. A5's
  miss-curve study decides whether a smarter refill is worth it.
- Cross-engine caveat: our seeded 8k text costs 12.05 ms per token vs 11.3 on L-122's unseeded text, so the L-122
  "8k ≈ parity" row compares different texts. D.4 must average several seeds / requests per engine.

## L-124 · W13 A5: expert-cache transient after deep prompts — small on a warm core; the cold start is the cost
- `BESPOKE_STAGE_STATS=N` now takes a window (rounds), flushes at every prefill and reports wall ms per round.
- sim/a5.sh (fresh core per depth, 64-round windows; sim/b7-1114.log): first 64 rounds 362 / 367 / 396 misses per round
  at 8k / 32k / 64k vs 75–190 later. Confounded: every run started on a freshly loaded core.
- sim/a5b.sh (one core: warm-up decode, then 8k / 32k / 64k prompts, 16-round windows; sim/b9-1114.log, a5b/base):
  - cold start (first request after load): 924 / 436 / 205 misses, 230 / 56 / 34 ms per round over rounds 1–48, then
    20–28 ms → ~4 s extra on the first reply.
  - after an 8k prompt: 162 misses, 36.7 ms (first 16 rounds), then steady 21–27 ms; after 32k (960 MiB borrowed):
    132, 31.4 ms; after the 64k turn (48,949 new tokens, 529 MiB borrowed): 287, 43.6 ms, then steady. Cost of the
    post-prompt transient ≈ 16 rounds × 5–20 ms = 0.1–0.3 s per deep prompt (~1 % of a 1,400-token reply).
- Decision: no post-prompt refill policy (refill-from-history stays opt-in, L-093 / L-123). The cold start is the
  only sizeable cache cost → new item W13 A5b: preload the cache at core load from a decode hotness profile.

## L-125 · W13 A6: QSA selection width — ours matches the reference reading; no change
- No `modeling_qwen4_exp.py` on cherry / VENE (installed transformers predate qwen4_exp). Reference used: exllamav3
  (`junkinfer/src/exllamav3/exllamav3/modules/attention_fn/qsa_triton.py`, `dsa_triton.py`), the engine that made the
  21-case BF16 KL references: scores complete pooled blocks only (bound `(q_pos + 1) // compress_rate`), radix top-k of
  `budget / ratio` = 512 blocks, the query's incomplete pool appended as raw tokens ("QSA's forced tail block").
- Ours (`qsa_select_core`): the same — n = complete blocks, top 512, tail `n·ratio … pos`. Strata / ggml's 2,051-cell
  selection (tail via +1e9, a partial next block) is the deviation, ≤ 3 cells. Verdict: no change; A6 closed.

## L-126 · b10 gate, part 1: A3 exact but slower (stays opt-in); W7 arms crashed → cache bug in duplicate routes, FIXED
- **A3 `qsa_score_g` (BESPOKE_QSA_G=1)**, kd.sh ×2: fingerprints identical (6dcb66aa… / 70a67ea9…) — exact. ms per round
  old / new: r1 36.40 / 37.74 (8k), 36.90 / 40.68 (32k); r2 37.84 / 42.37, 40.10 / 48.73 (both arms drifted in r2).
  Slower, more so with depth: 328 CTAs × 8 warps walk blocks × rows serially, too little parallelism vs the per-row
  grids. Stays opt-in; the 200k nsys in b10 gives per-kernel times.
- **W7 BESPOKE_MTP_TOPK=8 / 6**: every request failed. Panic in `ExpertCache::update` (`map.remove(..).unwrap()` on
  None): `route_cut` fills dropped ranks with the top expert, so one update saw the same key several times, admitted
  it twice and left a stale `order` entry. Fix (391230d): each (layer, expert) counts once per update — a no-op for
  normal top-k routing. `BESPOKE_MTP_SKIP` (L-043) substitutes the same way, so its "substitution itself costs time"
  may have been this bug; W7 and MTP_SKIP re-run in sim/b12.sh.
- **Baseline drift:** the seeded ks.sh baseline (same text as b6: 233 rounds, 1.67 drafts) ran 16.4 / 17.4–17.7 ms per
  token vs 12.1 / 12.9–13.0 in b6 (36 vs 26.5 ms per round), while the greedy kd.sh old arm matched earlier (36.4 /
  36.9). Suspect: the n-gram rows of the generated text — warm in b6 after eight identical seeded runs, evicted since
  by Strata's D.4 rounds. b10's page-cache section (D.5) tests it.

## L-127 · b10 gate, part 2: A5b works (in-sample); D.5 page-cache hypothesis refuted; A4 at 200k hit OOM
- **A5b cache preload** (a5b.sh, profile written by the same workload — in-sample): preloaded 7,863 of 23,037 profiled
  experts in 661 ms at load; first reply rounds 1–16 / 17–32 / 33–48: 312.6 / 77.3 / 45.9 → 215.3 / 31.3 / 29.8 ms per
  round, misses 923 → 380 in the first window (≈ −2.5 s). Held-out check (profile from W2 p1) queued in sim/a5h.sh.
- **D.5 refuted:** ks.sh with ngram-pk12.bin dropped from the page cache (posix_fadvise DONTNEED) vs warm: 13.04 / 13.87
  vs 12.98 / 13.97 (r1), 13.07 / 13.99 vs 14.55 / 15.73 (r2) ms per token. Cold == warm; the n-gram table isn't the
  cause. But the same seeded text ran 12.1 (b6), 16.4 (b10 W7 baseline), 13.0 and 14.6 (here) ms per token: an
  unexplained run-to-run drift up to ~30 % with identical rounds and drafts. Next: log GPU clocks / temperature / power /
  throttle reasons during runs (nvidia-smi dmon) — every A/B is exposed to it; interleaving arms remains mandatory.
- **A4 / A3 at 200k:** gpu-spec-eval on deep200k (204,800-token prompt, KV streaming on) failed with
  CUDA_ERROR_OUT_OF_MEMORY after the prefill, both arms; the nsys traces hold only prefill kernels (qsa_score_tc 2.1 ms
  and qsa_select_rows2 1.15 ms per call over 2,280 calls). Decode at 200k is untested and may be broken: reproduce
  through the shell; then measure qsa_select at depth.

## L-128 · Phase G: GGUF weights run in the core — decode, exact speculative verify, prefill, serving (correctness-first kernels)
- **Setup:** `BESPOKE_GGUF=<file or dir>` (engine/src/gguf.rs; kernels/gguf.cu): main-model weights from a llama.cpp
  `qwen4exp` GGUF, config / tokenizer / n-gram table / MTP layer from the EXL3 checkpoint. Tensor map with every
  converter transform (SPEC "GGUF weights"); small tensors stored in the checkpoint's dtype (f16 / bf16, as the EXL3 path
  sees them); quantized linears through `lin` / `lin_rows` (warp-per-row GEMVs, 11 types) or, beyond 8 rows, f16 dequant
  in 64 MB slabs + the dense GEMM; routed experts in the pinned store ([gate][up][down] rows per expert), read from their
  cache slot or zero-copy (decode / verify) and dequantized per expert into f16 for the prefill GEMMs; staged-only
  admission forced off (admissions by H2D copies).
- **First target, Strata's GSQ-RCO IQ3_S** (54.8 GB; experts IQ4_NL / IQ3_XXS / IQ2_S / IQ3_S / IQ4_XS / Q2_0):
  - KL vs BF16, 21 cases, decode path: **0.184** (top-1 0.882; 0 non-finite in 32,359 positions). Ours at the same size:
    EXL3 3.18 0.166 (top-1 0.900); 3.68 0.088. Per case 0.049 (arithmetic) … 0.447 (wiki2_r0).
  - Prefill path, 5 cases: 0.112 / 0.245 / 0.190 / 0.264 / 0.179 vs decode 0.109 / 0.231 / 0.222 / 0.311 / 0.174.
  - Greedy speculative == plain: fingerprints identical 384/384 (deep32k @ 8k); 29.7 t/s plain, 34.6 speculative.
  - Through the shell (temp config + BESPOKE_GGUF): coherent chat; seeded sampled dec8k 28.7 ms per token (34.8 t/s,
    73.5 ms per round, accept 0.71), dec32k 29.8 (33.6 t/s). Prefill 424 t/s at 4k (gpu-forward --prefill).
- **Speed is the next work:** a verify round costs 73 ms vs ~30 on EXL3: one warp per output row with scalar decode,
  expert misses read zero-copy over PCIe inside the GEMVs, the prefill MoE dequantizes every expert per pass.
- **Unsloth UD-IQ3_XXS** (54.83 GB, same size), 21 cases, decode path: **KL 0.131** (top-1 0.896; 0 non-finite) — better
  than our EXL3 3.18 (0.166 / 0.900) and Strata's GSQ IQ3_S (0.184 / 0.882). Owner (2026-11-14): bring this quant to
  Strata's speed, copying Strata's design where useful; don't stop before parity.

## L-129 · G.S speed, rounds 1–2 (unsloth UD-IQ3_XXS): 34.8 → 65.7 t/s served at 8k (Strata ~88–92)
- **gq (Strata's MMVQ method, our code):** activations int8 per 32 values (gq_quant), weights unpacked into packed int8
  + scales, dp4a; dense linears and experts. Round 2: 32-value units (scales / f16 / pointer math once per sub-block),
  SIMD-in-register unpacking (32-bit loads from 2-aligned blocks, sign bits → byte masks via __vsub4, 8-nibble IQ4
  codebook by __byte_perm), 16 or 8 lanes per output row. Unpackers bit-exact vs the reference dequant (scratch
  unit_check.cu on real tensors, all 7 types). KL unchanged within noise (3 cases: 0.093 / 0.212 / 0.165 vs f32 0.093 /
  0.202 / 0.178).
- **Experts (Strata's structure):** unique experts per verify window (gq_uniq; each computed once for all its rows),
  misses staged (gq_plan + moe_stage; relabel admission), copy on the copy stream overlapped with phase 0 + shared.
- **Measured:** plain decode (sql_code_1025) 28 → 56 t/s; served (seeded ks points) dec8k 28.7 → 15.2 ms per token
  (65.7 t/s), dec32k 62.6 t/s. Decode-only profile per token: miss copies 5.6 ms, Q6_K dense 4.9 ms (unsloth keeps all
  dense in Q6_K: 2.8 GB per token, ≥ 3.1 ms at roofline), expert gate/up 4.5, down 1.1, HC ~2, quantize 0.9.
- **Misses are the biggest cost:** skipping the copies (timing experiment BESPOKE_GQ_NOSTAGE=1) gives 69.8 vs 49 t/s
  plain; overlap on the copy stream gains nothing measurable. Strata: 88.7 % hits, ~8 % of routed experts on the CPU,
  only 2.9 % over PCIe (its log) → CPU tier built (bespoke_cpu::gguf: AVX2 + VNNI, 2.4–5.8 ns per 32-value sub-block;
  gg_cpu.rs handoff; BESPOKE_GQ_CPU=n per layer) — correct (KL), but in the engine ~250–300 µs per expert (cold DRAM
  reads + contention; 113 µs isolated) > the GPU's layer time → slower (cap 1: 41 t/s, cap 2: 28). Off by default.
- One layer (IQ4_XS gate) makes slots 2.54 MiB; the rest are ≤ 2.08 MiB (Strata: 8,270 slots vs our ~6,800).

## L-130 · G.S round 3: the verify round is PCIe-bound on misses; staging overflow fixed; served 68 t/s at 8k
- Changes (all KL-identical where order-only): lins() quantizes a shared input once (q/k/v/indexer, qkv/z, shared
  gate/up); gq_uplan fuses uniq + plan; expert kernels templated on row capacity (1/2/4/8 → 48-64 instead of 96
  registers) and specialized on K (2,560 / 640, unrolled); weight tiles streamed into shared memory with coalesced
  16-byte loads; resident experts' down projection moved into the copy window (gu0 → dn0 → shared → wait → gu1 → dn1);
  **320 staging slots per step in GGUF mode** (160 overflowed into zero-copy in verify windows: spec 58.7 → 62.6 t/s).
- Served (seeded points): dec8k 15.2 → 14.7 ms per token (67.9 t/s), dec32k 63.8 t/s. Strata ~88–92.
- **Diagnosis:** served verify rounds have 110–260 misses (~150; hit ~85 %): ~375 MB over PCIe per round. The staging
  copy overlaps main-stream kernels 93 % of its time (trace) but averages 350 µs per layer = 8.75 MB at ~25 GB/s —
  PCIe saturated; the layer's phase 1 waits for it. Round time tracks misses (gpu-spec-eval: 59 misses → 29 ms per
  round, ≈ Strata; 300+ → 46-48 ms). Expert-kernel speedups therefore barely move served speed.
- Not helping: copy-stream priority (graph nodes), admission cap 256, post-prompt refill, the CPU tier (served: cap 1
  62 t/s, cap 2 48 t/s — 330-350 µs per CPU expert in the engine vs ~100 µs for the same expert's PCIe copy; a CPU
  expert must beat its copy to pay; Strata's CPU path is ~85 µs per expert).
- Earlier "misses cost 6 ms" (BESPOKE_GQ_NOSTAGE) was wrong: stale staging bytes change the routing. Cache-size
  sensitivity in plain decode was nil because per-layer copy latency, not volume, dominated at T = 1.
- Next: CPU tier to ≤ 100 µs per expert (per-256 activation scales with integer accumulation, one pool barrier,
  prefetch, measured on cold experts), more cache slots (one IQ4_XS layer forces 2.54 MiB slots: Strata has 8,270 slots
  vs our ~6,450), Strata's profile preload.

## L-131 · G.S1: static downs for the oversized layer → 2.07 MiB slots, served +12 %
- Expert sizes (unsloth UD-IQ3_XXS, per expert): IQ2_S + IQ4_NL 1.88 MiB (23 layers), IQ2_S + Q2_0 1.44 (3),
  IQ3_XXS + IQ4_NL 2.08 (21), IQ4_XS + IQ4_NL 2.54 (layer 47). The one IQ4_XS layer set the slot size for all.
- Change: ExpertStore picks the slot size S that maximizes (budget − static downs) / S over candidate sizes; every GGUF
  layer above S keeps its down matrices statically in VRAM (`Engine::gg_dn`, 450 MiB for layer 47, allocated before
  the cache budget), its ranges cover gate + up only (copies, cache, prefill pool, DMA pump all follow the ranges; the
  CPU tier still reads the full expert in the pinned store). `gq_dn_static` builds the per-unique-expert down
  addresses; prefill's moe_rows_gg reads downs there. A first rule (static above 1.1 × median) picked 22 layers → OOM.
  BESPOKE_GG_DN_STATIC=0: off. The f32 (non-gq) expert paths refuse static layers.
- Result: 6,242 → 8,200 slots (Strata: 8,270). KL identical (gk 3 cases: 0.173774 both). Served (seeded points,
  interleaved, 2 rounds each): dec8k 66.9 / 66.7 → 75.3 / 74.3 t/s, dec32k 63.5 / 62.1 → 71.0 / 69.4 t/s (31.1 vs
  34.9 ms per round). Same text in every arm (219 / 211 rounds).
- Note: gs.sh's EXTRA now goes into the temp config's [core.env] (before, it only reached the shell, not the core).

## L-132 · G.S2: CPU tier kernel 230 → 89 µs per cold expert; still a loss in the engine (stays off)
- bespoke_cpu::gguf rewritten ggml-style: activations per 256 for the super-block types with integer accumulation of
  (dpbusd × int scale) over the super-block, signs applied to x only (vpsignb with mask | 1), IQ4_NL two blocks per step
  (one FMA chain was latency-bound: 3.8 → 1.3 ns per 32), Q2_0 against x stored stride-4 permuted per 64 (srlv + and,
  Σq·x − Σx), AVX2 quantize (scalar round() was libm: 6.7 µs per row → 1.0), down rows four at a time (IQ4_NL).
  BESPOKE_CPU_PHASES=1 prints phase times, BESPOKE_CPU_PF=n prefetch (no effect; default 2).
- Single thread per 32 values: IQ2_S 4.8 → 2.4 ns, IQ3_XXS 5.8 → 2.7, IQ4_XS 1.3, IQ4_NL 2.4 → 1.3, Q2_0 2.9 → 1.7.
  Cold expert (IQ2_S + IQ4_NL, 64 cycled), 6 pinned threads: 230 → 89 µs (warm 62; Strata ~85). Raw 6-thread reads of a
  cold 2 MB region take 109-121 µs (17-19 GB/s; huge pages no better): the tier is at this box's DRAM limit.
- Engine (served, seeded): cap 1 unpinned 38.4 ms per round, cap 1 on 5 pinned threads 35.8, cap 2 40.4 vs 31.1 off;
  166-227 µs per post (DMA staging competes for host DRAM). KL (gk 3 cases) 0.1812 vs 0.1738: per-256 activation
  scales cost quality. Off by default; reopen if: per-32 activation scales at the same speed and PCIe misses stop
  dominating DRAM.

## L-133 · G.S: Strata runs the unsloth quant at 95 t/s; expert kernels lose the shared tile → served 77.7 t/s
- **Target re-measured on the same weights:** Strata with a pack built for UD-IQ3_XXS (tools/iq_pack.py --compat-bf16;
  shard 4 = the PLE table, downloaded; wrapper parity/wrap/strata-ud3xxs.json, otherwise strata-plain's flags): dec8k
  94.8 t/s (29.1 ms per round, 2.12 drafts, accept 0.83), dec32k 96.4 (22.1 ms, 1.57 drafts). Same session, its GSQ:
  100.8 / 85.3. The quant is not what limits us.
- **Per-row cost is the gap:** our rounds grow ~9 ms per verify row vs Strata's ~5 (intercepts ~10 ms both). The CPU
  tier with instant answers (BESPOKE_CPU_FAKE=1 timing switch) did not shorten rounds → PCIe misses are not the limiter;
  L-130's misses ↔ round time link was rows.
- **Expert kernels far from roofline** (gq_bench.cu microbenchmark, synthetic experts in 2.07 MiB slots, rotating sets):
  gate/up IQ2_S 291-373 GB/s, down IQ4_NL 416-533, vs a plain read of the same bytes 655-805. L-130's shared-memory row
  tile (52 KB per block → one block per SM, load and compute serialized) was the main loss; divergent IQ2_S / IQ3_XXS
  codebook lookups from L1 the next (now in shared memory). New: gate/up 18.9 / 43.8 / 48.9 µs (T1 / T3 / T4, was 28.8 /
  60.0 / 67.6), down (8 lanes, no tile) 15.9 / 30.1 / 35.7 (was 17.7 / 36.3 / 41.5). Per-type checks vs the original
  unpackers exact (tcheck.cu); engine KL identical (0.173774).
- Down at 4 lanes per row (64 rows per block) measured ~3 % faster and matched the reference in isolation, but changed
  engine KL to 0.1952 — unexplained; 8 lanes kept.
- Served (seeded): dec8k 74.8 → 77.7 t/s (30.1 ms per round), dec32k 70.2 → 72.9. Strata on the same quant: 94.8 / 96.4.

## L-134 · G.S: node-level comparison with Strata on the same quant; staging copy on 4 blocks per expert → 81.5 t/s
- Node-level nsys of both engines at dec8k on UD-IQ3_XXS (prof/{strata,bespoke}-d7ud; sim/gen_prof.py: per-round kernel
  budget of the generation window). Per round (traced): Strata 23.6 ms, busy 20.6, 2,176 kernels; ours 32.7 ms, busy
  29.5, 2,025 kernels. Ours: moe_stage 9.5 ms (copy stream; Strata fetch_blobs 2.8 + 1.9 ms memcpy, ~2.4× less over
  PCIe), expert kernels ~9.9 (Strata ~6.8; our MQ 8 calls 173-185 µs in the trace vs 64 µs isolated), gq_quant 1.75
  (337 calls at 5.2 µs; Strata's quantize 161 at 1.7 µs), dense GEMVs ~7.5 (Strata ~6.8), HC ~2.6 (2.1), uplan 0.83.
  Our main stream alone carries 25.6 ms per round. Strata spreads work over ~4 streams.
- The expert kernels run 1.8-2.7× slower in the engine than isolated: the staging copy (16 blocks per staged expert,
  ~100 blocks parked on PCIe latency) shares the SMs. BESPOKE_STAGE_BLOCKS (default now 4): served dec8k 77.7 → 81.5
  t/s, dec32k 72.9 → 76.5 (2 blocks: 80.7 / 76.7; 8: 79.1 / 73.9). Exact (same bytes copied).

## L-135 · G.S: CPU tier handoff fixed, GPU activation format; still a loss in served (stays off)
- gq_cpu_gather polled the done flag with volatile loads of mapped host memory: ~100 µs per layer (4.8 ms per round)
  even with instant CPU answers (BESPOKE_CPU_FAKE=1 trace). Now ld.acquire.sys polling, job table read once into shared
  memory, outputs by ld.relaxed.sys: the fake-tier round drops 32.5 → 28.5 ms (busy 24.3; no tier 30.6).
- CPU kernels now take the GPU's activation format (int8 per 32 values): float accumulation per sub-block of
  (dpbusd × int scale); Q2_0 in natural layout (pshufb replication + per-position field select). Test
  forward_matches_reference (3 jobs, 3 rows, 4 type pairs) vs an f32 reference: ~1 % relative error, like the GPU's
  int8 path. Cold expert 95 µs (per-256 version 89).
- Quality: 21-case KL cap 0 0.1322, cap 2 0.1372 (macro 0.1188 / 0.1227). The 3-case gk set is dominated by tail
  positions and moves ±0.02 under any numeric perturbation — use the 21-case set for CPU-tier verdicts.
- Served (seeded): cap 0 81.1 / 76.1 t/s (dec8k / dec32k), cap 1 74.5 / 75.6 (169 µs per one-expert post vs 95 µs
  isolated: DMA staging competes for host DRAM), cap 2 78.4 / 73.9; acceptance 0.70-0.72 with the tier vs 0.76.
  Off by default. Reopen if: host DRAM contention drops (fewer staged misses) or acceptance with the tier matches.

## L-136 · G.S: MTP dense from unsloth's Q8_0 MTP GGUF; cache policy vs Strata; CPU-tier window — no wins
- BESPOKE_GGUF_MTP=<mtp gguf>: the MTP layer's non-expert tensors from unsloth's Q8_0 MTP GGUF (blk.48 + nextn.*;
  eh_proj split by input halves, embedding half first — the swapped order drafts nothing; the MTP shared expert and
  routed experts stay the checkpoint's EXL3). Greedy deep32k: 155 vs 157 drafts accepted → MTP precision is not the
  drafter's limit. Kept as an option.
- Draft stats are text-dependent, not a drafter gap: dec8k ours 1.76 drafts / 0.76 vs Strata 2.12 / 0.83, but dec32k
  ours 1.93 / 0.74 vs Strata 1.57 / 0.72 (tokens per round 2.43 vs 2.13). Same sampling params (top_k 20, top_p 0.95).
- Strata's cache on this quant: 8,045 slots, pre-filled from its routing-frequency profile, "no eviction" plus adaptive
  swaps; 91.0 % hits per route, 8.8 % CPU, 2.3 % PCIe. Its profile converted to ours (sim/strata-profile.txt) with
  BESPOKE_ADMIT=0 (static): 70 % hits (unique experts per layer), 44 ms per round; with our admission (decay 0.98):
  88 %, 29.7 ms; decay 0.999: 85 %, 32-34 ms. Our dynamic policy stays. (Our stage stats count unique experts per
  layer; Strata counts per route — per route our hit rate is comparable.)
- CPU tier window (fake-tier trace): post → gather median 117 µs (p10 71, p90 457). Sustained DRAM read is 39-42 GB/s
  (a cold 2 MB burst 53 µs; the Rust raw-read test of L-132 was flawed) → our CPU tier is compute-bound (warm expert
  67 µs on 6 threads, IQ2_S 2.9 ns per 32 values; SIMD index + vpgatherqq: no gain). To pay it needs ~2 experts in
  ~120 µs in the engine. Parked.

## L-137 · G.S: Strata's design copied — fused gate/up + SwiGLU + quantize; host-core pinning; CPU-tier break-even
- Strata's kernel map on this quant (node trace): its gr_* kernels are the HC path (~3.8 ms per round vs our ~3.2);
  dense ≈ equal; experts native_gu_swiglu + native_down_multi ~3.4 ms vs our ~6.75 — but in isolation our gate / up
  (~480-520 GB/s) matches Strata's per-call rate; ours runs slower in the engine beside the staging copy (Strata runs its
  small PCIe share after the VRAM experts). Strata's split verify (two row groups) is opt-in and off.
- gq_moe_guq_<type>_<MQ> (Strata's native_gu_swiglu design): 512 threads = 32 hidden columns of one unique expert =
  one int8 block of each row, so the block forms silu(g)·u and quantizes it (gq_quant's arithmetic) for the down
  kernel: no f32 h round trip, no quantize launch per phase. KL bit-identical (0.173774). Served 80.2 / 74.7 →
  81.3 / 76.5 and 80.1 / 76.0 (~+1 %). Default on (BESPOKE_GQ_FUSE=0: off).
- CPU-tier break-even (BESPOKE_CPU_FAKE_US = spin per expert, greedy deep32k): no tier 73.0 t/s spec; fake 0 µs
  77.7, 40 µs 78.4, 60 µs 77.5, 80 µs 76.4 → the tier pays below ~80 µs per expert in the engine (≤ ~+6 %).
- BESPOKE_HOST_CPUS=0,1 (Strata pins its host thread to core 0, aux threads to 1, workers 2-10): the engine's own
  threads stay off the pool's cores. One-expert post 169 → 150 µs, two experts 286 → 214 µs. Served (repeated, same
  texts per arm): cap 1 28.4-28.5 / 30.5-30.6 ms per round vs cap 0 29.2-29.3 / 32.0 (dec8k / dec32k).
- 21-case KL with the CPU tier at cap 1 (+ host pinning): 0.1335 vs 0.1322 (cap 2: 0.1372). configs/shell-vene-gguf.toml
  = the GGUF bundle (shell-vene + unsloth UD-IQ3_XXS + CPU tier cap 1, workers 2-10, host 0-1); end-to-end chat OK.
- **Seed matters:** served points vary 68-84 t/s across seeds on our side (text-dependent drafting); with the CPU
  tier the text also depends on cache history. Multi-seed (11 / 22 / 33), dec8k + dec32k mean ms per token: ours cap 0
  13.59 (12.9 without one 37 ms-per-round outlier), cap 1 12.92; Strata 10.75 (89-96 t/s, steady, ~22-23 ms per round
  at ~1.5 drafts). Draft cut BESPOKE_SPEC_PMIN 0.8: 13.25, 0.85: 13.14 (fewer drafts, cheaper rounds, fewer tokens) —
  no gain; default stays 0.7. At equal drafts (~1.5) our round is ~27.5 ms vs Strata's ~22.5: the gap is ~5 ms per
  round of per-round work.

## L-138 · G.S: CPU tier on Strata's arithmetic; bundle at cap 2
- bespoke_cpu::gguf super-block types back to per-256 activations, now with Strata's CPU arithmetic: per 32 values and
  row maddubs(|w|, x·sign) → vpdpwssd with an int16 scale vector (IQ2_S from a 256-entry table, Strata's ScaleVecs),
  i32 over the super-block, one f32 FMA per super-block; IQ3_XXS signs from a 128 × u64 even-signs table (one
  set_epi64x of four loads). Single thread per 32 values: IQ2_S 2.94 → 2.14 ns, IQ3_XXS 3.21 → 2.42, IQ4_XS 1.67 → 1.19.
  Cold expert 97 → 82 µs, warm 69 → 55 (2 rows 95 → 72). In the engine: 104 µs per one-expert post (was 150), 174
  per two-expert post (was 214).
- Served multi-seed (11 / 22 / 33, dec8k + dec32k mean ms per token): cap 1 12.74, cap 2 12.66 (no tier 12.9-13.6;
  Strata 10.75). 21-case KL: cap 1 0.1331, cap 2 0.1338 (no tier 0.1322). configs/shell-vene-gguf.toml → cap 2.

## L-139 · G.S3 P1: GGUF prefill rebuilt on grouped GEMMs, an f16 tensor-core GEMM and Strata's prompt CPU share
- Targets (Strata on UD-IQ3_XXS, seeded served points): pf8k 2,593 tok/s, turn512 660, pf32k 2,758. Ours at the start
  of P1: 968 / 169 / 1,208 (per-expert dequant + small dense_gemm3 GEMMs: ~50k GEMMs of ~128 rows at <10 % of the
  tensor cores).
- gg_moe_gemm (grouped expert GEMM: one launch per layer and projection, quantized 64 × 64 weight tiles decoded into
  shared memory, mma.m16n8k16): prefill KL identical; experts beyond the prefill pool staged by bulk DMA first (the
  GEMM's small decode loads from mapped host memory were 5× slower). Chunked at 8,192 rows. pf8k 1,434.
- v2 (256 threads, 128-token tiles, double buffering) 26 → 39 TFLOPS; v3 on the gg_hgemm structure (ldmatrix, x
  gathered as f16 and staged by cp.async, weight tile decoded one K step ahead) 59-62 TFLOPS, bit-identical; v3 for
  experts with >= 64 rows, an f16-input 64 × 64 kernel for the rest.
- gg_hgemm (f16 tensor-core GEMM: 128 × 128 × 32 tiles, cp.async double buffering, ldmatrix, f32 accumulation;
  59-74 TFLOPS) for the GGUF dense projections (weights dequantized per 16 MB slab, x converted per 1,024 rows) in
  passes of 256-4,096 rows; 64 MB slabs / whole-pass f16 x broke the serving VRAM margin (OOM in the next request).
  Checkpoint dense matrices through gg_hgemm only at >= 2,048 outputs (narrow ones need dense_gemm3's split-K).
- Per-token combine: one block per token, float4, same order (bit-identical). Grouped staging copies on the copy stream
  with the resident experts' gate / up first.
- Strata's prompt CPU share: passes < 3,072 tokens with experts beyond the pool send BESPOKE_PF_CPU_FRAC (0.45) of
  them, fewest rows first, to the CPU tier's workers (a prefill task slot in the worker loop; x copied down once at
  the routing sync; outputs uploaded into their rows before the combine). Prefill KL, 21 cases: 0.1305 → 0.1308 (the
  8 cases under 1,024 tokens move +0.004 on average, as Strata reports for its share). turn512 417 → ~590 tok/s
  (frac 0.5: 600, 0.6: 355 — the CPU becomes the bottleneck).
- Served now: pf8k ~1,700-1,840 tok/s, turn512 ~590, pf32k ~1,760-1,850 (Strata 2,593 / 660 / 2,758). Node profile
  pf8k: ours GPU busy 3.6-4.0 s vs Strata 2.5 s; remaining gaps HC (~0.25 s), GEMMs (~0.3 s), gather / combine,
  GDN, a ~0.2 s host gap at the start (embedding + n-gram).
- Follow-ups: gg_hgemm2 (128 × 256 tiles, 3-stage cp.async in 92 KB dynamic shared memory; 60-86 TFLOPS,
  bit-identical) replaces gg_hgemm; the f16 dense path no longer capped at 4,096 rows. A first-request OOM (gdn_rows)
  traced to unbounded staging scratch: chunks now also end at BESPOKE_PF_GROUP_STAGED (128) staged experts (3 × 3
  served runs, no failures). The CPU share is chosen per layer before chunking (one task; its contributions added
  after the GPU experts'); chunks use compact row lists (the first per-layer version wrote out of bounds → non-finite
  logits, caught by the KL run). Prefill KL: share off = baseline exactly; share on moves short cases -0.004..+0.006.
  Served: pf8k ~1,740, turn512 ~575, pf32k ~1,705-1,710 tok/s.
- Per-layer cache of dequantized GGUF dense weights for all micro-batches of a pass (BESPOKE_PF_WCACHE_MIB, 160;
  cleared at each layer, at the layer's MoE and after the prefill — holding it into the MoE ran gpu-forward out of
  memory); gg_hgemm2f reads f32 activations (converted in registers, no f32 → f16 pass). KL identical. Served (second
  runs): pf8k ~1,920, turn512 ~600, pf32k ~1,920 tok/s (Strata 2,593 / 660 / 2,758).
- hc_upmix2 (the prefill HC up-mix on the gg_hgemm structure: 128 tokens × 4 streams × 32 columns, ldmatrix,
  cp.async; same mma sequence and epilogue, bit-identical): 257 → 154 ms per pf8k.

## L-140 · G.S3 D1: decode — two-rows-per-lane-group GEMV, parallel uplan; where the round goes now
- gq_gemv2 (R = 2 output rows per lane group; x loaded once for both): 32 lanes for K >= 4,096 (o_proj / ssm_out),
  16 lanes (bit-identical) for >= 3 rows and >= 4,096 outputs. Greedy deterministic plain decode 53.7 → 54.8 t/s;
  KL (gk) 0.1738 → 0.1728. Served multi-seed A/B with the CPU tier was inconclusive (text noise ±1 ms per token):
  decode A/Bs now use greedy gpu-spec-eval with the tier off (same text per arm when outputs are identical).
- gq_uplan2: the expert dedup in parallel (first occurrence and rank per row), thread 0 only walks the leaders;
  identical outputs (same rounds / drafts); spec 68.5-69.1 → 69.1-70.1 t/s.
- Node trace of the bundle (dec8k): GPU busy 27.0 ms per round (Strata 20.6): moe_stage 5.7 (was 9.4 before the CPU
  tier), dense Q6_K GEMV 5.6, gq_cpu_gather waits 1.7, expert kernels ~4.7, HC ~3.2, uplan 0.86. Kernels other than
  the staging copy ~21.5 ms (Strata ~19); the rest is the staging copy on our critical path (Strata ~1.5 ms).
- Staging copy split per layer (gq_stage_part): gate + up bytes first with their own event, then the down rows; phase
  1's gate / up starts while the down rows still cross PCIe. Identical outputs; greedy spec 69.4-69.9 → 70.4-71.3 t/s,
  plain +2 %. BESPOKE_GQ_SPLIT_STAGE=0: one copy.
- Tried: CPU tier on 10 SMT workers (cores 2-11): no faster than 5 (the kernel is compute-bound per core).

## L-141 · G.S3: int8 MMQ study (parked), device embedding in prefill, measured state
- Tensor throughput on this 3090 (unlocked): int8 m16n8k32 283.6 TOPS, int8 m16n8k16 283.1 (k16 at full rate), f16
  f32-acc 141.9 — int8 is 2× and per-16 scales cost nothing in mma shape. Strata's prefill mul_mat_q (ggml MMQ) covers
  experts and dense in ~0.86 s at 8k where our f16 GEMMs spend ~1.8 s.
- gg_moe_mmq study (bench only, scratchpad mmq.h / mmq_bench.cu): weights decoded to int8 + integer sub-scales,
  x int8 per 32, mma.m16n8k16.s8 per half, c0·is0 + c1·is1 in int32, one f32 scale per block. 128×128×32: 50-52
  TOPS; K step 64 (all threads decode): 60.5 (= our f16 gemm3 59); 2 blocks per SM via 128-register cap: spills,
  13 TOPS; 128×64 tiles: 47-51. ncu (K64): 8 warps per SM (190 registers, 57 KB smem), issue slots 42 %, latency-
  bound. Matching ggml MMQ needs a deeper redesign (more warps per SM at a large tile). Parked; reopen for prefill GEMMs.
- GGUF prefill embedding from the pinned GGUF table on the device (decode already used it; was host rows from the
  checkpoint replicated per stream, ~300 MB copied for 8k): pf8k ~1,870-2,000, pf32k ~1,920-2,010 tok/s. KL mixed
  (−0.003…+0.022 per case; prefill now matches decode's embedding).
- Remaining pf8k idle: one ~257 ms gap at the start (host n-gram gather 115 ms at 32 threads, I/O-bound; pool setup
  borrowing 448 slots; layer 0 waits its pool copies).
- int8 MMQ follow-ups (bench): 16 warps × 32×32 warp tiles 48-56 TOPS; ncu on the K64 version: IMMA pipe 22.6 %
  active, 15.4 instructions per int8 mma (per-element scaling); per-256 activations with int32 accumulation over the
  super-block (2 IMAD per element per sub-block) on 128×64 tiles: 46-51 TOPS (decode per 64 tokens doubles, 173
  registers). Parked for good: matching ggml MMQ needs its design (large tiles, high occupancy, low per-element cost).

## L-142 · G.S3 P1: the gate / up GEMMs gather their rows on the fly
- The layer input converted to f16 once per layer; gg_moe_gemm3g / gemmhg stage x rows through the chunk's token list
  (no gathered f16 copy of every routed row: ~100 ms per pf8k and a rows × 5 KB buffer). Bit-identical (KL equal).
  Served: pf8k 1,892 / 2,103, pf32k 1,963 / 2,076, turn512 ~600 tok/s (first / second run after start).


## L-143 · G.S3 P1: HC inject fused with the next norm, n-gram gather off the critical path, the GGUF's PLE table (off)
- hc_inject_norm_rows (Strata's gr_write_norm_rs): the attention / GDN output's inject into the residual and the mlp
  hyper-connection's rmsnorm in one pass (hc_inject_rows' arithmetic order, rmsnorm_1p_g's reduction), for micro-batches
  of > 8 rows (≤ 8 keep the verify-row fused residual). Bit-identical (4-case prefill outputs byte-equal; KL 0.149291).
  BESPOKE_PF_INJNORM=0: unfused. Served pf8k ~+1 % (noise-level).
- Start of a pass (pf8k nsys): 119 ms before the first kernel, then a 186 ms gap after the embedding (the host n-gram
  gather); BESPOKE_PF_TIME now prints the gather and pool timings in any mode. Warm page cache: 113 ms at 8k, 236-296
  ms per 16k pass; cold (first time a prompt's rows are read): 412-690 ms at 8k, 1,356 ms at 16k.
- Gather on a thread from the pass start (Strata reads a chunk's PLE rows while the GPU runs); the first PLE layer
  (layer 1 here, ple_layer_ids [2]) joins it; next-pass warming starts after the join as before. NgramTable::try_clone
  (sparse rows behind an Arc). Warm: waits 113 → 41 ms (8k), 236-296 → 84-87 ms (16k passes). Served A/B (interleaved,
  2 each): pf8k 3,700-4,004 vs 3,701-3,729 ms (first async run cold), pf32k 15,680-16,397 vs 15,778-16,068 ms.
  BESPOKE_PF_NG_ASYNC=0: gathered in place.
- Strata's same-quant run reads the unsloth set's shard 4 (per_layer_token_embd IQ4_NL [160, 320,001,536], 90 bytes
  per row, 28.8 GB: stays in the page cache) where we read the lossless pk12 table (241 bytes per row, 77 GB). Reader
  added (BESPOKE_PLE_GGUF=<shard 4>; mapped, rows dequantized as ggml); `ngram_pack --compare-gguf`: rel RMS 7.6 %,
  scale 0.997 vs pk12. 21-case KL (decode path, no CPU tier): 0.1334 → 0.1425 (wiki2_r7 0.117 → 0.196, r2 0.178 →
  0.209). REJECTED as default (quality first); kept as an option. Reopen if: a better-quantized table of that size.

## L-144 · G.S3 P1: dense GEMMs — whole-pass launches, shared-input weights in one launch; the power cap
- The 3090 runs at its 280 W limit during sustained tensor GEMMs: SM clock 2,100 → ~1,215 MHz (throttle reason SW power
  cap), so the sustained f16 ceiling is ~93 TF, not 142 (mma microbench: 141 TF at 8 warps per SM in short runs).
  gg_hgemm2f sustains 54.5 TF at 8,192 × 10,240 × 2,560 (f16 x: 58.8): ~60 % of the power-limited peak. ncu: tensor
  pipe 43 % active, barrier and math-throttle stalls. Tried (bench, bit-identical): one barrier per k step (no gain),
  16 warps of 64 × 32 (≤ 128 registers; +12 % at 1,024 × 10,240, −3 % at 8,192), M-fastest grid (+10 % / −10 % by
  shape). None kept. Under the cap, fewer bytes per FLOP is what pays (f16 x +8 % sustained).
- Per-micro-batch shapes (BESPOKE_PF_SHAPES, since removed): GDN qkv 10,240 / z 6,144 / out 2,560 (k 6,144); attention q
  12,288 / k 512 / v 512 / indexer 640 / o 2,560; shared expert gate / up 640, down 2,560 (k 640) over all rows in
  1,024-row chunks. Narrow outputs ran on 16-24 blocks (82 SMs): ~27 TF.
- gg_hgemm2f launches cover all rows (the 1,024-row chunks were for the old f16 x copy; BESPOKE_PF_HG_TC chunks).
  gg_hgemm2fm: up to 4 weights sharing x in one launch (attention q / k / v / indexer; shared gate / up); per-output
  arithmetic unchanged. Both bit-identical (4-case prefill byte-equal). BESPOKE_PF_HGM=0: one launch per weight.
  Served (interleaved, runs 2-4): pf8k 3,577 vs 3,623-3,641 ms, pf32k 15,128 vs 15,278-15,692 ms (+1.5-3 %).

## L-145 · G.S3 P1: cold n-gram gather at 256 reads in flight; where the rest of a served prefill goes
- Cold rows (pk12, 77 GB: falls out of the page cache between sessions; Strata's 28.8 GB IQ4_NL table stays in) are
  NVMe-IOPS-bound: gather ready at 565 ms (32 threads) → 368 (128) → ~310 (256 / 512) for an 8k prompt; 512 threads
  slowed layer 0's host side. Default BESPOKE_NG_THREADS 256 (next-pass warming keeps 32: BESPOKE_NG_WARM_THREADS).
  Served with the table evicted first (sim/ngcold.sh, posix_fadvise DONTNEED on the table only): pf8k 3,887-3,945 →
  3,684-3,707 ms; pf32k's first pass (rows not warmed by the warm-up) waits 537-692 ms (was ~1.4 s).
- BESPOKE_PF_TIME lines for the steps around a served prefill: n-gram ids 0.6 ms, flush / settle / ensure_kv ~0,
  passes, then the prompt-cache state snapshot 37 ms (cuMemHostAlloc of a fresh ~100 MB pinned slot for each of the
  first 8 prompts, then a synchronous copy) and elastic grow 23 ms. The pf8k nsys window's "first kernel +120 ms" is
  the client-side window start (the previous request's decode copies), not engine time.
- Served (warm, this build): pf8k 3,486-3,526 ms (2,180-2,204 tok/s), turn512 ~600, pf32k 15.56-15.76 s.

## L-146 · G.S3 P1: gg_hgemm4 — cutlass's sm80 mainloop for the dense f16 GEMMs
- Strata's pf32k (nsys, same quant): kernels 11.03 s in an 11.74 s window. mul_mat_q (int8 MMQ) runs only the experts
  (IQ2_S / IQ4_NL / IQ3_XXS / Q2_0 / IQ4_XS / Q8_0: 3.80 s; ours 3.77 s — parity); the Q6_K attention / GDN / shared
  projections go through cuBLAS's cutlass_80_tensorop_s16816gemm_f16_256x128_32x3 (1.89 s, ~100 TF), the BF16 HC
  matrices through bf16 cutlass / cuBLAS (~0.86 s). Ours: gg_hgemm2f + 2fm 3.21 s (~59 TF) for the same ~190 TFLOP.
- cuBLAS f16 at our shapes, sustained (bench): 92-97 TF, byte-identical to gg_hgemm2f at two of three shapes. ncu vs
  gg_hgemm2 (same tile 128 × 256 × 32, 8 warps, 1 block per SM): tensor pipe 89 % vs 43 %, DRAM reads 0.65 vs
  3.35 GB (our N-fastest grid read every weight tile from DRAM once per wave), 235 M vs 329 M instructions, 0 vs 990 k
  shared bank conflicts, barrier stalls 0.63 vs 7.08.
- gg_hgemm4: the same tile with both operands by cp.async (x converted to f16 per ≤ 4,096-row chunk first: same
  rounding), 64-B shared rows XOR-swizzled per 16-B chunk, 4 stages (98 KB), warp fragments double-buffered across
  the k step and the barrier, one barrier per k tile, panel raster (P = 4 weight tiles), up to 4 weights sharing x.
  Bench sustained: 84-91 TF (gg_hgemm2f 56-72), bit-identical. Panel raster alone on gg_hgemm2f: +10-20 % on large
  shapes. Engine: all f16 dense GEMM paths (GGUF cached / slab, checkpoint dense, shared-input); 4-case prefill
  byte-equal. BESPOKE_PF_HG4=0: gg_hgemm2f; BESPOKE_PF_HG4_P, BESPOKE_PF_HG4_ROWS.
- Served (interleaved, 2 each): pf8k 3,353-3,578 vs 3,579-3,585 ms; pf32k 14,358-14,711 vs 14,994-15,219 ms.

## L-147 · G.S3 P1: compact per-chunk combine, residual rows in place, GDN qkv + z in one launch
- pf32k trace after L-146 (cold table): 428 ms of gaps between each chunk's last down GEMM and its combine (1,925
  chunks): the host built and copied a t × nr token→row table per chunk (O(t × chunks); 16k passes ~20 chunks per
  layer) and gg_combine_tok4 ran over every token. gg_combine_tok4l: the chunk's touched tokens only (~40 %), rows in
  the full table's order; host loop with one HashMap lookup per expert. Bit-identical. BESPOKE_PF_COMBL=0: old.
- The mixer micro-batch's residual rows are used in place in hs through a non-owning alias (HsAlias: leaked on drop)
  instead of copied out and back (~94 MB of device copies per micro-batch, 335 ms per pf32k). Bit-identical.
  BESPOKE_PF_HS_ALIAS=0: copies.
- GDN in_proj_qkv + in_proj_z through gg_rows_gemm_multi (one x conversion and launch). Bit-identical.
- gg_f32_to_f16 for the hgemm4 inputs: 202 ms per pf32k (5,152 launches) — next: f16 from the producers.
- Served (interleaved, 2 each, all three on vs off): pf8k 3,296-3,428 vs 3,405-3,437 ms; pf32k 14,040-14,193 vs
  14,482-14,642 ms; turn512 621-634 (noisy).

## L-148 · G.S3 P1: HC read with f16 normalized rows (Strata's gr_write_norm_rs / gr_mix_r)
- hc_norm16_rows: the hyper-connection norm (after the inject for the mlp half) writes per-row rsqrt scales and the
  normalized rows as f16 instead of f32; dense_gemm3h (dense_gemm3 on f16 x) runs the down and inject projections on
  them (dense_gemm3 rounded the f32 rows identically); hc_upmix2r recomputes the normalized values from hs · rs ·
  (1 + w) in its epilogue (the norm's expression). Bit-identical (4-case prefill byte-equal; nsys: hc_norm16_rows /
  dense_gemm3h / hc_upmix2r replace rmsnorm_1p_g / dense_gemm3 / hc_upmix2 in the mixer). Micro-batches of >= 256
  rows. BESPOKE_PF_HC16=0: f32 rows.
- Served (interleaved, 2 each): pf8k 3,254-3,404 vs 3,287-3,334 ms, pf32k 13,805-14,054 vs 13,913-14,179 ms
  (noise-level); 42 MB less scratch per micro-batch (f32 normed rows).

## L-149 · G.S3 P1: post-MoE inject folded into the next layer's first norm; chunk size and micro-batch probes
- The MoE output's inject into hs (hc_inject_rows over all rows, 0.21 s per pf32k) now runs inside the next layer's
  attention-HC norm per micro-batch (hc_norm16_rows with out / inj; the inject_rows fallback when HC16 does not apply);
  the layer before a PLE layer and the last layer inject as before. Bit-identical. Served (interleaved, 2 each):
  pf8k 3,279-3,381 vs 3,304-3,322 ms, pf32k 13,944-14,120 vs 13,848-14,078 (noise-level). BESPOKE_PF_INJ_NEXT=0: old.
- Probes (not kept): MoE chunks of 16,384 rows (BESPOKE_PF_GROUP_ROWS) byte-identical but slower (pf8k 3,462 vs 3,264
  ms), 32,768 OOM; mixer micro-batch 2,048 (BESPOKE_UBATCH) OOMs in the PLE block within the 1.5 GB serving margin even
  with a 1.8 GB pool reserve. gg_combine_tok4l still 517 ms per pf32k: the cost is each chunk re-reading / re-writing
  the touched tokens' output rows (~20 chunks per layer at 16k), not the token count (Strata combines once per layer).
- Decode (bundle config, sim/ds.sh): Strata's profile preload (BESPOKE_CACHE_PROFILE=sim/strata-profile.txt) 13.37 vs
  12.94 ms per token mean of 6 (no gain); stage stats on the bundle: hits ~850, misses 120-190 per round (82-87 %
  unique), 55-100 staged. sim/gs.sh defaults to Strata's GSQ IQ3_S on shell-vene.toml (not this bundle).

## L-150 · G.S3 D1: gq_gemv2 with R = 1 for the decode shapes
- gemv_bench (Q6_K): R = 1 (one output row per lane group, twice the blocks) vs the engine's R = 2, outputs identical:
  2560 × 10240 t3 39.6 → 36.5 µs, 2560 × 12288 t3 59.8 → 47.8, 6144 × 2560 t3 29.3 → 23.3, t1 −10…−20 % (R = 2
  starved the SMs; its halved x traffic only wins at 16 lanes, t5, 10,240 outputs: 47.5 vs 51.0). Dispatch: R = 1
  except that case; BESPOKE_GQ_GEMV2_R=2 restores R = 2.
- Greedy deep32k (gpu-spec-eval, ×2): same rounds / drafts / accepted, speculative = plain 384 / 384; 77.8 / 76.6 →
  78.1 / 77.4 t/s (+0.4-1 %; smaller than in isolation).

## L-151 · G.S3 D1: decode "launch gaps" were a node-tracing artifact; verify graph split — REJECTED
- A node-level nsys decode trace (`--cuda-graph-trace=node`) showed ~1.8 ms per round of main-stream idle after the
  verify's first nodes: cuGraphLaunch took ~1.9 ms for the ~1,900-node verify graph (~1 µs per node; the 71-node MTP
  graph ~117 µs). Splitting the verify into 4 graphs over layer ranges (hs kept in hs_m_dev) gave identical tokens and
  no speed (greedy deep32k 78.5 / 77.6 vs 79.2 / 78.0 t/s). BESPOKE_HOST_TIME on the served path: steady-state launch
  0.02 ms with one graph or four — node-level tracing instruments every node and inflates launches. Reverted.
  Rule: take host-gap numbers from graph-level traces or BESPOKE_HOST_TIME, kernel times from node-level traces.
- Real decode host costs (BESPOKE_HOST_TIME, served dec8k): verify host prep 0.05-0.4 ms (n-gram rows prefetched),
  cache update ~0.4-0.5 ms + reads ~0.2 ms per round, logits copy ~0.3 ms.

## L-152 · G.S3 P1: GDN conv parallel over time; GGUF prefill is not pass-length independent (pre-existing)
- conv4_par: conv4_seq's outputs over (16-row chunk, channel) — each output needs inputs t-3..t only (old state for
  t < 3), same expression; conv4_state writes the checkpoint shadows and the new state afterwards. conv4_seq ran one
  thread per channel over all rows (40 blocks: 211 µs per 1,024-row micro-batch, ~400 GB/s). 4-case prefill byte-equal;
  gpu-ckpt-check gives the same result as conv4_seq (below). BESPOKE_PF_CONV_PAR=0: conv4_seq. Served (interleaved, 2
  each): pf8k 3,219-3,395 vs 3,205-3,231 ms, pf32k 13,569-13,813 vs 13,572-13,819 (noise-level).
- gpu-ckpt-check (code_4097, checkpoints at 1,497 and 3,097, GGUF): the earlier checkpoint is byte-identical between
  one pass and segmented passes, the later one and the last logits differ (101,022,933 bytes; the same with conv4_seq):
  the GGUF prefill depends on the pass length — likely the per-expert kernel choice by row count (gemm3 for >= 64
  rows, the 64 × 64 f16-input kernel below) and the prompt CPU share (< 3,072 tokens). Open item: make the expert
  kernels agree per row (or fix the choice by expert, not by pass), then re-run the check.

## L-153 · G.S3: probes without a win (logged so they are not repeated)
- Mixer micro-batch 2,048 with the PLE block in 1,024-row sub-chunks: still OOM (now in the GDN chunk scan's scratch)
  inside the 1.5 GB margin, also in gpu-forward. More margin costs decode cache slots: stays at 1,024.
- gg_hgemm4 raster: weight tiles fastest inside a panel (current) beats tokens fastest at every large shape
  (8,192 × 10,240: 85.4 vs 79.0 TF; 16,384 × 12,288: 77.6 vs 66.8); panel width 2 / 4 / 8 within ±2 %.
- Decode staging blocks per expert (BESPOKE_STAGE_BLOCKS) 2 / 4 / 8, greedy deep32k ×2: 77.2 / 76.8, 77.4 / 76.7,
  76.0 / 75.9 t/s — 4 stays. Served multi-seed decode differences of 1-2 % are below the run-to-run spread (±1 ms per
  token per run): use greedy gpu-spec-eval for decode A/Bs.
- gq_gemv (v1) and gq_gemv2 with 16 lanes and R = 1 are the same kernel in effect (identical outputs, equal speed).
- Prefill attention: a per-token kernel like Strata's prompt_attn_i8v3 pays off with int8 K / V only — with f16 K / V it
  reads ~2× the bytes per token of our 4-token union walk (Strata reads 1 MB per token and KV head in int8; our union
  ~0.97 MB in f16). Tied to the prefill KV format.

## L-154 · G.S4 P2: int8 prefill attention on the q8 KV records (Strata's prompt_attn_i8v3 method)
- The KV store is q8 (records: 512 int8 codes + 8 fp16 scales per 64 values per cell); prefill attention used to
  dequantize the prefix into an f16 staging copy and attend the pass's own rows in f16 before publishing them.
  attn_prep_rows already writes the pass's records into the record staging, so attn_q8 reads records only: a
  128-thread block per (row, KV head) over the row's own selection (no 4-token union), warp w = dims 64w.. = one scale
  group, scores as f16 mma on the exact codes × the group's K scale summed over warps, online softmax by rows, p.v with
  the V scale folded into p, per-warp cp.async K / V slices (K(c+1) during softmax / p.v, V(c+1) during scores).
  145 registers, 32 KB smem, 3 blocks per SM. Sparse rows (beyond the selection budget) only; the dense rows keep the
  f16 tile kernel. BESPOKE_PF_ATTN_Q8=0: the f16 tile kernel.
- KL (4 cases, gpu-forward with BESPOKE_KV_RESIDENT=1024 so the q8 store is used): 0.149291 → 0.151767 — all of it in
  the 4k cases (code 0.2329 → 0.2355, natural 0.0602 → 0.0629): the pass's own keys are now attended as q8, as decode
  and every later pass see them (a prefix beyond the first pass was q8 in both arms). NB: gpu-forward streams (and so
  uses q8 at all) only when max context > BESPOKE_KV_RESIDENT.
- Served (interleaved, 2 each): pf32k 13,142-13,246 vs 13,467-13,725 ms (~−3 %); pf8k 3,260-3,406 vs 3,222-3,261
  (neutral; most of an 8k prompt is under the budget); turn512 unchanged within noise.

## L-155 · G.S4 D2: decode probes against Strata's round structure — none kept
- Strata dec8k (node trace, prof/strata-d7ud): 2,176 kernels per round (≈ ours), kernel time 25.0 ms per round in
  20.6 ms busy (ours ~33.5 in ~28.5). Its main stream carries 12.2 ms; experts (native_gu_swiglu / down_multi) and its
  PCIe fetch (fetch_blobs 2.8 ms per round) run on side streams. Per category vs ours: dense GEMVs ≈ equal, expert
  kernels ≈ equal (~5.2-5.5 ms), HC ours 2.8 vs 3.8, CPU-wait spin ≈ equal (1.5) — the difference is the staging:
  gq_stage_part 6.9 ms per round vs ~2.8 (we stage ~55-100 experts a round over PCIe, Strata ~33 routes; similar
  total misses, but its CPU serves ~80 % of them, ours ~45 %).
- BESPOKE_PROF=ev (greedy, CPU tier off): moe_experts 14.6 of 33.8 ms per round (event-inflated).
- Background promotions (Strata's adaptive swaps: this round's non-staged misses copied host→device on the copy
  stream after the rollback launch, the next forward waits): 5-13 per round pass the score test; unique hit rate
  83-89 % with or without — CPU-served misses are mostly one-off. Reverted.
- CPU tier cap 2 / 3 / 4 (sim/ds.sh, 3 seeds × dec8k / dec32k): 12.99 / 12.93 / 13.97 ms per token. The tier costs
  ~95 µs per expert (170.6 µs per post at 1.76 experts, 225.3 at 2.36; BESPOKE_CPU_STATS) — IQ codebook decode bound.
- Shared expert on a side stream inside the verify graph (stream override for the GEMV helpers, fork / join by
  events): greedy deep32k 75.3 / 74.6 vs 79.1 / 77.6 t/s (−4 %, identical tokens). Reverted.
- sim/ds.sh / pfs.sh: EXTRA now replaces keys already in the bundle (a duplicate TOML key failed the shell start).

## L-156 · G.S4: step-by-step decode map vs Strata (owner method: every step ≥ Strata's, else port Strata's method)
- Strata on VENE with STRATA_VERIFY_PROFILE + STRATA_DECODE_TIMING (wrap/strata-dtime-ud3xxs.json, sim/sds.sh = the
  Strata twin of sim/ds.sh): dec8k 86.4 / dec32k 83.0 t/s (seed 11, profiler on), pf8k 2,520, pf32k 2,817. Window:
  verify 22-25 ms = GPU-reach wait ~12 + per-layer host ~9-12 (its CPU pool); per layer-window CPU experts 2.27
  (2.75 rows), VRAM hits 21.1, PCIe 0.70; ~30 background swaps per window; CPU ~105-110 µs per expert (ours ~95).
- tools/catprof.py (node traces, per round, function categories; ours prof/bespoke-dec8k-n, Strata prof/strata-d7ud):
  staging 7.53 vs 3.05 · dense GEMVs 9.15 vs 6.85 · attention 2.23 vs 1.10 · expert kernels 6.80 vs 6.03 · routing /
  plan 0.89 vs 0.25 · CPU wait 1.87 vs 1.77 · GDN 0.87 vs 0.93 · HC 3.06 vs 3.81 (ours faster) · total 33.5 vs 25.0.
  (ours ~2.9 verify rows per round vs Strata ~2.5.)
- Strata's Q6_K decode MMVQ (b6_mmvq_rows: 2 rows per block, 4 warps, q8_1 activations) ported as mmvq_q6k_c1..8
  (kernels/gguf.cu, not wired): in isolation equal to our gq_gemv2 R1 (t3 10,240 rows 36.5 vs 36.5 µs; t5 ours
  faster) — the dense gap is in-engine, not the kernel.
- Order of work: staging (Strata's CPU / PCIe split of the misses), dense in-engine, attention, routing, experts.

## L-157 · G.S4 D2: decode attention on Strata's kernel by default; matched decode baseline
- Matched baseline (sim/sds.sh vs sim/ds.sh, seeds 11 / 22 / 33, dec8k + dec32k): Strata 10.25 / 10.99 / 10.94 / 10.59 /
  10.45 / 10.69 ms per token (mean 10.65 = 93.9 t/s); ours ~12.2 (pmin 0.7: 12.25 mean). Gap 14.6 %.
- attn_partial_gqa3 (L-091's port of Strata's attn_chunk_kernel_pre75) at depth: greedy deep32k 77.2 / 78.4 vs 76.2 /
  75.7 t/s, identical tokens → default on (BESPOKE_ATTN_V3=0: the old kernel).
- Probes: Strata-like CPU share (BESPOKE_GQ_CPU=8, BESPOKE_CPU_FRAC 0.65 / 0.75): +20 % per token (the GPU waits for
  the CPU); draft confidence cut BESPOKE_SPEC_PMIN 0.7 / 0.8 / 0.85: 12.25 / 12.30 / 12.17 ms per token (fewer drafts,
  higher acceptance, same per-token cost).

## L-158 · G.S4: step-by-step prefill map vs Strata (pf32k); shared expert before the routing round trip
- tools/catpf.py (pf32k, ours prof/bespoke-pf32k5 warm-ish, Strata prof/strata-ud-pf): window 13,436 vs 11,743 ms;
  idle 1,366 vs 709 · dense f16 GEMM incl. f32→f16 2,512 vs ~1,890 (Strata: cuBLAS / cutlass f16 256x128_32x3) · HC
  ~2,050 vs ~1,850 (its bf16 HC GEMMs counted) · GDN 868 vs 697 · routing 109 vs 10 · attention 1,454 vs 1,474 (parity
  since L-154) · experts 4,716 vs 4,844 (ours faster).
- Idle, by cause: n-gram gather waits 646 ms (323 per 16k pass; each fresh engine start pins ~60 GB and our 77 GB
  lossless table drops out of the page cache — Strata's 28.8 GB IQ4_NL table stays resident; 256 reads in flight is
  the NVMe ceiling) · MoE host planning 142 ms (route → plan with an idle GPU, 1.5 ms per layer at 16k) · pass start
  ~66 ms per pass (host side: hs alloc 0.6 ms, warm join 0 — the GPU-side gap is the stream-ordered pool mapping fresh
  memory after a trim) · ~170 ms of small per-chunk / micro-batch host gaps.
- moe_rows_gg: the shared expert is queued before the routing's host round trip (it does not need the routing; added
  last as before): byte-identical (4-case prefill). BESPOKE_PF_SHARED_EARLY=0: at the end. BESPOKE_PF_TIME prints the
  pass hs allocation and the warm-thread join.
- Follow-up: the routing read-back went to the copy stream (after an event right behind the router) — on the main
  stream it waited for the early shared expert. Byte-identical. Served (runs 2-4 of an interleaved set; the first run
  after a build is always slow — cold n-gram table): pf8k 3,198 vs 3,222 / 3,242 ms, pf32k 13,164 vs 13,135 / 13,251
  (noise-level). Kept (hides host planning in the trace).

## L-159 · G.S4: Strata's n-gram methods (double buffer, preload); Q8_0 table rejected; shared expert early opt-in
- Strata's source (src/prefill/prefill.cpp ple_gather / ple_land, src/kernels/ngram.cpp): chunk-major prefill; a chunk's
  PLE rows are gathered on a thread into one of two pinned buffers — the first chunk's beside layer 0, every later
  chunk's during the whole previous chunk. Table reads: PleIo::Direct (O_DIRECT, 256 in flight, 1M-row cache) by
  default; its residency policy picks `--ple-io ram` when table + expert arena fit the free RAM (our parity runs: 26.8 GiB
  table, faulted in on 16 threads in 8.9 s at start, not locked — RLIMIT_MEMLOCK — so reclaimable).
- Ported: (1) the next pass's rows gathered in full on a thread during the current pass (second buffer; was page-cache
  warming only): pf32k second-pass wait 77-135 → ~46 ms. BESPOKE_PF_NG_NEXT=0: warming. (2) NgramTable::preload: the
  table files read into the page cache on 16 threads (64 MB pieces, fadvise WILLNEED) up to MemAvailable minus
  BESPOKE_NG_PRELOAD_RESERVE_GIB (16) after everything is pinned, before serving: 46.7 GiB (~60 % of the 77 GB lossless
  table) in 16.5 s. On the repeated-prompt benchmark it hurt (it evicts rows earlier runs cached; pass-1 waits 337-538
  vs 161-188 ms, pf32k ~2 % slower) — opt-in (BESPOKE_NG_PRELOAD=1 / async) until measured on fresh prompts.
- Q8_0 table (ggml blocks, 170 B a row, 54.4 GB — would fit in RAM for a full preload): 21-case KL 0.1334 → 0.1367
  (+0.0034; IQ4_NL +0.0092). REJECTED by the owner (lossless only); converter and reader removed.
- Shared expert before the routing round trip (L-158): default back to off — holding its rows × 2,560 output through the
  MoE (~168 MB at 16k rows) ran 16k-row passes out of memory inside the 1.5 GB serving margin (HTTP 500s); served speed
  was neutral, unverified by trace (copy-stream read-back may wait behind pool copies). BESPOKE_PF_SHARED_EARLY=1 opts in.
- NB: another session on cherry commits with a broad add; this work landed inside its commit b964fe0.

## L-160 · Fresh-prompt n-gram cost; preload removed (owner: no n-gram table in RAM)
- New fresh-prompt bench (sim/fng.sh + sim/fresh.py: table evicted, never-seen corpus slices): 8k prompts 1,700-2,050 tok/s
  vs 2,400 on the repeated benchmark; first-pass n-gram waits 125-490 ms. Preload of 44.9 GiB: +2-10 % on three of four.
- The table's drive (Kingston NV2, DRAM-less, btrfs on LVM) tops out at ~185-210k random 4K reads/s whatever the method
  (fio: O_DIRECT io_uring QD256, buffered psync ×256, buffered io_uring); our 256-thread gather already runs at ~208k
  rows/s, so Strata's Direct reader (O_DIRECT, 256 in flight) cannot be faster here.
- Studied, then dropped on the owner's word: a frequency-ranked hot-row copy (~140M training tokens of wildchat / hermes /
  code, no benchmark text) — 43 GiB served ~88-91 % of fresh rows vs ~58 % for the file-order preload.
- Owner decision: no part of the n-gram table resident in RAM (no preload, no hot store, no Q8). The preload code is
  removed. Fresh-prompt cost must come down by overlap: rows are first needed at ple_layer_ids (an early layer), per
  micro-batch.

## L-161 · N-gram hot set: 500 MiB of the most-used rows in memory (owner: cap 500 MB, configurable)
- Owner allowed a hot tier of at most ~500 MB. `tools/ngram_hot.py` ranks rows by use over ~140M training tokens
  (hermes agent traces, wildchat, Python / Rust / C++ code, markdown — no benchmark text; calib-v0 contains W1 / W5 and is
  excluded) via the new `vene-flashnext-cuda ngram-ids`; `ngram_pack --hot` writes ngram-hot.bin (ids hottest first,
  then the rows' pk12 bytes); the engine keeps the top BESPOKE_NG_HOT_MIB (default = cap 500, 0 = off) in one buffer
  with a sorted id index (2.14M rows, 0.4 s at open). `ngram_pack --hot-verify`: 3.14M rows byte-identical (lossless).
- Offline: 100 / 250 / 500 MiB serve 16-19 / 22-25 / 26-29 % of fresh prompts' row reads (W1, W5 text).
- Served, fresh slices, table evicted, interleaved ×2 (sim/fng.sh): 4 prompts (48k tokens) 23.21 / 23.08 s → 22.72 /
  22.58 s (−2.1 %), 7 of 8 faster. Kept on. (A "map" of the table cannot help: a row's offset is id × 241 already;
  the cost is the drive's ~200k random reads/s.) Training texts and hot-ids.u32: /mnt/barbara/bespoke/ngstat/.

## L-162 · Dense prefill GEMM: CUTLASS iterator features (hg5) in gg_hgemm4
- Per-thread precomputed smem / global copy offsets, the k = 16 fragment offset as k = 0 XOR 16, the next stage's
  cp.async split in two halves across the two warp MMA steps (CUTLASS copy_tiles_and_advance), float2 epilogue stores.
  Same arithmetic: bit-identical to the old hgemm4 (bench maxdiff 0; pfab outputs "same").
- Isolated (3090, nvcc 13.2): 4096×8192×2560 hg4 104 → 114 TF (cuBLAS 99); 16384×2560×4096 100 → 107 (cuBLAS 94);
  8192×1024×2560 85 → 90 (cuBLAS 106: 4 N tiles, wave quantization at one 96 KB block per SM — open).
- Served: pf32k 2,483 / 2,562 (was 2,450-2,520), pf8k 2,345 / 2,392 (noise band).

## L-163 · Decode staging: where Strata's advantage is; CPU tier on Strata's task split and gathered decode
- Strata's verify (src/core/verify.cpp) splits a window into two row groups only with --spec-split (opt-in, "exact but
  slower"; not in the parity config): G = 1 there — row-group pipelining is NOT its edge.
- BESPOKE_STAGE_STATS by rows (dec8k): hit rates match Strata's (ours 87 % at 3 rows, Strata 87.6 % at ~2.5); the gap is
  the split of the misses — Strata per layer-window 2.27 CPU / 0.70 PCIe, ours at 3 rows 1.80 / 1.52 (cap 2), at 5 rows
  2.13 / 3.23 (25 % of our rounds verify 5 rows). Staging time = PCIe experts × 2.08 MiB at PCIe speed.
- Our CPU tier in-engine: ~300 µs per post (1.76 experts; gate/up 216, down 82, prep 4) vs ~95 µs per expert isolated.
  BESPOKE_POOL_STATS (now printed by the GGUF tier): one participant ~280 µs while the others ~190 — a different core
  each run (machine load; load average ~9 with the peer session), and the static split waits for it.
- Ported Strata's pool split ("tasks/phase 18" for 6 participants): each phase dealt in BESPOKE_CPU_TASKS (default 3) ×
  participants chunks from a counter (0 = static). Served A/B ×2 (seed 11, dec8k + dec32k): static 13.44 / 13.56,
  11.74 / 13.33 vs dealt 12.33 / 13.11, 12.61 / 12.24 ms/token (−3.4 %); posts 303 / 218 → 227 / 235 µs.
- Ported Strata's gathered IQ3_XXS decode (iq_avx2.cpp Fmt32<118>: vpgatherdd grid, vpgatherdq even signs):
  cpu_gguf_bench (new: real expert shapes, streamed) rows 1 93 → 88 µs, rows 3 128-152 → 123 µs per expert, identical
  checksums; default on (BESPOKE_IQ_GATHER=0: scalar).
- Next: with the CPU faster, re-test a higher CPU share (cap 3 / Strata's ~76 % of misses) to cut PCIe staging.

## L-164 · hg7: the dense prefill GEMM as a tile family with CUTLASS's address discipline (default 128x256x4)
- Real shapes (pf8k, BESPOKE_HG4_SHAPES debug print): mostly M = 1024 micro-batches — 1024×6144→2560 (672 calls),
  1024×2560→10240+6144 (504), 1024×2560→12288+512+512+640 (168), 4096×640→2560, 4096×2560→640+640, tails 716 / 516.
- Bench (/tmp/ggcu b6: 3 s thermal warm-up, round-robin ~30 ms windows, median; the 3090 throttles under 280 W, so a
  back-to-back bench favours whichever runs first — earlier numbers were also polluted by a second session's runs):
  cuBLAS picks cutlass 128x128_32x4 / 256x128_32x3; at locked clocks it ran 47.7M instructions vs hgemm4 58.9M and
  sustained 1.62 GHz where ours dropped to 1.33 GHz.
- hg7 (kernels/gguf.cu hg7_body<BM, BN, ST>): every LDSM / LDGSTS address = one base register + immediate (the swizzle
  is invariant under the 16-row fragment and T/4-row copy steps; k16 = separate base), no zfill (clamped rows only feed
  unstored outputs), 45M instructions. Unrolling by the stage count and serpentine MMA order measured worse / neutral.
  Bit-identical (bench maxdiff 0; pfab outputs "same", KL 0.149291).
- Sustained medians vs cuBLAS, best tile per shape (two clean runs): 1024×6144 309-312 vs 321-328 µs (256);
  1024 wide 902-911 vs 922-931 (128x3); 12288-segs 776-798 vs 792-802 (128x3); 4096×640 165-171 vs 192 (128x3);
  640+640 275-284 vs 282-286 (128x3); 716×6144 293-296 vs 323-326 (256); 516-row tail 619-630 vs 581-597 (LOSS, 4-6 %;
  64-row tiles, 3 stages, panel width 1-64 and an M-tail split all worse). Old hgemm4: 20-40 % behind cuBLAS sustained.
- Served (interleaved ×2, noisy: load 5-9 from a second session): hgemm4 2,366 / 2,478, hg7-256 2,418 / 2,493, rule
  (128x3 for K < 4096 and M ≥ 1024) 2,319 / 2,476 tok/s pf8k / pf32k — within noise. Default hg7 128x256x4;
  BESPOKE_PF_HG7=rule opts into the 128x128x3 choice, =0 restores hgemm4.

## L-165 · Decode miss split: Strata's --pcie-frac rule tried (rejected), CPU cap 3 ≈ cap 2
- Strata (src/core/expert_source.cpp): per layer, PCIe takes floor(M · pcie_frac) of the M misses (the last in routing
  order), the CPU all the rest, uncapped. Added as BESPOKE_PCIE_FRAC (opt-in; the CPU takes M − floor(M · f) up to the
  cap, fewest rows first).
- Served A/B ×3 (seed 11, dec8k + dec32k mean, ms/token; CPU tier with L-163): cap 2 12.22 / 12.19 / 12.19; cap 3
  12.65 / 12.10 / 12.09; pcie_frac 0.35 + cap 8 17.0 / 16.8 / 15.2 (CPU 4.77 experts / post, ~490 µs; hits per layer
  17.3 → 16.0 as CPU-served experts are not admitted to the cache). Default stays cap 2.
- Open: our rounds verify more rows (1.9 drafts / round vs Strata ~1.5), which drives the misses; compare draft-stop rules.

## L-166 · Strata's adaptive expert tier (BESPOKE_ADAPT, opt-in): works, neutral alone
- Strata (src/program/generate.cpp adapt(); parity config --adapt-every 1 --adapt-swaps 160 --adapt-decay 0.97,
  --adapt-min-gain 1.5): decayed usage of every routed expert, per layer the hottest non-resident (count >= 2) against
  the coldest residents while cand >= victim + 1.5, all layers sorted by gain, <= 160 swaps; the victim leaves the
  table at once (the CPU serves it), the newcomer's H2D copy runs on its own stream and becomes resident when landed.
- Ours (ExpertCache::adapt_round / settle): the same on our decayed scores (0.98 / round, counted once per round per
  expert), BESPOKE_ADAPT_SWAPS / _MIN / _GAIN (160 / 2.0 / 1.5); the copies wait on an event of the main stream (queued
  work may still read the victim's slot); every slot-moving path (borrow / refill / pin / release / shrink) settles first.
  Our previous policy only admitted experts staged over PCIe (BESPOKE_ADMIT_STAGED, L-092): CPU-served misses never
  entered the cache.
- A/B ×2 (seed 11, dec8k + dec32k mean ms/token): base 12.60 / 12.12; adapt cap 2 12.59 / 12.20; adapt cap 3 12.84 /
  12.39; adapt + pcie_frac 0.35 (cap 8) 13.39 / 13.85 (was 17.0 / 16.8 without adapt: hits hold at ~17.3 per layer,
  PCIe 0.44 per layer — below Strata's 0.70 — but the CPU gets 4.0 experts / layer vs Strata's 2.27, as our misses
  stay at ~3.8 per layer vs ~3.0). ~7k swaps per session at cap 2.

## L-167 · Strata's draft rule (BESPOKE_SPEC_STRATA, opt-in): ported; our drafter is the difference
- Strata (src/core/mtp.cpp MtpDrafter::draft): --spec N is the verify WINDOW (N rows, N - 1 drafts); the first draft is
  always proposed; draft j is drafted and proposed while draft j - 1 had p >= --spec-min-p; p = the draft layer's
  full-softmax probability of its argmax; drafts are argmax (coupled sampling off), verified by exact match against the
  target's seeded sample. Ours had 4 drafts (5 rows), cut the first draft too, and gated each draft on its own p; the
  sampled path's p was a softmax over the top-32 logits only (overstated). Strata mode: K = 3, its rule, argmax drafts
  with the full-softmax p (the greedy draft graph) as point-mass proposals — accepted with p(d), the same law as an
  exact match of a sample.
- Strata's own dec8k: 512 tokens in 233 rounds, 1.58 drafts / round, 76 % accepted, 23.0 ms / round (its log: 343-369
  drafts per 512 tokens; suffix windows negligible). Ours with its rule: 2.2-2.3 drafts / round at 57-63 % — our draft
  layer is more confident than Strata's for the same rule.
- A/B ×2 (top-32 p, then full-softmax p; mean ms/token): base 12.32 / 12.90, 11.99 / 12.30; Strata rule 12.63 / 12.12,
  13.29 / 12.41; + adapt 12.42 / 12.16, 13.51 / 12.13 — no gain yet. Next: what Strata's MTP (Strata-data/mtp/rt) does
  differently (WORKPLAN A1).
- Bug seen (WORKPLAN A4): CUDA OOM on the turn512 prefill after a decode whenever the CPU cap > 2.

## L-168 · CPU tier: kernel at the gather limit, pipelined pass; what a faster CPU tier is worth (fake-latency sweep)

- **Date:** 2026-11-17. Kernel work and hardware ceilings: `crates/cpu/LOG.md` L-002 (`tools/parity/cpu`).
- **Served post (BESPOKE_CPU_STATS):** 177.3 µs per post at 1.75 experts (101 µs each, commit 5f23ab3) → 155.7-157.4 at
  1.75 (89 µs each, ab5a6e6). In a post (kern4, PHASES): ~13 µs assembly outside `forward`, 2.5 µs x quantization,
  then the pool; workers busy 139 of ~152 µs in the pool.
- **What the CPU post time is worth (abl kern2, BESPOKE_CPU_FAKE=1 + BESPOKE_CPU_FAKE_US: the post answers after N µs
  per expert without computing; identical text across fake arms, so ms per round compares):**

  | fake µs/expert | dec8k s11 | dec8k s22 | dec32k s11 | dec32k s22 (ms / round) |
  |---|---|---|---|---|
  | 0 | 23.8 | 25.6 | 26.5 | 27.2 |
  | 50 | 23.8 | 25.6 | 26.5 | 27.2 |
  | 100 | 24.9 | 26.6 | 27.2 | 28.2 |

  Up to ~50 µs per expert (~90 µs per post) the CPU tier is fully hidden behind the GPU's own work in the layer; past it
  ~0.02 ms per round per µs per expert. At today's 89 µs per expert the tier costs ~0.8-1 ms per round (~4 %) over an
  instant one: the cap on every remaining CPU-tier trick (6th core via the host thread, SMT, one-gather decode —
  together ≲ 0.5 ms per round).
- **Served decode A/B old vs new kernel (kern1, ×3 seeds):** dec8k 11.42 vs 11.46, dec32k 11.84 vs 11.83 ms/token
  means — within seed noise (±0.5), as the sweep predicts for −12 µs per expert.
- **Read:** the CPU tier is no longer where the decode gap to Strata is (it was 3.1 ms of GPU wait per round on
  2026-11-16 by node trace; the sweep bounds the remaining CPU-attributable cost at ~1 ms). Next: the GPU side of the
  non-staged layers (~40 µs per layer, route + uplan + post vs Strata's route + doorbell) and the staged layers.
- **Verdict:** ADOPTED (cpu L-002).

## L-169 · Doorbell CPU post (BESPOKE_CPU_EARLY) — ADOPTED (default on)
- **Strata's design (verify.cpp doorbell_publish):** right after routing, `gq_cpu_doorbell` publishes the layer's raw
  routing and x; the CPU worker plans its own jobs (the first cpu_cap misses in leader order, gq_uplan2's rule) and writes
  the job table; `gq_cpu_gather` waits for the answer before reading it. Each routing word carries a miss bit read from
  the device residency table the GPU's planner uses in the same graph — the first version read the host table, which a
  deferred cache update can change mid-step.
- **Correctness:** BESPOKE_CPU_EARLY_CHECK=1 (gather compares the worker's plan with gq_uplan2's CPU set): 0 mismatches in
  30,720 layer posts. Output text is timing-dependent with or without it (which experts are GPU- vs CPU-computed varies
  with timing; base itself differed between runs of one seed).
- **Speed (served ×3, same-text seeds, ms per round):** dec8k 25.2 / 25.2, 27.4 / 27.1; dec32k 27.6 / 27.8, 29.0 / 28.6 —
  −0.13 ms per round (predicted −0.15 from the fake-latency slope, L-168), within noise. Stamps: route + plan + post
  2.22 → 1.86 ms per window at T5.

## L-170 · Stage copy beside the resident experts: contention proven, overlap kept (BESPOKE_GQ_STAGE_AT, opt-in)
- Stamps (L-168 instrumentation): resident-expert stage per distinct hit expert, unstaged / staged layers (same hit
  experts per layer): T3 3.91 / 5.64 µs, T5 4.39 / 6.65 µs (+44-55 %); shared expert 39.8 / 51.0 µs at T5.
- Causal test, BESPOKE_GQ_STAGE_AT=1 (copy after the resident experts) / 2 (after the shared expert, Strata's order):
  staged layers' cost per hit expert falls to the unstaged level (T5 4.30 / 4.24 vs 4.32), the shared expert too in mode 2
  — but the MoE per window rises (T5 17.34 → 19.51 / 20.58 ms; window medians ~37.0 → 39.2 / 40.1 ms): the exposed copy
  (waitB 0.43 → 3.8-5.4 ms) costs more than the contention. Verdict: overlap (mode 0) kept; modes 1 / 2 REJECTED.

## L-171 · Chunked small-bucket expert kernels for wide windows (BESPOKE_GQ_CHUNK) — opt-in, no measurable gain served
- The 8-row bucket (T5) costs registers / occupancy, not arithmetic (the loops stop at the expert's rows). `_c` kernels walk
  an expert's rows c at a time (separate copies: the loop in the originals spilled 396 B / 72 B).
- Isolated (32 experts, T5, `BESPOKE_GQ_BENCH_R`): chunk 2 −10..−12 % at 1-2 rows, +17..+39 % at 3-5; chunk 4 −2..−11 % at
  1-3 rows, +16..+23 % at 5. Served stamps: hit stage per expert at T5 4.33 → 4.07 µs (chunk 4), T3 / T4 worse with chunk 2.
- Served A/B ×3 (chunk 4, same-text seeds): ms per round +0.8 / −0.1 / −0.2 (dec8k), +0.9 / −1.3 (dec32k): within noise.
  Kept opt-in; the bucket's cost is real per kernel but ~0.15 ms per window.

## L-172 · Strata's decode MoE pipeline ported as a unit (BESPOKE_MOE_PIPE=strata, opt-in; WORKPLAN A-S1..A-S3)
- Split (`pcie_num`, BESPOKE_PCIE_FRAC default 0.35 → 90): misses in routing order, the last (nmiss · 90) >> 8 to PCIe,
  the rest to the CPU, no cap — in the GPU planners (`gq_uplan*` take `pcie_num`) and the doorbell CPU planner alike
  (in-graph check: 0 plan mismatches).
- Order: route → plan → doorbell → shared expert forked late (BESPOKE_MOE_SERIAL=1: in line, Strata's profile mode) →
  VRAM hits → `gq_fetch_full` (Strata's fetch_blobs shape: whole grid, uint4, expert after expert) → PCIe experts →
  CPU rows → join → combine. Stamps (BESPOKE_LAYER_TS) at Strata's STRATA_VERIFY_PROFILE boundaries; fixed-width
  windows on both sides (BESPOKE_SPEC_T_CYCLE / STRATA_SPEC_T_CYCLE) for per-T comparisons.
- First verdict (cache unchanged): slower per T than our default — the pipeline was not the cause: our cache admitted only
  staged experts, so the port ran 5.2 CPU / 2.0 PCIe experts per layer-window against Strata's 2.5 / 0.8 (L-173).

## L-173 · Strata's decode cache policy (BESPOKE_CACHE_POLICY=strata + BESPOKE_CACHE_STRP, opt-in; A-S4)
Ported from generate.cpp `adapt` / expert_source.cpp's usage count, both of its loops (serve, generate):
- Slots filled in the rank order of Strata's profile (STRP v1); the MTP layer pinned (Strata keeps its drafter's experts
  resident outside the cache); no admissions in decode.
- `usage` +1 per routed entry (every row of a verify, rejected ones too, every layer: Strata's doorbell publishes the ids
  of fully resident layers as well); after each round the swap rule (non-resident usage ≥ 2.0 vs residents ascending,
  gain ≥ 1.5, largest first, ≤ 160) then usage × 0.97 (BESPOKE_ADAPT_DECAY). Victims leave the table at once.
- Copies land only at a window's start (Strata's apply_pending); a round still in flight skips the next adapt round
  (no decay). Polling also at the draft start made rounds more frequent: 49 swaps / round, misses +65 %.
- Strata on sm_86 runs STRATA_ADAPT_NOWAIT=1 (its nv_defaults table): windows never wait for the copies. Ours as
  well (BESPOKE_ADAPT_WAIT=1 waits). The residency table goes up at the window's launch, not after the update (an upload
  behind ~85 MB of swap copies on the copy engine held the draft up 4-5 ms).
- A prompt's borrowed / elastic slots get their experts back afterwards (Strata's lent-slot refill).
- Equal capacity (Strata `--expert-cache 5555` = 7,252 slots, ours 7,258): misses per layer-round CPU 2.24 / PCIe 0.68
  (ours, all windows) vs 2.46 / 0.77 (Strata); swaps ~23 vs ~28.5 per round.

## L-174 · Sized slots (Strata's open_sized; BESPOKE_CACHE_SIZED, on with the Strata policy; A-S5)
- Our GGUF's experts are 1.44 / 1.88 / 2.075 MiB by layer; uniform 2.08 MiB slots wasted ~7 %. The base chunks are carved
  per layer in fill order (MTP layer, then the profile's rank); free slots are taken by layer; a prompt borrows whole
  chunks (from the last, never one holding pinned experts) carved uniform meanwhile, re-carved after it.
- 7,770 → 8,377 slots in the same 15.7 GiB (7,865 main-layer experts + 512 MTP; Strata 8,048 + its MTP apart).
- Fixed-width windows, medians (ms) T1..T5: 21.46 / 24.95 / 29.77 / 38.01 / 44.18 → 18.02 / 22.77 / 27.65 / 32.46 /
  40.70 (Strata 15.95 / 19.61 / 22.88 / 26.76 / 30.29). The CPU wait at T5 9.55 → 2.09 ms.

**Served A/B ×2 (abl.sh, prof_points):** dec8k ms / round base 24.9 / 25.8, full port 25.1 / 26.9 (serial 27.1 / 26.9);
dec32k 27.7 / 27.9 vs 28.3 / 28.1. The port is at our default's speed, not past it; kept opt-in.

**Ground truth found on the way:**
- The CPU pool in the engine ran 126 µs per expert against 74 µs in its bench (= Strata's 77 in its engine): DRAM
  contention with the GPU's PCIe fetch of host memory (BESPOKE_PCIE_FRAC=0: 76 µs per expert, and every window 10-13 %
  faster on that run). Fewer misses (sized slots) shrank it.
- Strata's sm_86 table (src/core/nv_defaults.cpp) switches on ADAPT_NOWAIT, ADAPT_LAG=2, CPU_IQ_ALL_EXACT1, SIDE_MIXER=2,
  ATTN_DAILY, GR_UP75, GU_SWIGLU, QSA_ROWS, B6_MMVQ_ROWS on our card. The CPU kernel comparison (crates/cpu L-002) ran
  Strata without EXACT1: with it Strata's 1-row gate/up is 202 µs (not 236); ours 284 vs 277 µs per 1-row expert
  (+2.5 %), 335 vs 355 (2 rows), 410 vs 428 (3 rows) — still at parity.
- Remaining per-stage gaps at T5 (ours vs Strata profiled): fetch 9.86 vs 7.22, VRAM hits 5.59 vs 4.60, shared 1.88 vs
  1.40, PCIe grp 1.19 vs 0.60; outside the MoE ~18 vs ~12 ms per T5 window.

## L-175 · In-run A/B (BESPOKE_AB) and non-MoE stamps (BESPOKE_MIX_TS); four Strata-side checks, none adopted
VENE drifts 5-10 % within hours (Strata's own fixed-width bench: 33.12 vs 30.59 ms at T5 an hour apart) and served A/Bs
over separate runs carry ±1 ms per round, so 1-5 % effects were unresolvable.
- BESPOKE_AB=P: the server flips an arm (bespoke_cpu::AB_ARM) every P verify windows and reports window medians per arm
  and width; the engine mirrors the arm into mapped memory (GgCpu::ab_dev) for kernels inside captured graphs.
  tools/depth_points.py DEC_N=N decodes N tokens (default 512).
- BESPOKE_MIX_TS=N: in-graph stamps through the whole verify layer stack at Strata's STRATA_VERIFY_PROFILE boundaries
  outside the MoE (GDN / QSA mixer parts, hc0 / hc1, head). T5, back to back with Strata's profile: GDN mixer 4.80 vs
  4.66 ms, QSA mixer 3.23 vs 2.84, hyper-connections 3.90 vs 5.02, head (+ our PLE) 1.49 vs 1.16 — non-MoE level
  (13.4 vs 13.7); MoE 26.8 vs 20.2 (that run's CPU wait 10.9 ms; others 2.1).
- Greedy, 2,048 tokens, back to back: Strata 9.08 / 9.50 ms/token, our port 10.94, our default 10.88 (15-20 % behind).
- A/Bs in-run (served traffic unless noted; mean window, T5):
  - 6th CPU pool participant on core 0 (Strata's 5 workers + host): fixed widths −6..−12 %, served 2,048 tokens
    30.60 → 30.49 ms (T5 −4.5 %, T4 +10.9 %): neutral. Not adopted.
  - Strata's one-thread CPU wait (gq_cpu_wait, BESPOKE_CPU_WAIT1; ours polled from 8 blocks): 35.10 → 35.40, T1 −5.9 %,
    T5 0.0: neutral. Opt-in.
  - PCIe share 0 (all misses on the CPU, adamant's split): dec8k +7.3 % (T5 +5.8 %), dec32k +1.7 %: worse. Share 0.6:
    dec8k −3.6 %, dec32k +3.1 %: neutral. Strata's 0.35 kept (BESPOKE_PCIE_FRAC_B for these A/Bs).
- Strata's own overlaps on this card (its bench, back to back): STRATA_SIDE_MIXER=0 +3.6-5 %, STRATA_SH_STREAM=0 ~+2 %.
- nsys node traces inflate small kernels by a few µs each: per-kernel sums made our QSA path look 2× Strata's; the
  in-graph stamps show it level. Use stamps for small-kernel stages.

## L-176 · Chunked 4-row expert kernels default (Strata's GRP_NC); route_warp (Strata's router layout), bit-identical
- Verify graphs are now captured per in-run A/B arm (key (T, dense + 2·arm)), so capture-time choices are A/B-able:
  BESPOKE_AB_FEATURE=chunk4 / routewarp.
- BESPOKE_GQ_CHUNK default 4 (was off, L-171): windows wider than 4 rows walk each expert's rows 4 at a time, as
  Strata's native_gu_swiglu (GRP_NC = 4, a runtime 1/2/3/4-entry branch). In-run A/B, served, 1,536 tokens: T5 −2.5 %
  (dec8k, n ≈ 93 per arm) and −5.8 % (dec32k). T1-T4 (unaffected) moved ±6-13 % between arms: the noise floor of
  medians over 30-60 windows.
- route_warp: the router top-k one warp per row (Strata's route_multi: 16 logits per lane, no shared memory), 8 rows per
  block; same softmax sum order as route_topk2 (per-warp trees added in warp order) and the same picks / weights:
  BESPOKE_ROUTE_CHECK=1 (no graphs) 0 differing ids / weights in 10,240 layer calls. Default (BESPOKE_ROUTE=1 / 2: the
  old kernels). 7.9 → ~4.6 µs per layer call at 3 rows (Strata's).
- Greedy 2,048 tokens back to back after both: Strata 9.11 / 9.63 ms/token (dec8k / dec32k), the port 11.17 / 12.05.
- Open lead: at 32k our greedy acceptance 0.73-0.76 vs Strata 0.82; a decode after a cached prefix ran 2.33-2.39
  tokens / round vs 2.60-2.61 cold (two pairs; texts differ after ~280 chars, so not yet a matched comparison).
  tools/depth_points.py: SKIP_PF=1 (cold decD), each decD's text saved as decD.txt.

## L-177 · Strata's drafter attention: dense over a 32,768-cell window (BESPOKE_MTP_DENSE, default 32768; 0 = sparse)
- Strata's MtpDrafter (core/mtp.hpp) attends DENSE over every cell the draft layer has seen (window 32768); ours ran
  the main layers' indexer selection (~2k cells past the budget). Now the MTP layer's attention takes the window's
  cells as an explicit selection (seq_sel from the device-side position; capturable), resolved like any selection.
- In-run A/B (sampled, 2,048 tokens; the arm now switches at the top of a round so drafts and verify share it; MTP
  graphs per arm; per-arm acceptance in the report): dec8k accept 0.730 → 0.792, 2.12 → 1.98 drafts / window,
  11.75 → 11.33 ms/token (−3.6 %); dec32k accept 0.723 → 0.747, 12.18 → 12.12 ms/token (−0.4 %; the window then
  pages KV from RAM: 948 MB, 10.9k evictions per 2,048 tokens).
- Greedy decoding has no decode-timing report (only the sampled path keeps DecTiming): A/Bs run sampled.

## L-178 · In-run A/Bs: shared-expert fork kept; QSA indexer branch, Strata's draft rule, full draft head — not adopted
- Shared-expert fork (Strata's sh_stream; the port's default) vs serial: T5 −3.2 % (8k) / −3.3 % (32k), mean window
  −0.9 % / −0.7 %: the fork works.
- Strata's side mixer for the QSA layers (BESPOKE_QSA_BRANCH=1 / feature qsabranch): the indexer (its projection, each
  row's index key / query, block scores, top-k) on a graph branch beside q / k / v and the K / V append, joined before
  the pages resolve (attention_rows_core split: qsa_index_select). T5 +3.6 % / −1.2 %, T1 −2.0 % / −2.7 %: neutral —
  our q / k / v / index projections already run as one launch. Opt-in.
- Strata's draft rule (feature specstrata; L-167): 2.71 drafts / window at 0.606 accepted vs ours 1.95 at 0.697;
  +2.0 % (8k) / +11.3 % (32k) ms/token. Our drafter is overconfident: under Strata's rule it passes the 0.70 gate far
  more often than Strata's (1.6-2.0 drafts at 0.76-0.84).
- Draft head: the full lm_head instead of the int4 subset head (feature fullhead): accept 0.762 → 0.812 (8k) but
  0.757 → 0.733 (32k), ms/token −1.9 % / +4.4 %. Per-arm acceptance moves ±0.05 on text alone at ~400 windows per arm:
  drafter A/Bs need ≥ 4,096 tokens per point.
- Depth: per T, 32k windows cost what 8k ones do (fixed-width stamps, T5 MoE 21.9 vs 22.6 ms; QSA attention +0.4 ms);
  dec32k's higher cost per window is its wider-window mix. Stamped vs Strata's profile: T2 20.54 vs 20.17, T5 35.61 vs
  33.88 ms.
- Sampled served (same harness as the fork comparison): dec8k 11.6-11.9, dec32k 12.2-12.6 ms/token (Strata 10.48 /
  10.53).

## L-179 · Strata's exact MTP drafter loaded (tools/strata_mtp_gguf.py + BESPOKE_GGUF_MTP_EXPERTS=1): same acceptance
- tools/strata_mtp_gguf.py writes Strata's drafter (Strata-data/mtp: mtp-q2_0.gguf from the BF16 checkpoint, rt/dense.bin)
  in unsloth's MTP GGUF layout: the large projections as the Q8_0 bytes Strata's runtime runs (q / k / v / o, shared
  expert, fc_embedding | fc_hidden as nextn.eh_proj), the 512 experts as its Q2_0 blocks (same block format and decode
  as ours), HC / router / norms exact from its BF16. Every tensor checked against unsloth's (projections corr 1.00000,
  norms exact as 1 + w, router exact, HC 0.99997, experts 0.91 = 2 bits vs 8).
- BESPOKE_GGUF_MTP=<file> BESPOKE_GGUF_MTP_EXPERTS=1: the MTP layer's routed and shared experts from that GGUF (store
  layer 48 a GGUF layer, the gq kernels), not the EXL3 checkpoint's. Its experts are smaller: 7,865 → 7,967 main slots.
- Deterministic (gpu-spec-eval greedy, deep32k case, 1,024 tokens, identical text per prompt): accept EXL3 0.74 vs
  Strata's 0.75 (8k prompt), 0.71 vs 0.69 (30k); speculative 84.0 vs 83.8 / 76.7 vs 75.1 t/s. Draft head int4 vs int8
  (same 106k subset, Strata's head is Q6_K): 0.75 / 0.74 (8k), 0.69 / 0.70 (30k). The drafter's weights and head are not
  the difference; opt-in.
- Depth: both drafters lose ~0.04 acceptance from an 8k to a 30k prompt on this text; fp16 KV gave 0.74 vs 0.71 at 30k
  (its own target text). Strata's drafter K/V is INT8 too (mtp.cpp: plain INT8 under --kv int8).

## L-180 · Where the decode gap is: measured on both engines (graph traces, an instrumented Strata build)
Tools: tools/parity/gtgraphs.py / gtround.py / gtgaps.py (nsys --cuda-graph-trace=graph: per-window GPU verify / draft /
copies / GPU idle), an instrumented private Strata build (tools/parity/strata-instr.patch on its expert_source.cpp:
[instr pool] per-width CPU-tier stats, STRATA_INSTR_ROUTES routing + residency dump), ours BESPOKE_CPU_STATS per width,
BESPOKE_INSTR_ROUTES / BESPOKE_ROUTE_DUMP / BESPOKE_RESID_CHECK, tools/parity/cachesim*.py / hitbyt.py.
- Verify graph GPU time per width (greedy, same prompt, fixed widths): Strata 13.98 / 17.48 / 20.79 / 25.13 / 30.13 ms,
  ours 14.67 / 19.62 / 23.49 / 28.50 / 33.42 (+5 / +12 / +13 / +13 / +11 %).
- Host: the sampled path idles the GPU 0.6-1.3 ms per round (Strata 0.5); the GREEDY path 1.6-3.9 ms (all rows' full
  logits copied to the host and picked there: 4.85 MB + ~2.7 ms per T5 round).
- CPU tier at fixed widths (sampled): Strata T5 2.89 CPU experts / layer, 270 µs; ours 5.41, 645 µs (93 vs 119 µs per
  expert). The expert COUNT difference is text: replaying Strata's exact adapt rule reproduces each engine's real hit
  rate on its own routing; prompt routing is equally cacheable (profile coverage 0.428 / 0.428, best static set
  0.858 / 0.857; per-token routing agreement 99.9 % at layer 0, ~88 % at layers 39-43 — numerical drift); Strata's
  sampled runs fell into repetition loops (more cacheable). Greedy (same text to char 511), VRAM share of routed entries
  T2 / T3 / T4: Strata 0.908 / 0.894 / 0.878, ours 0.907 / 0.901 / 0.898 — the cache is at parity.
- Ours runs 5-row windows (4 drafts) where Strata's served config caps at 4 rows (--spec 4): our T5 windows carry 5.3
  misses / layer. In-run A/B 3 drafts vs 4: −0.4 % (8k) / −1.6 % (32k) ms/token.
- Remaining: per-window GPU verify time +11-13 % at T ≥ 2, the CPU tier +28 % per expert in the engine, the greedy host
  path. Served sampled comparisons need equal text (several seeds, or greedy) — single runs mostly measure the text.

## L-181 · Greedy picks on the device; 3 drafts by default; the remaining gap is per-row, spread over many stages
- Greedy requests (no grammar / bias / penalty) take each verify row's token from the device's sorted candidates
  (verify_cands, candidate 0: descending, ties by the lower id = the host argmax's rule) instead of copying every row's
  full logits to the host (4.85 MB and ~2.7 ms of idle GPU per 5-row round in the graph traces). BESPOKE_GREEDY_DEV=0: the
  host path. (Served greedy text is not run-to-run deterministic here — CPU / GPU expert rounding by timing — so the two
  paths' texts diverge after a few hundred tokens either way.)
- Draft cap 3 (Strata's --spec 4 window) by default (L-180 A/B −0.4 / −1.6 %); BESPOKE_AB_FEATURE=k4 for the old 4.
- CPU tier, greedy (equal text): µs per CPU expert 96-102 (5 participants), 94-98 (6) vs Strata 89-94; per-width CPU
  experts equal. Strata's two-phase pool split in-run A/B: neutral. A PCIe read load (tools: pcieload.cu, 20 GB/s)
  reproduces the engine's CPU slowdown in the bench (73.9 → 97.6 µs / expert, 5 threads); Strata's single-core kernels
  lose 5-14 % under it, ours ~20 %.
- STRATA_VERIFY_PROFILE on our card only drops Strata's shared-expert stream (side mixer stays); its cost is its ~30
  stamps / layer. Per-row slopes (T2 → T5, stamps cancel): ours +0.4 ms / row (~9 %): MoE +0.24, QSA attention core +0.11,
  hc1 +0.055, QSA projections +0.04, PLE ~0.1 (Strata has no separate stage), GDN projections −0.09; T1 intercept +0.7 ms.

## L-182 · The decode gap is the CPU tier's critical path: 6-participant pool, non-spinning host, fused MoE head
- **Measurement fixes first.** The workspace's default-members leave out the CUDA crate: every plain `cargo build
  --release` of the afternoon left a stale engine, so that afternoon's in-run A/Bs (CPU instant, no staging, the spin
  control) measured nothing. Built with `-p vene-flashnext-cuda`, the harness is proven by a positive control
  (`BESPOKE_AB_FEATURE=spinctl`, `BESPOKE_SPINCTL_NS`: a GPU spin per MoE layer in arm 1). New A/B features: `cpufake`
  (CPU tier answers instantly), `nostage` (timing only; crashes the sampler on stale bytes), `stage0`, `dma`
  (`BESPOKE_STAGE_DMA_AB`), `rpsplit`, `ixrow`, `BESPOKE_CPU_PIPE_GU_B` / `_DN_B`, `BESPOKE_CPU_PFB_B`.
- **The CPU tier is the critical path.** In-run, CPU answering instantly: window −6.9 / −5.7 / −4.2 / −21.3 % at
  T1..T4, 12.82 → 11.30 ms/token. A 200 µs spin per layer shows +5.9 ms at T2 but +0.35 ms at T4: the main stream idles
  ~190 µs per layer at T4 waiting for the CPU.
- **Same text (greedy, Strata's instrumented build), CPU experts / pool µs per layer:**

  | width | Strata | ours (5 threads) |
  |---|---|---|
  | T1 | 1.00 / 84.4 | 0.96 / 90.3 |
  | T2 | 1.54 / 131.1 | 1.42 / 138.3 |
  | T3 | 2.51 / 224.8 | 2.34 / 230.7 |
  | T4 | 3.15 / 277.4 | 3.26 / 318.3 |

  Equal miss counts, ours ~10 % slower per expert in the engine (bench: equal unloaded, ours faster under a PCIe load).
  BESPOKE_PCIE_FRAC=0: ours 77 µs per expert at every width (= the unloaded bench): the PCIe fetch's DRAM traffic costs
  our 5-thread pool ~27 %, Strata's ~16 %.
- **Cause: participants.** Strata's dispatch thread computes in its pool (6 busy threads); ours spun on core 0 in
  cuStreamSynchronize (CUDA's auto schedule = spin with one context). Bench, 5 → 6 threads: 74.6 → 66.6 µs per expert
  unloaded, 98.6 → 89.3 under a PCIe load (Strata's in-engine 88). New `BESPOKE_CUDA_SCHED=spin|yield|block` (primary
  context flags); config: 6 threads pinned 0,2,4,6,8,10, host on CPU 1, `block`. Greedy ×2 dec8k 11.20 → 10.64,
  dec32k 12.06 → 11.79 ms/token; CPU µs per post at T4 ~320 → ~250 (78 µs per expert, below Strata's 88).
  Stage stamps (sampled, fixed T): waitCPU at T4 4.69 → 1.21 ms per window.
- **Neutral (in-run):** Strata's two-phase CPU split (+4 % T4), larger CPU tasks, prefetch distance 4 / 8 KiB, PCIe
  share 0.5 / 0.65 (worse), copy beside the hits (`stage0`), copy-engine staging, GPU poll back-off 1 µs, batched
  `qsa_index2_r` (bit-identical, kept on: one launch instead of one per row).
- **Fused MoE head** (`gq_route_plan`): route_warp → last-row record → doorbell → gq_uplan2 → last-row record in one
  launch (one 256-thread block; the same bodies in the same order). dbench identical prefix 384/384; in-run vs the five
  separate nodes: window −0.8 / −3.4 / −4.1 / −5.1 % at T1..T4. On by default (`BESPOKE_ROUTE_PLAN=0`: off).
- Sub-stage stamps (`BESPOKE_MIX_TS`) of the head before fusion, µs per layer: router GEMV ~10, top-k + memcpy ~7.4,
  doorbell ~7.5, plan + memcpy ~9.7 (Strata: router + plan 12-16).
- Per-shape expert kernels are at parity (nsys on both benches: Strata's T2 80.6 + 47.2 µs vs ours 126 total; its
  bench's "106 µs" was a min-of-rounds artifact). Strata's runtime row-count branch in our kernels: slower (registers),
  reverted.
- Remaining vs Strata (sampled fixed-width windows): T1 19.2 vs 16.8, T2 20.9 vs 21.6, T3 26.2 vs 24.9, T4 31.0 vs 29.5
  ms (before the fused head).

## L-183 · Greedy decode: device picks under logit bias; window timing on the greedy path
- The greedy serve path never fed DecTiming; it does now (draft / verify / accept loop / accept), and
  BESPOKE_SPEC_T_CYCLE now forces window widths there too (`Backend::draft_exact`).
- The benches (and chat clients) send `logit_bias` −100 on the thinking tags; any bias disabled the greedy device picks,
  so every verify copied all rows' full logits (0.45 ms) and argmaxed 248k floats per row on the host (0.29 ms before
  the accept loop + 0.39 ms in it per round). Non-positive biases (< 32 of them) keep the device picks exact — tokens
  outside a row's top 32 cannot win — so the picks now apply the bias to the candidates (the sampled path's
  `cands_exact` rule). Host accept loop 0.69 → 0.003 ms per round; greedy served dec8k 11.0-11.5 → 10.08, dec32k
  ~12.1 → 11.12 ms/token (Strata same session 9.21-9.61 / 9.86).
- Ruled out on the way (host): token sends 6 µs per round; CUDA spin / yield / block: no difference in host costs;
  NVIDIA IRQ on CPU 7, TSC clocksource. GPU runs at its software power cap (throttle 0x4, ~275 W) on both engines:
  clocks 1.5-1.85 GHz between runs, hence ±10 % run-to-run — only interleaved or in-run comparisons count.
- Strata's draft rule (`specstrata`) in-run: worse (more drafts, lower acceptance): 8k 11.47 vs 11.62, 32k 12.02 vs
  12.61 ms/token. Stage stamps, greedy fixed T (stamped): T2 / T3 / T4 17.9 / 22.2 / 27.3 vs Strata 19.4 / 22.6 / 27.3 ms;
  MoE 15.2 vs 15.6, hc 3.7 vs 4.9, GDN projections +0.64, QSA attention core +0.32, PLE ~+0.5 at T4.
- (L-183, cont.) The greedy draft path now prefetches each coming verify row's n-gram rows while the GPU drafts (as the
  sampled path's draft_topk did): at 32k the verify's n-gram reads 0.78-0.85 → 0.08-0.17 ms, host launch 1.0 → 0.3 ms,
  the PLE stage's wait 0.80 → 0.55 ms per window. Strata's PLE flag (n-gram rows read after the launch) is now the
  default (bit-identical; in-run ~1 %; BESPOKE_PLE_FLAG=0 off). The deferred cache update runs while the GPU computes the
  next round's first draft instead of in accept (bit-identical; accept 0.37 → ~0.2 ms; BESPOKE_FLUSH_LATE=0 off).
- 32k fixed-width windows (greedy, stamped both): ours 21.2 / 23.1 / 29.5 / 34.6 vs Strata 17.3 / 22.0 / 25.4 / 29.9 ms
  before these; Strata's stamped GPU span 15.2 / 19.6 / 22.9 / 27.4 (outside it ~2.1-2.5 ms per window). Drafting at
  parity (Strata 2.30 ms per fixed-width round at 32k, the same 32,768-cell draft window).

## L-184 · Where it stands after L-182..L-183 (same-session comparisons)
- Graph-level traces (nsys --cuda-graph-trace=graph, greedy, same text), medians per round: ours T1..T4 16.74 / 20.88 /
  26.02 / 31.92 ms (verify graphs 13.87 / 17.50 / 21.53 / 27.28) vs Strata 17.50 / 21.61 / 26.62 / 31.29 (14.14 / 18.18 /
  21.15 / 27.65): parity per round under tracing; traced ms/token ours 11.04 vs Strata 11.28. Untraced Strata is ~2.5-2.9
  ms per round faster than traced, ours ~0: Strata gains something tracing suppresses (concurrency / overlap); open.
- Untraced fixed widths (greedy 8k): ours T2..T4 19.72 / 25.65 / 29.51 vs Strata 20.87 / 24.09 / 28.27 ms (the forced T1
  drafts once and drops it: 19.9 vs 15.7, an artifact of the cycle on our side; natural T1 verify 13.9 vs 14.1).
- Served greedy (same text, ×2): dec8k ours 10.43-10.70 vs Strata 9.14-9.41; dec32k 11.09-11.69 vs 9.74-10.06.
  Served sampled (seeds 11 / 22): dec8k 11.26 / 11.37 vs 10.37 / 10.56; dec32k 12.49-13.16 vs 10.87-11.03.
- Stamped stage comparisons (STRATA_VERIFY_PROFILE vs BESPOKE_MIX_TS) are biased: Strata's profile mode costs it
  ~2 ms per window (serial shared expert + ~30 stamps / layer), ours ~0.1 — use graph traces or untraced windows.
- Dense projections: our Q6_K mmvq already has Strata's B6 rows layout (2 rows / block, x once per block step).
  in_proj_ab (bf16 gemv_t) 0.26 ms per window vs Strata 0.08.
- 32k: KV streaming copies 765 MB from RAM per 1024 tokens with 207 evictions and overflow 619 (masked pages) — the
  32k prompt + generation exceeds the 32,768 resident cells. CPU tier per expert: 32k greedy 80 µs (Strata 80); 32k
  sampled 94 µs (Strata 81) — open.

## L-185 · Verify candidates in the graph; MTP KV pool sized for its window; two stream-overlap ports neutral
- P1a: the rows' top-32 candidates are computed at the end of the verify graph into mapped host memory
  (topk_rows_into; BESPOKE_CANDS_GRAPH=0: after the graph). Post-graph candidate step 0.21 → 0.01 ms per round, GPU
  wait unchanged, token-exact (dbench 384/384, served text equal).
- P2: the MTP draft layer streamed its KV through a pool of exactly its 32,768-cell dense window, so past 32k every
  draft resolved the whole pool (max 8,144 lookups), evicted and masked pages (overflow 619 per 1,024 tokens). Its pool
  is now the window + Strata's ring slack (4 · max_t + 64 cells) + 64 pages: overflow 0, evictions 207 → 119; dec32k
  sampled (seed 11) 12.49-13.16 → 11.59 / 11.66 ms/token (Strata 10.87-11.03); CPU tier 94 → 78 µs per expert (P3).
- P1c: Strata's side mixer for GDN (a/b gates and the z projection on side streams beside qkv) ported, token-exact,
  in-run neutral to slightly worse (8k mean window 30.1 vs 28.8 ms in-line) → opt-in BESPOKE_GDN_SIDE=1.
- P1d: the QSA indexer branch re-measured in-run with a proven harness: neutral (8k 27.35 vs 27.99, 32k 25.73 vs
  26.14 ms mean window; within noise) → stays opt-in.

## L-186 · n-gram table in 4 KiB Huffman pages (WORKPLAN P0a)
- Format (`crates/model/src/ngram_pages.rs`, packer `ngram_pages`): 19 rows per page-aligned 4,096-byte page — u16
  bit offsets, the rows' sign+mantissa bytes at fixed positions, their exponents in a 1,018-byte region coded with one
  per-table canonical Huffman code (package-merge, ≤ 12 bits, built from 1/32 of the table, seen symbols only). Pages
  that do not fit, or hold an exponent the code lacks, spill: a page bitmap (rank-indexed) + raw BF16 rows in a side file.
  A row read is exactly one aligned 4 KiB block.
- Pack (254 s, every page decoded against its source before writing): 16,842,187 pages, 4,191 spilled (0.025 %),
  **69.01 GB = 67.4 % of BF16** (pk12: ~78 GB). Code 2.594 bits per exponent (smoothing / clamp-limited codes:
  2.83-2.85 bits and 61-100 % spill — package-merge over seen symbols is what makes the pages fit).
- Engine: `NgSrc::Pages` (hot-set rows still served from pk12's in-memory hot set; other rows from the pages); chosen
  when `ngram-pg.bin` exists, `BESPOKE_NGRAM_FMT=pk12` falls back.
- Gates: file verify 2,004,192 rows (4,191 from spilled pages, the last row) bit-identical to BF16; pfab prefill
  outputs byte-identical (4 cases, KL 0.153252 both); dbench 384/384 identical, same rounds / accepts; fresh-prompt
  prefill (fng, interleaved ×2) 1,923-2,160 vs 1,879-2,170 tok/s — neutral; served abl dec8k / dec32k neutral.
- **Verdict:** ADOPTED (default when the files exist). pk12 stays on disk as the fallback and hot-set source until
  P0b's reader lands (the hot set is re-sourced then).

## L-187 · Strata-style direct n-gram reader on the page format (WORKPLAN P0b)
- `crates/model/src/ngram_reader.rs`: O_DIRECT aligned 4 KiB page reads on a pool of I/O threads pinned to
  `BESPOKE_NGRAM_IO_CPUS` (config: 3,5,7,9,11), queue depth `BESPOKE_NGRAM_IO_DEPTH` (256 since L-190); pages deduplicated
  against reads in flight; decode-time requests ahead of batch (prefill) requests, batch pages in file order;
  `prefetch` at the draft points caches the rows; a clock row cache (`BESPOKE_NGRAM_CACHE_MB`, 20) beside a 480 MiB
  hot set (500 MiB together, the standing rule); SSD keep-alive read after 200 ms idle while in use; an `[ngram io]`
  line per job. No page cache involved: the table is not resident in any form. `BESPOKE_NGRAM_IO=legacy`: buffered.
  Prefill's next-pass gather sends its distinct rows as one request.
- Gates: file verify through the reader 2,004,192 rows 0 differ; pfab byte-identical; dbench 384/384 identical.
- First cut woke every idle I/O thread per prefetch (notify_all; the threads sit on the CPU tier's sibling cores):
  decode +1 % per round cold. One wake per queued page fixed it.
- Cold served (table evicted before each run, seeds 11 / 22, ms per round legacy → direct): dec8k 24.0 → 23.3,
  25.9 → 25.9; dec32k 25.8 → 26.1, 26.8 → 27.0 (neutral within noise); pf8k 2,160 → 2,214 / 2,166 → 2,211 tok/s,
  pf32k 2,205 → 2,345 / 2,167 → 2,331 (+6-8 %). Fresh-prompt fng: +2-4 %. Decode fetch wait ~16 µs per round,
  row-cache hit rate in decode ~90 %; reads 300-470 µs each at depth 64 (depth 256: 1.2 ms each, no gain).
  I/O threads on the host CPU (1) instead: slower.
- With the page cache warm (rows of earlier runs resident) legacy's prefill is ~6 % faster — that residency is what
  the owner's rule excludes.
- **Verdict:** ADOPTED (default). Legacy kept as the A/B arm for one release.

## L-188 · Startup warm-up; a prompt's lent expert slots get their residents back; per-window decode dump
- BESPOKE_DEC_TIMING_DUMP=path: every window (rows, draft, verify, total ms, kept) per request. Found: the first decode
  of a process runs its first ~50 windows at 2× (first 25: 52-64 ms vs ~24 steady): graph captures, lazy kernel loads,
  first-use allocations. prof_points hides it behind a full 8k warm-up request; depth_points (the harness shared with
  Strata) warms up with 16 tokens, so its dec8k carried ~1 s of it (~4 ms / window).
- Warm-up (sdk/serve worker_loop, BESPOKE_WARMUP=N tokens, default 256, 0 = off): one synthetic sampled job (2,600-token
  prompt past the indexer's dense budget + 256 speculative tokens), then reset: 7.7 s at startup.
- Prefill borrows the ~370-430 lowest-score expert slots (plus elastic chunks) and gave them back empty. Now the residents
  before the prompt are re-admitted with their scores (Strata's lent-slot refill; BESPOKE_PF_HELD=0: off): 800-850 slots,
  ~70 ms of copies queued before the first decode window. Served (abl, seeds 11 / 22): dec32k s22 first 25 windows
  40.4 → 29.6 ms (s11 unchanged); dec32k ms/token 11.90 → 11.61, 12.24 → 11.49; pf8k −2-3 % (the copies). Expert
  residency only (CPU vs GPU rounding of the same experts, as any cache decision).
- Head-to-head after both (depth.sh, seeds 11 / 22, ms/token ours vs Strata): dec8k 12.28 vs 12.19, 10.89 vs 11.19;
  dec32k 13.68 vs 11.35, 11.69 vs 10.83 (VENE noise this hour: Strata's own dec8k 10.6 → 12.2 between runs).
- **Verdict:** both ADOPTED (default).

## L-189 · KV growth headroom; 32k decode traced on both engines; three re-tests (all neutral)
- The indexer-key buffers grew by doubling from `need`: a 32,574-token prompt sized them to 32,768, so its decode
  grew them again ~200 tokens in — every verify / draft graph re-captured and the elastic expert slots shrunk for the
  rest of the request (graph trace: the graph set switches at window 82; T4 29.1 → 30.4 ms after). Growth now adds
  BESPOKE_KV_HEADROOM positions (default 8,192; a few MB): one growth per request (16,384 → 40,760). Served dec32k s22
  27.0 → 26.4 ms / round (s11's headroom-0 arm was disturbed).
- Gate-style head-to-head (depth.sh, interleaved, seeds 11 / 22 × 2, ms/token ours vs Strata): dec8k 12.74 / 11.03 /
  10.91 / 10.93 vs 12.16 / 11.00 / 11.22 / 11.20 (mean 11.40 vs 11.40: parity); dec32k 13.27 / 11.67 / 11.39 / 11.44
  vs 11.88 / 10.94 / 10.16 / 10.57 (+9.6 %); pf32k 2,289-2,354 vs 2,706-2,748 tok/s (−15 %). Our runs are now
  deterministic across reps (same rounds); Strata's are not.
- tools/parity/graphround.py (graph-mode traces: per graph exec, GPU busy / idle, gaps) and graphkern.py (node-mode:
  per-kernel time inside graph launches of a span range). 32k, per draft GPU: ours ~1.1 ms vs Strata 0.73 (MTP experts
  staged ~190 µs, EXL3 projections ~280 vs ~140 µs, attention ~215 vs ~177); T4 verify kernels (union) 28.9 vs 27.6 ms,
  expert staging 9.1 vs 5.7 ms per window (we stage more misses over PCIe: 2 CPU per layer, the rest PCIe).
- Re-tests, served seeds 11 / 22: MTP experts pinned (L-066) — neutral / worse again; Strata's drafter
  (BESPOKE_GGUF_MTP + _EXPERTS, L-179) — dec8k −3 %, dec32k flat (noise); Strata's MoE split (BESPOKE_MOE_PIPE=strata,
  PCIe 0.35 and 0.25) — neutral / worse. None adopted.
- **Verdict:** headroom ADOPTED; the rest stays as it was.

## L-190 · Prefill: the first pass's n-gram gather; I/O depth 256; a larger fit reserve
- Node trace of pf32k (13.5 s): GPU idle 1.49 s, of it one 925 ms stall at the PLE layer (layer 2) of the first 16k
  pass waiting for its n-gram rows (later passes' rows are read while the previous pass computes: ~45 ms waits).
  BESPOKE_PF_TIME split: 106k distinct rows, 81k cold (not in the hot set): fetch + decode 702 ms, hot / convert 71.
- I/O depth for the direct reader, first-pass wait at pf32k: 64 → 818 ms, 128 → 568, 256 → 493 (reads 0.43 → 1.2 ms
  each, the drive's queue). Default now 256 (decode reads are prefetched; served decode unchanged at 256, L-187).
- A short first pass (BESPOKE_PF_FIRST, B6) — byte-identical, but fresh pf32k 14.0 → 14.7 s at 4,096 (the extra pass
  costs more than the stall it hides): off by default.
- OOMs at the 16k pass's input buffer (166 MB, prefill.rs dense path) now and then: the pass fit assumed 600 MB +
  80 KB per token against ~1.9 GB free, with the desktop's own VRAM use on VENE varying. Reserve now 800 MB
  (BESPOKE_PF_FIT_RESERVE_MIB): when short, ~100 more cache slots are borrowed (refilled after the prompt, L-188).

## L-191 · The hot set in the pages' coding; pk12 retired
- `ngram-pg-hot.bin` (crates/model/src/ngram_pages.rs `PgHot`, `ngram_pages --hot`): the same 2,140,000 ranked rows as
  pk12's `ngram-hot.bin`, each as 160 sign / mantissa bytes + its own Huffman exponent codes (raw bf16 for a row with an
  uncoded exponent: 2 rows); 455 MiB in memory vs 499 (pk12), every row checked against the pages. The `Pages` source
  serves hot rows from it; no pk12 file is read any more (BESPOKE_NG_HOT_MIB as before; with the direct reader the cache
  gets 20 MiB of the 45 left).
- Gates: pfab byte-identical (pk12 + its hot set vs pages + the new one), dbench 384/384 identical; after deleting the
  pk12 files: `--verify` 204,192 rows 0 differ, dbench 384/384.
- Deleted (owner, 2026-11-18): ngram-pk12.bin / -exc.bin / ngram-hot.bin, the Q8_0 table, barbara's duplicate bf16 table
  (chonker's copy checked equal first), the EXL3 5.05 bpw quant, and experiment outputs (HANDOFF §data).

## L-192 · SD0 re-baseline (Strata on its bf16 PLE table, direct reads); SD1 split neutral; SD2a neutral; SD2b adopted
- SD0: Strata's wrapper now reads `ple-bf16.gguf` from /mnt/barbara with `--ple-io direct` (its log: "PLE on, table
  320001536 rows of …/strata-ple/ple-bf16.gguf"; direct-read probe 25,984 rows/s). Gate h2h (depth.sh, seeds 11 / 22 × 2,
  means, ours vs Strata): pf8k 2,292 vs 1,972 tok/s (+16 %), pf32k 2,432 vs 2,658 (−8.5 %), dec8k 10.98 vs 10.47 ms/token
  (+4.8 %), dec32k 11.37 vs 10.61 (+7.2 %). Strata's prefill had been reading a page-cache-resident 4-bit table.
- SD1: Strata's CPU / PCIe split selectable per in-run arm (BESPOKE_PCIE_FRAC_B=0.35 / `ours`; pipe captured per arm).
  In-run window medians, Strata's split vs ours: s11 T4 −4.3 / −2.2 / −5.4 %, s22 −2.5 / +1.6 / +3.7 %; T1-T3 ±4 %:
  neutral → ours stays. The CPU gather already copies only the CPU rows, wait fused (= Strata). Striding phase-1
  launch (Strata's kPcieGroupRows, BESPOKE_PCIE_GROUP_ROWS=4) built but broke spec = plain on dbench (31/384; full grid
  384/384) — default 0, cause open.
- SD2a: draft top-32 published to mapped memory + spin-wait (BESPOKE_DRAFT_SPIN=1): served, same text both arms: draft
  −0.16 ms, accept +0.27 ms, ms / round equal — the round is GPU-bound. Default off.
- SD2b: propose the last computed draft on the sampled path (residual sampling unchanged: exact). In-run A/B per request,
  ms/token arm1 vs arm0: −1.8, −7.5, −5.3, −0.6, −2.5, −1.0 % (mean −3.1 %); tokens / window ~2.2 → ~2.5. ADOPTED
  (BESPOKE_SPEC_PLAST=0: off). L-167's Strata-rule test had used argmax drafts with point-mass q (also faithful); the
  rule pays off with our top-32 drafts.
- SD8: qsa_score_g selectable per arm (BESPOKE_AB_FEATURE=qsag) for its gate.

## L-193 · Gate after SD2b; SD2c / SD8 neutral; SD3 prefill decomposition (bf16 PLE on both engines)
- Gate h2h (depth.sh, seeds 11 / 22 × 2, means, ours vs Strata): dec8k 11.08 vs 10.52 ms/token (+5.4 %), dec32k 10.67 vs
  10.46 (+2.0 %; was +7.2 % at SD0), pf8k 2,292 vs 1,958 tok/s (+17 %), pf32k 2,412 vs 2,648 (−8.9 %). Seed 11 at or
  ahead of Strata at both depths; seed 22 dec8k behind (Strata 2.26-2.42 tokens / round on its text).
- SD2c (Strata's drafter: q8_0 projections + Q2_0 experts, served): ms / round 26.2 / 27.2 / 27.5 / 28.6 vs 26.9 / 27.1 /
  27.1 / 28.0, draft −0.1 ms — neutral, opt-in. SD8 (qsa_score_g in-run): T4 medians −1.4 % mean, ±5 % noise — opt-in.
- pf32k node traces, both engines (Strata on its bf16 table, direct): Strata 13.18 s (kernels 10.49, idle 2.69 — its
  n-gram reads now come from the drive), ours 14.0 s (kernels 11.71, idle 2.29). Kernel gap +1.22 s: dense +0.58
  (GEMMs themselves 2.35 vs 2.25 s at ~3.0 G MAC / token — the rest is conversions f32→f16 176 ms, f32→bf16 110,
  gg_perm 74, w5_to_f16 95), HC +0.46 (hc_norm16 637 + hc_upmix2r 644 + dense_gemm3h 620 vs gr_write_norm_rs 681 +
  gr_mix_r 375 + bf16 GEMMs ~360), GDN +0.10 (gdn_norm_rows), router +0.1; experts, attention at parity; our MoE
  gather + combine 0.24 s cheaper than Strata's copy16_group + moe_combine4.
- The mixer half runs in 1,024-row micro-batches (BESPOKE_UBATCH): GDN in_proj_ab as 8-block hg7bf launches (274 ms),
  out_proj as 80-block hg7 (413 ms). BESPOKE_UBATCH=2048: fresh pf8k / pf32k 2,043 / 2,348 vs 2,184 / 2,415 tok/s
  (slower), 4096: out of memory. bf16 → split-K for N < 128 (BESPOKE_PF_BF_HG_MIN_N=128): pf32k 14.15 / 14.26 vs 13.91
  / 14.02 s — slower; default off. BESPOKE_PF_BF_HG=0 (all bf16 split-K): mixed, KL 0.1543.
- Next (SD3a / SD6): the conversions (producers writing f16 / bf16, as Strata's gr_mix_r does) and the HC projections.

## L-194 · SD4: the VRAM KV pages hold the q8 records (default); SD3a producer-written f16 / bf16 copies; SD2d neutral
- SD4 (Strata's int8 KV window): a streamed layer's page pool stores the cells' q8 records (528 B per cell instead of
  1,024 B of fp16 x'); attn_partial_gqa3(_r) rebuild x' = fp16(code · scale) on load (kvr8 / kvr1, exactly kvq_deq), so
  outputs are bit-identical; attn_prep writes the record into the slot; the miss copy is a raw 16-byte copy (kv_copy_q8
  under g_kvv8); prefill publishes records (kv_publish_rec: the pass's record buffers, earlier cells of a partial first
  block from the host copy). VRAM 832 → ~430 MiB: expert cache 7,770 → 7,955 slots. BESPOKE_KV_VRAM_Q8=0: fp16 pages.
- Gates: dbench (16k prompt, 8,192 resident cells: misses, copies and publishes exercised) 384/384, same rounds and
  accepts both arms. Served (abl, seeds 11 / 22, ms/token): 11.42 / 10.86 / 10.63 / 10.92 → 9.98 / 11.11 / 10.75 / 10.40
  (mean −3.6 %); windows at equal T 1-2.5 ms shorter. ADOPTED.
- SD3a: hc_upmix2r writes the micro-batch's f16 / bf16 copies of `mixed` (rounding as gg_f32_to_f16 / _bf16); hg4_rows_t
  takes them instead of converting (pf_x16 cache, valid inside one micro-batch). pf32k node trace: conversions
  f32→bf16 110 → 61 ms, f32→f16 176 → 146 ms, hc_upmix2r +21 ms; pfab byte-identical. On (BESPOKE_PF_X16=0: off).
- Micro-batch size re-measured on the gate harness: BESPOKE_UBATCH=2048 pf32k +2 % but pf8k −6..9 % (the larger
  temporaries shrink the pass's pool / borrow more cache slots) — stays 1,024; HC chunking apart from the mixer is the
  way to get the larger-M GEMMs.
- SD2d (Strata's drafter + pinned MTP experts): draft −0.6..0.9 ms / window, verify +~same (512 uniform 2.08 MiB slots
  = 1,062 MiB of cache): neutral.

## L-195 · Prefill: warp-per-token router; GDN norm writes the out projection's permuted f16 input
- route_rows_w (Strata's route_kernel layout: one warp per token, the 512 logits in registers, 10 warp argmax rounds)
  with route_rows' exact arithmetic (max, expf, the per-32-element xor-tree sums added in block order, p = e / z, ties
  to the lower index, weights / their serial sum): pfab byte-identical; pf32k 105 → 10 ms. BESPOKE_PF_ROUTE_W=0: old.
- gdn_norm_rows writes the out projection's input as gg_perm + gg_f32_to_f16 would (column c at inv[c], f16; the
  inverse permutation kept with the tensor), registered in the micro-batch cache as kind 2; gg_rows_gemm then skips
  both on its hg path: pfab byte-identical; pf32k gg_perm 74 → 0 ms, gg_f32_to_f16 146 → 88, gdn_norm_rows +18.
- pf32k node trace (seed 11): 14,196 → 13,521 ms, kernel sum 11,699 → 11,313 ms.

## L-196 · Gate after SD4; SD6 HC: upmix occupancy (adopted), staged HC GEMM and fused inject (rejected)
- Gate h2h (depth.sh, seeds 11 / 22 × 2, means, ours vs Strata, both on bf16 PLE direct): dec8k 10.83 vs 11.00 ms/token
  (−1.6 %: ahead), dec32k 11.05 vs 10.83 (+2.0 %), pf8k 2,289 vs 2,081 tok/s (+10 %), pf32k 2,416 vs 2,573 (−6.1 %).
- ncu (code_4097 prefill, 1,024-row micro-batches): hc_upmix2r 203 µs at 16.7 % occupancy (128 regs, 67.6 KB shared:
  1 block / SM), 63 % DRAM; dense_gemm3h down 137 µs (53 % SM), inject 50 µs (re-reads the 21 MB f16 rows);
  hc_norm16_rows 155 µs. Per token-half ours ~400 ns of HC GEMMs + mix vs Strata ≤ 230 (cuBLAS bf16 at M = 8,192 +
  gr_mix_r).
- hc_upmix2r's epilogue in four 32-row slices ([HC][32][33] floats instead of [HC][128][33]; same values and order):
  40,960 B shared, two blocks / SM; pfab KL 0.153252 (= before); pf32k 656 → 546 ms. ADOPTED.
- dense_gemm4h (both tiles staged by cp.async, double-buffered; bit-identical): 617 → 738 ms — the weight fragments
  read from L2 directly were cheaper; deleted.
- Inject dot products fused into hc_norm16_rows (4 partials per (row, stream) + an ordered reduce): KL 0.1533 → 0.1470
  (the bf16 weights read as stored), but hc_norm16_rows 632 → 1,293 ms (each block re-reads its weight slice: ~84 MB
  from L2 per call) — net loss; deleted.

## L-197 · HC GEMM pipelined (small); the first-pass n-gram reads are drive-bound
- dense_gemm3hp: dense_gemm3h for f16 weights with the next k step's weight fragments prefetched into registers and the
  x tile double-buffered by cp.async; B fragments by ldmatrix.x4 (same values): pfab byte-identical; pf32k 617 → 587 /
  604 ms (within noise of a few %). The HC down / inject GEMMs are bound by the weight reads repeated per 64-token
  tile and the split-K structure, not by load latency. On (BESPOKE_PF_DENSE3HP=0: off).
- First pass's n-gram wait at pf32k vs I/O depth: 256 → 471 ms (reads 1.2 ms), 512 → 715 ms (2.8 ms), 1024 → 548 ms
  (4.5 ms): the drive is saturated (~210k reads/s); 256 stays. Strata pays the same reads since SD0 (its traced pf32k
  idle 2.69 s vs ours 2.29 s).

## L-198 · Gate incl. greedy; HC chunking + hg7 down / inject (rejected); greedy propose-last (opt-in)
- Gate (depth.sh, one rep): sampled s11 / s22 dec8k 10.38 / 10.78 vs Strata 10.74 / 9.94 ms/token, dec32k 10.78 / 10.65
  vs 10.15 / 10.48; pf8k 2,303 vs 1,977, pf32k 2,466 vs 2,625 tok/s. Greedy (s11): served A/B below has ours dec8k
  10.04-10.08 / dec32k 10.54-10.72 vs Strata 10.84 / 11.22 (the gate's single greedy run, 11.44 / 11.44, was an outlier).
- pf32k idle (trace): the first pass's n-gram wait ~0.47 s untraced (Strata pays the same); the per-layer routing round
  trip ~115 ms; BESPOKE_PF_SHARED_EARLY=1 (GPU work during it): neutral.
- HC in 4,096-row chunks (mixer core and PLE in 1,024-row micro-batches inside), down + inject as one hg7 GEMM: KL
  0.1533 → 0.1528, but pf32k 13.49 / 13.77 → 13.68 / 13.86 s served; trace: hg7's HC share 870 ms vs 650 (dense_gemm3hp
  + reduce) — N = 320 / 4 waste most of the 256-wide tiles. Reverted.
- Propose-last on the greedy path (identical text both arms, ×2): dec8k 10.04 / 10.08 → 10.39 / 10.43, dec32k 10.72 /
  10.54 → 10.34 / 10.38 — neutral; opt-in BESPOKE_SPEC_PLAST_GREEDY=1.

## L-199 · pf32k gap re-attributed; HC GEMM 128-token tiles, GDN norm fused into the scan, per-layer f16 weight copies
- Traces (pf32k s11, node): window 13,566 vs Strata 13,307 ms; kernels 11,326 vs 10,484, idle 2,241 vs 2,823. Per
  1,024 tokens: HC ours 600 µs (norm16 209, down 164, inject 34, reduces 15, upmix 178) vs Strata 554 (write_norm 224,
  cuBLAS down 80 + inject 29, silu 3, up GEMM 111, gr_mix_r 120); GDN ours 701 (conv 110, prep 113, scan 368, norm 110)
  vs ~578 (Strata fuses the gated norm into gdn_tc_scan); w5_to_f16 re-converted the HC weights every micro-batch
  (~63 µs a layer and micro-batch, 95 ms).
- dense_gemm3hp2: 128-token tiles, 8 warps (same split-K chunks and MMA order per element): pfab byte-identical; HC
  GEMM 134.7 → 129.0 ms (two 4k prompts, nsys). Default (BESPOKE_PF_DENSE_M128=0: off).
- dense_gemm3hp(2)_inj: the 4-row inject GEMM on the down GEMM's x tiles (n-block 0, one extra m16 tile; inject split
  follows the down's): −6.7 ms more, KL 0.1533 → 0.1561 — opt-in BESPOKE_PF_HC_INJ=1.
- SD7 gdnc_scan NORM: first as a per-warp token loop over o staged in shared memory (gdn_norm_rows' order, identical):
  scan + norm 122 → 126.5 ms (the 48-block scan is latency-bound) — dropped. Strata's form: each thread squares its own
  outputs, per-warp sums of squares through shared memory (one barrier), the f16 out-projection input written directly
  (no f32 o / out), the chunk's z loaded at the chunk start: KL 0.1533 → 0.1485; scan + norm 124 → 105.4 ms. Default
  (BESPOKE_PF_GDN_NORMF=0: off).
- w16: prefill's f16 copies of packed / HC weights kept for the layer's micro-batches (cleared with pf_wcache, budget
  BESPOKE_PF_W16_MIB 96): pfab byte-identical; w5_to_f16 24 → 0 ms per 8k of prompt.

## L-200 · Warm-up OOM (fixed); prefill: int8 codes by byte permute, GDN a / b in one launch, 128-wide hg7 tiles below 1,024 blocks
- g8 gate (after L-199): our decode looked +11 % at dec8k — the startup warm-up had failed: "[warmup] failed (serving
  anyway): device alloc ... out of memory" (prefill.rs PLE conv), the w16 copies (96 MB budget) not in the pass's pool
  reserve; the first jobs then ran cold. Budget 28 MB (a layer's two HCs, 26.4 MB) and counted in the reserve
  (pf_w16_budget): warm-up completes again. g8's decode numbers are void; its pf32k: 2,553 / 2,496 / 2,486 / 2,456
  vs Strata 2,657 / 2,633 / 2,597 / 2,604 tok/s.
- attn_q8b: the int8 K / V codes to f16 pairs by __byte_perm(c ^ 0x80, 0x64) − 1152 (exact) instead of two I2F + pack:
  pfab byte-identical; pf32k attn_q8 1,007 → 956 ms. Default (BESPOKE_PF_ATTN_Q8B=0: old).
- GDN in_proj_b / _a (bf16, 48 columns each): two segments of one hg7bf launch on the 128-wide tiles (narrow: every
  segment <= 128 columns): byte-identical; two 4k prompts hg7bf 115.5 → 57.5 ms (pf32k 275 → ~100 ms).
  BESPOKE_PF_GDN_AB1=0 / BESPOKE_PF_HG_NARROW=0: off.
- hg7 fill: launches of fewer than 1,024 256-wide blocks run the 128-wide tiles (out_proj N = 2,560 over 1,024 rows: 80
  → 160 blocks, two an SM): byte-identical; two 4k prompts hg7 733 → 630 (< 164) → 614 (< 330) → 602 ms (< 700 = all);
  default 1,024 (BESPOKE_PF_HG_FILL=N, 0 off). pf32k trace: hg7 2,370 → 1,992 ms; kernels 11,326 (L-199 start) →
  10,940 ms vs Strata 10,484. This run's window 14.2 s: the n-gram reads were slow (fetch wait 2.26 s vs 1.44-1.58,
  mean read 1.88 ms vs 1.42) — the drive, not the change.

## L-201 · Gate g9 (warm-up working); HC GEMM split-K 4
- g9 h2h (depth.sh, interleaved, ×2; ours vs Strata): pf8k 2,330 / 2,366 / 2,373 / 2,367 vs 1,859 / 1,874 / 1,863 /
  1,887 tok/s (+26 %); pf32k 2,526 / 2,575 / 2,565 / 2,566 vs 2,651 / 2,647 / 2,636 / 2,641 (−3.3 %); sampled dec8k
  11.46 / 10.44 / 11.23 / 10.47 vs 10.77 / 10.14 / 10.64 / 9.95 ms/token (+5.0 %); sampled dec32k 10.55 / 10.84 / 10.76 /
  10.44 vs 10.56 / 10.13 / 10.28 / 10.33 (+3.1 %); greedy dec8k 10.11 / 10.12 vs 9.32 / 9.21 (+9 %), dec32k 10.37 / 10.68
  vs 9.75 / 9.66 (+8 %). Per round ours ~25-27 ms (2.4-2.65 tokens) vs Strata ~22-24 (2.1-2.56).
- HC GEMM split-K by the block target (two 4k prompts, dense_gemm3hp2 + dense_reduce): 492 (ksplit 6) 140.2 ms, 328 (4)
  116.4, 246 (3) 128.7, 164 (2) 153.6+, 656 (8) 125.8, 984 (12) 135.2. The HC projections now default to 328
  (dense_rows_h / _h_inj; BESPOKE_PF_DENSE_TARGET overrides): KL 0.1485 → 0.1516 (a re-ordered f32 sum; the
  re-orderings of this session spread 0.1485-0.1561), kernels 2,947.7 → 2,906.6 ms.

## L-202 · Decode: per-window cost at parity; the draft cut re-tested (neutral)
- Fixed widths, greedy 8k, served (BESPOKE_SPEC_T_CYCLE): ours T1 / T2 / T3 / T4 16.2 / 20.5 / 25.1 / 29.7 ms per window
  (1.00 / 1.81 / 2.47 / 2.71 tokens). Strata's server ignores STRATA_SPEC_T_CYCLE (CLI only; its CLI runs start cold, not
  comparable); its natural served windows: avg T 2.8, 23.9 ms, 2.52 tokens — at the same width ours ~24.2. The L-180
  per-width verify gap (+5-13 %) is gone; what is left is tokens per window, i.e. the text (L-179: the two drafters
  accept the same on identical text) and how far each drafts.
- Draft cut (abl, seeds 11 / 22 × 2, ms/token): pmin 0.7 / 0.8 / 0.6 dec8k 10.24 / 10.32 / 10.62, dec32k 10.74 / 10.81
  / 10.48. Depth-dependent BESPOKE_SPEC_PMIN_DEEP=0.6 from 16,384 tokens (new, opt-in): dec32k 10.74 → 10.76 (×4):
  neutral — the 0.6 gain at 32k was noise. 0.7 stays.

## L-203 · Paired bf16 linears over the same rows (router + shared-expert gate, PLE key + value)
- pf32k trace (tr4, window 13,256 ms): gg_f32_to_bf16 54 ms came from the MoE: per 4,096-row chunk the router
  (mlp.gate, bf16, N 512) and the shared expert's gate (bf16, N 1) each converted x. bf_pair_rows (generalized from
  the GDN a / b pair): two segments of one hg7bf launch, one conversion; the gate is handed to shared_rows (pf_gl). PLE
  key / value the same way. pfab byte-identical; two 4k prompts: gg_f32_to_bf16 15.0 → 7.5 ms, hg7bf 53.9 → 46.8,
  kernels 2,929 → 2,887 ms. BESPOKE_PF_GDN_AB1=0: separate calls.

## L-204 · Gate g10 (after L-201..L-203)
- h2h (depth.sh, interleaved, ×2; ours vs Strata, means): pf8k 2,311 vs 2,040 tok/s (+13 %); pf32k 2,490 vs 2,581
  (−3.5 %; both engines ~3 % below g9 — run conditions); sampled dec8k 11.11 vs 10.50 ms/token (+5.8 %), dec32k 11.09
  vs 10.62 (+4.4 %); greedy dec8k 10.08 vs 9.50 (+6 %), dec32k 11.38 vs 10.09 (+13 %: the 32k greedy text changed
  with L-201's sum order, 2.30 tokens / round vs 2.46 in g9).
- Not at parity: decode +4-6 % sampled (tokens per window at equal width cost the same, L-202), pf32k −3.5 %.
- ncu (code_4097): HC down GEMM L2-bound (L2 73.5 %, occupancy 33 %; x re-read by the 5 n-tiles); a 4-warp × 128-token
  variant (identical) 108.9 → 110.5 ms: no gain, dropped. gdnc_prep_tc 101 µs, 22 % achieved occupancy (shared memory
  2 blocks / SM; 3 of 8 warps in the triangular solve).

## L-205 · HC down + inject: CUTLASS's sm80 GEMM ported (split-K hg7), inject in the tile padding, one reduce — faster than Strata's cuBLAS
- Strata's HC down GEMM (trace demangledName): cutlass::Kernel2<cutlass_80_tensorop_s16816gemm_bf16_128x256_32x3_tn_align8>,
  256 threads, 220 registers, 72 KB shared, grid (64 token tiles x 2 output tiles, 1, split-K 5) over 8,192 rows,
  serial split-K (no reduce kernel). CUTLASS source (github NVIDIA/cutlass cd9d8a7, /mnt/barbara/bespoke/ref/cutlass):
  generator.py TileDescription([128, 256, 32], 3, [2, 4, 1]) = 64 x 64 warp tiles; gemm/kernel/gemm.h: gemm_k_size =
  ceil(ceil(K / 32) / splits) * 32, split k waits on a per-tile semaphore (semaphore.h: ld.acquire.gpu spin, release
  st.release.gpu) and writes acc + D. Our hg7 is the same tile family (L-164); it lacked split-K.
- hg7_body gained split-K (blockIdx.y; CUTLASS's partition; partials + dense_reduce = the serial order, f32 addition
  commutes). Two 4k prompts, down GEMM (old: dense_gemm3hp2 ~83 ms + reduce ~5): 128x256x3 split 5 92.2 + 8.1;
  128x256x3 split 8 / 10 119 + 13.5 / 17.3; 128x128x3 split 4 84.0 + 7.1, split 5 68.8 + 8.6, split 6 61.1 + 10.1,
  split 8 74.6 + 13.7 (2 waves). At our 1,024-row micro-batch CUTLASS's 128x256 tile has too few blocks; 128x128x3 at
  split 6 (144 blocks, 2 / SM, one wave) wins. CUTLASS's serial split-K epilogue ported and measured: identical, but
  112.9 ms (split 6) — spinning blocks hold their SMs; deleted. Also measured and deleted: a whole-N (320) staged kernel
  (hc_down_w, 2 / 3 stages, 64 / 128-token tiles: 82-143 ms) and a 4-warp x 128-token dense_gemm3hp (no gain).
- Beyond Strata's: N = 320 runs as three 128-wide tiles, so the inject's 4 rows ride in the third tile's padding
  (concatenated f16 weight [324][10240], kept per layer in pf_w16): the inject GEMM (DRAM-bound re-read of the f16
  rows, ~26 ms per 8k) is gone; hc_reduce_dn sums the splits and applies silu_div's silu(x / hc) to the down columns
  (one pass instead of reduce + silu_div). hc_g7_rows, default (BESPOKE_PF_HC_G7=0: old path; _G7_KS split, 6).
- Two 4k prompts: HC down + inject + reduce + silu ~118 → 72.4 ms; kernels 2,895 → 2,844 ms. Per 1,024 rows ~94 µs vs
  Strata's cuBLAS down 80 + inject 29 µs. KL 0.1516 → 0.1537 (the inject's split now follows the down's; this session's
  re-orderings spread 0.1485-0.1561).
- Beyond parity, HC chain per 1,024-row micro-batch (ncu, code_4097): hc_norm16_rows 155 µs (DRAM floor ~135: hs read +
  write 84 MB, out, xn 21 MB), gg_hg7s_128_3 94 µs (SM 61 %, L2 60 %, occupancy 14 %), hc_reduce_dn 14 µs (DRAM 73 %),
  hc_upmix2r 164 µs (DRAM 71 %, 650 GB/s). Strata's chain ~554 µs vs ours ~427. Rejected on bytes: the GEMM reading hs
  in f32 instead of xn (saves the 21 MB write, doubles the read: ±0); the reduce in upmix's prologue (+8 MB into a
  DRAM-bound kernel); f16 hs (the residual stays f32, as Strata's); f16 accumulation (same MMA rate on this card,
  unlocked). Stages 2 / 4 instead of 3: 69.6 / 71.4 vs 63.4 ms (3 stays). Left: the norm toward its floor (~60 ms per
  pf32k).

## L-206 · HC1: hc_upmix2rt — w_up read once, conflict-free A stores, batched epilogue loads (−9 %, identical)
- ncu (code_4097, one call, L-205 build): hc_upmix2r dram read 85.4 MB vs ~50 needed (8 × 6.6 MB of w_up: the column
  block was blockIdx.x, so every token tile re-streamed w_up past L2 next to 42 MB of hs). Plan bespoke-infer/cores/vene-flashnext-cuda/plans/hc/hc1.
- Token tiles fastest (grid (ceil(T / 128), h / 32)): dram read 85.4 → 54.1 MB, time unchanged (124.4 → 122.1 ms per
  two 4k prompts) — the kernel was not DRAM-bound (the 71 % DRAM was the wasted bytes). ncu then: 4.1-way shared-store
  bank conflicts (66 % of store wavefronts; store_x's two 4-byte half2 stores across 4 rows at a 20-word stride);
  one 8-byte store and rows {b, b+1, b+4, b+5} per warp (disjoint banks per half-warp): conflicts 1.43 M → 1.04 M (the
  rest is the epilogue's sU), time unchanged. A runtime order flag cost registers (2 → fewer blocks / SM: 124 → 164 ms
  for both orders); the order is now a template (hc_upmix2r / hc_upmix2rt).
- Stalls (ncu): long scoreboard (global loads) > MIO throttle > barrier; 0.47 eligible of 3.8 active warps per
  scheduler. The epilogue loaded each element's 4 stream values and used them at once (a `continue` blocked unrolling);
  now the slice's 16 loads per thread are issued first: 124.8 → 113.1 ms (−9.4 %). pfab byte-identical.
- Default hc_upmix2rt (BESPOKE_PF_UPMIX_RASTER=0: hc_upmix2r).

## L-207 · HC2: hc_norm16_v — FlashInfer's fused add-RMSNorm design (−27 %, KL-gated)
- Plan bespoke-infer/cores/vene-flashnext-cuda/plans/hc/hc2; reference flashinfer include/flashinfer/norm.cuh FusedAddRMSNormKernel (vec loads, d / vec
  threads, warp xor + one-warp cross-warp reduce, no second global read). hc_norm16_v: h / 4 = 640 threads per (row,
  stream), one float4 of the row in registers (loaded __ldcs, the inject added and hs stored as float4), the sum of
  squares by warp trees and one warp over the 20 warp sums, the f16 row written from registers (8-byte stores). Same
  per-element expressions as hc_norm16_rows.
- Two 4k prompts: hc_norm16 148.4 → 108.5 ms; kernels 2,817 → 2,787 ms. KL 0.153744 → 0.154095 (the sum order; within
  the session's spread). Default (BESPOKE_PF_HCNORM_V=0: hc_norm16_rows).
- HC3 step 1 (range check, BESPOKE_PF_HS_RANGE=1, debug): max |hs| after the inject over the 4 KL cases 22.9 (layer
  47), 0.2-0.6 in layers 0-1 — f16 is safe from overflow; a power-of-two prescale per layer keeps early layers out of
  f16's subnormals (plan hc3 updated).

## L-208 · HC3 re-evaluated; stage A′ (norm applied in the GEMM's A load) measured and dropped
- After HC2 the norm runs at its DRAM floor; stage B (no norm kernel) needs o · W'_s for 4 streams (as many FLOPs as the
  down GEMM) and +52 MB in the upmix: net ≈ +30 µs per call by accounting — not built (plan hc3).
- Stage A′ (bit-identical): hc_norm16_v without xn, hg7s with the A tile formed from the f32 residual (rs · (1 + w)
  in registers, register-staged one step ahead). pfab byte-identical; two 4k prompts: norm 108.5 → 89.5 ms, HC GEMM
  64.2 → 136.9 ms (each A element loaded and converted by all 3 n-tiles; the f32 tile loads stall the mainloop):
  kernels 2,777 → 2,836 ms. Dropped; code removed. HC3 closed.

## L-209 · Gate g11 (8k / 32k / 128k / 256k, after L-205..L-207); 256k prefill OOM in 2 of 6 runs
- h2h, interleaved, means (ours vs Strata). Prefill tok/s, sampled runs: 8k 2,327 vs 2,012 (+16 %), 32k 2,529 vs 2,561
  (−1.3 %), 128k 2,456 vs 2,437 (+0.8 %), 256k 2,164 vs 2,249 (−3.8 %; two runs, greedy 2,113 vs 2,194). Decode
  ms/token, sampled: 8k 10.98 vs 10.96 (parity), 32k 11.43 vs 10.75 (+6 %), 128k 12.48 vs 11.34 (+10 %), 256k 12.62
  vs 12.01 (+5 %); greedy: 8k 10.77 vs 9.34, 32k 10.72 vs 9.98, 128k 11.91 vs 11.42, 256k 12.50 vs 11.53 (texts
  differ; our greedy text changed with L-201 / L-207).
- Bug: pf256k failed twice (sampled rep 2, both seeds): "device alloc of 236,978,176 / 253,755,392 bytes at
  prefill.rs:3306 (attn_rows): out of memory", after "[kv] attention KV grown 133,072 → 262,144 positions". The
  greedy runs' 256k succeeded. C1's class (VRAM drifting at depth); now reproducible in a gate.
- The reader's n-gram "fetch wait" (6.8 s at 256k) is gather-thread time, not GPU idle (plan ple-prefill-depth).

## L-210 · 256k prefill out-of-memory fixed: one QSA score scratch per pass; allocation retry after a pool trim
- Reproduced with BESPOKE_VRAM_LOG=1 (depth.sh 8k → 32k → 128k → 256k, 2 runs: 1 failure): every pass started with
  1.5-2.0 GB free, but within the last pass used memory rose by 1.95 GB and the QSA block-score scratch (prefill.rs
  attn_rows, 1,024 rows × depth / 4 floats, 243 MiB) found 45 MiB free. The scratch was allocated per attention
  layer and micro-batch, each a little larger as depth grew; the stream-ordered pool kept the freed blocks (too small
  to reuse) and mapped new memory (C1's "reservation grows with depth-sized temporaries").
- Fix: (1) the scratch is allocated once per pass at the pass's deepest size, before the expert pool is sized from
  free VRAM (so it is counted there instead of in the reserve), reused by every layer and micro-batch, dropped after
  the prefill (BESPOKE_PF_QSA_SCRATCH=0: per call); (2) `tmp` retries a failed allocation once after draining the
  stream and trimming the pool, logged under BESPOKE_VRAM_LOG (not while capturing a graph; BESPOKE_TMP_RETRY=0: off).
- Verified: pfab byte-identical; 256k in 3 of 3 runs, 0 retries, minimum free VRAM at a pass end 1,133 / 1,197 /
  1,165 MiB (was 45 MiB at the failure).
- 256k pass log (BESPOKE_PF_TIME): the PLE rows are hidden (34 ms per pass after the first, 341 ms first); KV prefix
  staging 51.5 GB over the prefill, hidden on the copy stream (2.2 ms waited); MoE ~2 s per 8k pass (expert streaming);
  mixers 1.9 → 2.7 s per pass from 0 to 250k.

## L-211 · Prefill at depth: 16k passes past 128k, records-only KV staging, both staging copies reserved
- Plan bespoke-infer/cores/vene-flashnext-cuda/plans/ple-prefill-depth.md items 1 + 2.
- Records-only staging: a pass that starts past the indexer budget (every micro-batch on the int8 sparse path) keeps
  no f16 staging copy and skips the per-pass dequantization of the prefix (kv_stage_in / kv_prefetch; attn_prep_rows'
  f16 writes null-guarded; an assert keeps such a pass off the dense path). pfab byte-identical with 1,024-token passes
  forced (passes at 2,048 / 3,072 records-only). BESPOKE_KV_STAGE_F16=1: the old copy.
- The pass reserve and the fit counted one staging copy; two are alive (the current layer's and the prefetched next
  layer's). With records-only the smaller estimate exposed it: a 16k-pass 256k prefill ran out of memory in pass 13
  (MoE buffer, prefill.rs:572). Now `kv_stage_copies()` (2 with the prefetch).
- BESPOKE_PF_PASS_DEEP default 8,192 → 16,384. 256k, 3 runs: 16 passes, ≥ 891 MiB free at every pass end, no failure;
  prefill 2,436 / 2,378 / 2,324 tok/s (mean 2,379) vs 8k passes 2,226 / 2,179 (+8 %); 128k 2,676 / 2,542 / 2,505.
  vs Strata (g11): 256k 2,249, 128k 2,437 — ahead by ~6 % at both, not yet +10 %.
- Why less than the estimated +20 %: the MoE time per token did not change (≈ 3.6 s per 16k tokens either way) — the
  expert copies were already hidden behind compute; the estimate wrongly took the MoE's flat ~2 s per 8k pass for PCIe
  streaming. The gain is the mixers' (half the KV prefix staging per token, no dequant, fewer pass starts). Lead: the
  MoE's wall time per 8k tokens (~1.9 s) vs its expert kernels (~1.1 s in the pf32k trace) — ~40 % per-token overhead.
- The startup warm-up's 2,600-token prefill needs one allocation retry (prefill.rs PLE path) and passes; before L-210
  it failed there.

## L-212 · Prefill MoE: gg_moe_hg8 — warp-specialized expert GEMM on hg7's mainloop (identical; pf32k +7 %)
- Plan bespoke-infer/cores/vene-flashnext-cuda/plans/expert-gemm.md step 1. Baseline (ncu, gemm3): tensor pipe 41-44 % active, barrier-bound (half the
  threads decode the next weight tile between the MMA phases), 2 blocks × 8 warps per SM.
- gg_moe_hg8 (kernels/gguf.cu, after hg7): 256 threads, one block per SM, persistent grid over (item × 128-column
  block) units. Warps 0-3 consume (hg7_128's 64 × 64 warp tiles, fragments double-buffered across the ring stages);
  warps 4-7 produce into a 4-slot ring of {x, w} 128 × 32 f16 tiles (hg4_sw swizzle), named barriers full / empty per
  slot (Strata's native_ws_kernel structure, sized for sm_86's 99 KB). Same f16 operands and k order per accumulator
  as gemm3: byte-identical (pfab, 4 cases, at every step below).
- What made it fast (each measured; ncu stall sampling and instruction counts per stage):
  1. x copies two stages ahead (wait_group 2), 4 adjacent lanes per x row (a warp copy touches 8 rows, not 32).
  2. Raw weight bytes staged into shared memory per block group by coalesced cp.async (a warp copies whole rows'
     contiguous bytes; 8-byte chunks when aligned); per-thread byte loads from rows 360-820 B apart had made every
     warp load touch 32 lines.
  3. The producers were issue-bound (535 instructions a stage vs the consumers' 127): positions by counters (no
     runtime division by nk), unit metadata (expert pointer, x row indices) in a shared ring two units ahead.
  4. Codebook table decode: per scale the possible products half(s · code) once, as low / high byte planes; 4
     values = byte permutes. IQ4_NL: 16 signed codes, two-level permute. IQ2_S ({8, 25, 43}, v >> 4) and IQ3_XXS
     ({4..62}, v >> 3): positive products, the sign as an XOR of the f16 sign bit (rounding is symmetric). Replaces
     32 I2F / FMUL / F2F per 32 weights.
  Tried, no gain: deeper raw-register lookahead, magic-number int→float (the conversions were not the limit).
- Clock-locked (ncu base clocks, sim/ncut.sh, same launches), gemm3 → hg8: IQ2_S gate/up 141.9 → 89.6 ms (−37 %),
  IQ3_XXS gate/up 56.2 → 34.9 (−38 %), IQ4_NL down 74.6 → 52.1 (−30 %).
- Served (sim/abl.sh hg8b, seeds 11 / 22): pf32k off 2,580 / 2,556, gate/up only 2,717 / 2,737, all 2,688 / 2,812
  (mean +7.1 %); pf8k 2,343 / 2,257 → 2,360 / 2,516. Only from BESPOKE_PF_MOE_HG8_MIN tokens a pass (2,048): one block
  per SM is under-filled by short passes (turn512 −5 % in hg8a).
- Toggles: BESPOKE_PF_MOE_HG8=0 (gate / up → gemm3g), BESPOKE_PF_MOE_HG8_DN=0 (down → gemm3), BESPOKE_PF_MOE_HG8_MIN.
  Formats: IQ2_S, IQ3_XXS, IQ4_XS (per-thread loads, no staging: 136-byte groups do not fit), IQ4_NL, Q2_0.
- Still open: down per FLOP ~16 % behind gate/up (its producer's two-level IQ4_NL lookup); SwiGLU fusion (step 2).
- L-212 follow-up (identical, pfab): raw prmt for the table lookups (no __byte_perm selector masking) and a byte-mask
  blend for IQ4_NL's codebook half: down 52.1 → 51.0 ms, IQ2_S 89.6 → 87.7 (sim/ncut.sh, 150 launches). The next
  unit's first fragments loaded across the unit boundary, float4 epilogue stores (quad xor shuffle): no measurable
  change (kept: no cost). Tensor pipe busy per format (ncu, 8 launches each): IQ2_S 72.8 %, IQ3_XXS 71.0 %,
  IQ4_NL 62.9 %, Q2_0 60.0 %, IQ4_XS 52.6 %. Down's gap: its epilogue (~8.5 %, 64 KB of f32 per 20-step tile, a no-store
  build), mostly output write bandwidth.

## L-213 · Prefill MoE: SwiGLU in hg8's gate/up epilogue (identical)
- Plan bespoke-infer/cores/vene-flashnext-cuda/plans/expert-gemm.md step 2. In the gate/up hg8 launch the producers order a 128-column block as 64
  features: producer warp pw takes the 32 gate (pw even) or up (pw odd) rows of features 64 nb + 32 (pw >> 1) .. + 31
  (each warp's rows stay contiguous: the staged copies are unchanged), so a consumer warp's n-tiles j and j + 4 hold
  gate and up of the same features. The epilogue writes h = g / (1 + e^-g) · u (gg_swiglu_gu_h's expression, same f32
  values) as f16 straight into the down GEMM's input. Items under 64 rows (gemmhg) keep f32 gate/up and get
  gg_swiglu_items over their rows only (a block per item, rows × columns without divisions: 3.6 → 1.8 ms / 74).
- pfab byte-identical. Clock-locked (sim/ncut.sh, IQ2_S gate/up + SwiGLU, ~75 chunks): 49.1 → 45.8 ms (−6.7 %).
  Served A/B (sim/abl.sh swg, before the items kernel fix): pf32k 2,936 / 2,651 vs 2,770 / 2,823 — within the run-to-run
  noise. BESPOKE_PF_MOE_HG8_SWIGLU=0: f32 gate/up + gg_swiglu_gu_h.
- The f32 gate/up buffer is still allocated for the whole chunk (only the small items' rows are written): step 3
  compacts it.

## L-214 · Prefill MoE: 32k-row chunks (fewer combine passes), compact gate/up buffer, chunk buffers at one size (identical)
- Plan bespoke-infer/cores/vene-flashnext-cuda/plans/expert-gemm.md step 3. Each chunk's combine reads and rewrites every touched token's f32 output row;
  a 16k pass had ~20 chunks of ≤ 8,192 rows per layer. Per-token additions stay in ascending expert order whatever the
  chunking (out round-trips through f32 between chunks): pfab byte-identical at 8,192 / 16,384 / 32,768.
- gpu-forward deep32k (nsys, kernels): MoE + combine 3,249 / 3,227 ms (8,192 rows) → 2,924 / 2,934 (16,384) → 2,742
  (32,768); combine 517 → 449 → 362.
- With the fused SwiGLU (L-213) the f32 gate/up buffer holds only the small items' rows, packed (their own compact
  token list for gemmhg's gather). The pass's pool reserve counts the chunk buffers beyond 8,192 rows (the warm-up's
  2,600-token pass failed without it). The down output and activation are allocated at one size per pass
  (max(largest chunk, min(limit, t × top-k))): per-chunk sizes fragmented the stream-ordered pool (9 allocation retries
  in a 128k + 256k run → 0).
- Served VRAM-log runs (sim/vcheck.sh, 128k + 256k): 32,768 rows pf128k 3,111, pf256k 2,769, min free at pass end
  791 MiB, 0 retries, warm-up ok; 16,384 rows 2,709 / 2,704. (Before L-212..L-214: ~2,570 / 2,379; Strata g11 2,437 /
  2,249.) BESPOKE_PF_GROUP_ROWS (default 32,768; was 8,192).

## L-215 · Gate g12 (after L-212..L-214): prefill +13..+33 % at every depth; decode behind (per-round cost)
- sim/gate.sh g12 "sampled greedy" 2, POINTS 8k,32k,128k,256k, interleaved, means (Strata vs ours):
  prefill 8k 2,005 vs 2,670 (+33 %), 32k 2,596 vs 2,976 (+15 %), 128k 2,529 vs 2,861 (+13 %), 256k 2,313 vs 2,678 (+16 %);
  sampled decode ms/token 8k 10.56 vs 10.84 (+2.7 %), 32k 10.30 vs 10.96 (+6.4 %), 128k 10.93 vs 12.16 (+11.3 %), 256k
  12.08 vs 12.60 (+4.3 %); greedy 9.18 / 10.08 / 10.72 / 11.57 vs 10.59 / 11.12 / 11.89 / 12.48.
- Sampled tokens per round: ours 2.24-2.67, Strata 1.90-2.36 — we accept more per round; our rounds cost more (8k
  ~26.5 vs ~22.2 ms, 128k ~28.8 vs ~21.4). The decode gap is per-round cost, not the draft policy. Next: nsys traces of
  served decode rounds of both engines at 8k / 128k, per category (sim/catprof2.py).

## L-216 · Decode: n-gram rows ready before the verify (hot rows decoded ahead, the last draft's rows prefetched)
- dec8k nsys (sim/depth dtr-*, catprof2, ms per round, both engines traced the same way): Strata 27.4 / ours 34.8;
  ours higher in staging 8.42 vs 4.44, ple_wait 2.46 (Strata's waits are in its cpu_wait 2.01; ours 1.32), dense 8.50 vs
  7.51, experts 6.75 vs 6.08, route 0.85 vs 0.24, attn 1.54 vs 1.12, draft/head 0.25 vs 0.02; HC ours 2.95 vs 3.83.
- ple_wait: the graph reaches the PLE layer (layer 2) while the host still assembles the verify rows' n-gram rows
  (read after the launch, Strata's flag). draft_topk read each row's cold rows ahead except the last draft's, and every
  hot-set row was decoded from its Huffman page after the launch. Now: NgramTable::prefetch also decodes the hot /
  sparse rows on a background thread into the read-ahead cache (rows() takes them from there; same values;
  BESPOKE_NGRAM_WARM_AHEAD=0: off), and Backend::draft_end prefetches the last draft's rows before the verify.
- nsys dec8k: ple_wait 2.46 → 1.51, cpu_wait 1.32 → 0.80 ms per round; round 31.0 → 28.6 ms (traced). Served
  (sim/abl.sh ngwarm, seeds 11 / 22): dec8k 11.51 / 9.89 → 9.70 / 10.31, dec32k 11.97 / 11.06 → 10.46 / 10.32 ms/token
  (noisy). BESPOKE_HOST_TIME: n-gram rows after the launch ~0.4-0.55 ms per verify (the last row's cold reads).
- Ops: depth.sh left an engine under nsys-launcher running after an nsys start failure (dec128k capture): it held
  gpu.lock; stopped by PID. Check `fuser -v gpu.lock` after profiled runs.

## L-217 · Decode: draft confidence cut 0.7 → 0.85 (in-run A/B at 8k-256k)
- dec128k nsys (d128-*, catprof2, per round): Strata 25.2 ms, 1.31 drafts, accept 75 %; ours 30.9 ms, 1.97 drafts,
  accept 65 %. Per verified row ours is not dearer (10.4 vs 10.9 ms; attention 1.09 vs 1.06, staging 1.56 vs 1.43, dense
  2.72 vs 2.96; CPU wait 1.60 vs 0.77): we verify ~30 % more rows per round for fewer tokens per row (0.76 vs 0.86).
- Served single runs cannot rank draft settings (same seed, different text: dec128k 13.54 vs 11.55 ms/token between
  seeds of one arm). In-run A/B (BESPOKE_AB=4, arms alternating every 4 windows in one request; new BESPOKE_AB_PMIN =
  arm 1's cut, feature gdraft = arm 1 argmax drafts; summary needs BESPOKE_DEC_TIMING=1; sim/dabl.sh + sim/abres.py),
  arm 1 vs arm 0 (0.7), ms/token:
  - 128k: 0.8 −7.9 / −0.7 %; 0.85 −6.9 / −7.7 %; 0.9 −2.3 / +2.5 %; 0.6 +2.0 / +8.5 %; argmax drafts +2.8 / −1.0 %;
    Strata's rule +10.1 / −2.7 %.
  - 8k / 32k: 0.8 +2.8, +0.6 / +0.2, −3.6 %; 0.85 −7.8, −5.1 / −4.6, +5.5 %.
  - Confirmation (seeds 33 / 44, 8k / 32k / 128k / 256k): 0.85 −4.0, −2.1 / −5.3, −5.7 / +2.3, −4.6 / −5.7, −4.6 %.
- Default BESPOKE_SPEC_PMIN 0.85 (exact: only the window length changes). L-202's served A/B of 0.7 / 0.8 measured text.

## L-218 · Decode: Strata's MoE pipeline + miss split by default (in-run A/B −1..−2 %)
- Misses per layer-window (BESPOKE_HOST_TIME now also prints PCIe-staged experts per verify; BESPOKE_CPU_STATS):
  ours 8k CPU ~1.7 + PCIe ~1.2-1.8, 128k CPU ~1.7 + PCIe ~0.5-0.75; Strata (STRATA_DECODE_TIMING) 8k 2.14 + 0.64, 128k
  1.40 + 0.34. Miss rates comparable; our cap of 2 sends ~45 % of misses over PCIe (Strata ~23 %): our staging per round
  is ~2× Strata's.
- In-run A/B (BESPOKE_AB=4, arm 1 BESPOKE_PCIE_FRAC_B = Strata's pipe with that split), per-row window time (window ms /
  (1 + drafts), insensitive to acceptance noise) arm 1 vs arm 0: 0.35 −2.0 % (6 pairs) and −0.6 % (9 pairs, seeds 33 / 44
  / 55; ms/token −2.4 %); 0.2 −0.5 %; 0.5 +2.3 %. L-172's served verdict (neutral / slower) predates the CPU tier fixes
  of L-182 and was measured across runs.
- Bundle (configs/shell-vene-gguf.toml): BESPOKE_MOE_PIPE=strata (BESPOKE_PCIE_FRAC default 0.35). Numerics: experts move
  between the GPU and the CPU tier's arithmetic (KL-checked with the tier, L-138); sampling stays exact.

## L-219 · Gate g13 (after L-216..L-218): prefill ≥ +12.9 % at every depth; decode regressed against g12
- sim/gate.sh g13 "sampled greedy" 2, 8k / 32k / 128k / 256k, means (Strata vs ours): prefill 2,043 / 2,583 / 2,515 /
  2,299 vs 2,669 / 2,957 / 2,839 / 2,630 tok/s (+30.7 / +14.5 / +12.9 / +14.4 %); sampled decode 10.94 / 10.62 / 12.07 /
  12.16 vs 11.63 / 11.75 / 13.34 / 13.70 ms/token (−5.9 / −9.6 / −9.5 / −11.2 %); greedy 9.27 / 9.87 / 11.02 / 11.54 vs
  10.71 / 10.94 / 12.34 / 13.16.
- Against g12 our sampled decode is 7-10 % slower where Strata drifted +1..+10 %: one of L-216..L-218 costs in
  production although the in-run A/Bs favoured them (the in-run arms are not the production path: e.g. BESPOKE_PCIE_FRAC_B
  routes both arms through the A/B planner). Next: served A/B backing each out (sim/dabl.sh rgr).

## L-220 · L-218 reverted: Strata's MoE pipeline costs in production (served −4.7 % / −12 % without it)
- Served A/B backing each L-216..L-218 change out (sim/dabl.sh rgr, seeds 11 / 22 / 33, interleaved, means, ms/token):
  current dec32k 11.23 / dec128k 12.85; without the Strata pipe 10.70 / 11.35 (32k better in 3 of 3 seeds); cut 0.7
  11.42 / 12.77; n-gram warm-ahead off 11.23 / 12.52. The pipe is out of the bundle again; 0.85 and the warm-ahead stay.
- Lesson: an in-run A/B of a path switch (BESPOKE_PCIE_FRAC_B) also changes arm 0 (the A/B planner path); check a
  path change in production configs (served, several seeds) before adopting.

## L-221 · Decode probes after L-220: 4 drafts, greedy cut 0.85, Strata's split on our pipeline — none adopted
- Served A/B, production configs, seeds 11 / 22 / 33, means (ms/token):
  - sampled, 4 drafts (BESPOKE_SPEC_K=4) vs 3: dec8k 10.37 vs 10.20, dec32k 10.87 vs 10.70, dec128k 12.11 vs 12.27.
  - greedy, cut 0.85 vs 0.7 (main.rs draft()): 10.07 / 11.09 / 12.72 vs 9.84 / 10.80 / 11.52 — worse; greedy stays 0.7.
    Greedy runs vary little across seeds (9.83 / 9.86 / 9.84 at 8k): the low-noise vehicle for path changes.
- BESPOKE_PCIE_SPLIT=f (new, opt-in): Strata's miss split in both planners on our own pipeline (split_num; the pipeline
  choice stays BESPOKE_MOE_PIPE). Greedy seed 11 (run stopped there for the owner): 9.68 / 10.33 / 12.33 vs current
  9.74 / 9.97 / 11.98 — no gain at 32k / 128k. Strata's pipe with a smaller CPU share (BESPOKE_PCIE_FRAC=0.55): not run.
- Calibration (draft-policy-calibration.md): the BESPOKE_SPEC_CALIB log now carries the context position and draft /
  verify ms per round; tools/spec_calib.py replays stop policies (per-position thresholds, propose-last, max drafts) on
  max-length windows (BESPOKE_SPEC_T_CYCLE=8, BESPOKE_SPEC_K=7) against a per-depth cost model. Logging runs not done yet.

## L-222 · Decode regression causes (code review after g13); L-216's warm-ahead moved off the decode thread's core
- Decode-path changes between g12 and g13 (git diff 917b691..b1ff303): L-218's Strata pipe (measured −5..−12 %,
  reverted L-220); L-216's warm-ahead and last-draft prefetch; L-217's sampled cut (served: neutral to better); the
  split decoupling (unset = the old planner argument), the gdraft / AB_PMIN checks and gated logging (negligible).
- L-216 bug: GgCpu::start pins the engine thread to BESPOKE_HOST_CPUS ("1" in the bundle) and the engine thread then
  runs worker_loop (the decode loop); threads it spawns inherit the one-core mask. NgramTable::prefetch spawned a
  thread per call (2-3 per round: draft_topk × drafts + draft_end), each decoding ~16 hot rows from their Huffman pages
  on core 1 — the core that samples the drafts, launches the verify graph and services the PLE flag. Consistent with
  the served back-out (L-220: warm-ahead off dec128k 12.52 vs 12.85 ms/token, 2 of 3 seeds).
- Fix: one persistent "ngram-warm" worker per table, pinned to BESPOKE_NGRAM_IO_CPUS (the reader's I/O cores), fed by a
  channel (no spawn or fd dup per call). Same values. NOT YET MEASURED (GPU paused for the owner): needs a greedy
  served A/B (low noise) of warm-ahead on / off at 8k / 32k / 128k before it counts.

## L-223 · Gate g14 (main after L-220 / L-222); warm-ahead fix check
- Greedy served A/B, warm-ahead on / off (sim/dabl.sh warmfix, seeds 11 / 22): same-text pairs (s11 8k / 32k) on
  −0.9 / −2.1 %; the other pairs ran different greedy texts (inconclusive). Kept on.
- sim/gate.sh g14 "sampled greedy" 2, means (Strata vs ours): prefill 8k 2,006 vs 2,675 (+33.4 %), 32k 2,547 vs 2,973
  (+16.7 %), 128k 2,428 vs 2,797 (+15.2 %), 256k 2,246 vs 2,607 (+16.1 %); sampled decode ms/token 8k 10.71 vs 10.50
  (ours +2.0 % faster), 32k 10.40 vs 10.77 (−3.4 %), 128k 11.46 vs 12.74 (−10.1 %), 256k 12.49 vs 12.40 (+0.8 %); greedy
  9.24 / 9.90 / 11.14 / 10.80 vs 10.10 / 10.78 / 11.55 / 12.54 (−8.5 / −8.1 / −3.5 / −13.9 %). n = 4 sampled / 2 greedy
  per point and engine; single runs vary ±5-8 %.

## L-224 · Calibration engine work (draft-policy-calibration.md §2.6 / §5b): N-arm in-run A/B, full-softmax confidence
- `BESPOKE_AB_ARMS="name0:;name1:VAR=v,VAR2=w;name2:FEATURES=a+b"` (crates/cpu, ≤ 8 arms, arm 0 = no overrides): per-arm
  BESPOKE_SPEC_K / SPEC_PMIN / SPEC_PLAST / SPEC_CONF / SPEC_DRAFT / SPEC_RULE / PCIE_SPLIT (miss split, factor M) and
  features; arms shuffled per cycle by seed; verify graphs keyed per arm (64 buckets); report per arm and per width.
- Factor N (staging path): BESPOKE_STAGE_DMA=1 + BESPOKE_STAGE_DMA_AB=1 + arm FEATURES=dma; the pump thread parks
  (200 us sleeps) in arms without it. Caveat: STAGE_DMA=1 turns slot relabelling off process-wide, so arm 0 of such a run
  is not production; the A/A guard covers it.
- Factor D (confidence measure): draft mode 3 computes the full-softmax top probability beside the top-32 one when an arm
  sets BESPOKE_SPEC_CONF=full or BESPOKE_SPEC_CALIB is set; the calib log gains columns p32, pfull, arm;
  tools/spec_calib.py replays either (--conf used|p32|full, --arm N).
- Acceptance rule moved into sampler::spec_accept (same arithmetic); chi-square exactness test over q-sampled and argmax
  drafts (disjoint supports, point masses, ties, p = q, q ⊃ p): passes; a residual without "− q" fails it (χ² 10,639).
- Unmeasured; no default changes.

## L-225 · Calibration §2.6 guard + §6.1 A/A (served, sim/dabl.sh aa1 / aa2)
- Guard (greedy 128k, seeds 11 / 22 / 33): A/B process (BESPOKE_AB_ARMS set, arm 0 throughout) vs production on the
  same text: +1.0 / +0.7 / −1.1 % ms/token (mean +0.2 %): arm 0 = production within noise. Greedy decode has no
  per-draft gate, so BESPOKE_SPEC_CALIB logs sampled decode only (arms switch only with BESPOKE_AB=block set).
- In-run A/A (sampled, 8k-256k, 2 identical arms, BESPOKE_AB=4): arm 1 vs arm 0 ms/token per (seed, depth) −9.5..+14.8 %,
  SD ~6 %; tokens / window differ by text, ms / window within ±3 %. Per-width window medians (n ~40) mostly within
  ±2-3 %, outliers to 12 %. A 2 % ms/token difference needs ~140 (prompt, depth) blocks per arm in-run without variance
  reduction.
- Same seed, same policy across processes gives identical text (aa vs aacal: same windows, same tokens / window): the
  paired cross-process difference is ~0.5-1 %, far below the in-run arm split's text noise.
- Logging on (BESPOKE_SPEC_CALIB, draft mode 3) vs off, same text: +0.6..+1.6 % ms/token (mean ~+1 %): timings for the
  cost model come from non-logging runs.
- Confidence (5,371 judged drafts): full-softmax and top-32 confidence differ by 0.009 on average; both over-predict
  acceptance alike (bin 0.90-0.95: accepted 0.72 / 0.75; 0.85-0.90: 0.70 / 0.70; ≥ 0.95: 0.94 / 0.94). The top-32 tail
  is not the cause of our extra verified rows.

## L-226 · Same-text arms: per-request arm (bespoke_ab_arm) + BESPOKE_NO_REUSE
- The in-run A/A's ±6 % came from arms decoding different stretches of one text (per-window-block switching), not from
  non-determinism. Now a request may carry `bespoke_ab_arm` (test knob, held for the whole request), and
  BESPOKE_NO_REUSE=1 makes every request prefill its whole prompt (no live-prefix reuse, no prompt cache): each arm
  decodes the same prompt and seed from the same state. tools/depth_points.py AB_REQ=N runs every decD once per arm
  (order rotated per depth and seed), one warm-up per arm.
- Same prompt, same seed, per-request arms, no prompt reuse: the two arms' texts still split at byte 90 (8k). With
  BESPOKE_GQ_CPU=0 they are identical: the expert residency carried over from the previous request decides which
  experts the CPU tier computes, and its numerics differ from the GPU kernels'. So BESPOKE_NO_REUSE=1 now also
  snapshots the expert cache at the first reset and restores it at every later one (residency, scores, staging set,
  released chunks re-allocated, every resident's bytes re-copied; "[noreuse] expert cache restore" lines).

## L-227 · Same-text arms: what carries over between requests (BESPOKE_NO_REUSE)
- Four identical arms, same prompt and seed, per-request arms (sim/dabl.sh det1 / det2, AB_REQ=4):
  - decode-start fingerprint (`[noreuse] decode start`: residency set / score hashes, elastic slots, free MiB) is
    identical for every arm after the cache restore; the elastic pool's size was not (516 / 482 / 482 / 479 slots, from
    free-VRAM drift; the owner's desktop was on), and only the two 482-slot requests gave the same text.
  - Elastic size fixed per prompt length (first request's size − 64 slots): 8k, all four arms byte-identical.
  - 128k: one arm OOMed in prefill (restore_snap re-allocates released chunks with a 256 MiB margin; the engine's own
    restore keeps BESPOKE_MARGIN_MIB 1,536), and one of the three others differed in text with an identical decode-start
    fingerprint — not explained yet (a decode-start line at pos 114,688 shows elastic_grow also runs mid-prefill).
- Restore cost ~0.7 s per request (7,969 residents re-copied).
- Headless VENE (sim/dabl.sh det3 / det4, four identical arms, 8k-256k, seed 11):
  - det3: restoring the warm-up snapshot fails at depth — the priming prefill leaves 3-6 cache chunks released at the
    engine's margin (1,536 MiB). Partial restores (residents of absent chunks dropped) diverged everywhere.
  - Rule now: when the snapshot's chunks cannot all come back, re-snapshot (depth_points AB_REQ primes each depth, so
    that is the depth's first arm); the KV cache's growth on a depth's first request is the other carry-over, and the
    priming request absorbs it.
  - det4: byte-identical text in all four arms at 8k, 32k and 256k, and in three of four at 128k; the fourth had an
    elastic pool 44 slots short of the fixed size (free VRAM fell ~220 MiB over the 128k requests) → margin 64 → 128
    slots (BESPOKE_NOREUSE_ELASTIC_MARGIN).
  - Same-text arm-to-arm ms/token spread: 8k 10.58-10.79 (2.0 %), 32k 11.02-11.09 (0.6 %), 128k 11.79-11.97 (1.5 %,
    three same-text arms), 256k 13.21-13.25 (0.3 %); the per-window-block in-run A/A spread was ±6 %.
  - det5 (margin 128, 128k, seed 22): four identical arms byte-identical, no short pool; ms/token 11.52-11.72 (1.7 %).

## L-228 · Decode-step graphs per A/B arm (fix)
- Calibration cost run (M × N, miss-split arms per request, fixed widths 1-8): both processes panicked at 32k in
  arm 0's first one-row window (sampler: empty candidate list). A one-row verify takes the decode step, whose graphs
  were keyed only by dense / sparse: arm 2 (split 0.35) had captured it after the KV growth, and arm 0 replayed a graph
  captured for another miss split → non-finite logits. At 8k the other arms had replayed arm 0's capture (their T = 1
  windows ran arm 0's split). Decode graphs now keyed per arm like the verify and draft graphs. Production (one arm)
  was not affected; log1 (draft-style arms, width 8 only) and the det runs (identical arms) were not either.

## L-229 · Draft-policy calibration result: today's default stays
- Logging run (sim/calib log1, 104 requests, ~19k max-length windows, 8 cells = 8k / 32k / 128k / 256k × code / prose):
  sampled drafts accept more than argmax drafts (first draft 0.82-0.83 vs 0.73-0.76 code, 0.64-0.68 vs 0.60-0.64
  prose); content dominates (code ~0.8 per position, prose 0.5-0.65), depth barely matters; top-32 vs full-softmax
  confidence differ by 0.005-0.015 (factor D: no effect).
- Cost curves M × N (cost-copy / cost-dma, fixed widths 1-8, per-request miss-split arms): cap 2 (today) best or tied
  everywhere; split 0.35 +2-5 % verify cost, 0.2 +10-20 %; DMA vs copy kernel within ±2 %. Defaults kept.
- Replay (tools/calib_replay.py): best single policy K 7, cut 0.96 first / 0.98 later, propose-last; predicted −3.3 %
  (worst band −2.4 %).
- Race (sim/calib race2, F-race, 44 blocks, prompt reuse on): r1 (that policy) +0.21 % vs default (95 % CI −2.5..+3.1),
  r2 (K 7, 0.95) +2.3 % (CI −0.4..+5.0); Friedman p 0.27, nothing dropped. Default kept.
- Why the replay was wrong: its tokens per window match the race's (±10 %), but real windows cost 10-30 % more than
  the fixed-width cost curves (e.g. 8k code 28.5 vs 24.3 ms; widths 5-8 +10-30 %). Reopen if: per-row verify cost
  drops (neon-improvements.md decode items) — re-run log + race, with window costs taken from real-policy runs.
- Also fixed on the way: decode-step graphs per arm (L-228); found: a cold first 256k request after short ones ran out
  of VRAM mid-prefill (elastic pool granted after the KV growth) — see neon item #6.

## L-230 · Neon audit correctness items: YaRN block keys, pool trim before chunk restore, elastic regrow
- bespoke-infer/cores/vene-flashnext-cuda/plans/neon-improvements.md #20: qsa_index2 / qsa_index2_r rotated the pooled block key with raw sin / cos
  (the query and qsa_index use rope_sc) — wrong block keys under YaRN (BESPOKE_ROPE_SCALING=yarn, contexts past 262k).
  Now rope_sc; identical with scaling off (rope_sc then is exactly (float) sin / cos), so the bundle is unchanged.
- #6.1: the prefill-end chunk restore measured free VRAM before the pass's freed buffers left the stream-ordered pool,
  so released sized chunks stayed out and elastic_grow (which trims) lent the room as uniform slots; the pool is now
  trimmed first (BESPOKE_PF_TRIM=0: old order). #6.2: a decode-time KV growth shrank the elastic pool and never lent it
  again for the rest of the reply; regrown now (BESPOKE_KV_REGROW=0: old).
- Not byte-identical by nature (they change residency, hence the CPU-tier / GPU split's numerics, L-226).
  Served greedy A/B (sim/dabl.sh n6, seeds 11 / 22, same text in both arms) new vs old: 128k −2.3 / −0.3 %, 256k
  −0.8 / +0.8 % — neutral within noise; the runs' KV growths happened in prefill (decode-time growth not exercised).
  Kept on (bug fixes, no measured cost).
- #6.3 (n_stage 320 under BESPOKE_CACHE_POLICY=strata) is the opt-in policy only: not changed.

## L-231 · REJECTED: deferred cache update after the draft launch (neon audit #11.1)
- mtp_run flushes the verify's pending cache update before launching the draft graph, which leaves L-183's late
  flush (after the launch) nothing to do; the audit called it a neutered optimization. Skipping the early flush on the
  graph path (BESPOKE_FLUSH_EARLY=1 for the old order) crashed in the engine's warm-up: the sampler got an empty
  candidate row (non-finite logits). The pending update copies admitted experts out of the staging slots the verify
  filled, and a draft that stages its own misses writes those slots — the early flush is load-bearing. Reverted.
  (neon/opts applies the change only under BESPOKE_CACHE_POLICY=strata, whose update does not copy.)
- Reopen if: the draft's staging uses slots of its own, or the admissions copy from the host store instead.

## L-232 · Neon #1 GGUF decode kernels (from neon/opts 285e738): byte-identical, mixed speed, refined (in progress)
- Exactness checked against the tables: IQ2_XS sign table = parity formula; IQ3_XXS grid bytes 4-62, IQ2_S 8-43 (no
  zero byte, so the carry-free sign negation is exact); constant IQ4_NL words = the table; zero-borrow byte subtract
  exact for subtrahends ≤ 0x80. sim/dfab.sh (decode-path logits, 4 cases, bundle CPU tier, two binaries):
  BYTE-IDENTICAL; KL vs BF16 0.151755 unchanged.
- Served greedy A/B between builds (sim/dabl.sh k1, BIN= per arm): 8k / 32k same text, neon +0.9 / +1.4 % and −0.2 /
  +1.0 % ms/token (no gain); 128k texts differed (both seeds) — not explained yet (suspect: binary size → free VRAM →
  elastic pool → residency, L-227).
- Clock-locked kernel times (sim/ncutd.sh: ncu base clocks, decode path, agent_code_513, µs per launch), base → neon
  draft: gq_route_plan 15.74 → 13.53 (parallel residency reads), gq_cpu_gather 13.88 → 13.06, guq IQ3_XXS 57.83 →
  56.38; worse: guq IQ2_S 28.37 → 30.93, Q6_K dense 1-2 rows routed to the new gemv2 19.09 → 20.30, gemv2_132 18.86 →
  20.28 (_t1 variant), Q8_0 rows moved to gemv2_t1 6.71 → 17.56, float4 gg_combine_rows 3.48 → 4.09.
- Refined (main ac9d89f: original gq_gemv2 + routing and gg_combine_rows back; IQ2_S gate / up decoded back to back):
  byte-identical again; route_plan 13.56, cpu_gather 13.03, guq IQ3_XXS 57.60, guq IQ2_S 29.44 (still +3.8 % vs
  base), IQ4_XS guq 308 → 319 (4 launches only), the rest at base. Net estimate ≈ −0.1 ms / token. Open: the remaining
  IQ2_S / IQ4_XS loss (candidates: sapply_b, codebook load hoisted out of the per-expert body, __forceinline__ bodies);
  a served A/B of the refined build was not run yet (GPU paused by the owner).

## L-233 · QSA_G at depth adopted in the bundle (neon #2.1); refined #1 kernels served
- neon audit #2.1 (reopen of L-193 at ≥ 128k): BESPOKE_QSA_G=1 (qsa_score_g, one pass over the block keys) vs the
  per-row kernels, served greedy (sim/dabl.sh qg, seeds 11 / 22): identical text in all four pairs (byte-identical);
  128k 12.36 → 11.80 (−4.5 %), 12.42 → 12.40 (−0.2 %); 256k 13.01 → 12.75 (−2.0 %), 12.80 → 12.70 (−0.8 %) ms/token.
  Never slower; L-193 had −1.4 % at 8k / 32k. Now on in configs/shell-vene-gguf.toml (BESPOKE_QSA_G=0: off).
  Not done: #2.1's fp16 block keys, #2.2's qsa_select_core rewrite.
- Refined #1 build (vfc-neon2) vs base (vfc-b5a8cf0), served greedy (sim/dabl.sh k2): 8k same text −1.4 / +2.7 %;
  32k s22 same text −3.4 %, s11 texts differed (the base binary's own s11 32k text also differed from its k1 run:
  run-to-run, not the kernels). Mean ≈ −1 %, within noise, consistent with ncu (≈ −0.1 ms / token). Kept
  (byte-identical, kernel-level net win).

## L-234 · Cold-256k prefill OOM fix (pend / logits / ng_all drops + prefill ensure_kv)
- calib-race1-oom failed at `prefill.rs:4249` (`ye` 320 MiB in `moe_rows_gg`) on pass 14 (`pos 212,992`) after a cold
  `16384 -> 262144` KV growth (and also on pass 8 of a 131k prompt): `pend` (160 MiB, previous layer's MoE output) and
  `logits` (32 MiB) stayed live across `moe_rows_gg`, and `ng_all` stayed live after the last PLE layer. In addition,
  `prefill_impl` called `ensure_kv` with regrow enabled, causing a wasted `elastic_grow` right before `elastic_shrink`.
- Fix (`4887389`, refined `a828d86`): `drop(pend.take())` right after the micro-batch loop, `drop(logits)` right after
  `route_launch`, drop `ng_all` after the last PLE layer, and `ensure_kv_inner(..., false)` from `prefill_impl`.
  (A first draft that also added `ng_bytes` to `pool_buf` reserve and triggered mid-pass `release_chunks` passed 256k
  at 23,601 MiB peak but evicted ~1,400 base residents — 5,071 vs 6,831 — slowing `dec256k` to 14.03 ms/t; reverted.)
- Gate (`POINTS=8k,256k SEEDS=11 MODE=greedy sim/dabl.sh oomfix3`): cold `16384 -> 262144` completed cleanly
  (`pf256k` 2,771 tok/s, peak 24,049 MiB, 6,831 residents + 398 elastic slots, 1,604 MiB free). Saved as `bin/vfc-oomfix`.

## L-235 · Neon #3 CPU-tier overhaul (bisected on VENE i5-12400F, byte-identical, kept)
- Offline `cpu_gguf_bench` (512 experts, 2/post, 6T pinned `0,2,4,6,8,10`, THP) baseline: `66.2 / 71.2 / 81.8 µs/expert`
  (1/2/3 rows; hard DDR4-3200 floor for 2.08 MiB is ~58 µs/expert).
- Tested and rejected from `neon/opts` draft: 16 KB `SIGNED_IQ3XXS` table + 2-row blocking (`74.2 / 81.1 / 97.0 µs`,
  +12–19 % slower: L1d thrash vs 2 KB `G_IQ3XXS + EVEN_SIGNS`, 18–19 YMM > 16 YMM spills, extra bias ops) and the
  separate-counter scheduler (+2.6 µs at 3 rows vs the original zero-spin single-counter pipeline).
- Kept (100 % bit-exact, zero warnings, toggle `BESPOKE_CPU_FAST=0`): lock-free cache-line-padded `SpinPool`, zero-alloc
  stack doorbell planner + zero-copy `x` slice in `gg_cpu.rs`, thread-local `CpuScratch` + skip unused `s`/rows (`prep`
  −23–30 %), and 2-row L1d-resident `dot2_sb_n1` for `N = 1` inside the original pipeline (`cpu_gguf_bench`:
  `66.2 → 64.4`, `71.1 → 70.7`, `81.8 → 81.1 µs/expert`, identical checksums).
- `sim/dfab.sh` (`vfc-oomfix` vs `vfc-cpu3`): **BYTE-IDENTICAL** (5 files; KL vs BF16 0.151755 unchanged).
- Served greedy A/B (`sim/dabl.sh cpu3`, `8k,128k`, s11, same text): `8k` 10.12 → 10.13 ms/t, `128k` 11.90 → 11.72 ms/t
  (−1.5 %). Saved as `bin/vfc-cpu3`. Kept on.

## L-236 · Neon #2.2 QSA select rewrite (`qsa_select3`, 2-pass bitonic, byte-identical, kept)
- Replaced `qsa_select_core` (4×8-bit radix + uncoalesced strided emit) with `qsa_select_core_v3` (`c725839`, upgraded
  to 2-pass bitonic in `a6372ea`, toggle `BESPOKE_QSA_SEL=2` old vs `3` default):
  - Pass 1: 12-bit top radix (bits 31..20) with coalesced `float4` loads + `__match_any_sync` warp-aggregated SMEM
    atomics.
  - Pass 2 (fast path, `top_cnt <= 3072 && k <= 1024`): single coalesced `float4` sweep gathers all `hi > top12` winners
    into `win[1024]` and all `hi == top12` candidates (`u & 0xfffff`, `idx`) into `cand_u/cand_b[3072]` in static 44 KB
    SMEM — never touches global `scores` again. Resolves bits 19..8, 7..0, ties (reusing `hist[4096]` as `eq_b`), and
    exact ascending block order via parallel SMEM bitonic sort, then emits coalesced `int4`s. Exact coalesced tiled
    fallback for pathological heavy-tie (`top_cnt > 3072`) or `k > 1024`.
- Standalone RTX 3090 microbench (including heavy ties and all-zeros fallback): **100 % BIT-EXACT**, **1.26×–2.91×
  faster** (`128k T=4: 101.4 → 49.4 µs`, `256k T=4: 149.9 → 73.2 µs`, `256k T=64: 222.6 → 76.5 µs`).
- `sim/dfab.sh` (`vfc-cpu3` vs `vfc-qsa4`): **BYTE-IDENTICAL** (5 files; KL vs BF16 0.151755 unchanged).
- Served greedy A/B (`sim/dabl.sh qsa4`, `128k,256k`, seeds 11/22, `vfc-qsa4` `SEL=2` vs `SEL=3`):
  - **Identical text (`same_text=True`) in all 4 pairs** (128k s11/s22, 256k s11/s22), exact same `t/r` and `d/r`.
  - **`dec256k`:** s11 `11.85 → 11.45 ms/t` (**−3.32 %**, `26.60 → 25.72 ms/r`, **−0.88 ms/round**); s22 `12.46 →
    12.12 ms/t` (**−2.72 %**, `27.02 → 26.29 ms/r`, **−0.73 ms/round**). Mean **−3.0 % (−0.81 ms/round)**.
  - **`dec128k`:** s11 `11.36 → 11.73 ms/t` (+0.81 ms/r, jitter), s22 `11.50 → 11.38 ms/t` (−0.27 ms/r).
  - **`pf256k`:** s11 `89.48 → 89.55 s`, s22 `93.82 → 92.50 s` (−1.32 s).
- Saved as `bin/vfc-qsa4`. Kept on by default.

## L-237 · Neon #2.1b fp16 `block_keys` storage (`BESPOKE_QSA_F16=1`, KL-gated, opt-in)
- Upgraded the existing `BESPOKE_QSA_F16=1` numeric probe (`g_qsaf16`) to actual `half` storage across `flashnext.cu`
  (`qsa_bk_store` / `qsa_bk_load4` using coalesced `uint2` loads), `prefill.cu` (`qsa_blocks`, `qsa_score_rows`,
  and vectorized `uint4` 8-half loads directly into `sK` in `qsa_score_tc`), and `flashnext.rs` (`bk_words`,
  `ensure_kv_inner`, checkpoint export/import) (`5ee3d81`). Halves `block_keys` VRAM (384 → 192 MiB at 256k, ~92
  extra elastic expert slots) and halves `qsa_score_*` DRAM read bandwidth.
- **KL gate** (`natural_4097,code_4097`, 8,194 positions, sparse QSA active on positions 2048..4096):
  - `f16=0`: `kl 0.151399`, `p99 3.1302`, `top1 0.9094`, `ear 0.91751`
  - `f16=1`: `kl 0.151939` (`+0.00054`), `p99 3.3769`, `top1 0.9102` (`+0.08 %`), `ear 0.91663`
  - Real fp16 storage (`vfc-qsaf16` `BESPOKE_QSA_F16=1`) vs f32-stored numeric probe (`vfc-qsa4` `BESPOKE_QSA_F16=1`):
    **BYTE-IDENTICAL** on `natural_4097,code_4097`.
- **Served greedy A/B** (`sim/dabl.sh qsaf16`, `128k,256k`, seeds 11/22, `vfc-qsaf16` `F16=0` vs `F16=1`):
  - **`dec128k`:** s11 `11.53 → 10.84 ms/t` (**−5.97 %**, `25.34 → 24.03 ms/r`), s22 `11.62 → 11.08 ms/t`
    (**−4.62 %**, `26.21 → 24.56 ms/r`). Mean **`11.58 → 10.96 ms/t` (−5.3 %)**.
  - **`dec256k`:** s11 `10.98 → 11.32 ms/t` (+3.08 %), s22 `12.35 → 11.55 ms/t` (**−6.49 %**). Mean **`11.67 → 11.44 ms/t` (−2.0 %)**.
  - **`pf128k`/`pf256k`:** neutral (−0.6..+0.8 %). Peak VRAM `24,291 → 24,259 MiB` (freed 192 MiB absorbed by elastic slots).
  - Note: greedy text/draft lengths differed slightly (`d/r` `1.58/1.63 → 1.49` at 128k, `1.74/1.52 → 1.76` at 256k) due
    to fp16 boundary-block rounding + extra elastic slots.
- Saved as `bin/vfc-qsaf16`. Default on (`BESPOKE_QSA_F16=0`: f32) and added to `configs/shell-vene-gguf.toml` (owner).

## L-238 · Neon #7 deferred GDN commit REJECTED (slower: 32 vs 1,152 CTAs + spills); `gdn_rows` 13→3 barrier cut KEPT
- Implemented both pieces of Priority #4 (`d28e0ec`):
  1. `gdn_rows` barrier cut: fused `q`/`k` 4-warp reduction + double-buffered `part_o[2][4]` + hoisted `-expf(alog)` /
     `rsqrtf(dk)` (13 → 3 `__syncthreads()`/token, bit-identical). `sim/dfab.sh` vs `vfc-qsaf16`: **BYTE-IDENTICAL**
     (5 files, KL 0.151755 unchanged).
  2. Deferred GDN `S` commit (`BESPOKE_GDN_DEFER=1`, double-buffered `g_terms` banks + `prm[6]` defer count): passed
     `gpu-spec-eval` **64/64 identical tokens (`plain == speculative`)** — 100 % bit-exact.
- **Measured (`gpu-spec-eval` + `sim/dabl.sh gdndefer`, `8k,128k`, s11/s22, `DEFER=0` vs `1`):**
  - `DEFER=1` was **consistently SLOWER**: `dec8k` `9.41 → 10.04` (+0.97 ms/r) and `9.48 → 10.07 ms/t` (+0.88 ms/r,
    same text); `dec128k` `11.00 → 11.98` and `11.35 → 12.09 ms/t` (+1.85–2.35 ms/r); `gpu-spec-eval` `verify`
    `20.0 → 20.9 ms` while `rollback + MTP fill` was ALREADY only **`0.1 ms`** with `DEFER=0`!
  - **Root cause (`cuobjdump -res-usage`):** `gdn_commit` runs at `grid=(32, 36) = 1,152 CTAs` with `REG:40, STACK:80`
    (100 % of 82 SMs, saturating 900 GB/s HBM, ~0.16 ms total). Moving the 75.5 MB `S` write into `gdn_rows` ran it
    across 36 sequential `grid=(32, 1)` waves (only 39 % of SMs!) AND pushed `gdn_rows` to **`REG:255, STACK:112`**
    (spilling `st[128]` to local memory!).
- **Decision:** Reverted deferred `S` commit; kept only the clean `gdn_rows` 13→3 barrier cut. Moving directly to #5
  Graph Hygiene.

## L-239 · Neon #5 Graph Hygiene + `gdn_rows` barrier cut (byte-identical, +62 base resident experts, kept)
- Implemented all four #5 Graph Hygiene items (`3069fff`) on top of the `gdn_rows` 13→3 barrier cut (`1399832`):
  1. Wired already-allocated `.mlp.gate_sg.weight` (513 rows) into `moe_gq` (`gq_route_plan` `ld`, `gg_combine_rows`
     `sg_stride`/`sg_off`) and prefill (`bf_pair_rows` + `gg_split_gate_sg`), and dropped the 48 duplicate main-layer
     `.mlp.gate.weight` / `.mlp.shared_expert_gate.weight` tensors at load time (**−48 `shared_expert_gate` launches/round**
     + **~120 MiB VRAM freed → +62 permanent base expert cache slots**, `8,382 → 8,444`). Toggle `BESPOKE_GQ_GATE_SG=0`.
  2. Fixed dead `gq_quantize` in `lins()` for `mmvq_ok` (`Q6_K`) tensors and added `lins_with_q` to share `moe_gq`'s
     `(&xq, &xd)` with `shared_expert.{gate,up}_proj` (**−48 `gq_quant` launches/round**).
  3. Switched MTP's 3 HC blocks in `mtp_body` to `gated_residual_fused` (`BESPOKE_HC_FUSE=0` off) and skipped dead
     `indexer.index_qk_proj` + `qsa_index` on MTP when `mtp_dense_window() > 0` (`BESPOKE_MTP_SKIP_IX=0` off).
- **Exactness:**
  - GPU-only (`BESPOKE_GQ_CPU=0`, `en_prose_129`) `vfc-qsaf16` vs `vfc-hygiene`: **BYTE-IDENTICAL**.
  - `sim/dfab.sh` (`BESPOKE_GQ_CPU=2`): KL vs BF16 improved `0.151755 → 0.150077` (fewer misses sent to CPU thanks
    to +62 extra base resident experts).
- **Clock-locked `ncu` (`sim/ncutd.sh`, `vfc-qsa4` vs `vfc-hygiene`, `en_prose_129`):**
  - `gdn_rows`: **`12.10 → 11.05 µs/launch` (−8.7 %)** (13 → 3 barriers/token).
  - `gq_quant` launches per MoE layer: **`5.01 → 4.02`** (**−1.00 launch/layer = −48 launches/round**).
  - `gq_route_plan` (`13.59 → 13.51 µs`) & `gg_combine_rows` (`3.46 → 3.47 µs`): zero overhead from merged `gate_sg`.
- **Served greedy A/B** (`sim/dabl.sh hygiene`, `8k,128k,256k`, s11, `vfc-qsa4` vs `vfc-hygiene`):
  - `dec8k`: `23.52 → 23.21 ms/r` (**−0.32 ms/r**); `dec128k`: `23.79 → 24.21 ms/r` (+0.05 extra `d/r` on shifted
    greedy text from +62 residents); `dec256k`: **`12.08 → 11.59 ms/t` (−4.1 %, `25.77 → 25.57 ms/r`)**.
- Saved as `bin/vfc-hygiene`. Kept on by default.

## L-240 · Neon #6 `gq_moe_guq` MLP fix (`IQ3_XXS` −3.5 %) + `g15` head-to-head gate vs Strata
- **#6 `gq_moe_guq` fix (`035eb64`, `bin/vfc-guqfix`):**
  - Clock-locked `ncu` between `vfc-b5a8cf0` (pre-L-232) and `vfc-hygiene` showed `gq_moe_guq_iq3_xxs_1_lb3` had
    regressed `+2.9 %` (`18.00 → 18.52 µs`) because L-232 reused a single `w[8]` array for non-`IQ2_S` types (saving
    zero occupancy since `__launch_bounds__(512, 3)` already caps registers at `REG:40, STACK:0`, while serializing
    `grow` and `urow` memory fetches) and double-inlined `gq_moe_guq_body_u` across `phase >= 16` and `else`.
  - Restored back-to-back `wg[8], wu[8]` decoding for all types in `gq_moe_gu` / `gq_moe_guq` and deduplicated the
    `phase >= 16` / `else` loop into one inlined body.
  - GPU-only (`BESPOKE_GQ_CPU=0`, `en_prose_129`) vs `vfc-hygiene`: **BYTE-IDENTICAL**.
  - Clock-locked `ncu` (`en_prose_129`, `NL=600`): `gq_moe_guq_iq3_xxs_1_lb3` **`18.52 → 17.87 µs/launch` (−3.5 %,
    faster than pre-L-232's `18.00 µs`)**; total `IQ2_S + IQ3_XXS` `10,825.8 → 10,720.9 µs` (−105 µs).
- **Head-to-head gate `g15` vs Strata (`POINTS=8k,32k,128k,256k sim/gate.sh g15 sampled 1`, seeds 11 & 22):**
  - Base resident expert cache in serving config: **`8,089 → 8,151` slots (+62 base residents)** + **`+92` elastic
    slots at 256k** from fp16 `block_keys`.
  - **Prefill (tok/s, mean of s11/s22):**
    - `8k`: Strata `1,904` vs Ours **`2,645` (+38.9 %)** (s11 `1891 vs 2552`, s22 `1918 vs 2739`)
    - `32k`: Strata `2,596` vs Ours **`3,052` (+17.6 %)** (s11 `2631 vs 3068`, s22 `2560 vs 3036`)
    - `128k`: Strata `2,543` vs Ours **`2,829` (+11.2 %)** (s11 `2613 vs 2957`, s22 `2474 vs 2700`)
    - `256k`: Strata `2,344` vs Ours **`2,834` (+20.9 %)** (s11 `2381 vs 2885`, s22 `2306 vs 2783`; up from `2,607` in `g14`, **+8.7 % faster**)
  - **Decode sampled (ms/token, mean of s11/s22):**
    - `8k`: Strata `10.08` (`2.22 t/r`, `1.52 d/r`) vs Ours **`10.24`** (`2.51 t/r`, `2.07 d/r`; s11 `10.48`, s22 **`10.00` [+2.1 %]**; improved from `10.50` in `g14`) — **gap −1.6 %**
    - `32k`: Strata `10.20` (`2.20 t/r`, `1.60 d/r`) vs Ours **`10.74`** (`2.43 t/r`, `2.01 d/r`; s11 `10.60`, s22 `10.89`; improved from `10.77` in `g14`) — **gap −5.1 %**
    - `128k`: Strata `11.62` (`1.90 t/r`, `1.35 d/r`) vs Ours **`12.70`** (`2.29 t/r`, `1.83 d/r`; s11 **`12.29` [gap −4.4 %, `1.99 t/r`, `1.61 d/r`, `24.48 ms/r`]**, s22 `13.12` [`2.59 t/r`, `2.04 d/r`, `33.92 ms/r` vs Strata's `1.86 t/r`, `1.21 d/r`]; improved from `12.74` / −10.1 % in `g14`) — **gap −8.5 %**
    - `256k`: Strata `11.73` (`2.16 t/r`, `1.58 d/r`) vs Ours **`11.67`** (`2.34 t/r`, `1.90 d/r`; s11 `11.61`, s22 `11.73`; improved from `12.40` in `g14`, **−5.9 % faster**) — **gap +0.5 % (ahead of Strata)**
