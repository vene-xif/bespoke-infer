# Quant study 01 — what to do about EXL3 (options, ranked, with a plan)

2026-11-14, forked session, read-only. Inputs: this session's GEMV / rotation measurements (cuda LOG L-106 – L-112),
five Haiku research agents (vector / trellis codebooks, fast low-bit GEMV formats, MoE-specific compression,
shared / learned rotations, 2025–26 experimental methods). Agent claims were checked against what we know; corrections
are listed at the end. Nothing here has been run.

## Where EXL3 costs us (measured)

- **Expert GEMVs are decode-compute-bound**: the trellis decode is ~5 instructions per weight (window extract SHF + LOP,
  IMAD hash, IDP4A byte sum, ½ PRMT, ½ HFMA2). Expert gate+up runs at ~50 % of streaming bandwidth; its decode-only
  bracket alone (~50 µs) is above the memory floor (~37 µs). Consequence: ~4 ms per extra verify row.
- **Rotations**: EXL3's incoherence H128 · diag(suh) before and diag(svh) · H128 after every GEMV, with random signs
  per tensor **and per expert** → ~450 small rotation launches per round, +2.0 ms per round vs Strata (2.3 vs 0.36).
- Dense GEMVs: 75–87 % of stream — EXL3 is roughly free there. Prefill: at or ahead of Strata on EXL3-tuned GEMMs.
- Quality: 3.18 bpw → KL vs BF16 ≈ 0.165 (no YaRN) / 0.19 (YaRN, prefill path). 3.68 bpw under test by the main session.

Note: EXL3's `mul1` decode **is** QTIP's 1MAD code family (one multiply, byte sum → ~Gaussian). The literature's
"1–2 instructions per weight" for 1MAD counts the hash only; extraction and packing make our ~5.

## Options, ranked for our setting (quality per byte, decode cost, work)

| # | Option | What it buys | Kernel work | Quantizer work | Risk |
|---|---|---|---|---|---|
| Q1 | **Shared sign vectors per layer for experts** (one suh for all experts' gate/up, one svh for all experts' down) | Expert input rotation once per layer instead of per expert; down outputs summed *before* one output rotation (exact: Σ wₑ·(s ⊙ H yₑ) = s ⊙ H(Σ wₑ yₑ)). Most of the expert share of the +2 ms rotation gap | launch logic only (same GEMV / prefill kernels) | re-quantize experts with fixed per-layer seeds | low: quality expected neutral (signs are random either way) — KL check |
| Q2 | **Usage-frequency bit allocation** across experts (hot experts more bits, cold fewer, same total) | KL at equal bytes (literature: large gains over uniform on skewed routing — QuantMoE-Bench, MC-MoE); smaller cold experts = cheaper PCIe misses | none (KA 1–8 already mixed per tensor) | per-expert bitrate plan from router traces; calibration fix for rare experts | low–med |
| Q3 | **KL-aware rounding (YAQA, Tseng et al. 2025, arXiv 2505.22988)** inside the trellis quantizer | Paper: >30 % lower KL than LDLQ-style rounding at equal bits (Gemma-3; not tested on MoE) | none (same format) | high: full-model KL Hessian sketches (backprop), port into the trellis quantizer | med (compute budget on one 3090 + CPU) |
| Q4 | **QTIP HYB codebook** (trellis + 2^9-entry shared-memory LUT, 2 weights per lookup) for experts | Decode ≈ halved (est. ~2.5 instr / weight) at trellis quality → expert GEMVs bandwidth-bound; c_row ≈ 4 → ~2–2.5 ms | med: swap `decode_mul1_2` for an LDS lookup in gemv15/16 + prefill GEMM + CPU tier | high: our own trellis quantizer for HYB (QTIP repo GPL-3: port the algorithm, don't link) | med |
| Q5 | **4-bit learned-LUT (any4, Meta 2025)** for experts | Bandwidth-bound GEMV (~2–3 instr / weight) | med–high (new format) | med | quality vs trellis at equal bytes unknown; 4.0 bpw = +26 % bytes |
| Q6 | Reference points, no build: measure **Strata's IQ3_S** pack and **ik_llama.cpp KT** types' KL with our harness | Decides whether a non-trellis expert format can match EXL3 per byte | none | none | — |
| — | Research only (not now): shared base + delta experts (D²-MoE, MoBE, ButterflyMoE), E8 lattices (QuIP# E8P, NestQuant), ParoQuant, entropy-coded weights, LQER low-rank correction (adds a GEMV per tensor), BitStack | | | | |
| — | Not doing: expert skipping / pruning at runtime (MC-MoE, EAC-MoE dynamic pruning) and verify-time expert budgets — they change the output (KL-judged approximations, not free speed) | | | | |

Q1–Q3 keep the EXL3 format and every kernel we have; they are "custom EXL3 quants" made with the quant kit. Q4 keeps
the trellis family and our GEMV structure but changes the decode step. Q5 is a new format.

## Plan — biggest win per unit of work first

### Q6 first (one day, GPU only for KL runs): reference KL numbers

KL vs BF16 (same harness, cases and paths as cuda LOG K.6, YaRN on) for: EXL3 3.18 (have: 0.185 decode / 0.193
prefill), EXL3 3.68 (main session), Strata IQ3_S pack (needs a GGUF reader in the KL tool or Strata's own logit
dump — Strata has `--dump`-style tooling? check), and, if cheap, an ik_llama.cpp IQ3_KT quant of the same model.
Output: a KL-per-byte table. If IQ3_S matches EXL3 3.18 at similar bytes, Q5-class formats become attractive; if not,
stay in the trellis family (Q1–Q4).

### Q1 — shared per-layer sign vectors (expected: −1 to −1.5 ms per round; exact algebra at runtime)

1. **Quantizer (quant kit):** exllamav3 draws suh / svh per tensor from its RNG. Patch the kit to pass fixed vectors:
   per layer l, `suh_gu[l]` (2560) used by every expert's gate and up, `svh_dn[l]` (2560) used by every expert's
   down. Keep per-expert svh for gate/up and suh for down (they live inside `moe_mid`, already fused). Re-quantize the
   experts only; dense tensors unchanged.
2. **Engine:**
   - Input: `rot_in_xb` once per layer for the routed rows (x is shared by all experts) → write the fragment
     layout once and point every expert's `xbj` at it (today: one slab per expert, `xbj = xb + j·tiles_k·T·4`). In the
     GEMV kernels this is an index change (stride 0 across experts for gate/up), bit-identical per expert to today's
     arithmetic given the same signs.
   - Output (down): weighted-sum the experts' down partials **before** H128 + svh, then one `rot_out` per row. This
     changes the summation order (H applied after the sum instead of before) → not bit-identical to the per-expert
     version; KL-equal expected (fp32 sums). Gate with KL.
   - Loader: detect "shared-sign" quants (all experts of a layer have identical suh / svh) and enable the path.
3. **Measure:** rotation category per round (nsys), ms per output token, KL vs BF16 (must be within noise of the
   per-expert-sign quant at the same bpw).

### Q2 — usage-frequency bit allocation (expected: KL ↓ at equal size, or size ↓ at equal KL)

1. Router statistics: we already have route traces (`route_trace`, `trace()` in flashnext.rs) — collect expert
   selection counts per layer over the workload corpus (W1–W5 prompts + generations), weighted by router weight.
2. Allocation: solve a knapsack per layer (or globally): minimise Σ_e freq_e · err_e(bits_e) subject to Σ bytes ≤
   budget, with err_e(b) from a quick per-expert proxy (quantize each expert at 2/3/4/5 bpw once, measure output MSE
   on calibration activations — or use the trellis quantizer's own Hessian-weighted error). Constrain the hot set
   (what fits the VRAM cache) separately: its bytes cost VRAM, the cold set's bytes cost host RAM + PCIe.
3. Calibration for rare experts: oversample tokens routed to them (EAQuant's adaptive oversampling idea) so their
   Hessians are not degenerate.
4. Quantize with the plan (exllamav3 per-tensor bitrate), KL vs BF16 vs uniform 3.18 at equal total bytes.

### Q3 — KL-aware rounding (after Q1/Q2 land; biggest quality lever, biggest compute)

Read YAQA's code (Cornell-RelaxML/yaqa-quantization) for: Hessian sketch cost per layer, whether it supports the
QTIP trellis quantizer (same authors: likely), and memory needs for a 120B-param MoE. If feasible on VENE (CPU RAM +
one 3090, multi-day run acceptable), produce a YAQA-rounded EXL3-compatible quant and compare KL at 3.18 bpw.
Combine with Q1 signs and Q2 allocation.

### Q4 — QTIP HYB codebook for experts (only if c_row still dominates after the MTP / fixed-cost work)

1. Spike (no quantizer yet): random HYB-coded tiles in the GEMV harness (`gpu-gemv-bench`) — decode-only and full
   GEMV brackets vs mul1 — to confirm the instruction saving on sm_86 (LDS bank conflicts, 2 KiB LUT per block).
2. If ≥ 1.5× on the expert shape: port the HYB trellis quantizer (algorithm from the QTIP paper; GPL-3 code not
   linked), quantize experts, KL vs mul1 at equal bpw.
3. Kernels: decode variant in gemv15 / gemv16, prefill GEMM (`exl3_gemm2_sw8` decode stage), CPU tier.

### Q5 — only if Q6 shows a non-trellis 4-bit format beats trellis per byte for experts.

## Corrections to the research agents (for the record)

- "QTIP has no per-tensor Hadamard rotations" — wrong: QTIP / QuIP# / EXL3 all use RHT incoherence.
- "QTIP 1MAD = 1–2 instructions per weight, ~2× cheaper than EXL3" — EXL3 mul1 is the same family; the count
  excludes extraction / packing.
- Tables with KL and tok/s for QTIP / QuIP# / AQLM "vs EXL3 ~100 tok/s" — invented; ignore.
- "1024 rotation kernels per layer" — only routed experts (~10 per token, ~25 per verify) are rotated, already batched.
- "YAQA: CPU-only, one forward pass" — wrong: needs full-model KL Hessian sketches (backprop).
- "LQER: zero inference overhead" — adds a low-rank GEMV per tensor.
- "EntroLLM 7–11× compression" — implausible for entropy coding of 3–4-bit weights (~1.2–1.5× typical).
- "Marlin needs int8 activations" — Marlin is W4A16.
- "ik_llama.cpp IQ3_KT is the EXL3 format" — unverified and likely wrong (QTIP-inspired, own generator / layout).
- MoE agent's "40–60 billion bits (~60 MB)" (it is 5–7.5 GB) and "3.8 % accuracy ≈ 0.02 KL" — unit error / invented.
- Expert pruning / verify-time expert budgets labelled "exact" — they change the output.

---

# Round 2 (owner: "research more, existing options excluded") — result: nothing adoptable

Five more agents (2026-11-14): Ampere hardware-native paths, procedural / generated weights, cross-expert redundancy,
nested / adaptive precision, practitioner-measured KLD. Checked verdicts:

| Direction | Best candidates found | Verdict |
|---|---|---|
| Ampere native (2:4 sparse + int4, W4A8 IMMA, binary / ternary retrofit, outlier splits like SpQR) | SparseGPT 2:4 + int4 (~3.25 bpw) | No: 2:4 pruning without retraining costs several ppl on Llama-class models; sparse tensor cores do nothing for GEMV; W4A8 is more bytes + activation error |
| Procedural weights (SeedLM, ShiftAddLLM / BCQ, neural decoders, hypernetworks; "Unweight" is lossless BF16 ≈ 11–12 bits, not 2.5) | SeedLM (Apple, ICLR 2025) | No: reconstruction is LFSR + several MACs per weight (not cheaper than ~5 instr), quality competes with AWQ-class, not trellis |
| Cross-expert redundancy (excluding base + delta) | KBVQ-MoE (arXiv 2602.11184: shared KLT/SVD subspace + VQ residuals; small MoEs only, no code) | Undecided — hinges on expert similarity, which the agent's "cosine 0.95+" claim does not establish (fine-grained experts are usually near-uncorrelated in raw weights). **Measure it** (below) |
| Nested / adaptive precision (MatQuant, any-precision, residual stages, QSpec-style self-drafting, router-weight-dependent bits) | self-draft from a low-bit view of the same weights (exact) | No for us: a self-draft is a full 48-layer forward at reduced bytes, far costlier than the 0.88 ms MTP draft; router-weight precision is approximate with no trustworthy KL data |
| Practitioner KLD | AlphaQ mixed precision on a ~35B-A3B Qwen MoE: KLD 0.138 at 3.0 routed bpw, 0.249 at 2.5 (unverified source details); ik_llama.cpp IQ*_KS / R4 types moving to mainline; Unsloth Dynamic 2.0 recipe search | EXL3 3.18 at ~0.165 is in the same range as the best reported MoE quants near 3 bpw; no head-to-head on our model exists |

## What this leaves: three measurements that decide the direction (cheap, no format work)

1. **Quant loss vs engine loss.** Is our 0.165 KL mostly the quant or our engine's numerics (f16 paths, KV fp16, YaRN,
   fused-kernel orderings)? (a) KL at 3.18 vs 3.68 vs (if possible) ~5 bpw EXL3 on our engine — if KL flattens well above
   zero, the engine floor dominates; (b) the same 3.18 quant through exllamav3's reference forward on the same cases (CPU
   or GPU when free) → KL of the quant alone. If the engine contributes a large share, that is the cheaper quality lever
   than any new format.
2. **Expert similarity on our model** (CPU-only, read-only, ~1 h): for 3–4 layers, stack the 512 BF16 experts' gate /
   up / down; pairwise cosine distribution; singular-value spectrum of the stacked [512 · 640] × 2560 matrix (how much
   energy a shared k-dim subspace captures for k = 64 / 256 / 640). Decides whether any cross-expert scheme (KBVQ-MoE,
   shared codebooks) can work at all.
3. **Strata IQ3_S KL** with our harness (Q6 above), for a non-trellis reference point at similar bytes.

Owner decision pending on running 1–3; nothing else from round 2 is worth building.
