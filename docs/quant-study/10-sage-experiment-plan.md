# 10 · Sage-first experiment plan: verify or falsify each part of the quantization design

Draft 2026-11-20 (owner: test the scheme on Sage first — we want it for CHERRY anyway, and it iterates far faster than
Flash Next). Design under test: [QUANT-DESIGN.md](../QUANT-DESIGN.md) §4 (v0). Every experiment names the decision it
tests (D-nnn), the claim, what result **kills** it, and a rough cost (estimates, to be replaced by measurements).
Results go into QUANT-DESIGN §6 (status / evidence) and this file's result notes.

## 0. Setting

- **Model:** Sage A1.5 (`InternScience/Sage-A1.5`, Qwen3.6-35B-A3B finetune), BF16 on VENE at
  `/mnt/barbara/bespoke/models/Sage-A1.5-bf16` (~72 GB, 14 shards + MTP shard). 40 layers (30 Gated DeltaNet + 10
  attention), hidden 2,048, 256 routed experts top-8 + 1 shared, expert FFN 512, 2 KV heads × 256, vocab 248,320.
  Routed-expert weights ≈ 32 B of ~35 B parameters; ~3 B active per token.
- **Machine:** VENE (3090 24 GB, 128 GB RAM, NVMe). The whole BF16 model fits in RAM; the owner uses VENE as a desktop
  and other engines may run — follow the one-engine / GPU-lock rules, check RAM before loading.
- **Scaling to Flash Next:** Sage has half the experts, ~0.8× the hidden size, ~0.8× the layers, ~0.4× the expert
  parameters. Every timing measured here is also reported as a Flash Next extrapolation against R8 (≤ ~6 h GPU).
- **Primary metric:** KL(BF16 ‖ quantized) on held-out text, at matched **bytes** (bpw incl. scales / codebooks).
  Secondary: per-tensor / per-block output error, top-1 agreement, a few generation checks at the end.

## 1. Infrastructure (needed by everything; build first)

| ID | What | Done when | Cost (est.) |
|---|---|---|---|
| E0.1 | **Layer-streamed fake-quant harness** (PyTorch, part of the quant kit, R9): loads one layer at a time from the safetensors, runs all eval tokens through it, keeps hidden states; any linear's weight can be replaced by a fake-quantized copy (quantize → dequantize) | BF16 harness logits match the HF reference forward on 8 × 2k tokens (KL < 1e-5, top-1 identical) | 1-2 days |
| E0.2 | **Eval set + cached reference:** held-out code / prose / chat / tool-call text, ~64 × 2,048 tokens; BF16 top-k log-probs (k = 64 + tail mass) cached on disk so a candidate's KL needs one quantized forward only | KL of a candidate computed in minutes | hours |
| E0.3 | **Noise floor:** KL of BF16 vs BF16 with a perturbation that should not matter (different chunking / fp32 vs bf16 accumulation of one op), paired per-position bootstrap | floor and its CI known; every later claim is judged against it (QUANT-DESIGN §5) | hours |
| E0.4 | **Calibration corpus** (same text classes, disjoint from E0.2), sizes 0.25 / 1 / 4M tokens | files + token counts | hours |
| E0.5 | **Statistics pass:** layer-streamed forward recording H₁ = XᵀX per linear, then the streamed BF16 backward (real Fisher: sample a token from the model's own output) recording GuidedQuant's per-token weights s_t, YAQA-1's H_O, and REAL-Q's block Fisher F; router-weighted coverage counts per expert | wall time and disk for 1M tokens, extrapolated to Flash Next (R8) | 1-2 days build; run time = a measurement |
| E0.6 | **Format reference implementations** in the kit: RTN quantizers + bit-exact dequantizers for int4 (linear), IQ4_NL-like 16-entry table, IQ3_XXS / E8-lattice-like codebooks, learned d4 / K256 codebooks, additive 2 × 8; exact bpw accounting | each round-trips; bpw matches the packed size | 1-2 days |

## 2. Experiments — fast falsifiers first

Notation: "uniform X" = every quantized tensor in format X (no allocation yet); attention / GDN / shared expert /
router / embeddings kept BF16 in E1-E3 unless stated, so the experts' format is what is measured. One KL run ≈ one
layer-streamed quantized forward over E0.2 (est. 5-15 min).

### E1 · Grid and rotation (stage A with RTN, then GPTQ) — format choices, cheapest to falsify

| ID | Tests | Claim | Kill if | Cost |
|---|---|---|---|---|
| E1.1 | D-006 / D-029 Hadamard | Rotating the expert inputs (shared per layer) lowers KL clearly at 2-4 bpw, for RTN and GPTQ | KL gain within the noise floor at 3 bpw with GPTQ | 6-8 KL runs |
| E1.2 | §4.1 4-bit class | A 16-entry non-uniform table beats linear int4 at equal bytes (≈ 4.25-4.5 bpw) | no gain after Hadamard (Gaussianised weights may favour a fixed Lloyd-Max table — then *keep*, linear loses) | 4 runs |
| E1.3 | §4.1 2-3-bit class | E8 / IQ3_XXS-style lattice beats a 3-bit scalar grid at equal bytes (~3.06 bpw) | scalar within noise | 4 runs |
| E1.4 | D-023 / D-031 | Learned d4 / K256 per-block codebooks (and additive 2 × 8) beat the fixed lattice at equal bytes incl. codebook overhead | no gain, or gain < the codebook bytes would buy as extra bits | 6 runs + codebook fitting time |
| E1.5 | §4.1 open | Scale layout: 32-block scales vs 256-superblocks with sub-scales, at fixed total bpw | — (pick the better; record the curve) | 4 runs |
| E1.6 | R2 / R3 gate | **Decode cost** of each surviving grid: AVX2 µs per expert (VENE i5-12400F, CHERRY Ryzen 5 5500) and CUDA / Vulkan GEMV bandwidth fraction | CPU decode > R3's 50 µs per expert, or GPU < 85 % of bandwidth → drop the grid regardless of KL | microbenchmarks, 1-2 days |

### E2 · Stage A calibration

| ID | Tests | Claim | Kill if | Cost |
|---|---|---|---|---|
| E2.1 | D-005 | GPTQ / BlockLDLQ beats RTN on our grids, most at ≤ 3 bpw | gain within noise at 3 bpw | 4 runs |
| E2.2 | D-035 | GuidedQuant Hessian (g = 1) beats plain XᵀX; sub-checks: real vs empirical Fisher, 99th-percentile clip on / off | no KL gain at 2-3 bpw | 6 runs (statistics from E0.5) |
| E2.3 | D-036 | YAQA-1 (H_O from the same pass + Kronecker rounder) beats GuidedQuant | no gain, or rounder time ≫ 2× LDLQ | 3 runs + rounder build |
| E2.4 | D-042 | Flip-Refinement after GPTQ / YAQA-1 lowers KL | no gain | 2 runs |
| E2.5 | D-019 | Norm-preserving / least-squares block scales inside the loop help | no gain | 2 runs |
| E2.6 | D-042 / R7 | Router-weighted coverage gives rare experts better Hessians than damping / pooling | rarest-decile experts' output error not lower; KL unchanged | per-expert error on held-out tokens, 2 runs |
| E2.7 | D-021 | ~1 % sensitive input channels in a side matrix help *after* Hadamard | gain < what the side matrix's bytes buy as extra bits | 3 runs |
| E2.8 | R8 | Calibration size: KL vs 0.25 / 1 / 4M tokens | — (find the knee; sets the Flash Next token budget) | 3 runs + stats passes |

### E3 · Stage B (piecemeal QAD) — the biggest expected gain and the biggest cost unknown

| ID | Tests | Claim | Kill if | Cost |
|---|---|---|---|---|
| E3.1 | D-024 feasibility | One Sage layer: record both streams, train all 256 experts + block pass; wall time, peak VRAM / RAM, block-output error vs stage A | extrapolated Flash Next stage B > the R8 budget left after stage A, or no block-error gain | 1 layer, hours |
| E3.2 | D-024 asymmetric target | Drift-aware target (quantized-stream inputs → BF16 outputs) beats the symmetric target | within noise | 2 runs on a few layers |
| E3.3 | D-037 loss | g_e² Δyᵀ F Δy beats plain MSE and GuidedQuant-weighted MSE; variant s_t · F | F no better than plain MSE | 3-4 runs |
| E3.4 | D-028 / D-033 rounder | STE vs AdaRound vs softened quantization vs VQRound: KL and memory per layer | (pick the cheapest within noise of the best) | 4 runs |
| E3.5 | §4.3c guards | Held-out early stopping and a weight-fidelity term keep cold experts from over-fitting | cold-expert held-out error rises after training | inspect per-expert curves |
| E3.6 | §4.3c step 7 | The block pass adds over per-expert training | within noise | 2 runs |
| E3.7 | D-026 | Routing agreement BF16 vs quantized stream per layer is high enough that a frozen router is fine | top-8 agreement drops sharply in late layers *and* KL tracks it → reopen a constrained re-fit | measurement only |
| E3.8 | D-024 claim | Stage B recovers more at 2-3 bpw than at 4 bpw | — (record the curve; decides where stage B is worth its time) | 3 runs |
| E3.9 | D-038 (low priority) | Norm-weight re-tuning in the block pass adds anything | within noise → close D-038 | 1 run |

### E4 · Allocation

| ID | Tests | Claim | Kill if | Cost |
|---|---|---|---|---|
| E4.1 | §4.4 | Fisher-predicted per-tensor sensitivity (Δᵀ F Δ, from E0.5) ranks tensors like measured per-tensor KL | rank correlation poor → measure directly (many runs) | a few direct runs to validate |
| E4.2 | R7 | Routing-frequency weighting beats uniform expert bits at equal bytes | within noise | 2 runs |
| E4.3 | §4.4 baseline | Our allocator + format beats a UD-style allocation of the same format at equal bytes (and the existing Sage builds: AWQ-INT4 g32, EXL3 4.0 bpw as references) | no gain over UD-style allocation | 3 runs |

### E5 · End to end

| ID | What |
|---|---|
| E5.1 | Best pipeline at ~2.5 / 3 / 4 bpw expert budgets: KL, top-1, a short generation / tool-call sanity check, vs the AWQ-INT4 and EXL3 4.0 bpw builds at their sizes |
| E5.2 | Total wall time and GPU hours on Sage, extrapolated to Flash Next (R8 verdict) |

## 3. Order

1. E0.1-E0.4, E0.6 (harness, eval, floor, corpus, formats).
2. E1.1-E1.3 with RTN (fast, no statistics needed) → E1.6 microbenchmarks in parallel (kills grids early).
3. E0.5 statistics pass (timed) → E2.1, E2.2 → E1.4, E1.5.
4. **E3.1 stage-B feasibility** as soon as GPTQ works on one layer — it decides whether the expensive half fits R8.
5. E2.3-E2.8, E3.2-E3.8 by expected value; E4; E5.

## 4. Results

(none yet)
