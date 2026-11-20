# Bespoke quantization — design log

Living document, started 2026-11-20 (owner + agent). **This is the single place for the quantization design**: the
constraints we design against, the current planned design, and every decision taken or rejected with its reason.
Studies, probes and measurements live in `docs/quant-study/NN-*.md` and the engine LOGs; this file links to them and
records what they decided.

**Rules for editing**
- Update §4 (current design) whenever a decision changes it; never leave it describing a design we no longer hold.
- Every accepted, rejected or deferred idea gets a row in §6 with its date, reason, evidence and a *reopen if*
  condition. Do not delete rows; mark them superseded.
- Before proposing a quantization idea, search §6. If it was rejected, only reopen it when its *reopen if* holds.
- Numbers in this file carry their source (study, LOG entry, or "estimate").

---

## 1. Goal

Our own weight-quantization method and format for large mixture-of-experts models served on consumer hardware with
much of the expert weight in system RAM. Best quality for the bytes, fast to decode on the GPU **and** on the CPU,
produced locally. One format, three decoders: CUDA (VENE core), Vulkan (CHERRY core), AVX2 (the CPU expert tiers).

The owner's view (2026-11-20): MoE models with significant RAM offload are the future of local inference; the format
is built for that case, not for models that fit in VRAM.

## 2. Context

### 2.1 Machines

| Machine | GPU | CPU | RAM | Role |
|---|---|---|---|---|
| VENE | RTX 3090, 24 GB, sm_86 (f16 MMA, int8 dp4a / IMMA) | i5-12400F, 6P/12T, AVX2 + FMA + F16C + AVX-VNNI | 128 GB DDR4-3200 | serving Flash Next; **all quantizer runs** |
| CHERRY | RX 6900 XT, 16 GB, RDNA2 (packed f16 `v_pk_fma_f16`, `v_dot2_f32_f16`, int8 `v_dot4`; **no matrix cores**) | Ryzen 5 5500, 6C/12T, AVX2 + FMA (**no VNNI**) | 31 GB, mostly used by the owner's apps | serving Sage A1.5 |
| aux1 | 2 × RX 580 (GCN, wave64) | — | — | possible later target |

### 2.2 Models

| Model | Shape | Today's deployment | Notes |
|---|---|---|---|
| Qwen3.8 Flash Next | 48 layers (36 GDN + 12 attention), 512 experts top-10 + shared, hidden 2,560, MTP | VENE: unsloth UD-IQ3_XXS GGUF; experts in VRAM cache + RAM, CPU tier cap 2 | BF16 checkpoint on VENE (336 GB) |
| Sage A1.5 (Qwen3.6-35B-A3B finetune) | 40 layers (30 GDN + 10 attention), 256 experts top-8 + shared, hidden 2,048, MTP | CHERRY: EXL3 4.0bpw (19 GB) — **EXL3 now out of scope** (§6 D-010) | BF16 not on disk (~70 GB); AWQ-INT4 g32 build exists (28.4 GB) |
| Future: GLM 5.3 Flash and similar | larger MoE | — | the design must scale to them on VENE |

### 2.3 How the weights are used at run time (why decode cost matters on both sides)

- **Decode** reads every routed expert's weights once per token (or per verify window of T ≤ 8 rows): bandwidth-bound
  GEMVs on the GPU; on a miss, either a PCIe copy into VRAM or a CPU-tier forward on the host.
- **The CPU tier** computes missed experts in RAM with AVX2 while the GPU continues (VENE: ~145 µs per 2-expert post at
  8k, ~195 µs at 128k; cuda L-221/L-222). Its speed bounds how many misses can avoid PCIe.
- **Prefill** runs batched GEMMs over every expert: weights are unpacked into tiles once per micro-batch.
- **Staging** copies whole experts over PCIe: fewer bytes = faster staging and more experts per GiB of VRAM cache.

## 3. Requirements and targets

Each requirement has an ID used in §6. "Anchor" = a measured number we compare against.

### R1 — Quality per bit (primary)
- **Target:** model KL vs BF16 below today's best at equal bytes, then equal KL at fewer bytes.
- **Anchors:** Flash Next UD-IQ3_XXS: 21-case decode KL 0.131-0.134 (cuda L-138, L-160 era); EXL3 3.18 bpw: 0.165
  (quant-study 01, 08). Per-weight error vs IQ formats: quant-study 07.
- **Gates:** importance-weighted weight error (quick screen, quant-study 07 harness) → model KL on the 21-case decode
  set and the 4-case prefill set → task evals (W1 / benchmarks) for adoption. Weight error alone never adopts a format.

### R2 — GPU decode cost
- **Target:** expert GEMVs at ≥ 85 % of memory bandwidth on the 3090 at T = 1..8 rows (memory-bound, not decode-bound),
  and the same class on RDNA2 via packed f16 / dot4.
- **Anchors:** EXL3 trellis ~5 instructions per weight, expert gate+up at ~50 % of stream bandwidth (compute-bound;
  quant-study 01); IQ / Q-format GEMVs on VENE (cuda L-232 kernel times).
- **Consequence:** unpacking must be a few integer / shuffle ops per weight: byte permutes (`prmt` / `v_perm`) or a
  shared-memory table, no per-weight multiplies or serial bit-streams.

### R3 — CPU decode cost (the RAM-offload requirement)
- **Target:** a CPU-tier expert forward fast enough that raising the CPU share above today's cap 2 pays. On VENE the
  tier is fully hidden behind the GPU's work up to ~50 µs per expert (~90 µs per post) and costs ~0.02 ms per round per
  extra µs beyond (fake-latency sweep, cuda L-168); weight decode must not dominate the dot products.
- **Anchors:** VENE's AVX2 / VNNI GGUF kernels (crates/cpu: IQ2_S, IQ3_XXS, IQ4_NL): 89 µs per expert at 1.75 experts
  per post (cuda L-168, crates/cpu LOG L-002).
- **Consequence:** unpacking by `vpshufb` (16-entry tables) or small gathers; activations quantized to int8 per block
  so dot products run as `pmaddubsw` / `vpdpbusd`. Works without VNNI (CHERRY's Ryzen 5500).

### R4 — Prefill friendliness
- **Target:** unpack to f16 tiles in shared memory / LDS at a rate that keeps the GEMM compute-bound (3090 f16 MMA;
  RDNA2 packed f16).
- **Consequence:** fixed-size blocks with fixed byte offsets; no data-dependent lengths inside a tile.

### R5 — Random access and fixed addresses
- Every block of every tensor at a computable offset: GEMV lanes, prefill tiles, staging copies and the CPU tier all
  address blocks directly. Variable-length coding only inside fixed-size, rate-controlled groups (if at all).

### R6 — Flexibility of allocation
- Bits chosen per tensor kind, per layer and **per expert**, from a small menu of block types sharing one kernel
  family. The allocator, not the format, decides bits.

### R7 — Hot / cold expert awareness
- Allocation and calibration may use routing frequency: hot experts (VRAM-resident, used every few tokens) and cold
  experts (RAM-resident, rarely used) need not share a bit budget. Calibration must cope with rarely routed experts
  (few calibration tokens → ill-conditioned statistics).

### R8 — Locally producible (owner, 2026-11-20)
- Quantizing a huge MoE (Flash Next, GLM 5.3 Flash) must run on VENE: 24 GB VRAM, 128 GB RAM, local disks. Layer-by-layer
  streaming from the BF16 checkpoint; per-layer statistics must fit in RAM; GPU work must fit in 24 GB; wall time
  **GPU budget: ≤ ~6 h of GPU work for the whole quantization of a Flash-Next-class model, preferably less** (owner,
  2026-11-20); CPU / disk-bound stages may run longer. Large statistics may live on VENE NVMe (~1.2 TB free).
- No cloud, no multi-GPU assumptions.

### R9 — A reusable kit (owner's rule, memory "quant kit")
- Statistics, sensitivity measurement, allocator, encoders, bundle assembly and the quality gates are a CLI with docs
  in the repo, reusable for future models and machines — not one-off scripts.

### R10 — Exact, deterministic decoding
- The three decoders produce bit-identical dequantized values (tested against a reference decoder); no float atomics
  in reductions (engine SPEC rule).

### R11 — Rotation cost bounded
- Any incoherence transform must cost less at run time than it buys in quality: no per-expert rotation launches
  (EXL3's per-expert sign vectors cost ~450 small launches and +2.0 ms per round on VENE; quant-study 01).

### R12 — Size budget per deployment
- The format is judged at deployment sizes: Flash Next on VENE (experts split VRAM cache / RAM), Sage on CHERRY
  (16 GB VRAM, ~6-10 GB of RAM available), not only at "fits in VRAM".

## 4. Current planned design (v0, 2026-11-20)

Status: **starting point, nothing built or measured yet**. Each component lists what it is, why, and its open
parameters.

**Pipeline shape (owner, 2026-11-20): two stages, both to be optimized.**
- **Stage A — quantization:** allocation (§4.4) → Hadamard rotation (§4.2) → grid / codebooks (§4.1) → GPTQ-style
  calibration (§4.3, §4.3b). Fast, layer-local, gets close.
- **Stage B — piecemeal QAD** (§4.3c): per-expert and per-block distillation from the stage-A result toward the BF16
  model, against drift. Recovers stage A's loss and solves the better-posed (nonlinear, drift-aware) problem.
- The frontier is 2-3 bpw at a tiny KL vs BF16.

### 4.1 Grid (the code values)
- **4-bit class: non-uniform scalar**, a 16-entry codebook per block type (IQ4_NL-like), unpacked with one byte
  shuffle (`prmt` CUDA, `v_perm` AMD, `vpshufb` AVX2). Same unpack cost as linear int4, better quality (R1, R2, R3).
- **2-3-bit class: small lattice codebooks** (IQ3_XXS / IQ2_S-like, 256-1024 entries of 4-8 values, sign bits
  separate), unpacked from a shared-memory / L1 table on GPUs and gathers or `vpshufb` pairs on AVX2 (R2, R3).
- **To test (D-023): learned per-block codebooks** for the 2-3-bit class, as an alternative to fixed lattice grids:
  d = 4, K = 256, signs folded into the entries, one codebook per block of 16-65k weights learned by Hessian-weighted
  k-means (provenance: GPTVQ, Van Baalen et al., Qualcomm AI Research, arXiv 2402.15319; evidence at 235-753B MoE
  scale: MXCode, Microsoft, arXiv 2611.00403). Same kernel shape as IQ3_XXS; compare at equal bytes (codebook
  overhead included) against fixed grids, with and without Hadamard. Variant (D-031): **additive small codebooks**
  (AQLM "2×8": two 256 × 8 codebooks per block, weights = A + B, 2 bpw, two lookups + add) vs a single d4 / K256
  codebook at equal bits. Fitting (D-035, LNQ): alternate a closed-form least-squares codebook update (given
  assignments) with cyclic coordinate descent on the assignments; CD beat GPTQ-style assignment at 2 bits.
- **Higher classes** for sensitive tensors: 5-6-bit scalar and int8 (the allocator's top rungs).
- Open: codebook values fixed per block type (portable) or per tensor (better fit, costs table loads); scale layout
  and size (IQ4_NL's 0.5 bpw of scales was part of its error — quant-study 07); block size (32 vs 256 with sub-scales).

### 4.2 Incoherence: Hadamard rotation ahead of quantization
- **Implementation (D-029): fold by computational invariance** (QuaRot): one randomized Hadamard on the residual
  stream, folded into all weights that write / read it (norm scales folded first) — free at run time; live
  Hadamards only for the down-projection input (per layer) and the attention output. Learned rotations (D-030) to
  test afterwards.
- Randomized Hadamard transform (random signs + Walsh-Hadamard) on the input dimension before quantizing; the
  inverse is applied to activations at run time (fast WHT, fused into the neighbouring norm / quant kernel) (R1).
- **Shared per layer for experts** (quant-study 01 Q1): one sign vector for all experts' gate / up inputs, one for
  all down outputs — rotations once per layer, not per expert (R11).
- Open: block-diagonal (e.g. 128 / 256) vs full-dimension transforms; whether down projections need an output-side
  rotation; interaction with the CPU tier (the CPU must rotate its input rows too — cheap, O(n log n)).

### 4.3 Calibration: GPTQ-style error compensation
- Column-by-column quantization with second-order error feedback from a calibration Hessian (X Xᵀ), on the chosen
  grid (GPTQ is grid-agnostic) (R1). **For codebook grids (lattice or learned, d = 4 / 8) the vector form, BlockLDLQ
  (QuIP#, D-032): whole groups chosen at once, error fed back block by block via an LDL decomposition of the Hessian.**
  Plain column-wise GPTQ only for scalar grids.
- **End-loss-guided Hessian (GuidedQuant, D-035 — ACCEPTED).** One backward pass of the BF16 model over the
  calibration data records, per token, the squared gradient of the end loss w.r.t. each linear's output, averaged over
  g groups of output channels. The Hessian becomes **Xᵀ·diag(s)·X** in place of XᵀX; GPTQ / BlockLDLQ run unchanged.
  Start with g = 1 (one weight per token per linear: "how much the end loss cares about this layer at this token");
  g > 1 helped only at 2 bits in the paper. Storage is tiny (scalars per token per linear), quantization cost equals
  GPTQ's. Cost: the backward pass, streamed layer by layer like the input recording (forward stores the residual
  stream at block boundaries, backward one layer at a time) — roughly doubles recording, R8-compatible. MoE: an
  expert's linears only see its routed tokens' weights. **Clip per-token weights at the 99th percentile** before
  building Hessians (REAL-Q, D-037: deep-layer gradient outliers reach 10¹⁰-10¹² × the median and collapse H toward
  rank 1). **Gradients: real Fisher** (log-prob of a token sampled from
  the BF16 model's own output, which is the KL's Hessian — D-036), not the paper's true-label empirical Fisher.
- **Next step up, to test (D-036): "YAQA-1".** From the same single backward pass also accumulate an output-side
  Hessian H_O = E[dyᵀdy · (x H₁ xᵀ)] (H₁ = forward-only GPTQ Hessian, already recorded); H_I is the GuidedQuant one
  above. Round with YAQA's Kronecker rounder (LDLQ plus output-side feedback, m + n steps, ~2× LDLQ; block-LDL form
  for codebook grids). Cost ~1.2× GuidedQuant. Full YAQA (3 power-iteration rounds or Sketch B) is out on cost.
  Hessians (H_I + H_O, fp32, lower triangle) ~1 TB for Flash Next — kept on VENE NVMe, streamed per layer.
- Calibration data: our own corpus mix (code / prose / chat / tool calls), the same text classes the engines serve.
- Rarely routed experts: **router-weighted coverage (adopted, D-042, MACaQ's MoE default):** experts that hard routing
  rarely hits also accumulate Hessian statistics from tokens where they scored high but were not picked, weighted by
  router probability. Hessian damping / a per-layer pooled prior remain the fallback (R7).
- **Stage-A polish, to test (D-042): Flip-Refinement** (MACaQ) after GPTQ / YAQA-1 — per output row, evaluate moving
  each code to an adjacent grid value with closed-form gain 2Δg − Δ²H_jj (g = H r), accept the best positive move per
  row, update g incrementally, repeat (~128-512 iterations; rows parallel). Works with any Hessian (GuidedQuant-
  weighted included); for codebook grids "adjacent" = the few nearest alternative codewords. Same family as LNQ's
  coordinate descent (D-035).
- **To test (D-019): norm-preserving block scales inside the loop** ("Spherical GPTQ", provenance: van der Ouderaa et
  al., *Leech Lattice Vector Quantization for Efficient LLM Compression*, Qualcomm AI Research, arXiv 2603.11021,
  §3.3 and App. B / I). After quantizing a block, set its scale so the block keeps its original norm (or to the
  least-squares best scale), then compute the GPTQ error from that rescaled block. Our blocks already carry a scale (the
  "gain"), so this only changes how the quantizer picks it. Measure: weight error and KL with vs without, with and
  without Hadamard, at 2, 3 and 4 bits.
- Open: Hessian size and storage on VENE (Flash Next: 2,560² f32 = 26 MB per input Hessian; gate / up share one per
  expert; 512 experts → ~13 GB per layer in RAM — fits R8, to be confirmed); act-order (off by default: it permutes
  columns and complicates kernels).

### 4.3b Sensitive input channels in high precision (to test, D-021)
- Provenance: Li et al., *HADVQ: Hessian Aware Directional Vector Quantization*, arXiv 2611.22721, §3.2 (the paper
  itself is rejected as a format, D-020). Score each input channel by H_jj · ‖W[:, j]‖² and keep the top ~1 % out of
  the quantized blocks.
- Layout that keeps R5 (fixed addresses): W ≈ W_q + W_s, where W_q is the normal block-quantized tensor with those
  columns zeroed and W_s is a small dense side matrix (rows × ~1 % columns) plus the column indices; at run time one
  extra small GEMV over the gathered input channels, fused into the main kernel's epilogue.
- Interaction with Hadamard (D-006): rotation spreads outlier channels, which is partly what this fixes. Options: pick
  channels before rotation and exclude them from it, or test whether the gain survives with rotation at all.
- Side-matrix precision: FP16 / BF16 = 0.16 bpw; per-channel int8 ≈ 0.08 bpw (probably near-lossless); losslessly
  packed BF16 (our entropy-coded pages, quant-study 05 / 06) ≈ 0.11 bpw. Lossless packing saves only ~0.05 bpw
  (~1.5 % of a 3-bpw expert) and adds entropy decoding on the hot path, so it earns its place only if int8 measurably
  hurts; measure all three.

### 4.3c Expert- and block-wise distillation ("piecemeal QAD", D-024 — very promising, potentially expensive)
Provenance: TVQ (Prutianova et al., Huawei, arXiv 2610.41822) for straight-through block training; the block-
reconstruction family (AdaRound, Nagel et al. 2020; BRECQ, Li et al. 2021; OmniQuant, Shao et al. 2023; EfficientQAT,
Chen et al. 2024); asymmetric calibration (GPTAQ / "GPTQ v2", 2025). Shaped in the owner discussion of 2026-11-20.

Plan (all steps layer-local, R8):
1. **Record inputs once per layer.** Run calibration text through the model one layer at a time, keeping every
   token's hidden state for the current layer only (Flash Next: ~5 KB per token; 10M tokens ≈ 50 GB RAM per layer,
   fits VENE). Record **two streams**: the BF16 model's and the already-quantized model's. Cost: one forward pass of
   the active weights per stream (minutes to an hour).
2. **Exact routing from the router.** Apply the layer's router to the recorded states: each expert's exact routed
   tokens and their gate weights. At 10M tokens the average Flash Next expert gets ~200k tokens, a rare one ~10-20k.
3. **Initialize from GPTQ** (with Hadamard, §4.2-4.3): the refinement starts from a good layer-wise solution.
4. **Per-expert distillation against drift (asymmetric target).** Train the quantized expert on its quantized-stream
   inputs to reproduce the BF16 expert's output on the BF16-stream inputs; loss weighted by gate weight. Whole expert
   at once (gate, up, SwiGLU, down), which GPTQ's per-linear objective cannot see. Experts are independent: parallel.
5. **What is trained:** the rounding decisions — four candidates to test: straight-through (TVQ), AdaRound-style soft
   rounding (per-weight up / down variable annealed to hard), softened quantization (CAT-Q, D-028: a smooth
   staircase over the grid whose sharpness is annealed from identity to hard rounding, hard for the last ~20 %), and
   VQRound (D-033: AdaRound's per-weight rounding matrix represented by a 4,096 × 8 shared codebook, ~0.1 % of the
   trainable parameters, initialized from GPTQ's rounding — the memory-cheap way to run AdaRound; scalar grids only
   as published) and the continuous parameters: block scales (incl. D-019's norm-preserving choice) and per-block codebook
   values if D-023 is adopted.
6. **Over-fitting guards:** a held-out token split per expert for early stopping; a weight-fidelity term
   (stay near BF16) that dominates for the cold tail, which also gets few bits (§4.4).
7. **Block pass:** a short pass over the whole transformer block (attention + router + MoE) matching the BF16 block
   output from quantized-stream inputs, to catch interactions per-expert matching misses.
   **Caution (DiscQuant, D-034):** purely local reconstruction losses lost clearly to end-to-end KL on the same
   rounder (Phi-3 W3.25 GSM8k: KL 64.9 %, per-linear L2 60.1 %, per-layer L2 54.1 %; a 50/50 KL + per-linear mix
   63.9 %). So stage B needs a global signal, not only local matching. Wanted: a global measure cheaper than full
   KL (open question 9). **Adopted (D-037, REAL-Q's aggregated block-output Fisher):** per block, one d × d matrix
   F = E[g gᵀ] (g = real-Fisher gradient at the block output; 2,560² fp32 = 26 MB per block, ~1.3 GB for Flash Next),
   accumulated in the same backward pass as §4.3's GuidedQuant weights. Because the MoE is the block's last
   sub-layer, an expert's output error reaches the block output as gate × Δy_e, so the **per-expert loss is
   g_e² · Δy_eᵀ F Δy_e** — channel coupling kept, still local and parallel. The block pass (step 7) uses Δyᵀ F Δy at
   the block output. GuidedQuant's per-token diagonal weighting is **not** used as a training loss (REAL-Q Fig. 3: its
   gradient has ~0 cosine with the true KL gradient, vs ~0.4-0.6 for F); variant to test: s_t · F (token weight
   times F). Known weakness: alignment is lower on SwiGLU FFN linears (our experts) — keep the block pass.
8. **Router: frozen by default (D-026).** Measure routing agreement per layer (BF16 stream vs quantized stream). Only
   if upstream drift measurably flips routing may the router be re-fit, and then only to reproduce the BF16 block's
   outputs (distillation, never a task loss), with a penalty for straying from BF16 routing and an expert-load check
   before / after. Experts that quantize badly get more bits (§4.4), not less traffic.

Feasibility test first: one Flash Next layer — wall time, peak VRAM / RAM, block-output error vs GPTQ alone; then KL on
a few layers. Expected gain (literature): clear over GPTQ at 2-3 bpw, modest at 4 bpw.

### 4.4 Allocation: bits per tensor and per expert by measured sensitivity
- Measure each tensor kind's KL-per-bit sensitivity (per layer, per projection); choose block types under a byte budget
  by a greedy / Lagrangian allocator (R6). UD-IQ3_XXS's allocation is the baseline to beat (quant-study 08: its
  allocation, not its coder, is why it beats EXL3 3.18 on KL).
- **Routing-frequency weighting** (R7): an expert's quality contribution scales with how often it is routed; cold
  experts get fewer bits, hot experts more. Frequencies from the calibration run (and VENE's routing traces).
- Deployment-aware budgets (R12): the allocator targets "bytes in VRAM + bytes in RAM" splits per machine.

### 4.5 Run-time integration
- One block family, three decoders (CUDA, Vulkan, AVX2), one reference decoder in Rust for tests (R10).
- Engines: VENE replaces its GGUF expert kernels; CHERRY's Sage core is rebuilt on this format (EXL3 out).

## 5. Evaluation protocol

**Experiment plan (2026-11-20, owner: Sage first):** [quant-study/10-sage-experiment-plan.md](quant-study/10-sage-experiment-plan.md) — one falsifiable experiment per decision, with kill criteria. Sage BF16: VENE `/mnt/barbara/bespoke/models/Sage-A1.5-bf16`.

1. **Weight-error screen** (minutes, CPU): importance-weighted relative error vs BF16 on sample tensors at equal bits
   (quant-study 07 harness, extended to rotation + GPTQ).
2. **Model KL** (hours, VENE): 21-case decode KL and 4-case prefill KL vs BF16 references, at equal bytes against
   UD-IQ3_XXS (Flash Next) and the AWQ-INT4 / EXL3 builds (Sage).
3. **Kernel cost**: clock-locked GPU kernel times (sim/ncutd.sh class) and CPU-tier per-expert µs (cpu_gguf_bench class),
   vs today's GGUF kernels.
4. **End to end**: served decode / prefill A/B at depth; task evals before adopting a bundle.

Every result gets a row in §6 or a note under the component it informs.

## 6. Decision log

Status: **ACCEPTED**, **REJECTED**, **DEFERRED** (good evidence, blocked by a constraint), **OPEN** (to decide).

| ID | Date | Decision | Status | Reason | Evidence | Reopen if |
|---|---|---|---|---|---|---|
| D-001 | 2026-11-20 | Starting design: non-uniform 4-bit + small lattice codebooks at 2-3 bits + Hadamard incoherence + GPTQ-style calibration + per-tensor / per-expert allocation by sensitivity (§4) | ACCEPTED (as starting point) | Best combination against R1-R7 among known techniques; each piece is separable and testable | Conversation 2026-11-20; quant-study 01, 07, 08 | — (superseded by later rows as components are measured) |
| D-002 | 2026-11-20 | Trellis / QTIP coding (EXL3) as the coder | REJECTED | Fails R3: trellis decode is impractical on the CPU tier, and RAM offload makes the CPU tier essential; also costs ~5 instr / weight on the GPU (R2) | Best weight error measured (−36 % vs IQ3_XXS at ~3 bpw, quant-study 07); GPU decode compute-bound (quant-study 01); owner 2026-11-20 | A deployment where the CPU never decodes weights (no offload), or a trellis variant with a cheap AVX2 decode |
| D-003 | 2026-11-20 | Other vector / additive codebooks with large tables (AQLM-style) | REJECTED | Fail R2 / R3: large codebooks and per-weight lookups are slow on both sides | Literature (quant-study 01 research) | A decode design meeting R2 and R3 with measured numbers |
| D-004 | 2026-11-20 | Linear int4 groups (AWQ / GPTQ storage) as the 4-bit grid | REJECTED (as grid) | A 16-entry non-uniform grid costs the same to unpack (one shuffle) and fits weights better; linear int degrades fast below 4 bits | IQ4_NL vs linear at equal cost (GGUF practice); quant-study 07 | Measured: non-uniform no better than linear at equal scale bytes |
| D-005 | 2026-11-20 | GPTQ-style error-feedback calibration | ACCEPTED | Grid-agnostic; most of GPTQ / AWQ's quality comes from calibration, not from their storage | Literature; to be measured in §5.1. Vector grids use BlockLDLQ (D-032) | Measured no gain over RTN + good scales on our grids |
| D-006 | 2026-11-20 | Hadamard incoherence, shared per layer for experts | ACCEPTED (pending measurement) | Large quality gain at 3-4 bits (half of why EXL3 is good) at an O(n log n) cost; sharing per layer keeps launches flat (R11) | quant-study 01 (rotation cost, Q1 shared signs); literature (QuIP#, QuaRot) | Measured gain < its run-time cost, or CPU-side rotation too slow |
| D-007 | 2026-11-20 | Variable-length entropy coding of quantized weights | DEFERRED | ~0.2 bits per weight better than IQ formats (−22..−28 % error at 2.5-3 bpw) but variable lengths conflict with R5 and slow R2 / R3 | quant-study 07 (rate-controlled fixed groups keep ~2/3 of the gain). Cheap partial entropy code to remember (D-027, BITCOS): a skewed symbol stored as a bitmap plus the rest compacted, unpacked with pdep (fast on Zen 3+ / recent Intel); small win on our less skewed 2-4-bit grids | Rate-controlled fixed-size groups decode within R2 / R3 targets (measure) |
| D-008 | 2026-11-20 | Lossless packing of the BF16 parts of a quantized bundle (DFloat11 / our Huffman pages) as a size lever | REJECTED (for weights of quantized bundles) | ~30 % of a small share: e.g. Sage AWQ's BF16 parts 3.45 GB → ~2.4 GB (~1 GB saved of ~25 GB); adds entropy decoding on hot tensors | quant-study 05 / 06; Sage AWQ config (conversation 2026-11-20) | A bundle where BF16 tensors are a large share; tables that must stay lossless (the n-gram table) keep it (cuda L-186 / L-191) |
| D-009 | 2026-11-20 | Allocation by measured sensitivity (UD lineage) | ACCEPTED | UD-IQ3_XXS beats EXL3 3.18 on KL (0.131 vs 0.166) at equal size despite the worse coder: allocation matters as much as coding | quant-study 08 | — |
| D-010 | 2026-11-20 | EXL3 for Sage A1.5 on CHERRY | REJECTED (supersedes SAGE-CORE-PLAN decision 2) | CPU-tier decode (R3) | Owner 2026-11-20 | Same as D-002 |
| D-011 | 2026-11-20 | Routing-frequency-aware bits (hot / cold experts) | ACCEPTED (as a target, unmeasured) | Quality cost scales with usage; cold experts sit in RAM where bytes cost bandwidth | Reasoning; no measurement yet | Measured: frequency weighting gains nothing over sensitivity alone |
| D-012 | 2026-11-20 | Use the published Sage-A1.5-AWQ-INT4 (g32, asymmetric, BF16 layer 0/39 experts and shared experts, 28.4 GB) as Sage's deployment format | REJECTED (as format); kept as a quality reference | Too large for CHERRY (~half the experts off VRAM, 10+ GB of RAM); linear int4 (D-004) | HF config, conversation 2026-11-20 | Needed as an interim Sage bundle before our format exists |
| D-013 | 2026-11-20 | Quantizer runs locally on VENE only | ACCEPTED (constraint) | Owner 2026-11-20 (R8) | — | Owner changes the constraint |
| D-014 | 2026-11-20 | DynaExq (arXiv 2511.15015): two precisions per expert in host RAM (high + low), hot experts high-precision in VRAM, all others low-precision in VRAM, promoted / demoted at run time by EMA hotness | REJECTED | RAM grows by the low copy (INT4 + INT2 ≈ 1.5×; RAM is our binding constraint); needs every expert's low copy to fit in VRAM; cold experts permanently lower quality; its "optimizer" is a per-layer top-n heuristic, structurally VENE's expert cache with a low-precision state instead of "not resident" | Paper (Qwen3-80B 73.1 → 77.6 % vs static INT2 at equal memory, RTX A6000 48 GB); owner 2026-11-20 | A deployment where all experts' low copies fit in VRAM and RAM is not the constraint |
| D-015 | 2026-11-20 | Nested ("Matryoshka") bit-plane quantization: the low-bit code is the top bits of the high-bit code, one copy, cold reads fetch only the top planes | OPEN (explore mildly) | Keeps DynaExq's benefit (fewer bytes for cold experts) without a second copy; unknown quality of the truncated code and decode cost of bit planes | Idea from the DynaExq discussion; literature: Matryoshka Quantization. **Counter-evidence (D-025, RRQ):** nested / residual multi-precision representations pay a quality tax at the hot (4-bit) prefix vs a dedicated quant of the same bits (~0.5-1.5 task points); MatGPTQ (MSB slicing) shows the same pattern in RRQ's Table 5 | — |
| D-016 | 2026-11-20 | ExactMoE (arXiv 2608.15383): symmetric int4 g128 RTN on routed experts only, host-resident experts + GPU slot cache + fused grouped kernels | REVIEWED, nothing new | VENE already has host-resident experts, a VRAM slot cache, fused kernels and a CPU tier; its quantizer is weaker than D-004 / D-005. Only confirms: non-expert parts at high precision are cheap | Paper (OLMoE-1B-7B on an L4, 99.2 % of BF16 MC accuracy) | — |
| D-017 | 2026-11-20 | GEMQ (arXiv 2605.23078, ICML 2026): global per-expert bit allocation by an integer LP over loss-increase estimates (MoE-output perturbation × diagonal Fisher of layer-output gradients, routing-weighted), router fine-tuning after quantization, progressive budgets; GPTQ g128 underneath | REJECTED | Fails R8: the importance score needs end-to-end backprop through the full model (191 GB peak GPU memory, 3 × H100 for Mixtral-8x7B; Flash Next is larger); router fine-tuning also needs full forward / backward. Gains are mostly at 1.5-2 bpe and on perplexity; at 2.5 bpe zero-shot is a wash (Mixtral 65.13 vs uniform 65.49) | Paper read in full 2026-11-20 (Tables 1, 4, 17-21) | A streamed (layer-by-layer from disk) backward pass that fits VENE makes the gradient statistics locally producible |
| D-018 | 2026-11-20 | LLVQ (arXiv 2603.11021, Qualcomm): 24-dim Leech-lattice vector quantization, codebook-free (index → vector by shell / class lookup, div / mod unflattening, Golay-constrained signs, permutation unranking), shape-gain + "Spherical GPTQ" | REJECTED (as format) | Fails R2 / R3: branchy integer decode per 24-weight block; the authors' own CUDA kernel is slower than QTIP (itself compute-bound on the 3090); CPU decode worse. Results only at 2 bpw; longer indices / bigger tables at 3-4 bpw | Paper read in full 2026-11-20: best 2-bit quality (Gaussian retention 92 % vs E8 82 %, uniform 69 %; beats QTIP without fine-tuning on Llama / Qwen 4-8B) | A decode within R2 / R3 targets (measured) |
| D-019 | 2026-11-20 | Norm-preserving block scales inside the GPTQ loop ("Spherical GPTQ", from LLVQ arXiv 2603.11021 §3.3, App. B / I): quantize a block, rescale it to the original block norm (or the least-squares scale), then form the GPTQ error from the rescaled block | OPEN (to test, §4.3) | Quantizer-only, zero run-time cost; removes "radial drift" so the residual error is angular, which GPTQ feedback corrects well. Evidence is for 24-dim codes: scalar codes without rotation still collapse there (GPTQ 2-bit, no rotation: wiki ppl 3,411), so it is not expected to replace Hadamard (D-006) | LLVQ Table 5 / 9 (Llama-2 7B, 2 bpw) | — |
| D-020 | 2026-11-20 | HADVQ (arXiv 2611.22721): Hadamard, 8-dim blocks split into direction (E8-shell codebook topped up with data-derived directions, 2^16-2^24 entries) and length (2-bit Lloyd-Max), no GPTQ, top 1 % sensitive input channels in FP16 | REJECTED (as format) | Fails R2 / R3: the codebook is partly data-derived so it must be stored (2^16 x 8 = 1 MB ... 2^24 x 8 = 256 MB), one random gather per 8 weights on GPU and CPU; the authors' implementation is 2-5x slower than FP16 (Qwen3-8B 3.6 vs 16.7 tok/s, A100) | Paper read in full 2026-11-20: competitive without fine-tuning at 2.4-3.4 bpw (Llama-2/3, Qwen3) | A stored-codebook decode within R2 / R3 targets |
| D-021 | 2026-11-20 | Keep the ~1 % most sensitive input channels of each tensor in high precision (from HADVQ §3.2; score s_j = H_jj · ‖W[:, j]‖², H = calibration input second moment), optionally losslessly packed (our entropy-coded pages) | OPEN (to test) | HADVQ ablation at ~2.4 bpw: Qwen3-0.6B wiki ppl 107.7 → 49.4, Qwen3-8B 14.2 → 12.1, random 1 % channels much worse; selection stable across calibration sets (79-92 % overlap). Cost 0.16 bpw at FP16 | HADVQ Table 3, Fig. 4 | — |
| D-022 | 2026-11-20 | MXCode (arXiv 2611.00403, Microsoft): VQ codebooks made FP4-tensor-core native (PostScale / PreScale / PreScale+) | REJECTED (paper; its FP4 angle needs FP4 tensor cores, which neither card has) | Its novelty is FP4 compatibility; the underlying technique is GPTVQ's, kept as D-023 | Paper read in full 2026-11-20 | Hardware with FP4 tensor cores |
| D-023 | 2026-11-20 | Learned per-block VQ codebooks, d = 4, K = 256, signs folded into the entries, Hessian-weighted k-means (GPTVQ lineage: Van Baalen et al., Qualcomm, arXiv 2402.15319; large-scale evidence: MXCode) | OPEN (to test, candidate for the 2-3-bit class) | Same decode shape as our IQ3_XXS kernels (8-bit index → 4 values from a 256-entry table: shared memory on GPU, L1 gather on CPU), but the table is learned per block of 16-65k weights instead of one fixed global grid, and needs no separate sign bits: ~2.06-2.5 bpw. Layer-local calibration (R8 OK) | MXCode Table 2: Qwen3-235B, DeepSeek-R1-671B, GLM-5.2-753B within ~0.2-2.6 points (10-benchmark average) of native FP4 at 4.25-4.5 bpw | — |
| D-024 | 2026-11-20 | TVQ-style block-wise straight-through distillation (Prutianova et al., Huawei, arXiv 2610.41822): latent continuous weights re-quantized every step, gradients passed straight through the rounding, one transformer block at a time trained to match the original block's outputs; format-agnostic (works on any grid / codebook, ours included). In effect piecemeal quantization-aware distillation | OPEN — **very promising, potentially somewhat expensive** (§4.3c) | Gains over layer-wise optimizers (AQLM / QuIP# / QTIP schemes) +0.9-1.5 QA points at 2 bpw; Llama2-70B nearly lossless. For MoE, compute scales with *active* parameters (Flash Next ~6B, Hy4 Flash ~12B): hours-scale on the 3090 by estimate; memory scales with one layer's *total* parameters (Flash Next ~30 GB latent fp32 + Adam per layer): RAM-resident, routed experts streamed per step (~a day of PCIe traffic, estimate). Their stage 2 (end-to-end KL fine-tune of norms / codebooks / head) needs full-model backprop → out under R8. Refined 2026-11-20 into the per-expert / per-block plan of §4.3c: inputs recorded once per layer (~10M tokens fit in RAM), exact routing from the router, so rare experts get 10-20k tokens cheaply; asymmetric target against drift; GPTQ initialization; router frozen (D-026) | Paper read in full 2026-11-20 (Tables 1-4: 54-440 A100-hours for dense Llama2-70B); MoE estimates are back-of-envelope, unmeasured | — |
| D-025 | 2026-11-20 | RRQ (arXiv 2608.04048, Intel): a 2-bit base plus additive 2-bit residual stages, every prefix a usable precision (2 / 4 / 6 / 8 bits) from one checkpoint | REJECTED (paper); recorded as counter-evidence for D-015 | Prefix decode is a sum of separate GEMV passes; at 4 bits (2+2) usually worse than a dedicated 4-bit GPTQ (Qwen3-8B-Base 72.07 vs 73.65 task avg; worse ppl on most models), only competitive at 6-8 bits; the 2-bit base alone is weak unless built with a strong quantizer (SignRoundV2 vs RTN: +2.4 to +10.4 points) | Paper read in full 2026-11-20 (Table 5) | — |
| D-026 | 2026-11-20 | Re-training the router after quantization so it routes around damaged experts (GEMQ §4.2: router fine-tuned on cross-entropy with frozen quantized experts) | REJECTED | It changes the model's behaviour, not its precision: effectively soft-pruning the worst-quantized experts, trained on a task loss (GEMQ: C4 calibration cost GSM8K accuracy). Our target is the BF16 model's behaviour; badly quantizing experts get more bits instead. Router stays frozen; only a drift fit toward BF16 block outputs is allowed, if measured necessary (§4.3c step 8) | GEMQ Tables 3, 5 (FP-logit replay 9.66 → 9.29 vs fine-tune 7.69 at 1.5 bpe: the experts, not the routing decisions, were the problem at that bit-width); owner 2026-11-20 | — |
| D-027 | 2026-11-20 | BITCOS (arXiv 2609.16338, Intel): ternary weights stored as a presence bitmap (1 bit / weight) + compacted signs (1 bit / non-zero), 2 − z bits for zero density z; pdep-based unpack (AVX-512 / AVX2 / Xe2) | REJECTED (paper) | Ternary (~1.5-1.6 bpw) is below our 2-3 bpw frontier and post-training ternary of BF16-trained models loses a lot; the compacted sign stream makes block offsets data-dependent (needs a per-block offset table, R5). Kept as a decode trick under D-007 | Paper read in full 2026-11-20: 29 ternary models, 30-51 % zeros, 1.49-1.67 bpw, decode up to 1.18x CPU / 1.27x GPU | A ternary or zero-heavy tensor class in our allocation |
| D-028 | 2026-11-20 | CAT-Q (arXiv 2606.26650, Intel Labs China): post-training ternarization (~1M calibration tokens) with learnable modulation (per-group shift / scale / threshold) and softened ternarization, sliding-window output reconstruction (SliderQuant) | REJECTED (as format); its softened quantization kept as a stage-B candidate (§4.3c step 5) | Ternary quality is far from our tiny-KL goal (Qwen3-235B-A22B 79.6 → 69.1 zero-shot avg; MoE more sensitive than dense at similar size). Softened quantization: a smooth staircase (sum of tanh steps) whose sharpness grows over training, identity at the start, hard rounding for the last ~20 % (γ = 0.8 best in their ablation); generalizes from 3 levels to any grid | Paper read in full 2026-11-20 (Tables 1, 2, 6, 7, 10) | — |
| D-029 | 2026-11-20 | Rotations folded into the weights by computational invariance (QuaRot, Ashkboos et al., arXiv 2404.00456): the residual stream rotated by one randomized Hadamard Q, Q folded into every weight writing to it and Qᵀ into every weight reading it (norm scales folded into the next linear first); live Hadamards only where nothing can absorb them (expert / FFN down-projection input, attention output) | ACCEPTED (implementation of D-006) | Free at run time for everything that reads the residual stream (q / k / v, GDN input projections, router, experts' gate / up); one live Hadamard per layer for the down input; satisfies R11. Also helps the CPU tier's int8 activations. Cost: per-architecture model surgery — Flash Next's hyper-connection mixers, n-gram / PLE path and MTP head must each fold correctly (check against the model code); 2,560 is not a power of two (needs e.g. H20 ⊗ H128). Not standard elsewhere because its main win is 4-bit activations, groups absorb most weight outliers at 4 bits, and the ecosystem (GGUF, fine-tuning tools) does not support rotated checkpoints — none of which applies to us at 2-3 bits with our own stack | QuaRot paper (W4A4KV4 Llama-2-70B ≈ +0.3 ppl); rotation is standard at 2-3 bits (QuIP#, QTIP / EXL3, SpinQuant) | — |
| D-030 | 2026-11-20 | Learned rotations instead of random Hadamard (SpinQuant, Liu et al. 2024; OstQuant, Hu et al. 2025; FlatQuant, Sun et al. 2024) | OPEN (to test after D-029) | They beat QuaRot's random rotations in their papers; must stay foldable (residual) or cheap (live), and be learned layer-locally to respect R8 | Literature (to read) | — |
| D-031 | 2026-11-20 | AQLM (Egiazarian et al., arXiv 2401.06118): additive quantization — each 8-weight group the sum of M codewords from M learned codebooks; flagship 1×16 (one 65,536 × 8 codebook, 1 MB), beam-search encoding, block fine-tuning | REJECTED (flagship, covered by D-003); 2×8 variant kept under D-023 | 1×16: a random gather from a 1 MB table per 8 weights fails R2 / R3; encoding takes days on an A100 for a 70B dense model (R8). The 2×8 variant (two 256 × 8 codebooks, 4 KB each, weights = A + B) is 2 bpw like D-023's d4 / K256 but spans 65,536 combinations per 8 weights; decode = two small-table lookups + add (shared memory / L1; AQLM shipped CPU kernels for it); encoding needs a pair search (beam), layer-local | AQLM paper | — |
| D-032 | 2026-11-20 | QuIP# (Tseng et al., arXiv 2402.04396): two-sided randomized Hadamard per linear, E8P lattice codebook (256-entry magnitude table + sign bits with parity), BlockLDLQ, residual E8P stages for 3-4 bits, fine-tuning | REVIEWED — known; BlockLDLQ adopted into D-005 | The ancestor of GGUF's IQ formats: its E8P symmetry trick is IQ2_XXS / IQ3_XXS's KSIGNS table, which we already run. Live two-sided rotations are superseded by D-029 (folded). Fine-tuning is covered by stage B (§4.3c). **BlockLDLQ** (GPTQ's error feedback generalized to vector codebooks, block by block via an LDL decomposition of the Hessian) is required whenever the grid is a codebook | QuIP# paper | — |
| D-033 | 2026-11-20 | VQRound (arXiv 2602.02151, ETH Zurich): AdaRound's per-weight soft-rounding matrix (rectified sigmoid, annealed with 1 − \|2h − 1\|^β) reparameterized as a VQ codebook (k = 4,096, d = 8; ~0.07–0.4 % of AdaRound's trainable parameters), Hessian-aware initialization from GPTQ residuals, block-wise or end-to-end with KL loss on 128 samples | TO TEST — rounding candidate for stage B (§4.3c step 5) | Cuts stage B's trainable state / optimizer memory from layer-sized to a few MB per layer (fits in VRAM instead of streaming ~30 GB per Flash Next layer from RAM). Codebook beats low-rank reparameterization because it bounds the worst-case (L∞) per-weight error. Initialization from GPTQ is decisive, matching step 3. Results: ≈ GPTQ at W4; better at W3 (LLaMA2-7B wiki ppl 8.66 → 7.67, 0-shot 56.9 → 59.8); stable at W2 where GPTQ alone collapses; composes with QuaRot. Caveats: published for scalar up / down rounding only — codebook grids (D-003 / D-023) need an adaptation (e.g. soft choice among the nearest few codewords), open; the end-to-end variant fails R8, block-wise is fine | VQRound paper | Measured no gain over plain AdaRound / STE at equal steps, or the codebook adaptation fails |
| D-034 | 2026-11-20 | DiscQuant (Chee et al., arXiv 2501.06417, MSR / Cornell / UW): rounding via discrepancy theory — per-weight x ∈ [0, 1] between down / up grid points, projected SGD on end-to-end KL + linear term c = 1 − 2y (pulls to the nearest vertex), RTN for the few left fractional; scalar grids only; whole model at once, two model copies | REVIEWED — rounder adds nothing over §4.3c candidates; loss ablation adopted as a design caution | Beats GPTQ on plain block-scaled grids at 3-3.5 bpw (Phi-3 W3.25 GSM8k 64 vs 54 %), but with Hadamard it roughly ties GPTQ (Llama-3.1-8B W3 GSM8k 25.4 vs 24.4) — we always rotate. End-to-end with two copies fails R8 (2-4 A100s for 8B). Kept: Table 6 — local L2 losses (per-linear, per-layer) lose to end-to-end KL, so stage B needs a global-loss component (§4.3c step 7, open question 9). Also: calibration data mix moves task scores noticeably (§5) | DiscQuant paper | — |
| D-035 | 2026-11-20 | GuidedQuant (Kim et al., ICML 2025, arXiv 2505.07004, SNU / Google): layer-wise objective weighted by end-loss gradients w.r.t. layer outputs — a block-diagonal (per output channel) Fisher approximation, made tractable by averaging over g output groups; Hessian Xᵀ diag(s) X, drop-in for GPTQ / BlockLDLQ / QTIP. Also LNQ: per-channel non-uniform codebooks, closed-form codebook update + cyclic coordinate descent for assignments | **ACCEPTED** — stage A Hessian (§4.3) and stage B loss weighting (§4.3c); LNQ noted under D-023 | Cheap and grid-agnostic; largest gains at 2-3 bpw, our frontier: Llama-2-7B scalar W2 ppl 23.3 → 8.8, W3 5.89 → 5.55; Llama-3-70B W3 4.57 → 3.90; QTIP W2 6.82 → 6.11, W3 5.38 → 5.28; small at W4; survives later fine-tuning (PV-Tuning). g = 1 gets nearly all of it (Table 13). Gradient storage 5 GiB for 70B at g = 1. New cost: one BF16 backward pass, streamable per layer (R8). LNQ: CD beat GPTQ-style assignment at 2 bits (Table 14) — relevant to D-023's codebook fitting | GuidedQuant paper | No KL gain over plain Hessian on our models at 2-3 bpw |
| D-036 | 2026-11-20 | YAQA (Tseng, Sun, De Sa, Cornell, ICML 2026, arXiv 2505.22988): per-linear Kronecker-factored Hessian H_O ⊗ H_I of the full-model KL (real Fisher), near-optimal by power iteration (Sketch A: tokens independent, per-token x and dy, ~3 rounds; Sketch B: per-sequence weight gradients, one pass); LDLQ generalized with output-side feedback; end-to-end error bound via cosine similarity to the true Hessian | **Full YAQA REJECTED on cost** for Flash Next; **"YAQA-1" TO TEST** (§4.3); real Fisher adopted for D-035 | KL ≈ −30 % vs LDLQ and −15-30 % vs GuidedQuant at 2-3 bpw (Llama-3.1-8B W3, QTIP: LDLQ 0.069, GuidedQuant 0.062, YAQA-B 0.044; W2 0.356 / 0.317 / 0.241; Qwen3-8B W3 0.068 → 0.048); lower KL than Google's Gemma 3 QAT at W4; keeps 10-20 % KL over LDLQ after recovery fine-tuning (complements stage B). Owner's budget: ≤ ~6 h GPU total for the whole quantization, preferably less. VENE estimate for Flash Next (48 L, 512 experts top-10, hidden 2,560, expert ffn 640): ~1M calibration tokens needed (each expert sees ~2 %); ~2 ms / token / pass (fwd + bwd ~36 GFLOP bf16 + expert Hessian updates ~22 GFLOP fp32; TF32 is unstable per the paper); ~35-45 min / pass. GuidedQuant 1 pass ≈ 40 min; YAQA-A experts-only 4-7 passes ≈ 3-5 h (+2-3 h with dense layers: 12-16k output dims make H_O costly); Sketch B ≈ 35 h; plus 1-2 h rounding either way. YAQA-1 (first Sketch-A round in one pass, H_O against H₁) ≈ 1.2× GuidedQuant; how much of YAQA's gain it keeps is unknown (no per-round ablation in the paper) — measure on one layer or on Sage (35B, ~4× cheaper) | YAQA paper; VENE config / disk / RAM check 2026-11-20 | YAQA-1 shows no KL gain over GuidedQuant |
| D-037 | 2026-11-20 | REAL-Q (Zhang et al., PKU / ZTE, arXiv 2609.00049): (1) aggregated block-output Fisher MSE Δyᵀ F Δy, F = E[g gᵀ] per transformer block (real Fisher, full d × d, mean-field over tokens); (2) one Adam step on the unquantized columns after every 128-column GPTQ block against that loss, on quantized-stream inputs, blended over two adjacent blocks (loss sliding window); last block uses true KL via the LM head | **Method REJECTED on cost; aggregated Fisher F ACCEPTED as stage B's loss** (§4.3c); 99th-percentile saliency clipping added to D-035 | KL vs GuidedQuant (QuaRot, per-row INT4, weak quantizer): Qwen3-1.7B −49 %, 4B −43 %, but 8B −7 %, 32B −9 %, Llama-70B −5 % at W4; Qwen3-8B W3 −7 %, W2 −15 % — smaller than YAQA's gain at scale. Cost scales with the count of 128-column blocks: 8.8 GPU-h (Qwen3-8B), 89 GPU-h (Llama-70B) on 96 GB RTX Pro 6000s; Flash Next ≈ 1.1M Adam steps (~45 per expert × 512 × 48), each a fwd + bwd through a block → hundreds of 3090 GPU-hours, ~100× the R8 budget. Kept: their gradient-alignment study (Fig. 3) — F-weighted block-output loss cosine ~0.4-0.6 with the true KL gradient; GuidedQuant's per-token weighted MSE and plain MSE ~0 — so F replaces GuidedQuant weighting as stage B's training loss (GuidedQuant stays as stage A's Hessian). F costs one d² outer product per token per block in the existing backward pass. Weaker alignment on SwiGLU FFN linears | REAL-Q paper | F-weighted per-expert loss no better than plain / GuidedQuant-weighted loss in our stage-B test |
| D-038 | 2026-11-20 | Norm Tweaking (Li et al., Meituan, AAAI 2024, arXiv 2309.02784): after GPTQ per block, freeze the quantized linears and update only LayerNorm / RMSNorm weights so per-channel output mean / variance match the float block (quantized-stream inputs, self-generated calibration text, one iteration per sample) | REVIEWED — **low priority**: optional cheap ablation in stage B's block pass, not a design component; D²Quant reviewed and rejected (D-039) | Mechanically free at run time even with D-029 folding: a new γ′ in the rotated basis is an ordinary RMSNorm weight (RMS is rotation-invariant). But: (1) one norm feeds the router, all 512 experts and the shared expert, so γ′ can only fix common-mode error, not the per-expert error that dominates for us; (2) γ′ moves router inputs (back-door router retraining, D-026) — must fold γ/γ′ into the BF16 router to keep routing exact; (3) gains came from broken baselines (2-bit per-channel GPTQ without rotation: LLaMA-65B LAMBADA 57 → 67 %, LLaMA-7B 12 → 21 %); on OmniQuant at W3 ppl only 6.60 → 6.55; (4) fragile — more than one iteration collapses accuracy (BLOOM-7B: 5 iters 52 %, 50 iters 11 %), suggesting a misaligned loss. Why rotation methods don't do it: they fold γ into the next linear; QuIP# / QTIP / AQLM recovery fine-tuning already trains norms with the other unquantized parameters. If tested: γ′ (and a D²Quant-style mean-shift term) trained under the F loss (D-037) with a held-out guard | Norm Tweaking paper; owner review 2026-11-20 | — |
| D-039 | 2026-11-20 | D²Quant (Yan et al., SJTU / Tencent Hunyuan, arXiv 2602.02546): (1) Deviation-Aware Correction — per-channel mean-shift bias added at the post-attention norm output, fitted on calibration data; (2) Dual-Scale Quantizer — extra per-column scale on down_proj, fitted by alternating closed form / re-quantization, folded into up_proj's per-row scales | **REJECTED (both parts)** — owner: small or no gain, not worth the implementation attention | DAC: Qwen3-8B W2 ablation wiki ppl 14.72 → 14.63, avg acc 53.94 → 54.63; calibration-size sweep noisier than the effect (16 samples worse than baseline); no KL reported. DSQ: avg acc +3.3, MMLU +3.5 at W2 vs per-channel / g128 scales, but with D-029's online Hadamard on down_proj's input the column scale is no longer absorbable (would need a new format element), and its value over our 16-32-weight block scales is unknown. Baselines look weak (their QuaRot GPTQ is worse than plain GPTQ on LLaMA-3-8B: wiki 28.97 vs 17.33); own method unrotated | D²Quant paper; owner review 2026-11-20 | — |
| D-040 | 2026-11-20 | RDQ (Residual Distribution Quantization; found only as a WPS docshare document): Cascaded Error Compensation — sequential calibration on drifted activations, AWQ-style per-channel scales folded into the preceding RMSNorm | REJECTED unread (abstract only) | Norm-folded scales are the family rejected in D-038 / D-039 and conflict with D-029's rotated residual stream; calibrating on drifted (quantized-stream) inputs we already do (§4.3c asymmetric targets); no arXiv / venue source found | Search result 2026-11-20 | — |
| D-041 | 2026-11-20 | FOEM (First-Order Error Matters, AAAI 2026, arXiv 2507.11017): adds a first-order (gradient) compensation term inside the GPTQ loop, since partially quantized + compensated weights are no longer at the optimum | PARKED unread — possibly relevant to stage A, low priority | Cheap in-loop change to GPTQ / LDLQ; reported gains modest (from memory, unverified); likely overlaps GuidedQuant / YAQA-1 Hessians and stage B's retrained rounding. Read only if stage A's baseline needs strengthening before stage B | Search result 2026-11-20 | — |
| D-042 | 2026-11-20 | MACaQ (Muller et al., Huawei Computing Systems Lab, arXiv 2611.10649, Apache-2.0 code huawei-csl/MACaQ): W4A4 MXFP4, strictly per-linear (online per-channel scale + 32-wide block Hadamard on activations, inverse absorbed into weights), Hessian-weighted block-exponent screening, Flip-Refinement coordinate descent from RTN; MoE quantizer with router-weighted coverage for rarely routed experts; MACaQ-R refines codes of existing K-quant GGUFs keeping formats and block scales | **Method REJECTED** (W4A4 / FP4: we are weight-only, no FP4 hardware on 3090 / RX 6900 XT, GGUF path needs their runtime); **Flip-Refinement TO TEST** as stage-A polish; **router-weighted rare-expert coverage ADOPTED** (§4.3) | Fast: 122B MoE in 64 min, 32.5 GB VRAM; better ppl than MR-GPTQ / DuQuant++ / FlatQuant at W4A4; ablation: Flip-Refinement −0.21 Wiki2 ppl on top of rotation + scales (Llama-3-8B). MACaQ-R evidence: Qwen3.6-35B-A3B Unsloth UD-Q4_K_XL KL 0.0157 → 0.0134 (−15 %) at identical size in standard llama.cpp — code-only refinement of an existing quant has real headroom; but MACaQ-R supports only Q4_K / Q5_K / Q6_K (not our UD-IQ3_XXS), and the Flash Next recipe is IQ4_XS ~125 GB on 2 GPUs with their runtime | MACaQ paper + llama.cpp guide, 2026-11-20 | Flip-Refinement no KL gain after GPTQ / YAQA-1 |
| D-043 | 2026-11-20 | FairyFuse (Zuo et al., BMW Group TechWorks / PKU, arXiv 2604.20913): CPU inference engine for Fairy2i complex-ternary models — 16 ternary weights per u32, `pext` → add / sub masks, AVX-512 masked vaddps / vsubps (no multiplies, no LUT), the eight sub-GEMVs of a widely-linear layer fused into one loop | **REJECTED as a kernel**; Fairy2i / iFairy reviewed and rejected (D-044) | Needs AVX-512 masks: VENE i5-12400F (AVX2 + AVX-VNNI) and CHERRY Ryzen 5 5500 (AVX2) have none; on AVX2 it degenerates to blends / vpshufb LUTs / int8 VNNI, which our CPU expert kernels already are. The speedup is bit-width, not multiplication-free arithmetic: LLaMA-2-7B 48-core Xeon 32.4 tok/s × 2.2 GB ≈ 72 GB/s vs llama.cpp Q4_K_M 26.2 tok/s × 4.1 GB ≈ 107 GB/s (llama.cpp uses bandwidth better). GPU comparison (ternary CUDA 130× slower than FP16) reflects a weak kernel. Single dense model. Quality (Wiki2 5.52 vs FP16 5.47 at 2 bpw) is Fairy2i's QAT result | FairyFuse paper; VENE / CHERRY lscpu 2026-11-20 | A target machine gains AVX-512 |
| D-044 | 2026-11-20 | iFairy (Wang et al., PKU, arXiv 2508.05571: complex-valued transformers trained from scratch with weights in {±1, ±i}, 700M / 1.3B, 100B tokens) and Fairy2i (Wang et al., PKU, arXiv 2512.02901: exact widely-linear rewrite y = Ux + W·conj(x) of a real layer, PhaseQuant to {±1, ±i} with per-tensor axis scales = 1 bpw, one residual stage = W2 at 2 bpw, then QAT) | REJECTED | iFairy is a from-scratch architecture, not quantization of an existing model. Fairy2i in real terms: each (u, w) code pair builds a 2 × 2 block over rows (i, i+n) and columns (j, j+m) → a fixed 16-entry 4-D vector quantizer with per-tensor scales (W1), two-stage residual VQ (W2) — dominated by our lattice / learned / additive codebooks with block scales (D-023, D-031, D-032). Its quality comes from **30B-token whole-model QAT** (LLaMA-2-7B, batch 1M tokens; no PTQ results): C4 7.85 vs FP16 6.63, avg acc 62.0 vs 64.7 — far outside R8. Only kept as a yardstick of what massive QAT buys at 2 bpw on a dense 7B (C4 +18 %) | iFairy and Fairy2i papers | — |

## 7. Open questions

1. Block size and scale layout (32 vs 256 with sub-scales; scale precision) — the biggest single knob after the grid.
2. Codebooks fixed per type vs per tensor / per block (D-023 tests learned per-block codebooks).
3. Rotation granularity (block-diagonal 128/256 vs full) and its cost in each decoder.
4. Calibration for rarely routed experts (damping, pooled priors, forced routing).
5. Activation format on the CPU tier (int8 per block, as VENE's tier does) and its error interaction with the grid.
6. Hessian memory and wall time on VENE for Flash Next / GLM-5.3-class models (R8).
7. ~~Where the BF16 Sage checkpoint comes from~~ — downloaded 2026-11-20 (owner): `InternScience/Sage-A1.5` → VENE `/mnt/barbara/bespoke/models/Sage-A1.5-bf16`.
8. Router drift under quantization: how much routing changes per layer at our bit-widths, and whether a local router re-fit (to quantized-stream inputs, regularized toward BF16 routing) helps or merely shifts load (GEMQ saw re-fit routers favour high-bit experts).
9. A global loss cheaper than end-to-end KL for stage B (D-034): **answered by D-037 (aggregated block-output Fisher F)**; remaining: F vs s_t·F, and how close it gets to true KL — KL through the frozen LM head from a layer's output via the remaining BF16 layers (expensive), or a final-hidden-state metric. Compare per-expert vs block vs Fisher-weighted vs KL in §5.

## 8. References

- `docs/quant-study/01-quant-options.md` — EXL3 costs, options ranked, rotation launch counts.
- `docs/quant-study/05-bf16-lossless-packing.md`, `06-lossless-float-ladder.md` — lossless float coding.
- `docs/quant-study/07-entropy-coded-quant-probe.md` — weight-error probe: entropy coding and trellis vs IQ formats.
- `docs/quant-study/08-ud-allocation-better-coder.md` — allocation vs coder; UD vs EXL3 KL.
- `docs/quant-study/09-exl3-quantizer.md` — EXL3 quantizer internals.
- `bespoke-infer/crates/cpu` — today's AVX2 / VNNI GGUF expert kernels (the CPU-tier baseline).
- `docs/KV-QUANT-DESIGN.md` — the KV-cache quantization design log (separate from weights).
- `docs/SAGE-REBUILD.md` (branch sage/core) — the CHERRY core that will consume this format.
