# How EXL3 quants are made (exllamav3 source study)

2026-11-16. Read from `turboderp-org/exllamav3` at **v1.6.7** (commit 8c593e4e, 2026-11-13), source only — nothing
was run. Paths are relative to that repo. Purpose: understand the quantizer for the quantization track
(quant-study 08). Our own decoder (`bespoke-infer/crates/exl3`) uses the same codebook constants.

## 1. Pipeline (`convert.py` → `exllamav3/conversion/convert_model.py`)

Layer by layer over `model.modules`:

1. **Load** the module's BF16 weights (`module.load`, deferred batched reads for MoE).
2. **Capture Hessians** `H = Σ xᵀx` per distinct input, by running the calibration state through the module
   (default 250 rows × 2,048 tokens; `-cd` replaces the bundled corpus with a packed trace). The state comes out of
   the *already-quantized* previous layers, so each layer is calibrated against the real upstream error. MoE models
   (`calibration_all_experts = True`, set for Qwen3.8 Flash Next in `architecture/qwen4_exp.py`) activate **every
   expert** during capture so each expert's down projection sees data; `--moe_affinity_eps` gives each expert its
   own Hessian weighted by its routing weight (`conversion/moe_affinity.py`), otherwise experts share the layer's.
3. **Quantize** every linear of the module (`quantize_exl3`, §2), at the bitrate from the strategy / recipe (§4).
4. **Advance the state** through the quantized module with normal routing; report error / cosine / SQNR vs the
   BF16 reference outputs.

Not trellis-coded: the **MoE router** (`routing_gate` is a `Linear` with `qmap = None`, stored FP16 — the same
BF16 → F16 conversion WORKPLAN Q2 flags in our engine), norms, small vectors. MTP layers: quantized **without
calibration** at `--mtp_bits` (default 4). Vision tower: `--vision_bits` (default 16 = unquantized for most).
N-gram (PLE) table: trellis-coded at `--ngram_bits` (default `--bits` rounded) as **160-long tail-biting rings**,
without calibration — lossy, unlike our pk12. Token embedding: optional (`--embed_bits`, default 16).

## 2. One tensor (`exllamav3/modules/quant/exl3_lib/quantize.py`, `quantize_exl3`, l. 1726)

Weight layout `(in, out)` row-major; tiles are 16 × 16.

1. **Hessian prep** (`finalize_capture_H`, l. 1077): `H /= count`; damping `H += 0.025 · mean(diag H) · I`
   (`sigma_reg`); random **input sign flips** `su ∈ {±1}`; `H ← Had₁₂₈ · S · H · S · Had₁₂₈` (blockwise 128-wide
   Hadamard, both sides); **block LDL** with 16 × 16 blocks (`block_ldl`, l. 547: Cholesky, each column block
   multiplied by its diagonal block's inverse → unit block-lower-triangular `L`; the Cholesky retries with more
   damping on failure). With `scaled_hessian` (the default) `L` is refactored per tensor with its input scales folded
   in (`scaled_ldl`).
2. **Regularize** (`regularize`, l. 1454) — make the weight look i.i.d. Gaussian:
   - output-channel scales = block RMS of each output column (normalized to mean 1), folded into `sv` — skipped
     ("auto") for gate / up projections when calibration shows their most sensitive output channels are the
     largest ones (`out_scales_ratio`), or taken from an output-side Hessian diagonal (YAQA mode);
   - random output sign flips `sv`, then `W /= sv`, **output Hadamard** (128-blocks);
   - input-channel scales = row RMS, divided by the codebook scale (1.2437), folded into `su`; `W /= su`, **input
     Hadamard**;
   - **global scale** `g`: test-quantize a sample of tiles (a wrapped diagonal plus the highest- and lowest-RMS tiles)
     over a coarse grid 0.1–1.9 then a fine grid ± 0.15 with a parabolic fit (`g_scale_search_batch`, l. 1245).
3. **LDLQ** (`ldlq`, l. 625): blocks of 16 input rows from the **last to the first**; each block's target is
   `W[rows] + Lᵀ · (W − Q)[later rows]` (error feedback through the Hessian's LDL factor, QuIP#-style); its 16 × 16
   tiles (permuted to tensor-core order) are trellis-coded (§3); errors accumulate in a product cache per 128-row
   span. Optional two-sided LDLQ with an output-side Hessian (`ldlq_2hess`, `--hessians`).
4. **Undo the transforms** on the quantized weight (Hadamards, `su`, `sv`).
5. **Refit scales** (`refit_scales`, l. 1640): holding the trellis fixed, refit the stored FP16 `suh` / `svh` in the
   Hessian metric — closed form per output column, a small linear solve per input row, alternated twice. Free at
   inference.
6. **Proxy error** reported: `tr(E H Eᵀ) / tr(W H Wᵀ)` (error at the layer output over the calibration rows).
7. **Stored tensors**: `suh` [in] F16, `svh` [out] F16, `trellis` [in/16, out/16, 16·K] int16 (16·K words per
   256-weight tile), and a codebook marker (`mul1` / `mcg`; none = 3INST). Exactly what our 3.18 checkpoint holds
   (`*.suh`, `*.svh`, `*.mul1`, `*.trellis` [160, 40, 48] for a 3-bit 2560 × 640 expert).

## 3. The trellis code (`exllamav3_ext/quant/quantize_tiles_kernel.cuh`, `codebook.cuh`)

- **State:** 16 bits. Each weight shifts **K new bits** into the state (`state = (new_K_bits << (16−K)) |
  (prev >> K)`), so a tile of 256 weights costs exactly 256·K bits — fixed rate. **Tail-biting:** the start state
  equals the end state; the kernel runs the Viterbi twice, the second time rolled by half a tile with the start
  state pinned.
- **Codebook = a function of the state, no table** (`decode_3inst`, `codebook.cuh`):
  - `mul1` (default, required for half-integer K and the fast int8-GEMV / CPU paths): `x = state · 0x83DCD12D`;
    value = (sum of x's 4 bytes − 510) / 147.7 — a sum of four uniform bytes ≈ Gaussian (Irwin–Hall). One multiply +
    `dp4a` + one FMA to decode.
  - `mcg`: `state · 0xCBAC1FED`, then a lop3 that turns the product into two f16 halves, summed.
  - `3inst`: an LCG step (`·89226354 + 64248484`) + the same lop3 trick (QTIP's 3-instruction code).
- **Encoder = Viterbi over 65,536 states per weight** (one CUDA block per tile, 512 threads): for each state, the
  squared error of its codebook value against the (LDLQ-compensated) weight, minimized over its 2^K predecessors;
  costs in f16, back-pointers in u16; argmin at the end, traceback. The MCG / mul1 products advance linearly between
  predecessor states (one add instead of a multiply).
- **Half-integer rates** 1.5 / 2.5 / 3.5 (`frac.cu`, mul1 only): alternate K and K+1 bits per step (mask 0xAAAA).
- Rates: integers 1–8 plus those halves; tiles stay whole numbers of 32-bit words.

## 4. Bit allocation

- **Default** (`conversion/allocation.py`, `create_q_strategy`): every budgeted linear starts at the largest
  supported rate ≤ `--bits`; the leftover budget is spent one step at a time by group priority ("ends-first": first
  / last layers). `-hq N` raises the floor of selected modules by N × `select_hq_bits` (for Flash Next: attention,
  GDN `linear_attn`, shared expert — 2 bits each). Head `--head_bits` (6), MTP `--mtp_bits` (4).
- **Recipes** (`-rcp recipe.yaml`, `doc/optimize.md`): an explicit per-tensor integer bitrate map (wildcards
  allowed, later entries override) — **UD's allocation can be written as a recipe directly**.
- **Measured optimization** (`sc_rfn_probe.py` → `sc_measure.py` → `sc_optimize.py`): per-tensor sensitivity `S_t`
  from injecting LDLQ-*shaped* noise (`dW = Pᵀ L⁻ᵀ η`, per-output-channel scaled) into the unquantized model and
  measuring final-logit KLD on a self-generated trace; model `kld(t, K) = S_t · rfn_t(K)^α` (α ≈ 2, `rfn` = relative
  weight error anchored by probing an existing quant, ~halving per extra bit); exact greedy allocation by marginal
  KLD per bit under the size budget, `gate+up` and `k+v` tied. Documented as experimental and **untested on sparse
  (MoE) models**.

## 5. What this means for quant-study 08

- The tooling for "UD's allocation with a better coder" exists: a recipe file with UD's per-tensor rates (rounded
  to EXL3's supported rates: integers, and halves below 4), our calibration trace via `-cd`, then 21-case KL.
- Differences from UD to account for: UD keeps the attention / GDN / embedding / head tensors in Q6_K / Q8_0
  (≈ 6.6 / 8.5 bpw) — EXL3 would trellis-code them at 6 / 8; the router stays FP16 in both (Q2 applies to EXL3 too);
  EXL3 quantizes the n-gram table lossily by default (we keep ours lossless — use `--ngram_file` / keep pk12).
- Allocation granularity: EXL3 recipes are per tensor; MoE experts of a layer are separate tensors
  (`experts.{i}.gate_proj` …), so per-expert rates are expressible — UD's are per layer-tensor.
- Our engine read EXL3 at 3.18 bpw before the GGUF pivot (same codebook constants in `crates/exl3`); mixed
  per-tensor rates and half-integer K would need checking against our kernels.
