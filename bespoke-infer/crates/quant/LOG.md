# bespoke-quant LOG

## L-001 · CPU-tier Q4L encoding error vs BF16, next to the current EXL3 experts (WORKPLAN 3.5)

- **Date:** 2026-11-08
- **Tool:** `bespoke-quant q4l-error --bf16 <BF16 dir> --exl3 <EXL3 quant>` (layers 0, 12, 24, 36, 47 × experts 0,
  100, 200, 300, 400, 511 × gate / up / down = 90 matrices). Error = Σ(Ŵ−W)² / ΣW² (plain weight error).
- **Result (mean):** EXL3 3.5-bit (the model's current expert encoding) 0.00851; Q4L 4.5-bit RTN with the IQ4_NL grid
  0.00674; Q4L with a learned per-matrix codebook (k-means on block-normalized values) **0.00626**; Q4L after a
  128-point Hadamard along the input 0.00654. EXL3 varies by layer (layer 47: ~0.0054, below Q4L; earlier layers
  higher, e.g. layer 36 expert 511 down 0.0097).
- **Read:** a 4.5-bit CPU-tier expert is at least as close to BF16 as the 3.5-bit EXL3 one in plain weight error, so
  moving cold experts to the CPU tier needn't cost quality. Learned codebooks are a free 7 % (same decode cost).
  Caveats: EXL3 is Hessian-aware (optimizes activation-weighted error), so the fair comparison needs calibration
  statistics (WORKPLAN 3.4) and finally KL; Q4L is 29 % more bytes than 3.5-bit (irrelevant in RAM for the CPU tier,
  relevant if a CPU-tier expert is promoted to the GPU).
- **Verdict:** continue with Q4L + learned codebooks for the CPU tier; add importance weighting once statistics exist.

## L-002 · Importance-weighted comparison with calibration statistics

- **Date:** 2026-11-08
- **Statistics:** `bespoke gpu-stats --text scratch/calib-v0.txt --chunk 4096 --max-chunks 128 --out
  /mnt/barbara/bespoke/stats/calib-v0` (524k tokens of code / docs / logs from xolotl corpus, W5 material, Bespoke
  docs and source; 447 s on the 3090; cuda LOG L-045). Per expert: mean squared input features (gate/up and down).
- **Result (same 90 matrices, error weighted by each input feature's mean square):** EXL3 3.5-bit 0.00831; Q4L
  learned codebook 0.00616; Q4L learned codebook + importance-weighted scale search **0.00545** (−12 %).
- **Read:** the CPU tier's 4.5-bit encoding is clearly closer to BF16 than the current GPU tier under the
  Hessian-diagonal proxy too. Experts with very few routed rows (1–60) get noisy importance: pool their statistics
  with the layer's (WORKPLAN calibration decision) before encoding them.
- **Verdict:** ADOPTED for the CPU tier encoder (learned codebook + importance-weighted scales).

## L-003 · GPTQ into Q4L with pooled per-layer Hessians — worse KL than RTN

- **Date:** 2026-11-08
- **Change:** `encode-q4l --gptq` (`gptq.rs`): columns quantized in order, rounding error propagated with the upper
  Cholesky factor of H⁻¹ (1 % damping), Q4L block scales chosen from the updated weights. Hessians: pooled per layer
  (`BESPOKE_HESS=1 gpu-stats`, 64 chunks × 4,096 tokens, gate/up input over all tokens' MoE inputs, down input over all
  routed SwiGLU rows; cuda LOG L-047). 235 s per layer (205 experts, 12 threads).
- **Result:** `gptq-check` (output error under the pooled Hessian, layer 0): gate RTN 0.0043–0.0053 → GPTQ
  0.0005–0.0006; down 0.0063 → 0.0050 — the encoder works. **KL with the CPU tier on layers 0–11 only (4 cases, decode
  path):** no tier 0.0784; RTN (v0-sub) 0.0877; GPTQ (v0g) **0.0907**; GPTQ with f32 activations 0.0902.
- **Read:** the pooled Hessian doesn't describe the inputs cold experts actually get (it's dominated by tokens routed
  to hot experts); GPTQ pushes error into directions that matter for them. Next tries: stronger damping (0.1, running
  as `cpu-tier/v0g10`), per-expert diagonal scaling of the pooled correlation, per-expert Hessians for warm experts.
- **Verdict:** REJECTED with 1 % damping; investigation continues.
- **Addendum (damping, scaled correlation; CPU tier on layers 0–11, KL 4 cases):** GPTQ 10 % damping (`v0g10`)
  **0.0829**; per-expert scaled correlation H_e = D_e C D_e, 1 % damping (`v0gs`) 0.0874. Reference: no tier 0.0784,
  RTN 0.0877, GPTQ 1 % 0.0907. Stronger damping halves the tier's added KL vs RTN; next: 30 % / 100 % damping, then
  better activation precision in the CPU kernel (~0.003 of the remaining gap was int8 activations in L-046's test).
- **Addendum (damping sweep):** GPTQ with **30 % damping** (`v0g30`, CPU tier on layers 0–11): KL **0.0799**,
  top-1 0.9292 — vs no tier 0.0784 / 0.9285: near-neutral, first acceptable result. 100 % damping (`v0g100`) was still
  running at handoff (`scratch/kl-chain2.out`).
