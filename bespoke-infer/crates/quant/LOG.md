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
