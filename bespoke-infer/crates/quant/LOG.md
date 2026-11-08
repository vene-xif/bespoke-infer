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
