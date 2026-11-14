# Kernel tuning recipe

How to make a hot kernel provably near-optimal instead of "a good attempt". Written after the decode-gap work of
2026-11-13/14 (cuda LOG L-106 – L-108): three careful, bit-identical kernel rewrites (fused output rotation, restructured
hyper-connection kernels, an instruction-lean GEMV loop) all measured slower, because each was judged end to end
against a guess about what limited the kernel. The method below replaced the guessing. It applies to any kernel on any
backend (CUDA, Vulkan, CPU SIMD); the GEMV harness (`vene-flashnext-cuda gpu-gemv-bench`) is its first implementation.

Companion to `PLAYBOOK.md` step 0 (machine profile: the roofline numbers this recipe divides by).

## The rule

**Never change a kernel before you know its floor and which ceiling binds it.** A kernel is done when it is within
~10 % of its binding ceiling, or when the binding ceiling is the format or the algorithm itself (then the fix is a
change of math, judged by quality, not more tuning).

## Step 1: find the kernels that matter, per launch shape

- Profile the real workload (nsys, node-level for graph-captured work) and group kernel time **by launch shape**
  (grid dims, or name + shape), not by kernel name: one kernel can be fast for one shape and pathological for another
  (`batch_gemv11`: dense shapes at ~600 GB/s, expert shapes at ~250).
- Normalize per unit of work the user sees (per decode round, per prompt token). Compare against the competitor
  normalized the same way. **Check the categorization**: a regex that files the competitor's kernels under the wrong
  category sends you after a non-gap (D.2 chased hyper-connections that were already cheaper than Strata's).
- Separate steady state from transients (the first tokens after a prefill ran on a cold expert cache; an ncu sample
  taken there looked like a completely different bottleneck).

## Step 2: compute the floors on paper

For each top shape, from the shape and the format (not from the kernel):

- **Memory floor** = bytes that must move ÷ measured streaming bandwidth (PLAYBOOK step 0).
- **Instruction floor** = work items × minimum instructions per item ÷ issue rate (SMs × schedulers × clock × 32
  lanes). For a quantized GEMV: weights × the format's minimum decode instructions per weight (+ the MMA / dot share).
- Optional: latency floor for tiny kernels (launch + one memory round trip, ~3–5 µs on a 3090).

These say how good "good" can get before you measure anything.

## Step 3: measure the ceilings with bracket kernels on the real data

Build, next to the kernel, variants that keep one cost and drop the others — same grid, same arguments, same data:

| Bracket | What it keeps | What it measures |
|---|---|---|
| **stream** | a contiguous read of the same byte count | the hardware memory ceiling |
| **load-only** | exactly the kernel's loads (pattern, widths, strides), no compute | the memory ceiling *of this access pattern* |
| **compute-only** | the kernel's compute on data already in registers (perturbed per iteration so the compiler cannot hoist it), no DRAM traffic | the instruction ceiling |

Then for each shape: `kernel time` vs `max(load-only, compute-only)` vs `stream`.

- kernel ≫ max(load-only, compute-only): the kernel itself wastes time (overhead, sync, occupancy, poor overlap of
  loads and compute) — tune the kernel.
- kernel ≈ load-only ≫ stream: the **access pattern** is the limit (small strided requests, too few bytes in flight)
  — change the data layout or the work assignment so concurrent threads read contiguous, larger chunks.
- kernel ≈ compute-only ≫ stream: the **math** is the limit — fewer instructions per item (cheaper decode, integer
  dot products, reuse across rows), or accept the format's ceiling.
- kernel ≈ stream: done.

Worked example (2026-11-14, RTX 3090, EXL3 3.18 bpw expert GEMV, gate + up of 25 experts, T = 1):
kernel 78 µs, load-only 62, compute-only 46, stream 37. The pattern is the first limit (79 % of its own ceiling but 48 %
of the hardware's); the decode math is the second (46 > 37). Large dense GEMVs at the same time: 95–100 % of their
load-only ceiling, 75–87 % of stream — done but for the pattern. Small GEMVs (512–2,560 outputs): ~50 % of stream,
latency-bound at 5–6 µs.

## Step 4: a standalone harness, one number per variant

End-to-end runs vary ±2–3 % between identical arms — too coarse to judge a kernel change. The harness:

- runs the exact production launch shapes on **real weights** (copied to where production reads them) and synthetic
  but realistically sized inputs;
- times each variant with events over many repetitions after warm-up;
- prints µs, achieved bandwidth, % of each ceiling;
- checks **bitwise identity** against the reference kernel for every variant meant to be bit-identical.

A variant goes to end-to-end testing only after it wins in the harness. (gemv12 would have been rejected in minutes:
the harness shows it 12 % slower on the expert shape.)

## Step 5: search, don't hand-pick

Within the bit-identical space, enumerate the knobs (block size, items per thread, rows per pass, prefetch depth,
split-K, load width, tile assignment / layout) and let a sweep in the harness rank them per shape against the binding
ceiling. Pin the per-shape winners in the bundle (DESIGN: regenerate, don't maintain). Hand-written variants are
hypotheses for the sweep, not results.

## Step 6: bracket against reference implementations

Run the reference implementation of the same format on the same tensors (method parity: here exllamav3's EXL3 GEMV),
and the competitor's kernel on a matrix of the same size (here llama.cpp IQ3 mmvq). If ours beats the reference and sits
within ~10 % of the binding ceiling, stop.

## Step 7: when the ceiling is the math

If the compute-only ceiling sits above the memory floor for the format, more tuning cannot help: change the arithmetic
(e.g. an integer dot-product decode path, decoding once for several rows, a cheaper codebook) and judge it like any
numerics change — KL against the reference model, plain vs speculative identity where the engine relies on it.

## Records

Every round goes to the module LOG with: shapes, the three ceilings, kernel times per variant, identity result,
verdict. Keep rejected variants behind opt-in switches until the next regeneration so A/Bs stay one flag away.
