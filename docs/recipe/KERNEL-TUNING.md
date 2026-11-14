# Kernel tuning recipe

How to make a hot kernel provably near-optimal instead of "a good attempt". Written after the decode-gap work of
2026-11-13/14 (cuda LOG L-106 – L-108): three careful, bit-identical kernel rewrites (fused output rotation, restructured
hyper-connection kernels, an instruction-lean GEMV loop) all measured slower, because each was judged end to end
against a guess about what limited the kernel. The method below replaced the guessing. It applies to any kernel on any
backend (CUDA, Vulkan, CPU SIMD); the GEMV harness (`vene-flashnext-cuda gpu-gemv-bench`) is its first implementation.

Companion to `PLAYBOOK.md` step 0 (machine profile: the roofline numbers this recipe divides by). Several measurement
rules below come from AMD's hrx-loom agent skills (github.com/loom-fun/loom-skills: loom-roofline, loom-optimize),
read 2026-11-14.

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

Express every gap in **time per user-visible unit** (ms per decode token, ms per round), not percent, and itemize
the bytes per token by component (head, attention, dense, experts). **Achievability check:** sum what the levers you
actually have could plausibly remove from the kernels involved; if that is smaller than the gap, the target is not
reachable with these levers — find a new lever (layout, math, format) before spending effort.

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
- checks **bitwise identity** against the reference kernel for every variant meant to be bit-identical, with a
  **negative control**: fill the output with a sentinel (e.g. NaN bits) before each run and assert every element the
  kernel must write was overwritten — two kernels that both write nothing are otherwise "identical";
- is **cache-honest**: rotate through enough distinct real tensors (the same tensor of every layer, experts of several
  layers) that the working set exceeds the last-level cache several times over. One small tensor repeated 200 times
  sits in L2 and inflates both the kernel and its ceilings (a 3090 has 6 MB of L2; one k_proj is 0.6 MB).

A variant goes to end-to-end testing only after it wins in the harness. (gemv12 would have been rejected in minutes:
the harness shows it 12 % slower on the expert shape.)

## Step 5: search, don't hand-pick

Within the bit-identical space, enumerate the knobs (block size, items per thread, rows per pass, prefetch depth,
split-K, load width, tile assignment / layout) and let a sweep in the harness rank them per shape against the binding
ceiling. Pin the per-shape winners in the bundle (DESIGN: regenerate, don't maintain). Hand-written variants are
hypotheses for the sweep, not results.

Variants are not only kernel parameters: **data layout is a knob** when the engine owns its weights. Repacking at
load time (reordering quantized tiles into the order the kernel walks them, interleaving them across the warps that
run together, folding scales into the layout) keeps the values and the arithmetic, so it stays bit-identical, and it
is often the only fix for an access-pattern-bound kernel. Test candidate layouts with the load-only bracket first:
seconds per layout, before any kernel is written around one.

Pitfalls met while searching (L-109 / L-110):

- **Time variants interleaved, best of several passes.** The first variant timed in a row measured up to 40 % slow
  (clock ramp); three interleaved passes fixed the noise.
- **Read the register count of every variant** (`cuobjdump --dump-resource-usage`). On a 3090 a 128-thread block at
  64 registers fits 8 per SM, at 72 only 7: the same code ran 15 % slower. A variant that "should" win but uses more
  registers can lose to occupancy (gemv12); capping registers below the natural count usually spills and loses more.
- **ncu locks clocks to base.** At base clock a kernel can be issue-bound while at boost the same kernel is bound by
  bytes in flight; fewer instructions then win under ncu (gemv15: -20 %) and tie in the harness. Judge with the
  harness, explain with ncu.
- **Count the SASS of the hot loop yourself** (`cuobjdump -sass -fun`), between consecutive MMA / FMA anchors, and
  label each instruction (address math, decode, data movement). Our earlier estimate was off by 2x; the per-tile
  64-bit address recomputation (~40 % of the loop) was only visible there.
- **One kernel need not fit all shapes.** The winners differed per shape (long-k many-tensor vs everything else); a
  per-shape choice of bit-identical variants is cheap to ship.

## Step 6: bracket against reference implementations

Run the reference implementation of the same format on the same tensors (method parity: here exllamav3's EXL3 GEMV),
and the competitor's kernel on a matrix of the same size (here llama.cpp IQ3 mmvq). If ours beats the reference and sits
within ~10 % of the binding ceiling, stop.

## Step 7: when the ceiling is the math

If the compute-only ceiling sits above the memory floor for the format, more tuning cannot help: change the arithmetic
(e.g. an integer dot-product decode path, decoding once for several rows, a cheaper codebook) and judge it like any
numerics change — KL against the reference model, plain vs speculative identity where the engine relies on it.

## End-to-end confirmation

Only a harness winner goes end to end. There:

- **A/B inside one process**: baseline and variant loaded side by side (two kernel handles, a switch per request or
  per round), alternating — not one process per arm (cold page cache, pinning and allocator state differ between
  processes; the same build has swung 15 % first-run vs second-run).
- **5+ interleaved rounds, medians**, unique prompt prefixes so prompt caches do not hit; same machine, model and
  workload in one session.
- **Correctness gates on the kept build only** (they are slower): KL against the reference model; greedy token
  fingerprints identical to the reference build (plain and speculative); repeated-prompt determinism and concurrent
  vs sequential consistency; a multi-turn tool-loop golden; a long-context needle. Kernel-level identity tests run
  first (cheaper, more specific).

## Records

Every round goes to the module LOG with: shapes, the three ceilings, kernel times per variant, identity result,
verdict. Every decision also goes to the module's machine-readable `decisions.jsonl` — one JSON object per line:
`{"ts", "decision", "chosen", "rejected": [{"option", "measured", "why"}], "log"}` — so a regeneration loop can read
what was tried and why it lost. Keep rejected variants behind opt-in switches until the next regeneration so A/Bs
stay one flag away.
