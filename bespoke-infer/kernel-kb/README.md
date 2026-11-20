# kernel-kb — kernel knowledge base

Owner, 2026-11-20: **all kernel work in Bespoke** — every kernel and GEMM, on every core and platform (VENE's
`sm86`, cherry, aux1's RX 580s, …), now and in the future — is recorded here, so that kernel work builds on itself and a
different, smaller model can do it later without this project's chat history. Read `index.md`, the platform's
`hardware/` files and `deadends.md` before starting a kernel. The engine LOGs and WORKLOG stay as they are; this tree
is in addition to them.

Two duties per kernel: produce the best correct kernel, and leave structured records.

## Layout

- `index.md` — one line per record or hardware file: `<path> | <platform> | <stage or hardware> | <one-line summary>`
- `hardware/<platform>/` — facts about the device, one topic per file (`sm86` = VENE's RTX 3090). Never mix platforms.
- `records/YYYY-MM-DD_<operator>_<attemptNN>.md` — one file per attempt, failed attempts included.
- `deadends.md` — one line per failed approach (crashes and slowdowns).
- `manifest.md` — at the end of an expedition: every file created or changed.

Append; never rewrite earlier records.

## Record header (every field filled; `unknown` with a reason)

    ---
    task: <operator, tensor shapes, dtypes, arguments>
    platform: <platform name>
    stage: <draft | refine>
    state: <memory-bound | compute-bound | launch-bound | sync-bound | unknown>
    action: <one sentence: what you changed>
    compiled: <yes | no>
    correct: <yes | no | unknown>
    tolerance: <the atol and rtol used>
    latency_ms: <number or unknown>
    speedup_vs_baseline: <number or unknown>
    verifier: <exact command or harness you used>
    verdict: <adopted | rejected | inconclusive>
    ---

Then short prose under: **Evidence** (compiler output, profiler numbers, test result) · **Why it worked or failed**
(the mechanism, the bottleneck, no guessing) · **When to apply** · **When not to apply**.

- `stage: draft` = getting a correct kernel; `refine` = making a correct kernel faster.
- `state` is the measured bottleneck signature (ncu / nsys), not intuition.

## Hardware file header

    ---
    platform: <name>
    source: <profiler output, vendor doc, experiment, or measurement>
    verified_on: <date and machine>
    ---

Then the fact, the number, and how it was checked.

## Dead-end line

    <date> | <platform> | <operator> | <what failed> | <why> | <do not retry if>

## Verification rules

- No speedup without a measured baseline and a verifier command. Latency from repeated runs (state the count;
  round-robin after warm-up, clock-locked where possible — VENE's lesson on order bias and thermal throttling).
- Correctness against the reference implementation with a stated tolerance.
- No shortcuts: hardcoded outputs, constant folding, one-input special cases are not kernels; record any such shortcut
  in `deadends.md` as rejected and say why.
- If something cannot be verified, mark it unknown.

Origins of the schema: KernelBlaster (arXiv 2602.14293), EvoKernel (2603.10846), KernelEvolve (2512.23236),
KernelMosaic (2611.14604).
