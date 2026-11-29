---
task: QSA speculative decode (spec=2, n=4 verify rows, K=512 blocks, 4-token blocks) on gfx1030; short (300 tok) and 32k host-RAM KV pool, L-021 bundle p0
platform: gfx1030
stage: refine
state: short = launch-bound (QSA chain ~31 dispatches per full-slot visit); deep = bandwidth-bound (attn_qsa host-RAM gather)
action: skip qsa_q + qsa_score + qsa_sel + attn_qsa + attn_qsa_merge for armed batches with max_pos <= 4*kblk while keeping qsa_k appends; measure and reject two 32k spec-verify variants
compiled: yes
correct: yes for adopted change (spec-check 0 mismatches, 0.00e0 |dlogit| at prompt 300; 0 mismatches at 2040/2060 with steps that stay on the valid stream); no for the rejected sel-sharing experiment (8/12 mismatches)
tolerance: exact greedy tokens; |dlogit| = 0.00e0 at prompt 300
latency_ms: W=3 spec-check 14.3 -> 13.7 ms/step at prompt 300 (16 steps); AUX_PROF GPU sum 10.49 -> 10.34 ms/step; 32k W=3 27.5 -> 27.5 ms/step (neutral)
speedup_vs_baseline: 1.04x at prompt 300; 1.00x at 32k
verifier: `spec-check ref/long --prompt 300|2040|2060 --steps 32|8|6 --widths 0,3 --draft intuit`, `AUX_PROF=1 spec-check g2/deep32768 --prompt 32000 --steps 12 --widths 0,3 --draft intuit`
verdict: adopted (short-context bypass); rejected (rows-fastest grid, row-0 sel sharing)
---

**Evidence.** Baseline `AUX_PROF=1` at prompt 300, W=3: GPU sum 10.49 ms/step,
of which qsa_k 0.19, qsa_q 0.09, qsa_score 0.02, qsa_sel 0.01, attn_qsa 0.15,
attn_qsa_merge 0.01; dense arm qsa_k 0.18 and attn3 0.45. After the bypass:
W=3 13.7 ms/step wall (was 14.3), GPU sum 10.34, qsa_k still 0.19,
attn3 0.51 (plain dense read of <= 2048 keys, ~34 MiB across all 8 slots).
`qsa_k` was deliberately kept on every armed pass (including spec=2 verify):
it is the only writer of `kc`, and a skipped block would leave a permanent
hole in the indexer stream when the frontier crosses 2048.

At 32k the profiled W=3 bottleneck is `attn_qsa` 4.49 ms/step (host-pool K/V
gather for 4 rows x 8 heads x 8 splits) plus qsa_k 0.30 / qsa_q 0.14 /
qsa_score 0.07 / qsa_sel 0.19 / merge 0.02; dense arm attn3 is 2.52 and has
no indexer chain. Total GPU 20.99 vs 17.85 ms/step.

Two exactness-preserving/quality experiments at 32k:
- Rows as the fastest dispatch grid axis `(n,8,nch)` instead of `(nch,8,n)`,
  so overlapping sel[] blocks of the four verify rows launch back-to-back:
  `attn_qsa` 4.49 -> 4.41 ms/step (~2 %, inside noise), W=3 wall 27.5 -> 27.2.
  Host-pool reads do not reuse across workgroups in L2. Reverted.
- Opt-in row-0 `sel[]` sharing for verify rows 1..3: `attn_qsa` 4.49 -> 2.41
  ms/step, but `spec-check` produced **8/12 mismatches**, max |dlogit| 9.30,
  and more rounds (acceptance fell), W=3 wall 30.9 ms/step. Rejected; the
  toggle and shader field were removed, not left default-off.

**Why it worked or failed.** At <= 2048 tokens every selected block would be
in the forced sink/local set anyway, so the indexer chain buys no read saving;
its ~0.5 ms/step of kernels and command overhead is pure cost. At depth the
cost is the PCIe gather itself: sharing a selection does cut `attn_qsa` time,
but selecting remote blocks from the wrong query changes the greedy stream,
and reordering identical-ish gathers does not bring them into cache.

**When to apply.** Armed QSA batches whose maximum full-slot position is
<= 4 * QSA budget blocks (2048 with K=512), including spec=2 verify batches,
on a VRAM or pinned-host pool. Keep `qsa_k` appends unconditional.

**When not to apply.** Above the threshold the sel[] gather is the only thing
keeping a host-resident pool viable; a dense read there is O(depth^2) PCIe.
Do not skip `qsa_k` on verify without an accepted-prefix recompute path:
blocks completed by committed rows would never get keys in `kc`.
