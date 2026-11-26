---
task: mmv7 batched mat-vec (dense NB rows + MOE grouped experts), inkling2 decode shapes (IQ3_XXS/Q5_K/Q6_K/BF16, K 2048-5760), gfx1030
platform: gfx1030 (RX 6900 XT, cherry)
stage: refine
state: memory-bound
action: re-tested mmv7 on cherry after aux1 rejected it in-engine (aux LOG L-019..L-021), then adopted it as the default for gfx1030 (`CHERRY_MMV7=0` / `CHERRY_MOE7=0` opt out)
compiled: yes
correct: yes — determinism: yes on gfx1030 (see evidence; aux1 remains nondeterministic)
tolerance: bitwise (G3: every logit, every rep, fresh processes)
latency_ms: n/a (gate is determinism; speed is decided by the tuner, which selects mmv7 when it wins)
speedup_vs_baseline: positive where selected (tuner timing oracle; dense choices 4002/4008 kept for nb2/nb16 shapes)
verifier: mmv7-stress --reps 200; decode-check a.u32 b.u32 --steps 48 --reps {4 x4, 6 x3} fresh processes; multi-check a b c --len 90 --chunk 16 x3; mixed-check x3 (reps 3, every step dlogit 0.00); spec-check widths 0,3 x4 (streams bit-identical; rejected-row max |dlogit| 4.21e-1, identical every run - reduction order, not nondeterminism); forward long.t (3462 rows) bit-identical to baseline
verdict: adopted (gfx1030 default ON, `CHERRY_MMV7=0`/`CHERRY_MOE7=0` opt-out; CANDIDATES_VERSION 19)
---

## Evidence

- Standalone `mmv7-stress --reps 200`: every dense shape x waves {1,2,4,8}: `0/199 runs differ from the first (max |diff| 0)` — bitwise stable alone, same as on gfx803.
- In-engine, dense batched (tuner kept choices 4002/4008 for nb2/nb16 shapes - mmv7 really ran):
  - `decode-check a.u32 b.u32 --steps 48 --reps 4` x 4 fresh processes + `--reps 6` x 3: every rep of every run identical (2 seqs x 48 steps x 200058 logits).
  - `multi-check a b c --len 90 --chunk 16` x 3: bit-identical true, max |dlogit| 0.
  - `mixed-check a.u32 long.t --reps 3` x 3 (concurrent decode + prefill rows): every step dlogit 0.00.
  - `spec-check --widths 0,3` x 4 (verify batches n=2/4 rows): greedy streams bit-identical, 0 mismatches.
  - `forward long.t --chunk 64`: bit-identical output to the mmv7-off run (mmv7 not on the gemm prefill path).
- Grouped MOE (n>=2 decode + spec verify): all of the above ran with `CHERRY_MOE7=1`; spec-check's stable
  max |dlogit| 4.21e-1 on non-committed verify rows = reduction-order difference vs ungrouped, identical every
  run (not nondeterminism).
- Final default-ON re-gate (CANDIDATES_VERSION 19, no env): selftest 75+6/75; decode-check x3 identical;
  multi-check x2 true; spec-check PASS; state-check 8/8; park-check 6/6.

## Why it worked or failed

Root cause of the aux1 in-engine flakiness was never found (still open over there). On cherry the kernel is
simply stable: same dispatch sites, same tuner, same MOE routing - zero divergence in 10+ fresh processes.
The aux failure therefore looks card- or environment-specific (candidate suspects back then: shared-scratch
races around the `moe_route_dec` item-list producer / two-list split at cap; WT tables are per-workgroup LDS,
so not them). If it ever bites on cherry, bisect with `CHERRY_MMV7=0` vs `CHERRY_MOE7=0` separately.

## When to apply

Default on gfx1030 (cherry). Before enabling on any other card: run the same fresh-process campaign (multi-rep
decode-check x4+, multi/mixed/spec); a warm-cache single run proves nothing - the aux1 failure only showed up
multi-rep across processes.

## When not to apply

gfx803 (aux1): nondeterministic in-engine (aux LOG L-020/L-021, cause open) - the aux core keeps both paths
`AUX_MMV7=1`/`AUX_MOE7=1` opt-in. Also note the grouped-MOE dispatch grid is hardcoded waves=4 (untuned).
