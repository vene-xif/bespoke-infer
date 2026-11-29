---
task: cherry QSA decode gather at pos >= 2052 (nblk_g = 513 > K = 512), qsa_sel + attn_qsa on gfx1030 with the v3t indexer; fix -3.402e38 / NaN logits
platform: gfx1030
stage: draft
state: unknown (correctness hotfix; no bottleneck measurement made)
action: guard every tail-quad lane in qsa_sel's four histogram/emission passes and skip invalid keys in attn_qsa's V staging and phase 3; require a real score before exp
compiled: yes
correct: yes
tolerance: spec-check greedy token + top-32 bit identity; selftest CPU reference rel 1e-3 / accrel 2e-3; NaN and -3.402e38 forbidden
latency_ms: unknown (no perf claim; live 68.4 tok/s at 3708-token prompt after deploy)
speedup_vs_baseline: unknown
verifier: selftest --device 03:00.0 (0 FAIL), spec-check long 300/2040/2060 x widths 0,1,3, spec-mt deep131072 W3, state-check, park-check, live :8088 long generation + e2e_stress.py --only 11
verdict: adopted
---

## Evidence

Before: `spec-check --prompt 2040 --steps 64 --widths 0,3 --draft intuit` exited 1 with 47
mismatches and max |dlogit| 3.40e38 (topk SENT); first mismatch at generation step 12, i.e. the
first visit where `nblk_g = 513 > K = 512`. After the fix the same command exits 0 with 0
mismatches and no non-finite logits; 2060 and 300-token cells also pass, as do spec-mt 6/6,
state-check 8/8, park-check 12/12 (QSA unset), selftest 0 FAIL, live 3,708-token prompt to clean
EOS and `e2e_stress.py --only 11` 10/10. New selftest cases pin both faults directly: an
`attn_qsa` split whose 512 slots are all skipped (mix of `key >= kme`, `-1` and block ids past
`nblk_g`) must have `m = -1e30`, `lsum = 0` and finite partials; `qsa_sel` at `nblk_g = 513`
must emit only valid block ids.

## Why it worked or failed

Two independent poison paths compounded. `qsa_sel` padded the last quad with four zero scores:
passes 1/2 counted `key16(0) == 0` into bin 0 and passes 3/4 emitted padding lanes when the
threshold was 0, putting keys `> pos` into `sel[]`. `attn_qsa` recomputed `valid = slot < nk`
in phase 2, losing phase 1's `key >= kme` skip, so an all-skipped split computed
`exp(-1e30 - -1e30) = 1`; phase 3 then staged V addresses for those keys and read past `bkv`,
so `0 * NaN` poisoned every merge. Gating the exponent on a real score and carrying an explicit
invalid sentinel through V staging removes the read entirely; guarding each quad lane by
`b + i < nblk_g` removes the source of out-of-range ids.

## When to apply

Any histogram top-K selector whose work unit covers more elements than the row length, and any
gather-attention kernel that skips keys during scoring: the skip predicate must be carried
through *all* stages, and padding lanes must be masked in histograms and emission.

## When not to apply

Do not treat the residual spec |dlogit| (0.13-0.69 at 2040/2060, varying run to run with 0 token
mismatches) as part of this bug: it comes from atomic-order tie selection inside the K-th
threshold bin and predates the hotfix. A fix requires a deterministic tie-break in `qsa_sel`
and a full quality/acceptance sweep, not another guard.
