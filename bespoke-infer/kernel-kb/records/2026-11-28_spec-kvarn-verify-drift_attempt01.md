# DSpark speculation on a KVarN pool: verify-vs-plain logit drift (bkv half RESOLVED, seal-boundary half OPEN, L-020a3)

- **Date:** 2026-11-28
- **Platform:** gfx1030 (RX 6900 XT), Inkling-2-Mini UD-IQ3_XXS, cherry engine
- **Status:** PARTIAL - root cause 1 (batch-cell quantization) RESOLVED in L-020a3; root cause 2 (seal-tile
  boundary vs verify rounds) OPEN - `spec_attach` still refuses KVarN pools
- **Attempt:** lift the L-007 KVarN+speculation refusal with per-round sealing of the accepted prefix (`spec_after_round -> seal_upto`)

## Symptom (as first observed)

`full=kvarn6;swa=q8_0` (+`swa=q8_0` mixed 8-slot recipes): the spec=2 verify pass's logits drift from the
plain decode path at the same committed state by up to 0.28. Greedy token streams still matched on
`ref/long.tokens` (widths 0-7) but multi-turn `spec-mt` flipped tight-gap positions on resumed turns
(A2 13, B2 44 of 64). Balanced (tail=0) bit-identical in every gate.

## Root cause 1 (RESOLVED) - batch cells of KVarN slots were quantized during verify

`KvCfg::spec(Kind::Full(i))` returned the SWA format (`kswa`) for the *batch* planes when the slot was
KVarN (a carry-over of the pre-KVarN "batch always in the cheap format" rule): plain decode read a fresh
token from the **bf16** tail ring while the same token as a verify-batch row came from a **q8_0** batch
cell (`kvq` quantizes every batch row). Fix (L-020a3): KVarN-slot visits use fmt 0 (bf16) for `kb`/`vb` in
`spec()` and `bkv_bytes` (256 B/cell, ~4 MiB at NMAX); every KV kernel takes the same `sp` tuple per
visit, so writer and readers switch coherently. Post-fix: spec-check `ref/long.tokens` and
`g2/deep131072 --prompt 508` (widths 0-7, fresh attach) all `0.00e0`; `spec-mt ref/long.tokens`
0 mismatches; the entire <=0.28 drift class is gone. Regression gate `selftest::attn_verify_case`: one
sequence's rows base..base+3 as a single (1,8,n) attn3 grid vs per-row solo runs, bit-identical to each
other and a CPU softmax reference, kvarn fmt 12/14/15/16/18 (the gate this record's probe (a) asked for).

## Root cause 2 (OPEN) - verify rounds vs the seal-tile boundary, only after KV restore

With root cause 1 fixed and the refusal lifted, `spec-mt g2/deep131072 --steps 64` still failed: A3
(reused 467/508, snapshot resume) diverged at generated position 55 (~absolute 563, the first
seal-boundary-crossing region), 9 cascading flips, deterministic, identical at width 1 and 3, **passes
with `AUX_NO_ATTN3=1`**, and passes fresh-attach `spec-check` at the identical context range. Every
state/park/commit-stream gate is green on the same recipe, so the corruption is specific to the
spec=2/round-seal interplay *across* a seal boundary after checkpoint/snapshot reuse.

Working model (partially falsified): a KVarN pool serves keys below `sealed` from the quantized pool and
above it from the exact bf16 tail ring; the plain stream seals tile T before computing row `pos` iff
`tile_top(T) <= pos - seal_lag`, while a verify round runs all rows with the frontier frozen at round
start and seals in `spec_after_round`. Rows whose positions cross the boundary inside one round
therefore verify against values the plain stream reads (or reads after sealing) differently. The
round-start debug stream shows exactly such rounds (`committed 513 pass_end 515` => base 511, rows 511..514).

Fix attempt `spec_verify_cap` (cap verify rows to the remainder of the current sealable tile, both round
builders): **deep131072 spec-mt went PASS (all six turns, worst ratio 0.87)** - but the same corpus set
moved the failure elsewhere: `spec-check g2/deep131072 --prompt 508` (0.00e0 uncapped) gained
`max |dlogit| 1.48e-1` (streams still bit-identical) and `spec-mt ref/long.tokens` (PASS uncapped)
failed A3 with 10 mismatches. The model is incomplete: uncapped, crossing rounds are *not* always
lossy (all fresh-attach gates green); capped, non-crossing rounds are. The cap was reverted (L-020a3
ships the refusal). Whatever the residual mechanism is, it lives in the pool/tail/sealed read-source
selection or the round-seal timing under verify batches, not in a provably-crossing-round count.

## Ruled out / negative evidence (keep before re-attempting)

1. Ring/pool byte state at equal committed lengths (two-stream dumps): identical (L-018 protocol).
2. `multi-check` batch-shape dependence: 0.000e0 both recipes.
3. Drafter inject/taps/rewind (`CHERRY_DRAFT_SKIP_INJECT=1`): unchanged. CB replay (`AUX_NO_REPLAY=1`): unchanged.
4. Fresh-attach spec-check deep at the failing context range (508..572, all widths): 0.00e0 uncapped -
   the bug needs the multi-turn Kv reuse path (checkpoint prefix copy + snapshot restore).
5. `CHERRY_SPEC_SEAL=0` (defer per-round seal to the next committed pass): makes deep-MT green but is
   not shippable - ghost rows then climb the ring window and `seal_upto` bails (hard error) on longer
   speculative runs; per-round sealing stays.
6. Boundary caps (`spec_verify_cap`): moved failures, did not remove them (see above). Do not re-land
   without a model that explains both capped and uncapped observations.
7. **Audit-dump trap:** with `CHERRY_KV_DUMP` set, spec-mt runs report "pool != ring truth" on *all*
   tiles of the resumed sequence (relerr up to 0.35) **in failing and passing runs alike** - the spec
   stream's ring window legitimately holds verify-era rows at positions the audit treats as truth. The
   pool side is always correct (logits prove it). Treat spec-stream audit dumps as noise; plain committed
   streams audit at quantization noise (~0.03). `CHERRY_SEAL_DUMP=dir` (added L-020a3) copies out each
   newly sealed tile's raw pool bytes at seal time (`seal{c|s}-r{res}s{slot}t{tile}-{K,V}.bin`, c =
   committed pass, s = spec round) - byte-diff the two streams at equal frontiers instead of the audit.

## Decision

`spec_attach` keeps refusing KVarN pools (message cites L-020a3); serve logs `--draft ignored on a
KVarN KV pool` and serves non-speculative. All KVarN non-speculation gates stay green (selftest incl.
the new verify-shape gate, state-check, park-check, 131k prefill, KL). Re-open with: (i) a two-stream
byte diff of tail-ring slots and `sealed` per step through the failing round (not per turn) using
CHERRY_SEAL_DUMP plus a ring-slot dump, on `spec-mt g2/deep131072 --steps 64`, baseline vs spec stream.
