# DSpark speculation on a KVarN pool: verify-vs-plain logit drift (open, refused in L-020a)

- **Date:** 2026-11-28
- **Platform:** gfx1030 (RX 6900 XT), Inkling-2-Mini UD-IQ3_XXS, cherry engine
- **Status:** OPEN — the combination is refused at `spec_attach` (engine LOG L-020a); mechanisms ruled out below
- **Attempt:** lift the L-007 KVarN+speculation refusal with per-round sealing of the accepted prefix (`spec_after_round -> seal_upto`)

## Symptom

`full=kvarn6;swa=q8_0` (+`swa=q8_0` mixed 8-slot recipes): the spec=2 verify pass's logits drift from the
plain decode path at the same committed state by up to 0.28 (max |dlogit| on the top-1 candidate; first gap
~1e-4 right after prefill, growing with generated length). Greedy token streams still match the plain stream
(spec-check widths 0-7, 0 mismatches on `ref/long.tokens` and `g2/deep131072.tokens --prompt 300`), but
multi-turn `spec-mt` flips tight-gap positions on resumed turns (A2 13, B2 44 of 64). The balanced recipe
(tail=0) is bit-identical (`0.00e0`) in every one of these gates.

## Ruled out (bisection evidence)

1. **Ring / pool state:** per-step ring dumps (`kv_tail_dump`) + pool-page + sealed-frontier dumps taken at
   equal emitted lengths in the two streams: byte-identical over the whole committed range
   (positions [0, len) and all sealed tiles, all 16 slot planes, dumps at steps 1/5/10/20/40/55/63).
   Diffs appear only in stale slots >= len (process-history garbage - an artifact, not state).
2. **Batch-size dependence of the attention reads:** `multi-check` (solo vs one microbatch vs two pipelined
   microbatches, 96 rows): 0.000e0 bit-identical for both recipes.
3. **Per-round seal:** `CHERRY_SPEC_SEAL=0` (seal deferred to the next committed pass): same drift.
4. **Drafter inject / taps / rewind path:** `CHERRY_DRAFT_SKIP_INJECT=1`: same drift.
5. **CB replay cache:** `AUX_NO_REPLAY=1`: same drift.
6. **Kernel nondeterminism:** identical runs reproduce identical rings/logits bit-for-bit; the anchor pass's
   rings equal the spec pass's rings.

## What remains

The drift is confined to `spec=2` verify visits (spec=0 plain and spec=1 committed passes are bit-clean
against each other on KVarN: multi-check + prefill gates + spec_note_pass streams all match). The verify
batch's attention reads are the only KVarN read context never exercised by the other gates: `multi=false`
(each row an independent sequence row, `row_r0`-indexed batch rows in attn3 branch 3) combined with the
KVarN tail/pool split at the `sealed` frontier. Next candidate probes: (a) attn3 fixture gate with a
verify-shaped tick (n rows, one seq, base mid-ring) vs per-row n=1 ticks against the same reference;
(b) ring-slot parity: `idx = pos % tail_cap` writes vs `key % tail_cap` reads under `tail_cap` rounding
(recipe tail 1040 -> ring cap 1280) - proven equal for committed rows but never unit-tested for the
verify rewrite order (accepted rows re-written by the NEXT round at different batch indices).

## Decision

`spec_attach` refuses KVarN pools with an explicit message; serve logs `--draft ignored on a KVarN KV pool`
and serves non-speculative. All non-speculation KVarN gates (selftest, state-check, park-check, 131k
prefill, decode/KL) are green with the guard in place. Re-open with probe (a): it is a selftest-shaped
repro and should land as a gate regardless of the fix.
