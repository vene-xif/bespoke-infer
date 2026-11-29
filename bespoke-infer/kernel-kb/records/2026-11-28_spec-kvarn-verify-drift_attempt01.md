# DSpark speculation on a KVarN pool: verify-vs-plain logit drift (L-020a3: bkv half fixed; L-020a4b: seal-tile half fixed - see the final section)

- **Date:** 2026-11-28
- **Platform:** gfx1030 (RX 6900 XT), Inkling-2-Mini UD-IQ3_XXS, cherry engine
- **Status:** RESOLVED (L-020a4b, 2026-11-28) - root cause 1 (batch-cell quantization) fixed in L-020a3;
  root cause 2 (a verify batch straddling a seal tile) fixed in L-020a4b, `spec_attach` no longer refuses
  KVarN pools. See the appended "RESOLVED" section; the text above is the L-020a3 state, kept as history
  (two of its working models are falsified below).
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

## RESOLVED (L-020a4b, 2026-11-28): root cause 2 = a verify batch straddling a seal tile

**The mechanism.** `attn3` / `attn2` choose the source of a key against the *pass-time* seal frontier:
`key < sealed` -> quantized pool tile, `sealed <= key < base` -> exact bf16 tail ring, `key >= base` -> the
pass's own `bkv` cells (bf16 for KVarN slots since L-020a3). `seal_upto` cannot seal a tile before its last
row commits, so a verify pass runs with `sealed` frozen at `floor((base - seal_lag) / 128) * 128`, while the
plain stream's row at position `p` runs only after `seal_after` advanced the frontier to
`floor((p - seal_lag) / 128) * 128`. The two are equal exactly while the seal grid (`seal_lag + k * 128`)
has no boundary strictly between `base` and `p`. Every row of a verify round past such a boundary is
therefore checked against **exact tail keys the plain stream reads quantized**: a real (small) logit
difference, which flips the greedy stream at the next near-tie - 51 tokens later in the A3 case, which is
why the divergence position and the causal round are far apart. The batch-invariance gates never saw it:
they compare rows run in one grid against the same rows run solo *within the same pass frontier*, and the
pool bytes / ring cells / `sealed` of the two arms really are identical (L-018 dumps) - only the *source
map at read time* differs.

**Direct observation** (`CHERRY_KV_DEBUG=1`, L-020a4 tree with the refusal lifted and no cap, the run that
fails A3 at generated position 55): the round stream of the A3 window contains `base 511 rows 4 acc 1`
(the accepted draft sits at position 512, over the 512 boundary of tile 384..511) and, in the B arm,
`base 510 rows 4 acc 2`, with `seal: res 0 slot 0 384->512 (committed 513)` in the same window. A passing
turn's crossing round has `acc` small enough that no accepted row passes the boundary.

**Discriminators (same binary, same corpus, width 3, each a full `spec-mt g2/deep131072 --steps 64`):**

| configuration | result | reading |
| --- | --- | --- |
| uncapped, seal lag 0 | A3 fails at generated position 55, 9 mismatches (L-020a3 recorded the same failure at width 1) | the crossing round |
| `CHERRY_KV_SEAL_LAG=128` / `=640` | PASS x6 turns | no tile seal inside the decode window: both arms read the ring for the same keys |
| `AUX_NO_ATTN3=1` (attn2 decode path) | PASS x6 turns | the same drift, but its magnitude stays under this corpus's flip margin - a mask, not a fix |
| capped (the L-020a4b fix) | PASS x6 turns, `max \|dlogit\| 0.00e0` | no round crosses the grid |

**Falsified models - do not re-try.**

1. *"spec=2 writes rejected ghost rows into the seal's only source (the bf16 tail ring), and the reuse path
   lets a seal consume one."* Impossible by window arithmetic. A ghost row is written at `pos % tail_cap`
   for `pos >= committed`; `seal_upto` consumes only cells below `committed`; every committed position's
   cell is rewritten by the pass that commits it. For a ghost to take the cell of a committed `q` it must
   sit at `q + k * tail_cap`, i.e. the frontier must run `>= k * tail_cap - rows` (~1272 rows at
   `tail_cap` 1280, `rows` 8) past `q`, while `q`'s tile was already sealed once the frontier was
   `seal_lag + 128 + rows` (<= 776 with the clamped `seal_lag <= tail_cap - 640`) past it. So the
   `kv_tail` "commit-only writes" design (skip the ring write when `spec == 2`, then copy the accepted rows
   into the ring before `seal_upto`) has nothing to fix - and its copy step is not implementable as
   sketched: `bkv` is *per-visit* scratch, so after a pass it holds only the **last layer visit's** rows
   (the L-007 wrong-layer trap); a correct variant would need a second shadow ring written per visit plus a
   copy kernel, for zero measured effect. The "audit-dump trap" note above (spec-stream ring cells holding
   verify-era rows) is the same harmless effect, misread as corruption.
2. *"The bug needs the KV restore / fork path (checkpoint copy + snapshot resume)."* It does not: it needs
   a crossing round with an accepted row past the boundary, which fresh attach also gets. Fresh-attach
   `spec-check` stays clean only because the rows past the boundary there were all rejected drafts, so the
   drift never entered a compared position - which also explains "crossing rounds are not always lossy".
3. `spec_verify_cap` (L-020a3) capped rows to "the remainder of the current *sealable* tile" and moved
   failures elsewhere. The boundary that matters is the **plain row's own frontier**
   `floor((pos - seal_lag) / 128)`, not whatever tile happens to be sealable at round time - do not re-land
   the old formulation.

**The fix (engine L-020a4b).** `Engine::spec_rows_cap(pos0)` = how many positions share the round anchor's
seal tile (`seal_grid(pos) = max(0, pos - seal_lag) / 128`, so the cap is also exact for a non-multiple-of
128 lag); `run_cb` refuses a `spec == 2` batch whose run straddles the grid (hard error, so a future caller
cannot silently reintroduce the drift); serve's round width applies the cap - a boundary-adjacent anchor
drafts nothing and falls through to the existing plain tick, which already flushes a pending conv rewind;
`spec-check` applies the cap and runs such an anchor as a plain `spec=1` pass after `spec_flush_rewind`.
Per-round sealing (`spec_after_round -> seal_upto_tagged`) stays as L-020a landed it; `bkv` stays bf16 for
KVarN slots (root cause 1). `spec_attach`'s KVarN refusal, serve's two `kvarn_pool()` guards and the
`kvarn_pool()` predicate itself are deleted.

**Cost.** Only the one round that crosses a grid boundary is truncated: one in 128 positions (~3 % of
rounds at width 3, ~6 % at width 7). deep131072 stock drafter, A3: 79 drafted / 35 accepted with the cap -
identical to uncapped; A4 74/37 vs 79/36. Resumed/fresh acceptance ratio 0.87..1.00 (gate floor 0.50).

**Gates (cherry, RX 6900 XT, `CHERRY_TUNE_DIR=~/.cache/cherry-inkling2`; recipes `full=kvarn4;swa=q8_0`,
`full=kvarn6;swa=q8_0`, mixed `full=kvarn6:kvarn6,q8_0:q8_0,kvarn4:kvarn4,q6_0:q6_0,...;swa=q8_0`,
balanced; spec gates with `CHERRY_RESERVE_MIB=256` - a KVarN pool page is 3.4 MiB, so the drafter plus the
1024-page pool floor does not fit beside `CHERRY_RESERVE_MIB=1024` on a 16 GiB card, a pre-existing boot
refusal unrelated to this change; state/park gates with 1024):**

| gate | balanced | kvarn4 | kvarn6 | mixed |
| --- | --- | --- | --- | --- |
| `spec-mt g2/deep131072 --steps 64 --width 3` | PASS 0 x6 | PASS 0 x6 | PASS 0 x6 | PASS 0 x6 |
| same, `--width 1` | PASS 0 x6 | PASS 0 x6 | PASS 0 x6 | - |
| same, `--draft intuit` | PASS 0 x6 | PASS 0 x6 | PASS 0 x6 | PASS 0 x6 |
| `spec-mt ref/long --steps 64 --width 3` | PASS 0 x6 | - | PASS 0 x6 | PASS 0 x6 |
| `spec-check g2/deep131072 --prompt 508` (kvarn6 `--widths 0,1,2,3,4,7`, the rest `0,1,3,7`) | 0.00e0 | 0.00e0 | 0.00e0 | 0.00e0 |
| `spec-check ref/long` (same width sets) | 0.00e0 | 0.00e0 | 0.00e0 | 0.00e0 |
| `state-check ref/long` (RESERVE 1024) | 8/8 bit-identical | 8/8 | 8/8 | 8/8 |
| `park-check ref/long --ctx 2048,16384` (RESERVE 1024) | 12/12 | 12/12 | 12/12 | 12/12 |

`selftest` (full, and `--filter kv`; `CHERRY_RESERVE_MIB=1024`, balanced recipe - the KV cases sweep the
formats themselves) on the final binary: 0 FAIL.
