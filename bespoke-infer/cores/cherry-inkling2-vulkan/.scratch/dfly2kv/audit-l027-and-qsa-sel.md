# Read-only safety audit — L-027 plan and `qsa_sel` tie-breaking

Audit date: 2026-11-28. Audited HEAD: `dbc9527ad5c19144a3cd7cdefac90d196cf20064`.

Constraints honored: no GPU, no Cargo, no Git writes, no repository edits. This report is the only file written.

## Bottom line

1. **`9c4f38d` is the deterministic-tie-breaking regression commit, but it did not literally remove code present in `30c7bb6`.** The deterministic serial emitter first appears in `7d0dfca`; `9c4f38d` removes it and restores parallel atomic emission. HEAD has the same `qsa_sel.comp` blob as `9c4f38d`. This mechanism matches the recorded 32k `0/27/50` nondeterminism.
2. **`30c7bb6` itself is malformed despite its commit message.** Both emission loops are empty and sparse-row padding is absent. It is not a valid D-DET baseline.
3. **The L-027 plan is not safe to implement verbatim.** Card A has a wrong Q4_K dequant sketch, a verify-width bug for W=2, an undrained deferred-seal lifecycle, and missing GPUVM geometry/slack checks. Card B's router relay is underspecified in ways that can deadlock or read incomplete `rlog`, and its mirror selector does not match the effective baseline kernel for multi-row batches.

Severity: **BLOCKER** = can corrupt state, break exactness, or deadlock; **HIGH** = wrong for a supported shape/config or missing a required safety invariant; **MEDIUM** = specification/test gap that can hide a consumer-visible failure.

---

## 1. `qsa_sel.comp`: exact history and verdict

### 1.1 What each snapshot actually contains

| Snapshot | Evidence | Actual behavior |
|---|---|---|
| `30c7bb6` | `30c7bb6:bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/qsa_sel.comp:119-140` | The `key > thresh` and `key == thresh` loops load scores but contain no emission statements. Lines 141-145 contain only comments; there is no final `-1` fill on the sparse path. |
| `7d0dfca` (`9c4f38d^`) | `7d0dfca:bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/qsa_sel.comp:121-139` | Thread 0 walks `b = 0..nblk_g` twice: first all keys above threshold, then threshold-equal keys in ascending block-id order; pads the remainder with `-1`. This is D-DET. |
| `9c4f38d` | `9c4f38d:bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/qsa_sel.comp:118-153` | Replaces the serial walk with per-lane `atomicAdd(s_out)` for both passes, followed by parallel padding. |
| HEAD | `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/qsa_sel.comp:119-153` | Same parallel atomic emitter as `9c4f38d`. |

Blob identities confirm HEAD was not subsequently repaired:

```text
30c7bb6 qsa_sel.comp = fb564ae75bd5d2a6f148c0c97e11b2adf1f757fa
7d0dfca qsa_sel.comp = 03a73cb51bef32013b4d9be68f7d9ab2cf5035f8
9c4f38d qsa_sel.comp = 9132f28c97ea66beec472150f969cb63025a81f4
HEAD     qsa_sel.comp = 9132f28c97ea66beec472150f969cb63025a81f4
```

`git show 30c7bb6` confirms that commit removed the old atomic statements but did not insert the serial emitter promised by its subject. `git show 7d0dfca` is the commit that actually inserts the serial emitter, alongside the short-lived `ubit` scaffolding.

### 1.2 Why HEAD explains the 32k nondeterminism

- The histogram determines only a 16-bit cutoff, not which tied blocks fill the remaining slots: `qsa_sel.comp:100-118`.
- HEAD assigns output slots by atomic arrival order: `qsa_sel.comp:129-132` and `qsa_sel.comp:145-148`.
- When the cutoff bin has more candidates than remaining slots, both the selected subset and its order can change between visits. Even an unchanged subset can be gathered/accumulated in a different order.
- The source comment's claim that “Determinism of the SELECTED SET is unchanged” is false for an oversubscribed cutoff bin: `qsa_sel.comp:12-13`.
- The recorded failure matches this mechanism exactly: `engine/LOG.md:2133` reports union=1 `27/0/48` and union=0 `27/50/0`; `kernel-kb/records/2026-11-28_l024c-dunion_attempt01.md:39-43` attributes the moving failure positions/counts to `qsa_sel` threshold-bin atomic order.

This is a code/history diagnosis, not a fresh GPU reproduction. No GPU was used.

### 1.3 Why the current test did not catch it

`engine/src/selftest.rs:1525-1561` uses 513 all-zero blocks with K=512. It checks only range and uniqueness (`selftest.rs:1553-1555`). Any 512 distinct blocks from the 513 pass, so neither the exact ascending subset nor exact ordering is asserted.

The offline oracle already encodes the intended order: `tools/qsa_sel_replay.py:37-42` concatenates ascending `key > thr` indices with ascending `key == thr` indices. It is not integrated into the GPU selftest.

### 1.4 Required disposition

Restore the `7d0dfca` serial ascending emitter **without** the removed `ubit` field, or replace it with a proven deterministic parallel prefix/count scheme. Do not wholesale-revert `9c4f38d`: that would also undo unrelated union-gather/uhead fixes.

Add a tie-dense GPU test that compares the full `sel[]` list, not just its set, and repeat it enough times to expose atomic scheduling. Include at least:

- more cutoff-equal candidates than slots;
- equal high-16 keys with different low-16 float bits;
- all-zero scores;
- `nblk_g = K + 1`;
- exact expected order `[all > threshold ascending, then == threshold ascending, then -1 padding]`.

---

## 2. Card A — device draft→verify handoff

### A-1 — BLOCKER: the Q4_K helper sketch omits the high scale bits

Plan: `plan-l027-device-verify-and-router-fuse.md:157-166`.

The sketch computes `y = d1 * (q & 15) - mn1` and `y = d1 * (q >> 4) - mn1`. That is not the Rust reference. The reference adds the 6-bit scale's high bits before multiplication:

- `bespoke-infer/sdk/weights/src/gguf_dequant.rs:81-87`: `sm(j)` returns the full 6-bit scale/min pair.
- `bespoke-infer/sdk/weights/src/gguf_dequant.rs:91-100`: `y[j+l] = d1 * ((q & 0xF) + hi1) - mn1`; `y[j+32+l] = d2 * ((q >> 4) + hi2) - mn2`.

For Q4_K, `hi1/hi2` are zero, but the scale value itself is the full 6-bit `s1/s2` from `sm(2*n)` / `sm(2*n+1)`. Implementing the plan's literal `b1 & 15` / `b1 >> 4` expressions produces wrong embeddings whenever those high scale bits are nonzero. H0 and H1 would then diverge before any acceptance math runs.

Required: specify the complete per-64 chunk mapping, including `sm(2*n)`, `sm(2*n+1)`, and the exact add-before-multiply order. Keep the existing bitwise H0/H1 tests, but make the shared helper a direct transcription of `gguf_dequant.rs:78-101`.

### A-2 — BLOCKER: H2 uses the recorded power-of-two bucket as the real draft width

Plan: `plan-l027-device-verify-and-router-fuse.md:267-268` says H2 can take `w = n - 1` because “the verify batch row count IS `w+1`.” H2 then uses that value for comparisons, `final`, `rows`, `rewind_next`, and emit IDs: plan lines 209-217.

That equality is false for W=2:

- Actual verify rows = 3.
- `segment_cb` records `nb = n.next_power_of_two()` = 4: `engine/src/engine.rs:2492-2503`.
- `record_into` therefore receives `n = 4`, so the proposed H2 push gets `w = 3`.
- H2 reads a nonexistent fourth draft/candidate row and publishes `rows = 4`; `rewind_next` and the emit list are also wrong.

H1 already avoids this by guarding with `tick_n(p.tick)` (plan line 189). H2 must derive `w = tick_n(p.tick) - 1` device-side, or receive the true row count through a cache-keyed value. Also assert `tick_nout(p.tick) == tick_n(p.tick)` for this greedy path.

The standing G3 recipe uses only widths 0 and 3 (plan line 532), so it misses this bug. Add W=2 explicitly; preferably test every W=1..7 through the real record/replay path.

### A-3 — BLOCKER: deferred KVarN seal has no terminal/error drain

Plan: `plan-l027-device-verify-and-router-fuse.md:269-277` defers `spec_after_round`'s seal into `Engine.pending_seal`, submitted only by the next `spec_round_begin`.

The current seal path advances host-visible `c.sealed` before submission: `engine/src/engine.rs:3167-3176`. The plan explicitly preserves that host update. If no next handoff round begins, the GPU seal never runs while the host believes the frontier advanced.

Concrete exit paths:

- A stop ID, disconnect, or `max_tokens` can end the job immediately after `spec_after_round`: `src/serve.rs:831-870`.
- Job completion calls `spec_off`: `src/serve.rs:875-890`; current `spec_off` only flushes conv rewind and clears ctl: `engine/src/engine.rs:3594-3605`.
- A failed next `spec_round_begin` also leaves the previous `pending_seal` unsubmitted.
- The final plain tick can overwrite the tail-ring source before the seal executes.

Result: stale/unsealed pool tiles with an advanced host frontier, poisoned later turns, and incorrect park/fork state. Plan A.6's claim that a refused next round leaves “seal/tick state still the host's” (plan lines 319-321) is not true once a previous seal is deferred.

Required: define one drain path for `pending_seal` before every plain tick, detach, job end, rollback, and error exit. Either submit/wait it, or submit it in the same ordered submission as the final dependent work. If it is dropped, roll back `c.sealed` and any other host frontier state. Add a terminal-round test at a KVarN seal boundary followed by a new turn/state move.

### A-4 — HIGH: embedding BDA allocation lacks required trailing slack and geometry checks

Plan: `plan-l027-device-verify-and-router-fuse.md:230-237` copies the raw tensor into a `Place::Host` arena but does not request trailing slack.

For the stated geometry:

```text
201024 rows * 10368 B/row = 2,084,216,832 B
2,084,216,832 mod 4096 = 0
```

The plan's `2,086,383,040 B` figure is incorrect. More importantly, the real tensor size is an exact 4096-byte multiple. `Arena::alloc` only rounds the request to 256 bytes: `engine/src/gpu.rs:478-494`; it adds no guard page/slack. The recorded GPUVM dead end requires at least 64 trailing bytes for exactly page-sized weight allocations: `kernel-kb/deadends.md:26`.

Required:

- Allocate `info.nbytes + 64` (or more), while writing only `info.nbytes`.
- At attach, validate `token_embd.weight` is Q4_K, `dims[0] == D`, `row_bytes == 10368`, and `vocab_used <= dims[1]`.
- Validate `token_embd_norm.weight` is F32 with exactly `D * 4` bytes before enabling H0. The old host path performs this check at `engine/src/engine.rs:3800-3802`; the new predicate in plan lines 116-120 does not.
- Keep every load within the final real superblock even if a vectorized loader is introduced later.

### A-5 — HIGH: the new round API must not bypass `run_cb`'s safety planning

Plan: `plan-l027-device-verify-and-router-fuse.md:278-289` describes `write_tick` followed by `segment_cb`, but does not require sharing the pre-submit planning currently inside `run_cb`.

That planning includes:

- KVarN seal-tile straddle refusal: `engine/src/engine.rs:2808-2819`;
- QSA stream/frontier eligibility: `engine/src/engine.rs:2837-2863`;
- short-context QSA-chain decision: `engine/src/engine.rs:2864-2870`;
- same-sequence D-UNION eligibility: `engine/src/engine.rs:2871-2883`;
- host-resident KV refusal in `segment_cb`: `engine/src/engine.rs:2481-2486`.

Required: factor this into a shared batch-plan function used by both `run_cb` and `spec_round_begin`. Do not duplicate only the happy path. The straddle refusal is a losslessness invariant, not optional validation.

### A-6 — MEDIUM: `precise` placement must prove no FMA/reassociation

Plan: `plan-l027-device-verify-and-router-fuse.md:177-180` and risk item `577-580`.

The intended order is `(x * x)` then sequential `s2 + product`, followed by division, `s2 + eps`, sqrt, reciprocal, and `(x * inv) * gain`. Marking operands individually is not a substitute for proving the final add/sub/mul expressions are not contracted or reassociated. Q4_K likewise requires separate multiply and subtract rounding.

Required: emit explicit rounded temporaries, use `NoContraction`/equivalent where needed, and retain the RADV ISA check. Bitwise H0/H1 tests must cover random real rows and scale-heavy rows, not only finite-output checks.

### A-7 — MEDIUM: replay-cache sentinel migration is omitted

Current draft replay uses `usize::MAX` as the rewind-only key: `engine/src/engine.rs:3759-3768`. Changing draft keys to `(w, dev)` (plan lines 128-131) must migrate that sentinel too. Otherwise the code either fails to compile or aliases a real draft entry.

---

## 3. Card B — router fusion, packed controls, conv grid

### B-1 — BLOCKER: router relay can deadlock or read incomplete `rlog`

Plan: `plan-l027-device-verify-and-router-fuse.md:406-430`.

Four synchronization details are missing or unsafe:

1. **Exactly one counter increment per workgroup is not specified.** The pseudocode places `atomicAdd(rdone)` in “Phase 2” without a lane/subgroup guard. If every wave executes it, VR=0 produces `128 * 4 = 512` increments and VR=1 produces `128 * 8 = 1024`; no invocation sees `done == 127`, so routing never runs.
2. **VR=1 has no workgroup execution barrier before publishing completion.** One leader can increment after its own wave stores while the other seven waves are still writing their rows. `memoryBarrierBuffer()` orders memory; it does not wait for sibling invocations. The last workgroup's leader can therefore read incomplete `rlog`.
3. **The “closing wave” calls workgroup `barrier()` while other waves do not participate.** Plan lines 421 and 425 put `barrier()` in a winner-only path. A compute `barrier()` requires every invocation in the workgroup to enter the same dynamic barrier; winner-only use is invalid. This is especially broken for the 512-thread VR=1 shape.
4. **No acquire/release semantics are specified on the relay atomic.** Under the enabled Vulkan memory model (`engine/src/gpu.rs:220-221`), coherent loads avoid stale scalar-cache lines but do not create a cross-workgroup happens-before relation. `memoryBarrierBuffer()` is per-invocation ordering, not a substitute for release/acquire synchronization.

Required relay structure:

- all waves finish their stores;
- a workgroup-wide `barrier()` makes completion uniform;
- exactly one elected invocation performs a device-scope acquire/release atomic increment;
- a second workgroup-wide barrier broadcasts whether this WG won;
- either all invocations of the winner WG participate in ranking, or the single winning subgroup uses `subgroupBarrier()` plus `memoryBarrierShared()` for its private LDS;
- the winner acquires prior WG publications before reading `rlog`;
- reset `rdone` only after all expected increments and winner work are complete.

Khronos barrier rule: all workgroup invocations must enter the same static compute barrier (<https://registry.khronos.org/OpenGL-Refpages/gl4/html/barrier.xhtml>). `memoryBarrierBuffer` is described as ordering accesses from a single invocation (<https://registry.khronos.org/OpenGL-Refpages/gl4/html/memoryBarrierBuffer.xhtml>).

### B-2 — BLOCKER: mirror selection uses raw tune choice, not the effective baseline choice

Plan: `plan-l027-device-verify-and-router-fuse.md:500-504` maps raw `3000..3999` to VR=1 (mmv6).

Actual `mmv_l` first reads the raw choice, then forces every `100..3999` choice to `0` when `nb > 1`: `engine/src/engine.rs:1216-1220`. Therefore, for a 4- or 8-row verify batch, a raw mmv6 choice still executes **mmv VR=0**, not mmv6. The plan would execute VR=1 and change reduction order/associativity.

Required: centralize the exact effective-choice transformation, including the batch-1 restriction and any other rewrites, and gate the fused/packed shader on that effective choice plus `nb`. For this model's F32 router/control tensors, VR=1 is only a valid mirror when the baseline truly dispatched mmv6 for that row bucket.

### B-3 — HIGH: `ctrl_down_packed` batch domain contradicts the host gate

Plan: `plan-l027-device-verify-and-router-fuse.md:454-460` assumes `NB`/`n <= 8`. Plan line 479 gates on `k.n <= CTL_GROUP_ROWS` and incorrectly annotates that constant as 16.

Actual `CTL_GROUP_ROWS` is 64: `engine/src/engine.rs:525-526`. Actual `mmv_l` chunks at 16 rows: `engine/src/engine.rs:1213-1243`. Thus the proposed single packed dispatch is asked to cover n=16/32/64 without a specified NB/b0/chunk contract.

Required either:

- restrict the packed path explicitly to `k.n <= 16`; or
- specify `NB = 16`, `grid.y = ceil(n/16)`, `b0 = gl_WorkGroupID.y * 16`, and the exact per-chunk guards/push values for n=32/64.

Do not silently use the plan's `n <= 8` assumption under a 64-row host gate.

### B-4 — HIGH: router fusion gate does not match all actual baseline routes

Plan: `plan-l027-device-verify-and-router-fuse.md:445-449` uses `!prefill` and a nonexistent `self.profskip`-style condition.

At the actual router site, `prefill` has not yet been computed (`engine/src/engine.rs:2231-2244`). More importantly, `mmv_l` routes n>=2 to `gemm` when `AUX_PF_FAM=dense` is set: `engine/src/engine.rs:1201-1204`, with the env parser at `engine/src/engine.rs:74-77`. The fused mmv mirror would then replace a GEMM baseline and break bit-exactness.

Required: gate on the same effective route as `mmv_l`, including `k.pf()`, `n >= 2 && pf_fam("dense")`, emulation, and the actual `skip("moe")` behavior. Use existing symbols; do not introduce a parallel `profskip` convention.

### B-5 — MEDIUM: conv grid reduction assumes an unenforced one-run invariant

Plan: `plan-l027-device-verify-and-router-fuse.md:485-493` changes mode-2 `grid.y` to 1 whenever `k.spec == 2`.

`conv.comp:73-89` launches one potentially live workgroup per sequence's first row. Current serve/spec-check callers use one sequence, but `run_cands_spec(..., 2)` is public and no one-run assertion enforces this. A multi-sequence spec=2 batch would lose all but the first run's convolution outputs/state.

Required: gate on an explicit actual `nseq == 1` batch-plan value, or add an assertion at the spec=2 API boundary. Otherwise keep `grid.y = k.n`.

### B-6 — MEDIUM: Card B changes are absent from the replay-cache key

Current segment key: `engine/src/engine.rs:2498`. Card A adds `dev`, but Card B does not add router-fuse/control-pack state or effective mirror choice. A CB recorded with one arm can be replayed after the other arm is selected.

The plan avoids this for measurement with `AUX_NO_REPLAY=1` (plan lines 549-552), but that does not make the runtime ledger toggles correct. Add the relevant arm/mirror bits to the key or invalidate the cache whenever selection changes.

### B-7 — MEDIUM: full push layouts/offset assertions are missing for Card B

No proven arithmetic error in the stated totals:

- Card A H-block: 8×u64 + 4×u32 + f32 = 84 B; offsets `0,8,...,56,64,68,72,76,80`.
- `ctrl_down_packed`: 9×u64 + tick u64 + eight u32 + alpha f32 + nmul u32 + tabs u64 = 128 B if it mirrors the full mmv push tail.
- `ctrl_post_packed`: 18×u64 + tick u64 + three u32 = 164 B.

`Push::p/u/f` already applies scalar alignment: `engine/src/gpu.rs:636-663`. However, B.1 does not give a complete field order, and B.2/B.3 give only approximate layouts. Prior L-024c work had to correct a blueprint push size/offset (`engine/LOG.md:2119-2122`).

Required: write the exact GLSL declaration and Rust builder side by side, assert the byte length, and verify reflected offsets with `spirv-val` before GPU use.

---

## 4. Checks that are sound in the current plan

These are not blockers if the findings above are fixed:

- **Cross-CB ordering:** `Rec::begin` arms a full barrier for the first command (`engine/src/gpu.rs:714-723`), and `Rec::sync` emits compute/transfer → compute/transfer/indirect dependencies (`engine/src/gpu.rs:743-775`). One `queue_submit` containing seal/draft/verify on the same queue preserves order.
- **Host visibility:** each `Rec::end` emits SHADER_WRITE/TRANSFER_WRITE → HOST_READ before the fence (`engine/src/gpu.rs:881-903`). `mb.hand` in `Place::Device` is the correct mapped arena; the known stale-host-read problem applies to `Place::Host`, not this BAR choice (`kernel-kb/hardware/gfx1030/coherency_reads.md:7-14`).
- **H1/H2 placement:** H1 before the embedding RMS norm and H2 after topk stage 2 plus `d.inject` are correctly ordered. The actual tail is `engine/src/engine.rs:2738-2757`; final candidates are written by topk stage 2 at `topk.comp:101-123`.
- **Packed ctrl_post aliasing:** shared `cur` is read-only; the three attention controls write distinct `b.nrm[j]` outputs (`engine/src/engine.rs:1799-1803`, `2361-2373`). Z-packing those items does not introduce an output write race.
- **BDA alignment:** arena suballocations are 256-byte aligned (`engine/src/gpu.rs:116`, `478-484`). Row pitches 10368, 9216, 18432, and 256 are all 16-byte multiples, so `V4` loads are aligned once the embedding allocation has proper slack/geometry.
- **No pointer-table or new indirect-dispatch hazard:** the plan passes bases in push constants and uses direct dispatches. That matches the GPUVM boundary recorded at `kernel-kb/deadends.md:42`.

---

## 5. Minimum plan amendments before implementation

1. Restore/prove deterministic `qsa_sel` ordering and replace the set-only selftest with an exact-list oracle.
2. Correct the Q4_K helper to include the full 6-bit scale mapping and exact rounded operation order.
3. Derive H2's width from `tick_n`, and test W=2 plus all W=1..7.
4. Add a mandatory deferred-seal drain on every terminal/error/plain-tick path, with host-frontier rollback if a seal is discarded.
5. Add embedding allocation slack and all embedding/gain geometry checks at attach.
6. Share `run_cb`'s KVarN/QSA batch planning with the new handoff API.
7. Rewrite the router relay with one increment per WG, uniform workgroup barriers, and device-scope acquire/release synchronization.
8. Select mirrors from the effective post-rewrite choice, including the `nb > 1` mmv6→mmv rule and `AUX_PF_FAM` route.
9. Resolve the ctrl-down n<=8 versus CTL_GROUP_ROWS=64 contradiction.
10. Key replay caches on Card B arms; add exact push-layout reflection checks and an explicit one-run guard for the conv grid optimization.

## Verification limits

No shader compiler, Cargo build/test, GPU execution, or page-fault probe was run, per instruction. Findings are based on Git object contents, current source, the L-027 plan, recorded kernel-kb/LOG evidence, and static arithmetic. The `0/27/50` explanation is strongly supported by the code and existing recorded runs, but was not re-measured.
