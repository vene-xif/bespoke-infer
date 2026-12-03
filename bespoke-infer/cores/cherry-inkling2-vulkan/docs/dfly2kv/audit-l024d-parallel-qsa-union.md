# L-024d parallel QSA union audit

## Verdict

**NOT READY for `omp-cc-worker` as written.**

Audited plan: `plan-l024d-parallel-qsa-union.md` against HEAD `dbc9527ad5c19144a3cd7cdefac90d196cf20064`.

Correctness blockers:

1. **24d-A leaves inactive `bm[]` rows uninitialized but reads all four rows.** For `nrow=2` or `3`, the proposed zero loop clears only `nrow*2048` words, while both count and emission OR `bm[0..3]` unconditionally. This can inject arbitrary LDS bits into `U`, `nu`, and emitted entries.
2. **T1 is not bit-exact and is functionally wrong as specified.** `acc2` has no row index. Hoisting the row loop writes every row into the same locations; after the loop only row `nrow-1` survives, and the readout adds that row's partials to every `outacc[r]`.

Required plan corrections, not current OOB defects:

- Phase 6 omits the bounds table's explicit `max_entries` clamp. The accepted-input invariant proves `32*nu < max_entries`, so the supplied loop is safe as written; make the bound explicit to remove the internal contradiction.
- The new `qsa_union` prefix is safe on gfx1030 wave64, but four subgroups are not unconditionally pinned on devices where `Gpu.wave64 == false`. Gate the path or size `cs2` for the actual subgroup count.

T2 is statically bit-exact and within the LDS cap. The proposed union prefix/emission order is otherwise sound.

## Scope and method

- Read-only audit. No repository edits, GPU work, Cargo command, or Git write.
- The worktree has unrelated modifications, including `engine/src/engine.rs`; all audited source came from `git show HEAD:<path>`, not the worktree.
- Relevant context read: component rules, engine LOG L-024c, kernel-kb index/dead ends, gfx1030 subgroup facts, L-024c record, `common.glsl`, `kv.glsl`, pipeline creation, recorder synchronization, and existing QSA selftests.
- Both HEAD shaders compiled with `glslc -O --target-env=vulkan1.3 -Ishaders`; `spirv-dis` confirmed local size and push offsets. Local `spirv-val` incorrectly prints usage for valid piped/memfd input; issue reported. No SPIR-V validation success is claimed.

## 1. Barrier audit

### `qsa_union.comp` at HEAD

| Site | Control flow | Result |
| --- | --- | --- |
| L30 | After the all-thread `bm` zero loop | Uniform; safe |
| L41 | After the `tid==0` serial gather | Divergent producer, uniform reconvergence before barrier; safe |

The fail-closed guard L20-L26 is push-constant-uniform, so every invocation returns before both barriers. No lane-divergent barrier skip exists at HEAD.

### Proposed 24d-A

The six proposed barriers are:

1. after `bm` zeroing;
2. after parallel `sel` gather / `wmax` atomics;
3. after `subgroupElect()` publishes `cs2[]`;
4. after thread 0 converts subgroup totals to exclusive bases;
5. after parallel emission;
6. after tail clearing.

All six are outside lane-divergent loops/conditionals in the supplied design. The uniform guard still returns on all threads. `subgroupInclusiveAdd(run)` is reached by all 256 invocations after the per-thread count loop. Therefore **no proposed barrier itself has a lane-divergent skip**, provided the worker does not move one inside a variable-trip loop or a lane predicate.

The barrier does not cure blocker B1: clearing only active rows while reading four rows is an initialization bug, not a synchronization bug.

### `attn_qsa_u.comp` at HEAD

| Site | Purpose | Control flow | Result |
| --- | --- | --- | --- |
| L45 | Early-exit partial zeroing | Inside `for r < nrow`; outer exit condition and loop bound are WG-uniform | Safe; all threads execute the same number of barriers |
| L60 | Publish `QS`, `S`, `AM`, `VAD`, `VSC` initialization | After all-thread staging loops | Safe |
| L223 | Publish phase-1 `S`/`AM`/V metadata | After `if (t < NK)` reconvergence | Safe |
| L234 | Publish per-subgroup maxima | After uniform subgroup reductions | Safe |
| L237 | Make all subgroup maxima visible | Uniform | Safe |
| L249 | Publish per-subgroup exponential sums | After uniform staging/reduction | Safe |
| L258 | Publish `m/l` output and initialize `outacc` | After `t<48` predicate reconvergence | Safe |
| L277 | Publish each `VT[grp]` stage | Inside uniform `sub < NK/16`; after divergent decode branches reconverge | Safe |
| L291 | Publish each row's `acc2` partials | Inside uniform `r < nrow`; after lane-divergent writer predicate | Safe |
| L300 | Protect `acc2` before the next row overwrites it | Inside uniform `r < nrow`; after `t<48` readout | Safe |

For `nrow=4`, the active path executes 6 pre-phase-3 barriers plus `8*(1+2*4)=72` phase-3 barriers: **78 total**. The early-exit path executes `nrow` barriers and returns uniformly.

### Proposed T1

The three proposed phase-3 barriers per `sub` are all uniform, so T1 introduces **no divergent barrier skip**. Its blocker is the missing row dimension in `acc2`, not barrier placement.

## 2. Subgroup and wave64 audit

### HEAD `attn_qsa_u`

- `subgroupMax`, `subgroupAdd`, `subgroupElect`, and `subgroupShuffleXor` are called in uniform control flow.
- The shader contains wave32-looking predicates, but its actual LDS contract is wave64:
  - `red[12][4]` is written at `red[i][gl_SubgroupID]` and read only at indices `0..3`;
  - `acc2[NSUB][16][24]` is specialized with `NSUB=4`;
  - phase 3 folds `w < gl_NumSubgroups`.
- On wave32, `gl_NumSubgroups=8`: the stores already address past both four-entry arrays, and the fixed `0..3` reads omit half the subgroup results. The fallback predicates do not make the shader wave32-safe.
- `Gpu::pipe` requests `required_subgroup_size(64)` only when `self.wave64` is true (`gpu.rs:414-419`). On gfx1030 this is true, and `compute_full_subgroups` is enabled. Thus 256 threads form exactly four full subgroups.
- gfx1030 hardware notes independently confirm wave64 / four subgroups.

### Proposed `qsa_union`

- `subgroupInclusiveAdd(run)` is valid and uniformly invoked.
- With wave64, subgroup `s` owns thread/chunk IDs `64s..64s+63`, hence contiguous word ranges `512s..512s+511`. Four subgroups cover all 2048 bitmap words.
- `cs2[gl_SubgroupID]` and the thread-0 `q < gl_NumSubgroups` scan require exactly four subgroups. `cs2[4]` is safe on gfx1030.
- This is a **new hard wave64 dependency** for `qsa_union`; HEAD `qsa_union` has no subgroup operations.
- `gpu.rs` does not unconditionally force wave64. On a device with `wave64=false`, native wave32 gives eight subgroups and `cs2[4]` is out of bounds; native smaller subgroups are worse.
- Required correction for a portable plan: gate union dispatch on wave64, or size/scan `cs2` for the actual subgroup count. An eight-entry `cs2` covers wave32 and raises the proposed total by only 16 B.

## 3. LDS totals

All sizes below are bytes. Unused `common.glsl::wg_red[128]` is absent from the optimized HEAD SPIR-V and is not counted.

### `qsa_union`

| HEAD | Bytes |
| --- | ---: |
| `bm[4][2048]` uint | 32,768 |
| **HEAD total** | **32,768** |

| Proposed 24d-A | Bytes |
| --- | ---: |
| `bm[4][2048]` uint | 32,768 |
| `cs[256]` uint | 1,024 |
| `cs2[4]` uint | 16 |
| `wmax`, `sU`, `snu` uint | 12 |
| **Proposed total** | **33,820** |

- Cap: 40,960 B. Proposed total is 7,140 B under the cap.
- The plan's “≈33.8 KiB” / “≈33,804” figures are off. Exact source-declared total is **33,820 B = 33.03 KiB**.
- `cs[c]=run` is not consumed by the shown algorithm; the inclusive result `s` is sufficient. Removing `cs[]` and using `cs2[8]` would total 33,804 B, matching the plan's later number while covering wave32.
- Even `cs2[256]` for broader subgroup portability would remain below 40 KiB.

### `attn_qsa_u`

| Array | HEAD bytes | T2 bytes | T3 UC=40 bytes |
| --- | ---: | ---: | ---: |
| `QS[4][3][32]` vec4 | 6,144 | 6,144 | 6,144 |
| `S[4][3][NK]` float | 6,144 | 6,144 | 7,680 |
| `VT[16][128 or 129]` float | 8,192 | 8,256 | 8,192 |
| `acc2[4][16][24]` float | 6,144 | 6,144 | 6,144 |
| `red[12][4]` float | 192 | 192 | 192 |
| `AM[NK]` uint | 512 | 512 | 640 |
| `VAD[NK]` uint64 | 1,024 | 1,024 | 1,280 |
| `VSC[NK]` uint | 512 | 512 | 640 |
| **Total** | **28,864** | **28,928** | **30,912** |

- HEAD: 3,904 B under the 32,768 B cap.
- T2: 3,840 B under the cap.
- T3 UC=40: 1,856 B under the cap, but T3 is explicitly not bit-exact and out of the requested T1/T2 approval.
- UC=48 totals 32,960 B and UC=64 totals 37,056 B; both exceed the cap as the plan states.
- A naive row-indexed fix for T1, `acc2[4][4][16][24]`, replaces 6,144 B with 24,560 B and totals **47,296 B**, 14,528 B over cap. T1 cannot be repaired merely by adding a row dimension within the current LDS budget.

## 4. `uhead` emission and tail bounds

### Host allocation and dispatch

- `qsa.rs:132-134` allocates exactly `8 + max_entries` u32 entries, with `max_entries=4*kblk+64`, plus 12 B for `qargs`.
- `engine.rs:149-152` uses `nch_cap=ceil(max_entries/32)+3`, leaving the union chunks plus three window/merge chunks.
- `engine.rs:2033-2051` dispatches one `qsa_union` workgroup, requests a full recorder barrier, then dispatches `attn_qsa_u` indirectly from `qargs`.
- `Rec::barrier` is lazy but `dispatch_indirect` emits the full memory barrier before the indirect read (`gpu.rs:743-775`, indirect dispatch path). Header/entry visibility and `INDIRECT_COMMAND_READ` ordering are correct.
- Push layouts were confirmed from HEAD SPIR-V: `qsa_union` 48 B, offsets 0/8/16/24/32/36/40/44; `attn_qsa_u` 148 B, final `scale` at 144.

### Emission bounds

- Valid gather IDs satisfy `b < nblk <= 65536`, so `w <= 2047`.
- `U_raw <= nrow*k <= 4*k`, because each of at most four rows contributes only `k` selected IDs and the bitmap is a set.
- `sU=min(U_raw,max_entries) <= 4*k`.
- Proposed writes require `pos < sU`, so the final emitted index is at most `8+sU-1 < 8+max_entries`.
- Cursor saturation prevents wraparound. Chunk bases derive from the raw deterministic count, so truncation at `sU` preserves the old word-major, bit-ascending prefix.

### Tail-zeroing proof and plan inconsistency

`attn_qsa_u` reads all 32 entries of every dispatched chunk, including the final partially populated chunk. Clearing `[sU, 32*nu)` is therefore necessary.

For every accepted push-constant combination:

```text
sU <= nrow*k <= 4*k
32*ceil(sU/32) <= sU+31 <= 4*k+31
max_entries = 4*k+64
=> 32*nu < max_entries
```

Thus the final consumer read index is also below `8+max_entries`. This holds for every allowed `k`, including values where `max_entries` itself is not UC-aligned. The defensive `max_entries` clamp cannot actually trigger under the shader's own read bounds, as the plan notes.

However:

- Phase 6 (plan L108) writes through `8+32*snu` without the `min(...,8+max_entries)` shown in the bounds table (plan L130).
- If a future change ever allowed `sU=max_entries` with `max_entries % 32 != 0`, that snippet would write past the allocation. Example: `k=65`, `max_entries=324`, hypothetical `sU=324`, `nu=11`, padded end 352.
- In that hypothetical, merely clamping the tail-store loop is insufficient: `attn_qsa_u` would still read the padded entries past the allocation. The allocation would also need UC rounding, or such saturation must be made unreachable by construction.
- Under the current accepted-input invariant, neither overflow is reachable. Treat the missing explicit bound as a required plan/implementation correction, not as evidence of a currently exploitable HEAD overflow.

The proposed tail clear covers exactly the stale entries consumed by the last dispatched chunk. Zero entries have `rmask=0`, so phase 1 leaves `S=-1e30`, `VSC=0xFFFFFFFF`, and contributes zero.

## 5. T1/T2 bit-exactness

### T1: REJECT as specified

HEAD reuses one `acc2[gl_SubgroupID][l][h*8+e]` buffer safely because each row has:

1. write `acc2`;
2. barrier;
3. read `acc2` into `outacc[r]`;
4. barrier before the next row overwrites it.

The proposed T1 instead performs all row writes before any read. There is no `r` in the `acc2` index. Therefore:

- row 0 writes are overwritten by row 1;
- row 1 is overwritten by row 2;
- after the loop, only row `nrow-1` remains;
- the readout loop adds the same final-row partials to every `outacc[r]`.

This is deterministic wrong output for `nrow>=2`, not FP reassociation. The claimed unchanged writer predicate/fold/readout arithmetic cannot make it bit-exact because the input values to the readout have changed.

A correct barrier-batched design needs either per-row LDS (over cap as calculated above) or a different work/subgroup mapping. Do not implement the supplied T1 snippet.

### T2: statically bit-exact

Changing `VT[16][128]` to `VT[16][129]`:

- leaves every access `VT[grp][8*l+e]` unchanged;
- has maximum accessed column `8*15+7=127`, so the new column 128 is never read or written;
- changes no values, reductions, accumulation order, or predicates;
- adds exactly `16*4=64` B, totaling 28,928 B.

T2 is bit-exact at the source/arithmetic level. GPU parity remains the required runtime proof. The plan's bank-conflict magnitude is a performance hypothesis, not established by this audit.

## 6. Host-contract cross-check

Confirmed at HEAD:

- Default `kblk=512`; union gate requires `kblk<=1024`, rows 2..4, same sequence, non-prefill, and partial-buffer cap (`engine.rs:2871-2882`).
- Default `CHERRY_QSA_UNION` is OFF.
- `qsa_ctx` caps QSA caches at 262,144 tokens, hence `qsa.nblk=65536`.
- `qsa_union` push is 48 B and grid is `(1,1,1)`.
- `uhead` semantics remain `[0]=U`, `[1]=nu`, entries at `[8..]`, `qargs=(nu,8,1)`.
- Fail-closed writes zero header and `(0,8,1)` before the uniform return.
- `attn_qsa_u` specialization remains `[KQ,VQ,KVB,VVB,32,4]`; T3 is not part of T1/T2.
- One shared `uhead`/`qargs` allocation is reused across layers; dispatch order and recorder barriers prevent previous-layer consumer overlap.

## Required corrections before dispatch

1. Clear all four `bm` rows, or change both count and emission ORs to iterate only `r < nrow`. The current “only clear `nrow` rows” instruction is incorrect.
2. Remove T1 from the implementation scope or replace it with a proven design that preserves each row's partials within 32 KiB. T2 may proceed independently.
3. Make the tail bound explicit and consistent with the consumer read bound. Prefer an allocation rounded up to a UC multiple if defensive saturation is intended to be meaningful; otherwise document and enforce the `sU<=4*k` invariant that makes the current exact allocation safe.
4. State that 24d-A's `cs2[4]` prefix is gfx1030/wave64-only, gate it accordingly, or use a subgroup-count-safe array/scan.
5. Correct the proposed `qsa_union` LDS total to 33,820 B for the declarations as written.

After those corrections, 24d-A and T2 are suitable for `omp-cc-worker`; T1 is not.
