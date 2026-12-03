# Shader audit: `conv_kv_fused.comp` / `router_dedup.comp`

## Verdict

No arithmetic, tie-breaking, valid-shape indexing, or Vulkan memory-model error found in either new shader. Both preserve their stated contracts for model shapes (`C=1024`, `ne=128`, `k=8`, `n=1..8`, `maxr∈{2,4,8}`). Release is still blocked by missing host integration/tests and by unsafe behavior outside the exact dispatch/shape contracts.

Verification performed: `glslc -O --target-env=vulkan1.3` and `spirv-val --target-env vulkan1.3` passed for both new shaders and all three comparators. SPIR-V inspection confirms Vulkan memory model, Device-scope relay atomics, Workgroup-scope shared atomics, and Workgroup control barriers. No GPU differential or occupancy run was performed.

## Findings

### 1. Extra workgroups are only safe in the documented dimensions

- `conv_kv_fused.comp:88-89` correctly rejects extra `x` WGs, including odd/partial channel tiles; `:96-98` rejects extra row WGs. It ignores `gl_WorkGroupID.z`: `z>1` duplicates K/V output/state/history stores.
- `router_dedup.comp:49-50` correctly rejects extra `x` WGs. It ignores `y/z`: duplicate row WGs can race Phase-1 `ids/rw` publication with the elected closing WG's Phase-3 reads. With `z=2`, the first `n` increments need not represent all `n` distinct rows, so the table can be built from stale/missing rows.
- Comparator bug: `router_fused.comp:39-43` has no `row >= p.m_exp` guard. Extra `x` WGs read past weight rows, write past `rlog`, and participate in the relay. Its `p.grid_x` must mean real expert WGs, not total launched WGs. `router_dedup` fixed the `x` case but not `y/z`.

**Fix:** reject `z!=0` in both new shaders; reject `y!=0` in `router_dedup`; add the missing row guard in `router_fused` if it remains supported. Host assertions should enforce exact grid dimensions instead of relying on shaders for API misuse.

### 2. Shape preconditions are undocumented in code and unchecked

- `conv_kv_fused` assumes `sstride % 3 == 0`, `coffk+C <= sstride/3`, `coffv+C <= sstride/3`, and disjoint K/V ranges. Violations alias state/history.
- `router_dedup` assumes `ne==128`, `k<=16` (`top_id/top_pr[16]`), `maxr>=1`, `n*k<=64`, and `grid.x>=n`. `maxr==0` divides by zero; `k>16` overflows shared arrays; bad ids index outside `cnt[128]`.
- `hist != 0` with `ns>8` is silently skipped by the fused shader (`:106`) while `conv.comp:83-87` would write beyond the 11-row history. Current speculative batches are bounded at 8, but this is a latent host-contract trap.

**Fix:** assert these invariants in the Rust dispatch helper. Explicitly set `hist=0` unless the sequence length is `<=8`, or enlarge the history layout and rewind logic. Add `k<=16`, `maxr>=1`, and `pairs<=64` to the shader contract comment.

### 3. `router_dedup` is not wired or independently verified

There is no `router_dedup` call site or selftest. `Bufs` has only the existing `rdone` used by `router_fused`; the design requires a dedicated, boot-zero counter. Integration must still run the router GEMV first: `router_dedup` mirrors `router.comp`'s tail, not `router_fused`'s F32 GEMV. The existing router-fused test covers only `n=1/4/8`, random non-tied data, exact grids.

**Fix:** allocate a dedicated counter, initialize it once, keep it mutually exclusive from `router_fused`, and retain a full execution/visibility barrier before indirect consumers. Add differential tests before enabling the path.

### 4. Occupancy claim is overstated, not a correctness defect

`conv_kv_fused` changes two 256-thread dispatches (4 WGs each, 4 wave64s/WG) into 32 WGs (1 wave64/WG) for `C=1024`. Total waves are unchanged; CU coverage rises while per-CU wave residency falls. Calling this “4× occupancy” is misleading. `router_dedup` adds only ~2.2 KiB LDS/WG; its serial prefix/rank work runs in one closing WG and is the relevant cost to measure.

**Fix:** report RADV VGPR/LDS/scratch and achieved waves/CUs, then benchmark. Do not infer a speedup from WG count alone.

## Confirmed-safe details

- `n=1..8`: `np=n*k` is 8..64; relay election, count loops, item splitting, and pair-list coverage are correct.
- Odd `C`: `ceil(C/64)` mapping plus the lane guard is correct; no K/V tile straddles for valid disjoint ranges.
- Ties/NaNs: rank predicate and `isnan(sv) ? -3e38 : sv` exactly match `router.comp`, including lower-index ties.
- Arithmetic order: static taps, dynamic taps, normalization, state commit, and history capture match `conv.comp`; no cross-pair addition was introduced.
- VMM relay: Phase-1 publication is fenced/barriered before Device AcquireRelease RMW; the final acquire observes prior releases. Phase-3 table stores are fenced/barriered before the Release reset. Coherent `GU32/GF32` cross-WG accesses are appropriate.
- History: K/V write disjoint channel ranges; `ns<=8` fits `[3 pre taps + 8 inputs]`; rewind's `keep+tap` indexing remains valid. No ring-wrap logic changed.

## Minimal fix-list

1. Add grid-dimension guards/host assertions; fix `router_fused`'s missing expert-row guard.
2. Add Rust shape/history assertions and a dedicated boot-zero `rdone` for dedup.
3. Differential-test bitwise `ids/rw` for `n=1..8`, ties, NaNs, extra grids, and `maxr=2/4/8`; validate table coverage, split items, sentinels, and `rdone==0`.
4. Differential-test conv for `C=1/63/65/1024/2304`, static/dynamic taps, modes 0/1/2, mixed sequences, `ns=1..8`, every rewind `keep`, and untouched state/history tails.
5. Measure RADV occupancy/spills and A/B latency; keep both paths behind toggles until the gates pass.
