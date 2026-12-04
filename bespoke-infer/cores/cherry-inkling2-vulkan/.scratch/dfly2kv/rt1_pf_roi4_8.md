# Red-team Pass 1 — Control Flow, Barriers, Subgroup/Wave, ABI & Edge Cases

Spec audited: `scratch/spec_pf_roi4_8.md` (2026-12-01) vs `bespoke-infer/cores/cherry-inkling2-vulkan/`.
No repo files edited; no GPU binary run.

## BLOCKER

### B1 — qkvr 4-row specialization conflates row count with workgroup size
Spec ROI #5b (`spec` lines 94-107) proposes `layout(local_size_x_id = 1) in; layout(constant_id = 1) const uint ROWS = 1u;` and `g.pipe("qkvr", &[(!kv_fuse) as u32, rows])` with `rows = 4`. That sets `local_size_x = 4`, not 256. `lane = gl_LocalInvocationID.x & 63` becomes 0..3 and `clip_head` only touches dims 0..3; bit identity impossible. Also breaks the 64-lane-per-row invariant the spec relies on.
Fix: pass the *thread count* (64 or 256) as the spec word, `const uint ROWS = WGS / 64u;`, keep `lane = lid & 63`. Or keep `local_size_x = 256` fixed and derive ROWS internally, but then the legacy 1-row path must stay 64 threads to avoid a perf regression. `engine.rs:3623`, `shaders/qkvr.comp:5,9`.

### B2 — qkvr tail workgroups deadlock under partial rows
With `grid.x = ceil(n/ROWS)` and `ROWS=4`, the last WG can contain 1-3 valid rows. The spec's `if (row >= tick_n(p.tick)) return;` (spec line 96) returns those lanes before the `barrier()` inside clip_head/fwht, so the workgroup barrier never reaches full arrival → deadlock/undefined. Original 1-row path has `grid.x = n` (no partial WG) and is safe.
Fix: do not early-return per row in a multi-row WG. Guard all memory reads/writes with `row < tick_n`, but keep every lane on the same path through the `barrier()` (and subgroup ops) so partial subgroups still arrive. `shaders/qkvr.comp` main().

### B3 — qsa_k mean staging covers only half of NE
Spec ROI #8 stage loop: `for j = 0..8, e = d + 128*j` (`spec` line 223). With `NE = 2304` and `d < 128`, this reaches `e = 1151` only; dims 1152..2303 are never staged, yet the dot loop reads `mean[half][e]` for all `e < NE` → uninitialized LDS / wrong output.
Fix: `for (uint j = 0u; j < 18u; ++j)` (2304/128 = 18). `shaders/qsa_k.comp:41` (`const uint NE = 2304`).

### B4 — qsa_k unroll as written double-counts dimensions
Spec line 227-232: outer `e += 4`, four steps `k=0..3` with `m0 = mean[e+k]`, `m1 = mean[e+k+1]` accumulates overlapping pairs (dims e,e+1 then e+1,e+2 …), so each interior dim is accumulated twice and the sum no longer matches QKB=1.
Fix: unroll so each dimension is accumulated exactly once in ascending order, e.g. two non-overlapping pairs per 4-dim block, or keep the original `e += 2` stride and substitute the staged `mean`. `shaders/qsa_k.comp:163-173`.

### B5 — ROI #4 fused conv twin has no RUNGRID commit path
The spec's shader change edits only `conv.comp` (spec lines 59-67). `conv_kv_fused.comp` mode 1 still commits with `if (i == 0)` (lines 164-168) and `conv_kv_fused_mode` can take the reduced grid (`engine.rs:4850`). With `RUNGRID=1` and grid.y = nrun, the fused path would skip every commit (no row has relative index 0 in the run-based grid) → stale conv state.
Fix: add an equivalent `RUNGRID` constant and a run-walk branch in `conv_kv_fused.comp` mode 1 that calls `commit` once per run, mirroring `conv.comp`. `engine/shaders/conv_kv_fused.comp:160-186`, `engine.rs:4807-4851`.

## MAJOR

### M1 — qkvr ROWS=4 invalidates the barrier's row invariance if not guarded
Related to B2. The `barrier()` before `fwht` is retained (spec line 102), but with partial workgroups (B2) it becomes non-uniform. Fix together with B2.

### M2 — situ_q8 WGS=144 is not a multiple of the forced wave64
`g.pipe` forces `required_subgroup_size(64)` (`gpu.rs:440`). A 144-thread workgroup is 2 full waves + 16 lanes; the last subgroup executes with 16 active lanes. `subgroupShuffleXor(mx,1/2)` stays inside the 4-lane quads for lanes 0..15, so correctness holds, but `gl_SubgroupSize` reports 64 and any future change that uses a mask ≥ 16 on that partial wave becomes undefined. Document/verify; if RADV rejects a non-multiple workgroup size under `requiredSubgroupSize`, fall back to 128 or pad to 192 only with a deadend record (spec already rejects 192 for block reasons). `shaders/situ_q8.comp:12`, `engine.rs:4418`.

### M3 — spec push-length numbers are off by 8 B
Spec says attn_pf `pushp` is 136→152 B (`spec` line 184), but the actual push at `engine.rs:3998-4022` is 144 B (12×8 + 11×4 + 4); adding two `u64` pushes makes 160 B, not 152. The new asserts should be `assert_eq!(pushp.0.len(), 160, …)`. Same for any selftest mirror (`selftest.rs:5140-5144`). `engine.rs:3998-4022`, `selftest.rs:5142-5144`.

### M4 — ROI #7 must keep attn_pf pipe spec in sync at every site
`attn_pf` spec becomes `[kf,vf,kbf,vbf,fp16,src32]` (6 words). The engine site (`engine.rs:3992`) and the selftest site (`selftest.rs:5140`) both currently pass 5 words; both need the 6th (`src32`). Missing either silently leaves `SRC32=0` in that path. `engine.rs:3992`, `selftest.rs:5140`.

### M5 — ROI #7 kv_commit SRC32 branch must not touch KVarN
Spec states kv_commit is never dispatched for a KVarN pool format, but the new SRC32 path re-quantizes from f32 into `dp`. If a future refactor dispatches kv_commit for a KVarN slot, it would overwrite sealed cells and break `spec=2` verify. Add an explicit guard (`!kvn_fmt(KQ/VQ)` or `ts != usize::MAX`) and a debug_assert at the dispatch (`engine.rs:4131-4134`) and in the shader. `engine.rs:4131-4134`, `shaders/kv_commit.comp`.

### M6 — ROI #7 relies on kv_tail still running when kvq is skipped
Spec skips kvq when `src32` (`engine.rs:3722-3724`) but keeps kv_tail (reads b.k/v f32). Correct, but the bit-identity of the f16 tail ring (spec=2 contract, `kv.glsl:14-15`) depends on kv_tail remaining untouched. Any change to kv_tail's addressing would break KVarN seal. Keep kv_tail verbatim and add a selftest byte-compare of the tail ring on the SRC32 arm. `engine.rs:3722-3739`, `shaders/kv_tail.comp`.

### M7 — ROI #5b `row_sum` conditional on a spec constant
`float row_sum(float x) { return ROWS == 1u ? wg_sum(x) : subgroupAdd(x); }` (spec line 99) compares a specialization constant. Fine at compile time, but `wg_sum` contains `barrier()` and `wg_red[]`; with `ROWS==1` and wave64, `gl_NumSubgroups == 1` so wg_sum returns `subgroupAdd` without the barrier. Confirm the compiler eliminates the barrier branch; otherwise the 1-row path picks up a spurious barrier. `shaders/common.glsl:58-70`.

## MINOR

- Spec line 136 guard `if (blk >= p.F / 32u) return;` is correct for F=1152 (36 blocks), but note that for F not equal to 1152 the guard must run *before* the loads (spec says so) and `i = t*8` must not index out of range. Already stated; verify in implementation. `shaders/situ_q8.comp:27-28`.
- `conv_commit_grid()` and `qkvr_rows()` etc. must be strict-parse LazyLocks with panic on invalid input, matching the existing `conv_kv_fuse()` style (`engine.rs:288-291`).
- `nrun` must be added to `RoundPlan` and `segment_cb`/`record_into` signatures and to the replay key tuple (`engine.rs:4950-4951`); otherwise a CB recorded for one run layout replays with a stale `grid.y`.
- `K.arms` / `arms_for()` widening to `u16` (`engine.rs:544-550`, `:2011`, `:4863`) requires updating `K.arms: u8` → `u16` and the `arms: u8` parameters in `segment_cb` and `record_into`. All call sites are in `engine.rs`.
- ROI #8 `shared float mean[2][NE]` (18,432 B) plus `red[4]` fits in 64 KiB; verify `RADV_DEBUG=shaderstats` reports 0 spills and occupancy. `shaders/qsa_k.comp:60`.

## Summary
The spec is implementable, but B1-B5 must be fixed before coding: qkvr's specialization/row-count confusion (B1) plus partial-workgroup barrier deadlock (B2), qsa_k's half-coverage (B3) and overlapping unroll (B4), and the missing fused-conv RUNGRID commit path (B5). M3/M4 are bookkeeping but will cause silent wrong-path replays if skipped.
