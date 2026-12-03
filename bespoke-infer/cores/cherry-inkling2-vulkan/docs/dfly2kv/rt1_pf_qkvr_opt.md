# Spec Red-Team Pass 1 — prefill qkvr opt (CHERRY_PF_QKVR_OPT)

Scope: spec `scratch/spec_pf_qkvr_opt.md` vs `engine/shaders/qkvr.comp` (2247) and `engine/src/engine.rs`. Read-only.

## BLOCKER
None. No finding makes the spec unimplementable or inherently wrong.

## MAJOR

1. **4-row tail + emu=1 is out-of-bounds (latent, unguarded).** `qkvr.comp:69` early-returns for dead rows only when `WGS == 64u`; in 4-row (WGS=256) dead tail rows fall through. The Q emu block (`qkvr.comp:81-92`) reads/writes `F32(qa).v[...]` with **no `live` guard**, unlike `clip_head`/`fwht`. A 4-row dispatch with `emu=1` and a partial tail WG dereferences out-of-bounds `qa`. Engine gating makes this unreachable today (`qkvr_rows` requires `pf_visit`, which excludes emu), and the spec's selftest uses `emu=0`, so it is not exercised. The spec's §6 claim "dead rows guard their loads/stores" is false for the emu branch. Fix in the same shader edit: guard the emu block with `live` (or hoist the emu read/write behind `live &&`), or early-return dead 4-row rows before the emu block. Add an emu=1 4-row tail case to the selftest matrix.

2. **Selftest completeness gap (implementation must close).** `selftest.rs:8469` iterates `n in [4, 5]` only; spec §8.1 requires `n in [2, 4, 5]` plus a `gy` dimension (`64`/`48`), sentinels (per-head "at least one word differs", K/V untouched under KV=0), and a grid-guard control. Without these the remap is not proven sensitive (a no-op or wrong-head mapping could pass). The harness snippet in §8.2 is the contract; implement all of it, not just the matrix.

3. **`qkvr_trim_arm` vs `pf_visit` interaction.** `qkvr_trim_arm` (spec §3.2) is `pf_qkvr_opt() && spec != 2 && pf_visit(k) && conv_kv_fuse_arm(k)`. `pf_visit` includes forced-attn visits (`k.n >= 2 && pf_fam("attn")`), but `conv_kv_fuse_arm` contains `!(k.n >= 2 && pf_fam("attn"))`, so trim is false for those visits. Consistent, but the spec's "monotone in n" conservative-key argument should state the forced-attn class is fixed per visit (env-driven), since monotonicity only holds within a class. Minor wording; no correctness impact.

## MINOR

4. **Package A's "requires ROI #5a arm" is overstated.** `qkvr_rows` (spec §2) gates 4-row on global `pf_kv_fuse()` (`engine.rs:3683`), not on `conv_kv_fuse_arm(k)`. Forced-attn visits can therefore arm 4-row with `KV=1`. Shader handles it (selftest covers `kv=1` 4-row), so correctness holds; only the prose in §2/§3 should say "global toggle", not per-visit fusion.

5. **Guard is a runtime-geometry contract.** `gl_NumWorkGroups.y == 48u` (`qkvr.comp`, to be inserted after line 70) makes shader output depend on dispatch grid. Any future qkvr dispatch with `KV=0` and `gy=48` will silently remap, including stale/misconfigured callers. By design, and engine only sets `gy=48` under `qkvr_trim_arm`, but no compile-time protection. Document the caller contract in the shader comment.

6. **Grid-guard control in selftest is redundant** with the reference run (both `gy=64`), but harmless and proves the term inert. Keep it.

7. **Coverage gaps:** `n=3` (1-row trim, `gy=48`) and `n=1` decode are not in the §8.1 matrix; `n=2` is the minimum tested. `n=3` 4-row is impossible (`n < 4`), but 1-row trim at `gy=48` for `n=3` is untested. Low risk.

8. **Bit reservations.** Bits 23/24 are claimed by unlanded plans (`plan_impl_pf_attn_lowreg.md`, `spec_pf_dense_q8_regx.md`) but absent from current code; bit 25 is free. Owner directive stands, but landing the dense-Q8 DUALACC plan requires renumbering to 26 in the same commit. Already documented in §4.2.

9. **Negative controls are manual** (§8.3 item 4): CI cannot detect a future regression in test sensitivity. Acceptable for a GPU-gated test, but note it.

## Notes on checked items
- **gl_NumWorkGroups.y == 48u guard:** no accidental trigger. Engine sets `gy=48` only when `qkvr_trim_arm` (spec §3.2), which implies `conv_kv_fuse_arm` → `KV=0`. All other qkvr dispatch sites (`engine.rs:4155`, `selftest.rs:8280`, `:8881`) use `gy=64`. Selftest B runs only for `kv==0`. No non-trim `KV=0` path dispatches `gy=48`.
- **4-row tail bounds:** for `WGS=256`, `row = gl_WorkGroupID.x * ROWS + (local>>6)`; `live = row < tick_n`. Q/R address arithmetic runs for dead rows but `clip_head`/`fwht` guard every load/store with `live`; `row_pos` and `tau` are guarded by `live`. The only unguarded consumer is the emu block (MAJOR 1). `tick_n`/`row_pos` indexing in selftest tick (`tickw[0]=n`, `16+12*r`) is correct for `n=2`.
- **KV=0 ownership:** `qkvr_trim_arm` includes `conv_kv_fuse_arm(k)` (engine.rs:432), which is the same predicate producing local `kv_fuse`; `debug_assert!(!trim || kv_fuse)` (spec §3.2) catches drift in debug builds. Release relies on the predicate implication, which holds.
- **Replay bit 25 / spec != 2:** both predicates carry `k.spec != 2`; `arms` is `u32` (engine.rs:2387) and field 5 of the replay key (engine.rs:5694-5696), so bit 25 is representable. `pf_visit`/`conv_kv_fuse_arm` are monotone within a fixed visit class, so the conservative-key argument holds.
- **Selftest matrix:** `kv=1` correctly excludes B/A+B (48-row grid requires KV=0); `n>=4` gate for A/A+B matches `qkvr_rows`'s `k.n >= 4`.

## Verdict
GO. Spec is internally consistent and implementable. Resolve MAJOR 1 (emu guard) and MAJOR 2 (selftest completeness) in the implementation before the GPU gate; treat them as merge blockers. No spec rewrite required.
