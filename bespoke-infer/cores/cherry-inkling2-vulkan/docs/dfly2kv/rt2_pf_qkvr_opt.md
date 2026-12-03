# Spec Red-Team Pass 2 — prefill qkvr geometry opt (`CHERRY_PF_QKVR_OPT`)

Scope: `scratch/spec_pf_qkvr_opt.md` + `scratch/rt1_pf_qkvr_opt.md` vs HEAD `bespoke-infer/cores/cherry-inkling2-vulkan/engine/{shaders/qkvr.comp,src/engine.rs,src/selftest.rs}`, `gpu.rs`, `common.glsl`, kernel-kb gfx1030 facts and unlanded scratch plans. Read-only: no repo file edited; compiler checks used stdin/stdout only.

## Verification of the four asked items

| item | result | evidence |
|---|---|---|
| emu branch 4-row tail OOB fix | **FAIL — absent from spec** | `qkvr.comp:69` early-returns only when `WGS == 64u`; `:81-92` reads/writes `F32(qa).v[t]`/`[t+64]` with no `live` guard. Spec §3.1 changes only head mapping/comment; §6 claims "dead rows guard their loads/stores"; §10 lists only a 2-line shader change; §8 pushes `emu=0` only. Pass 1 MAJOR 1 is still open, and the obvious fix shape has a barrier hazard (RT2-M1). |
| replay bit 25 + `spec != 2` parity | **PASS (structure), MINOR doc gaps** | HEAD max live bit is 22 (`engine.rs:853`); `arms: u32` (`:2387`) is key tuple field 5 (`:5694-5696`); both spec predicates carry `k.spec != 2` (§2, §3.2). Bit 25 is free in code. Reservation/coverage wording needs fixing (RT2-M3, M4, M5). |
| push / specialization ABI | **PASS** | Shader push block `qkvr.comp:15-21` = 7×u64 + u32 + 5×f32 + 2×u32 = 88 B; `Push::p/u/f` (`gpu.rs:743-762`) emits exactly 56+4+20+8 = 88 B and `engine.rs:4173` / `selftest.rs:8510` assert 88. `gpu.rs:423-439` maps `spec[i]` to `constant_id(i)`; qkvr ids are 0=`KV`, 1=`WGS` (`local_size_x_id = 1`), so `[KV, 64*qrows]` is correct and no id 2 is needed. The `gl_NumWorkGroups.y == 48u` guard is a runtime grid contract, not a new ABI word. |
| non-vacuous selftest matrix | **CONDITIONAL** | §8.1 matrix (n=2/4/5, kv 1/0, rot 0/1/2/4/6, gy 64/48) and §8.3 sentinels are live: `selftest.rs:8469-8533` today has n=4/5, gy=64, `emu=0` only, so a dropped/duplicated remap or OOB R index would be caught once the matrix lands. Missing: emu=1 4-row tail (RT2-M1) and the Pass-1 completeness items. Negative control stays manual. |

Compiler check (no files written): `glslc -O --target-env=vulkan1.3 -fshader-stage=compute -I shaders - -o - | spirv-val --target-env vulkan1.3 -` passed for HEAD, for the §3.1 grid guard, and for the corrected emu guard below. It **also** passed for the divergent-barrier variant — `spirv-val` is not a guard for RT2-M1.

## Findings

**RT2-M1 (MAJOR, new sharpening of Pass 1 MAJOR 1) — emu fix must guard the body, not the barrier.**
Pass 1 located the unguarded emu read/write; the spec never absorbed it. The correct patch is two lines inside the existing `if (p.emu != 0u)` block: keep `barrier()` at `qkvr.comp:82` in uniform control flow, then insert `if (live) {` immediately after it and `}` immediately before the block's closing brace at `:92`. Concretely:

```glsl
if (p.emu != 0u) {
    barrier();
    if (live) { /* q8_0 round trip, all reads/writes of qa here */ }
}
```

Do **not** rewrite the condition to `if (p.emu != 0u && live)` and do not early-return dead WGS=256 rows before the Q branch: `live` is uniform per 64-lane subgroup but not across the four subgroups of a partial tail WG, so both alternatives put `barrier()` (`:82`, and `:80` when `rot & 1`) in divergent control flow — undefined behavior / possible ring hang on RADV. `subgroupShuffleXor` in the emu body stays uniform within its subgroup under `if (live)`. Add the emu=1, n=5, WGS=256 vs 64 comparison to §8 so the guard is proven, not just asserted. No GPU measurement was possible in this pass; correctness of the fix shape is structural.

**RT2-M2 (MINOR) — conservative-key wording still wrong (Pass 1 MAJOR 3 not incorporated).** §4.2 says `pf_visit`/`conv_kv_fuse_arm` are "monotone in n"; they are monotone only within a fixed visit class. `conv_kv_fuse_arm(k)` (`engine.rs:432-436`) contains `!(k.n >= 2 && pf_fam("attn"))`, and `pf_fam` is env-driven (`AUX_PF_FAM`), so the forced-attn class excludes trim at every n while the plain class permits it. Rewrite as "monotone in n within a fixed `pf_fam` class; `rec_n >= n` then makes a clear bit conservative". No correctness impact.

**RT2-M3 (MINOR) — spec==2 parity overstated.** §0 item 5 / §5 say spec 2 always gets `qrows == 1`. With `CHERRY_QKVR_4ROW=1` (pre-existing arm, default 0, explicitly untouched by §2) that is false: the OR-term's 4-row arm is gated on `pf_qkvr_opt() && k.spec != 2` only for the *new* flag. State: "the opt contributes nothing to spec 2 — `grid.y = 64`, bit 25 clear; `qrows` remains whatever `CHERRY_QKVR_4ROW` dictates." Run/interpret the width-2 gate with that arm at its default.

**RT2-M4 (MINOR) — bit-25 reservation stale.** §0/§4.2 say bit 25 is claimed by dense-Q8 DUAL; `plan_impl_pf_dense_q8_regx.md:11` says DUAL is out of scope and bit 25 is not allocated, and `rt2_pf_dense_q8_regx.md:13,225` drops DUAL on VGPR evidence. Keep bit 25 for qkvr (owner directive), describe 25 as a *stale claim now resolved*, and reserve 26 only if DUAL is revived. Also update the `K::arms` doc comment (`engine.rs:2381-2387`), which enumerates bits only through 22, so bit 25 is documented at the declaration. Do not touch 23 (Wave B attn_pf LOWREG) or 24 (dense Q8 REGX); the qkvg plan's bit-22/23 relocation remains the other unlanded collision to coordinate.

**RT2-M5 (MINOR) — selftest negative-control wording and caller contract.** §8.3 item 4 claims "R heads 8..23 stay raw" when the remap is deleted; at `gy=48, KV=0` all 24 R heads (40..63) stay raw. Cosmetic, but fix it so the assertion is not misread. Also make the §3.1 shader comment state the caller contract explicitly: any future `KV=0, gl_NumWorkGroups.y=48` dispatch remaps; the engine must set 48 only under `qkvr_trim_arm` (Pass 1 MINOR 5).

**RT2-M6 (INFO) — hardware/deadend cross-check.** `kernel-kb/hardware/gfx1030/subgroups.md` confirms 64-lane RADV subgroups and 4 subgroups per 256-thread WG (basis for `ROWS = WGS >> 6` and for RT2-M1). `deadends.md:70` (non-uniform `subgroupAdd` under `subgroupElect()` returned wrong totals) and `:78-79` (thousands of empty WGs / whole-grid barriers) support the uniform-control-flow and grid-trim reasoning. No kernel-kb row contradicts the plan; the change still needs a new record at draft/refine with shaderstats and the GPU gate.

## Carry-over from Pass 1 (not re-derived here)

- Pass 1 MAJOR 1 → RT2-M1: still unresolved; now a merge blocker with exact patch shape.
- Pass 1 MAJOR 2 (selftest completeness: n=2, gy dimension, sentinels) → spec §8 does specify it; implementation must land all of §8.2/§8.3, not just the n loop.
- Pass 1 MAJOR 3 → RT2-M2 (wording only).
- Pass 1 MINOR 4 (global `pf_kv_fuse()` vs per-visit `conv_kv_fuse_arm`) → §2/§3 prose still says "requires ROI #5a arm"; correct it to "global toggle" before synthesis.

## Verdict: CONDITIONAL-GO

Spec is implementable and the ABI/replay core is sound; do not synthesize the final implementation plan until the conditions below are written into a spec v2. With RT2-M1 unresolved, coding from the current text risks a divergent-barrier fix or an untested OOB path; that is the condition, not a reason to abandon the change.

## Exact synthesis checklist

1. **Spec v2 — shader:** add RT2-M1 patch to `qkvr.comp` (`if (live)` after `:82 barrier()`, closing before `:92`), plus the §3.1 head remap and the caller-contract comment (RT2-M5). Delete the false §6 "dead rows guard their loads/stores" claim; say the emu body is now guarded. Explicitly forbid early-return and `p.emu && live` on the barrier.
2. **Spec v2 — engine (§2/§3.2/§4):** keep `qkvr_rows` OR-term, `qkvr_trim_arm`, `gy = if trim {48} else {64}`, `assert_eq!(push.0.len(), 88)`, pipe spec `[KV, 64*qrows]`. Add `ARM_PF_QKVR_OPT: u32 = 1 << 25` after `engine.rs:853` and set it in `arms_for` after the bit-8 block. Update `K::arms` doc and bit reservations (RT2-M4); fix conservative-key and spec==2 wording (RT2-M2, M3); correct "requires ROI #5a arm" prose (Pass 1 MINOR 4).
3. **Selftest (`selftest.rs:8462-8538`) — full §8.2/§8.3 harness:** `run(wgs, gy, emu)` with all four geometry rows, n∈[2,4,5], kv∈[1,0], rot∈[0,1,2,4,6]; raw `u32` word compares on q/k/v/r; per-head "at least one word changed" and "K/V untouched when KV=0" sentinels; grid-guard control; **emu=1 n=5 WGS=64 vs 256 tail case** (RT2-M1). Keep the manual remap-deletion negative control, fix its wording (RT2-M5). Note n=3 as an optional extra 1-row trim case (Pass 1 MINOR 7).
4. **Static gates before GPU:** `glslc -O --target-env=vulkan1.3 -fshader-stage=compute -Ishaders` + `spirv-val --target-env vulkan1.3` for HEAD, guard-only, guard+emu fix; `cargo test --lib` 0 warnings/failures; confirm no push/spec ABI drift (88 B, ids 0/1, exactly 4 `pipe("qkvr")` sites: `engine.rs:4157`, `selftest.rs:8291,8517,8892`).
5. **GPU gates (owner, unchanged from §9):** `selftest --filter qkvr_rows` all `0 word diffs ok`; shaderstats `KV=0/WGS=64` and `256` ≤32 VGPR, 0 spills/scratch, 0 LDS (24-VGPR HEAD prior, guard expected +1–2); `RADV_DEBUG=shaderstats,nocache` one run/specialization; `CHERRY_PF_QKVR_OPT=0/1` separate-process 4096-token bit identity on q/k/v/r + logits; `CHERRY_CB_TRACE=1` confirms gy=48 + bit 25 only with opt=1 and gy=64/bit clear with opt=0; `spec-check --widths 0,1,2,3,4,7` width 2 0/64 and byte-identical to opt=0; 3+ alternating `bench-ram 32768` pairs, qkvr ≤ −8 ms, no other-label regression. Default stays 0 until ≥+1 % total and owner sign-off.
6. **Kernel-kb:** add one gfx1030 record (draft/refine) with the emu-tail guard, guard-only compile evidence, shaderstats table, selftest matrix result and ABBA numbers; append a `deadends.md` row only if the trim is rejected. No bundle/default/README change in this commit.
