# Red-team (Pass 1): spec_pf_roi9_11 vs cherry-inkling2-vulkan source

Scope: control flow, barriers, subgroup/wave, ABI, edge cases. No repo files edited, no GPU binaries run.
Baseline HEAD 680e8c0. Spec anchors cited as `spec §x.y`.

## BLOCKERS

### B1 — Replay arm bits 7/8/9 are already allocated (spec §1.2, §2.3, §3.3, §4.2)
Spec allocates bit 7 = PF ctrl, bit 8 = PF fused mix, bit 9 = PF multi-row router. Those are live:
- `engine/src/engine.rs:664` `ARM_CONV_RUNGRID = 1 << 7`
- `:666` `ARM_QKVR_4ROW = 1 << 8`
- `:668` `ARM_PF_NO_KVQ = 1 << 9`
- `:670` `ARM_QSAK_LDS = 1 << 10`
Also bits 0–6/4/5 are live (router fused 0, ctrl packed 1/2, runs1 3, router_gemv1 4, attn fuse 5, conv_kv_rope 6).
`arms_for()` at `:5034-5088` sets all of them. Reusing 7–9 would make a toggled binary replay a CB recorded under a different arm (silent wrong logits), violating §1.2 and deadend `:52` (env-arm sweeps measure the first arm only).
Fix: allocate three *free* bits, e.g. `ARM_PF_CTRL = 1 << 11`, `ARM_PF_MIX_FUSED = 1 << 12`, `ARM_PF_ROUTER_MROW = 1 << 13`; add constants near `:655-670`; set them in `arms_for()` under the exact dispatch predicates (incl. `k.pf()`, `!k.emu`, `!self.prof`, shape guards, wave64 gate). `arms` is already in the `segment_cb` key (`:4950-4952`), so distinct bits => distinct CBs. Update spec §1.2 table.

### B2 — `mix_fused.comp` output phase lane mapping is wrong for local_size_x=256 (spec §3.2)
`mix_b.comp` runs `layout(local_size_x = 64)` and writes `i = sl*256 + t*4` (64 lanes × 4 = 256 channels per slice). `mix_a.comp` runs `local_size_x = 256` and uses `i = sl*256 + t` (one channel per lane). Spec §3.2 sets `layout(local_size_x = 256)` and third loop `i = sl*256 + t*4` with `t` in `[0,256)`, which writes 1024 channels per 256-channel slice (out of bounds / wrong rows). It also computes coefficients in `mix_b` with `t < nq` (nq≤4) and stores vec4 per lane.
Fix: either (a) keep local 256, run phase 1 over all 256 lanes, and in the output phase use only lanes `t < 64` (`i = sl*256 + t*4`) with lanes 64..255 idle; or (b) local 64 and restructure phase 1 to accumulate 4 channels per lane into `a[60]` privately before `subgroupAdd` (subgroup is 64 lanes, so 4× reduction rounds). Option (a) matches the spec’s stated LDS and is simplest; document the idle-lane guard. Add `if (i >= p.D) return;` after the second barrier before vec4 loads, exactly as `mix_b` does.

### B3 — `router_mrow.comp` tail handling: OOB reads + non-uniform barrier (spec §4.2)
Spec says extra subgroups “run the k rounds with all candidates invalid” and “do not return before the barrier”, but the candidate validity in `router.comp:18-19` is `id0 < p.ne` only; row validity is not considered. For a tail WG where some subgroups correspond to rows `>= tick_n`, those subgroups would still read `F32(p.logits).v[r*p.ne+id]` with `r >= n` (out of bounds) before the validity ternary. Also `router.comp:14` does `if (r >= tick_n(p.tick)) return;` at WG level; in the multi-row shader `r` is the WG index, not the row, so that early return is wrong and can skip the barrier non-uniformly.
Fix: remove the WG-level early return; compute `row_valid = (WG.x*ROWS + subgroupID) < tick_n(p.tick)`; set `valid0/valid1 = row_valid && id0/id1 < p.ne`; guard all logits/bias reads behind `valid0/valid1` (GLSL ternary must not evaluate the OOB index — use an `if` or a clamped index with `row_valid` in the condition). Keep the `barrier()` unconditional so all subgroups reach it. Guard final `ids`/`w` stores with `row < tick_n`.

## MAJOR

### M1 — Spec’s “bits 0..6” claim is false (spec §1.2)
`arms_for()` already uses bits 0–10 (see B1). Doc must be corrected to avoid an implementer assuming free bits.

### M2 — `mix_fused` must be gated on wave64 (spec §3.2, §3.3)
The fold assumes `gl_NumSubgroups == 4` (`red[4][60]`, `ps[sl][0..4]`). `Gpu::pipe` only forces 64-wide subgroups when `self.wave64` (`gpu.rs:424-455`); on llvmpipe `wave64` may be false and native subgroup size differs, so `gl_NumSubgroups` would not be 4 and the 4-slot fold is wrong. `mixes()` already gates wave32 via `supports_w32()`; add an equivalent `wave64` gate to the fused path and fall back to the two-phase shaders otherwise. Same for `router_mrow` (spec §4.2 says verify on llvmpipe): gate on `g.wave64` or fall back to `router.comp`.

### M3 — `mix_fused` must preserve exact FMA contraction shape (spec §3.2)
`mix_a` uses `subgroupAdd(a[k])` then sums `red[w][t]` for `w=0..3` ascending; `mix_b` sums 9 slices ascending and uses `tot[s*7]`, etc. The spec’s parenthesization `((ps[sl][0]+ps[sl][1])+ps[sl][2])+ps[sl][3]` and `((((pp0+pp1)+pp2)+...+pp8)` must be written with explicit parentheses in GLSL; default GLSL/ACO reassociation could otherwise change ulps and break the “0 bit diffs” gate. Coefficient block must be copied verbatim including `eps > 0` branch and `max(o2,0.0)`.

### M4 — `mixes()` wiring has a mixed conv case (spec §3.2)
Spec says “if both mixes fuse, one group_end covers both” and “skip L847 entirely for those mixes”. `mixes()` (`engine.rs:3102-3190`) accepts up to 2 mixes, and a visit can pass one conv mix (needs `mix_b` commit) plus one plain mix. Implement per-mix: fused dispatch in L842 for `m.conv.is_none()` and eligible; `mix_a`/`mix_a_conv` otherwise; L847 dispatches `mix_b` only for conv mixes (fused ones need no phase 2). Do not skip L847 globally when only one mix fuses.

### M5 — `router_mrow` shared-array indexing and per-subgroup stores (spec §4.2)
Original stores `top_id[rank]` from lane 0 of the single wave. Multi-row must store `top_id[gl_SubgroupID][rank]` from lane 0 of *each* subgroup, and all rows must barrier before any subgroup reads `top_id[subgroup][t]` in the final `t < p.k` block. The store condition must be `gl_LocalInvocationID.x == 0` per subgroup, not a single lane-0 across the workgroup (otherwise only row 0 gets data). VGPR budget unchanged only if each lane still owns its own row’s two experts; do not introduce cross-subgroup reductions.

### M6 — `CHERRY_PF_CTRL_KSCAP` needs a real plumbing path (spec §2.3.2)
`split_k(rows, k)` at `engine.rs:1283` reads only global env vars. The spec wants a local cap applied only when `k.pf() && t.rows()==64 && t.k()==2*D`. Options: add `split_k_cap(rows, k, cap)` or pass an `Option<usize>` into `gemm_inner`. Must keep global `CHERRY_SPLITK_TILES/ROWS` untouched for all other GEMMs and default cap 32 (no behavior change). Also the loop bound `k % (16*ks*2)==0 && k/(ks*2)>=128` must be re-checked with the cap. Note: at default cap 32, `split_k(64, 4608)` already returns 32, so the knob only changes behavior for 8/16.

### M7 — `CHERRY_PF_CTRL_GEMM` branch must not disturb decode/ks8 (spec §2.3.1, §2.4)
The branch is gated `k.pf() && !self.emu && !self.prof && !skip("ctrl")`. `ctrl_ks8` is gated `!k.pf()` (`control_stages` `:4619-4625`), so no overlap, but the new branch must be inserted so it does not bypass the `ks8` block or the `batch3`/`ctrl_norm` epilogue. The spec’s “assert 100 B push” is not currently present in `gemm()`; add `assert_eq!(push.0.len(), 100, ...)` inside `gemm_inner`’s non-mmq path (or at the call site if the branch calls `k.gemm()` directly, the assert lives in `gemm_inner`).

### M8 — `CHERRY_PF_ROUTER_MROW` must gate on `hp.n_exp == 128 && hp.top_k == 8` and n % ROWS tail
Spec already gates `hp.n_exp == 128 && hp.top_k == 8`. But `ceil(n/ROWS)` grid requires the tail handling in B3. Also mode 2 (ROWS=8) needs `local_size_x = 512` (not 256) because wave64 gives 4 subgroups per 256 threads; spec acknowledges this but an implementer must not ship 256/8. Recommend dropping mode 2 or using 512.

### M9 — `mix_fused` conv-state and tick buffer (spec §3.2)
Fused push includes `tick` for `tick_n(p.tick)` row guard. `tick` is recorded in the CB key via `k.tick` (already in `segment_cb`), so replay-safe. But the shader must not read `part` (removed) and must not write `part` in production; the debug `WRITE_PART` path must be selftest-only and never engine-armed (spec says so). Ensure no engine code path sets it.

## MINOR

### m1 — `mix_a`/`mix_b` push asserts
Spec asks to assert `mix_a` 84 B and `mix_b` 180 B in Rust; `mixes()` already asserts `b` 180 (`engine.rs:3182`) but not `a` 84. Add `assert_eq!(a.0.len(), 84, ...)` for parity.

### m2 — `CHERRY_PF_CTRL_KSCAP` strict parse
Follow the `LazyLock` strict pattern (`pf_no_kvq`, `:183-193`): accept only `8|16|32`, panic otherwise, default 32. Same for `CHERRY_PF_CTRL_GEMM`, `CHERRY_PF_CTRL_GF_FUSED`, `CHERRY_PF_MIX_FUSED`, `CHERRY_PF_ROUTER_MROW` (0|1 or 0|1|2) per spec §1.1.

### m3 — `ctrl_down` ks8_shape already matches spec
`ks8_shape` at `engine.rs:4619-4636` checks `t.k() == 2*D`, `t.rows()==64`, FMT 0, row_bytes, gain/forget shapes. Consistent with spec §2.2. No change needed beyond the new prefill branch.

### m4 — selftest filter registration (spec §2.5, §3.4, §4.3)
New filters `pf_ctrl_gf`, `pf_mix_fused`, `pf_router_mrow` must be added to the dispatch in `selftest.rs:1370-1455` (mirroring `ctrl_ks8` at `:1449`). Existing `ctrl_ks8`, `mix_a_conv`, `mix32`, `router_gemv1` must stay green.

### m5 — `mix_fused` LDS 8992 B
`ps[9][4][60]` = 8640 B + `tot[60]` 240 + `coef[4][6]` 96 + `osc[4]` 16 = 8992 B. Under 64 KiB/WGP ⇒ ≤6 WGs/CU. Fine, but confirm no spills via `RADV_DEBUG=shaderstats` (spec §3.3).

### m6 — row-0 invariance gate for gf
Spec §2.5 requires “row-0 invariance across n” for `pf_ctrl_gf`. `ctrl_ks8_check` already tests row-0 bit-identity between n=1 and n=4 (`selftest.rs:7180-7188`); mirror for gf fused vs two `gemm2` dispatches.

## Notes on verification
No GPU binary was run; all findings are static. The spec’s target ms (45.6/44.4/9.92) and gate commands are not re-verified here. The implementer must still run the spec’s G2/G3/G4 oracles and A/B before flipping defaults (spec §5).
