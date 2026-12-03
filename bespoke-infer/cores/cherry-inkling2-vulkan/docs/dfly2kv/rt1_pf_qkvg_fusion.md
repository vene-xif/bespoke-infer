# Red-Team Pass 1 — `spec_pf_qkvg_fusion.md` (Control Flow, Barriers, Races, Bounds, Edge Cases)

Target: `bespoke-infer/cores/cherry-inkling2-vulkan`. Spec reviewed against `engine/shaders/gemm_mmq_v5.comp`, `engine/src/engine.rs`, `engine/src/model.rs`, `engine/src/gpu.rs`, `engine/shaders/ksum.comp`. Read-only.

## BLOCKERS

### B1 — Epilogue output row index uses `tok` instead of `g_off + tok`
Spec §4.4: "Epilogue writes `ybase + (tok*M + m)*4`". v5 epilogue (`gemm_mmq_v5.comp:623-636`) uses `yr = g_off + tok` and `ya = ybase + (yr * p.ldy + m)*4`. Using bare `tok` (0..RN) writes only the first RN rows of each output matrix and aliases every token tile to rows 0..RN — catastrophic. The spec's own §4.4 earlier says "Token→x-row mapping stays `g_off + tok`", contradicting the epilogue formula.

Fix: epilogue must be `uint yr = g_off + tok; ... ya = ybase + (uint64_t(yr) * p.M[rid] + m) * 4u;` (with `tok >= g_n_tok` skip retained). Applies to both primary and Appendix B.

### B2 — Band decode does not advance `base` for inactive roles
Spec §4.3 shader:
```
for (r=0..n_roles) {
    if (fmt[r]==0) continue;
    span = mtiles[r]*ks[r];
    if (bid < base+span) {...; break;}
    base += span;
}
```
`continue` skips `base += span`, so when a dispatch has inactive roles (mixed format classes always do; e.g. a Q8_0-class dispatch has k/v/gate inactive), `base` never advances past them and every subsequent active role's span is tested against the wrong origin → wrong `rid`/`tile`/`slice`, out-of-bounds weight/output reads.

Fix: compute `span` first, advance base unconditionally, then skip:
```
uint span = p.mtiles[r] * p.ks[r];
if (p.fmt[r] == 0u) { base += span; continue; }
if (bid < base + span) { ...; break; }
base += span;
```
with host guaranteeing `mtiles[r]=0` (span 0) for inactive roles so no phantom band. Alternatively remove inactive roles from the band entirely and re-pack; the push's fixed role indexing makes the zero-span approach the only ABI-compatible one.

### B3 — Optional fused ksum (§4.5) collides k and v partials
§4.5 proposes one dispatch summing both k and v from `part[0]`/`part[1]`, with per-role partial offset `part + slice*n_rec*M*4` and `M=1024` for both. In the fused GEMM, k (rid 1) and v (rid 2) both write partials at `part + slice*n_rec*1024*4` (same M, same ks=2) → the second role overwrites the first's slice-0/slice-1 data before ksum runs. ksum would then sum v's partials for both k and v outputs (or stale data).

Fix: keep the two original `ksum` dispatches in the first landing (spec already permits this and it still passes parity). If a fused ksum ever lands, it needs per-role partial bases (e.g. `part + role_index * ks * n_rec * M_max * 4` or separate gsplit sub-regions) and a matching offset in the GEMM epilogue; as written it is unsafe. Mark §4.5 as "not viable without offset change".

### B4 — Appendix B LDS sizing is inconsistent with its monomorphic bodies
Appendix B generates four bodies with compile-time `FMT`, but the LDS arrays (`Ws`, `Wm`, `Xs`, `Xsum`, `HALF_SCALE`, `MIN_TERM`) are dimensioned by the pipeline's specialization constant `FMT` (§4.2 assumes one FMT per pipeline). A single Appendix B pipeline cannot carry four different `FMT` spec constants, so either (a) the LDS is sized for only one fmt and the other three bodies OOB the shared arrays, or (b) the branch is not actually uniform at compile time. The primary arm avoids this by one fmt per dispatch.

Fix: Appendix B must either (i) use a single worst-case specialization (FMT fixed to a sentinel that enables all of HALF_SCALE/MIN_TERM and sizes LDS to the max over fmt 2/3/4/5, with runtime `FMT` selected per-WG but compile-time LDS already maxed), or (ii) drop the compile-time LDS specialization and allocate to the global worst case unconditionally. Until that is specified and the bitwise selftest passes, Appendix B stays unimplemented (spec already says this, but the LDS contradiction must be called out as a hard gate, not just "risk").

## MAJOR

### M1 — Arm predicate omits the Q5_K (`mmq_q5k`) condition
Spec §3 predicate: `pf_arm && pf_qkvg_fuse() && mmq_active() && mmq_v5() && mmq_xq() && !skip("proj")`. `mmq_on(fmt)` is false for fmt 4 unless `mmq_q5k()` (engine.rs:638-648, 699-704). The host supported set is `{2,3,4,5}`. A bundle with a Q5_K projection and `CHERRY_MMQ_Q5K=0` would still arm and run the v5 Q5_K body, which the host never routed to v5. Also `mmq_fmt` excludes 4.

Fix: predicate and `pf_qkvg_arm` must add `mmq_q5k() || !fmts.contains(&4)`. Equivalently gate fmt 4 on `mmq_q5k()` in the supported predicate.

### M2 — `wskip` specialization constant hardcoded to 1
Spec §4.1 spec array shows `WSKIP = 1` and §5.2 says "inherit same spec calculation as gemm_inner", but `gemm_inner` uses `wskip()` (engine.rs:2775, 615-617), which is 0 when `AUX_WSKIP=0`. Hardcoding 1 makes the fused path ignore `AUX_WSKIP=0` and diverges from the reference path's knockout behavior (and from `arms_for` which does not key wskip, so a CB recorded with wskip=1 replays with wskip=0 semantics mismatch).

Fix: spec constant must be `wskip()`, not literal 1, in both the fused shader spec builder and the selftest reference dispatch.

### M3 — Host must zero inactive roles' `mtiles`/`ks` and keep `n_roles=4`
The push keeps fixed role order (0=Q,1=K,2=V,3=gate) and `n_roles` 1..=4. If the host passes a compacted active count, `rid` no longer maps to the role's `w/y/x/M` slot. If it passes 4 but leaves `mtiles`/`ks` nonzero for inactive roles, B2's band includes phantom tiles.

Fix: always `n_roles = 4`; for inactive roles set `fmt[r]=0`, `mtiles[r]=0`, `ks[r]=1` (never 0, to avoid the shader's `/ p.ks[r]`), `M[r]` may be 0 (early-returns via `m0 >= M`), and `w[r]/y[r]` may be 0. Document this as an invariant in §4.3/§5.

### M4 — Split-K `ks` can differ per role and the band formula assumes per-role ks
`split_k(rows, k)` (engine.rs:1460-1468) depends on `rows`, so q/gate (3072) → ks=1 and k/v (1024) → ks=2 under defaults. The spec's `ks[4]={1,2,2,1}` is correct for this bundle, but `CHERRY_SPLITK_TILES`/`ROWS`/`AUX_NO_SPLITK` change it. The selftest covers ks=1 and ks=2, but the band decode `slice = (bid-base) % p.ks[r]` divides by `ks[r]`; if a role has ks=0 (host bug) or ks>1 with `mtiles*ks` overflow, WGs map wrong. Also `Kspan = K/ks` requires `K % ks == 0`; split_k already ensures `k % (16*ks*2)==0` for ks doublings, but the last doubling guard `k/(ks*2) >= 128` keeps slices ≥128. Fine for K=2304.

Fix: add an assert in `gemm_qkvg`: `ks[r] >= 1 && K % ks[r] == 0 && ks[r] <= 8` (or whatever max), and `mtiles[r]*ks[r]` fits u32. Also selftest should sweep `CHERRY_SPLITK_TILES` values, not just ks=1/2.

### M5 — `x_quant_pf` shared-region expansion and `xidx` must agree on SWA
For SWA, `x_quant_pf` returns `[base;3]` only when `regions[1]==0` (engine.rs:2673). If rmsnorm fusion (`xq_fused`) returns `[base,0,0]`, expansion gives `[base,base,base]` and `xidx={0,0,0,0}` reads `x[0]` — correct. But if `xq_fused` returns a non-zero region 1 on an SWA visit (bug in rmsnorm fusion), `xidx={0,0,0,0}` ignores it and reads region 0 → wrong k input silently. The fused path has no cross-check.

Fix: in `gemm_qkvg`, assert `if !full { x[0]==x[1] && x[0]==x[2] }` (or derive `xidx` from pointer equality), and fail loudly in selftest if violated. Also document that SWA visits require pointer equality.

### M6 — Replay: `n_rec` frozen but `grid.y` tail handling at replay
`grid.y = ceil(n_rec/TN)` frozen; at replay with smaller `n_actual`, WGs with `g_off >= n_actual` return early. This matches v5. But the fused dispatch has multiple roles with different `M` in one band; the early return `m0 >= p.M[rid]` is per-role and uniform (rid uniform). OK. However, if a replay batch has `n_actual` larger than recorded `n_rec` (should not happen within the same bucket `nb`), `g_n_tok` clamps per tile but tiles beyond `ceil(n_rec/TN)` do not exist → missing rows. This is the same bucketing contract as v5; no new issue, but the spec must state that `nb` bucketing (engine.rs:5379 `nb = n.next_power_of_two()`) guarantees `n_actual <= n_rec` only if recording uses the bucketed (padded) `n`. Verify `n_rec` is the padded `nb`-scale batch, not raw `self.n`. In `gemm_inner`, `n_rec`? Actually `self.n` is raw. The recorded grid uses `self.n.div_ceil(TN)` (engine.rs:2806), and `n_rec` pushed as `self.n * t.rows()` (engine.rs:2801). Wait `n_rec` field in spec = recorded batch `self.n`, not the padded `nb`. At replay with a different raw n in the same power-of-two bucket, `n_actual` can exceed recorded `n_rec` if replay n > recorded n. v5 has the same exposure. This is a pre-existing assumption, not new, but the spec's "n_rec freezes the partial-sum stride" must not be misread as "n_rec is the bucket max".

Fix: document that `n_rec` is the recording batch's raw `n` and replay correctness relies on the existing bucket/`nb` contract (no change from v5). If the fused arm wants tail safety, it must keep using `tick_n` for `g_n_tok` and not assume `n_rec >= n_actual`.

### M7 — `K` field assumed constant 2304
Spec hardcodes `K = 2304` in §4.1 table and `Kspan = K/ks`. For other bundles (different model) K differs. The host must push `t.k()`, not 2304. The selftest uses the model's K. Fine, but the spec text should say `K = t.k()` (host-derived), not a constant. Minor wording but risk of a hardcoded 2304 in implementation.

Fix: change "2304" to "t.k() (host-derived; 2304 for Inkling-2)".

### M8 — Barrier count claim and `group_begin_t`/`group_end`
Spec §4.4 says "The fused dispatch is inside the existing L1071 group, so Rec::dispatch emits no per-dispatch barrier; the group-end barrier is the single RAW epoch". Correct for in-group dispatches. But split-K partials need an explicit barrier before ksum (§4.4 "Split-role partials require the explicit barrier before ksum"). `Rec::barrier` inside a group? `Rec::barrier` sets pending; group_end emits one barrier. Calling `rec.barrier` inside the group may be coalesced/deferred. v5's gemm_inner calls `rec.barrier(self.g())` inside the group (engine.rs:2818) for split-K, then ksum dispatch, then another barrier. So the pattern exists. But the fused path does this per format class inside one `group_begin_t`/`group_end`. If two classes both have split roles, the barrier/ksum interleaving must be: class A GEMM → barrier → ksum(A's k/v) → class B GEMM → barrier → ksum(B's k/v). But k/v belong to exactly one class per visit (single fmt per role), so only one class has k/v. Fine. But the spec's host pseudocode (§5.3) shows `... gemm_qkvg(...)` then `... ksum for k and v ...` outside gemm_qkvg, which is correct. Ensure `gemm_qkvg` itself does NOT emit ksum (spec §5.2 says it "then emits the ksum barrier per split role" — ambiguous). Clarify: `gemm_qkvg` emits only the GEMM dispatch + the explicit pre-ksum barrier (when ks>1), and the host calls ksum after, matching v5.

Fix: reword §5.2: `gemm_qkvg` records the dispatch and, if any role has ks>1, one `rec.barrier` before returning; ksum dispatches are recorded by the caller.

## MINOR

### m1 — `rid` fallback when no active span matches
If `bid >= total active span` (should not happen if grid.x exact), `rid` stays 0 and the WG proceeds with role 0. Add `if (rid >= p.n_roles || p.fmt[rid] == 0u) return;` after the decode loop. Belt-and-braces.

### m2 — `g_n_tok` underflow guard
`g_n_tok = min(TN, n_actual - g_off)` is computed after the `g_off >= n_actual` early return, so no underflow. Keep that ordering in the final shader (spec already has it). Note in review: do not reorder.

### m3 — `n_groups` unused in primary arm
Field kept for stretch variant; ensure it does not affect grid or replay (it doesn't, grid uses n_roles). Fine, but the selftest should assert `n_groups==1` for primary.

### m4 — Selftest layer set and `full` mapping
Selftest uses layers {0,3,5,15,17,18,19,20,21,23}. Layer 0 and 15 have Q6_K q (fmt 5) + Q8_0 others → 2 classes. Layers 18-23 → up to 3 classes. Good coverage. But layer 5 and 11 and 17 and 23 are the full (X-region) layers; the set includes 5,17,23 but not 11. Add layer 11 to cover the second full layer's X region (5/11/17/23). Minor coverage gap.

### m5 — Negative controls only permute xidx and swap w
Spec §8.6 controls (a) xidx swap and (b) w swap. Add (c) swap `y[0]↔y[3]` (q↔gate output) to catch output-pointer crosstalk, and (d) set `ks[1]=1` (k without split) to catch partial-stride bugs. Optional but cheap.

### m6 — VGPR budget verification
Spec targets ≤128 VGPRs. The fused shader keeps one `g_acc[RM][RN]` = 32 floats plus role-decode scalars. But the band decode adds a small loop; the early-return uses `p.M[rid]` (uniform). Should not raise VGPRs. Verify with `RADV_DEBUG=shaders` on all four format classes, especially Q6_K (HALF_SCALE, 2 Ws slots) and Q4_K/Q5_K (MIN_TERM). The spec already requires this; flag as a gate, not a code issue.

### m7 — `push_bytes` 256 and 236 B payload
Payload 236 B ≤ 256 B push range (gpu.rs:433/475). OK on RADV. But the shader's `layout(push_constant, scalar)` must declare exactly the fields summing to ≤256; glslc will reject >256. The 20 B zero tail makes 256 exactly. Ensure the GLSL struct's total is 236 (or 256 with explicit padding), not 236+padding that exceeds 256. Fine.

### m8 — `KO` timing knockout and staging
If `KO=1`, `stage32` returns early (v5 line 233), leaving `Wi` uninitialized; dots still run (unless KO=2) and produce garbage, but output is discarded in timing mode. The fused path inherits. Not a correctness issue for KO=0 (default). Ensure selftest runs with KO=0 (default) and does not assert on KO=1 outputs. Spec already uses ko from env (default 0).

## Summary of required spec edits before implementation
1. Fix B1 epilogue formula to use `g_off + tok`.
2. Fix B2 base advancement for inactive roles.
3. Mark B3 fused ksum as unsafe as written; keep two ksums in first landing.
4. Resolve B4 Appendix B LDS/specialization contradiction or gate it.
5. Add M1 mmq_q5k condition to predicate.
6. Use M2 `wskip()` not literal 1.
7. Document M3 inactive-role invariants.
8. Clarify M8 `gemm_qkvg` ksum ownership.
9. Minor wording M7 (K host-derived), m4 layer 11.

All other aspects (grid decomposition, barrier uniformity of early returns, X-region mapping, replay bit 22, tail guards, split-K band) are internally consistent after the above fixes.<|end|><|start|> assistant<|channel|>final<|message|>Report written to `rt1_pf_qkvg_fusion.md`. Key findings: epilogue row-index bug (B1), inactive-role base-advancement bug (B2), fused-ksum partial collision (B3), Appendix B LDS/specialization contradiction (B4), missing `mmq_q5k` predicate (M1), hardcoded `wskip=1` (M2), plus several major/minor items. All with exact fixes. Done. Done. No further action.<|end|><|start|>tool_call_begin|xml<|message|><rfl:parameter name="name">
commit">
<arg_key>d</arg_key>
<arg_value>{"subject":"Red-team Pass 1 report for pf_qkvg fusion spec","body":["- Wrote scratch/rt1_pf_qkvg_fusion.md with BLOCKER/MAJOR/MINOR findings and fixes."]}