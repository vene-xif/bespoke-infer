# Spec Red-Team Pass 2 — `spec_pf_gu_q8_bsoa.md` (BSOA pf2, cherry-inkling2-vulkan)

**Scope:** read-only audit of the BSOA spec against `main @ e80ab51efc68b5fc78be752110284440acaf9077`.
Repo untouched; only this file written. Static source audit + direct read-only GGUF header parse; **no GPU runs**, so every hardware-performance claim below is marked unverified until the spec's own gates run.

## Verdict: **CONDITIONAL-GO**

The core idea is sound and the load-bearing facts check out: 13 fmt-9 layers / 29 of 48 slots, exact `2,032,128 B/expert` with zero VRAM delta, bit 27 genuinely free, a real ungrouped `mmv6` reader for spec==2, and the replay key already carries arbitrary arm bits. No REJECTED dead-end is re-litigated. But the spec as written has **concrete wiring holes that would produce wrong bytes or a vacuous test** if implemented literally:

- boot asserts are placed where they land *after* the repack/upload (not fail-closed);
- `layout_of` pseudocode would silently repack fmt 6/7/8 when only `CHERRY_GU_BSOA=1` is set;
- changing `mmv6_spec_soa(bool → u32)` breaks three existing call sites plus a hardcoded selftest flag;
- the proposed `bsoa` prefill test compares two arms of the *same* shader unless the independent `gemm_mmq + situ_q8` anchor is explicit;
- the "4 workgroups/CU" claim contradicts the platform KB and needs an in-engine shaderstats re-measurement.

All are spec-level fixes, not a redesign. **Do not implement until the checklist at the end is folded into the spec.**

---

## 1. ABI & spec-constant wiring

### 1.1 What is correct

| item | evidence |
|---|---|
| `SOA` specialization ids are shader-local, not a single shared ABI: `gemm_mmq_gu_q8`/`gemm_mmq` id 10, `gemm_mmq_v5` id 11, `gemm2` id 12, `mmv6` id 13, `mmv6_moe_dedup` id 9. The spec uses `10` for `gemm_mmq_gu_q8` and `13` for `mmv6` — correct. | `engine/shaders/gemm_mmq_gu_q8.comp:50`, `mmv6.comp:29`, `gpu.rs:684-695`, `gemm2.comp:25`, `gemm_mmq_v5.comp:21`, `mmv6_moe_dedup.comp:50` |
| `soa_c` is declared but **never read** by any shader; adding `SOA_ROW=1`/`SOA_BLOCK=2` to the push word does not change push layout or lengths (`124` fused, `140` dedup). | grep `soa_c` across `engine/shaders/*.comp,*.glsl`: declarations only; `gpu.rs:765-770`; `engine.rs:5102,3389,3433` |
| All existing shader consumers test `SOA != 0u` / `SOA == 0u`; there is no literal `SOA == 1u` that a `c=1` value would break. `gemm_mmq_v5`'s `SOA == 0u` only guards the REGX path and BSOA forbids v5. | grep `SOA` in shaders; `gemm_mmq_v5.comp:36-38` |
| `RAW` for fused BSOA: current vector is `[fmt,1,16,4,32,1,wskip(),1,0,1,flag]` at `engine.rs:5094`; spec's `bsoa → 0` change is the only RAW edit needed. `BUF = (RAW != 0 && RN > 4) ? 1 : 2`, so RAW=0 keeps `BUF=2` as claimed. | `engine.rs:5094-5095`; `gemm_mmq_gu_q8.comp:60` |
| `gemm_moe` split is needed: today `raw = soa.is_some() || …` and `mmq_raw` would force RAW=1 + row-major plane reads for BSOA. Spec's fail-closed guard in `gemm_moe` is the right second line. | `engine.rs:3155-3172,3196-3200` |
| Push fields used by BSOA are already present: `p.M = ff = 1152`, `TM = RM*TX = 128`, so `h = t/TM ∈ {0,1}`, `rows = 2*p.M = 2304` — the spec's indexing arithmetic matches `row_addr()` and the 98-B record layout. | `gemm_mmq_gu_q8.comp:64-66,110-118`; `mmv6.comp:407-411` |
| `group_dot_bsoa` repeats the exact `group_dot_soa` FP tree (`gd` order, `si = (aux >> 7*l) & 127`, `d * (0.5 + aux>>28) * 0.5 * s`), and the prefill `bsoa_decode_w` maps `wp[0..3] → Wi[4h..4h+3]` with the canonical sign indices. Bit-identity is structurally plausible. | `mmv6.comp:287-300`; `gemm_mmq_gu_q8.comp:349-384` |

### 1.2 Defects to fix in the spec

1. **`mmv6_spec_soa` signature change breaks existing callers.** Spec §3.3/§8 change it to `soa_kind: u32` but do not list the call sites. Today there are three: `tune.rs:112` (`true`), `selftest.rs:842` (`true`), `selftest.rs:3420` (`true`). All must become `SOA_ROW` (=1) and the BSOA path must pass `SOA_BLOCK` (=2), or the existing SoA parity/bench paths compile-break or silently push spec id 13 = 1.
2. **`gu_fuse_q8_one` hardcodes the flag.** `selftest.rs` `spec.push(soa.is_some() as u32)` in the existing `gu_fuse_q8` fixture must become `soa.map_or(0, |s| s.c)`. Otherwise any BSOA fixture built by reusing this helper dispatches `SOA=1` with BSOA bytes.
3. **`soa_check` prefill arms hardcode `spec_soa.push(1)`** (`selftest.rs:903-904`) — correct for row-major, but the new `bsoa_check` must not copy that line.
4. **`layout_of` pseudocode is ambiguous and dangerous.** §1.3 says "`fmt == 9 && gate_up_bsoa_on()` → `soa_plan_b` else `soa_plan`" while prose says fmt 6/7/8 must still follow `CHERRY_GATE_UP_SOA`. Implement literally and `CHERRY_GU_BSOA=1` alone repacks fmt 6/7/8 too (currently `gate_up_soa_on()` is false by default). Required predicate, explicit: if `!gate_up_bsoa_on() && !gate_up_soa_on() → None`; if `fmt==9 && gate_up_bsoa_on() → soa_plan_b`; else `soa_plan` (with `c = SOA_ROW`). Mutual exclusion means **override for fmt 9 only**, not "or" for all IQ formats.
5. **Spec must state that `soa_flag()` returns `s.c` and that `soa_plan()` sets `c=1`.** Otherwise `SOA` for the shipped row-major path regresses from 1 to 0 and every row-major SoA dispatch reads canonical offsets into plane bytes. (`model.rs:158-161,224-232`.)
6. **mmv6 clamp placement.** `mmv6_min_wgs` (`tune.rs:61-80`) can *lower* waves after a tune choice is read; spec's clamp inside `mmv6_choice_s` is the final authority and does give WAVES>=2 for BSOA+SITU. Keep the clamp in `mmv6_choice_s`, not only on `ch` in `engine.rs`, or a WGS-min clamp can reintroduce WAVES=1 and halve sectors.

---

## 2. Boot-time repack (model.rs / engine.rs)

### 2.1 Independently verified facts

- Read the GGUF header directly (`Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf`, GGUF v3, 744 tensors). Using the repo's type map (`bespoke-infer/sdk/weights/src/gguf.rs:52`: `18 = IQ3_XXS → fmt 9`, `40 = NVFP4 → 11`, `20 = IQ4_NL → 10`, `22 = IQ2_S → 8`), fmt-9 `ffn_gate_up_exps` layers are exactly `blk.{9,10,11,13,14,15,16,17,19,20,21,22,23}` — **13 layers**; dims `[2304,2304,128]` on all 13; `98*(2304/256)*2304 = 2,032,128 B/expert`; 13 × 128 × 2,032,128 = **3,381,460,992 B**.
- `slot_layer` (`engine.rs:1604-1610`) maps slots 0-23 → layers 0-23, 24-35 → 6-17, 36-47 → 6-17. Counting fmt-9 visits gives **29 of 48** slots, matching §0 exactly (8 core pass 1 + 8 pass 2 + 8 pass 3 + 5 coda).
- Every fmt-9 gate_up has down fmt 11 (`blk.9–19`) or fmt 10 (`blk.20–23`); `gu_fuse_q8_layer` (`engine.rs:378-386`) accepts both given `mmq_active()`, `mmq_iq4nl()` default-on.
- **Zero extra VRAM holds.** `upload_card` sizes the arena with `eb * dims[2] + 64` (`model.rs:352-356`); BSOA `eb` equals canonical `eb`, so `Plan`, `expert_bytes`, and the split-K y stride are unchanged. `+64` slack is identical in both arms.
- Alignment: `d = 41,472` is 32-B aligned → `a = d`, `b = 1,368,576`, total exactly canonical; no padding, so `push.soa` offsets stay 4-B aligned and `U32` loads are legal.

### 2.2 Defects to fix in the spec

1. **Boot asserts are in the wrong place.** §1.4 says "In `Engine::new`, after `set_mmq_support` and before/around `upload_card`". In reality `Engine::new_ex` (`engine.rs:3822-3825`) calls `Card::new`, and `Card::new` calls `model.upload_card` at `engine.rs:2043` — `Gpu::open`/`set_mmq_support` (`gpu.rs:211-219`) happen inside `Card::new:2027`, i.e. *before* upload, but any `Engine::new` assert lands *after* 3.38 GiB has already been repacked and uploaded. With `CHERRY_GU_BSOA=1 & CHERRY_MMQ=0` boot still fails, but not fail-closed at the repack boundary. Move the guard module into `Model::upload_card` (top, before `layout_of`/`plan`) or into `Card::new` before `line 2043`, and keep a single source of truth callable from both.
2. **"One 2 MiB host scratch at a time" is inaccurate.** `soa_repack` allocates `vec![0u8; total * nexp]` (`model.rs:285`) — ~260 MiB host for one gate_up tensor; `upload_card` then writes per expert. The spec's claim is inherited from a stale comment (`model.rs:368`). Either implement per-expert repack to match the claim or correct the spec to "0 extra VRAM; transient host buffer = one tensor (~260 MiB), same as shipped SoA". Not a VRAM blocker, but do not leave a false zero-host-cost claim in the ledger.
3. **Fail-closed repack check must be explicit about *every* reader.** §1.4 lists the right predicates (`mmq_active`, `mmq_xq`, `gu_fuse_q8_on`, `situ_q8_on`, `!moe_dedup_gu`, `!moe_tn128`, `!mmq_a256`, `gtn==64 && gtx==16`, `ff%64==0`, at least one fmt-9 gu, down fmt 10/11). Add `ensure!(g.wave64)` explicitly: `mmv_moe_situ` already enforces it for `soa.is_some()` (`engine.rs:3301-3303`), but the boot guard should say so. Do **not** add `situ_fuse_on()` as a requirement: with `CHERRY_NO_SITU_FUSE=1`, gate_up falls to `mmv_moe` with `SITU=0, M=t.rows()=2304`, and `group_dot_bsoa`'s `rows = p.M` branch is correct — that path should keep working.
4. **Combination behavior, confirmed by source:**
   - `CHERRY_MMQ=0` → `mmq_active()` false (`engine.rs:650-655`), `gu_fuse_q8_layer` down arm false (`engine.rs:385`) → prefill would route BSOA into `gemm_moe` (unsupported). Boot assert catches it.
   - `CHERRY_GU_FUSE_Q8=0` → `gu_fuse_q8_on()` false (`engine.rs:360-370`) → same fallback. Boot assert catches it. Note `gu_fuse_q8_on()` **defaults to true** when unset, so `CHERRY_GU_FUSE_Q8` must be explicitly 0 to exercise the failure.
   - `CHERRY_MMQ_NO_XQ=1` / `CHERRY_SITU_Q8=0` → `mmq_xq()` / `situ_q8_on()` false; boot asserts catch both.
   - `AUX_EMU=1` → `gate_up_bsoa_on()` panics by design (spec §1.3); acceptable, but document that `AUX_EMU=1` cannot be used for any BSOA A/B.
   - `spec == 2`: `grouped = … && k.spec != 2` (`engine.rs:4903`), `soa_gu` forces `g_gu=false` (`4907-4908`), `moe_dedup_gu()` false by boot assert → `mmv_moe_situ` (`engine.rs:5067-5069`) → `mmv6` with `SITU=1`, `SOA=2`. No new dispatch path; correct. The WAVES>=2 clamp applies to both decode and verify since both use `mmv6_choice_situ`.

---

## 3. Replay bit 27 / CB stability

- **Bit 27 is free.** `engine.rs:872-927` enumerates bits 4-14, 16-21, 23-26, 28-29; comment at `:907` explicitly says "bit 27 stays free". No other constant uses `1 << 27` (grep confirmed). Adding `const ARM_GU_BSOA: u32 = 1 << 27` is safe.
- **Setting it unconditionally in `arms_for` is required and sufficient.** `segment_cb` computes arms before the cache lookup (`engine.rs:5749-5754`) and the key tuple includes `arms` (`:5798-5800`), so a CB recorded on either layout cannot replay under the other. Because `gate_up_bsoa_on()` is a process-frozen `LazyLock`, computing it for every `K` (prefill, decode, spec==2) cannot split arms mid-process.
- Tier-2 arm mixing (`(kp & !TIER2) | (kt & TIER2)`, `engine.rs:5754`) takes bit 27 from `kp`; that is fine since the value is toggle-derived, not shape-derived.
- No replay-key *format* change is needed; the tune side must still bump `CANDIDATES_VERSION` 27→28 and add `-bsoa` (`tune.rs:186,192-203`) so a cached `-soa` choice cannot be reused. Keep `-soa` distinct from `-bsoa`.
- **Hardware caveat:** CB capture freezes push constants. The spec correctly does not move any tick-varying value into a push; `soa_a/soa_b/soa_c` are boot-frozen, so this does not conflict with dead-end `2026-12-01` (per-visit pushes in recorded CBs).

---

## 4. Deadends.md and hardware-fact conflicts

- **No direct REJECTED conflict.** `kernel-kb` has no BSOA/block-major record (grep of `records/`, `index.md`, `deadends.md` is empty), so ground rule 0 requires the new record the spec already lists as step 9.
- `deadends.md:87-88` rejects *128-K raw records / spec word 11* on **`gemm_mmq.comp`** ("keep `gemm_mmq.comp` at HEAD with the 11-word spec and 256-K layout"). BSOA leaves `gemm_mmq.comp`, `CHERRY_IQ3_RAW128`, and `RAWCS` untouched, and uses 256-K superblocks (`kb >> 3`). No conflict — but the spec must say so explicitly so an implementer does not "simplify" by appending a word to `gemm_mmq.comp`.
- `deadends.md:23` rejects wave-private LDS staging on gfx803; BSOA decode keeps direct per-lane loads (no new LDS). `deadends.md:47` requires spec==2 to stay on ungrouped `mmv6` — the spec complies. `deadends.md:77` forbids tick-varying pushes in recorded CBs — the spec adds none. `deadends.md:52` requires `AUX_NO_REPLAY=1` for in-process arm sweeps — §6.4/§6.5 comply; the `--filter` commands are one process per arm, so they are fine.
- `deadends.md:97` (erratum) says do not reuse standalone-harness VGPR numbers for occupancy without cold-cache shaderstats; re-read `hardware/gfx1030/occupancy.md` first. The spec's VGPR 128 / SGPR 108 / 1,889 instructions come from `/tmp/guprobe` with a standalone harness; **not yet verified in-engine** with the 124-B push and 11 spec words. §6.2's in-engine shaderstats gate must be treated as a hard gate, not a formality.
- **Concrete conflict: "4 workgroups/CU" is not supported by the platform KB.** `hardware/gfx1030/occupancy.md:18-22` states the measured RADV/ACO ceiling on this toolchain is 16 wave32 / 2 workgroups at 256 threads, and instructs using `<=128 VGPR, <=32 KiB LDS` budgets instead of claiming a third/fourth workgroup. `research_gu_q8_raw_bypass.md:208-211` claims "LDS 16,384 → 4 WGs/CU, VGPRs never cap" for the standalone harness. Those disagree. The prefill timing may still be real, but **the spec's §2.4 / §0 occupancy statement must be replaced with "LDS no longer limiting; VGPR/subgroup-limited to the measured in-engine count (to be confirmed by cold-cache shaderstats)"**. Do not use 4 WGs/CU as an acceptance condition or an explanation for the win.
- `hardware/gfx1030/subgroups.md:7-10`: RADV/NAVI21 uses 64-lane subgroups; a 256-thread WG has 4 subgroups. The spec's "8 subgroups/SIMD" shaderstat field is an occupancy metric, not the WG's subgroup count; do not conflate them in the ledger.
- Decode sector argument: with `RPW=8`, `LPR=8`, 8 lanes of a row have fixed `ib = lane & 7`, and the 8 rows of a wave hit 8 consecutive dwords of one `(bi,half)` field — one full 32-B sector, matching row-major's 8-B `U64v` × 8 rows. The arithmetic is correct. The remaining risk is RDNA2 **line** granularity (the two halves live 9 KiB apart, so no shared 64-B line); the KB has no measured 32-B-vs-64-B sector-fetch fact for this path. Treat the "decode is neutral" claim as a hypothesis to be settled by §6.5, not as a derived fact.

---

## 5. Selftest non-vacuity (both prefill and decode)

### 5.1 What the fixture gets right

- `soa_check` (`selftest.rs:769-942`) is the right template: it repacks from raw GGUF bytes into fresh arenas, runs canonical vs repacked arms with identical x/ids/tick/scale, compares every output f32 **bitwise**, requires nonzero finite counts, and sweeps SITU 0/1 × TLDS 0/1 × WAVES 1/2/4/8. The BSOA fixture should be a sibling of this, not a modification of the production model's uploaded tensor.
- Existing `gu_fuse_q8_check` (`selftest.rs:9044-9259`) already implements the independent prefill anchor: `gemm_mmq` v4+LUT → `situ_q8` vs `gemm_mmq_gu_q8`, with canonical and row-major SoA arms and full/partial 64/32-token items. Reuse it as the third arm.

### 5.2 Gaps that make the proposed test vacuous or fragile

1. **Prefill has no independent anchor as written.** §5.3 compares "same pipeline twice" (canonical RAW=1 vs BSOA RAW=0). That proves the two layouts agree *within* `gemm_mmq_gu_q8`, but an epilogue bug shared by both arms passes. The spec says "anchor against `gemm_mmq` v4+LUT + `situ_q8`" but does not make it a required third arm or call `gu_fuse_q8_check`. Fix: require a third arm that dispatches `gemm_mmq`+`situ_q8` over the canonical bytes and compares its Q8_1 stream to both fused arms, or run `selftest --filter gu_fuse_q8` with the BSOA buffer added as an additional case.
2. **`bsoa_check` must work when `CHERRY_GU_BSOA=0`.** It is proposed for the unconditional full sweep; if it reads the already-uploaded `model` layout, the default-off sweep is vacuous. Require it to decode raw GGUF bytes itself (`model.gguf.bytes(name)`) and repack locally, as `soa_check` does, and to dispatch `SOA=2` explicitly regardless of the env toggle.
3. **Negative controls need specified pushes.** "canonical bytes fed to the `SOA=2` reader" must still push the BSOA `Soa{a,b,c=2}` offsets (otherwise the reader may address the `d` plane as qs) and "BSOA bytes → SOA=0 reader" must push row_bytes=882 / expert_bytes=2,032,128. Require `0 differing bits` for the positive arms, `>=1 differing bit` **plus finite/nonzero output** for both controls; a control that merely reads OOB and produces NaNs should not count as "differs".
4. **Zero the output buffers before each arm.** With TN=64 and items of 32/100 tokens, per-item tails leave some `b.act`/`y` positions unwritten; comparing two differently-initialized buffers can FAIL spuriously (or PASS on shared garbage). `soa_check` explicitly zeroes `yc`/`ys` each case (`selftest.rs:829-830`); copy that.
5. **Mutation control for wrong-layout bugs.** The cross-wire controls prove layout *sensitivity*, not that a specific addressing mistake (swapped halves, wrong `bi = sb*8+ib`, wrong `rows`) is caught. Add a cheap injected-bug control: deliberately swap the two qs halves in one scratch expert and assert `bsoa_check` reports at least one diff against the canonical reference. This is the direct proof the test "catches wrong-layout bugs" for both prefill and decode.
6. **Wire the signature changes into the test.** Items 1-3 of §1.2 (`mmv6_spec_soa` callers at `selftest.rs:842,3420`, hardcoded `spec.push(flag)` in `gu_fuse_q8_one`) must land in the same patch as `bsoa_check`, or the selftest either fails to compile or tests row-major SoA while logging `bsoa`.
7. **Spec==2 coverage.** `selftest --filter bsoa` runs with `CHERRY_GU_BSOA=1` but the selftest process does not exercise `spec == 2`; §6.6's `spec-check` is the only verify proof. Keep it as a hard gate: 0/128 mismatches both arms, and add an explicit `bsoa` line that the SITU=1 WAVES>=2 clamp is active (e.g., log the chosen WAVES for the BSOA SITU fixture).

---

## 6. Exact fix checklist before implementation

1. `model.rs`: add `SOA_ROW=1`, `SOA_BLOCK=2`; `soa_plan` sets `c=SOA_ROW`; `Tensor::soa_flag()` returns `s.c` (not `is_some()`). Add `soa_layout_block` / `soa_plan_b` / `soa_repack_b` with `(a,b,total)` and the exact `total == canonical` check. Add `gate_up_bsoa_on()` with strict 0/1 parse and `AUX_EMU=1` refusal.
2. `model.rs::upload_card`: replace `soa_of` with `layout_of` using the explicit three-way predicate from §1.2 item 4 (canonical when neither toggle is on; BSOA for fmt 9 only when `CHERRY_GU_BSOA=1`; row-major otherwise) and `bail!` when BSOA is armed but `soa_plan_b` returns None. Keep arena sizing at `eb*nexp + 64`; do not add VRAM. Correct the host-scratch claim in spec/comments.
3. `engine.rs`: move the fail-closed guard module to **before** `upload_card` (`Card::new` before `:2043`, or top of `Model::upload_card`), including `g.wave64`, `mmq_active`, `mmq_xq`, `gu_fuse_q8_on`, `situ_q8_on`, `!moe_dedup_gu`, `!moe_tn128`, `!mmq_a256`, `gtn==64 && gtx==16`, `ff%64==0`, 13-layers/down-fmt shape checks. Do not require `situ_fuse_on()`.
4. `engine.rs`: `ARM_GU_BSOA = 1 << 27`; set it unconditionally in `arms_for` (all K). No replay-key format change; no tick-varying pushes.
5. `engine.rs`: fused dispatch spec `[fmt,1,16,4,32,1,wskip(),raw,0,1,c]` with `raw = bsoa ? 0 : 1`; `gemm_moe` `raw = bsoa ? 0 : soa.is_some() || …` plus the BSOA guard; dedup guard in `mmv6_dedup_gate_up`.
6. `gpu.rs`: `mmv6_spec_soa(spec, u32)`; update **all three** callers (`tune.rs:112`, `selftest.rs:842`, `selftest.rs:3420`) to pass `SOA_ROW=1`; BSOA paths pass `SOA_BLOCK=2`. Keep conditional append so canonical pipelines keep 13-word keys.
7. `tune.rs`: `mmv6_choice_s` passes `t.soa.map_or(0,|s| s.c)`, applies `WAVES = max(2)` for BSOA+fmt9+SITU; `-bsoa` tag distinct from `-soa`; `CANDIDATES_VERSION = 28`.
8. `selftest.rs`: add `bsoa_check` with raw-GGUF fixtures, zeroed outputs, decode matrix (SITU 0/1 × TLDS 0/1 × WAVES ≤ max_wg), prefill counts spanning 64, independent `gemm_mmq+situ_q8` third arm, both specified negative controls, and an injected swapped-half mutation control. Update `gu_fuse_q8_one`'s hardcoded spec flag. Wire `--filter bsoa` and the unconditional full sweep.
9. Shaders: `gemm_mmq_gu_q8.comp` §2 functions/loop with `SOA==2` arm (leave `gemm_mmq.comp` 11-word/256-K layout untouched); `mmv6.comp` `group_dot_bsoa` + `SOA==2` branch with `rows = (SITU?2:1)*p.M`. No `SOA=3` prototype, no `mmv6_moe_dedup` gate_up reader, no LDS wave-private decode staging.
10. Docs/ledger: remove/correct the "4 WGs/CU" claim; state that VGPR/LDS numbers are standalone-harness until the in-engine cold-cache shaderstats gate passes; record `CHERRY_GU_BSOA` in README env table, `engine/LOG.md`, and a new `kernel-kb` record with the actual shaderstats/YHASH/bench outputs.
11. Gates: §6.1–§6.7 all green **including** the decode zero-regression gate (§6.5) and `spec-check` 0/128 (§6.6). Keep default `CHERRY_GU_BSOA=0` until §6.5 passes; ≤0.02 ms/step whole-step tolerance is a measurement gate, not a derivation.

**Bottom line:** the optimization is worth landing; the spec needs the eleven edits above before it is implementation-ready. Without items 1-6 and 8 it can repack the wrong formats, fail after the fact instead of fail-closed, or ship a self-consistent-but-unanchored selftest.

---

### Evidence / checks performed
- `git status --short` clean; `git log -1` = `e80ab51` (read-only).
- Full spec read (715 lines); component rules `bespoke-infer/CLAUDE.md`; `kernel-kb/deadends.md`, `index.md`, `hardware/gfx1030/{occupancy,subgroups,membw_and_matvec_baseline,vram_and_desktop_budget}.md`.
- Direct GGUF header parse of the 11-GiB model (read-only mmap) to verify 13 layers / 29 slots / 2,032,128 B per expert and down formats.
- Targeted source reads: `model.rs`, `gpu.rs`, `tune.rs`, `engine.rs` (replay bits, `arms_for`, `segment_cb`, `Card::new`, `Engine::new_ex`, `gemm_moe`, `mmv_moe*`, dispatch sites), `selftest.rs` (`soa_check`, `gu_fuse_q8_one`, filter wiring), shaders `gemm_mmq_gu_q8.comp`, `mmv6.comp`, `gemm_mmq*.comp`, `gemm2.comp`, `mmv6_moe_dedup*`, `dq.glsl`, `common.glsl`.
- No GPU commands, no build, no test execution; performance/occupancy numbers quoted from the spec/research are explicitly labeled unverified.
