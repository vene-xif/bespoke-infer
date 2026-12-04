# Spec Red-Team Pass 2 — IC-resident pure-INT8 dense prefill GEMM

Spec: `scratch/spec_pf_ic_dense_i8.md` (775 lines) vs `bespoke-infer/cores/cherry-inkling2-vulkan` @ `a7630a8`.
Builds on `scratch/rt1_pf_ic_dense_i8.md`; Pass 1 B1–B5 and M1–M9 stand and are **not re-litigated** here.
Ground truth for the shipped baseline is the owner-supplied Wave D measurement (not present in the repo):
`q 79.7 + gate 78.1 + o 72.2 + k 29.9 + v 29.4 + xq2_transpose 5.8 = 295.1 ms`.
Repo sources: `engine/src/engine.rs`, `engine/shaders/gemm_mmq_v5.comp`, `engine/src/selftest.rs`,
`bespoke-infer/kernel-kb/hardware/gfx1030/*`, `kernel-kb/deadends.md`, `kernel-kb/records/*`.

## Verdict

**CONDITIONAL-GO** — run this as a strict opt-in (default 0) *experiment* on the real card, with the
checklist in §6. **NO-GO** for flipping the default, for the 172–200 ms milestone claim, or for the
spec's headline "-50 to -64 ms" as a win over the shipped baseline: that number is measured against a
stale 333 ms v5 baseline, not Wave D's 295.1 ms. Against Wave D the honest upper bound is ~26 ms and
the production-realistic value is **0–10 ms**, with `o` regressing and `k/v` excluded.

---

## 1. Hardware / baseline audit — the win is mostly already spent

### R2-B1 — The spec compares to 333 ms; production is 295.1 ms (BLOCKER for the milestone claim)

§8/§9 use `baseline 333 ms` and report `net -50..-64 ms`. The shipped Wave D REGX baseline is 295.1 ms.
Per-op implied TOPS for the 8192-token pass (24 layers, FLOPs = 2·M·8192·K·24):

| op | TFLOP | Wave D ms | Wave D TOPS | spec i8 ms | spec TOPS | Δ vs shipped |
|---|---:|---:|---:|---:|---:|---:|
| q | 2.783 | 79.7 | 34.9 | 67.6 | 41.2 | **−12.1 ms** |
| gate | 2.783 | 78.1 | 35.6 | 67.6 | 41.2 | **−10.5 ms** |
| o | 2.783 | 72.2 | 38.5 | 73.5 | 37.9 | **+1.3 ms (regression)** |
| k | 0.928 | 29.9 | 31.0 | 24.5 | 37.8 | −5.4 ms *only if k/v switch* |
| v | 0.928 | 29.4 | 31.6 | 24.5 | 37.8 | −4.9 ms *only if k/v switch* |
| xq2_transpose | — | 5.8 | — | 0 | — | 0 under shipped REGX=1 (see R2-B2) |

The `o` projection is **worse** than the shipped kernel: the prototype measures 37.9 TOPS at
M=2304/K=3072 (§4.7) while Wave D's `o` already runs at 38.5 TOPS. The spec's "was 88" column is
pre-Wave-D and must not be used for an ABBA acceptance test.

Scenarios (chunk 1024, 8 chunks, dequant 11–21 ms included; user's ~12–26 ms arithmetic is the best case):

| scenario | GEMM+transpose saving | dequant | net |
|---|---:|---:|---:|
| A: production REGX=1, k/v stay v5 (Pass 1 B2), o regresses, transposes still emitted | −21.3 ms | +11…21 | **0.3–10.3 ms** |
| B: REGX=0 (transposes gone), k/v force ks=1 (quality/parity cost), dequant low end | −37.4 ms | +11 | **26.4 ms** |
| C: spec's own accounting vs stale 333 ms | −71…−75 ms | +11…21 | 50–64 ms (not a shipping comparison) |

Scenario B is not the shipped configuration and requires the ks/parity change in R2-B3. Scenario A is
inside A/B noise of a 295 ms pass. **Acceptance must be measured against REGX=1 HEAD**, not REGX=0.

### R2-B2 — "XQ2 transpose is skipped" is false in the shipped configuration (BLOCKER for ABBA setup)

`dense_q8_regx()` is `cfg01_default(..., true)` (`engine.rs:696-699`); `x_quant_pf` emits the
transposes whenever `regx_on()` (`engine.rs:2987-2997`), before `gemm_inner` can take the i8 route.
The spec §5.5 recommends running the gate with `REGX=0`, but that changes the baseline by 5.8 ms and
removes the very REGX behavior we must beat. If the gate runs with REGX=1 (shipped), the 5.8 ms stays
in the i8 arm and the spec's saving shrinks by that amount. Fix: either (a) make the i8 route suppress
the producer with the *same* predicate used by `x_quant_pf` (single `dense_i8_on(k)` helper) and prove
it by dispatch count, or (b) keep the transposes and explicitly subtract 5.8 ms from the projected win.
The spec's current §5.4 "skip the xq2_transpose" covers only the `gemm_inner` in-group producer
(`engine.rs:3081-3105`), not the hoisted one.

### R2-B3 — Split-K consequence: k/v are not a free 10.3 ms (extends Pass 1 B2)

`split_k()` (`engine.rs:1700-1707`) gives ks=2 to M=1024/K=2304 k/v and ks=1 to q/gate/o; the
spec's `ks == 1` route (§5.4) therefore excludes k/v. Pass 1 B2 already established that
`gemm_i8_pure` has no grid-z/partial path. Add the consequences:

* Shipping k/v on i8 with ks=1 changes the reduction order vs the shipped `ks=2` + `ksum`.
  `ksum.comp` sums slices in slice order (`part[k*total+i]`); the qkvg record
  (`records/2026-12-02_pf-qkvg-fusion_attempt01.md:20`) measured ks=2 as *not bit-identical* to ks=1
  (relL2 ~1.6e-7, 1-ulp). So k/v need a KL/spec-check, not just a selftest twin.
* If split-K is ever added: `gsplit` layout is `part[z*(n*rows) + tok*rows + row]` — v5 pushes
  `gsplit` as `p.y` with `p.expert_bytes = n*rows` (`engine.rs:3136,3148`; `gemm_mmq_v5.comp:575`),
  then `ksum(total=n*rows, ks)` (`engine.rs:3171-3178`). The i8 shader would need grid z,
  `k0 = z*(K/ks)`, `kb = k0/32` into the plane-major `W8S[kb*M+row]`, `y=gsplit`, `acc=0`,
  and the host `ksum` tail. The dequant is full-K per slot and needs no slice change.
* `gsplit` is `NMAX*2048` f32 = 16 MiB (`engine.rs:2229`); a larger ks or rows needs a new ensure.

### R2-B4 — 11 ms dequant is above this card's measured streaming ceiling

§3/§8 estimate 0.06–0.11 ms/layer → 11–21 ms/pass at 8 chunks. `membw_and_matvec_baseline.md`
measures 507 GB/s dword / 501 GB/s vec4 on this card. One layer re-packs 31 MB source + 26 MB W8 +
1.6 MB scales ≈ 58.6 MB; 192 layer-chunks/pass ⇒ 11.3 GB ⇒ **22.2 ms at 507 GB/s**; the source
reads alone (5.95 GB) are 11.7 ms. The 11 ms low end needs >1 TB/s effective and can only be true if
the W8 writes are fully absorbed by the 128 MB Infinity Cache. Treat **21–22 ms** as the planning
number at chunk 1024 (~6–11 ms at chunk 2048) and require `AUX_PROF` proof before using 11 ms in any
net calculation. This drops scenario A to 0.3 ms of saving at chunk 1024.

### R2-B5 — `U16B` buffer reference is declared 4-byte-aligned but every odd row is 2 mod 4 (BLOCKER, new ABI bug)

Appendix A.1 line 554 declares `layout(buffer_reference, scalar, buffer_reference_align = 4) buffer U16B { uint16_t v[]; }`,
and line 578 reads `U16B(p.wsc + (kb*M + row)*2).v[0]`. `row` alternates parity; the address is 2 mod 4
for odd rows, violating the declared reference alignment (undefined behavior; `spirv-val` will not
necessarily catch it). `common.glsl:30` already provides the correct `buffer_reference_align = 2`
`U16` view. Fix: use that view (or redeclare `U16B` with align=2). Pass 1 M5 checked the *stored value*,
not the *reference alignment* — this is the missing half.

### R2-B6 — `--filter dense_i8` would pass vacuously (BLOCKER, new selftest finding)

`selftest::run` (`selftest.rs:2085`) has a fixed branch list; `if filter.is_empty() || filter == "..."`
for each check (e.g. `gemm_mmq` at 2267). A new filter string with no branch runs zero cases and zero
checks, `fails` stays 0, and the command exits successfully. `name.contains(filter)` at 2119 only
applies to the matvec case list and would also skip every case for `dense_i8`. Pass 1 M6 covered
env-toggle vacuity; this is a distinct, structural vacuity. Mandatory: explicit `dense_i8` branch +
`ensure!(i8_cases > 0)` + `ensure!(i8_dispatches > 0)` counted at the pipe/rec level, mirroring the
existing `ensure!(regx_seen, "gemm_mmq REGX matrix collapsed")` at `selftest.rs:844`.

### R2-B7 — Wave32/wave64 mismatch invalidates the throughput comparison

The spec dispatches `pipe_w32` *when* `supports_w32`, else `pipe` (§5.4), with no `mmq_w32()` guard.
Wave D's baseline is explicitly wave32-only (`regx_on()` requires `mmq_w32()` at `engine.rs:2616-2619`;
`mmq_w32()` is default-on unless `CHERRY_MMQ_W64=1`, line 909). RADV on NAVI21 is wave64 by default at
the subgroup level (`hardware/gfx1030/subgroups.md`); "supports_w32" is not the same contract as
"selected w32". Comparing an i8 arm on the wave64 pipe to a Wave D arm on wave32 is not an A/B of the
kernel. Require `mmq_w32() && g.supports_w32()` for the i8 route, or measure and report a separate
wave64 number with its own replay bit/pipe spec.

### R2-B8 — `packHalf2x16` truncates on gfx1030; K-quant scale oracle and relL2 table are wrong

`hardware/gfx1030/packhalf_rounding.md`: RADV lowers `packHalf2x16` to `v_cvt_pkrtz_f16_f32`, so
§3's `uint16_t(packHalf2x16(vec2(sc,0.0)))` stores `trunc16(sc)`, not RNE. Consequences:
* selftest item 1's "0 scale-bit diffs" vs a CPU twin that rounds to nearest will FAIL; the twin must
  truncate. Pass 1 flagged `round` (GLSL half-away) for the *i8 payload*; this is the *scale*.
* §1.2 relL2 for K-quants was computed with a Python fp16 conversion (RNE by default); the deployed
  scale is up to 1 f16 LSB smaller, so 0.00546/0.00563/0.00557 are optimistic. The Q8_0 row (native
  `d` bits copied) is unaffected and remains the safe gate.

---

## 2. Exact VRAM budget (extends spec §5.6)

* `XQ2_BYTES = 23,003,200 B = 21.94 MiB` and is allocated **unconditionally at boot**
  (`engine.rs:1137-1140, 2235`), independent of `CHERRY_DENSE_Q8_REGX`. The budget doc
  (`hardware/gfx1030/vram_and_desktop_budget.md`, verified 2026-11-24) predates it: its 580–640 MiB
  free becomes **558.06–618.06 MiB after Wave D's XQ2**. The owner's ~558 MiB is the lower bound.
* Ring incl. the three 64-B slacks: `25,952,256+64 + 1,622,016+64 + 7,680+64 = 27,582,144 B =
  26.304 MiB`. Spec §8's 27,581,952 B omits the slack. Post-ring free: **531.76–591.76 MiB**.
* Pool: `npages = (total − non_engine − ours) / page_bytes` (`engine.rs:2455`). The page is
  `KvCfg::page_layout()` (`engine.rs:1553-1562`), not the doc's rounded 4.37 MB: for all-full k8v8
  slots it is `8 × 2 × 256 × 8 × (136+8) = 4,718,592 B (4.5 MiB)`, giving
  `ceil(26.304/4.5) = 6 pages` (1,536 tokens). With the doc's 4.37 MB figure it is **7 pages**
  (1,792 tokens). The spec's `ceil(26.3/4.37) ≈ 6` is a units error; derive Δpages from the boot
  print, do not hard-code 6.
* `mem_info_vram_used <= 15,900 MiB` is still satisfiable (≈15,775–15,836 MiB projected), but the
  "≥768 MiB reserve" rule is already exceeded on HEAD; adding the ring reduces headroom, it does not
  create an OOM because the pool is sized from own allocations. Record both budget lines and Δpages.
* `spec == 2` "no buffers allocated" is already false for XQ2; gating only the new ring on
  `pf_dense_i8()` (Pass 1 B3) would widen that gap. Use one boot-frozen predicate for both new arena
  and descriptor table and prove the two budget lines match HEAD with the toggle off.

## 3. ABI / hardware / deadend audit

* Push 56 B (4×u64 + 6×u32) is consistent with scalar layout and `Push::p` 8-alignment; assert it
  with the same `gpu::push_layout` mechanism used for the 120-B REGX push. `p.scm` is never read by
  Appendix A.1 — either assert `scm==1` on the host or drop the field; a silent 0 is a latent trap.
* Descriptor `u64 src` assembled from two `U32` reads (`A.2:703`) is the right shape: it avoids the
  2026-11-27 gfx1030 deadend where a `u64 buffer_reference` table in a shared header wedged the ring.
  Keep `Desc` local to this shader; never lift it into `common.glsl`.
* Bit 26 is genuinely free (`engine.rs:1034, 2572`); bit 24 = Wave D, bit 25 = Wave E. The arm must
  be set by the *same* `dense_i8_on(k)` predicate as the route (Pass 1 B3/B4/B5) and must include
  `pf_dense_i8_kq()` if that changes the dispatch set. Boot-frozen env toggles make cross-process
  replay impossible, so no extra bit is needed for KQ, but the helper must be single-sourced.
* Occupancy: the spec's shaderstats claim is 108 SGPR / 112 VGPR / 0 spills / LDS 14,336 B;
  14,336 B is an exact 14 KiB allocation, so `hardware/gfx1030/occupancy.md`'s 1 KiB granularity is satisfied; 2 WGs/CU
  is the measured ceiling on this toolchain, not 3–4. Gate on *reported* subgroups/SIMD and the SGPR
  cap (Pass 2 equivalent of Wave D RT2-B2), with `MESA_SHADER_CACHE_DISABLE=1 RADV_DEBUG=shaderstats`.
* Deadends that constrain this work: exact-page allocations without +64 B slack hang
  `vkGetQueryPoolResults` (2026-11-24 — spec has the slack); `dotPacked4x8EXT` in attn_pf cost
  172/240 VGPR and +155 ms at 16k (2026-12-01 — re-check VGPR if the K-quant arm adds registers);
  packed-f16 LDS staging emits zero packed-F16 instructions on ACO (2026-11-28 — do not "optimize"
  the scale plane into f16); 2048-row non-MMQ prefill timed out twice (2026-11-30 — i8 route must
  stay behind `mmq_active()`, which it does); in-process env arm sweeps replay the first arm without
  `AUX_NO_REPLAY=1` (2026-11-27 — spec §7.6 is correct, selftest §6 item 6 is not).
* **Process blocker:** kernel-kb ground rule 0 says every kernel attempt is recorded. `kernel-kb/index.md`
  has no entry for this i8 attempt; §7.8 schedules the record only after the gate. File a draft record
  now (`records/<date>_stage1-dense-i8_attempt01.md`) before any GPU time.

## 4. Selftest non-vacuity — additional checks beyond Pass 1 M6/M7

1. Register `dense_i8` in `selftest::run` and fail on zero cases/dispatches (R2-B6). Keep the v5 twin
   (item 3) as the strongest check, but note it is only meaningful with W8 actually produced by the
   dequant — assert byte equality W8 vs native Q8_0 payload before comparing outputs.
2. Use independent oracles: CPU `gguf_dequant` for source bytes, a separate C/f64 i32-dot+scale model
   for GEMM, and `packHalf2x16` **truncation** for the fp16 scale (R2-B8). Do not call the same `dq8`
   helper in both GPU and CPU; a shared transcription bug makes item 1 vacuous (2026-11-20 sm86
   deadend: "a corrupted shared table makes both agree").
3. Wave32: selftest must run with `CHERRY_MMQ_W64` unset and record `g.supports_w32()`; otherwise the
   twin proves the wrong pipe.
4. `CHERRY_PF_DENSE_I8=0` bit-identity to the pre-change binary needs two fresh processes (LazyLock
   env caching makes a same-process toggle impossible) and a separate baseline build, not §6 item 6's
   "same binary". Keep `AUX_NO_REPLAY=1` in both.
5. REGX state: the isolated twin should use REGX=0 for clarity, but the ABBA must leave REGX at its
   shipped default (1) and count transposes in both arms; otherwise the 5.8 ms is excluded from the
   comparison (R2-B2).

---

## 5. Verdict rationale (one line)

The engineering is sound and the Q8_0-only path is plausibly bit-exact (v5's `MIN_TERM` is false for
fmt 2, and `tile_row(tx,i) = tx*4+i` at `gemm_mmq_v5.comp:401` matches the i8 row mapping), but the
spec's value proposition is measured against the wrong baseline and its ~0–10 ms production win does
not justify a default flip. Gate the experiment; do not gate the milestone on it. Re-base Stage 1 to
"Q8_0-only, ks=1, default 0" and put the remaining dense budget where the prototype itself says the
headroom is (MoE), as §9 recommends.

## 6. Exact checklist (all must be green before any default flip)

**Blocking before GPU time**
1. Rewrite §0/§8/§9 baseline to 295.1 ms Wave D; delete the "-50 to -64 ms" headline or label it
   explicitly "vs stale 333 ms v5". Add the scenario-A table from R2-B1.
2. Define one `dense_i8_on(k)` helper used by `arms_for` (bit 26), allocation, `x_quant_pf` transpose
   gate, and `gemm_inner` route; include spec/emu/mmq/w32/KQ predicates. Prove with a unit test that
   all four call sites agree.
3. Fix `U16B` to `buffer_reference_align = 2` (use `common.glsl`'s `U16`); `spirv-val --scalar-block-layout`
   + a selftest with odd row indices. (R2-B5; Pass 1 m3 handled the value cast.)
4. Restrict the route to `mmq_w32() && g.supports_w32()`, or file a separate wave64 measurement with
   its own bit. (R2-B7)
5. Make the CPU fp16-scale twin truncate; recompute the K-quant relL2 numbers with the truncating scale.
   (R2-B8)
6. File the kernel-kb draft record. (R2-B9 / ground rule 0)

**Blocking before any net-savings claim**
7. Exclude k/v from i8 (Pass 1 B2 option a) and say so in §8; OR implement grid-z + gsplit + ksum and
   pass a KL/spec-check for the changed k/v order. No third option.
8. Leave `CHERRY_DENSE_Q8_REGX` at 1 in ABBA. If transposes remain, subtract 5.8 ms from the win; if
   suppressed, count dispatches in both arms to prove it. (R2-B2)
9. Budgets: print both lines, assert ring = 27,582,144 B, compute Δpages from `page_layout()`, record
   it (expected 6 for full k8v8, 7 for the doc's 4.37 MB page). No eviction. (§2)
10. Dequant: `AUX_PROF` per-layer tag; accept only measured 11–22 ms at chunk 1024 / 6–11 ms at
    chunk 2048. If ~22 ms, scenario A is a wash — report that, do not tune the number. (R2-B4)

**Blocking before merge**
11. Register the `dense_i8` filter and add zero-case/zero-dispatch guards (R2-B6); keep Pass 1 M6/M7
    env and replay-count fixes; verify 0 FAIL with the i8 route actually taken.
12. Gates in spec §7 unchanged and all mandatory: shaderstats (108 SGPR / 112 VGPR / 0 spills /
    14,336 B LDS / reported subgroups ≥ 6), v5 twin to_bits on fmt 2, KL at 4k+32k,
    `spec-check --widths 0,1,2,3,4,7` with spec=2 bit-identical to a pre-change build, decode trace
    identical, paired fresh-process ABBA at both chunk sizes with `AUX_NO_REPLAY=1`.
13. Default stays 0 in this commit. Promotion is a separate commit and requires a **measured**
    ≥15 ms saving over Wave D 295.1 ms at 8192 tokens/chunk 1024 with REGX=1, no `o` regression,
    and Δpages ≤ 7. Otherwise delete shaders and wiring (kernel-kb kill criteria), no dead code.
