# Red-Team Pass 2 — `spec_pf_qkvg_fusion.md`

Scope: hardware/RADV/gfx1030 occupancy and ABI, replay/state, kernel-kb dead-end conflicts, and selftest non-vacuity.
Target: `bespoke-infer/cores/cherry-inkling2-vulkan`, gfx1030 (RX 6900 XT, RADV NAVI21).
Pass 1 (`rt1_pf_qkvg_fusion.md`) is treated as prior art and is **not repeated** except where it is incomplete or wrong; its
open items are listed as carry-over. No git writes were made.

## 0. Facts verified for this pass (not assumptions)

- `vulkaninfo` on the actual device: `deviceName AMD Radeon RX 6900 XT (RADV NAVI21)`,
  `maxPushConstantsSize = 256`, `maxComputeSharedMemorySize = 65536`, `maxComputeWorkGroupInvocations = 1024`.
  So the spec's 236 B payload fits, but only 20 B of push headroom remains.
- `gpu.rs:433/475` hardcodes `push_bytes = 256`; `gpu.rs:238` enables `scalar_block_layout`; `gpu.rs:236` enables
  `buffer_device_address`; `Rec::dispatch` (`gpu.rs:897`) asserts `push.len() <= 256` and zero-pads to 256.
- Parsed the shipped GGUF directly (`/mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf`, v3, 744 tensors,
  63 KV): the spec's per-layer format table and `[2304, 3072]/[2304, 1024]` shapes are correct; full layers are 5/11/17/23;
  visit multiplicity is layers 0–5 once, 6–17 three times, 18–23 once (48 visits/chunk, 8 full + 40 SWA).
- Actual format-class visit counts: **30 one-class, 14 two-class, 4 three-class** (the spec's 30/14/4 is correct).
- `gsplit` is `NMAX * 2048` f32 = 16,777,216 B (`engine.rs:1983`). For k/v (`rows=1024`, `ks=2`, `n=NMAX=2048`) one
  tensor's partials are exactly 16,777,216 B (`gemm_inner`'s `ensure` at `engine.rs:2743`).
- `engine.rs:750–752` is the **gemm_mmq v6** comment, not v5. The 128-VGPR figure cited by the spec for dense v5 is the
  **MoE v5 RM=4/RN=8/RAW=1/TK=32** record (`kernel-kb/records/2026-11-30_mmq-v5-moe-tn128_attempt01.md`), while
  `engine.rs:911` records the v5 RM=8 tile at **160 VGPRs**. Dense v5 (RM=4/RN=8/RAW=0/TK=64/BUF=2) has no cited
  shaderstats measurement.
- `arms_for`'s prefill bits (`ARM_DENSE_TK32/RN4/Q5K`, `engine.rs:5436–5438`) do **not** test `self.prof`. The spec's
  claim that the fused arm is "off in profiling mode, matching the other prefill arms" is false.

### 0.1 ABI and replay checks (verified against the source)

- **236 B vs 256 B:** the device's `maxPushConstantsSize` is 256; the §4.1 field order (14 u64 = 112 B + 31 u32 = 124 B)
  is exactly 236 B under `Push`'s `align(8)`/`align(4)`; `cmd_push_constants` zero-pads to 256. 20 B remain. This is
  correct **only** with `layout(push_constant, scalar)` and `scalar_block_layout` enabled (`gpu.rs:238`); under std430 the
  u64 array alignment would shift `tick/part/tabs/mtiles/...` (x[3] ends at 88, next u64 would pad to 96) and the ABI
  breaks. Add a `spirv-val --scalar-block-layout` build gate.
- **BDA alignment:** all u64 fields begin at 0/32/64/88/96/104 (8-aligned); the BDA buffers are `Plan`-aligned 256 B
  (`gpu.rs:116,591`), the xq region stride is 2,880 B (4-aligned), `part` offsets are `n_rec*M*4` (4-aligned), and
  `common.glsl` declares `buffer_reference_align = 4` for U32/F32 and 8 for U64v. No unaligned u64 load is introduced.
- **Spec-constant ABI:** v5 has ids 0–11 (SOA=11); the fused shader declares 0–10. `Gpu::pipe` maps `constant_id = i`
  for `i in 0..spec.len()` (`gpu.rs:437`), so pass exactly 11 values; do not add an SOA entry for a constant the module
  does not declare. `FMT` is **used** (P2-B2), `KS` is dead (per-role ks must come from push), `WSKIP` must be `wskip()`,
  `KO` must match the reference, `XQ=1`, `RM=4`; the pipeline cache keys on `(name, spec)` and wave32/64 caches are
  separate, so classes cannot alias.
- **Replay state:** `arms` is field 5 of the replay key (`engine.rs:5505–5507`); bit 22 is free (19–21 unused). All
  fused push values (`w/y/x/part/tick`, `n_rec`, `mtiles`, `M`, `row_bytes`, `ks`) are recording-time state; the only
  per-visit value is `tick_n(p.tick)`. This matches the 2026-12-01 QSA dead end ("per-visit values must ride the tick
  block"), but the `nb` bucket contract still applies (P2-M4). `spec=2` must produce a CB key without bit 22; verify with
  `CHERRY_CB_TRACE`. Any in-process arm A/B needs `AUX_NO_REPLAY=1` or `AUX_PROF=1` (the 2026-11-27 dead end); two-process
  bitwise runs are needed for the toggle comparison. `xq_fuse` is not in the key (pre-existing); the CB remains
  self-consistent because its dispatches are frozen, but do not add another live pointer source.

### 0.2 Dead-end cross-check (`kernel-kb/deadends.md`)

| Dead end | Spec status |
|---|---|
| 2026-11-30 runtime `fmt` branch inside `group_dot` | **Violated in wording** by §4.4's "fmt from `p.fmt[rid]`"; P2-B2. The primary arm is compliant only if it uses the `FMT` spec constant exclusively. |
| 2026-12-01 CB replay freezes pushes and grid; per-visit values must ride the tick block | **Compliant**: all fused pointers/`n_rec`/grid are recording-time; only `tick_n` is per-visit. The `nb` bucket caveat (P2-M4) remains. |
| 2026-11-27 in-process arm sweep without `AUX_NO_REPLAY` | **Compliant if** the A/B uses `AUX_NO_REPLAY=1` or `AUX_PROF=1`; §8.7 says so. But §7's "arm off in prof" would defeat the `AUX_PROF` path; P2-M7. |
| 2026-11-27 never read u64 BDA tables from shader headers | **Compliant**: 14 u64 fields live in push constants; `dq.glsl`'s `U64v` is a buffer-reference type, not a header table. |
| 2026-11-24 +64 B slack for exact-4096-multiple weights | **Compliant**: `model.rs:351–356` adds +64 to every tensor; the selftest allocates `wbytes+64`. Q8_0 q is the exact 0x72C000 case; verify in the new path. |
| 2026-12-01 `CHERRY_DENSE_TK32` (+3.8 ms) / `RN4` (+28.9 ms) | **Compliant** (keeps auto defaults), but the class key must be `(fmt, TK)` and the selftest must cover (64,8) and (32,4); P2-M8. |
| 2026-11-28 attn_pf split changes accumulation order / bit identity | **At risk**: the fused arm preserves per-role `ks` and ksum order, but only after P2-B1's per-role partials. Otherwise k/v partials are mixed. |
| 2026-12-01 `o` + residual copy grouped into `o`'s Rec group | **At risk in host integration**: the spec's nested `group_begin_t("L1071")` changes the existing group; P2-M5. |
| 2026-11-30 chunk-2048 non-MMQ 10 s ring timeouts | **Not applicable** to MMQ v5; the fused dispatch is one MMQ v5 grid per visit (~2.5 ms wall), not a longer 2048-row non-MMQ pass. Still keep the no-TDR gate. |
| 2026-11-25/26 decode-only dead ends | Not applicable (the arm is prefill/multi-row only; see P2-M6 for the `multi` boundary). |

## 1. Pass 1 carry-over (still present in the spec text; fixes as in `rt1`)

| ID | Status | Note |
|---|---|---|
| B1 epilogue `tok` vs `g_off+tok` | **Open BLOCKER** | The spec still writes `ybase + (tok*M+m)*4`; v5 uses `yr = g_off+tok` (`gemm_mmq_v5.comp:623–636`). |
| B2 band `base` not advanced for inactive roles | **Open BLOCKER** | The spec's loop still `continue`s before `base += span`. |
| B3 fused-ksum k/v partial collision | **Superseded by P2-B1** | Pass 1 only saw the optional fused ksum; the primary GEMM collides first. |
| B4 Appendix B LDS/specialization contradiction | **Open; downgraded to P2-M11** | Fixed worst-case arrays (§4.2) can resolve it, but Appendix B must say so explicitly. |
| M1 Q5_K predicate | **Open MAJOR** | `mmq_fmt` excludes 4; the arm must require `mmq_q5k()` for fmt-4 roles. |
| M2 `WSKIP` hardcoded 1 | **Open MAJOR** | Must be `wskip()` (`engine.rs:615`). |
| M3 inactive-role invariants | **Open MAJOR** | `n_roles=4`, `fmt=0`, `mtiles=0`, `ks=1`; shader early-returns on `fmt[rid]==0`. |
| M4 `ks` asserts | **Open MAJOR** | `ks>=1`, `K%ks==0`, `K/ks>=128`; `mtiles*ks` fits. |
| M5 SWA shared-region equality | **Open MAJOR** | Add host assert; see also P2-M10 for the full-visit inequality guard. |
| M6 `n_rec` replay bucketing | **Open MAJOR** | `n_rec` must be raw `self.n`, not the padded `nb`; see P2-M4. |
| M7 `K` host-derived | **Open MAJOR** | Push `t.k()` and assert all four roles agree; do not hardcode 2304. |
| M8 ksum ownership/barrier placement | **Open MAJOR** | Still contradictory with the §5.3 nested group; see P2-M5. |
| m1–m8 | Open MINOR/MAJOR | m7 (236 B push) is confirmed OK; m8 (KO) still applies. |

Pass 1's closing statement that "all other aspects are internally consistent" is **wrong**: the primary k/v split-K
aliasing and the occupancy/saving model below are not.

## 2. New BLOCKERS

### P2-B1 — The primary fused GEMM aliases k and v split-K partials on 44/48 visits/chunk

The spec's ybase formula (§4.4) is:

```
ybase = (ks > 1) ? p.part + slice * n_rec * M[rid] * 4 : p.y[rid]
```

There is **one** `p.part` base. k and v both have `ks=2`, `M=1024`, and the same `n_rec`, so their partial slices map to
identical addresses. This is not limited to the optional fused ksum (Pass 1 B3): the **GEMM epilogue writes them
concurrently before any ksum runs**.

Actual layer formats (verified from the GGUF) mean k and v share a format — and therefore a class dispatch — on:

- layers 0–17 (k=v=Q8_0; 42 visits/chunk), plus
- layer 21 (k=v=Q6_K; 1 visit) and layer 23 (k=v=Q6_K; 1 visit).

That is **44 of 48 visits per chunk**. Only SWA layers 18, 19, 20, 22 have `fmt(k) != fmt(v)` and escape the collision.
In those 44 visits the shader races k's and v's partials into the same `part + slice*n_rec*M*4` bytes; the two ksums then
sum a mixture of k/v partials (or the last writer's data). This is silent numerical corruption, not a crash.

**Exact fix (no push layout change):** treat `p.part` as the base of a per-role partial arena and compute a role offset
in the same uniform decode loop that computes `base`:

```glsl
uint base = 0u, poff = 0u, rid = 0u, tile = 0u, slice = 0u;
for (uint r = 0u; r < 4u; ++r) {
    uint span = (p.active[r] != 0u) ? p.mtiles[r] * p.ks[r] : 0u;
    if (span != 0u && bid < base + span) { rid = r; tile = (bid-base)/p.ks[r]; slice = (bid-base)%p.ks[r]; break; }
    base += span;
    poff += (p.active[r] != 0u && p.ks[r] > 1u) ? p.ks[r] * p.n_rec * p.M[r] * 4u : 0u;
}
uint64_t part_r = p.part + uint64_t(poff);
```

Host obligations:
- `gsplit` must be sized for the **sum** over split roles, not one tensor: default k+v = 2 × 16 MiB = **32 MiB**
  (currently 16 MiB). `gemm_qkvg` must `ensure!(sum <= gsplit.bytes)`; if a custom `CHERRY_SPLITK_*` splits q/gate too,
  size the sum (up to 4 roles) or fall back to the unfused four dispatches.
- The two ksums must use the **same** per-role `poff` (`part` = `gsplit.addr + poff`) and the same `total = n_rec*M`;
  the optional fused ksum's `part[2]` must hold these two bases, not the same base twice.
- The selftest must allocate exactly this 32 MiB production layout (see P2-B3).

Alternative (loses the win on 44/48 visits): never put two `ks>1` roles in one dispatch. That reduces the arm to
q+gate+fused-k or q+gate+fused-v, i.e. barely above the four-dispatch baseline; do not choose it unless the owner
accepts the projected saving dropping below the 15 ms gate.

### P2-B2 — "`fmt` from `p.fmt[rid]`" reintroduces the 2026-11-30 runtime-format dead end

§4.4 says: "the body is `gemm_mmq_v5.comp:549-639` verbatim with `fmt` from `p.fmt[rid]` (primary arm: specialization
constant, same value for every active role...)". That is two different designs in one sentence. If any implementation
reads `p.fmt[rid]` in `stage32`/`dots`, it recreates exactly the dead end:
`2026-11-30 | gfx1030 | runtime fmt branch inside group_dot | ~60 % of outputs 1 ulp different; hoist around the whole
loop or make fmt a specialization constant`.

**Exact fix:** `p.fmt[4]` is **not** a format selector. Rename it `p.active[4]` (1 = active role, 0 = inactive) and use the
compile-time `FMT` spec constant only. The host must group roles into a dispatch only when
`fmt[r] == FMT` and `tk[r] == TK` (see P2-M8) and assert it; `active[r]` is the only thing the shader tests. Add a
negative control (§P2-B3) that forces a role whose tensor fmt differs from the pipeline `FMT` into the class; assert the
host refuses to form the class (or, if forced, that the body still uses the compile-time `FMT`, proving `active[r]` is not
a format selector).

This also fixes the spec's contradictory "id 0 FMT (unused in the primary arm...)": `FMT` is **used** — it selects
`HALF_SCALE`, `MIN_TERM`, `stage32` and the dot body. It is one of the primary arm's essential spec constants.

### P2-B3 — The selftest as written can pass while the production path is broken

The assertion set is good in principle (`f32::to_bits` against shipped v5, CPU sanity, guard bands, wave twins), but three
specification gaps make it vacuous for the exact bug that matters most:

1. **Grouping fidelity.** §8.4 says "dispatch `gemm_mmq_qkvg` for each format class of the layer"; it never says "put all
   active roles of the class in the **same** dispatch, exactly as `gemm_qkvg` does in production." If the test dispatches
   one role at a time (the natural way to debug), k/v never share a dispatch, the P2-B1 aliasing vanishes, and the test
   passes. Require the test to call the **same host builder** as production (or a shared `qkvg_push(...)` + `qkvg_grid(...)`
   helper) so roles cannot be silently separated.
2. **Buffer fidelity.** The test must allocate `gsplit` at the production size and layout (32 MiB for k+v), with guard
   bands at the ends of **each role's** 16 MiB window. A generous test buffer masks the production OOB; a single 16 MiB
   buffer with k/v aliased must make the test fail.
3. **Guard placement.** "4 KiB before/after every output and gsplit slice" only detects OOB at region ends. For the k/v
   aliasing (valid writes inside the same region) the test needs a **negative control** that deliberately aliases
   `part_k` and `part_v` and asserts the checker reports `FAIL` with >0 bit-diffs. Add that control; otherwise the harness
   cannot distinguish "correct per-role windows" from "both roles writing the same window and the ksum reading garbage
   that happens to match nothing".

Also add a **production-shape dispatch count** assertion: for layer 3 (all Q8_0), the fused path must record **one**
GEMM dispatch (not four). If it records four, the test is exercising the fallback, not the arm.

## 3. New MAJOR issues

### P2-M1 — Occupancy is asserted, not measured; the cited VGPR number is for a different pipeline

The spec's "128 VGPRs / 0 spills (engine.rs:750–752)" is the **gemm_mmq v6** comment. The only v5 128-VGPR record is
**MoE** RM=4/RN=8/**RAW=1/TK=32/BUF=1** (`kernel-kb/records/2026-11-30_mmq-v5-moe-tn128_attempt01.md`); `engine.rs:911`
records v5 RM=8 at **160 VGPRs**. Dense v5 (RM=4, RN=8, TK=64, RAW=0, BUF=2) is the actual baseline and has no cited
measurement. Occupancy flips at **exactly 128**: 128 × 256 threads = 32,768 VGPRs per WG → 2 WG/CU; 129 → 1 WG/CU. A
1-WG/CU fused pipeline would lose far more than the fusion can save.

**Exact fix:** before any saving claim, run `RADV_DEBUG=shaderstats` (or `shaders`) on:
- the **shipped dense v5** q/gate/k/v pipelines at (TK=64, RN=8) and (TK=32, RN=4), and
- the fused pipeline for each of fmt 2/3/4/5 at the same tiles.
Record VGPR, SGPR, LDS, scratch/spills, and 2-WG/CU feasibility. If the fused class exceeds 128 VGPR, **drop the arm for
that class/visit and use the four unfused v5 dispatches** — do not "split that class into separate dispatches" as §6.1
suggests: splitting the grid does not change the pipeline's register count; every workgroup still uses the same
>128-VGPR pipeline. The only real alternatives are a smaller tile (RN=4) or no fusion.

Also budget SGPRs: gfx1030 occupancy is limited by VGPR **and** SGPR (the attn_pf record shows SGPR 108 at wave32). The
spec budgets only VGPRs. The role decode adds uniform pointers (`wbase`, `ybase`, `part_r`, `M`, `ks`, `row_bytes`,
`mtiles`), which should be SGPRs, but ACO must prove it; measure.

### P2-M2 — LDS margin is much smaller than the spec claims; the "move role decode to LDS" fallback is unsafe

The fixed worst-case array sum (Wi 8192 + Ws 2048 + Wm 1024 + Xi 16384 + Xs 2048 + Xsum 2048) is **31,744 B**, but v5
also declares five 1-element tables (`WT`, `SM`, `FP4_LO`, `FP4_HI`, `IQ4NL`, 20 B) and `RW`/`RMIS` (8 B) when RAW=0:
**31,772 B** if kept. The repo's own IQ3 RAW128 projection used a **256-B LDS granule**
(`kernel-kb/records/2026-12-01_iq3-raw128-planB_attempt01.md`: 21,184 B → 21,248 B at a 256-B granule): 31,772 → 32,000 B;
two WGs = 64,000 B, leaving **1,536 B**. At a 512-B granule it is 32,256/64,512/1,024 B; at 1 KiB it is
32,768/65,536/**zero**. The exact granule must be confirmed on this driver; the point is that the spec's 2,048 B
"63,488 < 65,536" margin is not the allocation.

Consequences:
- The spec's `2 × 31,744 = 63,488` is not the allocation; the gate "31,744 B LDS" would fail (or pass only because the
  number is not the allocation).
- "Move the role-decode scalars to LDS" as a VGPR fallback is **dangerous**: it consumes the remaining ~1 KiB and can
  drop the shader to 1 WG/CU. Prefer SGPRs or fall back to unfused.
- The gate must be the **measured allocated LDS and 2 WG/CU** (32,000 B at the repo's 256-B granule if the 1-element
  v5 tables are kept; 31,744 B if they are removed; 32,256 B at 512 B), not the spec's exact 31,744 literal. RN=4/TN=64
  is ~21,532 B and is the safe fallback if the fixed worst-case arrays ever grow.

### P2-M3 — Arm predicate is incomplete and inconsistent with the dispatch gate

§3's `pf_qkvg_arm(k)` tests only `pf_arm && pf_qkvg_fuse() && mmq_active() && mmq_v5() && mmq_xq() && !skip("proj")`.
Missing/wrong:
- `!k.emu` (`x_quant_pf` returns `[0;3]` under `AUX_EMU`; the bit is still set and the CB key churns),
- `mmq_q5k() || no fmt-4 role` (Pass 1 M1; `mmq_fmt` excludes 4),
- `!self.prof` if §7's "profiling mode arm off" is intended — but see P2-M7, which says the A/B needs the arm **on** in
  prof or must use `AUX_NO_REPLAY=1`; pick one,
- per-role `mmq_on(fmt)`/Q5K support and `soa.is_none()` at the **dispatch** gate; the arm bit is K-only and cannot see
  the layer's tensors. `arms_for` is a method on the engine and could inspect `self.card.w.layers` (it already does for
  the router), but the spec defines the shared predicate as the K-only `pf_qkvg_arm(k)`, so it cannot. Either accept that
  the arm bit is conservative (set even when the visit falls back) and state that the per-layer fallback is
  deterministic, or make `pf_qkvg_arm` an engine method that scans all layers.
- `k.pf()` includes `multi`, not just `n >= gemm_min` (`engine.rs:2335`); see P2-M6.
- `xqr != [0;3]` is not sufficient for full visits; see P2-M10.

### P2-M4 — `n_rec` must be raw `self.n`, and the replay-bucket contract must be stated

The spec's §4.1 says `n_rec` is the "recorded/grid batch (`self.n`, padded bucket)". `gemm_inner` pushes raw `self.n` as
`expert_bytes` (`p.expert_bytes = self.n * t.rows()`, `engine.rs:2811`), and `ksum` uses `total = self.n * t.rows()`.
`nb` is only the replay key bucket (`segment_cb`, `n.next_power_of_two()`). If the fused push uses `nb` for partial
strides while the grid uses `ceil(self.n/TN)`, ksum/GEMM disagree. Push **raw `self.n`** and document that replay
correctness relies on the existing bucket contract: within one `nb` bucket, a replay with smaller actual `n` is guarded by
`tick_n`; a replay with larger actual `n` has no grid rows (pre-existing v5 behavior; the spec must not claim more). If the
owner wants tail safety for larger `n`, the key must include the raw `n` or the grid must be sized to `nb`.

### P2-M5 — Host integration: the §5.3 snippet nests `group_begin_t("L1071")` inside the existing group

Actual code (`engine.rs:3931–3943`) already opens the group and calls q/rel/gate/sink/k/v (plus kdyn/vdyn on full
layers) inside it, then `rec.group_end(g)`. The spec's replacement snippet opens a **second** `group_begin_t("L1071")`
inside the existing group and calls `group_end` there. That ends `grouped` early, forces barriers around rel/sink/kdyn/
vdyn, and can leave the outer `group_end` ending an already-ended group. Barriers do not change values, but the L1071
hoist (the reason x_quant is hoisted) is lost for the remaining projections and the flight plan changes.

**Exact fix:** keep the existing single `group_begin_t`/`group_end`; inside it, replace only the q/gate/k/v `proj` calls
with the fused dispatch(es). Record the ksums inside the group with the existing `rec.barrier` pattern (as
`gemm_inner:2815–2823` does), or move both ksums after the single `group_end` with one explicit barrier; do not do both
and do not nest groups. Also remove "Both are outside L1071" from §3 — the current ksums are recorded inside the group.

### P2-M6 — `spec == 2` is safe, but `spec == 1` and multi-row decode are not covered by the parity gate

`pf_arm = k.pf() && k.spec != 2` includes **spec=1 (draft capture)** and any batch where `multi` is true (`pf()` =
`n >= gemm_min() || multi`; `multi` is `spec != 2 && any adjacent same-sequence row && !AUX_NO_MULTI_PF`,
`engine.rs:6003`). The spec's "decode untouched" and "forward 4096 bitwise" gates do not exercise spec=1 or multi-row
small-batch decode. A bit-diff in draft logits changes speculative acceptance; a fused path on a multi-row decode batch
changes the user-facing step even though it uses prefill kernels.

**Exact fix:** either exclude `k.spec != 0` (or `spec != 0 && spec != 1` per owner choice) and multi-row decode from the
arm, or add gates: spec=1 draft capture bitwise, and a multi-row small-batch (`n=2..8`, adjacent same-sequence rows)
bitwise forward. Do not call the decode path untouched without one of these.

### P2-M7 — Profiling/measurement plan contradicts the arm predicate, and the labels disappear

- §7 says "profiling mode → arm off, matching `arms_for`'s other prefill arms." False: the other prefill bits are on in
  prof, and §8.7's A/B **requires** `AUX_PROF=1` or `AUX_NO_REPLAY=1`. If you add `!self.prof` to the predicate, the
  `AUX_PROF=1` A/B measures the unfused path. Choose: arm on in prof (AUX_PROF bypasses replay) or off in prof and use
  `AUX_NO_REPLAY=1` for the A/B.
- `AUX_PROF` labels are `q`, `gate`, `k`, `v` today; the fused dispatch is tagged `qkvg`, so the four labels **disappear**
  and cannot be compared one-for-one with 256.9 ms. Compare the total GEMM-group time (or sum the four baseline labels
  vs the fused `qkvg` label) in paired ABBA runs; do not claim a per-label median comparison.

### P2-M8 — Class key must be `(fmt, TK)`, not `fmt`, and per-role `ks`/`tk` divisibility must be checked

`gemm_inner` chooses `tk` per tensor (`engine.rs:2764–2772`): `t.k() % 64 == 0 && (t.k()/ks) % 64 == 0 ? 64 : 32`, with
`CHERRY_DENSE_TK32` forcing 32 only when divisible. In this bundle all four roles give TK=64, but the spec claims
bundle-genericity. A single fused dispatch has one `TK` spec constant. If one role needs TK=32 and another TK=64, the
grouping is invalid. Likewise `ks` is per role; the band formula supports mixed ks, but the dispatch's class key must not
merge roles with different TK.

**Exact fix:** key classes by `(FMT, TK)` and require the same `TK`; compute `ks[r] = split_k(M[r], K)` per role; assert
`K % ks[r] == 0`, `K/ks[r] >= 128`, `ks[r] >= 1`, and `K` equal across all four roles. If a class cannot be formed,
fall back to the unfused four dispatches for that visit. Document that `CHERRY_DENSE_TK32`/`RN4` change the class key;
replay bits 12/13 already distinguish the CBs.

### P2-M9 — Selftest CPU oracle is misdescribed and the test can exhaust VRAM

- "CPU oracle: `gemm2` dequant reference, rel L2 ≤1e-2 (same gate as `gemm_mmq_check`)" is wrong on both counts:
  `gemm2` is a **GPU** kernel, and `gemm_mmq_check`'s 1e-2 gate is v5-vs-gemm2 **GPU-vs-GPU**; the CPU dequant oracle in
  the file is the mmv path's `gguf_dequant` + f64 dot with `maxrel < 1e-5` (`selftest.rs:1660–1705`). As written, the fused
  test could have two GPU paths agree on the same bug.
  **Fix:** implement a real CPU spot check: `gguf_dequant::dequant` each weight row, dequantize the **Q8_1 x bytes**
  (`d*q` per 32-block from `x_quant.comp`'s 40 B layout), f64 dot, `maxrel < 1e-5` on a row subset; or explicitly label
  the gemm2 comparison as GPU-vs-GPU and keep the CPU check separate.
- VRAM: per layer at n=2048 the test allocates ~16 MB weights + 56 MB x + 18 MB xq + 32 MB gsplit + 2×67 MB outputs ≈
  257 MB. Ten layers without reuse ≈ 2.6 GB, while the shipped model leaves ~0.6 GB free. The test must allocate the
  maximum shapes once and reuse them (or reset the arena per layer); otherwise `--filter qkvg` OOMs on the target card.

### P2-M10 — `xidx` routing needs a full-visit pointer guard, not only a "not all zero" check

`x_quant_pf` returns `[base;3]` whenever region 1 is zero, regardless of `full` (the `_full` argument is unused,
`engine.rs:2667`). On a full visit the fused `xidx={0,1,2,0}` must read three distinct regions; if a future rmsnorm/xq
change makes region 1 zero on a full visit, `x_quant_pf` expands to `[base;3]` and k/v silently read q's x. The
`xqr != [0;3]` gate does not catch it.

**Exact fix:** in the host, for `full`, require `xqr[1] != xqr[0] && xqr[2] != xqr[0]` (and ideally `xqr[1] != xqr[2]`);
for `!full`, require pointer equality. Fall back to the unfused path (which re-quantizes per GEMM) if violated. Add the
same assertions to the selftest.

### P2-M11 — Appendix B: fixed worst-case arrays resolve B4, but "verbatim" is not implementable

If Appendix B is pursued, the shared arrays must be declared at the **fixed worst case** (as §4.2), because one pipeline
cannot carry four different `FMT`-sized shared arrays. The macro body must parameterize not only `FMT` but `HALF_SCALE`,
`MIN_TERM`, `BUF`, `K4`, `NK`, and all `Ws/Wm/Xsum` indices; the v5 file's file-scope `const bool` values are not
per-instantiation. The four bodies share one pipeline's register allocation (the union), so the VGPR risk is the max of
the four, not "possibly higher". And the stretch cannot reuse bit 22 if it is a runtime toggle in the same binary:
a CB recorded with the primary variant would replay with the stretch dispatch set under the same key. Give it bit 23 (or
make it a separate boot-static binary and say so).

### P2-M12 — Saving model overstates the win; the "perfect-packing limit" ignores k/v's half-K work

The spec's "2 of 18 rounds → 11.1 % → 28.5 ms" treats every workgroup as equal work. k/v workgroups run
`Kspan=1152` vs q/gate `2304`; they are roughly half-duration. From the measured per-role times (q 90.7, gate 92.9, k 36.9,
v 36.4), the per-WG durations are ≈18.1/18.6/9.2/9.1 ms; the total WG-ms is ≈37,584 and the **perfectly packed** makespan
is `37,584/160 ≈ 234.9 ms`, i.e. a **~22 ms (8.6 %) ceiling**, not 28.5 ms. The spec's 18 WG-round baseline and 16 fused
rounds are not equal-work rounds. Weighted by the actual class mix and class tails, the honest projection is **~16–22 ms**
(6–9 %), plus 0.5–2.4 ms of dispatch savings; the spec's "20–27 ms" upper half and the "220–232 ms (-25..-37)" stretch are
optimistic. Also: the four q/gate/k/v labels are recorded inside one `L1071` group without barriers, so their sum may not
be the group wall time; the projection assumes serialization. Use paired ABBA total-group measurements, not label sums.
Keep the ≥15 ms promotion gate (it is now tight but plausible); do not claim 28.5 ms as a "perfect-packing limit."

## 4. New MINOR issues

- **LDS arithmetic:** use 31,772 B (fixed arrays + v5's 1-element tables) and 21,532 B for RN=4/TN=64; the spec's
  31,744/21,504 omit v5's unconditional 1-element shared arrays (WT/SM/FP4_LO/FP4_HI/IQ4NL, RW/RMIS).
- **Push ABI:** 236 B is confirmed correct and fits 256 B with 20 B free. If P2-B1 uses per-role offsets computed in the
  shader, no new field is needed; if a `part_off[4]` is added, 252 B fits. Do not add both a per-role u64 table and other
  fields. `tabs` is unused by fmt 2/3/4/5 and can be repurposed; `n_groups`/`acc` are dead in the primary arm.
- **Spec constant ABI:** pass exactly 11 values (ids 0–10); v5's SOA id 11 is absent and a 12th entry is at best ignored.
  `KS=1` is dead in the fused shader (per-role `ks` comes from push); leaving a `KS` spec constant that the body reads
  would be a trap. `WSKIP` must be `wskip()`; `KO` must be the same env value as the reference; `XQ=1`.
- **`Gpu::open`** never queries `maxPushConstantsSize`; add an `ensure!(max >= 256)` (pre-existing, but the new 236 B
  design is the first to rely on it). Also add a `spirv-val --scalar-block-layout` build gate for the new shader.
- **Selftest layer 11** (the fourth full layer) is missing; add it if the test set is meant to cover all full layers.
  Also test the host **fallback** (unsupported fmt / SoA) and assert the four unfused dispatches are recorded, and assert
  bit 22 is clear in a spec=2 CB via `CHERRY_CB_TRACE`.
- **KO/WSKIP cases:** run the selftest with KO=0 and WSKIP from `wskip()`; do not assert on KO=1 garbage.
- **Citations:** `kernel-kb/hardware/gfx1030/` does not contain a file stating 64 KiB LDS or 65,536 VGPR (80 CU is in
  `membw_and_matvec_baseline.md`; wave behavior is in `subgroups.md`); add the measured `vulkaninfo`/shaderstats facts to
  the KB, or cite the vendor/driver source. `engine.rs:750–752` is the v6 comment, not a v5 measurement.
- **`manifest.md`** is omitted from the KB obligations (the README requires it at the end of an expedition).
- **`xq_fuse_on` is not cached** and is not in the replay key (pre-existing ROI #12 hazard); the fused arm's x pointers
  depend on the region layout, so the CB should remain self-consistent. No new action, but do not add another
  env-dependent pointer source without keying it.

## 5. Selftest non-vacuity verdict (what it catches, what it does not)

Catches, **if** P2-B3 is fixed (production grouping + production buffer layout + all roles in one dispatch):
- wrong FMT body/class assignment (bitwise vs v5 on 10 real layers covering 2/3/4/5 and multi-role classes);
- wrong `w`/`y` role mapping (bitwise + guard bands; add y-swap control);
- wrong split-K (`ks=2` real k/v cases, mixed q/gate ks=1 + k/v ks=2 in one dispatch; add `AUX_NO_SPLITK` ks=1 twin);
- wrong X-region routing on full layers with distinct x0/x1/x2 (bitwise + xidx-swap control);
- wrong epilogue token index (bitwise; Pass 1 B1);
- wave32/wave64 divergence (twin compare).

Does **not** catch as written:
- k/v partial aliasing if roles are dispatched separately or the test gsplit is larger than production (P2-B3);
- a runtime `p.fmt` format branch if the test never mixes formats in one dispatch (P2-B2 control needed);
- host fallback bugs (unsupported fmt/SoA), spec=2 bit wiring, spec=1/multi-row decode (P2-M3/M6/M9);
- a common-mode v5 bug (the CPU oracle must be real; P2-M9);
- OOM/arena-lifetime problems (P2-M9).

## 6. Required spec edits before implementation (ordered)

1. P2-B1: per-role `poff`/`part_r`, 32 MiB gsplit, sum-`ensure`, ksum per role, selftest production buffer; drop
   "no new scratch allocation / no extra VRAM."
2. P2-B2: `active[4]`, `FMT` only, class key `(fmt, tk)`, assert; add the active-mask/fmt negative control.
3. P2-B3: production grouping + buffer layout, per-role guard bands, alias negative control, dispatch-count assertion.
4. Pass-1 B1/B2 (epilogue `g_off+tok`, unconditional `base` advance) and M1–M8.
5. P2-M1/M2: measure dense v5 and fused shaderstats; gate ≤128 VGPR/0 spills/2 WG/CU with the measured LDS allocation (the spec’s 31,744 literal is not the allocation); remove the
   "split the class" VGPR fallback and the LDS fallback.
6. P2-M3/M4/M5: predicate completeness, raw `n_rec`, single group + ksum placement.
7. P2-M6/M7/M8: spec=1/multi-row gates, prof/A-B decision, `(fmt,TK)` class key.
8. P2-M9/M10: real CPU oracle, memory reuse, full-visit x pointer guard.
9. P2-M11/M12: Appendix B fixed arrays + separate bit; corrected saving model and acceptance.
10. MINOR: LDS numbers, push space, spec constants, boot check, layer 11, citations, manifest.

## 7. Verdict

**CONDITIONAL-GO.** The fusion is mechanically viable and the measured baseline leaves a plausible **~16–22 ms (6–9 %)**
win, but the spec **cannot be implemented as written**:

- P2-B1 (k/v split-K partial aliasing on 44/48 visits) is a silent-corruption blocker that also invalidates the
  "no extra VRAM" claim;
- P2-B2 reintroduces the 2026-11-30 runtime-format dead end in the §4.4 wording;
- P2-B3 lets the selftest pass while the production grouping is broken;
- Pass 1 B1/B2 (epilogue row index, band base advance) remain open;
- the occupancy and saving claims are unmeasured/overstated (P2-M1/M2/M12).

Fix P2-B1/B2/B3 + Pass 1 B1/B2 and the MAJOR measurement/predicate items, then re-review. If the owner requires the
current text to be implementable as-is, the verdict is **NO-GO**.

## 8. Verification performed for this report

- Read: spec, Pass 1, `gemm_mmq_v5.comp` (push, staging, dot, main, epilogue), `ksum.comp`, `x_quant.comp`,
  `gpu.rs` (device features, push layout, pipeline/spec, dispatch), `engine.rs` (`split_k`, `x_quant_pf`, `gemm_inner`,
  projection fan-out, `arms_for`, replay key, prefill bits), `model.rs` (fmt/Tensor/plan slack), `selftest.rs`
  (`gemm_mmq_check` and CPU oracle), `kernel-kb/deadends.md`, `kernel-kb/hardware/gfx1030/*`, the v5 MoE TN128 record.
- Ran `DISPLAY= vulkaninfo` on the actual RX 6900 XT: `maxPushConstantsSize=256`, `maxComputeSharedMemorySize=65536`,
  `maxComputeWorkGroupInvocations=1024`.
- Parsed the shipped GGUF header (744 tensors, 63 KV): per-layer Q/K/V/gate formats and `[2304,3072]/[2304,1024]` dims;
  computed per-visit format-class counts (30/14/4) and the k/v same-format visit count (44/48).
- No GPU kernel was built or run for the non-existent fused shader; all occupancy/saving numbers above are derived from
  the shipped measurements and the cited source, and are marked as such.
