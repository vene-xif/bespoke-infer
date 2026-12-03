# Spec Red-Team Pass 2 — Hardware/RADV gfx1030, ABI/Replay/State, Deadends, Test Vacuity

Spec audited: `scratch/spec_pf_moe_dequant_valu.md`.
Pass-1 report: `scratch/rt1_pf_moe_dequant_valu.md` (FP4_HI deletion, ue4m3 LUT, aux1 hoist,
down TK=64 verified; IQ4_NL byte-LUT shift bug caught).
Repo: cherry-inkling2-vulkan @ `aeb8409` + local working-tree edits; binary built 2026-12-02 00:52.
No repo file was changed.

This pass adds **on-card measurements** (RX 6900 XT / gfx1030, `RADV_DEBUG=shaderstats`) and a
GGUF tensor census of the actual bundle. The two together invalidate the spec's baseline and its
priority order, and put the fmt-11 TK=64 tile exactly on the 2-WG LDS boundary.

## TL;DR verdict

**CONDITIONAL-GO.** The math of every surviving GO item is sound and the four `BLOCKER`-class
correctness items from Pass 1 are still the only bit-exactness blockers. But the spec must be
re-based before implementation:

1. Down is **K=1152, D=2304** (not K=D=2304), and **20/24 down tensors are NVFP4 fmt 11**
   (blocks 0–19), only 4/24 are IQ4_NL fmt 10 (coda blocks 20–23). By executed visits,
   **44/48 down visits are fmt 11 (91.7%)**. The spec optimizes the 8% path and discounts the
   92% path. Its `3–6 % of down` / `10–20 ms` numbers are derived from the wrong mix.
2. fmt-11 TK=64 LDS is **31,744 B only as a dead-array-free declared sum**. RADV reports/allocates
   in **1 KiB granules on gfx10.3** (GFX10.3 allocation granule = 256 dwords; encoding granule
   512 B). The measured TK=32 tile prints 17,408 B for a 16,896 B declared sum. TK=64 therefore
   prints **31,744 or 32,768 B** depending on whether ACO drops 28 B of dead arrays — i.e.
   **0 B to 1 KiB** of 2-WG headroom, not the claimed 1,024 B. Still 2 WG/CU, but with no room
   for any additional shared array.
3. The baseline fmt-11 TK=32 tile is **128 VGPR exactly** (measured). Any TK=64 register growth
   is a 1-WG/CU cliff (the `down_persist` +422 ms failure mode, deadends line 92). The spec's
   TK=64 revert rule is LDS-only; VGPR must be the primary gate.
4. Candidate 12 (IQ4_NL byte LUT) is dead twice over: it cannot be bit-exact (Pass 1 B1) and it is
   formally dominated by candidate 11 (same 4 LDS reads, fewer ANDs). Delete it, do not redesign.
5. The existing test suite has **no TK=64 MoE-down case at all** and **no bit-exact oracle for the
   v5 fmt-11 path**. The spec's "0 bit-diffs" gates are vacuous for exactly the code they change.
   One gate command is also a broken shell pipeline (`--filter a|b|c`).
6. Measured issue-throughput bounds: ue4m3 LUT ≈ 4 ms, TK64 barrier halving ≈ 1–5 ms (exact value
   only from ABBA), IQ4_NL pre-mask ≈ 0.5 ms. Realistic combined win **3–7 ms (1–2.2%)**, not
   10–20 ms. No static method yields "exact" ms; ISA has no stall cycles.

---

## 0. New measured evidence

### 0.1 Bundle census (GGUF header, `/mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf`)

```
hp: n_layer=24, n_exp=128, top_k=8, ff=1152, D=2304, core 6..18, passes=3
gate_up: [2304, 2304, 128]  types 16(IQ2_XXS) / 17(IQ2_XS) / 18(IQ3_XXS) / 22(IQ2_S)
down:    [1152, 2304, 128]  type 40 (NVFP4, fmt 11) on blk.0..19
                            type 20 (IQ4_NL, fmt 10) on blk.20..23
```

GGUF dims are `[in, out]`: down K = 1152 (= ff), D = 2304. The spec's "Down K=2304, D=2304"
is wrong on K and right on D; its `D=2304` row-tile count (18) is right.

Executed down visits for the 4,096-token bench: 48 block executions (6 prelude + 12 core × 3
passes + 6 coda) × 2 chunks of 2048 = **96 visits**, matching the record's "gemm_gu_situ_q8 …
all 96 visits". fmt-11 visits = 6 + 36 + 2 = 44; fmt-10 visits = 4. **91.7 % / 8.3 %.**

### 0.2 shaderstats (measured, this card, current binary)

Command (one filter per run; `--filter` is a substring, not a regex/pipeline):

```
DISPLAY="" WAYLAND_DISPLAY="" MESA_SHADER_CACHE_DISABLE=1 RADV_DEBUG=shaderstats \
  target/release/cherry-inkling2-vulkan \
  --model /mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf \
  selftest --device 03:00.0 --filter gemm_mmq
```

| Pipeline (measured) | SGPR | VGPR | Spill | LDS | Scratch |
|---|---:|---:|---:|---:|---:|
| `gemm_mmq_v5` **fmt 10** MoE RM=8 RN=4 TK=32 RAW=0 | 108 | **128** | 0 | **14,336** | 0 |
| `gemm_mmq_v5` **fmt 11** MoE RM=8 RN=4 TK=32 RAW=0 | 108 | **128** | 0 | **17,408** | 0 |
| `gemm_mmq_v5` fmt 2 dense RM=4 RN=4 TK=64 | 108 | 80 | 0 | 18,432 | 0 |
| `gemm_mmq_v5` fmt 2 dense RM=4 RN=4 TK=32 | 108 | 80 | 0 | 9,216 | 0 |
| `gemm_mmq_v5` fmt 3 dense RM=4 RN=8 TK=64 | 108 | 128 | 0 | 30,720 | 0 |
| `gemm_mmq_v5` fmt 3 dense RM=4 RN=8 TK=32 | 108 | 128 | 0 | 15,360 | 0 |
| `gemm_mmq` fmt 9 MoE RAW=1 RN=4 (v4) | 108 | 128 | 0 | 29,696 | 0 |
| `gemm_mmq` fmt 7 MoE RAW=1 RN=4 (v4) | 108 | 200 | 0 | 25,600 | 0 |

Facts:

- **Every printed LDS value is a multiple of 1,024.** RADV prints the allocation-granule size,
  not the raw declaration sum. The spec's table values (13,888 / 16,896 / 27,712 / 31,744) are
  declaration sums and are 512–1,024 B below what the driver uses.
- Dense TK=64 twins keep the **same VGPR** as TK=32 (80 vs 80, 128 vs 128, 0 spills). Direct
  evidence that the NK=2 unroll in `dots()` is register-neutral; the fmt-11 MoE TK=64 tile is
  still unmeasured and must be.
- The v4 fmt-9 RAW=1 tile is **29,696 B**, not the spec's 28,672 B; the spec's table is
  pre-2026-12-01 (before the 1 KiB `SM` sign-mask LUT). The 28,672 gate remains valid only for
  fmt 6/7/8.

### 0.3 LDS allocation granularity on gfx10.3

- LLVM PR #219495 / `AMDGPUBaseInfo`: `getLdsGranularityAllocDw()` returns **256 dwords =
  1,024 B** for GFX10.3 with 64 KiB addressable LDS, while `getLdsGranularityEncodingDw()`
  stays 512 B (COMPUTE_PGM_RSRC2 encoding). Mesa/ROCclr/PAL use the allocation granule for
  occupancy.
- Consequence: `alloc = ceil(declared / 1024) * 1024`; `2 WG/CU ⇔ 2*alloc ≤ 65,536 ⇔ alloc ≤
  32,768`. A tile whose declared size is 31,772 B allocates **32,768 B**, exactly the 2-WG cap.

---

## 1. BLOCKER — baseline and priority are inverted

The spec's ledger:

> Down K=2304, D=2304 … fmt 10/11 down … IQ4_NL byte LUT … plausible 3–6 % of the 313.55 ms down.

Actual:

| | spec | measured |
|---|---|---|
| down K | 2304 | **1152** |
| down D | 2304 | 2304 |
| down formats | "fmt 10/11" | **20/24 tensors fmt 11, 4/24 fmt 10** |
| executed visits | not stated | 96 (44 fmt 11, 4 fmt 10) |
| TK32 loop iterations | 72 | **36** |
| barriers/WG | "72→36" | **38→20** (2 prologue + 1/iter) |

Consequences:

- The ue4m3 + FP4_HI lever (fmt 11) is on **91.7 %** of the down path, not "0 benefit for fmt 10"
  footnote. It is the primary dequant lever.
- The IQ4_NL lever (candidates 11/12) is on **8.3 %** of the down path (4 coda blocks executed
  once). Even a perfect 128-VALU removal there is ≈ 4 ms (1.3 %), not 9–19 ms.
- Any per-WG arithmetic based on K=2304 has 2× the real barrier and loop-control counts; any
  arithmetic based on 24 down dispatches has 4× too few WGs (96 visits, 4,608 WGs each at
  2048-token chunks = 442,368 WGs).

**Fix:** restate the baseline as K=1152, D=2304, ff=1152, 96 visits, 38→20 barriers, and move
ue4m3/FP4_HI to first priority and IQ4_NL to second.

---

## 2. BLOCKER — fmt-11 TK=64 occupancy sits on the 2-WG boundary

### 2.1 LDS

Declared fmt-11 TK=64, RM=8, RN=4, RAW=0, BUF=2:

```
Wi  2*16*128*4 = 16,384
Ws  2*4 *128*4 =  4,096   (HALF_SCALE, NK=2)
Xi  2*16* 64*4 =  8,192
Xs  2*2 * 64*4 =  1,024
FP4_LO         =  1,024
FP4_HI         =  1,024
dead 1-elem arrays (Wm, Xsum, WT, SM, IQ4NL, RW, RMIS) = 28
                         total = 31,772  (31,744 without the dead 28 B)
```

Measured TK=32 fmt 11 declares 16,896 + 28 = 16,924 and prints **17,408** (1 KiB granule).
Therefore TK=64 prints **31,744 B if ACO drops the 28 B of dead arrays, else 32,768 B**.
Both are ≤ 32,768, so 2 WG/CU is legal; but the spec's "1 KiB headroom" exists only in the
31,744 case. In the 32,768 case the tile consumes the entire 64 KiB LDS with 2 WGs:
**any additional shared byte that crosses a 1 KiB boundary drops occupancy to 1 WG/CU.**

The coupling in recipe B is therefore load-bearing: `-FP4_HI[256] + UE4M3[256]` is net 0.
Adding UE4M3 without deleting FP4_HI gives a declared 32,796 → **33 KiB = 1 WG/CU**.

### 2.2 VGPR

Measured fmt-11 TK=32 is **128 VGPR, 0 spills** — exactly at the 2-WG threshold. Dense TK=64
twins keep the same VGPR, so TK=64 is *expected* neutral, but the RM=8 tile has no headroom.
At 129 VGPR the allocation rounds up (8-register wave32 granule) and 16 waves no longer fit:
1 WG/CU, the same regime as `down_persist` (240–248 VGPR, `gemm_down` 509.38 ms vs 313 ms,
deadends line 92). The spec's TK=64 revert rule mentions only LDS; **VGPR ≤128 / 0 spills is
the primary gate.**

### 2.3 Required gate before any default flip

`shaderstats` on the *specialized* fmt-11 TK=64 variant (and fmt-10 TK=64):

- fmt 11: LDS ≤ 32,768 B (record the exact 31,744 vs 32,768), VGPR ≤ 128, Scratch = 0.
- fmt 10: LDS ≤ 29,696 B (TK=64 + byte LUT would be 28,704 declared → 29 KiB), VGPR ≤ 128.
- If fmt 11 prints 32,768: keep it only if the driver still reports 2 WGs; do not add any
  further shared array in the same wave.
- If VGPR > 128 or spills: revert TK=64, keep the LDS-neutral LUTs.

---

## 3. MAJOR — candidate 12 (IQ4_NL 256-entry byte LUT) is dead, not "blocked"

Pass 1 B1 proved the one-read decode is not bit-exact. The structural reason is permanent:

- A byte-indexed table can return that byte's **two** nibble values (16 bits). `wp[k4]` is a
  32-bit word built from **four** input bytes. One read cannot produce it.
- The correct form is four table reads + repack. The current decode already does four LDS reads
  from the 16-entry table; candidate 11 (pre-masked `uint` codebook) removes the four `& 255u`
  with **zero** extra LDS and zero bank-conflict change. Candidate 12 is strictly dominated.
- A 1 KiB table doubles the random-LDS footprint (8 bank rows vs 16 banks) while doing the same
  four reads per `k4`; deadends line 22 (256-entry LDS sign LUT, gfx803) is the warning that
  random LDS tables can lose to arithmetic. Candidate 11 has no such risk.

**Fix:** delete candidate 12 and its recipe A; keep candidate 11 as the only IQ4_NL lever.
Expected value on the actual path (4/48 of down): ≈ **0.5 ms**, not 3–6 %.

---

## 4. MAJOR — test vacuity: the gates do not exercise the changed path

### 4.1 `selftest --filter gemm_mmq`

- MoE cases are **TK=32 only** (`(9,true,1,4,32,0)`, `(9,true,0,4,32,0)`, `(9,true,0,4,32,4)`,
  `(11,true,0,4,32,8)`, `(9,true,1,8,32,0)`). The source comment says "MoE keeps TK=32".
- The fmt-11 case uses `blk.0.ffn_down_exps.weight` (K=1152, correct), but has **no TK=64 twin**
  and no bit-equality gate — only relL2 vs gemm2 (1e-2).
- The "0 TK64/RN8 bit-diffs" label applies to the **dense** control, not MoE.

### 4.2 `selftest --filter iq2_iq4nl_dot4`

- fmt-10 spec is hard-coded `[10,1,16,4,32,1,1,0,0,1,8,0]`; no TK=64 arm. 14/14 is the
  pre-change count and will change.
- It has a bit oracle for fmt 6/7/8/10 only; **fmt 11 is absent**.

### 4.3 `selftest --filter gu_fuse_q8`

- Down spec is hard-coded TK=32.
- For `fmt_dn == 11` it dispatches **`gemm_mmq` (v4)**, not the shipped v5 tile. So it would not
  catch a wrong `FP4_LO`/`UE4M3` entry or a TK=64 regression in `gemm_mmq_v5`.
- It covers `fmt_gu ∈ {9, 8}` only (correct for this bundle; no fmt-11 gate_up exists).

### 4.4 The fmt-11 v5 path has no bit-exact oracle anywhere

`iq2_iq4nl_dot4` excludes fmt 11; `gemm_mmq` compares fmt-11 v5 only at relL2 ≤ 1e-2; `gu_fuse_q8`
uses v4 for fmt 11. A swapped UE4M3 entry or a `FP4_HI` mis-index would pass all three. The
LUT is bit-exact by construction (same `ue4m3()` on the same byte), but the gate must prove it,
not assume it.

### 4.5 Operational vacuity

Verification gate 2 as written is a shell pipeline, not three runs:

```
$BIN selftest --filter gemm_mmq|iq2_iq4nl_dot4|gu_fuse_q8 ...
```

`--filter` is a substring match and the unquoted `|` is a shell pipe. Run three separate
commands (or `--filter` empty). Verification gate 3's "0 bit-diffs vs the pre-change binary"
also cannot cover TK=64 because neither test instantiates it.

---

## 5. MAJOR — ABI, replay and spec≠2

### 5.1 ABI (safe)

- TK is `constant_id 4`; the push-constant block is unchanged (12-word spec for v5 down).
  `mmq_pipe(name, spec)` keys pipelines by the spec array, so TK=32/64 pipelines coexist.
- `moe_dn_rows` / `moe_route` row tiles depend on `RM*TX` (128), not TK. Grid and indirect args
  unchanged. No ABI change.

### 5.2 Replay bit (gap)

- Bits 17/18 are set from `pf_arm = k.pf() && k.spec != 2`. fmt-10 down under `ARM_MMQ_IQ4NL`
  is therefore spec=2-safe. But **fmt-11 down is selected by `mmq_on(11)` with no arm bit**, so
  TK=64 changes its pipeline with no key change.
- In-process CB replay stores the pipeline object, so no mis-execution within a process; and the
  dcache is process-local. But the repo's convention (bits 12/13 for dense TK/RN) is that a tile
  change rides a prefill bit. Bit 11 is documented free ("freed by the reverted IQ3 RAW128").
  **Add `ARM_MOE_DN_TK64 = 1 << 11` for `pf_arm`, or document why the fmt-11 v5 tile needs none.**
  Do not fold it into bit 18: that bit is fmt-10-only and would leave 91.7 % of the path unkeyed.

### 5.3 spec ≠ 2

- `gemm_moe` runs for `prefill = (k.pf() || n>=2 && pf_fam("moe")) && !emu`. With the debug env
  `AUX_PF_FAM=moe`, a spec=2 batch can reach it. fmt-10 stays on gemm2 (no bit 18), but fmt-11
  TK=64 would apply and change verify numerics. Gate TK=64 on `k.spec != 2` (or on `pf_arm`),
  not just on `t.k() % 64 == 0`.
- The selftest plan's `spec-check --widths 0,1,3,7` is a decode/verify parity check; it does not
  exercise the 4,096-token prefill down GEMM. The real prefill gate is the paired 4,096-token
  KL/top-1/NLL run.

### 5.4 K-tail

K=1152 ⇒ 1152 % 64 = 0, safe. But the engine gate must be `t.k() % TK == 0 && kspan % TK == 0`;
Pass 1 M2's `k0 + TK < end` guard reads a full tile past a partial tail when `kspan` is not a
multiple (not reachable here, KS=1; fix before any split-K bundle).

---

## 6. "Exact ms" from 72→36 barriers + ue4m3 LUT

No static analysis can give exact ms: the ISA has no stall cycles and shaderstats is a compiler
estimate. What can be given is the issue-count bound, using measured counts.

Per full 4,096-token bench:

```
down visits           96
WGs per visit         4,608 = 18 row tiles (D/128) * 256 items (2048 tokens / 64)
total WGs             442,368
lane-steps/WG         256 threads * 36 K-steps (K=1152/TK32)
total lane-steps      4.08e9
VALU throughput       80 CU * 2 SIMD * 32 lanes * 2 GHz = 1.024e13 lane-ops/s
```

[INFERENCE: this is an issue-count bound, not a measurement. It assumes 1 VALU issue per lane
per cycle at 2 GHz and no dual-issue; the kernel's dot mix (256 dot4 vs 556 VALU per
thread/TK32) and the 313.55 ms wall imply ≈32 % dot utilization, which is consistent with an
issue-bound kernel, but no hardware performance counters were collected. The barrier column is
a cycle-cost sweep, not a measured cost.]

| Lever | Count | Saving/step | Upper bound (issue-bound) |
|---|---|---|---|
| ue4m3 LUT | 44/48 visits (91.7 %) | ~9 VALU + 1 `v_exp2_f32` + branch | **≈ 3.3 ms VALU + 0.7 ms exp2 ≈ 4 ms** |
| TK=64 barrier halving | all 96 visits | 18 fewer barriers/WG (38→20) | 99.5k events/CU → **1.0 / 2.5 / 5.0 ms at 20 / 50 / 100 cycles** |
| IQ4_NL pre-mask (cand. 11) | 4/48 visits (8.3 %) | 16 ANDs (4 per k4 × 4) | **≈ 0.5 ms** |
| candidate 12, if it existed | 4/48 visits | 128 VALU | ≈ 4.3 ms — and it cannot be bit-exact |
| FP4_HI deletion | init only | 256 stores/WG once | 0 ms hot loop |

The kernel is issue-heavy, not dot-bound: per thread/TK32 the measured ISA mix is 556 VALU
against 256 dot4, and the dot roofline implies ≈32 % dot utilization at 313.55 ms. VALU savings
therefore translate roughly proportionally, but 2-WG overlap and load latency absorb part of
them. **Realistic combined win: 3–7 ms (1–2.2 %), not 10–20 ms.** The only measured anchor in
the KB is deadends line 89: forcing dense TK=32 costs **+3.8 ms over 4,096 tokens**, i.e. the
whole dense GEMM's barrier/tile lever is single-digit ms — consistent with 1–5 ms for MoE down.

Corrections to the spec's arithmetic:

- "Barriers 72→36" is 2× the real counts: K=1152 gives 36 iterations, 38 barriers; TK=64 gives
  20. The number removed per WG is **18**, not 36.
- "ue4m3 = 0 benefit for fmt 10" is true, but fmt 10 is 8.3 % of the path; the fmt-11 benefit is
  the main lever, not a footnote.
- "IQ4_NL byte LUT = 3–6 % of down" is impossible on 8.3 % of the visits; even the unattainable
  128-VALU version is ≈4.3 ms (1.4 %).

---

## 7. Deadends conflicts

| deadends.md | Conflict | Action |
|---|---|---|
| **line 92** persistent MoE, 240–248 VGPR → 1 WG/CU → +422 ms | TK=64 starts at 128 VGPR (measured); any growth collapses to this regime | VGPR ≤128 / 0 spills is a hard pre-flip gate; revert TK=64 (not the LUTs) on failure |
| **line 89** dense TK=32 costs +3.8 ms/4096 tok | The only measured TK-halving magnitude; no basis for 10–20 ms from barriers | Use as the sanity anchor; adopt TK=64 only on a measured gemm_down ABBA |
| **line 22** 256-entry LDS sign LUT lost on random reads (gfx803) | Candidate 12's 1 KiB table has the same random-read pattern | Delete candidate 12; candidate 11 keeps the 16-entry table |
| **line 15** GLSL const tables spill to per-thread scratch | All LUTs must be GPU-init from `p.tabs` / `ue4m3()` | Spec complies (ue4m3 init on GPU; IQ4NL from `T_IQ4NL`); assert Scratch=0 |
| **line 36** down tx=64 wrote past the LDS slice → NaN | Down tile changes have silently corrupted rows before | Gate logits, not only timing, in the same sweep |
| **line 88** 128-K RAW records lose (+48 ms, relL2 1.493) | Bigger K tiles are not automatically better; commit/record machinery can dominate | TK=64 is RAW=0 only; keep the 256-K record structure untouched |
| **line 52** in-process arm sweeps replay the first arm | Any env sweep without AUX_NO_REPLAY measures one arm | ABBA uses `AUX_PROF=1` **and** `AUX_NO_REPLAY=1`, fresh process per arm |
| **line 47** spec=2 must stay on ungrouped per-row experts | fmt-11 TK=64 is not arm-gated and can leak into `AUX_PF_FAM=moe` spec=2 | Gate TK=64 on `k.spec != 2` / `pf_arm` |
| **KB record 2026-12-01** "LDS >16,384 (IQ4NL v5) → do not apply" | The shipped TK=32 tile is 14,336; TK=64 is 28–29 KiB, so the old gate would reject the change | Restate the gate per tile: TK=32 ≤16,384; TK=64 ≤32,768 (fmt 11) / ≤29,696 (fmt 10) |

---

## 8. Non-vacuous selftest plan

1. **fmt-11 v5 byte oracle (new).** Extend `iq2_iq4nl_dot4` to fmt 11 (or add `nvfp4_dot4`):
   decode `ffn_down_exps.weight` (K=1152) with gemm2/dq.glsl as oracle; require relL2 ≤1e-2,
   0 nonfinite, and **0 `to_bits` diffs between the pre-change and post-change v5 pipelines on
   identical inputs**. This is the only gate that can catch a wrong UE4M3/FP4_LO entry.
2. **TK twin in `iq2_iq4nl_dot4` (fmt 10).** Dispatch the same weights/xq with TK=32 and TK=64;
   require **0 bit diffs**. K=1152 covers the 64-divisible tail.
3. **TK twin in `gemm_mmq_check` (fmt 11).** Add `(11, true, 0, 4, 64, 8)` next to the TK=32
   case; require 0 bit diffs vs TK=32 plus relL2 vs gemm2. The harness's current `v5_control`
   only stores the dense control; add a per-case twin.
4. **`gu_fuse_q8` down twin.** Replace the single `spec_dn` with {TK32, TK64} and require
   `dn_t64` bits == `dn_ref` bits. Also add a **v5** fmt-11 down arm (RM=8) — the current v4 arm
   does not test the shipped tile.
5. **shaderstats gate (manual, recorded in the KB).** fmt-11 TK=64: LDS ≤32,768, VGPR ≤128,
   Scratch=0, 0 spills; fmt-10 TK=64: LDS ≤29,696. Record whether fmt-11 prints 31,744 or 32,768.
6. **Static gates.** `glslc -O --target-env=vulkan1.3 -Iengine/shaders` + `spirv-val
   --target-env vulkan1.3 --scalar-block-layout` for fmt 10/11 TK32/TK64; `cargo build --release`
   and `cargo test --release -p bespoke-cherry-inkling2`.
7. **Bit gates.** Three separate commands (no `|`): `--filter gemm_mmq`, `--filter
   iq2_iq4nl_dot4`, `--filter gu_fuse_q8`; gate on exit/0 FAIL, not on a frozen count.
   Also canonical-vs-SoA and wave32-vs-wave64 0 diffs.
8. **End-to-end prefill.** Paired 4,096-token KL/top-1/NLL A/B on the mainline GGUF
   (`pf_bench_gate.sh ab/kl`), plus `spec-check --widths 0,1,3,7` with a prompt long enough to
   prefill; spec-check alone is not a prefill gate.
9. **ABBA.** Fresh process per arm, `AUX_PROF=1 AUX_NO_REPLAY=1`, control = TK=32/LUT-off;
   per-kernel `gemm_down` ms, ≥2 % outside noise for the combined wave; record each lever
   separately in `kernel-kb/` (ground rule 0). Do not adopt TK=64 on a sub-2 % result.

---

## 9. Verified OK (carry forward from Pass 1)

- **FP4_HI == FP4_LO** identity at init; deletion is safe with
  `fp4_packed4 = FP4_LO[b0] | (FP4_LO[b1] << 16)`.
- **ue4m3 GPU-init** (`UE4M3[t] = ue4m3(t)`) is bit-identical to the inline path for all 256
  bytes, including subnormals, 0, and 0x7F; the init is uniform (all 256 lanes) and the first
  barrier publishes it before `stage()`.
- **IQ2_XXS aux1 hoist** is bit-exact; hoist above both `h`/`l2` loops per Pass 1 M3.
- **TK=64 math order**: `dots()` still flushes q=0 then q=1; no accumulation reorder. K=1152
  is 64-divisible; RAW=0 so no raw-record rewrite.
- **ABI**: no push-constant change; TK is a pipeline specialization constant.
- **Row-tile/grid contract**: `moe_dn_rows` stays 128; `moe_route`'s dn tiles stay 18.
- **fmt-10/11 TK=64 `stage32`**: both formats read per-32-block fields (`kb*18`, `(kb>>1)*36`)
  and never assume a 64-value block; two `stage32` calls are correct.

---

## 10. Verdict: CONDITIONAL-GO

Proceed only with this checklist. Any failure is a stop, not a "measure later".

1. **Re-base the spec**: K=1152, D=2304, ff=1152; 44/48 fmt-11 and 4/48 fmt-10 visits;
   38→20 barriers; 442,368 WGs. Delete the "3–6 % of down" and "10–20 ms" claims until the
   ABBA lands.
2. **Priority order**: (a) ue4m3 LUT **with** FP4_HI deletion (coupled, net 0 LDS), (b) TK=64
   behind a strict toggle, (c) IQ4_NL pre-mask (candidate 11) only, (d) delete candidate 12.
3. **LDS budget**: treat fmt-11 TK=64 as **32 KiB** until measured; the 1 KiB granule means
   31,744 is the best case and 32,768 the likely case. Add no shared array to that variant.
   If the measured value is 32,768, require the driver to still report 2 WGs/CU.
4. **VGPR gate**: fmt-11 TK=64 must measure ≤128 VGPR, 0 spills, Scratch=0. If not, revert
   TK=64 and keep the LUTs.
5. **Correctness gates**: fmt-11 v5 byte oracle, TK=32/64 bit twins for fmt 10 and 11,
   `gu_fuse_q8` v5 TK twin; three separate `--filter` runs; 4,096-token prefill KL.
6. **State gates**: gate TK=64 on `k.spec != 2` / `pf_arm`; add replay bit 11 (or document the
   process-local CB argument); require `kspan % TK == 0` (Pass 1 M2).
7. **Measurement**: ABBA `AUX_PROF=1 AUX_NO_REPLAY=1`, fresh processes, per-kernel `gemm_down`;
   adopt only on ≥2 % outside noise; log each lever to `kernel-kb/`.
8. **Expected budget** (issue-bound upper bounds): ue4m3 ≈4 ms, TK=64 barriers ≈1–5 ms,
   IQ4_NL pre-mask ≈0.5 ms; combined **3–7 ms (1–2.2 %)**. A 2 % gate is at the edge of the
   estimate; if the combined wave misses it, keep the LDS-neutral LUTs and drop TK=64.
