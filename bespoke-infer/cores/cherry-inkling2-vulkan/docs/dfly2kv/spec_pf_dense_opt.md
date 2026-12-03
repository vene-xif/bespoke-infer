# Spec — why q/gate/k/v lose to o, and the zero-KL dense wins (CHERRY / gfx1030)

Read-only audit 2026-12-02; no repo file edited, no GPU run, no service touched. Line numbers are
against the **current worktree** (concurrent uncommitted edits in `engine.rs` / `gemm2.comp` /
`ctrl.comp` exist; re-anchor by symbol if they move).
Core `bespoke-infer/cores/cherry-inkling2-vulkan`, model `Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf`
(24 blocks, D=2304), 4096 tok, `--chunk 2048` → **96 dispatches per projection** (48 layer-passes/chunk × 2 chunks).
Owner numbers are ground truth: q 82 / gate 80 / o 71 / k 31 / v 30 ms = 294 ms.

Labels: **[M]** = code/GGUF/measurement, **[I]** = arithmetic projection, **[G]** = gate before adoption.

---

## 0. Verdict

1. **Formats differ exactly as the prior audit stated** (verified by parsing the shipped GGUF header, 744 tensors):
   q = Q8_0 12 / Q6_K 6 / Q5_K 3 / Q4_K 3; gate = Q8_0 18 / Q6_K 1 / Q5_K 5; o = Q8_0 19 / Q6_K 5;
   k = Q8_0 18 / Q6_K 3 / Q5_K 3; v = Q8_0 20 / Q6_K 4. [M]
2. **All five run one shader/tile**: `gemm_mmq_v5.comp`, `RM=4` (TM=64) × `RN=8` (TN=128), `TK=64`
   (`K % 64 == 0` and `ks` slice `% 64 == 0` for every one of the five), wave32. Spec word
   `[fmt,0,16,8,64,ks,WSKIP,0,0,1,RM=4,SOA=0,REGX]` (`engine.rs:3069-3076`). [M]
3. **REGX=1 only for fmt 2** (`engine.rs:3020-3021`, `gemm_mmq_v5.comp:36-38`). q/gate/o/k/v Q8_0 layers
   use register-X; every K-quant layer falls back to the LDS-X path. [M]
4. **The gap is occupancy, not the dot pipe**: K-quant dense carries **28.7–30.7 KiB LDS → 2 WGs/CU**;
   REGX Q8_0 carries **9.25 KiB → LDS no longer limits (VGPR does; 3–4 WGs/CU)**. q/gate/k/v are
   K-quant-heavy (12/6/6/4 of 24 layers); o is 19/24 REGX and already runs at 39.2 TF/s ≈ 96 % of rocBLAS. [M]+[I]
5. **Top zero-KL win: extend REGX to the dense K-quant formats** (−20…−30 ms, median −26), then fuse the
   XQ2 producer into `x_quant` (−2.5…−3.5 ms), then trim REGX VGPR 144→128 if shaderstats confirms
   (−8…−15 ms). k/v's extra split-K cost is real but not removable bit-exactly — leave it.

---

## 1. What each projection actually dispatches

Per dispatch: FLOPs = 2·M·2048·K. [M] from `model.rs:83-99` dims + GGUF header.

| op | M×K | layers Q8/Q6/Q5/Q4 | `ks` | grid (gx=row tiles, gy=tok tiles, z) | WGs | K-steps (`K/ks/64`) | ms/dispatch | TF/s |
|---|---|---:|---:|---|---:|---:|---:|---:|
| q | 3072×2304 | 12/6/3/3 | 1 | 48 × 16 × 1 | 768 | 36 | 0.854 | 33.9 |
| gate | 3072×2304 | 18/1/5/0 | 1 | 48 × 16 × 1 | 768 | 36 | 0.833 | 34.8 |
| o | 2304×3072 | 19/0/0/5 (Q6) | 1 | 36 × 16 × 1 | 576 | 48 | 0.740 | **39.2** |
| k | 1024×2304 | 18/3/3/0 | **2** | 16 × 16 × 2 | 512 | 18 | 0.323 | 29.9 |
| v | 1024×2304 | 20/4/0/0 | **2** | 16 × 16 × 2 | 512 | 18 | 0.312 | 30.9 |

- `ks`: `split_k()` (`engine.rs:1616-1629`): rows=1024, `rows·ks·2 ≤ 2048` → ks=2; q/gate/o ks=1.
  k/v therefore run a second dispatch (`ksum`, `engine.rs:3166-3177`) and write/read `gsplit`
  (2 × 2048·M·4 B) inside the same label.
- `TK`: q/gate 2304/64=36, o 3072/64=48, k/v 1152/64=18 after the split. All multiples of 64. [M]
- Q5_K is on the v5 dot4 arm (not gemm2): `mmq_q5k()` default true (`engine.rs:729-731`, `q5k` at 3017). [M]

---

## 2. Why q/gate/k/v lose per FLOP (evidence chain)

### 2.1 The dense LDS budget is format-dependent — the decisive numbers

From `gemm_mmq_v5.comp:24-48` (RM=4, RN=8, TK=64, TX=16, TY=16, BUF=2, XB=BUF, NK=2, K4=16):

| layer class | LDS terms | LDS total | WGs/CU (64 KiB) |
|---|---|---:|---:|
| **Q8_0 + REGX=1** | Wi 8,192 + Ws 1,024 + 9 degenerate arrays ×4 B (Xi/Xs/Xsum/Wm/WT/SM/FP4_LO/UE4M3/IQ4NL) = 36 | **9,252 B** | 7 → **VGPR-limited 3–4** |
| **Q6_K + REGX=0** | Wi 8,192 + Ws 2,048 (`HALF_SCALE`) + Xi 16,384 + Xs 2,048 + 28 B dummies | **28,700 B** | **2** |
| **Q4_K/Q5_K + REGX=0** | Wi 8,192 + Ws 1,024 + Wm 1,024 + Xi 16,384 + Xs 2,048 + Xsum 2,048 + 28 B dummies | **30,748 B** | **2** |

`Xi[XB][K4][TN]` (2×16×128 ints) and `Xs[XB][NK·TN]` are the two X staging planes; REGX makes them
degenerate to one element and `stage_x_q` returns early (`gemm_mmq_v5.comp:46-47,169`). [M]
64 KiB LDS/CU and the `align16` VGPR→waves rule are in `spec_pf_dense_q8_regx.md:43-65` and LOG:2256.

**Consequence:** every K-quant layer runs at half to two-thirds the resident-WG count of a REGX Q8 layer. With
`ceil(WGs/slots)` waves and the same per-WG work, that is a **1.25× per-layer penalty** at the q/gate
shape (768 WGs: 5 waves at 2 WGs/CU vs 4 at 3 WGs/CU) and 1.33× at the o shape (4 vs 3). [I]

### 2.2 The five measurements fit a two-occupancy-class wave model

`time = Σ_layers ceil(WGs/slots(fmt)) × Ksteps × u`, slots = 240 (Q8 REGX, 3 WGs/CU), 160 (K-quant):

| op | model units | measured ms | model ms (u=0.0211) |
|---|---:|---:|---:|
| q | 3888 | 82 | 82.0 |
| gate | 3672 | 80 | 77.4 |
| o | 3696 | 71 | 77.9 |
| k (+ksum) | 1404 | 31 | 29.6 |
| v (+ksum) | 1368 | 30 | 28.8 |

Ordering q>gate>o and k/v lowest is reproduced from format mix + wave rounding alone; residuals are
o's better shape (48 K-steps and 576 WGs amortize the per-WG prologue and land on the 4-WG/CU grid at
90 % last-wave fill, while q/gate sit at the 768-WG / 3.2-wave boundary) and k/v's `ksum` + doubled
prologue. [I] The **structural** claims — 2 vs 3–4 WGs/CU and q/gate's partial last wave — are [M].

### 2.3 k/v specifically

- ks=2 doubles the WG count (512) and halves the K span (18 steps): 2× the per-WG prologue/epilogue
  for the same dots, plus `gsplit` traffic `2·2048·1024·4 B = 16.8 MB` write + read and one `ksum`
  dispatch per GEMM (`engine.rs:3166-3177`). That is ≈0.07 ms/dispatch ≈ **3 ms per projection**,
  ~20 % of the measured k+v 61 ms. [I]
- Filling the grid with split-K is **not** bit-exact here: `ksum` sums slices in order; LOG/rt2
  (`rt2_pf_ic_dense_i8.md` R2-B3) measured ks=2 vs ks=1 at relL2 ~1.6e-7 (1 ulp). Do not touch it
  without a KL/spec-check, so it is **not** in the zero-KL list.

### 2.4 Why o is the control, not a target

o = 19/24 REGX Q8_0, no MIN_TERM format, 576 fatter WGs (48 K-steps). 39.2 TF/s ≈ **96 %** of the
~40.5 TF/s rocBLAS i8 result and above the pure-int8 prototype's o-shape point (37.9 TF/s at n=1024,
37.0 at n=2048); the prototype's q/gate-shape ceiling is 41.2 TF/s. No remaining dense lever on o's
Q8 layers. [M]/[I]

---

## 3. Zero-KL optimisations (bit-exact by construction, ranked)

### #1 — Extend REGX to dense K-quant formats (biggest win)

**What.** The XQ2 record is *activation* data (canonical Q8_1 q-words + 4 dx), independent of weight
format. `x_quant_pf` already transposes every distinct canonical region whenever `regx_on()`, with no
reference to the consuming weight format (`engine.rs:2938-2951`). So for q/gate/k/v the transposed
plane **already exists** on every layer; only the consumer refuses it (`t.fmt == 2`,
`engine.rs:3020-3021`; `FMT == FMT_Q8_0`, shader:36-38). o's plane is transposed inline
(`engine.rs:3040-3044`) and would simply gain 10 producer calls per 4096-token run (~0.3 ms).

**Change.**
1. `engine.rs:3020-3021`: replace `t.fmt == 2` with `matches!(t.fmt, 2 | 3 | 4 | 5)` (keep
   `t.soa.is_none() && mmq && v5 && xq && ks >= 1 && k % 64 == 0 && !dense_tk32() && !dense_rn4()`);
   fmt 9/11 are MoE-only tensors and stay excluded by `MOE == 0` + the whitelist.
2. `gemm_mmq_v5.comp:36-38`: drop `(FMT == FMT_Q8_0)`; `REGX_ON` already requires
   `MOE==0, XQ==1, RN==8, RM==4, TK==64, RAW==0, SOA==0`.
3. Q6_K needs **nothing else**: `HALF_SCALE` uses only `xs[]`, no min term.
4. Q4_K/Q5_K (`MIN_TERM`, shader:28,464,538) need `xsum[]`. Widen the record 144 → **160 B**
   (`XQ2_RECORD` `engine.rs:1052`, `xq2_transpose.comp:4-7,33-40`, arena `engine.rs:1053-1056`,
   shader `xrec`/`dxs` at 452-464) and write the canonical `src+36` sum. **Same bytes, bit-exact.**
   Optional split: ship Q6_K first (0 producer change), then Q4_K/Q5_K.

**Why it is zero-KL.** `stage_x_q` already loads exactly these bytes into `Xi`/`Xs`/`Xsum`; REGX loads
the same int8 words, the same `dx`, and (with #4) the same `xsum`, in the same dot order. No rounding,
no re-quantization. The shipped REGX twin in `selftest --filter gemm_mmq` proves the Q8_0 half of this;
extend that twin to fmt 5/3/4.

**Expected saving [I].** K-quant layer-visits = 33 of 120 (48 of 96 q dispatches, 24 gate, 20 o, 24 k,
16 v). Solving each op's measured wall with a 1.25× (q/gate/k/v) / 1.33× (o) KQ penalty puts KQ time at
**≈108 ms of the 294 ms** wall (q 51, gate 24, o 18, k 9, v 6). The KQ LDS drop is larger than the one
REGX already measured (28.7–30.7 KiB → 9.25 KiB, 2 → 3/4 WGs/CU; the Q8 333→295 ms Wave D step was
≈−0.50 ms/visit). At −17…−30 % of those 108 ms:

| op | −ms |
|---|---:|
| q | −9…−13 |
| gate | −5…−7 |
| o | −3…−5 |
| k | −2…−3 |
| v | −1…−2 |
| **total** | **−20…−30 (median −26)** |

**Gate [G].** Shaderstats for fmt 5 and fmt 4/3 REGX=1: LDS ≤ 9,300 B, VGPR ≤ 160, 0 spill/scratch,
≥6 subgroups; `selftest --filter gemm_mmq` twin 0 bit-diffs on fmt 5/3/4 at K=2304 and K=3072 and
with ks=2; `spec-check` widths 0/1/3/7 + 4k KL in the golden band; ABBA per op.

### #2 — Fuse the XQ2 producer into `x_quant` (removes a full read-back)

Today every dense hoisted region is written as canonical 40 B/block, then read back by
`xq2_transpose` to emit the 144(→160)-B record (`x_quant_pf` `engine.rs:2940-2951`; o inline
`engine.rs:3043-3044`; tag measured at **5.8 ms**). The canonical plane cannot be dropped — the MoE
gate_up reads it — but the **read-back and the extra dispatch can**: emit both planes from
`x_quant.comp`'s existing per-lane q words and `d` (adding one 16-B store per 4-token group).
Same bytes, same values, so bit-exact.

**Change.** `engine.rs:2940-2951` (skip the separate dispatch when the fused variant is on),
`engine.rs:3043-3044` (o), `x_quant.comp` epilogue + `xq2_transpose.comp` reused as the oracle.
**Saving [I]: −2.5…−3.5 ms** (≈half of the 5.8 ms tag: the canonical read-back plus one dispatch per
region), plus one dispatch out of the L1071 group per region.
**Gate [G]:** byte-compare canonical plane before/after; selftest `gemm_mmq` twin; ABBA ≥2 ms.

### #3 — Trim REGX VGPR 144 → 128 (4 WGs/CU instead of 3), conditional on shaderstats

The REGX dataflow adds ~9–13 live VGPRs over the 128-VGPR control (rt2 §1.2). If `RADV_DEBUG=shaderstats`
reports 144 VGPR, occupancy is 3 WGs/CU; at ≤128 it is 4 (spec table `spec_pf_dense_q8_regx.md:51-65`).
That is a free 1.33× wave occupancy on all 87 REGX Q8 visits (currently ≈171 ms of the wall).
Cheapest reductions, in `dots_jg` (`gemm_mmq_v5.comp:446-464`): 32-bit record offsets relative to one
per-`jg` base instead of the 64-bit `xr2` per `(jg,q)`, and reuse `xs`/`xsum` lanes. No arithmetic
change → zero-KL.

**Saving [I]: −8…−15 ms**, concentrated in q/gate (their 768 WG grid sits at the 3.2-wave boundary).
**Gate [G]:** shaderstats first — if it already reports **128 VGPR / 8 subgroups**, this lever is dead
and must be dropped; then the standard bit-exact ABBA.

**Rejected / out of scope (do not silently adopt):** ks=2→1 or ks=4 for k/v (1-ulp, not bit-exact);
RM=8 for dense (halves WG count, worse tail: 384 WGs → 4 wave-units vs 3); TK=32 for K-quant
(adds a barrier per 32 K and loses prefetch span; refuted for dense in
`spec_pf_dense_gemm.md` §0 — keep it only as the fallback if #1's Q4_K/Q5_K record widening is
rejected); any attempt to improve o (already 96 % of rocBLAS).

---

## 4. Verification plan (no GPU benchmark in this audit)

1. `MESA_SHADER_CACHE_DISABLE=1 RADV_DEBUG=shaderstats` on v5 fmt 2/5/3/4 × REGX 0/1, cold cache:
   record VGPR, spills, Scratch, LDS, subgroups. Expected LDS 9,252 B (REGX) vs 28,700/30,744 B.
2. `selftest --filter gemm_mmq`: extend the REGX twin to fmt 5/3/4, K=2304 and K=3072, ks=1 and ks=2,
   n=32/80/128. Require 0 bit diffs and a poison/isolation control that fails loudly.
3. `spec-check --widths 0,1,3,7` and 4k KL: mean KL ≤ 2× self-noise 0.0094, top-1 ≥ 96 %,
   NLL Δ ≤ 0.02, 0 non-finite. Expected 0.000000 for all three changes (bit-exact claims).
4. Paired `AUX_PROF=1 AUX_NO_REPLAY=1` ABBA, fresh process per arm, same power limit, service stopped:
   require the per-op deltas in §3 and no other tag > 1 ms.
5. Only then flip defaults; LOG entry + `kernel-kb/records/` per the README.
