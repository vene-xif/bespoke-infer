# Stage 2 spec — `attn_pf` INT8 `v_dot4c_i32_i8` QK (SWA + KVarN) and the INT8-PV evaluation

Status: design + measured prototype on the real card. Read-only on the repo; this file is the only
deliverable. Baseline: `main @ a7630a8` (`CHERRY_ATTN_PF_F16=2` live, `attn_pf` 241.8 ms / 96 visits
@ 4096 tok, KL 0.00418, 0/128 spec-check).

Target tree: `bespoke-infer/cores/cherry-inkling2-vulkan` (cherry / gfx1030, RX 6900 XT, 24 layers,
D=2304, hd=128, 24 q-heads / 8 kv-heads, window 1024, UD-IQ3_XXS mainline GGUF).

---

## 0. TL;DR — read this before implementing

Everything below is measured on this card with this toolchain (Mesa 26.0.8 RADV/ACO, glslc 2026.1,
`MESA_SHADER_CACHE_DISABLE=1 RADV_DEBUG=shaderstats,shaders`). Four results decide the work:

1. **The int8 QK arm is real and fits.** `FP16 = 3` emits exactly **8 `v_dot4_i32_i8`/`v_dot4c_i32_i8`
   per key per lane** (verified in the ISA; the chain accumulates in the dot's third operand) instead
   of 16 `v_pk_fmac_f16`. Shaderstats, cold cache: SWA spec `(7,7,7,7)` **112 VGPR / 0 spills / LDS
   11,264 B**; full spec `(16,16,7,7)` **128 VGPR / 0 spills / LDS 14,336 B** — both ≤128 VGPR, so
   2 WG/CU holds (`hardware/gfx1030/occupancy.md`: 128 VGPR × 256 thr = 65,536 slots = 16 wave slots).
2. **Whole-block speed-up is −11 %, not −30 %.** Per-block probe (stage K/V + 16-key FA2 score + PV):
   the shipped pk-f16 arm 7,184 µs → int8 6,387 µs (**0.889×**). QK+staging alone is 0.819×. The win
   is smaller than the earlier research estimate because the shipped `FP16=2` already halved QK, and
   because the staging-side quantization costs ~34 instructions/thread/block.
3. **The numerics are decided by one number we can only bound offline, and the bound straddles the
   gate.** Simulated on the real `attn_q/attn_k` tensors of six layers (per-dim variances from the real
   weight columns, exact per-32 `amax/127` quantization): int8-on-SWA scores at RMS **7.60e-3** vs the
   shipped pk arm's 9.32e-4, and its attention-output relL2 is **7.53e-3** vs 1.11e-3. But the *full*
   path already carries a **2.15e-2** output error today from the 6-bit pool (measured in the same
   simulation), i.e. the model already tolerates 3× the error int8 would add on the SWA ring. With
   KL ∝ Σ_visits (output relL2)² anchored on that 6-bit term (17 % of visits at 2.15e-2, 83 % at 2.9e-4),
   adding int8-on-SWA grows the squared error sum by 60 % ⇒ **KL ≈ 0.0042 → 0.0067, with a floor of
   0.0042** (the anchor over-attributes the baseline). The 0.0055 gate is a coin flip, not a verdict.
   **Ship `I8=2` (full/KVarN visits only, where the marginal error is 7.5e-3 on top of 2.2e-2 = +6 %)
   and let the GPU KL decide `I8=1`.**
4. **INT8 PV is dead; packed-f16 PV is the actual leap.** The keys-major int8 PV needs 4 keys per dot,
   i.e. one dot per (dim, 4-key group) = 8 dots/key/lane — *the same instruction count as the f32
   vector fma it replaces* — plus 32 cvt + 32 fma and a 32-register i32 accumulator set. It measured at
   *parity* with the packed-f16 PV (889 µs vs 881 µs for the same PV work), and its simulated PV
   relL2 is 7.46e-3 against the packed-f16 arm's 6.94e-4. The **packed-f16 PV** (block-local
   f16 accumulator promoted every 16 keys, `v_pk_fmac_f16`) needs 304 instructions vs 512, is
   **0.578×** measured on the PV phase, and its simulated PV relL2 is **6.9e-4 — cheaper than the
   shipped QK arm's 1.1e-3**.

Projection (arm-invariant 24 ms of bias + stores + segment loop kept out of the ratio):

| arm | probe ratio | projection @ 4k | Δ vs 241.8 |
|---|---|---:|---:|
| `FP16=3` int8 QK, all visits | 0.889 | **217.6 ms** | −24.2 |
| `FP16=4` code-domain KVarN fold | — | rejected (160 VGPR, 1 WG/CU) | — |
| packed-f16 PV only | 0.767 | **191.2 ms** | −50.6 |
| int8 QK (full-only, −3.5) + packed-f16 PV | ≈0.75 | **≈187 ms** | ≈−55 |

**The realistic 175–195 ms path is packed-f16 PV + int8 QK restricted to the full/KVarN visits.**
int8 QK on the SWA ring is a numeric-policy decision the owner must take with the GPU KL in hand
(predicted 0.0042–0.0067 against a 0.0055 gate); it is specified here as an explicit opt-in, not a
default.

---

## 1. Baseline, and why the earlier 3.2× estimate does not survive

Measured `attn_pf` at `a7630a8` (`FP16=2`): 241.8 ms. Component budget carried over from
`research_attn_pf_fp16_pkfma.md` (f32-model FLOPs re-timed for the pk arm):

| component | ms | note |
|---|---:|---|
| QK score (pk-f16, 16 instr/key/lane) | 58.2 | 2692 GFLOP at the 2× packed rate |
| PV (f32, 32 fma/key/lane) | 105.2 | 2628 GFLOP, already at the calibrated f32 peak |
| rel bias (16 MAC/key/query) | 13.1 | f32, inside the staging loop |
| staging / LDS / stores / barriers | 65.3 | issue slots around the MACs |
| **total** | **241.8** | |

Two corrections to the ROI #17-era accounting:

1. **The int8 pipe is ~0.84 instructions/cycle/lane, not 4× the f32 FMA rate per instruction.**
   Measured on this card (pure ALU probe, `rate.comp`, 32 f32 fma vs 32 int8 dot4 per iteration,
   latency hidden at 1,280 WGs): f32 1.61 ms vs int8 0.41 ms for the same *instruction* count → the
   dot4 pipe retires ≈4 MACs per instruction at ~0.84× the fma issue rate, i.e. **3.4× MACs/s, not
   4×**, and only ≈1.7× per *instruction* against `v_pk_fmac_f16` (which does 2 MACs/instr at the f32
   issue rate). Against the *shipped* pk arm, 8 dots + cvt + mul ≈ 13 slots vs 16 pk slots.
2. **The staging-side quantization is not free.** Per key, 128 dims, per-32 scales: 8 `abs`-max, 2
   `shfl` + 2 `max`, 1 `mul` (scale), 8 `mul` + 8 `cvt` + 2 pack ≈ 34 instructions per thread per
   16-key block. It is paid once per block by all 256 threads, while the score saving is 6 instr × 16
   keys = 96. Net −62 slots/thread/block on the QK phase (−18 % measured), −11 % on the whole block.

---

## 2. Design

### 2.1 One arm, both KV cases (`FP16 = 3`)

`attn_pf` is already specialized per visit: the pipe key is
`[KQ, VQ, KVB, VVB, FP16, SRC32]` (`engine.rs:4612`), so the SWA visits compile with `KQ=7` (f16 ring)
and the full visits with `KQ∈{14,15,16}` (KVarN 4/5/6-bit). One shader value serves both:

* **K** is quantized to signed int8 at staging, 4 bytes per dword, **one f32 scale per (key, 32-dim
  block)** = per (key, lane), stored in a small LDS array. The value stored is
  `round(clamp(v / s, -127, 127))`, `s = amax/127`, amax over the lane's 32 dims, reduced across the
  4 lanes that share the block with two `subgroupShuffleXor` (they are adjacent lanes by construction:
  staging maps `l8 = t & 15`, and a 32-dim block is `l8 = 4*sl .. 4*sl+3`).
* **Q** is quantized once per query per segment: the lane owns exactly one 32-dim block → one scale,
  8 packed dwords in registers.
* **V is untouched**: f16 staging (`Vs16`, `FP16 != 0`) and the f32 PV accumulator stay. This is the
  arm that fits; the PV change is a separate spec value (§5).
* **Score**: `d = float(di) * (q8s * KSi8[key][sl])`, `di` accumulated by the dot's own carry operand.
  Verified ISA (SWA build, one key):
  ```
  v1: %1354:v[21] = v_dot4_i32_i8  %377:v[26], %4808:v[21], 0
  v1: %1355:v[21] = v_dot4c_i32_i8 %350:v[22], %4807:v[20], %1354:v[21]
  ... 6 more v_dot4c ...
  v1: %1368:v[21] = v_cvt_f32_i32 %1364:v[21]
  ```
  i.e. **8 dot instructions per key per lane** (32 dims), then one convert and one multiply.

KVarN keys are decoded by the existing staging path into `v[8]` and then quantized by exactly the same
code — one uniform scheme, no mixed-block branch, no per-key select. This costs one extra rounding for
pool keys (6-bit → f32 → int8); §5 shows that is numerically free because the pool's own 6-bit error
(2.198e-2 score RMS) dominates the added 7.54e-3.

### 2.2 LDS layout (`KB = 16`, `RT = 21`)

| array | type / shape | bytes | build |
|---|---|---:|---|
| `Ki8` | `int[16][36]` | 2,304 | `FP16 == 3` (replaces `Ks16`, same `sidx` bank map) |
| `KSi8` | `float[16][4]` | 256 | `FP16 == 3` |
| `Vs16` | `f16vec4[16][36]` | 4,608 | unchanged (`FP16 != 0`) |
| `Ks16` | `f16vec4[1][1]` | 0 live | dead when `FP16 == 3` |
| rest (Tb, AKS/BKS/CVS, seg_end) | | 4,284 + 3,072 + 4 | unchanged (the axes are dead-stripped on `(7,7,7,7)`) |

Analytic totals: 11,456 B (SWA) / 14,532 B (full); `shaderstats` floors to the 1 KiB allocation block,
so it reports **11,264 B** (was 13,312 at `FP16=2`) and **14,336 B** (was 16,384). Both leave the 2-WG
budget (≤32 KiB) untouched.

### 2.3 The code-domain KVarN fold (spec value 4) — evaluated and **rejected**

The exact algebra for a KVarN key is `q·K_t = Ck_t·(Σ_c q_c·Ak_c·u_tc + Σ_c q_c·Bk_c)` with `u_tc` a
6-bit code, so the code can enter the dot unrounded if `q_c·Ak_c` is quantized once per
(query, tile half) into `qa` (8 dwords) plus a scale `sQ` and the constant term `beta`:

```
qa_c = round(q_c·Ak_c / sQ)          sQ = max_c|q_c·Ak_c| / 127
q·K_t = Ck_t · ( sQ · Σ_c qa_c·u_tc + beta )
```

Implementable and *correct* for blocks wholly inside one 128-key tile (the straddling block keeps the
value-quantized bytes; `kb >= 128 && kb+KB <= sealed && (kb>>7) == ((kb+KB-1)>>7)` is a workgroup-uniform
predicate). Measured, cold cache, KVarN6 `(16,16,7,7,4)` and KVarN5 `(16,15,7,7,4)`:

| variant | VGPR | pre-sched | spills | LDS | WGs/CU |
|---|---:|---:|---:|---:|---:|
| two-half hoist (`QA8[2][8]`, both tile halves) | **176** | 146 | 0 | 14,336 | **1** |
| single-half hoist (`QA8[8]`, pure blocks only) | **160** | 135 | 0 | 14,336 | **1** |
| `FP16=3` (no fold) | 128 | 105 | 0 | 14,336 | 2 |

The fold costs **+32 VGPR** on a kernel that is already at 128, and the 1-WG/CU loss alone explains the
DOT4 deadend's +155 ms. This is the ROI #17-QK cliff reproduced with the corrected recipe: the culprit
is not the dot, it is the per-query coefficient set (`qa` 8 + `sQ` + `beta`) plus the duplicated score
path for the straddling fallback. **Rejected; do not re-spend unless the qa set moves out of registers
(a pre-pass kernel writing `qa` per (query, tile, lane) to global, 63×8×4 B per tile per WG, is the only
shape that would fit — and its LDS read cost per key is +8 SMEM instructions, i.e. it cancels the win).**

---

## 3. Register / occupancy / LDS evidence (cold cache, `RADV_DEBUG=shaderstats`)

Push 160 B, wave32 (`--sg 32`), `MESA_SHADER_CACHE_DISABLE=1`:

| spec `(KQ,VQ,KVB,VVB,FP16,SRC32)` | arm | VGPR | pre-sched | spills | LDS | instr | VALU | WGs/CU |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `7,7,7,7,2,0` | shipped pk-f16 | 128 | 106 | 0 | 13,312 | 2,979 | 1,814 | 2 |
| `7,7,7,7,3,0` | **int8 QK** | **112** | 97 | **0** | **11,264** | 2,834 | 1,824 | 2 |
| `7,7,7,7,5,0` | int8 QK + pk PV | 128 | 113 | 0 | 11,264 | 2,592 | 1,592 | 2 |
| `16,16,7,7,2,0` | shipped pk-f16 | 128 | 111 | 0 | 16,384 | 3,869 | 2,486 | 2 |
| `16,16,7,7,3,0` | **int8 QK** | **128** | 105 | **0** | **14,336** | 3,674 | 2,452 | 2 |
| `16,16,7,7,5,0` | int8 QK + pk PV | 128 | 113 | 0 | 14,336 | 3,438 | 2,220 | 2 |
| `16,16,7,7,4,0` | code-domain fold | 160 | 135 | 0 | 14,336 | 4,110 | 2,575 | **1** |

Notes that matter for the implementation:

* The static VALU count barely moves (1,814 → 1,824 on SWA) because the staging quantization is paid in
  the same phase as the saving. **Do not use static VALU as the acceptance metric** — use the probe in §4.
* `Subgroups per SIMD` from shaderstats tracks the VGPR step (8/8/9 at 112–128 VGPR, 5–6 at 160–176);
  the authoritative rule is the repo's own `occupancy.md`.
* `spirv-val --target-env vulkan1.3` clean on the built module.

---

## 4. Measured throughput (the only numbers that transfer)

Probe (`/tmp/attni8probe/qkbench2.comp`): the kernel's *per-KB-block* body — `barrier()`; stage K/V of
16 keys with the kernel's exact mapping (`kv = idx/(16*KB)`, `key = (idx>>4)%KB`, `l8 = idx&15`) from
global; the staging-side int8 quantize for the int8 arm; `barrier()`; the FA2 score loop over 16 keys
with the kernel's `sidx` LDS indexing and 4-lane `shuffleXor` reduce; the PV loop. 256 threads, 4
lanes/query, source block rotates per iteration so nothing hoists out of the loop. 640 WGs × 64
iterations, median of 64 timestamped dispatches.

| QK arm | PV arm | µs | ratio vs shipped (pk + f32 PV) |
|---|---|---:|---:|
| pk-f16 (shipped) | f32 | 7,184.0 | 1.000 |
| int8 | f32 | 6,387.3 | **0.889** |
| pk-f16 | none | 3,217.4 | 0.448 |
| int8 | none | 2,633.8 | 0.367 (**QK phase 0.819**) |
| pk-f16 | f16 block-promote | 5,508.4 | 0.767 |
| int8 | f16 block-promote | 4,632.4 | **0.645** |

Run-to-run spread across two full repetitions of the table: ≤1 % (int8+f32 PV 6,327–6,387 µs,
pk+f32 PV 7,174–7,184 µs, pk+f16 PV 5,489–5,508 µs). Ratios, not absolute values, are what transfer.

Cross-checks: (a) the same probe with staging outside the timed loop gives QK-only 0.66× for int8 vs pk
(1,045 → 687 µs) and PV-only 0.49× for the f16 arm — the staging-in-loop numbers above are the ones to
use, and they are the more pessimistic pair. (b) At 1 WG/CU (80 WGs) the int8 QK arm is *slower* than
pk (`v_dot4c` is an 8-deep dependent chain; 8 dots ≈ 8×1.19 cyc vs 16 pk), so the arm must be validated
at production occupancy, never in a single-WG micro-run.

Projection arithmetic used in §0: the probe's modelled work is staging + score + PV = 241.8 − 13.1
(bias) − 11 (stores/segment) ≈ 218 ms; `218·ratio + 24`:
`0.889 → 217.6`, `0.767 → 191.2`, `0.645 → 164.6`. The PV-only row is the one that lands in the
175–195 band; §5 explains why it is also the numerically cheap one.

---

## 5. Numerics — simulated on the real model, and the verdict per arm

`/tmp/attni8probe/sim_qk.py` reads `blk.{0,1,2,15,16,17}.attn_{q,k,v,rel,rel_bias}` from
`Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf` (Q6_K q, Q8_0 k/v, F32 rel bias), builds q/k/v rows with the
**real per-dim variances** (`σ_d = ||W[:,d]||₂` for `x ~ N(0,I)`, the post-RMSNorm activation model),
the real rel-bias table and 16-dim per-head `r` rows, then compares exact f32 attention with each
candidate over 24 queries × 1,024 keys for 6 heads × 6 layers. Quantization follows the shader exactly
(per-32 `amax/127`, round-half-away, 4-lane split, f16 chain where the arm has one).

| arm | score RMS | attention KL | top-1 key | PV out relL2 |
|---|---:|---:|---:|---:|
| f16 store + f32 accumulate (`FP16=1`) | 2.94e-4 | 4.3e-8 | 1.0000 | 2.9e-4 |
| f16 store + pk-f16 accumulate (`FP16=2`, shipped) | 9.32e-4 | 4.9e-7 | 0.9988 | 1.11e-3 |
| 6-bit pool K + pk-f16 accumulate (the *current* full path) | 2.198e-2 | 2.403e-4 | 0.9745 | 2.152e-2 |
| **int8 q×k, SWA ring (f16 reference)** | **7.60e-3** | 2.88e-5 | 0.9942 | **7.53e-3** |
| int8 q×k, full (on top of the 6-bit pool) | 2.324e-2 | 2.687e-4 | 0.9769 | 2.279e-2 |
| int8 q×k, full — *marginal* over the 6-bit pool | **7.54e-3** (√(2.324²−2.198²)e-2) | +12 % | — | +6 % |
| PV f32 (shipped) | — | — | — | 0 |
| **PV f16 block-promote** | — | — | — | **6.94e-4** |
| PV int8 keys-major (4-key groups) | — | — | — | **7.46e-3** |

Verdicts:

* **int8 QK on SWA: the KL gate decides, and the estimate straddles it.** Output relL2 1.11e-3 → 7.53e-3
  (×6.8). The only anchor available offline is the *existing* 6-bit-pool error (2.15e-2 on 17 % of
  visits, already inside the measured 0.00418): the int8-SWA term is `0.83·(7.53e-3)²` vs the pool's
  `0.17·(2.15e-2)²`, i.e. 60 % of it ⇒ added KL ≤ 0.0025 ⇒ **total 0.0042–0.0067**. Two caveats on
  that arithmetic: (a) the 0.00418 is not purely pool noise, so the added term can be smaller; (b) the
  quadratic model ignores that the pool's error sits on the keys the model *uses* (top-1 key agreement
  0.9745 for the pool vs 0.9942 for int8), which biases the pool term up and the int8 term down. Net:
  int8-on-SWA is plausibly inside the gate. **It must be measured, not argued.** `spec-check` will not
  catch it (top-1 *key* agreement 99.4 %, token argmax far more robust) — the KL dump is the gate.
* **int8 QK on the full/KVarN path: free.** The pool is already 6-bit (2.198e-2 score RMS, 2.152e-2
  output relL2); the int8 staging adds 7.54e-3 in quadrature → +6 % on output relL2 and +12 % on the
  attention KL. This is the arm to ship first.
* **int8 PV: rejected on the register and numerics axes, not on speed.** In the isolated PV probe it
  measured at *parity* with the packed-f16 PV (both 0.49× of the f32 PV phase: 889 µs vs 881 µs at
  1,280 WGs) — because 4-keys-per-dot means one dot per (output dim, 4-key group) = **8 dots per key
  per lane, i.e. the same instruction count as the 8 vector fmas it replaces**, and the dot's per-
  instruction rate is only 0.84× the fma's. What it adds is 32 `v_cvt_f32_i32` + 32 `v_fma` flushes and
  a 32-register i32 partial set (`iacc[8][4]`) on a kernel already at 128 VGPR — the 1-WG/CU cliff of
  §2.3 — for 7.46e-3 PV relL2. The packed-f16 PV is faster to implement, 10× more accurate and costs
  16 VGPR. Do not implement int8 PV.
* **packed-f16 PV: recommended first.** 6.94e-4 output relL2, i.e. *below* the shipped pk-QK arm's own
  1.11e-3, at 0.578× the PV phase. The f16 partial holds ≤16 terms of `p·v` (`p ≤ 1` after the running-max
  normalisation, `|v| ≤ ~6`), so no overflow; the cross-block accumulation stays f32.

**The evidence therefore orders the work: packed-f16 PV first (largest, safest), int8 QK on the
full/KVarN visits second (free), int8 QK on the SWA ring third (predicted 0.004–0.007 against a 0.0055
gate — the GPU KL dump decides it).** Do not spend the int8-QK implementation budget expecting −24 ms
on day one; expect −50 from the PV arm and −4 from the full-only int8 arm, with a 50/50 shot at a
further −10 to −20 once the SWA KL is measured.

---

## 6. Engine wiring (implementation-ready)

### 6.1 Toggles, spec value, replay bits

```rust
/// Stage 2: int8 `v_dot4c_i32_i8` QK in attn_pf (spec value 3). 0 = off, 1 = every prefill visit,
/// 2 = only visits whose *pool* K is KVarN (full attention; K is already 6-bit there, so the added
/// int8 rounding is +5 % of an error the pool already carries). Strict 0/1/2, default 0.
fn attn_pf_i8() -> u32 {
    static V: LazyLock<u32> = LazyLock::new(|| match std::env::var("CHERRY_ATTN_PF_I8") {
        Ok(v) => match v.trim() { "1" => 1, "2" => 2, _ => 0 },
        Err(_) => 0,
    });
    *V
}

/// The FP16 spec word of one visit. `kvn_k` = the visit's pool K format is KVarN (`sp[0] >= 12`).
pub fn attn_pf_arm(spec: u8, kvn_k: bool) -> u32 {
    if spec == 2 { return attn_pf_f16().min(1); }          // verify keeps arm <= 1 (unchanged contract)
    if !f16_supported() { return 0; }
    if attn_pf_f16() == 3 { return 3; }                    // CHERRY_ATTN_PF_F16=3 spelling
    match attn_pf_i8() {
        1 => 3,                                            // every visit
        2 if kvn_k => 3,                                   // full-attention visits only
        _ => attn_pf_f16(),
    }
}
```

* `parse_attn_pf_f16` also accepts `"3"` (⇒ int8 on every visit, same as `CHERRY_ATTN_PF_I8=1`) so the
  existing A/B tooling needs no new spelling; `CHERRY_ATTN_PF_I8` wins when both are set.
* `attn_pf_f16_eff_word(arm, 2) = arm.min(1)` already clamps 3 → 1, i.e. **spec == 2 verify stays on
  the f16 arm**: no change needed to the clamp, and the unit test at `engine.rs:8591` gains
  `assert_eq!(attn_pf_f16_eff_word(3, 2), 1);`.
* Replay bits (both free today; 19/20/21 Tier-2, 23 PK-FMA, 24 REGX, 25 QKVR are taken, 22/26 free):
  ```rust
  const ARM_ATTN_PF_I8: u32 = 1 << 28;      // int8 arm present on at least one visit (mode 1 or 2)
  const ARM_ATTN_PF_I8_FULL: u32 = 1 << 27; // mode 2: the SWA visits stay on FP16=2
  ```
  Set inside `arms_for` next to the PK-FMA bit. `K` carries no visit kind, and the arm word is
  per-recording while `attn_pf_arm` decides per visit, so the word is keyed on the *mode*, not on the
  set of visits that happened to arm:
  ```rust
  let i8_all = attn_pf_i8() == 1 || attn_pf_f16() == 3;
  let i8_full = attn_pf_i8() == 2;
  if pf_visit(k) && k.spec != 2 && f16_supported() && (i8_all || i8_full) {
      a |= ARM_ATTN_PF_I8;
      if i8_full { a |= ARM_ATTN_PF_I8_FULL; }
  }
  ```
  Two bits, not one, because modes 1 and 2 produce **different pipelines for the same SWA visit**; a
  single bit would let a CB recorded under mode 1 replay under mode 2 (the env is process-frozen, but
  the replay cache is not required to be). On a card with no KVarN slot, mode 2 sets the bits without
  changing any pipeline — the only cost is a replay-cache miss, which is safe.

### 6.2 Dispatch site

`engine.rs:4612`: `let pf16 = attn_pf_f16_eff(k.spec);` becomes
`let pf16 = attn_pf_arm(k.spec, sp[0] >= 12);`. Nothing else moves: the spec word, the push (160 B),
the grid `(n.div_ceil(21), 8, gz)` and the wave32 selection are unchanged, and `FP16 == 3` builds with
`pipe_w32` exactly like `FP16 == 2` (the arm is wave32-safe: the `subgroupShuffleXor` reduce in staging
is within a 32-lane wave; the 4 lanes of a 32-dim block are `t & 3`, always inside one wave).

### 6.3 Buffers / VRAM

**None.** No new allocation, no push/format change, no `part` format change. The KV pool sizing and the
recorded dispatch set are bit-identical; only the compiled pipeline differs.

### 6.4 Spec == 2 / decode

`spec == 2` → `min(1)` ⇒ arm 1 (the shipped f16 f32-accumulator staging), unchanged. Decode never
reaches `attn_pf`. `CHERRY_ATTN_PF_I8=0` must be **recording-identical** to HEAD: the only code that
runs is `attn_pf_i8()` returning 0.

---

## 7. Selftest plan (`selftest --filter attn_pf`, `--filter kv`)

Reuse `pf_run(..., arm, ...)` (it already takes the arm as an argument) and `pf_ref`:

1. **New `pf_i8_case`** (silent unless `CHERRY_ATTN_PF_I8` is set), run for `(kf,vf) = (1,1)`, `(7,7)`
   and the KVarN fixtures `(16,16)`, `(15,15)`, `(14,14)`, plus `src32` on/off:
   * arm 3 vs arm 1 and vs arm 2 with the pkfma bands (`dm ≤ 2e-2`, `dl ≤ 8e-2`, `rel_l2 ≤ 2e-2`) —
     the simulated expectation is `rel_l2 ≈ 7.5e-3`, so 2e-2 is a real gate, not slack;
   * **arm 3 vs a quantization-aware CPU mirror**: extend `pf_ref` with `quant: bool` that applies the
     same per-32 `amax/127` + round-half-away to q and k (and `i32` accumulation) before the softmax;
     require `rel_l2 ≤ 2e-4` on the `acc` and `|Δm| ≤ 1e-2·|m|`. This is the strong gate and it must
     fail if the lane↔block mapping, the scale storage, or the shuffle reduction is wrong.
2. **Zero-scale guard**: a fixture whose K rows are all zero for one 32-dim block (`kfix = 0`) must give
   finite partials (`s = 0` ⇒ `127 · 0 = 0`, no `0/0`); a row with one huge K (`kfix = 4096`) must stay
   finite (the int8 range is ±127 relative to the block amax, so this is exact by construction — assert
   it, because the f16 arm next door needed the overflow gate).
3. **Boundary**: `KB` blocks that straddle a 128-key tile (kb = 112, 240, …) on KVarN, and the
   `kpos == 0 / 127 / 128` triplet, must produce the same `m`/`l` within band on the int8 arm (the
   staging path differs by format there).
4. **Replay identity**: record a prefill batch twice under `CHERRY_ATTN_PF_I8=2` — bit-identical; and
   `CHERRY_ATTN_PF_I8=0` bit-identical to the pre-change binary on the same fixture.
5. `cargo test --release -p bespoke-cherry-inkling2` — the `attn_pf_f16_tests` module gains
   `attn_pf_f16_eff_word(3, 2) == 1` and `attn_pf_arm(0, false) == 3` under `I8=1`.

GPU gates, in order (fail fast):

1. `selftest --filter attn_pf` (and `--filter kv` for the KVarN formats): 0 FAIL.
2. Cold-cache shaderstats on the card: the §3 rows (`112/128 VGPR`, 0 spills, LDS 11,264/14,336).
3. **KL** vs the pre-change binary, `cmp_logits.py`, 4k and 32k, both `I8=1` and `I8=2`. Accept:
   `I8=2` mean KL ≤ 1.15× the pre-change binary's (numerically free), `I8=1` ≤ 0.0055 — the offline
   estimate is 0.0042–0.0067 (§5), so **both outcomes are live: record the number, it is the evidence
   for the default**. Also record the p99/max and the top-1 rate, not just the mean.
4. `spec-check --widths 0,1,2,3,4,7` short + 32k: 0 mismatches, and spec=2 logits bit-identical.
5. Paired ABBA, fresh process per arm, `AUX_NO_REPLAY=1`, 3 rounds A/B/B/A at 4096 and 8192 tokens:
   accept `I8=2` if the `attn_pf` tag improves ≥ 2 ms at 4k and no other tag regresses > 1 ms; accept
   `I8=1` only on top of a passed KL.
6. Then flip `I8=2` to default (separate commit) and write `kernel-kb/records/<date>_attn-pf-int8-qk_attemptNN.md`
   with the shaderstats rows, the ABBA medians, the KL table and the simulated-vs-measured delta.

Kill criteria (delete the arm, no dead code): any FAIL of gates 1/3/4 that survives `I8=0`; or a
measured `attn_pf` gain < 2 ms for `I8=2`; or `I8=2` KL > 1.15× baseline.

---

## 8. Companion arm — packed-f16 PV (`FP16 = 5`), the arm that actually lands 175–195

Same source file, one extra spec value; **no new LDS, no push change**:

```glsl
// FP16 == 5: int8 QK + a block-local f16 PV accumulator promoted once per 16-key block.
f16vec4 pa[8];
for (uint e = 0u; e < 8u; ++e) pa[e] = f16vec4(0.0);
[[unroll]] for (uint key = 0u; key < KB; ++key) {
    uint kpos = kb + key;
    if (live && kpos >= lo && kpos <= pos) {
        float pp = exp2((sc[key] - m) * LOG2E);
        l += pp;
        f16vec4 pf = f16vec4(pp);
        for (uint e = 0u; e < 8u; ++e) pa[e] = fma(pf, Vs16[key][sl * 9u + e], pa[e]);
    }
}
for (uint e = 0u; e < 8u; ++e) acc[e] += vec4(pa[e]);
```

Measured: `pa[8]` is 16 VGPR, the arm lands at **128 VGPR / 0 spills / LDS 11,264 (SWA), 14,336 (full)**
and VALU 1,592 / 2,220 (−12 % / −11 % static vs the shipped arm), **0.578× the PV phase** in the probe.
Numerics 6.94e-4 PV relL2 (§5) — the cheapest of all candidate arms.

Wiring: a sixth spec constant `layout(constant_id = 6) const uint PVF16 = 0u;` (ids 4/5 are FP16/SRC32;
the push is untouched), `CHERRY_ATTN_PF_PVF16` strict 0/1 default 0, replay bit **26** (free; 27/28 are
now the int8 bits), `spec == 2` clamps it to 0, and `pspec` grows to 7 words at `engine.rs:4615`.
Because `pipe_w32("attn_pf", &pspec)` keys on the whole vector, the extra word is replay-safe by
construction. Selftest: extend `pf_i8_case` with `arm = 5` and the same bands; the KL gate is the same
`≤ 1.15× baseline` (expected ~1.0).

Sequence: ship `PVF16` first (largest, safest win: 241.8 → ~191), then `I8=2` (+~4 ms, free), then
decide `I8=1` on the KL number.

---

## 9. Risks

| risk | evidence | mitigation |
|---|---|---|
| int8 QK on SWA may cost too much accuracy | score RMS 7.6e-3 vs 9.3e-4; output relL2 7.5e-3 vs 1.1e-3; anchored KL estimate 0.0042–0.0067 vs a 0.0055 gate | default `I8=2` (full visits only); `I8=1` opt-in, the KL dump is the only gate that settles it |
| the KL estimate itself is a model | one anchor (the 6-bit pool term), quadratic-in-error, no top-key weighting | measure both modes at 4k and 32k; never quote the estimate as a result |
| the int8 win is smaller than the plan assumed | probe 0.889× whole-block, 0.819× QK phase | re-base the milestone on §0's table; the PV arm carries the leap |
| `v_dot4c` latency at 1 WG/CU | 80-WG probe: int8 QK *slower* than pk | always validate at 2 WG/CU (the shipped build's occupancy); never ship a build that drops to 1 |
| code-domain fold looks tempting again | 160–176 VGPR measured, 1 WG/CU | the §2.3 table is the answer; require a ≤128-VGPR build before re-opening |
| `round()` mismatch CPU vs GPU | ±1 LSB on the int8 code | the quantization-aware mirror must use the same half-away rule (Rust `f32::round`); 0-diff, not a band |
| mixed-format blocks (KVarN pool + f16 tail + batch) | staging quantizes all three uniformly | no per-key branch by design; selftest case 3 pins the boundary blocks |
| KVarN N=8 codes | `kv_nbits(KQ) == 8` ⇒ codes 0..255 overflow signed i8 | `FP16=3` quantizes the *decoded* value, so N=8 is safe by construction; the `FP16=4` fold's `<= 7` guard exists only for that rejected arm |
| shader compiler traps | four reproduced prototypes in the dense-i8 work | no spec-const-sized initialisers, no `local_size_x_id` + `constant_id` mix, static `sc[KB]` unroll (already the shipped shape) |

---

## 10. Repro (everything above, from a clean `/tmp`)

```
S=engine/shaders
glslc -O --target-env=vulkan1.3 -I$S $S/attn_pf.comp -o /tmp/attn_pf_head.spv      # HEAD, 128 VGPR @ 16,16
# the FP16=3/4/5 arm used here is /tmp/attni8probe/attn_pf_i8.comp (patch in Appendix A)
glslc -O --target-env=vulkan1.3 -I$S /tmp/attni8probe/attn_pf_i8.comp -o /tmp/attni8probe/attn_pf_i8.spv
spirv-val --target-env vulkan1.3 /tmp/attni8probe/attn_pf_i8.spv
MESA_SHADER_CACHE_DISABLE=1 RADV_DEBUG=shaderstats /tmp/attni8probe/probe --shader /tmp/attni8probe/attn_pf_i8.spv \
    --push 160 --spec 7,7,7,7,3,0 --sg 32     # 112 VGPR, 0 spills, LDS 11,264
MESA_SHADER_CACHE_DISABLE=1 RADV_DEBUG=shaderstats /tmp/attni8probe/probe --shader /tmp/attni8probe/attn_pf_i8.spv \
    --push 160 --spec 16,16,7,7,3,0 --sg 32    # 128 VGPR, 0 spills, LDS 14,336
# per-block throughput probe (stage + score + PV, 640 WGs x 64 iters):
glslc -O --target-env=vulkan1.3 /tmp/attni8probe/qkbench2.comp -o /tmp/attni8probe/qk2b.spv
/tmp/attni8probe/attnbench --shader /tmp/attni8probe/qk2b.spv --push 16 --iters 64 --spec 2,1 --sg 32 \
    --grid 640,1,1 --rep 64        # int8 QK + f32 PV     6,387 us
/tmp/attni8probe/attnbench --shader /tmp/attni8probe/qk2b.spv --push 16 --iters 64 --spec 1,1 --sg 32 \
    --grid 640,1,1 --rep 64        # shipped pk + f32 PV  7,184 us
# numerics on the real tensors:
python3 /tmp/attni8probe/sim_qk.py
```
`/tmp/attni8probe/probe` = the 150-line headless pipeline launcher (cold-cache shaderstats/ISA);
`attnbench` = the same plus a grid, a push payload and timestamped timing (median of `--rep`).

---

## Appendix A — the exact shader delta that was measured (`attn_pf_i8.comp` vs HEAD)

```glsl
#extension GL_EXT_integer_dot_product : require      // FP16 = 3

// LDS: int8 K + one f32 scale per (key, 32-dim block); Ks16 dead when FP16 == 3
shared int Ki8[FP16 >= 3u ? KB : 1u][FP16 >= 3u ? 36u : 1u];
shared float KSi8[FP16 >= 3u ? KB : 1u][FP16 >= 3u ? 4u : 1u];
shared f16vec4 Ks16[(FP16 == 1u || FP16 == 2u) ? KB : 1u][(FP16 == 1u || FP16 == 2u) ? 36u : 1u];

// once per segment, beside qv[8] / q16[8]
int q8[8]; float q8s = 1.0;
if (FP16 >= 3u) {
    float mx = 0.0;
    for (uint e = 0u; e < 8u; ++e) for (uint j = 0u; j < 4u; ++j) mx = max(mx, abs(qv[e][j]));
    q8s = mx > 0.0 ? mx / 127.0 : 0.0;
    for (uint e = 0u; e < 8u; ++e) {
        int a = 0;
        for (uint j = 0u; j < 4u; ++j) a |= (int(round(clamp(qv[e][j] / q8s, -127.0, 127.0))) & 255) << (8u * j);
        q8[e] = a;
    }
}

// staging, after the existing decode produced v[8] for this (kv, key, l8)
if (FP16 >= 3u && kv == 0u) {
    float mx = 0.0;
    for (uint e = 0u; e < 8u; ++e) mx = max(mx, abs(v[e]));
    mx = max(mx, subgroupShuffleXor(mx, 1u));       // the 4 lanes of this 32-dim block
    mx = max(mx, subgroupShuffleXor(mx, 2u));
    float sc = mx > 0.0 ? mx / 127.0 : 0.0;
    int q0 = 0, q1 = 0;
    for (uint j = 0u; j < 4u; ++j) {
        q0 |= (int(round(clamp(v[j] / sc, -127.0, 127.0))) & 255) << (8u * j);
        q1 |= (int(round(clamp(v[4u + j] / sc, -127.0, 127.0))) & 255) << (8u * j);
    }
    Ki8[key][sidx(2u * l8)] = q0;
    Ki8[key][sidx(2u * l8 + 1u)] = q1;
    if ((l8 & 3u) == 0u) KSi8[key][l8 >> 2u] = sc;
} else if (FP16 != 0u) { /* the existing f16 staging, unchanged */ }

// score loop
if (FP16 == 3u) {
    int di = 0;
    [[unroll]] for (uint e = 0u; e < 8u; ++e) di += dotPacked4x8EXT(q8[e], Ki8[key][sl * 9u + e]);
    d = float(di) * (q8s * KSi8[key][sl]);
} else if (FP16 == 2u) { /* shipped pk-f16 arm */ }
```

Everything else (the FA2 block softmax, the PV loop, the `part` epilogue, the KVarN axis staging, the
tail/batch/SRC32 paths) is byte-identical to HEAD.
