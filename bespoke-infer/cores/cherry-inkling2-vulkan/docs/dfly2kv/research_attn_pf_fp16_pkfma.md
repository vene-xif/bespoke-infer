# attn_pf (gfx1030, 272.16 ms / 96 visits @ 4096 tok): is it VALU-, SFU- or KV-bound? is f16x2 reachable? what is left?

Read-only study. Sources: `engine/shaders/attn_pf.comp`, `engine/src/engine.rs` (chunking, spec arms),
`kernel-kb/deadends.md`, `kernel-kb/records/2026-11-28_gemm2-attn-pf_fp16-lds-staging_attempt01.md`,
`/tmp/attn_pf_findings.md` (2026-11-30 floor model). New measurements in this pass: gfx1030 ISA from the
shipped shader and four probe shaders through **this** toolchain (Mesa 26.0.8 RADV/ACO, glslc 2026.1,
`RADV_DEBUG=shaders|shaderstats`, `MESA_SHADER_CACHE_DISABLE=1`, RX 6900 XT `RADV NAVI21`).
Repro commands in §6.

## 0. Verdict

1. **FP32-VALU-bound, at 83–90 % of the f32 pipe.** Exact math is 5.65 TFLOP → 245.2 ms at the nominal
   23.04 TFLOPS (226.1 ms at the measured 24.99 TFLOPS calibration). Measured 272.16 ms leaves 27–46 ms total
   for *everything that is not an FMA* — LDS issue, stores, staging, waits. exp2 is 1.3 %, DRAM ~5 %.
2. **f16x2 is real on RDNA2 but only reachable with an f16 accumulator (`v_pk_fmac_f16`), never as
   `v_dot2_f32_f16`.** GLSL f16 *vectors* with f32 accumulate lower to `v_fma_mix_f32` — full f32 rate, no 2×.
   A mixed-precision `OpDot` (f16 operands, f32 result) is **invalid SPIR-V**: `spirv-val` rejects it, so this
   toolchain cannot request the 2× dot at all. The packed path that *does* emit (`v_pk_fmac_f16`, 2 MAC/instr)
   costs ~1.6e-3 on the logit, which is 13× under the pool's own q6 noise → usable for QK, **not** for the PV
   accumulator. Measured instruction effect: QK 512 → 256+21 instr per KB block = **1.85× on QK issue**.
3. **Levers left:** (a) packed-f16 QK accumulate arm (isolated, numeric-safe) → ~223 ms; (b) int8 QK with the
   KVarN axis folded into q (`v_dot4c_i32_i8`, K codes are 6-bit = exact in int8) → ~198 ms. **<180 ms needs
   int8 on PV too** (keys-major i8 packing), i.e. a numerics-policy change, not a micro-opt. Everything else
   measured negative: relb→LDS (+7 ms), DOT4-as-shipped (+155 ms), RT42 (+30 ms), KB32 (1 WG/CU), block
   sparsity (deadend 2026-11-26).

## 1. Exact arithmetic (why the f32 pipe is the wall)

Per (query, key) pair: score 128 MAC + PV 128 MAC = 256 MAC = **512 FLOP**; rel bias 16 MAC = 32 FLOP.
Model shape: n_head 24, n_kv 8 (GQA 3), hd 128, window 1024, 96 visits = 16 full + 80 SWA @ 4096 rows.

| class | pairs / visit | QK GFLOP / visit | visits | QK | PV | bias |
|---|---:|---:|---:|---:|---:|---:|
| full (`window==0`) | 24 × Σ_tiles(21·r_hi) ≈ 2.02e8 | 51.8 | 16 | 829 | 824 | 6 |
| SWA (`window==1024`) | 24 × 4096 × 896 avg (min(pos,1024)) = 8.81e7 | 22.6 | 80 | 1806 | 1804 | 322 |
| **total** | | | 96 | **2692** | **2628** | **328** |

**5.65 TFLOP → 245.2 ms @ 23.04 TFLOPS** (5120 lanes × 2 × 2.25 GHz), **226.1 ms @ 24.99 TFLOPS**
(measured peak, `/tmp/attn_pf_findings.md`). Cross-check: the audit's independent 4k/48-visit model
(1346 + 1314 + 164 = 2825 GFLOP → 122.6 ms) doubles to 245.2 ms. Measured 272.16 ms →
**90.1 % of nominal / 83.1 % of calibrated peak**, with 0 spills, 127→128 VGPR (2 WG/CU at 256 thr), LDS
25,600 B f32 / 16,384 B f16.

Not SFU: 1 `exp2` per *valid* pair = 2628 GFLOP / 512 FLOP = 5.13e9 per 48 visits → 1.03e10 per forward; even
at a conservative 1/16 SFU rate (1.4e12/s) that is 7 ms (2.6 %); the shipped ISA carries 17 `v_exp_f32`
static per KB block against 1088 FMA.

Not bandwidth (see §2): total modeled traffic 93 GB / 272.16 ms = **341 GB/s**, below the 512 GB/s DRAM peak,
and most of it is IC-resident re-read.

## 2. Bytes: real DRAM vs Infinity Cache

| stream | bytes / forward | where it lands |
|---|---:|---|
| KV re-reads by tile × kv-head | 52 GB (SWA 33 + full 19) | **IC** — per-visit working set 4.2 MB (SWA) / 17 MB (full, f16 K+V) vs 128 MB IC; tiles sweep the window sequentially, 1003/1024 keys reused from the previous tile |
| rel bias rows (64 KiB table) | 34 GB | IC (64 KiB total) — proven by LOWREG: staging relb into LDS **regressed +7 ms**, i.e. the IC hits were already free |
| `part` writes (nch: SWA 1, full 3 @ 4k after `PF_ROWKEY_BUDGET`) | 6.6 GB | DRAM (streaming) |
| compulsory KV + weights | ~1 GB | DRAM |
| **DRAM total** | **~7.5 GB → 15 ms** | 5 % of the kernel |

The 52 GB / 34 GB numbers are why a bandwidth hypothesis looks plausible (341 GB/s of *demand*), but the
working sets are 4–17 MB and the pool is read-heavy-reuse, so almost all of it is served at IC rate. The
kernel's observed 46 ms of non-FMA time is not a memory stall — it is issue slots (next section).

## 3. ISA, measured on the shipped shader (this pass)

`glslc -O --target-env=vulkan1.3 -Iengine/shaders attn_pf.comp` → pipeline on device with push 160 B and
`--spec 16,16,7,7,FP16,0` (kvarn6 pool, production recipe), `--sg 64` for FP16=0 / `32` for FP16=1.

| arm | static instr | MAC instructions | LDS loads | VGPR | LDS |
|---|---:|---|---|---:|---:|
| FP16=0 (shipped, wave64) | 4352 | **1088 `v_fmac_f32`** + 90 `v_mul_f32` + 48 `v_fma_mix_f32` | 489 `ds_read_b64` + 35 `ds_read2_b32` | 127/128 | 25,600 |
| FP16=1 (opt-in, wave32) | 3974 | **1072 `v_fma_mix_f32`** (f16 operands, f32 math) + 85 `v_fmac` | 233 `ds_read_b64` | 127/128 | 16,384 |
| FP16=2 (probe: f16vec4 **accumulate**) | 3870 | **224 `v_pk_fmac_f16` + 32 `v_pk_mul_f16`** + 608 `v_fma_mix_f32` (PV stays f32) | 233 | 127/128 | 16,384 |

Facts that follow:

* The score loop's 512 MACs become 512 instructions in both FP16=0 and FP16=1 — `v_fma_mix_f32` is a
  **full-rate** f32 FMA (f16 operands, no convert), so the "f16 staging + f32 accumulator" dead end is an
  LDS-traffic win (−4.6 % at 32k, matching the LDS 489→233 drop) and nothing more.
* FP16=2 halves the score MAC *instructions*: 128 f16vec4 FMAs = 256 packed instr for 512 MACs, +21
  promote/cvt per 16 keys. Counted effect on QK issue: 512 → 277 = **1.85×**.
* `ds_read_b128` is **never** emitted: a `vec4` shared read becomes 2× `ds_read_b64` (verified in a minimal
  probe: 128 vec4 reads → 256 `ds_read_b64`). LDS issue is therefore 45 % of the FMA count in FP16=0 —
  the reason the f16 arm's halved LDS bytes bought 4.6 % and not more.
* `v_dot4c_i32_i8` / `v_dot4_i32_i8` **are** emitted (`OpSDot` + `GL_EXT_integer_dot_product`); one probe
  shader is 3 int8 dots in 17 instructions. This is the only 4×-rate pipe reachable from GLSL here.

### f16 probes (isolated, for the record)

| pattern | ISA | verdict |
|---|---|---|
| `dot(f16vec2, f16vec2)` (f16 result), accumulated in f32 | 369 `v_fma_f16` + 128 `v_mul_f16_sdwa` + 112 `v_fma_mix` + 47 cvt per 16-key block | **slower than f32** — scalar half ops at half rate |
| `fma(f16vec4, f16vec4, f16vec4)` | `v_pk_fmac_f16` (`v_pk_mul_f16` on the first term) | packed 2× pipe, f16 accumulator only |
| `OpDot` with f32 result over `f16vec2` (hand-written .spvasm) | `spirv-val`: `Expected component type to be equal to Result Type: Dot operand index 2` | **invalid SPIR-V** ⇒ `v_dot2_f32_f16` unreachable without bypassing the build's own validator gate |

## 4. Answers

### (1) What is the bound?
**FP32 VALU.** 5.65 TFLOP / 272.16 ms = 20.8 TFLOPS = 90 % of the 23.04 TFLOPS f32 issue rate (83 % of the
calibrated 24.99). exp2 ≤ 2.6 %, DRAM ≤ 5 %. The 86 GB of KV/relb re-reads are LDS-staging loads issued
alongside the FMAs (that is precisely what the 46 ms residual buys), not a separate stall. There is no roofline
slack to recover from the memory side; the residual 46 ms is issue slots spent on LDS/store/staging around
the FMAs.

### (2) Packed FP16x2 for Q*K and/or P*V?
* **Already tried and rejected, correctly** (`deadends.md` 2026-11-28, record `gemm2-attn-pf_fp16-lds-staging`):
  FP16=1 emits **0** `v_dot2_f32_f16` and **0** `v_pk_fma_f16`; the f16 round-trip lowers to
  `v_cvt_pkrtz_f16_f32` on store + `v_fma_mix_f32` on load. Re-confirmed this pass: 1072 `v_fma_mix_f32`,
  0 packed ops. Numerics were *not* the blocker (KL deltas were negative vs the f32 arm); the CPU-mirror band
  (l rel 1.0–1.6e-3 vs 1e-3) only blocks bit-exact fixture parity, which is already opt-in.
* **Not blocked: QK with an f16 accumulator.** `v_pk_fmac_f16` is emitted (measured, FP16=2 arm) and gives
  1.85× on QK issue. Precision: 32-term f16 accumulation per lane, 4 lanes in f32 →
  ε ≈ 4.9e-4·√32·|Σ|, i.e. ~1.6e-3 on a logit of O(1) after `*scale` — 13× below the q6 pool's ~2e-2;
  KL impact ~1e-6 nats. Costs 4 VGPR margin at most (still 127/128, 2 WG/CU, 0 spills).
* **PV cannot use the packed pipe**: its accumulator spans 896–2048 keys; f16 accumulation over that many
  terms is unusable, and f16-accumulating only 4 keys before promoting costs ≥16 instr per 4 keys — no win.
  `v_dot2_f32_f16` (2× MAC *with* f32 accumulate) is exactly what would fix PV and it is unreachable.
* **f16 acc for the whole score (128 dims in one lane) is not needed** — the kernel's 4-lane split already
  bounds the f16 chain at 32 terms, which is why the precision is fine.

### (3) Top 1–2 levers toward 180 ms
Model: 226.1 ms of pipe work + 46 ms of non-FMA overhead, QK 107.7 / PV 105.2 / bias 13.1 ms.

1. **Packed-f16 QK accumulate (FP16=2)** — pure shader arm under the existing `constant_id = 4`; reuses the
   FP16=1 f16 LDS mirrors and wave32 pipeline, PV/staging untouched. QK 107.7 → 58.2 ms.
   Projected **~223 ms (−18 %)**. Gates: KL 4-case (expect ≤ noise), `to_bits()` vs FP16=1 for l/m only
   (acc changes), shaderstats 0 spills / ≤128 VGPR, paired 4k+32k ABBA.
2. **int8 QK with the KVarN axis folded into q** — the only 4×-rate pipe ACO will emit. Algebra:
   `s = Σ_d q_d·Ck·(A_d·code_d + B_d) = Ck·Σ_d (q_d A_d)·code_d + Ck·Σ_d q_d B_d`; the second term is a
   per-(query, tile) constant and `code` is 6-bit ⇒ **K enters the dot with zero rounding**. q is requantized
   to int8 once per 128-key tile (8 per 1024-key window; ~0.8 % overhead). Per key per lane: 8 `v_dot4c_i32_i8`
   + 1 cvt + 1 fma = 10 instr vs 32 → **3.2×**; QK 107.7 → 33.7 ms → **~198 ms**. The 2026-12-01 DOT4 arm
   (+155 ms, "172/240 VGPR") must be re-attributed first: that VGPR claim was retracted in `deadends.md`
   (real HEAD is 127), and a 1-WG/CU occupancy loss alone would explain +155 ms. SWA slots are f16, not
   KVarN, so int8 there is an 11→8-bit downgrade of 71 % of the pairs — owner-level numeric decision.
3. **To actually clear 180 ms** both dots must leave f32: int8 PV is feasible as a keys-major pack
   (`pp[k..k+3]` in one i32, `V[k..k+3][d]` staged transposed for 4 keys per i32; V's per-dim affine axis is
   folded out the same way as K's). PV 105.2 → 32.9 ms ⇒ **~166 ms** before staging costs, ~175–185 ms with
   them. This is a new LDS layout + int8 V staging (a project, and it breaks the `part` bit-identity gate).
   Without it, the f32 softmax/V path pins the kernel at ~200 ms.

**Do not re-spend on:** relb→LDS (+7 ms, IC-resident), key-split/RT42 (2-pass repeat +30 ms), KB 32
(51 KiB LDS ⇒ 1 WG/CU), block sparsity (weak concentration + per-step scoring, deadend 2026-11-26),
`ds_read_b128` (ACO will not fuse two vec4 reads), chunk-count pruning (already at nch=1 for SWA at 4k
via `PF_ROWKEY_BUDGET`, and C1 already skips the merge reduction).

## 5. One-line risk register
* FP16=2: score bits change for every pair (softmax path), `l` unchanged only if the promote order is fixed;
  keep it opt-in until the KL sweep, and never arm it for `spec == 2` verify (same clamp as FP16=1).
* int8 QK: logits gain ~0.4 % relative noise on f16 SWA slots; needs KL + a top-1 sweep, and the
  deterministic-tie-break problem from `qsa_sel` does **not** apply (no discrete selection here).
* Any `part`-format or PV change forfeits the bit-exact parity harness — require KL-only gates with an
  explicit sign-off, per ground rule 3.

## 6. Repro
```
S=engine/shaders
glslc -O --target-env=vulkan1.3 -I$S $S/attn_pf.comp -o /tmp/attn_pf.spv
MESA_SHADER_CACHE_DISABLE=1 RADV_DEBUG=shaderstats ./probe --shader /tmp/attn_pf.spv --push 160 \
    --spec 16,16,7,7,0,0 --sg 64        # 1088 v_fmac_f32, 489 ds_read_b64, VGPR 127/128, LDS 25,600
MESA_SHADER_CACHE_DISABLE=1 RADV_DEBUG=shaders    ./probe ... --spec 16,16,7,7,1,0 --sg 32
MESA_SHADER_CACHE_DISABLE=1 RADV_DEBUG=shaders    ./probe ... --spec 16,16,7,7,2,0 --sg 32   # needs the
    FP16==2 score arm (f16vec4 `fma` chain, promote at the end); 224 v_pk_fmac_f16 + 32 v_pk_mul_f16
```
`./probe` = 150-line headless Vulkan launcher (pipeline + 1 dispatch, `--push/--spec/--sg`); probe shaders and
ISA dumps left in `/tmp/pfprobe/`. No repo file touched.
