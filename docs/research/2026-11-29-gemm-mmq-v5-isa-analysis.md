# `gemm_mmq` v4 ISA forensics and v5 blueprint (`gfx1030`)

Date: 2026-11-29. Target: `bespoke-infer/cores/cherry-inkling2-vulkan`, Inkling-2-Mini
`UD-IQ3_XXS`, RX 6900 XT / RADV NAVI21.

Scope was read-only: no Rust/GLSL/config edits, no service stop/restart, and no live-service
request. Baseline walls below are owner-supplied;
the new measurements are compiler ISA, shaderstats, and the isolated `gemm_mmq` self-test. The
only file created by this task is this report.

## 1. Result in one page

- The dot4 units are present and correctly selected. ACO emits real
  `v_dot4c_i32_i8`/`v_dot4_i32_i8`; there is no scalar-FMA dot fallback.
- The main loss is **operand preparation and pipeline occupancy**, not absence of INT8 math:
  - IQ3_XXS `RAW=1`: 121 VALU instructions in `stage()` plus 52.6 VALU/step amortized raw
    superblock loading, against 360 VALU in the dot/flush block.
  - NVFP4: the real half-scale flush is **64 converts + 64 scale multiplies + 64 FMACs per
    `TK=32`**, not 32 converts + 32 FMAs. That is 192 FP instructions beside 256 dot4
    instructions per thread.
  - Dense Q8_0/Q6_K at `RN=8` use **256 VGPRs**. IQ3_XXS/NVFP4 `RN=4` use 128. The dense shape
    leaves no register budget for an aggressive fragment prefetch.
  - Q8_0/Q6_K/NVFP4 weight staging assigns consecutive lanes to consecutive *rows*. With
    34/210/36-byte row pitches, a wave reads many separate row segments instead of contiguous
    row payloads. This is a concrete coalescing problem visible in `stage()`.
- `ds_read_b128` count is **zero** in every inspected shader. Changing `int` LDS arrays to
  `ivec4` is not by itself a fix: the existing `gemm2` already uses `shared vec4 Wt/Xt` and still
  emits `ds_read_b64`, not `ds_read_b128`.
- The requested two GEMM targets are insufficient for the requested wall target. With the
  supplied baseline, `o + all other work = 2,750 - 961 - 414 = 1,375 ms`. Therefore:
  - `gate_up < 600`, `down < 250`, unchanged rest ⇒ **> 2.225 s**.
  - `gate_up + down <= 625 ms` if rest is unchanged, or
  - rest must fall from 1,375 to **<= 1,150 ms** (−16.4 %) if the two stated GEMM targets are
    retained.

Recommended v5 order: coalesced weight staging + packed NVFP4 byte tables; dot-fragment
prefetch with a lower-VGPR `RM=4,RN=8` candidate; IQ3 `RAW=0` A/B before further RAW machinery;
`TK=64`; producer-fused activation quantization; then a separate end-to-end pass on the
remaining 1,375 ms.

## 2. Reproduction and correctness gate

Exact command run:

```sh
DISPLAY="" WAYLAND_DISPLAY="" MESA_SHADER_CACHE_DISABLE=1 RADV_DEBUG=shaders,shaderstats \
  /home/vene/Projects/Bespoke/target/release/cherry-inkling2-vulkan \
  selftest --filter gemm_mmq
```

Result: exit 0, seven cases passed, zero nonfinite outputs.

| Format | Mode | Rows × K | Relative L2 vs `gemm2` |
|---|---|---:|---:|
| Q8_0 | dense `RN=8` | 256 × 2304 | 3.707e-3 |
| Q6_K | dense `RN=8` | 256 × 2304 | 3.781e-3 |
| Q4_K | dense `RN=8` | 256 × 2304 | 9.505e-3 |
| IQ3_XXS | MoE `RAW=1,RN=4` | 128 × 2304 | 3.782e-3 |
| IQ3_XXS | MoE `RAW=0,RN=4` | 128 × 2304 | 3.780e-3 |
| NVFP4 | MoE `RN=4` | 128 × 1152 | 3.780e-3 |
| IQ3_XXS | MoE `RAW=1,RN=8` | 128 × 2304 | 3.764e-3 |

This establishes correctness of both existing IQ3 staging arms. It does **not** establish that
`RAW=1` is faster; no per-kernel wall timing was collected. The 2.37 s reported by the whole
self-test is not a GEMM latency.

## 3. Counting method and limits

`gemm_mmq.comp` uses `TX=16`, `TY=16`, `RM=8`, `TK=32`; hence `TM=128`, `TN=64` at `RN=4`
and `TN=128` at `RN=8`. One thread owns `RM×RN` outputs.

The tables below count final ACO instructions, not NIR pseudo-ops:

- **Non-RAW:** every final instruction in the `TK=32` loop body, including loop control and
  guard branches. The first tile is staged in the prologue; the loop stages the next tile and
  computes the current one.
- **IQ3 RAW:** exact expected issue count over the eight-step, 256-K superblock period. Seven
  steps take the ordinary path; step eight takes the raw-commit path. Decimal values are
  `(7×ordinary + boundary)/8`; raw prefetch occurs once per eight steps.
- Counts are per thread instruction issue, not per workgroup MAC count. Predicated lanes still
  issue an instruction when any lane is active. Tail tiles can skip guarded loads/math.
- `s_waitcnt` is an instruction-site count. **ISA alone cannot give stall cycles.** Calling these
  numbers “stalls” would be false; runtime stall attribution needs hardware performance
  counters or a profiler. Shaderstats `Latency`/`Inverse Throughput` are compiler estimates, not
  measured wall time.

## 4. Exact shaderstats

| Pipeline | SGPR | VGPR | Spill | LDS | Code bytes | Static instructions | VALU / SALU | VMEM / SMEM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Q8_0 dense `RN=8` | 108 | 256 | 0 | 18,432 | 8,768 | 1,778 | 1,124 / 342 | 63 / 0 |
| Q6_K dense `RN=8` | 108 | 256 | 0 | 19,456 | 10,876 | 2,152 | 1,440 / 363 | 81 / 0 |
| IQ3_XXS `RAW=1,RN=4` | 108 | 128 | 0 | 28,672 | 13,560 | 2,429 | 1,467 / 450 | 62 / 40 |
| IQ3_XXS `RAW=0,RN=4` | 108 | 120 | 0 | 15,360 | 6,788 | 1,248 | 781 / 189 | 41 / 26 |
| NVFP4 `RN=4` | 108 | 128 | 0 | 15,360 | 7,164 | 1,344 | 865 / 190 | 33 / 24 |
| IQ3_XXS `RAW=1,RN=8` | 108 | 256 | 0 | 24,576 | 16,976 | 3,198 | 1,916 / 638 | 83 / 57 |
| `x_quant` | 108 | 24 | 0 | 0 | 712 | 127 | 100 / 13 | 6 / 0 |

Two important comparisons:

1. IQ3 `RAW=0` is nearly half the static instruction count of `RAW=1` and uses 13.3 KiB less
   LDS. It is already selectable with `AUX_NO_RAW=1`; v5 must time it before adding more RAW
   optimization.
2. IQ3 `RN=8` is not merely “twice the dots.” It raises VGPRs 128→256 and static instructions
   2,429→3,198. `BUF` falls to one, so it loses the v4 `RN=4` stage/dot overlap.

## 5. Instruction mix per `TK=32`

### 5.1 Whole hot-loop issue mix

`dot4c` is the carry form; `seed dot4` is the non-carry first group. Both execute real packed
INT8 dots. “Writes” counts LDS write instructions, not bytes.

| Format / mode | Total instructions | VALU | dot4c | seed dot4 | LDS read b64 / b32 | LDS writes | Global loads | Barriers | waitcnt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Q8_0 dense `RN=8` | 932 | 747 | 448 | 64 | 72 / 0 | 7 | 15 | 1 | 42 |
| Q6_K dense `RN=8` | 1,217 | 1,000 | 384 | 128 | 76 / 0 | 7 | 24 | 1 | 51 |
| IQ3_XXS `RAW=0,RN=4` | 605 | 461 | 224 | 32 | 54 / 6 | 5 | 8 | 1 | 30 |
| NVFP4 `RN=4` | 719 | 556 | 192 | 64 | 58 / 16 | 5 | 5 | 1 | 36 |
| IQ3_XXS `RAW=1,RN=4`, 8-step mean | 728.4 | 535.4 | 224 | 32 | 54 / 12 | 6.75 | 6.25 | 1.25 | 33.75 |

The dot count is exact from the tile geometry:

```text
dot4 instructions/thread/TK = RM × RN × TK / 4
Q8_0/Q6_K RN=8: 8 × 8 × 32 / 4 = 512
IQ3/NVFP4 RN=4: 8 × 4 × 32 / 4 = 256
```

For half-scale formats ACO uses some non-carry seed dots inside each 16-value half, so the
carry/non-carry split differs; the total remains 512 or 256.

### 5.2 Dot/flush block, separated from staging

| Format | Dot-block instructions | Dot-block VALU | Total dot4 | LDS reads | `cvt_f32_i32` | `mul_f32` | `fmac_f32` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q8_0 `RN=8` | 817 | 709 | 512 | 72 | 64 | 64 | 64 |
| Q6_K `RN=8` | 1,016 | 901 | 512 | 76 | 128 | 128 | 128 |
| IQ3_XXS `RAW=0,RN=4` | 430 | 358 | 256 | 54 | 32 | 32 | 32 |
| IQ3_XXS `RAW=1,RN=4` | 432 | 360 | 256 | 54 | 32 | 32 | 31 |
| NVFP4 `RN=4` | 533 | 454 | 256 | 58 | 64 | 64 | 64 |

Q8_0 spends 192 FP instructions on the scale flush beside 512 dots. Q6_K spends 384 because
it flushes two 16-value halves. NVFP4 also spends 192, but has only 256 dots: its flush tax is
much larger.

### 5.3 `s_waitcnt` sites

| Format | Total | `vmcnt` | `lgkmcnt` | dependency-counter |
|---|---:|---:|---:|---:|
| Q8_0 loop | 42 | 7 | 34 | 1 |
| Q6_K loop | 51 | 13 | 37 | 1 |
| IQ3 RAW static loop | 71 | 18 | 50 | 3 |
| IQ3 RAW 8-step mean | 33.75 | — | — | — |
| IQ3 `RAW=0` loop | 30 | 5 | 24 | 1 |
| NVFP4 loop | 36 | 4 | 31 | 1 |

The IQ3 RAW static loop contains both ordinary and boundary paths, so its raw total is not a
per-step number. The 33.75 mean is the comparable figure. These counts justify fragment
prefetch and fewer barriers; they do not quantify cycles lost.

## 6. Why no `ds_read_b128`

Current `Wi`/`Xi` are scalar `int` arrays. `dots_jg()` reads four adjacent integers per row,
but ACO lowers the actual accesses to scalar/b64 loads. The source comment claiming
`ds_read_b128` is stale.

Changing the declaration to `ivec4` is necessary to express a 16-byte vector load, but not
sufficient:

- `gemm2.comp` already declares `shared vec4 Wt/Xt`; its inspected loop still has 128
  `ds_read_b64` and zero `ds_read_b128`.
- Alignment, index expression, access width, and ACO's final selection all matter.
- A 16-byte SPIR-V load can still be split by ACO.

**v5 rule:** only claim b128 after counting it in final RADV ISA. Do not spend a phase on an
`ivec4` rewrite without a before/after opcode count and a bank-conflict check. Register
fragment prefetch is the higher-value change because it shortens the load→dot dependency even
when the load remains b64.

## 7. IQ3_XXS: staging is half the problem

For `RAW=1,RN=4`, final-ISA decomposition per ordinary step:

| Part | Instructions | VALU | SALU | VMEM | SMEM | LDS | waitcnt |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dot + flush block | 432 | 360 | 18 | 0 | 0 | 54 reads | 18 |
| `stage()` group | 174 | 121 | 33 | 3 | 0 | 12 reads + 5 writes | 11 |
| Raw superblock load, once/8 | 86.125 | 52.625 | 30.25 | 3.25 | 1.75 | 0 | 1.875 |
| Boundary commit/stage, once/8 | 31 | 16.875 | 9.875 | 0.375 | 0 | 3.875 | 3.25 |

The raw loader itself expands to 689 final instructions per superblock: 421 VALU, 242 SALU,
26 global loads, 14 scalar-memory loads, and 15 waits. This is the cost of aligning each
98-byte row, handling the final partial word, and publishing `RW/RMIS`.

The existing `RAW=0` arm avoids that machinery. Its whole-shader VALU count is 781 versus 1,467,
and its hot loop has eight global loads versus 6.25 for RAW's amortized path. That trade can go
either way on latency; the current evidence says **measure first**, not “RAW=1 is obviously
better.”

Concrete v5 options, in order:

1. Time `RAW=0` against `RAW=1` on the real 4k shape with the current binary/spec. Correctness
   already passes. Keep the loser as a toggle only if it wins a different bucket.
2. If RAW wins, optimize `raw_load()` itself: stage whole aligned rows with fewer cross-lane
   address calculations, and remove the extra publish barrier if a direct RAW→register path
   can preserve the same schedule.
3. If `RAW=0` wins, delete RW/RMIS/raw prefetch from the default path rather than maintaining
   two full pipelines.
4. Do not enlarge the signed IQ codebook to 16 KiB on speculation. It would replace sign-mask
   math with table reads but raise IQ3 LDS from 28.7 KiB toward 43 KiB, cutting the LDS-based
   workgroup residency. Benchmark only after the cheaper changes.

## 8. NVFP4: exact half-scale cost and the cheap fix

For `RM=8,RN=4`, each 16-value half has 32 outputs. ACO emits per half:

```text
32 v_cvt_f32_i32
32 v_mul_f32       # ws[i] * xs[j]
32 v_fmac_f32      # acc += float(iacc) * scale
```

Two halves give **64 + 64 + 64 = 192 FP instructions per 256 dot4 instructions**. Relative
to the 192 carry dots alone, that is 100 % extra instruction issue; including the 64 seed dots,
flush is 37.5 % of dot+flush instructions. The plan's “32 converts + 32 FMAs per 128 dots =
33 %” omits the scale multiply and does not match this compiled `RN=4` shape.

This conversion is inherent to changing i32 dot results back to f32 twice per 32 weights.
A larger RN does not improve the ratio. Switching to dot2/f16 changes the accuracy and roofline
trade and is not the first fix.

The avoidable NVFP4 cost is the nibble LUT:

- Current `FP4_LUT[16]` needs four random table reads per packed word.
- A 16-value half uses two words and both nibble planes: **16 LDS reads/thread** in `stage()`.
- Replace it with two 256-entry packed tables:

```text
FP4_LO[byte]  = pack4(fp4(byte nibble 0), ..., nibble 3)
FP4_HI[byte]  = pack4(fp4(byte nibble 4), ..., nibble 7)
```

Then `q0/q1` need four table reads per half, not sixteen. The tables cost 2 KiB LDS instead of
64 B, a small footprint increase, while removing twelve LDS read instructions per thread per
`TK=32`. Values and scale order are unchanged, so this should be bit-identical to v4.

## 9. Coalesced weight staging: the dense/NVFP4 memory issue

Current `stage()` maps:

```text
r = lane & (TM - 1)
h = lane / TM
```

A 32-lane wave therefore processes 32 consecutive rows. Each lane loads from a different row
base:

- Q8_0: 34-byte row pitch; scale plus 16 payload bytes per lane-half.
- Q6_K: 210-byte superblock pitch; low/high planes and scale for one 32-value subblock.
- NVFP4: 36-byte row pitch; one ue4m3 byte plus 8 payload bytes per 16-value half.

That is not a contiguous row-payload access pattern. ACO's Q8 loop has one ushort, eight
16-bit global loads, and six dword loads; Q6 has one ushort, sixteen 16-bit loads, one sbyte,
and six dword loads.

v5 should separate **global load ownership** from **LDS write layout**:

| Format | Proposed load map | Result |
|---|---|---|
| Q8_0 | 4 lanes/row, 8 bytes/lane; two row passes for `TM=128` | one contiguous 32-byte payload per row group; scale from part 0 |
| Q6_K | 4 lanes/row for low and high planes; two row passes | contiguous 16-byte plane segments per four-lane group |
| NVFP4 | 2 lanes/row, 8 bytes/lane; one row pass | contiguous 16-value half; scale from part 0 |

Keep `Wi[b][k4][row]` and the dot order unchanged. This is an operand-staging rewrite, not a
math rewrite; expected output is bit-identical. The ISA gate is fewer global-load instructions
and contiguous `dwordx2`/wider loads, with no increase in VGPRs or spills.

## 10. `x_quant.comp`: useful, but not the main dot bottleneck

`x_quant` is already compact: 127 instructions, 100 VALU, 24 VGPR, no LDS, no barriers. ACO
turns the four-lane XOR reductions into DPP operations. It is not a hidden dequant-to-f32
pipeline.

Remaining exact costs/opportunities:

- It always computes and stores `sum(x)` although only Q4_K reads `Xsum`. Add a `NEED_SUM`
  specialization: non-Q4 paths can omit the sum reduction and store. ACO currently has seven
  scalar adds, two DPP adds, and a store associated with the sum path.
- All four lanes compute the same reciprocal after the max reduction. Compute it in part 0 and
  shuffle it to the four-lane group, preserving the same `dx` and rounding.
- For non-Q4 formats, a 36-byte Q8 block (`32 q bytes + dx`) removes the unused sum dword; this
  is a layout change and must update every `stage_x_q()` stride together.
- Larger win: fuse Q8_1 output into the producer. Dense projections can read the RMSNorm
  epilogue's f32 values while writing f32 and Q8_1 once; `down` can do the same in the SiTU
  epilogue that already writes `act`. This removes a dispatch, its barriers, and an extra f32
  read. It is an end-to-end change, not a reason to delay the GEMM fixes.

## 11. MoE tile occupancy: correct the premise, then choose

Code pins `NMAX=1024`, `n_exp=128`, `top_k=8`. A 4,096-token prefill is four maximum-size
microbatches. Per microbatch:

```text
assignments = 1024 × 8 = 8192
mean assignments/expert = 8192 / 128 = 64
```

So “~64 tokens/expert” is correct **per 1024-row MoE dispatch**, not per whole 4k request.
The `TN=64` mean is exactly one tile, but ragged expert counts create tail tiles.

Under a uniform, independent routing model, `C ~ Binomial(8192, 1/128)`, mean 64 and standard
deviation 7.84:

| TN | Expected tiles/expert | Padded token slots | Fill | Padded/useful |
|---:|---:|---:|---:|---:|
| 32 | 2.467 | 10,104 | 81.1 % | 1.233× |
| 64 | 1.467 | 12,016 | 68.2 % | 1.467× |
| 128 | 1.000 | 16,384 | 50.0 % | 2.000× |

`P(C>64)=46.7 %`; this is why TN=64 does not actually achieve 100 % fill. Real router counts
can be less uniform, so these are modeled bounds, not measured occupancy.

But fill alone is the wrong metric for IQ3 because weight decode repeats per token tile:

- TN=32 nearly halves padding versus TN=128, but nearly doubles the number of weight-stage
  operations per useful token relative to TN=64.
- TN=128 doubles padded dot work but halves weight-stage repetitions. For stage-heavy IQ3 it
  can still reduce total instructions.
- Current IQ3 TN=64 costs about 728 instructions/tile × 1.467 tiles / 64 useful tokens =
  **16.7 instructions/useful token** in this static model.

Shape candidates for the tuner:

| Candidate | Tile | Accumulators/thread | LDS consequence | Assessment |
|---|---|---:|---|---|
| Current | `RM=8,RN=4` → 128×64 | 32 | IQ3 RAW 28.7 KiB | baseline; best overlap |
| Narrow | `RM=8,RN=2` → 128×32 | 16 | ~24 KiB IQ3 RAW | better fill, worse decode/use; unlikely winner |
| Wide | `RM=8,RN=8` → 128×128 | 64 | 24.6 KiB, `BUF=1` | half the stage repetitions, but 256 VGPR and worse barrier/overlap |
| Tall | `RM=16,RN=4` → 256×64 | 64 | ~45 KiB IQ3 RAW | ≤2 WG/CU by LDS; reject unless measured surprise |
| **Low-VGPR wide** | **`RM=4,RN=8` → 64×128** | **32** | **~22 KiB if double-buffered** | **best new candidate: same accumulator count as baseline, more grid, lower VGPR** |

`RM=4,RN=8` is the concrete v5 tile experiment. It doubles the M-grid, keeps 32 accumulators,
and should leave register room for prefetch. For dense GEMMs it does not change total math or
weight-stage work; for MoE it pays TN=128's 50 % modeled fill, so it must win on
occupancy/pipeline rather than on padding.

## 12. Ranked v5 implementation blueprint

All performance ranges in this section are `[INFERENCE]` targets/hypotheses, not measurements.
Each phase keeps the previous arm selectable until its wall and oracle gates pass.

### P1 — Coalesced staging and packed NVFP4 tables

**Files/symbols:** `gemm_mmq.comp::stage()`, `fp4_pack4()`, `FP4_LUT`.

1. Split global-load ownership from LDS writes using the maps in §9.
2. Add `FP4_LO[256]`/`FP4_HI[256]`; initialize once per workgroup; replace nibble LUT reads.
3. Preserve `Wi` layout, integer values, scale flush points, and K order.

**ISA gate:** Q8/Q6/NVFP4 global-load instruction count falls; NVFP4 LDS reads in `stage()` fall
from 16 to 4 per thread; zero spills; output bit-identical to v4 on identical quantized X.

**Why first:** exact numerics, small diff, and it attacks a visible access-pattern defect rather
than guessing at dot throughput.

### P2 — Register fragment prefetch plus `RM=4,RN=8`

**Files/symbols:** `RM` becomes a specialization constant; `dots_jg()` k4 walk; stage row map;
host pipe spec and tile grid.

1. Make `RM` a real specialization constant instead of fixed 8. Recompute `TM`, stage `r/h`
   mapping, LDS sizes, and epilogue row indexing from it.
2. Add `RM=4,RN=8` (64×128) as the first new shape. Keep 128×64 as the control.
3. Unroll the k4 walk by 2–4. Load `wnext/xnext` before issuing dots on `wcur/xcur`; keep
   fragments in statically named registers, not dynamically indexed arrays.
4. Require double buffering for IQ3 at both RN values. Do not ship the existing RN=8 `BUF=1`
   path as the new default.

**ISA gate:** no scratch/spills; target ≤128 VGPRs for the new shape; dot4 count still exactly
`RM×RN×8` per TK; fewer load→dot dependency waits; `ds_read_b128` is optional, not assumed.

**Why second:** the current dense RN=8 shape has 256 VGPRs and 34–37 waits in its dot block.
This phase creates the register/LDS headroom needed to hide those loads.

### P3 — Settle IQ3 `RAW=0` vs `RAW=1`

**Files/symbols:** `mmq_raw`, `AUX_NO_RAW`, `stage()` IQ branch.

1. Benchmark both existing arms on the same 4k bucket before changing RAW code.
2. If `RAW=0` wins, make it default and remove RW/RMIS/raw commit from the hot default.
3. If `RAW=1` wins, optimize its 689-instruction superblock loader and preserve the
   double-buffered stage/dot overlap.

**Gate:** same relative-L2 band and zero nonfinite; report per-arm gate_up wall, not just static
code size. Current static evidence favors trying RAW=0; it is not a measured speed verdict.

### P4 — `TK=64`, only if LDS/residency allows

1. Stage two 32-value blocks per iteration; `Wi` grows from 8 to 16 dwords/row and half-scale
   formats carry four scale slots.
2. IQ3 still commits once per 256-K superblock: four TK=64 steps ⇒ three ordinary one-barrier
   steps plus one three-barrier boundary step. That is 1.5 barriers/TK=64, or **0.75 per 32 K**,
   versus 1.25 today.
3. Reject the shape if LDS exceeds the residency budget or VGPRs rise; do not trade a barrier
   win for a spill.

**Gate:** identical K accumulation order, no extra conversion, and a measured wall win at both
512 and 1024 rows.

### P5 — Quantization at the producer

1. Add `NEED_SUM` to `x_quant`; omit sum work/storage for Q8_0/Q6_K/IQ3/NVFP4.
2. Fuse Q8_1 generation into RMSNorm and SiTU epilogues, retaining their f32 outputs.
3. Remove the now-dead `x_quant` dispatch/barrier pair from those paths.

**Gate:** Q8_1 bytes identical to `x_quant.comp`; no extra RMSNorm/SiTU registers or spills;
measured dispatch/barrier reduction.

### P6 — Close the non-GEMM 225 ms

The GEMM phases cannot deliver `<2.0 s` alone. After P1–P5, require a per-family 4k profile and
allocate the remaining budget explicitly:

```text
gate_up < 600 ms
down     < 250 ms
rest (including o) <= 1,150 ms
------------------------------
total    < 2,000 ms
```

The rest budget includes the supplied 111 ms `o`; it is not an additional 1,150 ms on top of
`o`. Dense coalescing/prefetch, producer-fused quantization, and the existing FA2 attention path
are the places to recover the required 225 ms. If the measured rest remains above 1,150 ms, the
honest conclusion is that the 2.0 s target is not reached yet; do not hide it by changing the
GEMM denominator.

## 13. Roofline and acceptance budgets

Using the owner-supplied 64.2 TOPS dot4 ceiling:

| Kernel | Work @4k | v4 | v4 TOPS | Ideal @64.2 | Requested target | Target TOPS |
|---|---:|---:|---:|---:|---:|---:|
| `gemm_gate_up` IQ3 | 16.70 TFLOP | 961 ms | 17.4 | 260 ms | <600 ms | >27.8 (43.4 % peak) |
| `gemm_down` NVFP4 | 8.35 TFLOP | 414 ms | 20.2 | 130 ms | <250 ms | >33.4 (52.0 % peak) |
| `o` Q8/Q6 | 2.78 TFLOP | 111 ms | 25.1 | 43 ms | part of rest | — |

The two requested targets are physically plausible individually. The combined 625 ms GEMM-only
route is much harder: for example 400 ms gate_up + 225 ms down is 41.8 and 37.1 TOPS. The
balanced route instead needs a 16.4 % cut in the other 1,375 ms.

Final acceptance, in order:

1. `RADV_DEBUG=shaders,shaderstats`: expected dot4 count, no scalar dot fallback, zero spills,
   target VGPR/LDS, and actual b128 count if claimed.
2. `selftest --filter gemm_mmq`: zero failures and zero nonfinite. Staging/LUT changes should be
   bit-identical; tile changes may keep the existing 2.5 % relative-L2 gate.
3. Short/deep KL and top-1 gate in the same binary; activation-layout/fusion changes require
   Q8_1 byte equality first.
4. Interleaved median walls at T=512/1024 and full 4k: gate_up/down budgets plus rest budget.
   Use separate processes or `AUX_NO_REPLAY=1`; the replay cache otherwise measures the first
   arm.
5. 16k prefill must not regress from the supplied 12.02 s. No service manipulation is part of
   this report; future performance runs need an owner-approved GPU window.

## 14. Rejected shortcuts

- No `ivec4`-only b128 claim; current `gemm2` disproves it.
- No “32 converts + 32 FMAs = 33 %” NVFP4 model; the real flush has a third operation and twice
  the outputs.
- No TN=32 recommendation from fill alone; it repeats IQ3 weight decode.
- No `RM=16,RN=4` default; ~45 KiB IQ3 LDS caps residency and 64 accumulators invite spills.
- No RN=8 IQ3 default without restoring double buffering; current RN=8 has 256 VGPRs and
  `BUF=1`.
- No split-K revival; already rejected on this card.
- No service stop/restart, live request, code edit, or kernel-kb record was made in this task.
