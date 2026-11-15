# Prefill plan: 1,164 -> 4,000 tok/s

Rewritten 2026-11-16 after verifying the hardware claims on this card. Section 2 is measured here, not cited.
Numbers marked *(unverified)* are assumptions that no local measurement supports yet.

---

## 0. Where this stands

| Item | Measured |
|---|---|
| Prompt | 7,183 tokens (`SOURCE_MODEL_CARD.md`) |
| Prefill | **6.17 s = 1,164 tok/s = 5.8 TFLOP/s effective** |
| Campaign start | 13.73 s = 523 tok/s (binary `e75240a`) |
| Tests | 52 passed, 0 failed |
| Gate | `verify-check` 24/24 (weak — see section 5) |

Per-kernel share: `p_gemm` 17 %, `p_moe_gemm_gu` 19 %, `p_moe_gemm_dn` 9 %, `p_attn` 19 %, `p_moe` (rotates) 13 %,
`p_gdn` 8 %, `p_dense` 4 %, remainder 3 %. GEMM path total 45 %, attention 19 %, everything else 36 %.

Ablation of the GEMM path: multiply/barriers/store **68 %**, input load **19 %**, trellis decode **13 %**.

## 1. The target in hardware units

31.3 TFLOP linear + 4.2 TFLOP attention = **35.6 TFLOP** per prefill pass. 4,000 tok/s = **1.80 s** =
**19.8 TFLOP/s sustained**.

This card measures **49.8 TFLOP/s** on packed f16 and **21.7 TFLOP/s** on scalar f32 (section 2). So the target is
**40 % of measured packed-f16 peak** — but **91 % of f32 peak**, which is not achievable. Two consequences follow, and
they decide the whole plan:

1. **The GEMM must accumulate in f16.** f32 accumulation at a useful rate is off the table on this silicon; there is no
   dot2 instruction to bridge the gap (section 2).
2. **The GEMM path must reach 24-31 TFLOP/s** (1.0-1.3 s for 31.3 TFLOP). That is 48-62 % of measured peak, on a
   kernel that also streams weights from global memory. Plausible, at the top of the range, with no slack.

Budget: GEMM 1.0-1.3 s · attention 0.30 s · rotates + GDN + dense + misc 0.50 s → **1.80-2.10 s = 3,400-4,000 tok/s**.

## 2. Verified on this card — what survived contact

All measured here on the RX 6900 XT (80 CU, ~2.45 GHz, RADV NAVI21). Harness:
`cargo run --release --example micro -- [iters] [groups]` and `micro -- lds`, shaders `ml_f32`, `ml_pk`, `ml_dot2`,
`ml_lds`, `ml_cap`. Eight independent chains, operands from push constants so nothing folds, 5 timed dispatches,
median.

| # | Claim from the research | Verdict here | Number |
|---|---|---|---|
| 1 | `v_dot2_f32_f16` at 38 TFLOP/s, best issuer | **FALSE / unreachable** | 0 dot2 instructions emitted; `dot(f16vec2)` → `v_pk_fma_f16` + `v_add_f16_sdwa`, 33.8 TFLOP/s |
| 2 | wave64 +36 % on ALU-bound loops | **FALSE** | +5 % f32, −4 % packed f16 |
| 3 | packed f16 ≈ 33.9 TFLOP/s | **TRUE, understated** | **49.8 TFLOP/s** |
| 4 | f32 FMA 16.7 TFLOP/s | **TRUE, understated** | **21.7 TFLOP/s** (22.8 at wave64) |
| 5 | LDS conflict penalty ~linear (2×1.41, 4×2.60, 8×5.09, 32×20) | **QUALITATIVELY TRUE, milder** | 2-way free, 4-way 1.9×, 8-way 3.8×, 32-way 14.8× |
| 6 | 64 KiB LDS per workgroup is a hard cap | **TRUE** | 64 KiB launches; 72 KiB kills the process |
| 7 | Occupancy 64 VGPR → 16 waves, 128 → 8 | **CONSISTENT, not attributed** | one engine shader reports 128 VGPRs = 8 waves; tooling will not name it |
| 8 | Dequantise-then-GEMM is ~3× at M ≥ 256 | **UNVERIFIED** | measured for Triton vs rocBLAS, not this Vulkan path |

Subgroup-size requests are honoured (the kernel reports its own `gl_SubgroupSize`: 32 → 32, 64 → 64), so row 2 is a
real measurement and not a driver ignoring the flag.

### What this changes

- **The f32-accumulation escape hatch does not exist.** No dot2 in GLSL, and f32 FMA runs at 21.7 TFLOP/s against a
  19.8 TFLOP/s requirement. The kernel must use packed f16 products *and* f16 accumulation, and precision has to be
  bought structurally: split the k-reduction into several f16 partials and sum those in f32. Measured earlier: a
  16-addition chain passes argmax on 24/24, and a different 16-addition ordering fails at 22/24 — so the structure
  matters more than the length, and only a KL gate can police it.
- **The ceiling is higher than the research implied.** 49.8 TFLOP/s measured means the 4,000 target sits at 40 % of
  peak, not 52 % of a 38 TFLOP/s number that does not exist here. The engine is at 5.8 TFLOP/s, **12 %** of peak.
  Everything to gain is in kernel efficiency.
- **Two cheap levers are gone** (dot2, wave64). The large lever is unchanged: the GEMM decomposition.

## 3. Steps

### S1 — Rebuild the GEMM around a pre-decoded f16 scratch, and A/B the two effects
Per layer, decode the active weight set once into an f16 VRAM scratch, then run a plain GEMM over it. Dense matrices
fit whole (qkv 37.7 MB); MoE decodes per expert group (32 experts ≈ 200 MB).

**The A/B that must be run first**: variant A keeps in-kernel decode but uses the new tiles; variant B is
pre-decoded. Decode elimination alone is capped at 13 % by the ablation. If B beats A by far more than 13 %, the win
is tiling freedom and claim 8 is confirmed for this engine; if it is ~13 %, decode-once is not the lever and the tile
work has to carry the result on its own. Run A and B; do not ship B without A.

Tile budget from section 2: 64 KiB LDS, so at k-step 32 a 128×64 fp16 tile needs 12 KB and leaves room for double
buffering. Target **64 VGPRs or fewer** per thread (16 waves/SIMD).

### S2 — f16 accumulation with a structural precision budget
Split the k-reduction into 2 or 4 independent f16 partial accumulators, summed into f32 per k-step. Two attempts have
been measured: a single accumulator with a 16-addition chain (24/24, 6.29 s) and two alternating accumulators with the
same chain length (22/24, 5.66 s). The difference is summation order, so this is a search space, not a formula —
gate every variant on KL, not argmax.

### S3 — f16 global activations
`xr` is f32 in VRAM and converted to f16 on arrival. Store it as packed f16 (`u32` per k-pair) and bitcast the load
straight into the packed register: no conversion, half the bytes. Attacks the 19 % input load. Touches every consumer
of `xr`, including the decode path.

### S4 — LDS layout discipline
Measured penalties (section 2, row 5) say power-of-two strides cost up to 15×. Current `Xs[row][kpair]` has a
32-wide inner dimension. Pad to 33 and re-measure; this is nearly free to try.

### S5 — Split-K / Stream-K for the MoE shape
At ubatch 2048 the MoE is 26 expert work items of uneven row count. Distribute by work, and use a partials+combine
second kernel rather than atomics (**25.6× faster** for split-K combine, per the same profiling work).

### S6 — Attention: fix the register budget, then reuse K/V across two query rows
`p_attn` keeps eight heads of q in registers (64 VGPRs for q alone) and cannot fit a second query row. Redo the head
mapping so q lives in 32 registers or fewer, then stage K/V once for two rows. Measured opening: a grid-only split
gave **5.71 s vs 6.22 s (8 %)** but was undefined behaviour, so 8 % is the floor of what this restructure is worth,
not the ceiling. Do not widen the query tile without fixing the registers first.

### S7 — MoE rotate deduplication
`p_moe` rotates 36,864 gathered rows where only 2,048 distinct token rows exist — 9× duplicate work. Rotate once and
index through the row map. **0.3-0.4 s.**

### S8 — GDN scan
30 sequential layers, 447 ms. Modest and hardest to get right; last.

## 4. Order and expected trajectory

Estimates, to be replaced by measurements as each step lands:

| After | Prefill | tok/s | Confidence |
|---|---|---|---|
| today | 6.17 s | 1,164 | measured |
| S1 (A/B + new tiles) | ~4.0 s | ~1,800 | medium |
| S2 (accumulation structure) | ~3.6 s | ~2,000 | low |
| S3 (f16 activations) | ~3.2 s | ~2,250 | medium |
| S6 (attention) | ~2.5 s | ~2,850 | medium |
| S7 + S8 + S5 | ~2.1 s | ~3,400 | medium |
| S4 + tile tuning to 55 % of peak | ~1.8 s | ~4,000 | low |

Read the last row honestly: **4,000 needs every step to land near its upper estimate, and the GEMM to sustain 55-62 %
of measured peak.** There is no slack. If S1's A/B shows tiling freedom is worth less than 1.5×, 4,000 does not happen
on this card without changing the quantisation or the model, and that is a decision for the user, not the kernel.

## 5. Precision policy

`verify-check` compares argmax over 24 rows. That gate is too weak: two builds with identical f16 chain lengths
disagree on it purely by summation order (24/24 vs 22/24). Adopt a **KL gate against an f32 reference forward pass** on
3 prompts, target KL ≈ 0.0001, using `tools/sage-kl.py`. Until that exists, every f16-accumulation variant is
unjudgeable and the fast ones cannot be shipped.

## 6. Measurement protocol

- `tools/sage-prefill-bench.sh`, N ≥ 5, median and stdev. 0.06 % spread has been demonstrated; gains under ~1 % are
  not measurable this way and must not be claimed.
- One engine on the GPU. Two engines produce a fake 59 s prefill. `pgrep` first, every time.
- Every structural change: `cargo test --workspace` + KL gate, committed with its log entry.
- Binary A/B against a built baseline commit, never against a remembered number.

## 7. Dead ends — verified or measured, do not retry

| Idea | Why not |
|---|---|
| `v_dot2_f32_f16` inner loop | Not reachable from GLSL/SPIR-V; 0 instructions emitted (verified here) |
| wave64 workgroups | +5 % f32 / −4 % packed f16 (verified here) |
| f32 accumulation to dodge precision | 21.7 TFLOP/s ceiling vs 19.8 needed = 91 % of peak (verified here) |
| Wider GEMM tiles (>64 rows) | 128 rows measured 7.46 s vs 6.13 s, and 22/24 — register pressure (verified here) |
| >64 KiB LDS per workgroup | 72 KiB kills the process (verified here) |
| Power-of-two LDS strides | Up to 14.8× penalty (verified here) |
| Flush-cadence tuning of a single accumulator | Summation-order noise (L-016) |
| Adaptive ubatch from free-VRAM accounting | Does not predict the driver's cliff |
| int8/int4 requantisation of weights | Quality constraint: weights are EXL3 4.0 bpw by decision |
| MTP speculation | Verify row 15.9 ms vs decode 19-25 ms |
| Host-routing micro-optimisation | Zero: hides behind the GPU queue |
