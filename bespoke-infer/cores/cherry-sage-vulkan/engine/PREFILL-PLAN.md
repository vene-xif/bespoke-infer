# Prefill plan: 1,164 -> 4,000 tok/s

Written 2026-11-16. Every number in section 0 is measured on this machine. Numbers in section 2 come from published
measurement on the same silicon (Navi 21 / gfx1030) and are cited by section, because they decide the kernel design.

---

## 0. Where this stands

| Item | Measured |
|---|---|
| Prompt | 7,183 tokens (`SOURCE_MODEL_CARD.md`) |
| Prefill | **6.17 s = 1,164 tok/s** |
| Campaign start | 13.73 s = 523 tok/s (binary `e75240a`) |
| Tests | 52 passed, 0 failed |
| Gate | `verify-check` 24/24 rows identical |
| Decode | unchanged (82.8 t/s at 676 tokens of depth) |

Per-kernel share at 5.62 s (the last full profile, proportions carry):

| Kernel | Time | Share | Content |
|---|---|---|---|
| `p_gemm` | 937 ms | 17 % | dense projections: qkv, o, gdn in/out, shared expert |
| `p_moe_gemm_gu` | 1,071 ms | 19 % | MoE gate/up, 26 expert work items per layer |
| `p_moe_gemm_dn` | 532 ms | 9 % | MoE down |
| `p_attn` | 1,090 ms | 19 % | 10 full-attention layers, causal |
| `p_moe` | 764 ms | 13 % | elementwise rotate passes, 110k rows per layer-ubatch |
| `p_gdn` | 447 ms | 8 % | 30 GDN layers, sequential scan |
| `p_dense` | 229 ms | 4 % | shared expert, norm/residual |
| remainder | ~200 ms | 3 % | conv, rotate in/out, attention prep |

Ablation of the GEMM path only: multiply, barriers and store **68 %**, input load **19 %**, trellis decode **13 %**.

## 1. The target in hardware units

Linear FLOPs per prefill pass: **31.3 TFLOP** GEMM + **4.2 TFLOP** attention = **35.6 TFLOP**.
4,000 tok/s on 7,183 tokens = **1.80 s** = **19.8 TFLOP/s sustained**.

That is **43 % of the 46 TFLOP/s theoretical packed-fp16 peak**, and **52 % of the 38 TFLOP/s that
`v_dot2_f32_f16` actually measures** on this silicon. Attainable, with no slack: the 6.17 s today is
5.8 TFLOP/s effective, so the job is a 3.4× increase in delivered FLOP rate, not a 3.4× reduction in work.

Budget for 1.80 s, box by box:

| Box | Now | Target | Needs |
|---|---|---|---|
| GEMM path (dense + MoE) | 2.54 s | 1.00 s | 2.5× |
| Attention | 1.09 s | 0.30 s | 3.6× |
| Rotates + GDN + dense + misc | 1.64 s | 0.50 s | 3.3× |

## 2. Hardware facts that decide the design

From measured profiling of Navi 21 (`PROFILE-NAVI21.md`, `rdna2-v620-architecture-guide`). These are the
constraints the kernel has to be written to; several of them invalidate what I was planning.

1. **There is no matrix unit.** A GEMM is SIMD FMA, one instruction issue per SIMD32 per clock, and **no VOPD
   dual-issue** (that is RDNA3). Throughput is therefore issue rate × ops per instruction, nothing else.
2. **`v_dot2_f32_f16` measures 38.0 TFLOP/s and is the best issuer of all arithmetic instructions** (0.860
   instr/clk/SIMD, against 0.767 for `v_pk_fma_f16` and 0.754 for `v_fma_f32`). It accumulates in **f32**.
   This is the single most important fact for the current kernel: it delivers packed-f16 throughput with fp32
   accumulation, which is exactly the trade I have been faking with `ACC_FLUSH` and paying for in accuracy.
3. **wave64 is +36 % over wave32 on ALU-bound loops** (12.65 → 17.20 TFLOPS) and 0 % on memory-bound work.
   The GEMM inner loop is ALU-bound. The current kernel is 256 threads = 8 wave32 subgroups.
4. **Occupancy is set by VGPRs: 64 VGPRs → 16 waves/SIMD, 128 → 8 waves, 256 → 4.** At 256 threads/block a
   thread caps at 128 VGPRs, and a head_dim-256 attention kernel overruns that and fails to launch. This is
   why the 128-row GEMM tile lost: it pushed the accumulator set into fewer waves.
5. **64 KiB LDS per workgroup is a hard cap** (72 KiB fails to launch). Current usage is 24 KiB, so there is
   room, but tile sizing cannot be solved by asking for more shared memory.
6. **LDS bank conflicts cost ~linearly** (2-way 1.41×, 4-way 2.60×, 8-way 5.09×). Current `Xs[row][kpair]`
   with 32-wide inner dimension is a power-of-two stride.
7. **Dequantise-then-GEMM beats fused-dequant GEMM by ~3× at M ≥ 256 on this silicon.** Measured for Triton vs
   rocBLAS+dequant; the mechanism is general — a plain dense GEMM at prefill shapes is far better than a
   fused path that re-decodes weights per tile. This is the evidence for the rewrite below, and it is the same
   conclusion ExLlama reaches internally at large M.
8. **Widening tiles loses.** "Wider prefill query tiles (...) uniformly lose on gfx1030." Confirmed here: the
   128-row tile measured 7.46 s against 6.13 s.
9. **Kernel count is a first-order cost** in this class of engine: 2,553 small kernels per decode step cost 26 %
   GPU idle. Prefill dispatches 6 kernels × 40 layers × ubatches; fusion is worth pursuing, but after the FLOP
   rate is fixed.

## 2a. Verified on this card — two of the four claims fail

The section above came from a V620 (72 CU, 32 GB GDDR6). This card is a 6900 XT (80 CU, 16 GB, ~2.45 GHz). Measured
here with `cargo run --release --example micro -- 20000 1280` (8 independent chains, operands from push constants so
nothing folds, 5 timed dispatches, median):

| Kernel | wave | TFLOP/s | note |
|---|---|---:|---|
| scalar `v_fma_f32` | 32 | **21.7** | baseline |
| scalar `v_fma_f32` | 64 | **22.8** | +5 % |
| packed `v_pk_fma_f16` | 32 | **49.8** | |
| packed `v_pk_fma_f16` | 64 | **48.0** | −4 % |
| `dot(f16vec2, f16vec2)` | 32 | **33.8** | **compiles to packed FMA, not dot2** |

**Claim 1 — `v_dot2_f32_f16` at 38 TFLOP/s, best issuer: does not reproduce, and is unreachable from Vulkan GLSL.**
`RADV_DEBUG=asm` on the dot kernel shows **zero** `v_dot2_f32_f16` instructions; ACO lowers `dot()` to
`v_pk_fma_f16` plus a cross-lane `v_add_f16_sdwa`, at 33.8 TFLOP/s. The whole engine disassembly contains zero dot2
instructions. There is no GLSL or SPIR-V route to that opcode without HIP builtins or hand-written ISA.
**Consequence: S1 as written is dead.** It cannot retire the precision cliff, because the instruction it needs is not
reachable from this shader language.

**Claim 2 — wave64 is +36 % on ALU-bound loops: does not reproduce.** RADV honours the requested subgroup size
(the kernel reports its own `gl_SubgroupSize`: 32 → 32, 64 → 64). On this inner-loop shape wave64 is **+5 % on f32 and
−4 % on packed f16**. A wash. **S3 is dropped.**

**Claim 3 — packed f16 measures 49.8 TFLOP/s here, against 33.9 on the V620.** That is better than the published
figure and better than the 38 quoted for dot2. So the arithmetic ceiling is real and high: **the 19.8 TFLOP/s that
4,000 tok/s requires is 40 % of the measured packed-f16 rate.** The current engine delivers 5.8 TFLOP/s — **12 %** of
what this microbenchmark shows the silicon can do. The gap is kernel efficiency, not instruction choice.

**Claim 4 — dequantise-then-GEMM ~3× at M ≥ 256: still unverified here.** It was measured for Triton vs
rocBLAS+dequant, not for this engine's Vulkan path. Proxy evidence from the existing ablation: trellis decode is 13 %
of a 6.5 s pass, so decode elimination alone is bounded at 13 %. The 3× claim implies the win is in the *tiling freedom*
that decode-once unlocks, not the decode itself. **S2 must be built with an A/B that separates the two**, or it will
look like a failure at 13 % and be abandoned.

## 3. The steps, in order

Each step is one change, measured against the same 7,183-token prompt, gated on `verify-check` and the suite.
Estimated gains are estimates until measured; the point of the order is that each step makes the next one cheaper.

### S0 — Calibrate against llama.cpp before writing more kernel (half a day, no code)
Get a Q4-class GGUF of a comparable 30-35B A3B model and measure llama.cpp prefill on CHERRY, one engine, same
prompt length. This settles what an excellent kernel actually delivers on this card at this bpw, and it either
validates 4,000 as a target or moves it. Cheap, and it stops the next month of work from being aimed at a
number produced by a different machine or a different quant. **Do this first.**

### S1 — REVISED: f32 accumulation without `v_dot2_f32_f16`
**The original S1 is dead (2a): the opcode is unreachable from GLSL.** What survives is the requirement: f32-quality
accumulation at packed-f16 rate (49.8 TFLOP/s). Options, in order of preference:
(a) two-accumulator compensated f16 (split the k-reduction, sum in f32) — measured at 5.66 s and 22/24, needs a KL gate
to judge rather than argmax;
(b) `v_fma_mix_f32` (f16 product, f32 accumulate) — half the rate, ~22 TFLOP/s ceiling, but exact enough for anything;
(c) Dekker-style two-term split of the input, doubling work to 25 TFLOP/s effective.
The point of S2 is that a dense GEMM against a pre-decoded f16 scratch can afford (b) and still hit 19.8 TFLOP/s if it
runs at 90 % of peak. Decide after S2, not before.

### S1-old — Replace the f16 FMA chain with `v_dot2_f32_f16` (DEAD, see 2a)
Swap the inner loop's `HV2 fma` on f16 pairs for a dot2 with an f32 accumulator. Removes `ACC_FLUSH`, `acc16`,
`acc16b` and the whole precision-cliff family of problems in one move, and buys ~12 % issue rate at the same
time. Expected **+8-15 %** and it retires L-013/L-016. Risk: GLSL may not lower `dot(f16vec2, f16vec2)` to
`v_dot2_f32_f16` — verify with `RADV_DEBUG=asm` before believing the timing. Gate: KL against f32 reference.

### S2 — Dequantise once into a scratch, then a plain dense GEMM
Per layer, decode the active weight set once into an f16 VRAM scratch, then run a clean GEMM over it. For dense
projections the whole matrix fits (qkv 37.7 MB). For MoE, group experts (32 experts ≈ 200 MB) and decode per
group. Kills the 13 % decode immediately and unlocks the tiling in S3/S4, because the kernel no longer carries
the trellis registers. This is where the measured **~3×** lives. Expected **1.5-2.5×** on the 2.54 s GEMM path.
Risk: VRAM. 15.35 GiB card, 11 GiB of experts resident; the scratch must be budgeted against `pf_bytes`.

### S3 — DROPPED: wave64
Measured on this card at +5 % for f32 and −4 % for packed f16 (2a). Not worth a code path.

### S4 — Settle the register blocking against the occupancy table
Target **64 VGPRs = 16 waves**. That is 32 f32 accumulators per thread, so 8×4 outputs, not 8×8. Compare
8×4 at 16 waves against 8×8 at 8 waves explicitly; the hardware table says the wide-accumulator design is the
exception that can win, but only when the LDS traffic it saves is larger than the occupancy it costs.

### S5 — f16 global activations
`xr` is f32 in VRAM and converted to f16 on arrival in the kernel. Store it as packed f16 (one `u32` per k-pair),
so the load is one 32-bit fetch bitcast straight into the packed register: no conversion, half the bytes. Attacks
the 19 % input load. Risk: every consumer of `xr` changes layout, including the decode path.

### S6 — Split-K and work distribution for the MoE shape
At ubatch 2048 the MoE is 26 expert work items of uneven row counts — a wave-quantisation problem, not a
bandwidth one. Stream-K style distribution, or split-K with a partials+combine second kernel (**25.6× faster
than atomics** on this silicon). Expected a few percent, and it protects S2's gains from being eaten by tail
imbalance.

### S7 — Attention: two query rows per workgroup, K staged once
The current kernel keeps eight heads of q in registers (64 VGPRs for q alone) and cannot fit two query rows —
that is the documented gfx1030 failure mode. Fix the register budget first (S4's 64-VGPR discipline), then reuse
each K/V tile across two query rows. Expected **2-3×** on 1.09 s. Do not widen the query tile without fixing the
VDIET first; that is what failed at 22/24.

### S8 — MoE rotate deduplication
`p_moe` rotates 36,864 gathered rows where only 2,048 distinct token rows exist — 9× duplicate work. Rotate once
and have the GEMM index through the row map. Expected **0.3-0.4 s**.

### S9 — GDN scan
30 layers of a sequential scan, 447 ms. The per-layer scan is inherently serial in depth, but the state update can
carry more than one token per lane. Modest, and last, because it is the hardest to get right.

### S10 — Dispatch fusion
After the above, dispatch count (6 kernels × 40 layers × 4 ubatches ≈ 960 per prefill) becomes visible. Fuse the
per-layer elementwise chain into the kernels that consume it.

## 4. Precision policy — fix the gate before optimising against it

`verify-check` compares argmax over 24 rows. L-016 proved that is too weak: two builds with **identical** f16
chain lengths disagree (24/24 vs 22/24) on summation order alone. A gate that flips on ordering cannot certify a
kernel.

Adopt a KL gate against an f32 reference forward pass on 3 prompts, with the same target as the sparse work
(**KL ≈ 0.0001 full budget**). `tools/sage-kl.py` already exists. Cost: one session. It is the difference between
optimising against a number and guessing.

## 5. Measurement protocol

- `tools/sage-prefill-bench.sh`, N ≥ 5, report median and stdev; 0.06 % spread has been demonstrated, so any gain
  under ~1 % is not measurable this way and should not be claimed.
- One engine on the GPU. Two engines produce a fake 59 s prefill; `pgrep` first, every time.
- Every structural change: `cargo test --workspace` (52 tests) plus the KL gate, committed together with its log
  entry.
- Binary A/B against a built baseline commit, not against a remembered number.

## 6. Dead ends — do not spend time here

| Idea | Why not |
|---|---|
| `__builtin_nontemporal_load` to protect KV from weight eviction | No-op on gfx1030, measured |
| Keep KV resident in Infinity Cache | The weight stream evicts it; 7.8 % retention measured |
| Wider GEMM tiles by asking for more LDS | 64 KiB hard cap |
| Wider prefill tiles in general | Uniformly lose on gfx1030; reproduced here at 128 rows |
| Flush-cadence tuning of f16 accumulation | Summation-order noise, L-016 |
| Adaptive ubatch from free-VRAM accounting | Does not predict the driver's cliff; fixed 2048 |
| int8/int4 requantisation of weights | Quality constraint: weights are EXL3 4.0 bpw by decision |
| MTP speculation | Verify row 15.9 ms vs decode 19-25 ms |
| Host-routing micro-optimisation | Measured zero: it hides behind the GPU queue |

## 7. Expected trajectory

Cumulative estimates, to be replaced by measurements:

| After | Prefill | tok/s |
|---|---|---|
| today | 6.17 s | 1,164 |
| S1 | ~5.5 s | ~1,300 |
| S2 | ~4.0 s | ~1,800 |
| S3 + S4 | ~3.2 s | ~2,250 |
| S5 | ~3.0 s | ~2,400 |
| S7 | ~2.2 s | ~3,250 |
| S6 + S8 + S9 | ~1.9 s | ~3,800 |
| S10 | ~1.8 s | ~4,000 |

Every row is an estimate; the first two have hardware-measured evidence behind them, the later ones are arithmetic
on the measured shares and will move. The honest statement is that 4,000 needs all of S1-S9 to land near their
upper estimates, with no slack.
