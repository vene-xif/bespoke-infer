# Inkling 2 Mini speculative-verify roofline audit and optimization plan

**Date:** 2026-11-30  
**Target:** `cherry-inkling2-vulkan`, RX 6900 XT (`gfx1030`), RADV/ACO Mesa 26.0.8  
**Cases:** target verify `n=4` (`W=3`) and `n=8` (`W=7`), same-sequence `spec=2`, depth 0, `nout=n`, candidate/top-k path, default DFlash-2 drafter and QSA append  
**Inputs:** current working tree at `HEAD b3728f1` plus local changes; no repository file was edited and no GPU binary was run.

## 0. Decision first

The requested **90–95% whole-verify DRAM target is not supported by the current graph**.

| case | current | exact all-in ideal floor @502 GB/s | time at 95% of 502 GB/s | current efficiency | excess over 95% target |
|---|---:|---:|---:|---:|---:|
| `n=4`, W3 | 34.4 ms | 13.095703 ms | 13.784950 ms | 38.07% | **20.615050 ms** |
| `n=8`, W7 | 36.4 ms | 20.247008 ms | 21.312640 ms | 55.62% | **15.087360 ms** |

At the measured 507 GB/s streaming rate the ideal floors are 12.966554 / 20.047333 ms and the 95% targets are 13.649004 / 21.102456 ms. Current effective bandwidth is only **191.1 / 279.2 GB/s**.

The byte floor is not the main uncertainty: it is computed exactly from the GGUF and visit schedule. The uncertainty is which tuned dense kernel runs and where the remaining latency sits. The top-5 plan below is worth an estimated **4.05 / 6.30 ms** at its planning points, leaving roughly **30.35 / 30.10 ms**. Even its optimistic envelope leaves 28.8 / 28.1 ms. A further graph/scheduler redesign, not another local GEMM knob, is required to approach 90%.

### Corrections to the premises

1. **The model has 128 experts, not 64.** `Hp::from_gguf` pins `n_exp=128`, `top_k=8` (`model.rs:64-99`). Thus `n=4/8` produce 32/64 routed pairs over 128 experts.
2. **`output.weight` is 201024 × 2304 Q5_K, not 131072 × 2304.** It is 318,422,016 B (303.670898 MiB), 1,584 B/row. The used vocabulary is 200,058; 201,024 is the padded row count.
3. **Depth 0 has no historical KV reads.** `attn3` clamps `k1=min(pos+1,k0+ck)` (`attn3.comp:117-121`), so rows at positions 0..n-1 read only the in-batch planes. The familiar 80 MiB SWA-ring read applies at depth, not to an empty depth-0 verify.
4. **`RADV_DEBUG=shaderstats` is not an offline shader compiler.** It is emitted by RADV during pipeline creation. `glslc`/`spirv-opt` are CPU-only but do not invoke ACO; setting `RADV_DEBUG=shaderstats` on `glslc` produced zero statistics. True ACO stats require a RADV device/pipeline and were therefore not run under the zero-GPU constraint. Existing recorded stats are cited separately, not presented as new measurements.

## 1. Exact byte floor

### 1.1 Method

- Parsed the target GGUF tensor table read-only: 744 tensors, 11,651,330,816 tensor bytes.
- Used GGUF type block sizes from `sdk/weights/src/gguf.rs`: Q8_0 32/34, Q4_K 256/144, Q5_K 256/176, Q6_K 256/210, IQ2_XXS 256/66, IQ2_XS 256/74, IQ2_S 256/82, IQ3_XXS 256/98, IQ4_NL 32/18, NVFP4 64/36.
- Used the actual 48 visits: physical 0..23 once, physical 6..17 three times; 8 full-attention and 40 SWA visits (`engine.rs:1140-1155`).
- Dense tensors are counted once per visit, hence once across all verify rows. The head is counted once for `nout=n`.
- Expert expectation assumes independent uniform routing over 128 experts. For `m=n*8` pairs:

  `E[unique] = 128 * (1 - (127/128)^m)`

  This gives **28.411311868** unique experts at `n=4` and **50.516353095** at `n=8`.

- `MAXR=4` item splitting adds almost nothing in expectation: `E[items] = 28.411941036 / 50.535715017`. The sampled selftest values 30/49 items are ordinary routing variation, not a structural ceiling.

### 1.2 Common weight traffic, exact

| component | bytes |
|---|---:|
| dense q/k/v/o | 908,218,368 |
| rel/gate/sink/full-layer dynamic conv projections | 395,327,232 |
| loop controls (`ctrl_down`, gain, forget; 24 message visits) | 226,492,416 |
| MoE router weights | 56,623,104 |
| conv weights, norms, mix queries, bias/clip tables, router biases, globals | 11,913,216 |
| `output.weight` | 318,422,016 |
| **common total** | **1,916,996,352** |
| DFlash-2 context-injection weights (`fc`, hidden norm, five K/V projections + K norms) | 38,202,880 |
| shallow QSA append weights (eight `wk` + norms; no `wq` at depth 0) | 4,722,688 |
| **common total including mandatory verify-side drafter/QSA work** | **1,959,921,920** |

The DFlash-2 injection is part of the verify command buffer (`dspark.rs:614-642`): 23 compute dispatches. It is not the separate eight-row draft pass.

### 1.3 MoE and total floors

One routed pick across all 48 visits costs:

| family | bytes per pick across visits |
|---|---:|
| gate_up, all IQ2/IQ3 formats | 90,740,736 |
| down, all NVFP4/IQ4_NL formats | 71,663,616 |

| case / path | gate_up bytes | down bytes | total bytes | floor @502 | floor @507 |
|---|---:|---:|---:|---:|---:|
| n4, no dedup | 2,903,703,552 | 2,293,235,712 | 7,156,861,440 | 14.256696 ms | 14.116098 ms |
| n4, **current default**: GU per-pair, NVFP4 down dedup | 2,903,703,552 | 2,057,488,874 | **6,921,114,716** | **13.787081 ms** | **13.651114 ms** |
| n4, **ideal both families dedup** | 2,578,063,350 | 2,036,057,344 | **6,574,042,841** | **13.095703 ms** | **12.966554 ms** |
| n8, no dedup | 5,807,407,104 | 4,586,471,424 | 12,353,800,960 | 24.609165 ms | 24.366471 ms |
| n8, **current default** | 5,807,407,104 | 3,700,708,438 | **11,468,038,176** | **22.844698 ms** | **22.619405 ms** |
| n8, **ideal both families dedup** | 4,583,891,060 | 3,620,184,530 | **10,163,997,914** | **20.247008 ms** | **20.047333 ms** |

Decimal MB/GB are used throughout.

The current-default row reflects `engine.rs:3189-3229`: GU stays on per-pair `mmv6` unless the opt-in is enabled; NVFP4 down uses `mmv6_moe_dedup`; four IQ4_NL down visits stay per-pair.

### 1.4 KV and scratch at depth 0

There is no old pool/ring traffic at depth 0. The exact in-batch memory-system traffic is:

| case | `attn3` batch-KV reads | `kvq` + tail/ring writes | total batch KV |
|---|---:|---:|---:|
| n4 | 1,966,080 | 1,572,864 | 3,538,944 |
| n8 | 7,077,888 | 3,145,728 | 10,223,616 |

Add DFlash-2 ring writes of 43,520 / 87,040 B and QSA tail writes of 294,912 / 589,824 B. Even if every byte is charged to DRAM, the all-in floor rises only to **6.577920217 / 10.174898394 GB**, or 13.103427 / 20.268722 ms @502. Most of this scratch should be Infinity-Cache/L2 resident, so the weight-only rows are the honest lower bound.

At depth, full-slot KVarN and SWA reads must be added. For the documented `kvarn_hi` recipe, sealed full-KV traffic is 11,520 B/token across the eight slots, plus exact f16 sink/seal-lag rows; each SWA row adds up to 40 × 1024 × 4096 B. QSA replaces most deep full-slot reads with exact selected-block gathers. This does not change the depth-0 conclusion.

### 1.5 Exact FLOP check

Linear work is `2*K*N`; dequantization and nonlinear work are additional and are not hidden in these numbers.

| quantity | n4 | n8 |
|---|---:|---:|
| target linear FLOPs including head | 39.068762112 GFLOP | 78.137524224 GFLOP |
| depth-0 attention FLOPs | 0.005898240 GFLOP | 0.021233664 GFLOP |
| total | **39.074660352 GFLOP** | **78.158757888 GFLOP** |
| FP32 time @23.04 TFLOPS | **1.695949 ms** | **3.392307 ms** |
| arithmetic intensity vs ideal weight floor | 5.94 FLOP/B | 7.69 FLOP/B |

The FP32 crossover is `23.04e12 / 507e9 = 45.45 FLOP/B`. Verify remains bandwidth-bound by **7.6× / 5.9×** even before charging IQ/NVFP4 decode overhead. MoE dedup removes bytes and duplicate dequantization, not the per-pair FLOPs.

## 2. Exact dispatch inventory

Assumptions: one same-sequence `spec=2` run, `nout=n`, default QSA and DFlash-2, default fused SiTU/KV-conv/mix-conv/down-dedup, no device handoff, no profiling/debug fills, depth 0.

| kernel / command | n4 | n8 | notes |
|---|---:|---:|---|
| dense q/k/v/o/rel/gate/sink + full-layer kdyn/vdyn | 304 | 304 | 48×6 + 8×2; tuned family per tensor |
| `mix_a` / `mix_a_conv` | 97 | 97 | 91 fused, 6 plain after tap/bank flushes |
| `mix_b` | 97 | 97 | includes final depth mix |
| plain `conv` | 6 | 6 | pending post-FFN conv flushed at slots 4/5/17/28/35/46 |
| `conv_kv_fused` | 48 | 48 | one K+V dispatch per visit |
| `qkvr` | 48 | 48 | q/k/v/r clip/norm/position work |
| `reltab` | 48 | 48 | non-prefill path |
| `kvq` | 48 | 48 | writes batch planes |
| `kv_tail` | 8 | 8 | KVarN full slots |
| `attn3` indirect | 48 | 48 | one shallow chunk per visit |
| `kv_commit` | 40 | 40 | SWA rings |
| `attn_merge` | 48 | 48 | wave32 pipeline |
| router GEMV (`mmv` in persisted choices) | 48 | 48 | F32 128×2304 |
| `router_dedup` | 48 | 48 | routing + unique-expert worklist |
| gate_up `mmv6` SITU=1 | 48 | 48 | all IQ2/IQ3 visits; opt-in replaces 29 IQ3 visits |
| down `mmv6_moe_dedup` | 44 | 44 | NVFP4 visits |
| down `mmv6` | 4 | 4 | IQ4_NL visits |
| control pre / `ctrl_down_ks8` / `ctrl_post_w4` / norm | 48 each | 48 each | 192 total |
| initial + layer-0 extra `rmsnorm` | 2 | 2 | other norms are folded |
| shallow QSA `qsa_k` append | 24 | 24 | KBs/KBf/KT × 8 full visits; no qsa_q/score/select/gather at depth 0 |
| `gather` | 1 | 1 | n output rows |
| head | 1 | 1 | family tuned; head weights counted once |
| `topk` stages 0/1 | 2 | 2 | exact top-32 |
| guarded `conv_rewind` | 1 | 1 | shader exits when no rewind is required |
| DFlash-2 context injection | 23 | 23 | mix + fc + norm + 5×(K,V,norm/rope K,V) |
| **compute dispatches** | **1,278** | **1,278** | same count at n4/n8 |
| copy commands | 19 | 19 | 8 block saves + 7 bank/prelude/restore + 4 taps |

`mmv7_moe`, `moe_route_dec`, standalone `situ`, `softcap`, and `mmv6_dedup_gate_up` do **not** run in the default verify path. The grouped MoE exemption is explicit at `engine.rs:3078-3085`.

## 3. Dense q/k/v/o and head: what actually runs

### 3.1 Forced facts

- Dense `nb=4/8` never uses `mmv6`; the tuner only adds `mmv6` for `nb==1` or MoE (`tune.rs:183-190`).
- Dense choices are `mmv`, `mmv3`, or `mmv7` (`engine.rs:1595-1641`). `mmv7` supports F32/BF16/Q8_0/Q4_K/Q5_K/Q6_K and, from candidate version 21, IQ4_NL (`gpu.rs:673-683`, `tune.rs:221-233`).
- `mmv7` reads/dequantizes a weight group once and dots every active row. Its per-row reduction is not `mmv6`'s group accumulation order; that is why grouped MoE is forbidden for `spec=2`, while dense `mmv7` has passed the gfx1030 batch-invariance campaign.
- The local v21 tune cache currently contains only `nb=1` dense/MoE keys, no `nb=4/8` dense or head keys. Therefore a zero-GPU audit cannot honestly name the *current* tuned family for every verify tensor. The table below is the last persisted v20 evidence, not a claim about an unrun v21 retune.

### 3.2 Last persisted v20 choices

| tensor family | visits | nb4 | nb8 |
|---|---:|---|---|
| q Q8_0 | 30 | `mmv7 4002` | `mmv7 4002` |
| q Q6_K | 12 | `mmv` | `mmv` |
| q Q5_K/Q4_K | 6 | `mmv7 4002` | `mmv7 4002` |
| gate Q8_0/Q5_K | 47 | `mmv7 4002` | `mmv7 4002` |
| gate Q6_K | 1 | `mmv` | `mmv` |
| k Q8_0 | 42 | `mmv` | `mmv` |
| k Q6_K | 3 | `mmv7 4004` | `mmv3 R4` |
| k Q5_K | 3 | `mmv3 R4` | `mmv3 R4` |
| v Q8_0 | 44 | `mmv` | `mmv` |
| v Q6_K | 4 | `mmv7 4004` | `mmv3 R4` |
| o Q8_0/Q6_K | 48 | `mmv7` | `mmv` |
| rel / sink / router | 48 each | `mmv` | `mmv` |
| head Q5_K | 1 | `mmv7 4002` | `mmv7 4004` |

So `mmv7` is definitely used for large q/gate/head shapes in the last cache, but **not universally for Q8_0/Q6_K k/v/o**. The tuner rejected it for several small or barrier-heavy shapes.

### 3.3 Is it hitting 450+ GB/s?

**No repository measurement establishes 450+ GB/s for Q8_0/Q6_K `mmv7` at nb4/8.** The only relevant recorded `mmv7` bandwidth is the Q5_K head at nb4: **433.0 GB/s** (`kernel-kb/hardware/gfx1030/membw_and_matvec_baseline.md:20-28`). That is below 450 and is a warm-cache head result, not a Q8/Q6 result.

Exact dispatch-time targets at 450 GB/s:

| tensor | bytes | time @450 GB/s |
|---|---:|---:|
| q Q8_0, 3072×2304 | 7,520,256 | 16.712 µs |
| q Q6_K | 5,806,080 | 12.902 µs |
| k/v Q8_0, 1024×2304 | 2,506,752 | 5.571 µs |
| o Q8_0, 2304×3072 | 7,520,256 | 16.712 µs |
| o Q6_K | 5,806,080 | 12.902 µs |
| head Q5_K | 318,422,016 | 707.604 µs |

At 502/507 GB/s the head floor is 634.307/628.051 µs. The recorded 433 GB/s nb4 head is ~735 µs, leaving only ~28 µs to 450 and ~101 µs to 502.

Static `mmv7` costs explain many tuner rejections:

- Non-IQ4 formats stage `NB*136` vec2 values: 4,352 B at nb4, 8,704 B at nb8.
- IQ4_NL double-buffers that staging: 8,704 / 17,408 B, but needs only one staging barrier per chunk after its initial codebook barrier.
- Non-IQ4 formats pay **two barriers per 256-weight chunk**: 8 barriers for K=1024, 18 for K=2304, 24 for K=3072.
- Waves/WG changes grouping, not total row waves: q has 384 waves, o 288, k/v 128. Simply lowering WAVES is the already-rejected wave-floor idea.
- IQ4_NL only joined the candidate set in v21. There is no v21 nb4/8 timing evidence, so “starved like IQ4_NL” is not a measured diagnosis. It is a testable hypothesis, not a fact.

## 4. Why `CHERRY_MOE_DEDUP_GU=1` regressed

Observed A/B: W3 **24.5 → 28.0 ms** (+3.5 ms), W7 **37.1 → 42.6 ms** (+5.5 ms).

### 4.1 Exact savings ceiling is far too small to explain a win

The engine enables dedup GU only for `fmt==9` IQ3_XXS (`engine.rs:3189`), i.e. **29 of 48 visits**. Across those visits one expert pick is 58,931,712 B.

| case | maximum IQ3-only bytes removed | equivalent @502 GB/s | observed regression | net even if every saved byte were DRAM |
|---|---:|---:|---:|---:|
| n4 | 211,487,535 B | 0.421290 ms | 3.5 ms | **−3.078710 ms** |
| n8 | 794,614,396 B | 1.582897 ms | 5.5 ms | **−3.917103 ms** |

The regression is therefore **not a bandwidth-dedup failure**. It is kernel/graph overhead or cache/scheduling behavior. Extending exact batching to all GU formats raises the ceiling to 325,640,202 B (0.648686 ms) / 1,223,516,044 B (2.437283 ms), but still cannot excuse a 3.5/5.5 ms regression.

### 4.2 Static causes in the current implementation

1. **The A/B changes more than dedup.** Default v21 situ choices are `3408` for IQ2_* (UNR=1, WAVES=8) and `3402` for IQ3 (UNR=1, WAVES=2). Dedup GU hardcodes WAVES=4 and UNR=0 (`engine.rs:88-93,2049-2054`). The cold microbench already measured IQ3 UNR=0 at 0.97–0.98× UNR=1.
2. **Indirect dispatch and worklist overhead.** `mmv6_dedup_gate_up` uses `dispatch_indirect`; `router_dedup` serializes table construction in its closing WG. The direct default GU path has neither.
3. **The worklist rank loop is O(pairs²).** `router_dedup.comp:122-126` compares every pair with all preceding pairs: 496 comparisons at n4 and 2,016 at n8 per visit, in one closing WG.
4. **Inactive pair reductions were not actually eliminated.** The dot body is pair-count specialized, but `mmv6_moe_dedup.comp:224-230` still runs reduction, mate shuffle, and epilogue loops to `MAXR`, not `PAIR_N`. The file header’s “zero subgroup reductions” claim is broader than the code.
5. **Large monolithic SPIR-V.** Eight pair-count bodies are instantiated. CPU specialization left 1,035,520 B / 49,619 SPIR-V instructions for every tested GU/down variant. ACO can remove some unreachable code, but the uniform `pair_count` if-chain and instruction-cache footprint remain.
6. **Duplicate routes already hit Infinity Cache in the default path.** At n4 the per-visit GU working set is roughly 58–61 MB, below the 128 MB cache; at n8 it is roughly 116–121 MB. The default kernel can avoid many DRAM rereads even without an explicit worklist.

### 4.3 Fix direction

Do **not** enable the current GU arm. Replace it with an exact batched-expert path:

- Preserve `mmv6`’s per-pair `group_dot` sequence and 4/2/1 reductions. Do not reuse `mmv7`’s 256-wide chunk summation.
- Use `moe_route_dec`’s existing per-expert items, or make `router_dedup` use parallel histogram/scatter. Pair order within an expert does not affect any output because pairs write disjoint rows.
- Dispatch a fixed `(gx,64,1)` grid and early-exit `it >= items[0]`; the shader already has that guard. This removes the indirect-command barrier and setup from both GU and down.
- Move reduction/epilogue loops to the compile-time `PAIR_N` body.
- Match the tuned per-format WAVES/UNR instead of the hardcoded 4/0.
- Extend beyond IQ3 only after bit-exact fixtures for IQ2_XXS/IQ2_XS/IQ2_S.

## 5. Ranked top-5 optimization plan

Latency ranges below are **engineering estimates**, not measurements. Byte savings and dispatch/barrier counts are exact. Planning points are used in the cumulative table.

| rank | change | exact mechanism | estimated saving n4 / n8 |
|---:|---|---|---:|
| **1** | **Row-parallel `mix_a_conv` for verify** | Today 91 fused phase-1 calls use only 9 WGs and loop all n rows with a barrier per row (`mix_a_conv.comp:75-95`). Map WG to `(row,slice)`: 9 → 36/72 WGs; one row per WG; only row 0 captures/commits state. Removes 273/637 row barriers. | **1.0–2.0 / 1.8–3.5 ms**; point 1.5 / 2.6 |
| **2** | **Exact batched-expert GU, replacing current dedup arm** | Keep `mmv6` arithmetic; parallel worklist; direct fixed grid; `PAIR_N` epilogue; tuned WAVES/UNR. IQ3-only ceiling 0.421/1.583 ms; all-format ceiling 0.649/2.437 ms. | **0.3–0.6 / 1.0–1.8 ms**; point 0.45 / 1.30 |
| **3** | **Repair dense `mmv7` and add consumer-folded K-split for q/gate/o** | Remove redundant non-IQ4 staging barriers; benchmark cold/interleaved nb4/8; split K only where it raises active waves, sum slices in `qkvr`/`reltab`/`attn_merge`/post-conv, not a standalone reduction. Keep a common slice order for W0 and verify. | **0.6–1.2 / 0.6–1.2 ms**; point 0.9 / 0.9 |
| **4** | **Parallel router top-8 and O(pairs) worklist** | Replace each lane’s 128-entry rank scan with exact `subgroupMax` + ballot selection and index tie-break; replace O(pairs²) list ranking with histogram/scatter; direct-grid dedup consumers. | **0.5–1.0 / 0.5–1.0 ms**; point 0.7 / 0.9 |
| **5** | **Verify graph hygiene: copy epochs, rewind CB variant, projection packing** | Batch the 19 copy commands where safe; record rewind/no-rewind variants so a no-op does not launch 7,488 empty WGs at `nres=2`; retain/measure projection uber only with format branches hoisted; replace blanket barriers with proven dependency epochs. | **0.3–0.8 / 0.3–0.8 ms**; point 0.5 / 0.6 |

### Cumulative planning result

| state | n4 ms | n8 ms | efficiency vs ideal @502 |
|---|---:|---:|---:|
| current | 34.4 | 36.4 | 38.1% / 55.6% |
| after #1 | 32.9 | 33.8 | 39.8% / 59.9% |
| after #2 | 32.45 | 32.5 | 40.4% / 62.3% |
| after #3 | 31.55 | 31.6 | 41.5% / 64.1% |
| after #4 | 30.85 | 30.7 | 42.5% / 66.0% |
| after #5 | **30.35** | **30.10** | **43.2% / 67.3%** |
| 90% target | 14.551 | 22.497 | 90% |
| 95% target | 13.785 | 21.313 | 95% |

Even the optimistic end of every range gives only 28.8 / 28.1 ms. **Additional savings required after the planning point: 16.57 ms (n4) and 8.79 ms (n8).** Those savings are not credibly available from the listed local kernel changes. Closing them requires reducing the 1,278-dispatch/blanket-barrier graph itself: multi-operation layer kernels with explicit resource lifetimes, a verify-specific row-parallel schedule, and removal of serial dependency epochs. That is a separate graph project and must be measured before anyone promises 90–95%.

## 6. CPU-only compiler audit performed

No GPU process, engine binary, selftest, benchmark, `vulkaninfo`, or device enumeration was run.

Performed:

- `glslc -O --target-env=vulkan1.3` on `mmv7.comp`, `mmv6_moe_dedup.comp`, `router_dedup.comp`.
- `spirv-val --target-env vulkan1.3 --scalar-block-layout` on all three base modules.
- Frozen and validated **85 specializations**: Q8_0/Q6_K K=1024/2304/3072 × nb4/8 × waves 1/2/4/8/16; IQ4_NL K=2304/4096/6912/9216 × nb8 × waves 1/2/4/8/16; dedup GU WAVES=4/8 × UNR=0/1; dedup NVFP4 down.
- All 85 passed SPIR-V validation.
- `RADV_DEBUG=shaderstats glslc ...` emitted 0 bytes, confirming that this front end does not run ACO.

Existing GPU-recorded shaderstats, not newly measured here: `mmv6_moe_dedup` has **0 spills / 0 scratch**, **120 VGPRs IQ3**, **64 VGPRs NVFP4** (`kernel-kb/records/2026-11-29_mmv6-moe-dedup-paircount-specialization_attempt02.md`). New ACO stats remain a required follow-up on a GPU-enabled worker.

## 7. Required gates before adopting any item

1. Raw GU/down/output bit comparison against per-row `mmv6`, including all 64 pairs on one expert, all unique, tied routes, non-unit scales, every format, and n=1/2/4/8.
2. `spec-check --widths 0..7` at short and deep contexts: zero committed-token mismatches. A token-stream pass alone is insufficient; compare raw tensors first.
3. `AUX_NO_REPLAY=1 AUX_PROF=1` for every arm sweep. The replay cache otherwise measures the first recorded arm.
4. Cold, rotating >192 MiB expert buffers for MoE claims; hot two-expert buffers produced the earlier false 1.00× result.
5. End-to-end same-text W3/W7 A/B, medians over at least 16 steps, clock/thermal state recorded. Keep only a ≥0.30 ms whole-verify win.
6. Report achieved GB/s against the exact bytes above, not nominal tensor size or cached bandwidth.

## 8. Bottom line

- Exact ideal floor: **6.574043 GB (n4)** and **10.163998 GB (n8)**, including mandatory DFlash-2 injection and shallow QSA weights.
- Current 34.4/36.4 ms is **20.62/15.09 ms above** the 95%-of-502-GB/s target.
- `mmv7` is not proven to hit 450+ GB/s on Q8_0/Q6_K nb4/8; the only recorded batched head result is 433 GB/s.
- `CHERRY_MOE_DEDUP_GU=1` can save at most 0.42/1.58 ms on the IQ3-only visits it touches, so its +3.5/+5.5 ms regression is overhead, not insufficient dedup ratio.
- The first real verify-specific lever is the 9-WG, row-serial `mix_a_conv`, followed by an exact batched-expert kernel and dense K-split. The top-5 plan is worthwhile, but an honest 90–95% whole-verify promise requires a broader graph redesign.
