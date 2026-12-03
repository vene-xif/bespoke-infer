# Secondary Workplan: Nib → `cherry-inkling2-vulkan` on RX 6900 XT

**Date:** 2026-11-29  
**Target:** `bespoke-infer/cores/cherry-inkling2-vulkan/engine/`, gfx1030 / RDNA2 / Mesa RADV / Vulkan  
**Nib snapshot:** `930d82ba93a5419cec05d7fae3d226fa4e19cf26` (`main`, 2026-11-28T11:19:56Z, v0.4.0)  
**Research mode:** strictly read-only. No GPU, Cargo, build, benchmark, or Git write/command was run. Nib source was fetched with `curl` from `raw.githubusercontent.com/Chromadera/nib/main/...`.

> **Bottom line:** Nib is a Wave32 HIP engine explicitly restricted to RDNA3/RDNA4. No kernel is a drop-in port. The valuable transfers are the *mechanisms*: exact m-row weight reuse, DSpark shortlist/head folding, confidence-gated verify width, MoE epilogue fusion, aligned IQ SoA, redundant-but-cached router normalization, GPU full-vocabulary sampling, and a few attention/vision scheduling tricks. WMMA, FP8, HIP coherence asm, fixed Wave32 lane maps, and HIP occupancy/VGPR controls are not portable.
>
> **Correctness prerequisite:** the existing QSA speculative path still has a known W=0↔W=3 drift at 2,040/32k positions (`L-024d/L-024e`). Fix or explicitly fence that before claiming lossless deep speculation or stacking wider/adaptive MTP on it.

---

## 1. Local baseline and the portability boundary

### 1.1 What Cherry already has

| Area | Current Cherry implementation | Consequence for this plan |
|---|---|---|
| Device execution | `Gpu::pipe` forces `required_subgroup_size(64)` on this RADV/NAVI21 device; the KB records 64-lane subgroups, four per 256-thread WG | Every Nib Wave32 lane map, 32-lane reduction, 1024-thread layout, and grid geometry must be redesigned, not translated mechanically |
| Weights | Raw GGUF blocks; `mmv6` lane-per-32-weight-group; IQ3_XXS gate/up; IQ4_NL/NVFP4 down; codebooks in LDS or cache | Nib's SoA repack is a real format change, not a shader-only edit |
| Measured substrate | 507.1 GB/s streaming read; 491.8 GB/s Q5_K head; cached small tensors can exceed DRAM speed through Infinity Cache | Layout/instruction-count wins matter only where the current kernel is below the measured roofline |
| Decode | One replayed command buffer per shape; `mmv6`/`mmv7`; fused router, control post, norm batching, softcap, top-32 | Static graphs are already present in Vulkan form; do not add a second graph convention |
| Speculation | Stock DSpark chain drafter, fixed default W=3; greedy device handoff; sampled `spec_accept`; verify runs per-row ungrouped MoE for bit fidelity | Exact batching must preserve the solo reduction order; the prior `MOE7` rejection is not a rejection of Nib's exact variant |
| Attention | `attn3` key-per-thread + page-plane V addressing; `attn_merge`; trained QSA compact gather; D-UNION for 2–4 same-sequence verify rows | Nib's training-free Quest is not a replacement for QSA; only scheduling/epilogue ideas transfer |
| KV | Elastic paged pool, host-RAM pool, KVarN tiles/tail/seal machinery, checkpoints and rollback | Nib's rollback is conceptually relevant, but Cherry already has more format-specific state machinery |
| Vision | RAM-resident streamed ViT weights; scratch aliased onto idle text buffers; QKV bias+RoPE already fused; image embedding disk cache and image-span-aware prefix reuse | Nib's transient arena is not an upgrade; GPU positional embedding and a wider cache identity are |
| Sampling | Device top-32 + host SDK sampler; full-logit host fallback when candidates are not exact | Nib's GPU full-vocab sampler is a genuine missing capability |

Sources: local `engine/SPEC.md` D1–D10; `engine/src/gpu.rs:192-234,414-419`; `kernel-kb/hardware/gfx1030/{membw_and_matvec_baseline,subgroups}.md`; `engine/src/dspark.rs`; `engine/src/engine.rs`; `src/serve.rs`; `engine/src/vision.rs`.

### 1.2 Requested-file portability matrix

| Nib source | Portable mechanism | RDNA2/Vulkan verdict |
|---|---|---|
| `repack_iq.hip` + `include/iq_{types,dequant_device}.h` | 16-byte-aligned primary IQ planes; separated `d`; direct field loads; lossless repack | **Portable algorithm.** Requires a generated layout version and migration of every reader. No WMMA involved |
| `kernels_moe_iq.hip` | Decode gate/up+SiTU; down+weighted sum+post-conv; unique-expert verify with one dequant per weight group | **Decode/verify portable after Wave64 redesign.** Grouped FP16 WMMA prefill is not |
| `kernels_decode_fused.hip` | Mix/control/QKV/norm/router fusion boundaries; load hoisting; exact per-row verify bodies | **Mechanisms portable.** RDNA3 cache fences and co-resident spin barriers are not |
| `kernels_step7h_fused.hip` | MoE two-phase epilogues; redundant mix/RMSNorm in every router block; register load rings | **Epilogues and B-v3 idea portable.** Single-launch global-barrier MoE and VGPR pins are not recommended |
| `kernels_step7i_fused.hip` | WO+B / WO+C boundaries; mix+QKV+prep; A+QKV+prep; optional fdot2 template | **Fusion boundaries portable.** Spin grids, Wave32 maps, and fdot2 intrinsic are not directly portable |
| `kernels_step7j_fdot2.hip` | Half2 activation staging; exact int8→half conversion; same block/reduction order; m-row head | **Algorithm portable; HIP codegen blocked.** gfx1030 has `v_dot2_f32_f16`, but Cherry's ACO/GLSL attempt emitted zero packed dots |
| `kernels_verify_batch.hip` | m-row dense GEMV; expert dedup; one weight read for all rows; exact fixed-order combine | **High-value portable target**, provided the output is bit-identical to solo decode |
| `kernels_mtp_verify.hip` | GPU top-256 + full-vocab max/sum; Philox Gumbel-max residual/bonus sampler | **Portable.** Semantics must match Cherry's sampler and constraints |
| `dspark_mtp.cpp` + `kernels_dspark_mtp.hip` | 32,834-token shortlist; context-token rows; fold hidden output into head; confidence per draft step | **Portable and high ROI.** FP64 fold and BF16 rounding are implementation choices, not requirements |
| `kernels_fa_decode_v4.hip` | Log2-domain softmax; Q in LDS; bias-folded KV; last-CTA split combine; fused score+selection | **Scheduling ideas portable.** fdot2 and RDNA3 cache policy are not; QSA remains Cherry's selector |
| `kernels_sparse_global.hip` | Compact Q4/Q8 min/max metadata; q+/q− Quest scoring; deterministic radix top-K | **Metadata/radix portable.** Decode Quest was already rejected locally; exact prefill scoring is research-only without WMMA |
| `kernels_vision.hip` / `vision_encoder.cpp` | Fused patch+position+CLS; transient liveness arena | **Patch/position fusion portable. WMMA vision is not.** Cherry already has the stronger zero-extra-VRAM scratch strategy |
| `scripts/spill_audit.sh` | Fail CI on register spills, private segment, or hollow kernel stubs | **Principle portable; script is HIP-specific.** Build a RADV/ACO/SPIR-V equivalent |

---

## 2. Deep answers to the requested questions

### 2.1 IQ repacking: what Nib actually changes

Nib's primary plane `p0` is 16-byte aligned per quant block; `p1` is secondary metadata; `d` is a separate half plane. The layouts are explicit in [N1].

| Format | Raw GGUF block | Nib `p0` | Nib `p1` | Nib `d` |
|---|---:|---|---|---|
| IQ3_XXS | 98 B: `d[2] + qs[64] + aux[32]` | 96 B: `qs[64] + scales/signs[32]` | — | 1 half/block |
| IQ3_S | 110 B: `d[2] + qs[64] + qh[8] + signs[32] + scales[4]` | 96 B: `qs[64] + signs[32]` | 12 B: `qh[8] + scales[4]` | 1 half/block |
| IQ2_XXS | 66 B | 64 B `qs` | — | half |
| IQ2_XS | 74 B | 64 B `qs` | 8 B scales | half |
| IQ2_S | 82 B | 80 B `qs+qh+scales` | — | half |

`repack_iq_blocks_kernel` is one thread per block. It copies `d`, then rearranges fields; IQ3_S uses an explicit branch because its raw field order is not a simple prefix/suffix split. The destination block strides are fixed and the primary plane is 16 B aligned.

**Effect on Cherry's `u32h` funnel:** Cherry's `mmv6.comp`/`mmv7.comp` implement `u32h(a)` as two `u16` buffer-reference loads plus shift/or. IQ3_XXS currently needs this for two packed grid-index words and the 32-bit sign/scale auxiliary field. Nib removes the *auxiliary funnel*: IQ3_XXS `aux32` is an aligned `uint32_t` at `p0+64`; IQ3_S's high bits/scales come from `p1` byte loads. IQ3 grid indices become direct byte loads in Nib's generic dequantizer.

**Important correction:** Nib does **not** eliminate the two codebook lookups per eight weights. IQ3_XXS still loads `iq3xxs_grid[idx0]` and `iq3xxs_grid[idx1]`; IQ3_S does the same with `iq3s_grid`. What it improves is field addressing and combines both grid words into one branchless sign-expansion sequence (`unpack_u32x2_signs`). A further Cherry-specific layout can type the existing 64-byte IQ3 index plane as 32 aligned `u16` grid-index pairs, replacing two byte loads with one `u16` load per eight weights without changing bytes or table count.

**Portable RDNA2 implementation:**

1. Add a *generated* repacked-weight descriptor/version; do not hand-edit specialized output.
2. Repack on the GPU at load into `p0/p1/d`, preserving raw GGUF as the source artifact.
3. Use scalar/aligned `u16`/`u32` buffer-reference loads; avoid dynamically indexed constant arrays and private arrays.
4. Keep ≥64 B trailing allocation slack, per the existing gfx1030 page-tail dead end.
5. Migrate `mmv6`, `mmv7`, `gemm2`, `dq16`, tuning metadata, selftests, and any replay-cache key together. Mixed raw/repacked readers are not acceptable.
6. Byte-compare dequantized samples against the existing raw decoder, including first/last rows and every IQ3 field boundary.

**ROI:** medium alone, high when combined with exact m-row IQ verify. The byte count does not shrink; the win is fewer/coalesced field loads and dequantizing once for multiple rows. Current `mmv6` already reaches ~492 GB/s on the Q5_K head, so do not expect a universal 2× win. [INFERENCE]

### 2.2 Exact fusions and packed-dot tricks

#### Fusion inventory

| File | Exact Nib fusion | Cherry counterpart / transfer |
|---|---|---|
| `kernels_decode_fused.hip` | `mix_dual_ctrl_qkv3_norm`: two depth mixes, control-down, control-apply, following RMSNorm in one 96×288 launch; preloads control weights before waiting | Cherry has `ctrl.comp`, packed `ctrl_post`, batched norm, `mix_a/b`. Transfer the boundary, but use a closing-WG relay rather than a spin grid |
| same | `mix_ffn_norm_router_topk_fused_v2`: mix+RMSNorm and router/top-8 in one 33-block launch | Cherry already fuses router GEMV+top-k in `router_fused.comp`; the missing piece is moving the preceding mix/norm into the same dispatch |
| same | `mix_ctrl_ffn_norm_router_topk_fused_v2`: control-down/apply + FFN norm + router/top-8 | Portable only with careful Wave64 reduction emulation and no co-resident assumption |
| same | QKV GEMV + Q/K/V/R prep in one 288-block launch; first 40 blocks do prep after a grid barrier | Cherry records Q/K/V/R separately (`qkvr.comp`). A count-then-exit closing producer can remove the launch without spinning |
| `kernels_step7h_fused.hip` | NVFP4/Q8 MoE gate/up+SiTU, then down+weighted sum+short-conv/residual in one launch; LDS union between phases; 288/192-block variants | Transfer **two separate kernel epilogues**, not the global-barrier single launch. Cherry's measured grid-barrier cost is 53.25 µs/phase |
| same | B-v3 repeats the identical 192-thread mix/RMSNorm in all 128 router blocks, then each block computes one expert row; no grid barrier | Strong portable idea: 46 KB of state is L2-hot, so redundant reads may cost less than serialization. Preserve the original reduction tree |
| `kernels_step7i_fused.hip` | `wo_b_fused`: WO + short-conv/residual + B-pass mix/RMSNorm + router/top-8; `wo_c_fused`: same plus C-pass control path | High-value fusion boundary for Cherry's looped model; Wave64 and register budget require a fresh design |
| same | `mix_rms_qkv_fused`: distributed mix/RMSNorm + QKV + qkvr prep; `a_qkv_fused`: A control + QKV + prep | Portable as a staged closing-WG pipeline; do not port the RDNA3 spin/fence sequence |
| `kernels_step7j_fdot2.hip` | Rebuilds Q8/NVFP4 decode, QKV, WO, head, and m-row head with `v_dot2_f32_f16`, half2 LDS, same per-lane block order and reduction tree | Hardware instruction exists on RDNA2, but the HIP intrinsic has no Vulkan equivalent and Cherry's ACO pattern did not emit it |

#### What `v_dot2_f32_f16` does in Nib

- `fdot2(a,b,acc)` maps to `__builtin_amdgcn_fdot2(..., false)`: two FP16 multiplies accumulated into FP32.
- Q8 bytes are converted exactly by XOR `0x80`, permuting bytes into half lanes, then subtracting half `128`. Int8 values are exactly representable in FP16.
- Activations are rounded once to FP16 and staged as half2. Nib states ~5e-4 relative activation rounding, FP32 accumulation, and unchanged epilogues.
- LDS strides are padded (`20` half2 per 32-weight Q8 block, `36` per NVFP4 block) to avoid bank conflicts.
- Weight block order and shuffle reduction are deliberately unchanged so the fdot2 variant can be compared to the shipped kernel rather than silently changing numerics.
- m-row head/GEMM variants keep one accumulator per row and one weight stream, preserving each row's solo accumulation order.

**gfx1030 verdict:** AMD's GFX10/RDNA2 instruction syntax includes `v_dot2_f32_f16` [N17]; this is not inherently RDNA3-only. However:

- Nib's `__builtin_amdgcn_*` is HIP/AMDGPU codegen, not Vulkan GLSL.
- Cherry already tested packed-f16 prefill tiles. `RADV_DEBUG=shaders` showed **zero** `v_dot2_f32_f16` and zero `v_pk_fma_f16`; ACO emitted truncating pack + unpack + scalar FMA. The retained f16 MoE path was correct but slower, and the latest cleanup delivered only ~1% at 32k, below the adoption bar.
- GLSL `dot(f16vec2,f16vec2)` accumulates in half and is not the required FP32-accumulate operation.

Therefore fdot2 belongs in §6C as **toolchain-blocked, not hardware-forbidden**. Reopen only with an ACO-recognized pattern, a suitable SPIR-V/intrinsic path, or a small audited ISA shim that passes an instruction-count gate before any performance claim.

### 2.3 MTP verification, the 32,834 shortlist, and adaptive 1–7 drafting

#### Nib's DSpark pipeline

1. **Load-time repack:** BF16 drafter matrices → SoA Q8_0; Q/K/V and gate/up/down rows concatenated where useful.
2. **Shortlist head:** read 65,536 `u32` ranks from `draft_shortlist.bin`; take the first 32,768 unique valid token IDs; add special IDs `199990..vocab-1`; sort ascending and gather those target `lm_head` rows. The resulting static head is the documented **32,834 rows** for this model.
3. **Dynamic context rows:** `note_tokens` appends up to 16,384 context-token head rows, deduplicated, with a map back to original token IDs.
4. **Fold the Markov output projection:** at load, compute `fold_w = bf16(U @ hidden_out)` and `fold_b = bf16(U @ hidden_bias)` in FP64, where `U` is the dequantized target head. Per draft candidate, the corrected logit is `softcap(base_logit + fold_w[c]·latent + fold_b[c])`.
5. **Candidate selection:** exact deterministic top-1,024 over the shortlist using two radix passes on 16-bit float keys, then compact above-threshold entries and lowest-index ties.
6. **Confidence:** `conf[i] = 1 / sum_exp(corrected_candidate_logits[i])`, i.e. max softmax probability over the 1,024 candidates.
7. **Adaptive width:** the host copies seven confidences and chooses:
   ```text
   lead = 0
   while lead < 7 and conf[lead] > threshold: ++lead
   m = max(2, min(8, lead + 1))
   ```
   Default threshold is `0.8`, and the comparison is strict `>`. All seven drafts are still computed; this saves **target verify** work, not drafter work.
8. **Target verify:** one m-row pass streams each dense matrix/expert weight once; unique experts are deduplicated across rows. Raw pre-conv K/V and FFN outputs are recorded so an accepted prefix can be committed and rejected history rebuilt exactly.
9. **Acceptance:** greedy compares target argmax to each draft. At temperature >0, Nib treats the deterministic draft as a point-mass proposal `q=δ(draft)`, accepts with probability `p(draft)`, samples rejection from `p(x)/(1-p(draft))` excluding the draft, and draws a bonus from `p` if all drafts accept.
10. **Full-vocab GPU sampler:** 32 chunks per row compute max, Z, and an exponential-race/Gumbel-max winner using Philox4x32-10. Only token + four stats return to the host; no per-logit PCIe readback.

#### How m=2..8 verify gets fast

- `verify_gemv_mrows_kernel`: 32 output rows/CTA, two output rows per lane group, one Q8 weight load reused across up to eight rows; padded LDS activation tiles; per-row accumulation order matches solo GEMV.
- `verify_moe_dedup_kernel`: one warp builds `unique_exp`, per-row masks/slots/weights, counts and token lists in LDS. The previous single-thread global read/write chain cost ~16 µs at m=8 in Nib's account.
- IQ verify GU/DN: each expert's weight group is dequantized once and multiplied into up to eight row accumulators. `max_unique=min(128,m*8)`.
- Dense WO and FFN post: one weight stream and one fixed-order eight-slot combine; causal short-conv is applied across verify rows.
- Rollback saves every slot's short-conv history before verify and rebuilds it from the saved state plus the recorded raw pre-conv values for exactly the committed rows.

#### Cherry gap

Cherry currently computes a full-vocabulary target head for every DSpark chain step and reduces top-32. It has no shortlist, no folded Markov head, no confidence output, and fixed W=3. Its per-row verify is intentionally bit-faithful; `mmv7_moe` was exempted from spec verify after near-tie flips.

**Transfer rule:** changing drafts is safe only if target verify/rejection remains exact. A shortlist may lower acceptance; that is a tuning question, not a correctness regression. Folding may change draft tokens; it must not change W=0 target logits.

### 2.4 Attention tricks applicable to `attn_qsa` / `attn3`

Nib FA-v4 uses:

- FP16 Q scaled by `KQ_SCALE*log2(e)` and FP16 KV dot products.
- Q4/Q8 bias folding: dot against raw nibbles/bytes plus a precomputed sum(Q) correction.
- Eight-key tile online softmax in log2 domain; `exp2` instead of natural `exp`.
- Optional Q in 768 B LDS, freeing ~96 VGPRs in Nib's selector.
- Split partials combined by the last CTA using a self-resetting counter, avoiding a separate merge launch when `n_splits>1`.
- Sink, output gate, inverse FWHT, and relative bias retained in the epilogue.
- Cached vs streaming KV load variants.
- Quest page scoring with `q_hi = Σ 0.5(q+α|q|)`, `q_lo = Σ 0.5(q−α|q|)`, α=0.25; Q4 min|max metadata is 128 B/head/page plus scale, versus separate Q8 min/max planes.
- Fused score+top-K in the closing chunk; deterministic four-byte radix selection with lowest-index ties.

**Applicable now:**

1. **Last-CTA/closing-WG merge** for `attn3`/`attn_qsa` partials. Cherry already has the safe relay pattern in `router_fused.comp`; reuse it instead of Nib's co-resident spin.
2. **Log2-domain softmax.** Pre-scale Q and the relative-bias table once, then use `exp2`. This is portable but changes rounding; requires KL/top-1 gates, not a bit-identity claim.
3. **Load hoisting/pipelining** of the next KV group while computing the current one. Portable; only adopt on kernels below roofline.
4. **Deterministic radix top-K** as a shared utility. Cherry's QSA D-DET selector already embodies the important lesson: uniform subgroup control and deterministic ties.

**Not applicable as a QSA replacement:** Cherry's trained QSA indexer selects four-token blocks and reads only selected KV. The earlier training-free block-sparse decode attempt was 0.83× dense at depth: weak concentration (90% of mass in ~45% of blocks) and per-step metadata bandwidth consumed the savings. Nib's Quest decode result does not reopen that dead end.

**Research-only:** Nib runs exact dense FA through 64k and exact per-token WMMA Quest scoring beyond that. Cherry has a separate long-prefill ring-wedge problem. A prefill-only exact scorer plus compact gather could be valuable, but RDNA2 lacks the WMMA path; it would need a `gemm2`-based scorer and a separate needle/KL oracle. Do not mix this with the rejected decode selector.

### 2.5 Other hidden gems: credit where Cherry already matches Nib

| Nib feature | Cherry status | Workplan treatment |
|---|---|---|
| Static HIP graphs, m=2..8 | Replayed Vulkan command buffers, draft/verify shape warmup, merged `submit_many` | Already implemented; no second graph system |
| CPU embedding tier | Token embedding stays host-side; pinned Q4_K table for device handoff | Already implemented |
| Multimodal prefix KV by image identity | SHA-256(bytes + token cap + mmproj hash), truncated to 64 bits; disk embedding cache; image spans participate in LCP/prefix reuse | Upgrade identity to 128 bits and version the cache; do not rebuild the cache |
| Aliased single ViT arena, freed after encode | ViT scratch aliases idle `gu`/`act`/`part`/readback buffers; weights stream from pinned host; zero persistent workspace | Cherry's strategy is already better for this single-queue engine |
| QKV bias + RoPE + split | `vit_rope2d.comp` already fuses this | No action |
| GPU patch embed + bilinear position + CLS | Position interpolation is currently host-side and uploaded | Portable medium-ROI fusion |
| DSpark checkpoint/save/restore | Host drafter-KV snapshots, async issue/finish, hot resume and cold restore | Already implemented |
| Expert routing lists / no binary search | `moe_route` + pair/work-item lists | Already implemented |
| Exact target rollback | Conv rewind, QSA frontier rollback, KVarN accepted-prefix sealing and seal-grid cap | Already implemented; Nib's raw-prebuild scheme is an alternative, not a replacement |
| Spill/stub CI gate | No equivalent found | Add a RADV/ACO-oriented gate |
| VRAM/GTT telemetry | Own-allocation accounting and sysfs probes exist | Add projected `llm+mtp+vision` peak and explicit GTT-spill warning to health/logs |

---

## 3. P0 correctness gate before optimization

**P0 — eliminate or fence QSA W=0↔W=3 drift.**

Evidence: `kernel-kb/records/2026-11-29_l024d-parallel-qsa-union_attempt01.md` and `engine/LOG.md L-024e`. D-UNION is token-exact between union on/off, but both arms diverge from W=0 at 2,040 and 32k; disabling QSA gives 0/64 on the tested deep case. The drift is QSA-path-only and batch-shape-dependent, not replay, grouped MoE, `qsa_k`, or D-UNION.

Required closure:

- A verify-shaped fixture comparing each row's selected block set, gathered K/V source, score, softmax partial, and final logit against a solo row.
- Deterministic selection/tie order; no shared row-0 selection.
- `spec-check` at 300 / 2,040 / 32k / 131k, widths 0..7, three fresh processes, QSA union on/off, no-QSA control.
- Zero committed-token mismatches and zero non-finite logits. If exactness cannot be restored, disable speculation on the affected QSA depth/shape and advertise that capability honestly.

No performance item below should be called “lossless” until this gate is green.

---

## 4. (A) RDNA2-portable high-ROI workplan

ROI labels are mechanism-based expectations, not measured results: **[INFERENCE]**.

### H1 — Exact m-row target verify: dense + unique-expert MoE

**Rank 1 · ROI: very high [INFERENCE] · Depends on: P0**

- **Nib mechanism:** `verify_gemv_mrows_kernel`, `verify_moe_dedup_kernel`, IQ GU/DN verify. One matrix/expert weight stream serves all m rows; each row retains its solo accumulation/reduction order.
- **Cherry gap:** speculative verify deliberately uses solo-shaped reductions. The prior grouped MOE path changed summation order and flipped near-ties; it was also slower at 2–4 rows with its hardcoded grid.
- **RDNA2 design:**
  - Dense: specialize m=2..8; one dequant/load per weight group; one accumulator per row; preserve `mmv6`'s per-lane block order and LPR shuffle tree exactly.
  - MoE: build unique-expert lists on-device; dequant each expert row once; maintain one accumulator per active token; fixed top-8 combine order; apply per-expert `.scale` exactly as the solo path.
  - Wave64: map rows per subgroup from `gl_SubgroupSize`; do not copy Nib's 8-warp/32-lane geometry.
  - Keep genuine multi-request batching and speculative verify as separate dispatch classes until bit fidelity is proven.
- **Acceptance:** every dense/MoE output bit-identical to serial rows for all formats and m=1..8; `spec-check` widths 0..7 at all depths; three fresh processes; zero mismatches. Then require positive served W3/W4/W7 tok/s and report effective weight bytes (target: one matrix stream, not m streams).
- **Reopen condition for old rejection:** only an exact reduction-identical grouped kernel may remove the current spec exemption.

### H2 — DSpark 32,834 shortlist + folded Markov output head

**Rank 2 · ROI: very high for draft latency [INFERENCE] · Depends on: independent reference/head-row test**

- **Nib mechanism:** ranked static shortlist + specials, up to 16k context-token rows, top-1,024 candidates, `fold_w/fold_b` computed at load, corrected candidate logits and confidence.
- **Cherry gap:** every chain step runs `dspark_hidden_out` and the full 200k-row target head, then top-32. This dominates draft cost as W grows.
- **RDNA2 design:**
  - Generate the shortlist from the pinned rank artifact; keep original-ID map and deterministic ascending order.
  - Gather target head rows once at load. Cherry's target head is Q5_K, so gather Q5_K rows rather than adopting Nib's Q8 representation blindly.
  - Fold only the rows that can actually be candidates where possible. Nib allocates full-vocabulary `fold_w/fold_b`; Cherry can avoid folding unused rows.
  - Use CPU FP64 or a GPU FP32/FP64-emulated load-time fold with an independent CPU sample check. Load-time cost is not decode cost; RDNA2 FP64 rate is poor, so do not put FP64 in the draft loop.
  - Preserve special tokens and add a bounded recent-context ring; validate dedup and map bounds.
- **Acceptance:** shortlist row differential vs full head; candidate recall@1,024; draft acceptance per content/depth; W=0 target stream unchanged; draft-stage latency and VRAM measured separately. A draft-token change is acceptable; a target-verify change is not.
- **Expected mechanism:** head work drops from 200k rows × 2,304 dims to ~32.8k rows × 256 folded dims before candidate selection. Real gain depends on acceptance and memory traffic. [INFERENCE]

### H3 — Confidence-gated verify width m=2..8

**Rank 3 · ROI: high on variable content [INFERENCE] · Depends on: H2 confidence output or an equivalent calibrated confidence**

- **Nib mechanism:** seven max-softmax confidences; strict `conf > threshold`; `m=max(2,min(8,lead+1))`; default threshold 0.8.
- **Cherry gap:** fixed W=3; no confidence head; verify cost grows steeply with width.
- **RDNA2 design:** compute confidence on-device, read back only seven floats, select m, and replay the already-warmed verify bucket. Keep the target acceptance rule unchanged. All seven drafts may still be computed.
- **Acceptance:** threshold sweep on held-out code/prose/chat at 8k/32k/131k; report m histogram, acceptance, emitted tokens/round, draft ms, verify ms, and served ms/token. Losslessness is inherited from exact verify, not from the confidence heuristic.
- **Risk:** a threshold tuned on one corpus can oververify easy text or under-verify hard text. Adopt per-bundle only if held-out tok/s improves without quality change.

### H4 — Fuse MoE epilogues without a global spin barrier

**Rank 4 · ROI: high for dispatch/traffic, occupancy risk [INFERENCE]**

- **Nib mechanism:** gate/up computes SITU in the same kernel; down computes weighted expert sum and short-conv/residual in the same kernel. Nib additionally fuses both phases with a global barrier and LDS union.
- **Cherry gap:** `situ.comp` and `combine.comp` are separate dispatch families after `mmv_moe`; at minimum SiTU and combine can be removed as round trips.
- **RDNA2 design:**
  - Kernel 1: gate/up + SiTU, writing only `act`.
  - Kernel 2: down + fixed top-8 weighted sum + post-conv/residual where register/LDS budget permits.
  - Start with direct/global activation reuse or Nib's small-LDS Q8/NVFP4 down layout. The IQ f32 down layout uses ~36 KB LDS; Cherry's history says whole-row LDS staging can lose on RDNA2.
  - Wave64 may require 512 threads for eight expert waves or two experts per wave; tune rather than copying 256 threads.
- **Acceptance:** exact main-model logits where arithmetic order is preserved; otherwise full G2 KL/top-1/NLL gate. Require ≥3% kernel-stage win and positive whole-step win; inspect LDS occupancy and scratch. Do not use a 53 µs grid barrier to save one launch.

### H5 — Generate aligned IQ3 SoA weights and migrate every reader

**Rank 5 · ROI: medium alone, force multiplier for H1 [INFERENCE]**

- **Nib mechanism:** §2.1 layouts and direct field access.
- **Cherry gap:** `u32h` funnels and raw block stride; no repacked descriptor.
- **RDNA2 design:** generated `p0/p1/d`; typed `u16` grid pairs; aligned `u32` IQ3_XXS auxiliary; explicit IQ3_S `p1`; no mixed layout; replay/tune/selftest migration in one change.
- **Acceptance:** exact dequant samples, all-slot forward parity, first/last tensor boundaries, tail slack, no private-memory arrays, and a clean rebuild of every specialization. Performance is judged on IQ3 expert decode/verify, not the already-rooflined Q5_K head.
- **Spec impact:** `SPEC.md` currently says “no repacking of GGUF blocks.” This requires a deliberate versioned spec change and regeneration path, not an invisible shader convention.

### H6 — Redundant L2-hot mix/RMSNorm inside router blocks (Nib B-v3)

**Rank 6 · ROI: medium/high, low deadlock risk [INFERENCE]**

- **Nib mechanism:** all 128 router blocks repeat the same 192-thread mix/norm, then each computes one expert row. No grid barrier; Nib argues the 46 KB state is cache-hot.
- **Cherry gap:** `router_fused.comp` already fuses router+top-k with a safe closing relay, but mix/norm remains upstream.
- **RDNA2 design:** specialize the exact state count/query count, repeat the unchanged reduction tree per router block, and let the last block perform top-k. Use subgroup-size-derived mapping and preserve the original six-warp-equivalent association.
- **Acceptance:** bit-identical top-8 IDs/weights and normalized router input; measure extra L2 traffic versus removed launches/barriers. Reject if the redundant reads miss Infinity Cache or lower occupancy enough to lose whole-step time.

### H7 — GPU full-vocabulary speculative sampler

**Rank 7 · ROI: high for sampled requests, neutral for greedy [INFERENCE]**

- **Nib mechanism:** `mtp_sample_*`: 32 chunks/row, global max, Z, Philox exponential race, exclusion of the draft, four stats returned. Exact point-mass speculative acceptance and residual/bonus sampling.
- **Cherry gap:** top-32 candidates are sufficient only under `cands_exact`; other sampled requests copy full logits and use host sampling/spec acceptance.
- **RDNA2 design:** implement the fast path for temperature + min_p + exclusion first; retain host fallback for grammar, penalties, arbitrary logit bias, and unsupported top-k/top-p until their masks are on-device. Use deterministic per-row/per-call seeds and fixed-order chunk reduction.
- **Acceptance:** independent CPU distribution tests (chi-square/KS), exact seeded repeatability, empty-set and `p(draft)=1` edges, top-k/top-p/min-p matrix, and zero full-logit PCIe readback in the fast path. Greedy top-32 remains unchanged.

### H8 — Bound drafter context independently of target context

**Rank 8 · ROI: high at deep context, acceptance risk [INFERENCE]**

- **Nib mechanism:** DSpark defaults to an 8,192-position global drafter context; local layers use 1,024 windows. Target context can be 262k while draft latency stays bounded.
- **Cherry gap:** stock drafter context reaches 131,072 positions and serve stops speculating when the drafter cannot cover the next round.
- **RDNA2 design:** expose a tuned global drafter window/ring independent of target KV; keep all dynamic chunk counts in device parameters; compare 8k/16k/full context by depth and content.
- **Acceptance:** acceptance and served tok/s at 32k/131k/250k; W=0 target unchanged; no silent transition to plain decode without a metric/capability indication. A smaller drafter window is a quality-of-drafts trade, not a target-quality change.

---

## 5. (B) Medium-ROI / QOL wins

### M1 — Closing-workgroup attention merge

Replace separate `attn_merge`/`attn_qsa_merge` with a final-partial closing WG using Cherry's existing acquire/release relay. This removes a dispatch and may keep partials hot in L2. It does **not** reduce partial-read bytes. Preserve per-head reduction order and sink/gate/inverse-FWHT semantics. Gate: bit-identical logits or tight KL, plus a measured whole-step win. Nib's spin counter is not the implementation to copy.

### M2 — Log2-domain attention softmax

Pre-scale Q and relative-bias tables by `log2(e)` and use `exp2`; retain FP32 accumulators. Portable to `attn3`, `attn_qsa`, DSpark and ViT. Gate: KL/top-1/NLL and non-finite scan; expect rounding changes. Adopt only where deep attention is a material fraction of step time.

### M3 — GPU ViT patch + bilinear position + CLS

Move `interp_posemb` and the 16 MiB position-table upload into the patch-embedding kernel. Nib computes `pixel_offset=0.5` interpolation once per patch and writes `conv + pos` directly. Gate against the existing six vision goldens and bit-exact preprocessor checks. This removes host work/staging, not ViT compute.

### M4 — 128-bit image identity and versioned embedding cache

Cherry already hashes exact image bytes, token cap and mmproj identity, but truncates SHA-256 to 64 bits. Use a 128-bit digest (or full SHA-256) for `Img.spans` and cache keys; add cache schema/preprocessor/tower version. Keep byte-identity semantics: re-encoded pixels may miss, which is safe. Test collision handling, corrupt/truncated cache files, cap changes, and mmproj changes.

### M5 — RADV/ACO spill and hollow-shader CI gate

Port the *policy* of `spill_audit.sh`: fail on scratch/private memory, unexpected register/spill signatures, or empty/stub pipelines. HIP fatbin metadata parsing is not reusable; implement a RADV/ACO/SPIR-V equivalent using shader dumps/ISA where available, with a documented fallback. Run it on every specialization used by the bundle, not just generic GLSL.

### M6 — Software-pipelined weight/KV load rings

Nib primes PD=3 weight blocks and loads the next row/group before computing the current one. Port the scheduling idea to IQ3 expert GEMVs and attention groups that are below roofline. Do not port `__builtin_nontemporal_load`; use ordinary early loads unless RADV exposes a supported cache-policy hint. Gate with `AUX_PROF=1` and loads-only knockouts; Cherry's dead ends show load count alone is not the bottleneck.

### M7 — Compile-time state/query-count specialization

Nib's `mix_rms_norm_2304_fast_kernel<M,Q>` removes runtime guards so all state loads issue together. Cherry already specializes some control/norm paths; extend this only to the hot mix/router variants. Exact reduction tree is mandatory. This is a maintainable performance template, not a new op framework.

### M8 — DFlash2 fixed SWA-2048 graph with empty-tile skipping

For the parked DFlash2 track: five SWA-2048 layers, an eight-row bidirectional block, nine fixed attention chunks, and device-parameter checks that skip empty context chunks. This gives O(1) draft latency at target depth. It is portable after Wave64 redesign, but it is future work and must beat the stock chain drafter on acceptance **and** cost before adoption.

### M9 — DFlash2 dynamic-conv epilogue fusion

Nib fuses input 2-tap grouped depthwise conv, and output conv + residual + next RMSNorm. These are portable elementwise/reduction kernels. Implement only with the DFlash2 model; preserve BF16 rounding points if matching the reference. Gate drafter differential and acceptance, not target logits.

### M10 — DFlash2 exact top-16 + single-CTA bilinear selector

Nib uses two-stage exact top-16 over the full vocabulary, then a rank-256 predecessor/successor codebook walk. The selector computes predecessor code × hidden × successor code, applies softcap after correction, and emits confidence. Portable future work; the single-CTA serial walk is cheap at seven steps but must be checked against a parallel alternative on Wave64.

### M11 — Compact Quest metadata / prefill-only exact scorer research

The portable piece is Q4 min|max metadata (128 B/head/page + scale) and q+/q− scoring. Do **not** reopen Cherry's rejected decode selector. Investigate only prefill beyond the dense-prefill wedge, with exact per-token scoring, compact gather, needle recall and KL. RDNA2 needs a `gemm2` scorer; Nib's WMMA speed numbers do not transfer.

### M12 — Consolidate deterministic radix selection

Cherry has exact top-32 and QSA D-DET radix logic; Nib has top-256, page top-K and shortlist top-1,024 variants. Lift one tested Wave64/Wave32-parameterized utility after H7/H2, with monotone float keys, uniform subgroup operations and explicit tie order. QOL/maintainability plus a path to larger candidate sets; no second selection convention.

### M13 — Architecture/feature/resource manifest

Adopt Nib's explicit supported-target and no-hollow-stub policy in Vulkan form: required subgroup features, shaderFloat16/int8/int64, memory model, maximum WG/LDS, and a pipeline resource report. Unsupported requested toggles must fail at load, not silently create a slow fallback. Cherry already does this for FP16; extend it.

### M14 — Health telemetry for projected multimodal/MTP peak

Expose `llm + mtp + vision weights + transient vision + KV/scratch`, current free VRAM, and a GTT-spill warning. Nib reports these explicitly. Cherry has the accounting primitives; this is serving QOL and prevents “fits at boot, OOM on first 4K image” surprises.

### M15 — Device-side draft parameter block

Nib captures graphs by shape and reads anchor/position/context/head-row counts from a small device parameter struct. Cherry already uses BAR control/ticks, so this is optional. If host tick writes show up in profiles, move them to one parameter-buffer update; do not add a second control path.

---

## 6. (C) RDNA3/4-only or otherwise non-portable items

### C1 — FP16 WMMA prefill, grouped MoE prefill, vision FA

Nib uses `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32` / gfx12 variants and architecture-specific fragment layouts. RDNA2 has no matrix cores. Cherry's FP32 `gemm2`/`attn_pf` remain the path; Nib's WMMA throughput numbers are not RDNA2 evidence.

### C2 — RDNA4 FP8 WMMA and NVFP4→E4M3 fold

`nib_arch_fp8.h` is explicitly gfx1200/gfx1201-only. FP8 WMMA, packed FP8 conversion and the RDNA4 fragment mapping cannot run on gfx1030. The general idea of load-time weight transformation is portable, but there is no RDNA2 FP8 matrix unit to target.

### C3 — Nib's fdot2 implementation as written — toolchain-blocked, not hardware-only

`__builtin_amdgcn_fdot2` and HIP half2 codegen are not Vulkan GLSL. gfx1030 supports the underlying instruction, but Cherry's current ACO path does not emit it from the tested pattern. Keep this closed until an ISA gate proves packed dots; do not misclassify it as “RDNA2 lacks the instruction.”

### C4 — RDNA3/RDNA4 cache-coherence asm

`s_waitcnt_vscnt`, `buffer_gl1_inv`, `buffer_gl0_inv`, `s_wait_storecnt`, and `global_inv scope:SCOPE_DEV` are architecture/ISA-specific. Cherry already enables the Vulkan memory model and has a correct closing-WG relay. Port the memory-ordering *intent*, not the asm.

### C5 — Co-resident spin grids and fixed 192/288/384-block launches

Nib queries HIP occupancy and downgrades grids so every block is resident. Cherry's measured grid-barrier cost is 53.25 µs/phase, and a mistaken residency assumption can deadlock. Use closing-WG relays or separate launches. Any future cooperative kernel needs an explicit occupancy/resource proof and a safe fallback.

### C6 — Hardcoded Wave32 lane maps and 1,024-thread top-k

Nib assumes `lane = tid & 31`, eight warps/CTA, Wave32 WMMA fragments and 32-lane shuffles. RADV on this NAVI21 setup uses 64-lane subgroups. Every such kernel needs `gl_SubgroupSize`-derived partitioning and a new occupancy/LDS design.

### C7 — HIP VGPR/wave caps and occupancy APIs

`amdgpu_num_vgpr`, `amdgpu_waves_per_eu`, `hipOccupancyMaxActiveBlocksPerMultiprocessor`, and ROCm launch bounds have no direct Vulkan equivalent. Use specialization constants, pipeline resource reports and on-device tuning; never translate the numeric caps blindly.

### C8 — RDNA4-specific zero-shuffle fragment layouts and FP8 builtins

Nib's gfx12 WMMA A/B fragments use eight halves/bytes per lane with no replication, and its C/D row mapping differs from gfx11. Those layouts, `__builtin_amdgcn_cvt_f32_fp8`, and packed FP8 conversion are RDNA4-only.

### C9 — HIP non-temporal/cache builtins

`__builtin_nontemporal_load` and RDNA3 L0/L1 policy controls are not portable GLSL. Early loads and ordinary cache behavior are portable; cache-policy hints require a supported Vulkan extension and a new measurement.

---

## 7. Already implemented or explicitly do not duplicate

1. **Static graphs:** Cherry's command-buffer replay and merged submit are the Vulkan equivalent.
2. **CPU embedding tier:** already host-resident with a pinned handoff table.
3. **ViT transient arena:** Cherry aliases existing text scratch and streams weights; it does not need Nib's per-image `hipFree` arena.
4. **Multimodal prefix reuse:** image embeddings and spans already participate in prefix matching. Only widen/version the identity.
5. **Quest decode selector:** rejected at 0.83× dense with weak mass concentration; trained QSA is the deployed selector.
6. **Grouped spec MoE with changed reduction:** rejected after near-tie flips. H1 is a new exact design, not a re-enable.
7. **Packed-f16 GLSL prefill:** already measured zero `v_dot2_f32_f16` emission and no adoption-bar speed. Do not retry the same lowering.
8. **Whole-row LDS matvec on RDNA2:** previous gfx1030 evidence says it loses to direct/cached paths at many shapes. H4 must prove its specific LDS budget.
9. **Single-pass fused depth mix:** rejected locally (2.22 ms vs 0.98 ms at batch 1). Nib's distributed mix is a different design and still needs its own gate.
10. **Broad dense Q8 repack:** Cherry's Q5_K head is already ~492 GB/s. Repack only where a measured kernel/format gap justifies migrating every caller.

---

## 8. Recommended execution order

1. **P0:** QSA verify drift fixture and fix/fence.
2. **Baseline instrumentation:** draft/verify stage timing, acceptance histogram, weight bytes/row, candidate recall, m-cost curve.
3. **H1:** exact dense m-row verify, then exact unique-expert MoE verify.
4. **H5:** generated IQ3 SoA and migration; fold its dequant path into H1.
5. **H2 + H3:** shortlist/fold, then confidence-gated width.
6. **H4 + H6:** MoE epilogues and redundant router normalization.
7. **H7:** GPU full-vocab speculative sampler for supported sampled requests.
8. **H8:** bounded drafter context at depth.
9. **M1–M7, M11–M14:** scheduling, vision, CI and QOL.
10. **M8–M10:** only when the parked DFlash2 track is explicitly reopened.

---

## 9. Acceptance and measurement contract

### Correctness

- Exact kernels: independent raw-GGUF/CPU reference, max relative error `<3e-8`, first/last rows and all field boundaries.
- Forward: mean KL ≤2× reference self-noise, top-1 ≥96%, NLL within 0.02, zero non-finite, per existing G2.
- Verify: bit-identical to solo rows across m=1..8, batch composition and microbatch split.
- Speculation: W=0 vs W=1..7 token streams at 300/2,040/32k/131k, three fresh processes, union on/off and no-QSA controls.
- Sampled speculation: distribution tests against an independent CPU sampler, deterministic seeded repeats, EOS/stop/max-token rollback edges.
- Vision: existing six goldens and preprocessor checks; no relaxed tolerance without owner approval.

### Performance

- Warm up; medians over ≥16 steps; interleaved A/B; fixed clocks/power; desktop idle but reserve always held.
- Use `AUX_NO_REPLAY=1` or `AUX_PROF=1` for in-process arm sweeps so replay-cache keying cannot masquerade as a result.
- Report kernel time, whole-step GPU sum, wall time, emitted tokens/round, acceptance, VRAM and effective bytes.
- Roofline: decode `effective_bytes / measured_bandwidth`; prefill `FLOPs / measured_compute_roof`. Account for actual bytes moved, not nominal tensor size.
- Adoption: ≥3% stage win and positive end-to-end result, unless the change is correctness/QOL. No speedup claim from source inspection or Nib's RDNA3/4 numbers.

### Repository contract for future implementation

Every adopted item gets a ledger toggle, `kernel-kb` record (including failed attempts), engine `LOG.md` entry, and a deliberate `SPEC.md` version bump where layout/behavior changes. Generated repacks and tuned parameters are regenerated, not hand-maintained. The current task made no repository changes.

---

## 10. Source index

All Nib links point to the fetched snapshot; raw files were retrieved from `raw.githubusercontent.com`.

- **[N1]** [`repack_iq.hip`](https://github.com/Chromadera/nib/blob/930d82ba93a5419cec05d7fae3d226fa4e19cf26/src/repack_iq.hip#L258-L296), [`iq_types.h`](https://github.com/Chromadera/nib/blob/930d82ba93a5419cec05d7fae3d226fa4e19cf26/include/iq_types.h#L86-L125), [`iq_dequant_device.h`](https://github.com/Chromadera/nib/blob/930d82ba93a5419cec05d7fae3d226fa4e19cf26/include/iq_dequant_device.h#L229-L269)
- **[N2]** [`kernels_moe_iq.hip`](https://github.com/Chromadera/nib/blob/930d82ba93a5419cec05d7fae3d226fa4e19cf26/src/kernels_moe_iq.hip#L125-L453), [WMMA prefill](https://github.com/Chromadera/nib/blob/930d82ba93a5419cec05d7fae3d226fa4e19cf26/src/kernels_moe_iq.hip#L672-L893)
- **[N3]** [`kernels_decode_fused.hip`](https://github.com/Chromadera/nib/blob/930d82ba93a5419cec05d7fae3d226fa4e19cf26/src/kernels_decode_fused.hip#L541-L1080), [QKV+prep](https://github.com/Chromadera/nib/blob/930d82ba93a5419cec05d7fae3d226fa4e19cf26/src/kernels_decode_fused.hip#L1626-L1805)
- **[N4]** [`kernels_step7h_fused.hip`](https://github.com/Chromadera/nib/blob/930d82ba93a5419cec05d7fae3d226fa4e19cf26/src/kernels_step7h_fused.hip#L595-L917), [B-v3 norm/router](https://github.com/Chromadera/nib/blob/930d82ba93a5419cec05d7fae3d226fa4e19cf26/src/kernels_step7h_fused.hip#L934-L1087)
- **[N5]** [`kernels_step7i_fused.hip`](https://github.com/Chromadera/nib/blob/930d82ba93a5419cec05d7fae3d226fa4e19cf26/src/kernels_step7i_fused.hip#L600-L927), [WO+B/C](https://github.com/Chromadera/nib/blob/930d82ba93a5419cec05d7fae3d226fa4e19cf26/src/kernels_step7i_fused.hip#L930-L1236), [mix+QKV/A+QKV](https://github.com/Chromadera/nib/blob/930d82ba93a5419cec05d7fae3d226fa4e19cf26/src/kernels_step7i_fused.hip#L1658-L1945)
- **[N6]** [`kernels_step7j_fdot2.hip`](https://github.com/Chromadera/nib/blob/930d82ba93a5419cec05d7fae3d226fa4e19cf26/src/kernels_step7j_fdot2.hip#L1-L181), [MoE](https://github.com/Chromadera/nib/blob/930d82ba93a5419cec05d7fae3d226fa4e19cf26/src/kernels_step7j_fdot2.hip#L265-L558), [m-row head](https://github.com/Chromadera/nib/blob/930d82ba93a5419cec05d7fae3d226fa4e19cf26/src/kernels_step7j_fdot2.hip#L1287-L1416)
- **[N7]** [`kernels_verify_batch.hip`](https://github.com/Chromadera/nib/blob/930d82ba93a5419cec05d7fae3d226fa4e19cf26/src/kernels_verify_batch.hip#L99-L243), [expert dedup](https://github.com/Chromadera/nib/blob/930d82ba93a5419cec05d7fae3d226fa4e19cf26/src/kernels_verify_batch.hip#L396-L485), [`kernels_verify_batch.h`](https://github.com/Chromadera/nib/blob/930d82ba93a5419cec05d7fae3d226fa4e19cf26/include/kernels_verify_batch.h#L32-L129)
- **[N8]** [`kernels_mtp_verify.hip`](https://github.com/Chromadera/nib/blob/930d82ba93a5419cec05d7fae3d226fa4e19cf26/src/kernels_mtp_verify.hip#L154-L347), [GPU sampler](https://github.com/Chromadera/nib/blob/930d82ba93a5419cec05d7fae3d226fa4e19cf26/src/kernels_mtp_verify.hip#L354-L592), [`kernels_mtp_verify.h`](https://github.com/Chromadera/nib/blob/930d82ba93a5419cec05d7fae3d226fa4e19cf26/include/kernels_mtp_verify.h#L44-L105)
- **[N9]** [`dspark_mtp.cpp`](https://github.com/Chromadera/nib/blob/930d82ba93a5419cec05d7fae3d226fa4e19cf26/src/dspark_mtp.cpp#L210-L520), [draft body/graphs](https://github.com/Chromadera/nib/blob/930d82ba93a5419cec05d7fae3d226fa4e19cf26/src/dspark_mtp.cpp#L862-L1012), [`kernels_dspark_mtp.hip`](https://github.com/Chromadera/nib/blob/930d82ba93a5419cec05d7fae3d226fa4e19cf26/src/kernels_dspark_mtp.hip#L81-L213), [shortlist/fold/confidence](https://github.com/Chromadera/nib/blob/930d82ba93a5419cec05d7fae3d226fa4e19cf26/src/kernels_dspark_mtp.hip#L886-L1173), [`main.cpp` adaptive loop](https://github.com/Chromadera/nib/blob/930d82ba93a5419cec05d7fae3d226fa4e19cf26/src/main.cpp#L364-L473)
- **[N10]** [`kernels_fa_decode_v4.hip`](https://github.com/Chromadera/nib/blob/930d82ba93a5419cec05d7fae3d226fa4e19cf26/src/kernels_fa_decode_v4.hip#L330-L742), [Quest select](https://github.com/Chromadera/nib/blob/930d82ba93a5419cec05d7fae3d226fa4e19cf26/src/kernels_fa_decode_v4.hip#L1007-L1391)
- **[N11]** [`kernels_sparse_global.hip`](https://github.com/Chromadera/nib/blob/930d82ba93a5419cec05d7fae3d226fa4e19cf26/src/kernels_sparse_global.hip#L159-L217), [page scoring](https://github.com/Chromadera/nib/blob/930d82ba93a5419cec05d7fae3d226fa4e19cf26/src/kernels_sparse_global.hip#L346-L515), [radix top-K](https://github.com/Chromadera/nib/blob/930d82ba93a5419cec05d7fae3d226fa4e19cf26/src/kernels_sparse_global.hip#L572-L829)
- **[N12]** [`vision_encoder.cpp` arena](https://github.com/Chromadera/nib/blob/930d82ba93a5419cec05d7fae3d226fa4e19cf26/src/vision_encoder.cpp#L449-L605), [`kernels_vision.hip`](https://github.com/Chromadera/nib/blob/930d82ba93a5419cec05d7fae3d226fa4e19cf26/src/kernels_vision.hip#L48-L188)
- **[N13]** [`server.cpp` image hash](https://github.com/Chromadera/nib/blob/930d82ba93a5419cec05d7fae3d226fa4e19cf26/src/server.cpp#L1038-L1058), [prefix match](https://github.com/Chromadera/nib/blob/930d82ba93a5419cec05d7fae3d226fa4e19cf26/src/server.cpp#L2243-L2299), [multimodal prefix commit](https://github.com/Chromadera/nib/blob/930d82ba93a5419cec05d7fae3d226fa4e19cf26/src/server.cpp#L3202-L3248)
- **[N14]** [`scripts/spill_audit.sh`](https://github.com/Chromadera/nib/blob/930d82ba93a5419cec05d7fae3d226fa4e19cf26/scripts/spill_audit.sh)
- **[N15]** [`nib_arch.h`](https://github.com/Chromadera/nib/blob/930d82ba93a5419cec05d7fae3d226fa4e19cf26/include/nib_arch.h#L23-L51), [coherence/WMMA/occupancy](https://github.com/Chromadera/nib/blob/930d82ba93a5419cec05d7fae3d226fa4e19cf26/include/nib_arch.h#L187-L408), [`nib_arch_fp8.h`](https://github.com/Chromadera/nib/blob/930d82ba93a5419cec05d7fae3d226fa4e19cf26/include/nib_arch_fp8.h#L1-L79)
- **[N16]** [`dflash2_mtp.cpp`](https://github.com/Chromadera/nib/blob/930d82ba93a5419cec05d7fae3d226fa4e19cf26/src/dflash2_mtp.cpp#L680-L763), [`kernels_dflash2_mtp.hip`](https://github.com/Chromadera/nib/blob/930d82ba93a5419cec05d7fae3d226fa4e19cf26/src/kernels_dflash2_mtp.hip#L486-L648), [top-16/selector](https://github.com/Chromadera/nib/blob/930d82ba93a5419cec05d7fae3d226fa4e19cf26/src/kernels_dflash2_mtp.hip#L861-L1082)
- **[N17]** AMD/LLVM [GFX10 RDNA2 instruction syntax](https://rocmdocs.amd.com/projects/llvm-project/en/latest/reference/AMDGPU/AMDGPUAsmGFX1030.html), including `v_dot2_f32_f16`; AMD [RDNA2 ISA reference](https://docs.amd.com/v/u/en-US/rdna2-shader-instruction-set-architecture).
- **Local evidence:** `engine/SPEC.md`; `engine/LOG.md` L-006, L-009, L-017–L-025, L-027; `kernel-kb/records/2026-11-26_mmv7-moe-spec-verify-exemption_attempt02.md`; `2026-11-26_sparse-score-topk-apply_attempt01.md`; `2026-11-28_gemm2-attn-pf_fp16-lds-staging_attempt01.md`; `2026-11-28_l023b-unified-prefill-leap_attempt01.md`; `2026-11-29_l023c-zero-overhead-f16-moe_attempt01.md`; `2026-11-29_l024d-parallel-qsa-union_attempt01.md`; `kernel-kb/deadends.md`.
