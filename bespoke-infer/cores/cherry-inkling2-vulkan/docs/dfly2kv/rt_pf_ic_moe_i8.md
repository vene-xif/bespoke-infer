# Red-Team + Prototype Verification — IC-resident pure-INT8 MoE prefill

**Spec:** `scratch/spec_pf_ic_moe_i8.md` (fused `gemm_gu_situ_q8` + `gemm_down` on an 8-expert int8 ring)
**Repo:** `bespoke-infer/cores/cherry-inkling2-vulkan` @ `a7630a8` (read-only)
**Hardware:** RX 6900 XT (`gfx1030`, 80 CU, 64.2 TOPS v_dot4_i32_i8, 128 MB IC), RADV/Mesa, `glslc 2026.1`, `RADV_DEBUG=shaderstats`
**Prototype:** `/tmp/moei8probe/` (`gemm_moe_i8.comp`, `dequant_i8_probe.comp`, `moe_probe.c`, `quality.py`, `native_scale.py`)

---

## Verdict: **NO-GO** as specified

The fused int8 kernel itself is real and fits the budget (112 VGPR, 0 spills, 14,336 B LDS, 2 WG/CU; the fused SiTU+Q8_1 payload was byte-identical to a CPU reference, dx to 1 f32 ulp). But the end-to-end measured pipeline is **slower than the shipped MMQ path**:

| path (4,096 tok, chunk=1024, 192 layer-units) | measured | vs baseline |
|---|---|---|
| baseline `gemm_gu_situ_q8` + `gemm_down` (task figures) | 662 + 314 = **976 ms** | — |
| pure int8 GEMM, 8-slot ring (L2-resident) | 491 + 256 = **747 ms** | −229 ms |
| pure int8 GEMM, 128-slot (DRAM) | 589 + 313 = **902 ms** | −74 ms |
| **staging (dequant) alone**, traffic only, no IQ3 decode | **244 ms** | +244 ms |
| **end-to-end per-batch pipeline** (dequant+barrier+GEMM ×16, measured) | **1,143 ms** | **+167 ms (+17 %)** |

The spec's premise is that 662 ms is "25 TOPS of removable decode overhead" that a one-time dequant can delete. It cannot: **at 64 tokens/expert the shipped MMQ already decodes every weight exactly once**, so there is nothing to amortize. Staging adds a second write + read of the same weights and re-pays the decode. Measured, the staging traffic (244 ms) alone is within 5 % of the entire decode cost it was supposed to remove.

At the task's "2 chunks" (chunk = 2048, 96 units) the measured components give 2×GEMM + 1×staging + barriers ≈ 9.9 ms/unit → **≈ 950 ms**, i.e. −25 ms (−2.5 %), still noise. The stated target (−350…−385 ms, 590–630 ms) requires ≈ 53 TOPS on the MoE shapes; the measured ceiling for those shapes is **34.0 TOPS** (41.2 only exists at N ≥ 128 per tile).

---

## 1. What was actually built and measured

Prototype construction (copy of the shipped `gemm_mmq_gu_q8.comp` tile + the proven `gemm_i8_pure.comp` W path):

* tile `TM=128` = 64 gate + 64 up rows, `TN=64` tokens, 256 threads (TX=16 × TY=16), `RM=8` (4+4), `RN=4`, `TK=32`, double-buffered W/X, per-32 fp16 W scale flush, **fused SiTU + 40-B Q8_1 epilogue copied verbatim** from `gemm_mmq_gu_q8.comp:main()`.
* W: int8 ring, row stride K, slot via `hot_slot[expert]`, scale plane-major `[kb][row]` per slot.
* X: canonical Q8_1 (8-B loads, as the engine stores it).
* Per-expert `ffn_*_exps.scale` (F32) applied in the epilogue, like the shipped kernel.
* down variant: `TM=128` rows of D, `K=ff=1152`, f32 store.

### Shader stats (`MESA_SHADER_CACHE_DISABLE=1 RADV_DEBUG=shaderstats`)

| kernel | SGPR | VGPR | spills | LDS | scratch | subgroups/SIMD |
|---|---|---|---|---|---|---|
| `gu_i8` (fused SiTU+Q8_1) | 108 | **112** | **0** | **14,336 B** | 0 | 9 (2 WG/CU) |
| `dn_i8` (f32) | 108 | **112** | **0** | 14,336 B | 0 | 9 |

→ **The ≤128 VGPR / 0 spill / ≤16 KiB / 2 WG/CU bar is met.** The spec's §4.1 budget is correct (it forgot the 2×1 KiB `Ws`/`Xs` double buffers, immaterial).

### Numerics

* `verify_gemm` (down, 128 rows × 64 tokens vs CPU int32-dot reference): **PASS**, max rel 1.5e-5 (f32 order).
* `verify_gu` (fused SiTU + Q8_1, 2 × 32-value blocks vs CPU reference): **all 64 quantized bytes identical**; one block scale differed by **1 f32 ulp** (0.538684964 vs 0.538684905, CPU-vs-FMA contraction, not a kernel defect). The epilogue contract is therefore sound.

### Throughput (median of ≥1024 timestamped dispatches, 8 experts/batch, 128 experts/layer-unit, 64 tokens/expert)

| variant | TOPS | ms / layer-unit | ×192 → ms / pass |
|---|---|---|---|
| `gu` 8-slot ring (42.5 MB, L2) | **34.03** | 2.556 | 491 |
| `gu` 8-slot ring, W-scale multiply **removed** | 36.88 | 2.358 | 453 |
| `gu` 128 slots (680 MB, DRAM) | 28.35 | 3.068 | 589 |
| `dn` 8-slot ring | **32.63** | 1.333 | 256 |
| `dn` 128 slots | 26.71 | 1.628 | 313 |
| `gu+dn` 8-slot | 32.47 | 4.018 | 771.5 |
| **e2e** 16×(dequant+barrier+gu+dequant+barrier+dn) | 21.9 | **5.953** | **1,143** |
| dense reference `gemm_i8_pure` 64×128, n=1024 | 41.06 | — | (baseline sanity) |

The 41.2 TOPS recipe does **not** transfer: the dense kernel's N is 128 tokens per tile; the MoE shape gives 64 tokens/expert, so W staging is amortized over half the MACs (same 128-row W stage, half the X work). Measured −17 %. Removing the scale flush recovers only +8 %.

---

## 2. BLOCKERS

### B1 — No reuse exists to amortize; the whole premise inverts at 64–128 tokens/expert (fatal)
`moe_route` caps items at `moe_gu().0` tokens (64, or 128 with `CHERRY_MOE_TN128`). At chunk=1024, 8192 pairs / 128 experts = **64 tokens/expert = exactly one item**, so the current GEMM decodes each int8 weight **once**. Dequant-to-VRAM then adds:
`read IQ3 (2.03 MB) + write int8 (5.31 MB) + write scales + read int8 back (5.31 MB)` per expert vs the baseline's single 2.03 MB read.

Measured consequence: staging 1.27 ms/unit (traffic-only, **zero** IQ3 decode) on a 4.02 ms/unit GEMM → **5.95 ms/unit e2e vs 5.08 ms/unit baseline**.

**Fix (required):** do not ship the MoE staging at the shipped prefill operating point. Re-open only if all hold: (a) tokens/expert ≥ 256–512 (i.e. chunk ≥ 8k, or >2–4 items per expert), (b) a TN = 128 tile (the dense 64×128 shape, 40.7 TOPS) to restore N-amortization, (c) the native-scale lossless dequant (§5). Even then the win is ~700 ms vs ~1,400 ms *baseline at that chunk*, i.e. an 8k-prefill lever, not the 4k benchmark.

### B2 — `K = ff = 1152` is not a multiple of 256: the per-256 superblock format is invalid for `down`
Spec §1 sizes `icr_sc_dn = 8 * 2304 * (1152/256) * 4 = 331 KB`; `1152/256 = 4.5`. There is no such superblock. The GEMM's "one W scale per 256 K" also cannot address the last 128 values.
**Fix:** per-32 scales (36 blocks for down) or per-16 (72). This also changes the scale plane size: fp16 per-32 = 1.33 MB (not 0.33 MB).

### B3 — The per-expert F32 weight scale is missing from the push (silently wrong outputs)
The shipped fused kernel does `sc = F32(p.scale).v[e]` (`gemm_mmq_gu_q8.comp:484`) and multiplies both gate and up accumulators by it before SiTU. The stored tensors are in a scaled representation: measured `ffn_gate_up_exps.scale` ≈ **5.0e-5** (IQ3), `ffn_down_exps.scale` ≈ **±0.02** (NVFP4, signed). The spec's push list (`w_ring,x,y,tick,list,items,scale_ring,hot_slot`) has only the *int8 scale plane*; without `expscale` the result is ~2·10⁴× too large (gu) and sign-flipped per expert (dn).
**Fix:** add the pointer and the epilogue multiply (the prototype's `esc`).

### B4 — `pitems2` is the down-projection item list, not a free "cold" list
`engine.rs:3301`: `if xdiv == 1 { (moe_dn().0, &b.pitems2, …) }` — down reads `b.pitems2`. Spec §5 and §1 repurpose it as `pitems_cold`; that corrupts the down GEMM.
**Fix:** hot gu/dn lists and cold gu/dn lists are four lists (a few KB), or keep `pitems/pitems2` for hot and add `pitems_cold/pitems2_cold`; `gemm_moe` must take the list as an argument.

### B5 — `hot_threshold = 32` classifies ~100 % of experts as hot; the cold path is dead and the ring cycles 16×
8192 assignments / 128 experts → mean 64/expert/visit; under the trained balance loss, cnt ~ Binomial(8192, 1/128), sd ≈ 8, so `P(cnt < 32) = P(z < −4.0) ≈ 3·10⁻⁵` → **~0.004 experts per layer-visit**. Every expert is hot; the 8-slot ring is rewritten 16 times per visit. There is also no LRU to implement: the access sequence is deterministic and every slot is evicted by the next batch.
**Fix:** remove hot/cold, or define hot by economics (`tokens/expert ≥ H`, H from B1), not by 32.

### B6 — The dequant recomputes `d = max|w|/127`; the native scale is exact and cheaper
Measured on the real GGUF (64 rows/expert, one expert each):

| fmt | `max/127` + fp16 (spec) | **native per-32 scale, fp32** | native, fp16 |
|---|---|---|---|
| IQ3_XXS | 0.005157 | **0.000000 (bit-exact)** | 0.000217 |
| IQ2_XXS | 0.005070 | **0.000000 (bit-exact)** | 0.000203 |
| IQ4_NL | 0.000802 | **0.000000** (d already fp16) | 0.000000 |
| IQ2_XS / IQ2_S | 0.005741 / 0.005622 | n/a (native is per-16) | — |
| NVFP4 | 0.005795 | n/a (native is per-16) | — |

IQ3/IQ2XXS/IQ4NL values are `db × integer-grid`, so storing the grid as int8 with `db` as the scale is **exactly** the native dequant. The max-scan is both lossy and wasted work.
**Fix:** transcode with the native scale (`d` for IQ4_NL; `d·(0.5+s)·0.5` for IQ3, `·0.25` for IQ2XXS) in **fp32** (fp16 costs 2·10⁻⁴). For IQ2_XS/S and NVFP4 use per-16 scales (the shipped kernel already has a HALF_SCALE flush for exactly these formats) → also exact.

### B7 — Down push semantics are wrong (`xdiv`)
Spec §4.2: `xdiv = top_k` for down. In `gemm_moe`/`gemm_mmq_gu_q8`, `xdiv` is *pairs per x row*: gu = top_k, down = **1** (down's x rows are the pair rows). As written, down would read act row `pair/top_k` → wrong rows.
**Fix:** `xdiv = 1` for down; `top_k` only for gu.

### B8 — SoA toggle
`CHERRY_GATE_UP_SOA=1` repacks `ffn_gate_up_exps` into plane-major bytes at load. The deployed TOML leaves it off, but the dequant as written assumes canonical 98-B/66-B records and would misread a repacked tensor.
**Fix:** gate the arm on `gu.soa.is_none()` (or write the plane-aware reader, which the MMQ already has).

---

## 3. MAJOR

* **M1 — throughput projection.** Spec §8: 662→331 and 314→157 (exactly 2.0×) and §4.1 "pure v_dot4 at ~50 TOPS". Measured shape ceiling: 34.0 (gu, TN=64), 32.6 (dn). The 41.2 figure is the dense N=128 tile; 50 TOPS was never measured for this operator (the dense spec's own ceiling is 43.6 with a free scale, 48.2 for a no-scale probe at n=8192).
* **M2 — staging cost estimate off by ~100×.** §1 "re-dequant 0.036 ms, negligible"; §8 "dequant overhead ~2 ms total". Measured: 0.921 ms (gu) + 0.348 ms (dn) per layer-unit at ≥1 TB/s with L2-resident slots and a *fabricated* (decode-free) source; 244 ms/pass at 192 units. The 0.036 ms is one 8-expert batch at IC bandwidth; the spec never multiplies it by 16 batches × 192 units, and it omits the IQ3 source read and the whole down projection.
* **M3 — barrier/dispatch overhead.** 16 batches × (dequant + barrier + GEMM + barrier) per projection = 64 dispatches and 64 barriers per layer-unit vs the shipped 3–4. Measured e2e − (gu+dn+staging) = **0.62 ms/unit ≈ 118 ms/pass**.
* **M4 — "raise the ring to 16" is a pessimization.** 16 slots = 127.4 MB of weights (143 MB with fp32 scales) ≈ the whole 128 MB IC and 2.3× the measured L2-friendly working set. Measured 128-slot (DRAM) gu = 28.4 TOPS vs 34.0 → the mitigation costs another 17 %.
* **M5 — §8's "−649 ms combined with Stage 1 (−161 ms)" is wrong twice.** The dense spec itself measures 269–283 ms (not 172–200) and rejects the 51–59 TOPS target; Stage 1's own honest saving is −50…−64 ms. And the MoE line ignores its own 244 ms staging.
* **M6 — the ring's per-expert scale plane must be plane-major `[kb][row]`** for the 128-row coalesced 2-B read; the spec's `scale_dst[slot] once per 256-block` writes are fine, but a row-major `[row][kb]` layout turns the GEMM's scale read into 128 scattered 2-B transactions per K-step (not measured here, but it is the same reason the dense kernel chose plane-major).
* **M7 — selftest §7.6 "occupancy gate"** cannot assert "≤128 VGPR" from inside the test process: shaderstats is a driver artifact, VGPR allocation can change with the Mesa version. Make it a recorded golden file / CI artifact, and keep the byte-parity tests as the gate.
* **M8 — `spec == 2` allocation parity.** The spec never says where the 67.7 MB is allocated. It must be gated on `pf_moe_i8_on() && spec != 2` (and the boot-frozen arm), or a spec-2 verify run allocates the ring and changes the pool sizing → breaks "spec=2 bit-identical".
* **M9 — model identity in the spec is wrong, and it matters.** Actual (asserted at `model.rs:96`): **128 experts, top_k 8, 24 layers, ff=1152, D=2304** (Inkling-2-Mini), not "512 experts top-10, 48 layers, Qwen3.8". 48 is the number of *visits* per chunk (`n_layer 24`, `passes 3`, core 6..18). Consequences: ring coverage 8/128 (not 8/512), `moe_route`'s `cnt[128]` shared arrays are already at their cap, and every "16 batches" figure is per 128-expert visit, which is correct by accident.
* **M10 — `gu_fuse_q8_layer` already encodes the eligibility** (fmt 9, or IQ2 6/7/8 behind `mmq_iq2()`, SoA-aware; down `mmq_fmt` or IQ4_NL). The spec's "9/8 gu, 10/11 dn" restatement is stale; call the function, don't paraphrase it.

---

## 4. MINOR

* m1 — push layout: the prototype's exact 104 B (`8×u64 + 8×u32 + 2×f32`) with `_Static_assert`; the spec's count/ABI sketch (108 B, "pad to 112") is loose. Assert the same bytes in Rust and the shader.
* m2 — `n`, `acc` push fields are unused in the gu variant; keep the ABI or drop them consistently.
* m3 — dequant grid `z=8` must map `z → slot` in the same order `hot_slot` does; the spec doesn't state it.
* m4 — down's per-expert F32 scale is **signed** (±0.02); never `max()`/clamp it.
* m5 — `b.act` check `n·top_k·(ff/32)·40 ≤ b.act.bytes` is already asserted at n ≤ 2048 (23.6 MB of 75.5 MB); fine.
* m6 — the spec's "one barrier after the whole dequant dispatch" is not enough: one barrier before each batch GEMM *and* one after it (before the next batch's dequant overwrites the slots). My e2e includes both.
* m7 — replay bit 27 is unused by every `ARM_*` constant (grep-verified; the arm block is 0 and 4–25). Bit 26 is not assigned either but is claimed by the Stage-1 dense spec — keep 27.
* m8 — spec §1's `icr_sc_gu = 663 KB` is arithmetically right for per-256 fp32; with per-32 fp16 it is 2.65 MB (fp32 5.31 MB) — update the VRAM line.

---

## 5. Quality: exact real-GGUF numbers (IQ3_XXS, IQ2, NVFP4, IQ4_NL)

Real `Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf`, 64 rows of one expert per format, exact ggml decode (`dq.glsl` field offsets, `gguf_tables.rs` codebooks), fp16 scale stored then used for the requant (as a kernel would).

`relL2 = ||W − rec|| / ||W||` (staging error only, relative to the already-quantized dequant).

| fmt | layers in model | row | per-256 | **per-32 fp16 (spec)** | per-16 | native per-32 fp32 |
|---|---|---|---|---|---|---|
| IQ3_XXS | 15 gu | 0.00867 | 0.00712 | 0.00516 | 0.00470 | **0 (exact)** |
| IQ2_XXS | 1 gu | 0.00768 | 0.00673 | 0.00507 | 0.00481 | **0 (exact)** |
| IQ2_XS | 1 gu | 0.00875 | 0.00769 | 0.00574 | 0.00513 | n/a (native/16) |
| IQ2_S | 7 gu | 0.00856 | 0.00754 | 0.00562 | 0.00502 | n/a (native/16) |
| NVFP4 | 20 dn | 0.00802 | n/a (K=1152) | 0.00580 | 0.00540 | n/a (native/16) |
| IQ4_NL | 4 dn | 0.00782 | n/a (K=1152) | 0.00080 | 0.00273 | **0 (exact)** |

Interpretation vs the native quant error (audit estimates: IQ3 0.04–0.06, IQ2 0.08–0.12, NVFP4/IQ4_NL 0.012) — the **added error variance** is `(stage/native)²`:

| fmt | stage err | native err | added variance | added relL2 |
|---|---|---|---|---|
| IQ3 | 0.00516 | 0.05 | **+1.1 %** | +0.5 % |
| IQ2_XXS | 0.00507 | 0.10 | **+0.26 %** | +0.13 % |
| IQ2_XS/S | 0.0057 | 0.10 | +0.33 % | +0.16 % |
| NVFP4 | 0.00580 | 0.012 | **+23 %** | +11 % |
| IQ4_NL | 0.00080 | 0.012 | +0.4 % | +0.3 % |

So the user's premise is **half right**: per-32 **native** scales are **bit-exact** for IQ3_XXS / IQ2_XXS / IQ4_NL (the codebook values are integers, `max|q|` = 62/43/127 ≤ 127), and near-lossless for IQ2_XS/S and NVFP4 (which carry per-16 native scales; per-16 int8 restores exactness). Per-32 **max/127** recompute (what the spec specifies) is *not* lossless: 0.5 % on IQ3/IQ2, 0.6 % on NVFP4 — still small, but 25× worse than the free alternative. No X change (X stays Q8_1 per-32) → zero added activation KL.

KL consequence: model-level KL scales with error variance, so the stage adds ≈1 % of the IQ3 layers' KL, ≈0.3 % of IQ2, ≈23 % of the NVFP4 down projection's KL, ≈0.4 % of IQ4_NL's. All inside the gate, but NVFP4 is the item to watch, and it is the one the spec's per-32 max/127 format penalizes most.

---

## 6. Ring, VRAM, barriers, and the "hot" set

**VRAM (verified sizes):**

| item | bytes | note |
|---|---|---|
| `icr_gu` 8 × 2304 × 2304 int8 | 42,467,328 (40.5 MiB) | spec correct |
| `icr_dn` 8 × 2304 × 1152 int8 | 21,233,664 (20.25 MiB) | spec correct |
| scales, per-32 **fp16** | 2,654,208 + 1,327,104 = 3.98 MB | spec's 0.99 MB is per-256 and invalid for dn |
| scales, per-32 **fp32** (lossless) | 7.96 MB | recommended |
| `hot_slot` + 4 item lists + n_hot | < 8 KB | but see B4 |
| **total** | **67.7 MB (fp16) / 71.7 MB (fp32)** | fits ~558 MiB with ~490 MiB headroom |

VRAM is not a blocker. `XQ2_BYTES = 23,003,200` (21.9 MiB) is already allocated; the ring is 3× that and still fits.

**Barrier/ring synchronization.** Per layer-unit (one 128-expert visit): 16 × (dequant 8 slots → barrier → gu GEMM over 8 items → barrier → dequant dn → barrier → dn GEMM → barrier). Correctness is achievable — the ring is only re-staged per visit and the batch barriers serialize slot reuse — but the measured cost is **+0.62 ms/unit (~118 ms/pass)** and it serializes what used to be one large indirect dispatch into 64 tiny ones. The spec's §5 is not implementable as written: it alternates four different designs for the per-batch item list, and its "call `moe_route` per batch with e_start/e_end" requires extending the single-WG `moe_route` (11-word push, `cnt[128]`/`offs[129]` shared) with range+hot_only and a `hot_slot` output, plus a new `moe_hot_batch.comp` — all unspecified in layout/push/asserts.

**Hot/cold reality.** See B5: threshold 32 → essentially zero cold experts. The useful threshold for *economics* is not 32 but ≈ 4× the item cap (256 tokens) — at which point, at chunk=1024, no expert qualifies either (64). The split only becomes meaningful at chunk ≥ 4096–8192, where the baseline's own decode also amortizes better.

---

## 7. Why the numbers cannot reach the target

Target 590–630 ms ⇒ 39.7–42.1 TOPS **on the MoE shapes**, *including* all staging.

Measured upper bounds:
* pure int8 GEMM, 8-slot ring: 771.5 ms (32.5 TOPS).
* if the GEMM were magically the dense 41.2 TOPS: 608 ms — already at the target's edge with zero staging.
* add the measured staging floor 244 ms (no decode at all): **852 ms** = −124 ms, not −368.
* add the real decode ([INFERENCE] the baseline's 662 − 405 = 257 ms gu gap at 41.2 TOPS is the one-shot decode/staging cost; a standalone kernel can at best halve it) and the barrier overhead: 1,000–1,150 ms.

Measured e2e: **1,143 ms**. The −350 ms target is above the theoretical ceiling of this design at 64 tokens/expert by ~250 ms.

---

## 8. What would change the verdict (blueprint)

**Do not ship the MoE ring at the current prefill point.** If the owner overrules and wants the largest measured MoE win, the order of levers is:

1. **Tile/chunk first, no staging** (free): `CHERRY_MOE_TN128=1` + chunk 2048 halves the baseline's item-decodes (12,288 vs 24,576 per pass) and widens N to 128. [INFERENCE from the measured 405/257 and 203/111 dot/decode split] baseline ≈ 534 (gu) + 259 (dn) ≈ **793 ms**, with *no new kernel*. This is the real lever and it is already in the tree.
2. **Only then**, if tokens/expert ≥ 256 (chunk ≥ 8k or an explicit expert-stationary schedule), the hybrid becomes positive: native-scale lossless dequant (B6) + TN=128 tile (40.7 TOPS) + 8-slot ring → ≈ 645 ms GEMM + ≈ 60 ms staging ≈ **705 ms vs ≈ 1,430 ms** baseline at 4 items/expert. That is an 8k-prefill lever (the 16k run), not the 4k benchmark.
3. If pursued, the kernel is already validated here: copy `gemm_moe_i8.comp` (112 VGPR, 0 spills, 14,336 B, 2 WG/CU, byte-exact epilogue), add `esc`, use `xdiv=1` for down, plane-major native scales, four item lists, arm bit 27, gated on `pf_moe_i8_on() && spec != 2 && !gu.soa`.

**Dense Stage 1 is unaffected by this audit** and remains the correct first step (its own measured ceiling is 43.6 TOPS; 269–283 ms vs 333 ms, i.e. −50…−64 ms), but do not carry its −161 ms into any plan.

---

## 9. Repro

```
cd /tmp/moei8probe && ./compile.sh
MESA_SHADER_CACHE_DISABLE=1 RADV_DEBUG=shaderstats /tmp/i8probe/i8probe stats spv/gu_i8.spv  # 112 VGPR, 0 spills, 14336 B
./moe_probe verify            # fused SiTU+Q8_1 vs CPU: 64/64 bytes, 1-ulp dx
./moe_probe verify_gemm       # down GEMM vs CPU: PASS (1.5e-5)
./moe_probe bench_gu          # 34.03 TOPS ring=8
./moe_probe bench_dn          # 32.63 TOPS ring=8
./moe_probe bench_pair        # 771.5 ms/pass
./moe_probe deq_gu; ./moe_probe deq_dn   # 176.8 + 66.9 ms/pass traffic floor
./moe_probe e2e               # 1143 ms/pass  <- the verdict
NSLOT=128 ./moe_probe bench_gu            # 28.35 TOPS (DRAM)
python3 quality.py            # relL2 table (max/127, per-256, per-32, per-16)
python3 native_scale.py       # exact native-scale table (0 for IQ3/IQ2XXS/IQ4NL)
```

Caveats: GPU timings are medians from ≥1,024 timestamped dispatches, with fabricated but realistic int8/Q8_1 data (no effect on time); the e2e interleaves gu/dn staging (only one ring hot at a time — the spec's both-rings-hot order is strictly worse on the 128 MB IC); the staging probe's dn source was 2/3 of the real NVFP4 bytes (≤ +12 ms/pass, does not change the sign); the "2 chunks" figure is derived from measured per-unit components, not separately measured.
