# L-026 prep — next prefill roofline leap after L-023b (read-only, zero GPU/Cargo/git)

Date 2026-11-28. Only this file was written; no repo file, GPU, Cargo or git operation was used.

**State check (important).** The working tree does **not** yet contain L-023b: `gemm2.comp:28-34` still has full-size `Wt/Xt`, no `Xabs`, no `WTf`, no `Bnew`; `engine/src/engine.rs:58-59` has `gemm2_f16()` default OFF and `engine.rs:1248/1373` pass only 12 spec values (ids 0..11). L-023b is a handoff spec (`plan-l023b-unified-prefill-leap.md:1-5,398-404`). Therefore **all "after L-023b" numbers below are projections** from (a) the shipped per-kernel AUX_PROF dump at 32k, (b) the measured L-020a5b MoE-only speed A/B that L-023b restores (`engine/LOG.md:1786-1807`), and (c) L-023b's own gate targets. Items not directly measured are marked `[INFERENCE]`, with the formula shown.

Sources: `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/{attn_pf.comp,gemm2.comp}`, `engine/src/{engine.rs,gpu.rs,model.rs,selftest.rs}`, `engine/LOG.md`, `bespoke-infer/kernel-kb/{records/2026-11-28_gemm2-attn-pf_fp16-lds-staging_attempt01.md,hardware/gfx1030/*}`, scratch `report-prefill-wedge-and-deep-decode.md`, `plan-l023b-unified-prefill-leap.md`, `plan-stage20a5b-gemm2-vpkfma.md`, `note-l023-f16-postmortem.md`, `research-iq3-rdna2-roofline.md`, and `/tmp/f32k512.log`, `/tmp/f32k1024.log`, `/tmp/f49152.log`.

---

## 1. Time fractions after L-023b (32k and 131k)

### 1a. Measured baseline (pre-L-023b kernel dumps)

`AUX_PROF` 32k, **512 rows/chunk** (`/tmp/f32k512.log:4-33`; wall 53.87 s; sum of all 28 tagged families = 53,523.71 ms = 53.52371 s):

| family | ms | share of 53.52371 s |
|---|---:|---:|
| MoE `gemm_gate_up` (`f32k512.log:5`) | 16,791.38 | 31.37 % |
| `attn_pf` (`:6`) | 13,077.31 | 24.43 % |
| MoE `gemm_down` (`:7`) | 8,900.78 | 16.63 % |
| dense `q`,`k`,`v`,`o` (`:8,9,11,12`) | 2,985.40+2,947.99+1,118.36+1,113.95 = **8,165.70** | 15.26 % |
| `gate`+`router` (`:10,20`) | 3,039.08 | 5.68 % |
| all other 20 families | 6,588.54 | 12.31 % |

So pre-L-023b: MoE total 25,692.16 ms (48.0 %), `attn_pf` 24.4 %, dense Q/K/V/O 15.3 %, other 27.6 % (of which `attn_merge` only 309.69 ms = 0.58 %, `:17`).

`AUX_PROF` 32k, **1024 rows/chunk** = live `serve` shape (`/tmp/f32k1024.log:4-33`; `serve.rs:445` keeps 1024 up to 32k — `LOG.md:2028`, `report...md:28-30`): sum 43,574.11 ms; `attn_pf` 10,758.98 (24.7 %), MoE 20,178.07 (46.3 %), dense Q/K/V/O 6,577.43 (15.1 %), other 6,059.63 (13.9 %).

131k has **no per-kernel dump** in the artifacts (`report...md:24` only records 310–339 s at 512 rows; `LOG.md:1805` gives 338.53 s FP32 baseline). Derivation `[INFERENCE]`:

- All non-attention families scale with token count: 131,072/32,768 = 4 exactly (same 48 visits, 256 vs 64 chunks). Non-attn 32k = 53.52371 − 13.07731 = 40.44640 s → 161.78560 s at 131k.
- Load overhead is the 32k wall/kernel gap: 58.54 − 53.52371 = 5.01629 s (`LOG.md:1805` wall; `f32k512.log:3` load 4.6 s). GPU-sum 131k ≈ 338.53 − 5.01629 = **333.51 s**.
- By subtraction `attn_pf`(+merge) 131k ≈ 333.51 − 161.79 = **171.73 s = 51.5 %**. Cross-check with depth physics: 32k→49k chunk-1024 dumps (`f32k1024.log:6` 10,759 ms / 1,536 dispatches; `/tmp/f49152.log:6-7` 22,430 ms / 2,304 dispatches) give per-chunk full-visit cost 8·F32 + 40·S = 0.3362 s and 8·(1.5 F32) + 40·S = 0.4673 s ⇒ F32 = 0.03278 s/full visit/1024 rows, S = 0.00185 s/SWA visit; scaled to 512 rows, 4× depth, 256 chunks → 163 + 12 ≈ 175 s. The two independent estimates agree within 2 %.

### 1b. Apply L-023b's measured speed mechanism

L-020a5b (MoE-only packed f16, no WTf) walls: 58.54→48.12 s at 32k (−17.8 %) and 338.53→291.33 s at 131k (−13.9 %) — `LOG.md:1802-1807`. L-023b restores that mechanism (`plan-l023b...md:398-401`) and adds WTf with a gate of ≥3 % extra at deep32k (`:369-371`). Convert wall deltas to kernel-domain MoE scale factor `r` (only MoE gemm2 changes; `engine.rs:1373` is the only MoE `gemm2` pipe):

```
load      = 58.54 − 53.52371                 = 5.01629 s
Δ32_gpu   = (58.54−48.12) × 53.52371/58.54   = 9.5271 s
r32       = 1 − 9.5271 / 25.69216            = 0.6292   (1.59× MoE)
f131      = (338.53−5.01629)/338.53          = 0.9852
Δ131_gpu  = (338.53−291.33) × 0.9852         = 46.5006 s
r131      = 1 − 46.5006 / (4×25.69216)       = 0.5475   (1.83× MoE)
r_central = (r32+r131)/2                     = 0.5884   (1.70× MoE)
```

WTf only applies to FMT=9 IQ3_XXS gate_up (13 of 24 expert tensors — GGUF parse below; `dq16.glsl:9` limits dq16 to FMT 6..11; down is NVFP4/IQ4_NL). L-023b's ≥3 % deep32k overall gate ⇒ WTf saving ≈ 0.03 × 42.94 = 1.29 s at 32k, ×4 = 5.16 s at 131k `[INFERENCE]`.

**Result — post-L-023b GPU-time shares `[INFERENCE]`:**

| family | 32k, 512 rows (42.94 → **41.66 s**) | 32k, 1024 rows live (35.27 → **34.21 s**) | 131k, 512 rows (287.0 → **281.9 s**) |
|---|---:|---:|---:|
| dense gemm2 Q/K/V/O | **19.6 %** | **19.2 %** | **11.4 %** |
| `attn_pf` (+0.6 % merge) | **31.4 %** | **31.4 %** | **60.0 %** |
| MoE gate_up (`gemm_gate_up`) | **16.6 %** | 21.7 % | **9.6 %** |
| MoE down (`gemm_down`) | **12.6 %** | 11.3 % | **7.3 %** |
| all other kernels | **15.8 %** | 17.7 % | **9.2 %** |

MoE total (gate_up+down): 29.2 % at 32k/512, 33.0 % at 32k/1024, 16.9 % at 131k. Sensitivity: using `r=0.6292` instead of 0.5884 moves the 131k `attn_pf` share to 59.2 % and 32k `attn_pf` to 30.6 %; using `r=0.5475` moves them to 60.9 % / 32.2 %. **Conclusion: after L-023b the only large remaining lever is `attn_pf`, which grows from ~31 % at 32k to ~60 % at 131k; MoE down and dense Q/K/V/O together are ~19 % at 32k and ~19 % at 131k.**

---

## 2. Can dense gemm2 (Q/K/V/O) safely use prescaled `v_pk_fmac_f16`?

**Short answer: the prescale mechanism itself is range-safe, but a blanket dense flip is not KL-safe today; do not include it in L-026.**

### 2a. Actual dense quant formats (read-only GGUF header parse of `/mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf`, 744 tensors)

`model.rs:106-123` maps GGUF ids: fmt 1=BF16, 2=Q8_0, 3=Q4_K, 4=Q5_K, 5=Q6_K, 6=IQ2_XXS, 7=IQ2_XS, 8=IQ2_S, 9=IQ3_XXS, 10=IQ4_NL, 11=NVFP4. Counts per tensor name (24 physical layers, visited twice):

| tensor | formats (counts) |
|---|---|
| `attn_q.weight` | Q8_0 12, Q6_K 6, Q5_K 3, Q4_K 3 |
| `attn_k.weight` | Q8_0 18, Q6_K 3, Q5_K 3 |
| `attn_v.weight` | Q8_0 20, Q6_K 4 |
| `attn_output.weight` | Q8_0 19, Q6_K 5 |
| `attn_gate.weight` / `attn_rel.weight` | Q8_0 18/13, Q5_K 5/2, Q6_K 1/9 |
| `attn_sink_proj.weight` | BF16 (fmt 1), 24 |
| `output.weight` | Q5_K; `token_embd.weight` Q4_K |
| `ffn_gate_up_exps.weight` | IQ3_XXS(fmt9) 13, IQ2_S 9, IQ2_XXS 1, IQ2_XS 1 |
| `ffn_down_exps.weight` | NVFP4(fmt11) 20, IQ4_NL(fmt10) 4 |

Therefore: **dense Q/K/V/O use block-K formats fmt 2/3/4/5 (Q8_0/Q4_K/Q5_K/Q6_K), not IQ3 grid fmt 9.** `dq16_fmt()` is false for them (`dq16.glsl:9`), so the `WTf` table in L-023b gives them zero benefit; `WTf_ON` is explicitly `F16_MOE && FMT==9u` (`plan-l023b...md:82`).

### 2b. Safety analysis

- Dense pipe *already* receives `gemm2_f16()` at spec id 10 (`engine.rs:1248`), but `F16_MOE = FP16!=0 && MOE!=0` (`gemm2.comp:31`) makes it a no-op. L-023b keeps dense/vision on the FP32 FMA loop by design (`plan-l023b...md:30-38`, `engine.rs:236` passes literal `0` as id 12).
- **X range:** per-token `Xabs` prescale (`plan-l023b...md:152-189`) bounds `|Xt16| ≤ 64` for any input magnitude, including unnormalised vision `sc.merged` (`plan-stage20a5b...md:124-125`) and the normalized attention inputs (`engine.rs:1771-1774`, `plan-stage20a5b...md:115-116`). The L-023b plan's "unnormalized intermediates" objection therefore applies to **Wt**, not X.
- **W range (real blocker):** overflow condition is `64 · max|Wt16| · (TK/2) < 65504` ⇒ for TK=16, `max|Wt16| < 32` (`plan-l023b...md:206-207`, `plan-gemm2-prescaled-vpkfma.md` Wt check). That bound was assumed, never instrumented, for IQ3 experts; for dense fmt 2/3/4/5 the dequantized magnitudes come from different codebooks (Q8_0 `d·int8`, K-quant superblock scales) and are **unmeasured**. Requiring `max|Wt16| < 32` across every dense tensor is a hard, currently unverified gate.
- **KL exposure:** Q/K/V/O feed the attention logits and KV cache directly; the router/gate/vision projectors share the same pipe (`engine.rs:1196,1248`). L-020a5b showed that a packed-f16 MoE accumulator gave −13.9 % wall but **every** logit row NaN/top-1 0 (`LOG.md:1795-1807`); L-023's fix was a barrier + finite guards (`note-l023-f16-postmortem.md:1-8`). Dense has no expert `sc` rescaling at flush (`gemm2.comp:301` uses `sc=1.0` in dense mode, `engine.rs:1242` pushes `.f(1.0)`), so any per-token scale error lands directly in hidden states. The KL contract (`plan-l023b...md:366-368`: nonfinite 0, Δkl_mean ≤5e-4, Δkl_p99 ≤1e-3) has never been run for dense f16.
- **Occupancy is not the blocker:** dense tile TM=128, TN=128, TK=16 (`engine.rs:1248` spec `[fmt,0,16,8,16,ks,0,0,8,...]`), so full f16 mirrors cost `Wt16 16·32·8 = 4,096 B`, `Xt16 4,096 B`, `Xabs[128] = 512 B` → LDS ≈26.8 KiB `[INFERENCE]`, still 2 WGs/CU. The blocker is numeric, not LDS.

**Verdict:** feasible only after a separate stage with (1) a temporary `max|Wt16|` sentinel over all fmt 2/3/4/5 tensors, (2) per-tensor f16 accumulator error instrumentation, (3) bit/KL A/B including vision 6/6. Not a zero-risk step; ROI is only ~19 % of 32k / ~11 % of 131k time, with at most ~1.7× on that slice.

---

## 3. Can `attn_pf.comp` use packed FP16 for QK^T / PV with FP32 online softmax?

### 3a. Current mechanism

`attn_pf.comp:16,26,32-42` already stages `Ks16/Vs16` and mirrors `qv` into `q16`, but `dot4_f32_f16_()` **converts both operands back to f32** (`:37-43`) and `:221,230` use those scalar f32 dots/adds. The online softmax state `m`, `l`, `acc[8]` stays FP32 (`:103-105,227-232`) — this is why the KL gate passed. The price: RADV/ACO emitted **zero** `v_dot2_f32_f16` and zero `v_pk_fma_f16` for this pattern (`LOG.md:1628-1631`, kb record ISA section); the f16 round-trip only cut LDS traffic, buying −4.4 % @32k / −8.6 % @131k, and the toggle was rejected because 10 `attn_pf ... prefill` fixture checks exceeded the FP32 band (l-rel 1.0–1.6e-3, accrel 2.14e-3 vs 1e-3/2e-3) (`LOG.md:1647-1675`).

### 3b. Packed-f16 dot/PV options

- **QK^T in f16 pairs with f16 accumulator** (`fma(f16vec2,f16vec2,f16vec2)`): this is the only form that reliably emits `v_pk_fmac_f16` on gfx1030 (same lowering as `gemm2.comp:279-281` after L-023b, ISA proof `LOG.md:1788`). It breaks the FP32 score chain: 128 dims = 8 slices × 4 f16-pair MACs per slice (`attn_pf.comp:221`), so the f16 pair accumulator carries up to 32 adds per lane before the `subgroupShuffleXor` reduction (`:223-224`). With `d·scale` of order 10–20, ~1e-3 relative score error shifts `exp(sc-m)` by ~1–2 %, which is outside the Δkl_p99 ≤1e-3 gate `[INFERENCE]`. There is no per-tile rescaling trick for scores because the bias `Tb` and causal mask are applied after the dot (`:226`).
- **PV in f16 pairs with f16 accumulator**: `acc = acc*corr + pp*V` (`:230`) has a *f32* rescale factor `corr` that changes per key; an f16 accumulator cannot represent that two-level online softmax without a block-local second softmax (local `m,l` in f32, ≤16-key f16 partial accumulator flushed to f32 every KB block). That adds 63×2 f32 state values + a flush pass, and the operand error alone already failed the fixture band in L-020a5. It is not KL-safe under the current contract.
- **Mixed dot with f32 accumulate** (`v_dot2c_f32_f16`) would be ideal, but the L-020a5 ISA gate proved this GLSL pattern is not emitted by this driver; `dot(f16vec2,f16vec2)` accumulates in f16 (SPIR-V `OpDot %half`) and is unusable (`kb record: ISA gate`, `gemm2.comp:35-36`).

**Verdict:** No. Neither QK^T nor PV can be switched to packed f16 while keeping the FP32 online-softmax contract; the only measured f16 path fails the selftest band, and the KL headroom (~0.02 mean, `<5e-4` delta) is too small to absorb a new accumulator error source. Keep `CHERRY_ATTN_PF_F16=0` in L-026.

### 3c. Occupancy on RDNA2 (gfx1030, wave64, 64 KiB LDS/CU)

Exact LDS from declarations (`attn_pf.comp:28-33,44-53`), RT=21, KB=16:

```
Ks + Vs      = 2 × 16×36×16 B              = 18,432 B
Ks16 + Vs16  = 2 × 1×1×8 B (FP16=0)        =     16 B
Tb[63][17]   = 63×17×4 B                   =  4,284 B
seg_end                                    =      4 B
AKS+BKS+CVS  = 3×2×128×4 B                 =  3,072 B
                                     total = 25,808 B = 25.20 KiB  -> 2 WGs/CU (51,616 ≤ 65,536)
```

With `FP16=1` the mirrors become 2×16×36×8 = 9,216 B ⇒ **35,008 B = 34.19 KiB → 1 WG/CU** (70,016 > 65,536). This LDS drop is why L-020a5 got its 4.4/8.6 % even with no packed instruction.

VGPR `[INFERENCE]`: live per-thread state is `qv[8]` (32 regs), `acc[8]` (32), `q16[8]` (8 packed / 16 unpacked), `rq[4]` (16), plus addressing/bias temporaries ≈10 → ≥96–112 VGPR/thread. The artifacts contain no ACO dump with a `shared_size` matching 25,808/35,008 for `attn_pf` (`/tmp/isa.log` has only 16/15,372/21,248/… variants), so no exact compiler VGPR count can be quoted; with wave64 and 16k regs/SIMD, ≤128 VGPR/thread would permit 2 waves/SIMD, i.e. the FP32 build is occupancy-limited by neither registers nor LDS, whereas the FP16 build is LDS-limited to 1 WG/CU.

---

## 4. L-026 design — the highest-ROI, zero-OOB, KL-safe stage

**L-026 = "double `attn_pf`'s row tile: RT 21 → 42, FP32 math unchanged."** It attacks the ~60 % 131k bucket by halving the number of times each key block is dequantized and staged, while preserving the exact FP32 arithmetic sequence per row and 2 WGs/CU.

### 4a. Why this beats the alternatives

- Post-L-023b 131k: `attn_pf` 60 %, dense Q/K/V/O 11.4 %, MoE down 7.3 %. Even a perfect MoE-down f16 conversion is worth ≤7.3 % × (1−0.59) ≈ 3 % overall and needs the same unmeasured Wt-range work as §2. A 15 % `attn_pf` win is ~9 % overall.
- Measured sensitivity: halving only the *LDS traffic* of K/V staging (L-020a5, no fewer dequant reads) gave −8.6 % at 131k / −4.4 % at 32k (`LOG.md:1660-1666`). RT=42 halves **both** dequant/global key reads and LDS writes/reads (keys staged once per tile instead of once per 21 rows), with no numeric change. Expected 131k saving 26–44 s of ~282 s, i.e. **9–15 % overall**; 32k 3–6 % `[INFERENCE]`.
- No f16 accumulator, no new LDS mirror, no change to `m/l/acc` order → bit-exactness is achievable, which is a stronger gate than KL.

### 4b. Exact edits (execute after L-023b lands; re-read anchors at execution)

1. `engine/shaders/attn_pf.comp:24` — replace `#define RT 21u` with `layout(constant_id = 5) const uint RT = 21u;` (ids 0..3 are `kv.glsl`, id 4 is `FP16`; `gpu.rs:397-415` maps array index → constant_id automatically).
2. `attn_pf.comp:69-71` — `qlive = qi < 3u*RT`; keep lane mapping `qi=t>>2`, but wrap the per-query body (`:98-109` q/acc/m/rq loads and `:217-234` score/PV loop) in `for (uint qp=0u; qp<RT/21u; ++qp) { uint qi=(t>>2)+64u*qp; ... }`. **Do not unroll**: only one query's `qv/acc/rq` is live at a time, so VGPR count is unchanged.
3. `attn_pf.comp:44` — `shared float Tb[3u*RT][KB+1u];` (126×17 at RT=42). Bias producer `:194-215` writes `Tb[qp*63u+qi][key]`, consumer `:226` reads the same index.
4. `attn_pf.comp:61-65` — `r_lo = tile*RT`, `r_hi = min(n, r_lo+RT)`; segment handling `:73-95` and `part` writes `:236-252` stay unchanged (`b0=(r*8+g)*nch` is per row, not per tile).
5. `engine/src/engine.rs:68-71` — add `pub fn attn_pf_rt() -> u32 { env CHERRY_ATTN_PF_RT == "42" } as u32 + 21`, default 21, escape `=21`.
6. `engine.rs:2069` — append `attn_pf_rt()` as spec id 5; `engine.rs:2106` — `k.n.div_ceil(attn_pf_rt() as usize)`; `selftest.rs:1606` — append the same value to the fixture pipe.
7. No change to `PART_BYTES` (`engine.rs:141`), `ATTN_PF_SPLIT_FROM` (`:151`), `gz` replay key (`:2101-2104,2537`), or MoE/gemm2 paths.

### 4c. Zero-OOB proof

- LDS, RT=42, FP16=0: 18,432 (Ks/Vs) + 16 (tail mirrors) + 8,568 (Tb) + 4 (seg_end) + 3,072 (axes) = **30,092 B = 29.39 KiB**; 2×30,092 = 60,184 ≤ 65,536, so 2 WGs/CU is preserved. With FP16=1 it is 39,292 B (1 WG/CU) — keep the toggle OFF, do not "help" it with f16 mirrors.
- `qi` max = 63+64 = 127 = 3·42−1; `ri=qi/3` max = 42 ⇒ `r=r_lo+ri < r_hi` (the equality case is excluded by `live`); `Tb` index max = 125×16+15 = 2,015 < 126×17; `sidx` mapping (`:34`) and `Ks/Vs` indices unchanged; `part` writes unchanged; `n.div_ceil(42)` tiles cover every row exactly once. Empty partial slots `:247-252` remain bounded by `nch ≤ 10` at n=512 (`report...md:141-143`, `LOG.md:2033`).

### 4d. KL / exactness proof

Each row still performs the identical FP32 sequence: `qv` load (`:99`) → 8×`dot` (`:221-222`) → `subgroupShuffleXor` (`:223-224`) → bias (`:226`) → `m,l` update (`:227-229`) → `acc` update (`:230-231`) → partial write (`:241-246`). Only the *outer* row→workgroup mapping changes; there is no cross-row reduction, no changed sum order, and no f16 involvement. Expected `max|dlogit| = 0` vs RT=21 on the same binary; accept only bit identity (or, if a compiler reorder appears, Δkl_mean ≤5e-4, Δkl_p99 ≤1e-3, nonfinite 0 — never relax the selftest 1e-3/2e-3 fixture band).

### 4e. Gates (all after L-023b is accepted; no deploy in this stage)

- **G0 compile:** `glslc -O --target-env=vulkan1.3 -I engine/shaders` + `spirv-val` for RT=21/42 × FP16=0/1 × KV fmt 1..18; assert 6 spec ids in every `attn_pf` pipe.
- **G1 bit identity:** RT=21 with the new binary `cmp` short.tokens and deep32768 dumps to the pre-L-026 binary; `selftest` 0 FAIL, `--filter kv` 0 FAIL, `--filter vision` 6/6.
- **G2 ISA/LDS:** `RADV_DEBUG=shaders` dump must show `shared ≈ 30,092` for RT=42 (25,808 for RT=21), zero scratch/spill ops, no new packed instruction (FP16 stays off).
- **G3 correctness:** RT=42 vs RT=21 paired dumps short/deep32768/deep131072 with `AUX_NO_REPLAY=1`, `nonfinite=0`, `max|dlogit|=0` target; `journalctl` 0 `amdgpu` timeout.
- **G4 speed:** alternating 0,1,1,0 ×3 pairs, warm-up discarded, `forward --chunk 512 --last-only` at 32k and 131k; require ≥3 % median 131k win, no 32k regression >2 %; decode `bench-depth` within +2 %.
- **G5 default flip** only if G0–G4 pass: `attn_pf_rt()` default 42 with `CHERRY_ATTN_PF_RT=21` escape; rerun G1. Bookkeeping: one `kernel-kb/records/2026-11-28_l026-attn-pf-rt42_attemptNN.md` with full frontmatter + `index.md` line, `engine/LOG.md` stage entry; no bundle regeneration.

**Reject rules:** if RT=42 spills (VGPR >128 with 2 waves/SIMD), if shared >32 KiB (do not add f16 mirrors), if any fixture band fails, or if the 131k gain is <3 % — revert to RT=21 and log a dead end. Do not relax the KL or selftest bands to salvage a speed result (ground rule 3).

---

## 5. One-line summary

After L-023b, `attn_pf` is ~31 % of 32k and ~60 % of 131k prefill, dense Q/K/V/O ~19 %/11 %, MoE down ~13 %/7 %; dense f16 needs an unmeasured `|Wt16|<32` proof for fmt 2/3/4/5 and has no KL headroom, and packed f16 in `attn_pf` cannot preserve the FP32 online softmax (L-020a5 ISA + fixture gates both rejected it). Therefore L-026 doubles `attn_pf`'s row tile 21→42 (30,092 B LDS, still 2 WGs/CU, per-row FP32 math bit-identical), halving key dequant/staging at depth for an estimated 9–15 % 131k win.
