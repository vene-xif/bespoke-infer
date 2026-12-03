# Prefill Roofline Roadmap — CHERRY (`gfx1030`, RX 6900 XT)

**Baseline (`main @ 680e8c0`, `n = 2048` chunk):** **`1,658 tok/s`** (`1,182 ms` GPU / `1,210 ms` wall).
Synthesized from three independent read-only deep audits:
- [prefill_audit_gemm.md](file:///home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/prefill_audit_gemm.md) (`omp-cc-worker`)
- [prefill_audit_attn.md](file:///home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/prefill_audit_attn.md) (`omp-deepseek-worker`)
- [prefill_audit_non_gemm.md](file:///home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/prefill_audit_non_gemm.md) (`omp-beam-worker`)

---

## 1. Hardware Roofline Reality Check (`n = 2048`)

Prefill at `n = 2048` (`~19.3 TFLOPs` total, `9.4 GFLOPs/tok`) is **~50× compute-bound**, not GDDR6-bandwidth-bound:

| Ceiling | Calculation | Time (`n=2048`) | Throughput | Current Status |
|---|---|---:|---:|---|
| **GDDR6 weight BW** (`507 GB/s`) | `10.86 GB / 507 GB/s` | `21.4 ms` | `95,700 tok/s` | Not the limiter for GEMMs; limits only non-GEMM/merge/qkvr |
| **Nominal INT8 `dot4` peak** (`92.2 TOPS`) | `17.62 TF` GEMM + `0.98 TF` Attn | `~202 ms` compute | `~10,100 tok/s` | Physically unreachable at stock clocks (see below) |
| **Measured silicon `dot4` peak** (`64.2–66.8 TOPS`) | `0.726 instr/clk/lane` on NAVI21/V620 | **`263–275 ms`** GEMMs + **`~45 ms`** Attn + **`~75 ms`** Non-GEMM = **`~385–400 ms`** | **`~5,100–5,300 tok/s`** | **True physical silicon ceiling** |
| **Current (`680e8c0`)** | `818 ms` GEMM + `183 ms` Attn/KV + `181 ms` Non-GEMM + `28 ms` host | **`1,182 ms` GPU** (`1,210 ms` wall) | **`1,658 tok/s`** | **~33% of true silicon ceiling** (~3× headroom) |

> [!IMPORTANT]
> **Why we are at ~33% of the true silicon ceiling:**
> 1. **GEMMs (`817.9 ms`, 69.2%)** are limited by **operand supply & LDS occupancy**, not dot throughput: `gemm_gate_up` issues `0.711 instr/MAC` (only `0.25` are `v_dot4_i32_i8`; `1.85` non-dot instructions/dot + `28.7 KiB` LDS capping occupancy to 2 WG/CU = 50% waves).
> 2. **Attention/KV (`182.9 ms`, 15.5%)** runs FP32 `v_fma_f32` (co-limited 1:1 by 4 B/FMA LDS issue and 1 WG/CU VGPR cap), over-splits every layer into `nch = 4` (writing `4.94 GB` of mostly empty partials for `322 MB` of KV!), and launches `6.29 M` tiny `qkvr` workgroups.
> 3. **Non-GEMM (`181.2 ms`, 15.3%)** runs decode-shaped `NB ≤ 16` mat-vecs for `ctrl_down`/`ctrl_gf`, wastes `2,047 / 2,048` workgroups on `conv` mode-1 commits, round-trips `mix_a/mix_b` through global memory, leaves 44% of `situ_q8` threads idle, and runs `router` at **90×** its memory roofline.

---

## 2. The 20-Way ROI-Ordered Prefill Roadmap

*Savings are `[INFERENCE]` estimates on `n = 2048` depth-0 prefill until verified by paired GPU A/B. Overlapping items are explicitly noted; decode invariance (`bench-ram 32768`, `spec-check --widths 0..7`) is mandatory on every step.*

### Tier 1 — Immediate Surgical Wins (Highest ROI, Minimal Risk)

| ROI | Target | Change | Est. Saved (`n=2048`) | Accuracy / Risk |
|---:|---|---|---:|---|
| **#1** | `gemm_gate_up` + `gemm_down` (`622.5 ms`) | **Enable already-bit-exact `CHERRY_A256=1` + `CHERRY_MOE_TN128=1`** (`engine.rs:485,614`). Drops `RAW=1` 689-instr loader, cuts LDS `28.7 → 15.9–21 KiB` (2 → 3–4 WG/CU), cuts MoE weight-decode repeats `1.68×`. | **`-95 to -150 ms`** | **Bit-exact** already proven; needs quiet-card A/B |
| **#2** | `attn_merge` + `attn_pf` (`142.3 ms`) | **Fix `attn_chunk` prefill row-key budget** (`engine.rs:384-388`, 6 lines): derive `ck` from documented `7.3 M` row-key cap (`n >= 128` guard). Drops `nch 4 → 1` at `n=2048`, cutting partial traffic `4.94 → 1.24 GB`. | **`-33 to -36 ms`** (`-43 ms`/chunk @ 16k) | L-022 acceptance band (merge order); decode untouched |
| **#3** | `attn_merge` (`39.2 ms`) | **Consolidate 3 Q-heads/WG + `chunks == 1` zero-barrier fast path** (`attn_merge.comp`, grid `(n, 24) → (n, 8)`): contiguous 1568 B reads, 3× fewer WGs, `8.7 → 0.5 KiB` LDS when `chunks==1`. Composes with #2. | **`-20 to -31 ms`** (`-78 ms`/chunk @ 16k) | **Bit-identical**; gate decode `n ≤ 8` WG count |
| **#4** | `conv` (`31.0 ms`) | **Fix `conv` mode-1 commit grid** (`engine.rs:4767`, `conv.comp`): currently launches `grid.y = 2048` when only `i == 0` commits (`2,047 / 2,048` WGs immediately return!). Launch `grid.y = n_seq`. | **`-10 to -15 ms`** | **Bit-identical**; low risk |
| **#5** | `qkvr` (`23.0 ms`) | **Arm existing `conv_kv_fused` `kv=1` on prefill + 4 rows/WG `qkvr`** (`engine.rs:280-296`, `qkvr.comp`): `conv_kv_fused` already has bit-exact K-clip+FWHT & V-rmsnorm+FWHT (`!k.pf()` blocked it); 4× fewer `qkvr` WGs. | **`-10 to -13 ms`** | **Bit-identical**; widens existing decode fusion |
| **#6** | `situ_q8` (`13.1 ms`) | **Fix `situ_q8` workgroup utilization** (`situ_q8.comp`): resize `local_size_x 256 → 192` (`i = t*6`, `192*6 = 1152`), eliminating 44% idle threads (`112/256`). *(Interim win; later subsumed by #19).* | **`-5 to -6 ms`** | **Bit-identical**; prefill-only |
| **#7** | `kvq` (`3.84 ms`) | **Delete `kvq` f32→f16→f32 round-trip on prefill** (`engine.rs:3722`, `attn_pf.comp`, `kv_commit.comp`): `attn_pf` reads `b.k`/`b.v` f32 directly; `kv_commit` gains a source-f32 spec bit. Removes 1.2 GB + WAR barrier. | **`-3.8 ms`** | Strictly more accurate on prefill; decode `KVB` untouched |
| **#8** | `qsa_k` (`6.12 ms`) | **Stage 4-row mean in LDS + 4× unroll `wk` loads** (`qsa_k.comp:159-176`): stops all 128 lanes from redundantly loading 4 rows × 1,152 iters and recomputing the same mean. | **`-3.7 to -4.1 ms`** | **Bit-identical**; `QKB=1` prefill-only |

### Tier 2 — Non-GEMM & System-Pipeline Rewrites

| ROI | Target | Change | Est. Saved (`n=2048`) | Accuracy / Risk |
|---:|---|---|---:|---|
| **#9** | `ctrl_down` + `ctrl_gf` (`45.6 ms`) | **Prefill GEMM path for `ctrl_down` + grouped `ctrl_gain/forget`** (`engine.rs:4480-4720`): replace decode-shaped `NB ≤ 16` chunked mat-vecs (~128 dispatches/visit re-reading F32 weights) with single `k.gemm()` dispatches. | **`-16 to -26 ms`** | F32 acc order (`relL2 ~1e-7`); `k.pf()` gated |
| **#10** | `mix_a` + `mix_b` (`44.4 ms`) | **Prefill-only fused `mix_a + mix_b` in LDS** (`mix_fused.comp`, `engine.rs:2960`): compute 9×60 partials (`2.16 KiB` LDS) and reduce in one dispatch, killing `4.4 MB`/visit global `part` round-trip. | **`-15 to -20 ms`** | Verify reduction order; `k.pf()` gated (decode deadend untouched) |
| **#11** | `router` (`9.92 ms`) | **Rewrite `router` top-8 selection** (`router.comp`): currently **90×** over its `0.11 ms` memory roofline (8-round subgroup ballot over 128 experts across 2,048 tiny WGs). Use 128-thread/expert or faster top-k + multi-row WGs. | **`-5 to -8 ms`** | Verify exact tie-break / prefill-gated |
| **#12** | `x_quant` (`8.11 ms`) | **Fuse 3-norm `x_quant` into 1 dispatch + `NEED_SUM` spec** (`x_quant.comp`, `engine.rs:2345`): drop unused Q4_K `sum` ALU on non-Q4_K consumers and fuse `cur`/`msg`/`gate` norms (or promote `CHERRY_XQ_FUSE` on prefill). | **`-3 to -8 ms`** | **Bit-identical**; keep 40 B layout for decode |
| **#13** | `conv` (`31.0 ms`) | **`conv` mode-0/mode-1 barrier elimination + `conv_precombine` at `n=2048`** (`engine.rs:4730-4795`): remove redundant barriers between mode-0 & mode-1 and re-test `conv_precombine` under MMQ (previous timeout was non-MMQ). | **`-3 to -5 ms`** | **Bit-identical**; check TDR margin |
| **#14** | Host/Submit (`~28 ms` gap) | **Prune redundant `group_begin/end` barriers & pipeline CB recording** (`engine.rs:4905-5500`, `gpu.rs`): eliminate unnecessary barriers where command order suffices and reuse cached prefill CBs. | **`-5 to -10 ms`** (wall) | Verify hazard-free sync |

### Tier 3 — Compute-Roofline Breakthroughs (Attacking `818 ms` GEMMs & `103 ms` `attn_pf`)

| ROI | Target | Change | Est. Saved (`n=2048`) | Accuracy / Risk |
|---:|---|---|---:|---|
| **#15** | `gemm_gate_up` + `gemm_down` (`622.5 ms`) | **Expert-stationary persistent MoE GEMM** (`gemm_mmq_v5_persist.comp`): assign 1 WG per `(expert, row tile)` (`18 × 128 = 2,304` WGs), decode weights ONCE into LDS, stream all token items of that expert. Kills `1.48–2.48×` repeated weight decode. | **`-40 to -90 ms`** (incremental after #1) | **Bit-exact** achievable; careful double-buffer WAR sync |
| **#16** | `gemm_gate_up` (`447.0 ms`) | **Per-chunk cooperative IQ3 → signed-i8 staging plane** (`iq3_unpack.comp`, `42.5 MB` scratch): expand active 8 experts/layer to coalesced signed-i8 + f32 scales once, stripping `121 VALU + WT/SM LUT` from the GEMM inner loop. *(Partially overlaps #15).* | **`-50 to -90 ms`** standalone (`-30 to -55 ms` on #15) | **Mandatory byte oracle vs `dq.glsl`**; `+42.5 MB` VRAM (fits ~600 MiB free) |
| **#17** | `attn_pf` (`103.0 ms`) | **INT8 `v_dot4_i32_i8` QK + PV straight from KV codes + quantized relative bias (`R1 + R7`)**: `q·K = Ck[(1/s)·dot4(qa, u) + β_q]`. **4× MAC/instr, 4× lower LDS/MAC, VGPR `128 → 64–80` (2 WG/CU)**; quantize `relb`/`rq` to i8 and share across 3 heads/row. | **`-63 to -71 ms`** (**`-265 ms`/chunk @ 16k**, **`-470 ms` @ 32k**) | Uses KVarN hoist + 8-bit `q`/`p` rounding; gate on CPU mirror + prefill KL |
| **#18** | Dense GEMMs (`195.4 ms`) | **Dense GEMMs via `SPV_VALVE_shader_mixed_float_dot_product` (`v_dot2_f32_f16`, f32 acc)** (`gemm_mmq_v5_dot2.comp`): emit `OpFDot2MixAcc32VALVE` via `GL_EXT_spirv_intrinsics`, eliminating `192–384` FP flush ops/step & Q8_1 quantization error. | **`-40 to -70 ms`** | Requires `VK_VALVE_shader_mixed_float_dot_product` + ISA gate (`≥1 v_dot2`, 0 scalar fallback) |
| **#19** | `gemm_gate_up` + `situ_q8` (`460 ms`) | **Fuse `gate` + `up` row pair + SiTU + Q8_1 in `gemm_gate_up` epilogue** (`gemm_mmq_v5.comp`): keep `gate` acc in registers while computing `up` (`m0 + 1152`), emit 40 B Q8_1 directly to `b.xq`. Kills `7.25 GB` `b.gu` round-trip & deletes `situ_q8`. | **`-25 to -45 ms`** (subsumes #6) | Keep `RM=2,RN=4` halves to stay `≤32 KiB` LDS; byte-exact vs `situ_q8` |
| **#20** | GEMMs + `attn_pf` | **Micro-arch Polish Bundle**: (a) 2-ahead register/K-fragment prefetch (`-25..50 ms`, overlaps #1/#15), (b) Dense projection Uber-GEMM indirect dispatch (`-15..30 ms`), (c) Adaptive per-expert `TN32/64/128` (`-10..25 ms`), (d) `attn_pf` `KB 16 → 32` (`-5..8 ms`, spill-gated). | **`-35 to -70 ms`** combined | Bit-exact; `RADV_DEBUG=shaderstats` 0-spill gate |

---

## 3. Deduplicated Cumulative Projections (`n = 2048` & Long Context)

| Milestone | GPU Time (`n=2048`) | Throughput (`n=2048`) | `% of True Silicon Roofline (~395 ms)` | 16k Chunk Impact |
|---|---:|---:|---:|---|
| **Baseline (`680e8c0`)** | `1,182 ms` | **`1,658 tok/s`** | **33%** | Baseline |
| **After Tier 1 (#1–#8)** | `~920–995 ms` | **`~2,050–2,220 tok/s`** | **40–43%** | `-150+ ms`/chunk |
| **After Tier 1 + Tier 2 (#1–#14)** | `~850–930 ms` | **`~2,200–2,400 tok/s`** | **43–46%** | `-210+ ms`/chunk |
| **After Tier 1 + 2 + 3 (#1–#20, deduplicated)** | **`~520–650 ms`** | **`~3,150–3,940 tok/s`** | **61–76%** (GEMMs ~45–55 TOPS) | **`-500+ ms`/chunk** (~2× at 16k–32k) |
| **True Silicon Ceiling (`64–67 TOPS` `dot4`)** | `~385–400 ms` | `~5,100–5,300 tok/s` | **100%** | Theoretical bound |

---

## 4. Explicit Dead-End Exclusion List (Do Not Retry)

Grounded in `bespoke-infer/kernel-kb/deadends.md`:
- **GLSL `f16vec4` packed FP16 GEMM / `attn_pf`**: ACO emits `0` `v_dot2_f32_f16` / `v_pk_fma_f16` from standard GLSL (`+5.7%` slower) — use `SPV_VALVE` intrinsic (#18) or INT8 `dot4` (#17).
- **Full-model VRAM `i8` weight pre-unpack**: `+8–10 GiB` breaks 16 GiB VRAM budget — only per-chunk `42.5 MB` staging (#16) fits.
- **`chunk = 4096` / `2.5M+` rows**: documented ring TDR timeouts; keep `NMAX = 2048`.
- **Enlarged `16 KiB` IQ LUT**, **`WTf` constant table without byte oracle** (KL 14.5), **Split-K cap increases** (inert), **W4A4 `v_dot8_i32_i4`** (16× activation error), **`attn_pf` `RT > 21`** (spills accumulators).
