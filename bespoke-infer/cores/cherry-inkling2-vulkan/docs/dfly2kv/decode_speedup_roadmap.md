# CHERRY Inkling-2-Mini Decode Speedup Roadmap (20 ROI-Ordered Wins)

> **Target**: `bespoke-infer/cores/cherry-inkling2-vulkan` on AMD Radeon RX 6900 XT (`gfx1030`, 80 CUs, `507 GB/s` GDDR6, `128 MB` Infinity Cache, `16,368 MiB` VRAM, `--qsa --ram-kv`, `K=1024`, `CHERRY_QSA_CACHE_MIB=256`).
> **Baseline (`e8fe3f0`)**:
> - Warm 32k `spec-check` (`W=0,1,3`, `CHERRY_ADAPTIVE_W=0`, `K=1024`, `CACHE_MIB=256`): **`W=0` `17.2 ms/step` (`58.1 tok/s`)**, **`W=1` `19.0 ms/step`**, **`W=3` `25.9 ms/step`**, `0/64` mismatches, `VRAM 14,123 / 16,368 MiB`.
> - `bench-ram 32768`: **`16.88 ms/step`**.

---

## Global Verification & Regression Policy (Applies to Every Win)

1. **Build & Static Gates**: `cargo build --release -p cherry-inkling2-vulkan` (0 warnings), `cargo test -p bespoke-cherry-inkling2` (all pass), `spirv-val` clean on every modified shader.
2. **Correctness Gate**:
   - **Bit-exact wins**: `selftest --filter <area>` (`0 bit-different` / `0 mismatches`), `spec-check` 32k `W=0,1,3` (`0/64` mismatches, identical accept lengths & greedy stream).
   - **Non-bit-exact wins** (e.g. `swa=q8_0`, `mix32`, `KMAX=256`, `attn_qsa_u` 8-row): `selftest` within tolerance + `spec-check` `0/64` mismatches + **KL oracle check** (`mean KL` and `top-1 %` vs dense f16 reference must not regress).
3. **Performance Gate (Zero-Regression Rule)**:
   - Measure **paired non-prof** (`AUX_PROF=0`) timings (`bench-ram 32768` and/or warm `spec-check --prompt 32000 --steps 64 --widths 0,1,3`) under `flock /tmp/cherry-inkling2-gpu.lock` with `inkling2-bespoke.service` stopped and restored in an `EXIT` trap.
   - **Never ship a default-on change that measures flat or slower on the real full-model workload** (leave opt-in or revert if it fails the paired A/B).
4. **Sequential Commits**: Each verified win gets its own clean git commit on `main` (never touch `/mnt/dura/inkling/lkg-L013/` or tag `lkg-L013`).

---

## Wave 1 — Highest-ROI Surgical Wins (ROI #1–#5)

### ROI #1 — SWA KV Recipe `swa=q8_0:q8_0` vs `f16:f16` (Config + KL Gate)
- **Files**: `/mnt/dura/inkling/shell-cherry-inkling2.toml`, `engine/src/engine.rs:508`
- **Mechanism**: 40 SWA layers currently read `2048 × 8 × 512 B = 8.39 MB/layer` (`320 MiB/step`, `1.143 ms`). Switching SWA rings from `f16:f16` to `q8_0:q8_0` nearly halves SWA DRAM traffic (`~170 MiB/step`).
- **Est. Savings**: `0.45–0.60 ms/step` (`W=0` & `W>0`) | **Difficulty**: Trivial
- **Tests & Gates**: 32k KL vs f16 dense ref (`sparse-probe` / `forward`), `spec-check` 32k `W=0,1,3` (`0/64` mismatches), paired `bench-ram 32768` + `spec-check` speed A/B. Only flip live config if KL stays tight (`< 0.015` mean KL, `≥ 97%` top-1).
- **Status**: `in_progress`

### ROI #2 — `qsa_cache_fill` Grid Overhaul (2,046 Empty WGs → Batched / Indirect)
- **Files**: `engine/src/engine.rs:3354`, `engine/src/qsa.rs:101`, `engine/shaders/qsa_cache_enq.comp`, `engine/shaders/qsa_cache_fill.comp:54,70,93`
- **Mechanism**: Currently dispatches `2,046` WGs/layer (one per cache set), where ~all sets are empty when warm, yet each WG executes a device-scope acquire atomic (`48 µs/layer` = `0.386 ms/step`). Replace with a compact indirect worklist written by `qsa_cache_enq` (only enqueued dirty sets dispatch, `0` WGs when 0 misses!) or a compact batched-set grid with a zero-miss fast exit.
- **Est. Savings**: `0.30–0.33 ms/step` (`W=0` & `W>0`) | **Difficulty**: Low–Med
- **Tests & Gates**: `selftest --filter qsa_cache` (3/3 `0 mismatches`), `selftest --filter ckpt` (4/4 bit-identical), `spec-check` 32k `W=0,1,3` (`0/64` mismatches), paired `bench-ram 32768` + warm `spec-check` A/B.
- **Status**: `pending`

### ROI #3 — Skip Empty Per-Step `seal_after` CB Submit + Fence Wait
- **Files**: `engine/src/engine.rs:4816, 5179-5341`
- **Mechanism**: `seal_upto_record` currently returns `Ok(Some(rec))` unconditionally when KVarN is enabled, causing `seal_upto_tagged` to submit an empty command buffer and block on a fence wait every decode step even when 0 tiles cross a tile-seal boundary. Track whether any dispatch was recorded (`dispatched > 0`); return `Ok(None)` when empty so zero submit/wait occurs on non-sealing steps.
- **Est. Savings**: `0.05–0.15 ms/step` wall (`W=0` & `W>0`) | **Difficulty**: Low
- **Tests & Gates**: `selftest --filter ckpt` (4/4 bit-identical), `spec-check` 32k `W=0,1,3` (`0/64` mismatches, crossing multiple tile-seal boundaries across 64 steps), paired `bench-ram 32768` A/B.
- **Status**: `pending`

### ROI #4 — `qsa_score` Guard Above LDS Preamble + Bounded/Strided Grid
- **Files**: `engine/src/engine.rs:3303`, `engine/shaders/qsa_score.comp:83-118`
- **Mechanism**: Dispatches `ceil(ctx/1024) = 256` WGs regardless of active depth (`ncand`), and every dead WG executes the full 512-float Q LDS load + 4-head RMS + `subgroupAdd` before checking `if (b0 >= ncand) return`. Move the `b0 >= ncand` early-exit to line 1 (before LDS preamble) and switch to a strided `32`-WG (or `min(ncand_wgs, 64)`) grid loop.
- **Est. Savings**: `0.06 ms/step` (`W=0`) / `~0.50 ms/step` (`W=7`) | **Difficulty**: Low
- **Tests & Gates**: `selftest --filter qsa`, `selftest --filter ckpt` (bit-identical), `spec-check` 32k `W=0,1,3` (`0/64` mismatches), paired `bench-ram 32768` + `W=3/7` A/B.
- **Status**: `pending`

### ROI #5 — A/B & Enable Bit-Exact `CHERRY_MOE_DEDUP_GU=1` on Verify (`W=1..4`)
- **Files**: `engine/src/engine.rs:110-112, 2430-2466, 3730-3733`, `engine/shaders/mmv6_moe_dedup.comp`
- **Mechanism**: Bit-exact `gate_up` expert deduplication is already implemented but default OFF. Benchmark `CHERRY_MOE_DEDUP_GU=0` vs `1` across `W=1,3,5,7`; enable by default for the winning `n` range (e.g. `n ∈ 2..=5`) if it wins cleanly on paired A/B.
- **Est. Savings**: `0.20–0.30 ms/verify` (`W=1..4`) | **Difficulty**: Low
- **Tests & Gates**: `selftest --filter moe`, `spec-check` 32k `W=0,1,3` (`0/64` mismatches), paired `W=1,3,5` timing A/B.
- **Status**: `pending`

---

## Wave 2 — High-ROI Kernel, Tuning & Handoff Wins (ROI #6–#10)

### ROI #6 — `attn3` SWA Memory-Level Parallelism (Unroll K + Prefetch V)
- **Files**: `engine/shaders/attn3.comp:300-310, 456, 506`
- **Mechanism**: `attn3` (40 SWA layers, `1.143 ms`) currently runs at `293 GB/s` (58% of peak). `[[unroll]]` the 4-iteration `kv_row32` K loop in phase 1 and software-prefetch 2–4 V keys in phase 3 to hide GDDR6 latency.
- **Est. Savings**: `0.20–0.25 ms/step` (`W=0` & `W>0`) | **Difficulty**: Low
- **Tests & Gates**: `selftest --filter attn` (bit-identical), `spec-check` 32k `W=0,1,3` (`0/64` mismatches), paired `bench-ram 32768` A/B.
- **Status**: `pending`

### ROI #7 — Single-Submit GPU Handoff (`CHERRY_SPEC_HANDOFF=1` Greedy Default + Sampled Extension)
- **Files**: `src/serve.rs:897-944`, `engine/src/engine.rs:5791-5796, 5998-6028`
- **Mechanism**: Default speculation pays 2 GPU submits + 2 fence waits + host candidate readback per round. First verify & enable `CHERRY_SPEC_HANDOFF=1` by default for greedy decoding (merging draft+verify into one `submit_many` + single fence wait + device-side accept); then design/implement device-side sampled acceptance (passing pre-drawn uniform `u_i` per draft slot) so sampled serving gets the same single-submit speedup.
- **Est. Savings**: `2.0–4.0 ms/round` (`W>0`) | **Difficulty**: Low (greedy) / Med (sampled)
- **Tests & Gates**: `spec-mt` multi-turn gate, `spec-check` 32k `W=0,1,3` (`0/64` mismatches), paired live `:8088` greedy & `T=0.7` throughput A/B.
- **Status**: `pending`

### ROI #8 — Cold-Cache MoE `mmv6` Candidate Expansion (`WAVES=16`, `XLDS=0`, `UNR=1`, `SGN=1`)
- **Files**: `engine/src/tune.rs:254-266`, `engine/src/gpu.rs:707-736`, `engine/src/engine.rs:3731-3808`
- **Mechanism**: `mmv6_spec_full` already supports `WAVES=16`, `XLDS=0`, `UNR=1`, and `SGN=1`, but the autotuner never sweeps them and ranks candidates warm (in Infinity Cache) instead of cold (GDDR6 streaming). Add cold-cache flushing (stride across >128 MB buffer or rotating expert banks) during MoE tuning and expand the candidate list (`CANDIDATES_VERSION` bump).
- **Est. Savings**: `0.50–0.90 ms/step` (`W=0` & `W>0`) | **Difficulty**: Low–Med
- **Tests & Gates**: `selftest --filter moe`, `spec-check` 32k `W=0,1,3` (`0/64` mismatches), paired cold `bench-ram 32768` + `spec-check` A/B (`old cache` vs `new cold-tuned cache`).
- **Status**: `pending`

### ROI #9 — `attn_qsa` Split-K `KMAX` 512 → 256
- **Files**: `engine/src/engine.rs:3388, 3513`, `engine/shaders/attn_qsa.comp`, `engine/shaders/attn_qsa_merge.comp`
- **Mechanism**: At `KMAX=512`, `attn_qsa` launches only `11 × 8 = 88` WGs (`1.1` WGs/CU on 80 CUs) with 32-key serial chains per thread in phase 3. Dropping `KMAX` to `256` doubles occupancy to `2.2` WGs/CU and halves serial chains.
- **Est. Savings**: `0.10–0.15 ms/step` (`W=0`) | **Difficulty**: Low–Med
- **Tests & Gates**: `selftest --filter qsa`, `spec-check` 32k `W=0,1,3` (`0/64` mismatches), KL check vs `KMAX=512`, paired `bench-ram 32768` A/B.
- **Status**: `pending`

### ROI #10 — Eliminate Tail & Periodic Stalls (`o`+`copy`, `segment_cb` Key, `spec_flush_rewind`, `topk` Stage-2)
- **Files**: `engine/src/engine.rs:3563-3566, 4259-4278, 4613-4625, 5730-5743`, `engine/shaders/topk.comp`
- **Mechanism**:
  1. Group independent residual `copy` (`b.x → mbb.b[j]`) into `o`'s epoch (`8×/step`).
  2. Stabilize `segment_cb` `pfz` cache key (pre-size or bucket chunk count) so deep decode doesn't stall 10–30 ms re-recording CBs every 512 tokens.
  3. Merge `spec_flush_rewind` into the next pass's CB instead of a separate submit+wait.
  4. Optimize `topk` stage-2 tail (`0.072 ms` for 2 dispatches).
- **Est. Savings**: `0.06–0.10 ms/step` steady-state + eliminates 10–30 ms periodic spikes | **Difficulty**: Low–Med
- **Tests & Gates**: `selftest`, `spec-mt`, `spec-check` 32k `W=0,1,3` (`0/64` mismatches), paired `bench-ram` + 1,024-step depth-crossing latency trace.
- **Status**: `pending`

---

## Wave 3 — Medium-Effort Architectural Kernel Wins (ROI #11–#15)

### ROI #11 — `attn_qsa` Load-Path Overhaul
- **Files**: `engine/shaders/attn_qsa.comp:67,130,149,155,320,332,391`, `engine/shaders/qsa_cache.glsl:41-48`
- **Mechanism**: `attn_qsa` currently achieves only `137 GB/s` (27% of peak). Dedupe redundant cache probes between phases 1 and 3, compact tag checks, hoist `sel[]` keys once into LDS (eliminating 3× global reads), and `[[unroll]]` the 16-iter cache-hit loop + phase-3 V loads.
- **Est. Savings**: `0.25–0.35 ms/step` (`W=0` & `W>0`) | **Difficulty**: Med
- **Tests & Gates**: `selftest --filter qsa_cache`, `selftest --filter ckpt` (bit-identical), `spec-check` 32k `W=0,1,3` (`0/64` mismatches), paired `bench-ram 32768` A/B.
- **Status**: `pending`

### ROI #12 — Fuse `x_quant` (153 Dispatches + 153 Epochs/Step) into Norm Producers
- **Files**: `engine/src/engine.rs:1957-1970, 2008-2027, 3027, 4563`, `engine/shaders/x_quant.comp`, `mix_b.comp`, `rmsnorm.comp`, `ctrl_post_w4.comp`
- **Mechanism**: Each 32-channel `Q8_1` block lies inside one producer WG's 256-channel slice. Emit the exact 40-byte `Q8_1` block directly in the producer epilogue (`mix_b`, `rmsnorm`, `ctrl_post_w4`), eliminating 153 dispatches and 153 full-device barrier epochs/step.
- **Est. Savings**: `0.25–0.30 ms/step` (`W=0` & `W>0`) | **Difficulty**: Med
- **Tests & Gates**: Bit-exact `Q8_1` buffer parity selftest, `spec-check` 32k `W=0,1,3` (`0/64` mismatches), paired `bench-ram 32768` A/B.
- **Status**: `pending`

### ROI #13 — Calibrate `CHERRY_ADAPTIVE_W` Cost Curve on Live RX 6900 XT
- **Files**: `engine/src/dspark.rs:179-181, 207-212`, `src/serve.rs:904-910`, `/mnt/dura/inkling/shell-cherry-inkling2.toml`
- **Mechanism**: Measure actual `W=0..7` verify step times on this exact RX 6900 XT with `--qsa --ram-kv` + `CACHE_MIB=256`, replace the static placeholder `UTIL_COST_DEFAULT` curve, and re-tune `CHERRY_ADAPTIVE_W` threshold/util mode on real multi-turn prompts.
- **Est. Savings**: Higher real tok/s across mixed-confidence spans (`W>0`) | **Difficulty**: Med
- **Tests & Gates**: `cargo test -p bespoke-cherry-inkling2`, `spec-mt`, paired real-prompt throughput A/B (code + reasoning + prose).
- **Status**: `pending`

### ROI #14 — Extend `attn_qsa_u` Union Path to 8 Rows (`W=5..7`) + Hoist Phase-3 Barriers
- **Files**: `engine/src/engine.rs:4789`, `engine/shaders/attn_qsa_u.comp:50-78, 330-365`, `engine/shaders/qsa_union.comp`
- **Mechanism**: Expand `attn_qsa_u` from `nrow ≤ 4` (4-bit mask) to `nrow ≤ 8` (8-bit mask, ~42 KiB LDS) and hoist the per-row `barrier()` out of the inner 16-key phase-3 loop. Eliminates fallback to 8× per-row gathers at `W=5..7`.
- **Est. Savings**: `1.6–2.0×` less QSA gather traffic at `W=5..7` | **Difficulty**: Med
- **Tests & Gates**: `selftest --filter qsa`, `spec-check` 32k `W=0,1,3,5,7` (`0/64` mismatches), paired `W=5,7` timing A/B.
- **Status**: `pending`

### ROI #15 — Fix `qsa_k` Grid Over-Dispatch (384 → 8 Useful WGs) + Fold `KT` into `KBf`
- **Files**: `engine/src/engine.rs:3136-3158`, `engine/shaders/qsa_k*.comp`
- **Mechanism**: Replace the over-provisioned `(8, (n/4+3)*2, 8)` `KBs` grid (384 WGs where 376 early-return) with a tight `(n_runs, blocks, SLICES)` grid and fold `KT` (`(8,1,1)`) into `KBf` to eliminate 8 dispatches + 8 barrier epochs/step.
- **Est. Savings**: `0.08–0.10 ms/step` (`W=0` & `W>0`) | **Difficulty**: Med
- **Tests & Gates**: `selftest --filter qsa`, `selftest --filter ckpt` (bit-identical), `spec-check` 32k `W=0,1,3` (`0/64` mismatches), paired `bench-ram 32768` A/B.
- **Status**: `pending`

---

## Wave 4 — Deep Kernel & Fusion Wins (ROI #16–#20)

### ROI #16 — Wire `n=1` Bit-Exact Fused Router GEMV + `max8` Prototype
- **Files**: `engine/src/engine.rs:3655, 3694-3712`, `engine/shaders/router*.comp`, `kernel-kb/records/2026-11-30_router-gemv-max8-fusion_attempt01.md`
- **Mechanism**: Wire the verified `n=1` fused router GEMV + top-8 selection kernel (measured `1.36×` cold, bit-exact IDs/weights), replacing 96 dispatches with 48 and cutting 48 barrier epochs/step.
- **Est. Savings**: `0.06–0.12 ms/step` (`W=0`) | **Difficulty**: Med
- **Tests & Gates**: `selftest --filter router`, `spec-check` 32k `W=0,1,3` (`0/64` mismatches), paired `bench-ram 32768` A/B.
- **Status**: `pending`

### ROI #17 — Unroll `attn_merge` / `attn_qsa_merge` Load Chains + Fold `o` `x_quant`
- **Files**: `engine/shaders/attn_merge.comp:33-50`, `engine/shaders/attn_qsa_merge.comp:33-46`, `engine/src/engine.rs:1957-1967, 3563`
- **Mechanism**: Unroll the `8–11` serial dependent `GF32` loads in both merge shaders by 4×; optionally emit `o`'s `Q8_1` input directly in `attn_merge`'s epilogue (removing 48 more `x_quant` dispatches + 96 barriers).
- **Est. Savings**: `0.09–0.15 ms/step` (`W=0` & `W>0`) | **Difficulty**: Low–Med (unroll) / High (`o` `x_quant`)
- **Tests & Gates**: `selftest --filter attn`, `spec-check` 32k `W=0,1,3` (`0/64` mismatches), paired `bench-ram 32768` A/B.
- **Status**: `pending`

### ROI #18 — Cold-DRAM Per-Tensor Tune + `q`/`gate` Key Split & `Q4_K` `dot4`
- **Files**: `engine/src/engine.rs:1852-1902`, `engine/src/tune.rs`, `engine/shaders/mmv7_q8_dot4.comp` (+ new `Q4_K` `dot4` kernel)
- **Mechanism**: Split the shared `q`/`gate` tune key, sweep `NB`/`WGS` on cold DRAM for `q` (`2.048 ms`), and add a `Q4_K` `dot4` decode kernel for `Q4_K` `q` layers currently stuck on `mmv6`.
- **Est. Savings**: `0.30–0.60 ms/step` (`W=0` & `W>0`) | **Difficulty**: Med–High
- **Tests & Gates**: `selftest --filter mmv`, `spec-check` 32k `W=0,1,3` (`0/64` mismatches), KL check (if `Q4_K` `dot4` changes rounding), paired `bench-ram 32768` A/B.
- **Status**: `pending`

### ROI #19 — Build `mix_a_conv_32` & Enable `mix32` (Fix 9-WG Wave Starvation)
- **Files**: `engine/src/engine.rs:168-174, 2549-2573`, `engine/shaders/mix_a_32.comp`, `mix_b_32.comp` (+ new `mix_a_conv_32.comp`)
- **Mechanism**: Implement the wave32 conv-folded depth-mix kernel (`72` WGs instead of `9` WGs on 80 CUs) and flip `mix32_on()` to default ON once verified.
- **Est. Savings**: `0.15–0.30 ms/step` (`W=0`) | **Difficulty**: Med–High
- **Tests & Gates**: `selftest --filter mix`, `spec-check` 32k `W=0,1,3` (`0/64` mismatches), KL gate (different reduction tree), paired `bench-ram 32768` A/B.
- **Status**: `pending`

### ROI #20 — Fuse `qkvr` + `reltab` into `conv_kv_fused` & `attn3`
- **Files**: `engine/src/engine.rs:3113-3121, 3170-3175`, `engine/shaders/qkvr.comp`, `reltab.comp`, `conv_kv_fused.comp`, `attn3.comp`
- **Mechanism**: Move K/V clip + RoPE into `conv_kv_fused` WGs and Q clip/norm + R-bias table into `attn3` WGs (preserving unfused fallbacks for prefill/QSA), cutting 96 dispatches and 96 barrier epochs/step.
- **Est. Savings**: `0.15–0.30 ms/step` (`W=0` & `W>0`) | **Difficulty**: High
- **Tests & Gates**: `selftest --filter attn`, `spec-check` 32k `W=0,1,3` (`0/64` mismatches), paired `bench-ram 32768` A/B.
- **Status**: `pending`

---

## Live Progress Log
| ROI # | Title | Measured Delta | Commit | Status |
|---:|---|---|---|---|
| 1 | SWA `q8_0:q8_0` vs `f16:f16` A/B + KL gate | `14.56 vs 14.54 ms` (`bench-ram`, neutral; saves 284 MiB VRAM, no speed win) | — | `rejected` (keep `f16:f16`) |
| 2 | `qsa_cache_fill` hit-filtered `enq` + indirect fill | `bench-ram` `14.44 → 14.34 ms`, **`W=3` `25.9 → 23.1 ms` (`+12.2%`)**, 3/3 `qsa_cache`, 4/4 `ckpt`, `0/64` `spec-check` | committed | `done` |
| 3 | Skip empty per-step `seal_after` CB submit+wait | paired with #4: `14.65 → 14.44 ms/step` (`-0.21 ms`), 25/25 unit tests | `7825efd` | `done` |
| 4 | `qsa_score` WG-uniform guard + 64-WG strided grid | `14.65 → 14.44 ms/step` (`-0.21 ms`), 19/19 `qsa_score` + 4/4 `ckpt` + `0/64` `spec-check` | `7825efd` | `done` |
| 5 | `CHERRY_MOE_DEDUP_GU=1` verify A/B | regressed `W=1` `19.0→24.2 ms`, `W=3` `25.9→28.1 ms` | — | `rejected` (keep `0`) |
| 6 | `attn3` SWA unroll + `MLP` V prefetch | **`14.34 → 14.24 ms/step`** (`-0.10 ms`, `MLP=0` unroll winner; `MLP=2/4` `14.28/14.34 ms`, opt-in) | `1186f9c` | `done` |
| 7a | GPU Handoff greedy bounds/wiring + default ON | **`W=1` `20.7→19.1 ms` (`+8.7%`), `W=3` `24.4→23.3 ms` (`+4.4%`)**, `0/64` mismatches (7b deferred: no GLSL `exp(double)`) | committed | `done` |
| 8 | Cold-cache MoE `mmv6` tuning + `SGN=1` (v25) | **`14.18–14.24 ms/step`** vs warm v25 `14.69–14.82 ms` (`-0.55 ms` vs warm v25), `sgn` selftest ok | committed | `done` |
| 9 | `attn_qsa` `KMAX` 512 → 256 | `14.33 vs 14.24 ms` (`W=3` `24.2 vs 23.1 ms`), opt-in `=256`, default stays `512` | `1186f9c` | `done` (opt-in) |
| 10 | Tail & periodic stalls (`pfz` stable, `spec_rewind` merge, `topk` `S2MODE=1`) | 4/4 `topk` ok, `0/64` `spec-check`, paired with #11: **`13.97 ms/step`** (`W=3` **`23.0 ms/step`**); 10-A skipped (dot4 hazard) | committed | `done` |
| 11 | `attn_qsa` load-path overhaul (`QLOAD=7` default) | **`14.05 → 13.97 ms/step`** (`71.6 tok/s`), 3/3 `qsa_cache`, `0/64` `spec-check` | committed | `done` |
| 14 | `attn_qsa_u` 8-row union + V unroll | 7/7 `rows 2..8` ok, `0/64` `spec-check`, but 1-WG/CU LDS lost to VRAM-cached per-row (`W=5` `29.3 vs 28.3 ms`, `W=7` `34.6 vs 32.6 ms`) → opt-in `=1`, default `0` | `1f82de9` | `done` (opt-in) |
| 15 | `qsa_k` tight grid + `QKB=4` `KT`→`KBf` fold | `qsa_k_15` ok, `bench-ram` `14.07/14.15 vs 14.05 ms` → opt-in `=1`, default `0` | `1f82de9` | `done` (opt-in) |
| 16–17 | Fused `router_gemv1` + 4× merge unroll + `o` `x_quant` epilogue | dual red-teamed; implementing via `omp-cc-worker` | pending | `in_progress` |
| 12, 18–20, 13 | Remaining Wave 3/4 + final `ADAPTIVE_W` calibration (#13 last) | dual red-teamed | pending | `pending` |
