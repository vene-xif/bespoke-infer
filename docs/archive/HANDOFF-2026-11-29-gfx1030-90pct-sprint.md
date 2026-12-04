# Session Handoff — `cherry-inkling2-vulkan` 90%-Roofline Prefill & Decode Sprint (`gfx1030`)

**Date:** 2026-11-29 23:27 CET  
**Repo:** `/home/vene/Projects/Bespoke` (branch **`main`**, `HEAD = 07c05ca`, 2 commits ahead of `origin/main` & `github/main @ d369105`)  
**Target Core:** `bespoke-infer/cores/cherry-inkling2-vulkan`  
**Live Service:** `inkling2-bespoke.service` (`active` on `0.0.0.0:8088`, transient user systemd unit)

---

## 1. Mission & Physical Hardware Targets

Push **Inkling 2 Mini** (`Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf`, 48 logical layers, `D=2304`, `H_moe=1152`, `n_exp=128`, `top_k=8`, `GQA 24:8`) on **CHERRY** (`AMD Radeon RX 6900 XT`, `gfx1030`, 16 GiB VRAM, Mesa RADV ACO) as close as possible to **90% of hardware physical limits** on both **Prefill** and **Decode / Speculative Verify (`n=1..8`)**:

- **Hardware Ceilings (verified on this RX 6900 XT)**:
  - **GDDR6 Bandwidth**: `507 GB/s` (128 MB Infinity Cache `~771 GB/s`, hot-tensor only)
  - **FP32**: `23.04 TFLOPS` | **FP16**: `46.08 TFLOPS` | **INT8 `v_dot4_i32_i8` (`VK_KHR_shader_integer_dot_product`, signed `i8 × i8` ONLY)**: **`92.16 TOPS` nominal / `64.2 TOPS` real**
  - **Decode `n=1` DRAM floor**: `3.2123 GB/tok` → **`6.34 ms/tok` (`157.8 tok/s`) @ 507 GB/s**
  - **Prefill `T=1024` linear work**: `9.053 TFLOP` (`36.21 TFLOP` @ 4,096 tok) → `~564 ms` @ 64.2 TOPS ideal for 4k linear GEMMs (`260 ms` `gemm_gate_up`, `130 ms` `gemm_down`, `43 ms` `o`)
- **Key Paths & Safety Rules**:
  - **Model**: `/mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf`
  - **Draft Model (live)**: `/mnt/dura/models/inkling2/dflash2-Inkling-2-Mini-IQ4_NL-dyn-lite.gguf` (`CHERRY_ADAPTIVE_W=0.45`, `CHERRY_DFLASH2_TOPK=32`)
  - **Deployed Binary / Config**: `/mnt/dura/inkling/bin/cherry-inkling2-vulkan` & `/mnt/dura/inkling/shell-cherry-inkling2.toml` (currently still running `d369105` — **not yet deployed** with today's Prefill/Decode gains!)
  - **LKG Rollback**: `/mnt/dura/inkling/lkg-L013/` + git tag `lkg-L013` — **NEVER modify**.
  - **Remotes**: `origin` (`vene@192.168.1.2:/mnt/chonker/projects/bespoke`, VENE) and `github` (`https://github.com/vene-xif/bespoke-infer`, public).

---

## 2. Workflow & User Directives (MUST FOLLOW)

1. **Architect & Verifier + Maximum Parallel Worker Utilization**:
   - Act as Architect & Verifier: plan, write surgical specs, dispatch workers on **strictly disjoint files**, inspect diffs/ISA, and run GPU benchmarks & oracle checks.
   - **Use ALL 4 workers in parallel whenever possible** (always on disjoint files!):
     1. `/home/vene/.local/bin/omp-worker` — local VENE `qwen3.8-flash-next` (`192.168.1.2:8095/v1`) — **STRICT CONCURRENCY = 1** (single slot; never run 2 local `omp-worker` instances at once!).
     2. `/home/vene/.local/bin/omp-cc-worker` — cloud worker (parallel safe).
     3. `/home/vene/.local/bin/omp-deepseek-worker` — cloud worker (parallel safe; fast and great at standalone RX 6900 XT C differential tests).
     4. `/home/vene/.local/bin/omp-hungerg-worker` — cloud worker (parallel safe; strong at ISA forensics & adversarial audits).
2. **Adversarial Audit Before Integration**:
   - Once there is a backlog of draft shaders/implementations, assign spare workers to **adversarially audit, GPU-differential-test, and `RADV_DEBUG=shaderstats` check** them (bit-exactness, VGPR spills, memory-model scopes, edge cases) *before* wiring into `engine.rs`.
3. **Always Iterate on Neutral/Negative Attempts**:
   - Never discard a sound optimization after Attempt 1 if it lands neutral or negative — profile (`AUX_PROF=1`, `RADV_DEBUG=shaders,shaderstats`, `KO=1/2`, cold-DRAM microbench), diagnose *why*, and iterate (this rule already turned `gemm_mmq` from `-9%` → `+66.5%` and `mmv6` `SITU=1` from `-0.2%` → `+20.1%`!).
4. **Zero GPUVM Faults & Service Hygiene**:
   - Always run `glslc -O --target-env=vulkan1.3` + `spirv-val` + `--filter` selftest before full-model runs.
   - Stop `inkling2-bespoke.service` (`systemctl --user stop inkling2-bespoke.service`) during full-model GPU runs, and always restart it in an `EXIT` trap (`systemd-run --user ...`) so `:8088` stays `active`.
   - Run headless Vulkan with `DISPLAY="" WAYLAND_DISPLAY=""`.
5. **Documentation & Statistical Rigor**:
   - Update `bespoke-infer/cores/cherry-inkling2-vulkan/README.md` and `bespoke-infer/configs/shell-cherry-inkling2.toml` whenever best-known defaults change.
   - For stochastic `T=1.0` serving comparisons, use large paired multi-prompt benchmarks (12–16+ prompts, 512 tok, bootstrap 95% CIs).

---

## 3. Verified Progress So Far

### A. Committed Checkpoint (`main @ 07c05ca`) — Prefill `+66.5%` @ 4k, `+52.7%` @ 16k
Implemented `gemm_mmq.comp` v4 (`v_dot4c_i32_i8` + hoisted `x_quant.comp` `Q8_1` + `IQ3_XXS RAW=1 BUF=2` + `NVFP4` `FP4_LUT`) + `attn_pf.comp` v2 (FlashAttention-2 2-phase block-softmax + trimmed `FP16=1` LDS `16.6 KiB`):

| Benchmark (`chunk=1024`, RX 6900 XT) | Baseline (`gemm2`) | **Wave 4 (`CHERRY_MMQ=1`)** | **Wave 4 (`+CHERRY_ATTN_PF_F16=1`)** | Speedup | Logit KL vs `gemm2` |
|---|---:|---:|---:|---:|---:|
| **4,096 tok total** | `4.58 s` (`894 tok/s`) | `2.82 s` (`1,452 tok/s`) | **`2.75 s` (`1,489 tok/s`)** | **1.67× (+66.5%)** | `2.91e-4` (`top1=1`) |
| `gemm_gate_up` (`IQ3_XXS`) | `1540.9 ms` | `960.8 ms` | `963.2 ms` | `1.60×` | — |
| `gemm_down` (`NVFP4`) | `697.0 ms` | `414.5 ms` | `413.8 ms` | `1.68×` | — |
| `attn_pf` | `478.5 ms` | `428.7 ms` | **`353.0 ms`** | `1.36×` | — |
| `o` / `q` / `gate` (dense) | `281 / 341 / 308 ms` | `111 / 155 / 158 ms` | `112 / 154 / 159 ms` | `2.52× / 2.21× / 1.96×` | — |
| **16,384 tok total** | `18.35 s` (`893 tok/s`) | — | **`12.02 s` (`1,363 tok/s`)** | **1.53× (+52.7%)** | `2.56e-4` (`top1=1`) |

### B. Uncommitted Verified Wins in Working Tree — Decode `+20.1%` Bit-Exact!
Already built, selftested (`0 bit-different`), and benchmarked on RX 6900 XT (in `gpu.rs`, `tune.rs`, `engine.rs`, `selftest.rs`, `conv_kv_fused.comp`):
1. **Decode Wave 1 (`v20` `mmv6` P4 + `-situ` tune + P1 grouped copies)**:
   - Unlocked `WAVES=16`, `XLDS=0/2`, `UNR=0/1`, `TLDS=0/1` (`CANDIDATES_VERSION=20`), dedicated `-situ` tune key (`3408` `UNR=1` won on `IQ3_XXS`/`IQ2_*`, `3201` `XLDS=0` won on `o`, `3001` won on `down`), and grouped `mbb_bank` copies.
2. **Decode P2.1 (`conv_kv_fused.comp`)**:
   - Fused K+V short-conv (64-thread channel tiles, `-48` dispatches/step, opt-out `CHERRY_NO_CONV_FUSE=1`), `0 bit-different` on `selftest --filter conv_kv_fused`.

| Workload (`bench-depth --depths 0`) | Baseline (`v19`) | After Wave 1 (`v20`) | **After `+conv_kv_fused` (current tree)** | Total Bit-Exact Gain |
|---|---:|---:|---:|---:|
| **`n = 1` (solo decode)** | `14.8 ms` (`67.7 tok/s`) | `12.5 ms` (`80.1 tok/s`) | **`12.3 ms` (`81.3 tok/s`)** | **−2.5 ms (+20.1%)** |
| **`n = 4` (verify `W=3`)** | `40.8 ms` (`98.1 tok/s`) | `35.5 ms` (`112.6 tok/s`) | **`35.2 ms` (`113.7 tok/s`)** | **−5.6 ms (+15.9%)** |
| **`n = 8` (verify `W=7`)** | `43.9 ms` (`182.3 tok/s`) | `38.8 ms` (`206.2 tok/s`) | *(re-measure with conv)* | **−5.1 ms (+13.1%)** |

---

## 4. In-Flight Workers & Ready Draft Artifacts (CHECK FIRST ON RESUME!)

At handoff time (`23:27 CET`), **4 background workers** were running (they may have already completed by the time you resume — inspect their log files and `git status` first!):

| Worker | Task & Deliverable | Log File | Current State |
|---|---|---|---|
| **`omp-worker`** (local) | **P2.3**: New `engine/shaders/mix_a_32.comp` + `mix_b_32.comp` (72-slice wave32 depth mix, `9 → 72` WGs/row) | `/home/vene/.omp/logs/worker/run-20261129-232530-440027.log` | Started 23:25 |
| **`omp-deepseek-worker`** | **P3**: New `engine/shaders/mmv6_ksplit.comp` (`KS∈{2,4}` dense decode K-split for `q`/`gate`/`o` — `#1` W=0 decode win, `1.2–1.8 ms`) + RX 6900 XT differential & bandwidth microbench (`/tmp/ksplittest.c`) | `/home/vene/.omp/logs/deepseek-worker/run-20261129-231440-435978.log` | Shader written; finishing GPU bench |
| **`omp-hungerg-worker`** | **Prefill v5**: New `engine/shaders/gemm_mmq_v5.comp` (coalesced staging + `FP4_LO/HI[256]` + `RM=4, RN=8` low-VGPR `64×128` tile + k4 prefetch) + RX 6900 XT differential/shaderstats/microbench (`/tmp/mmqv5test.c`) | `/home/vene/.omp/logs/hungerg-worker/run-20261129-232128-438448.log` | Shader written; finishing GPU bench |
| **`omp-cc-worker`** | **P5 Audit/Iteration**: Cold-DRAM (`>192 MB`) microbench of `mmv6_moe_dedup.comp` vs `mmv6` (`UNR=1`, realistic 40% dup experts) + add `UNR` spec const to `mmv6_moe_dedup.comp` | `/home/vene/.omp/logs/cc-worker/run-20261129-232404-439625.log` | Started 23:24 |

**Already-completed draft shaders & research docs in working tree**:
- `engine/shaders/router_dedup.comp` — passed **576/576** RX 6900 XT GPU differential dispatches bit-identical to `router.comp`, cleared by adversarial audit (`shader_audit.md`).
- `engine/shaders/mmv6_moe_dedup.comp` — passed **66/66** RX 6900 XT GPU differential cases `0 bit-different`, `0` VGPR spills (`120 VGPRs` IQ3, `64 VGPRs` NVFP4).
- `bespoke-infer/cores/cherry-inkling2-vulkan/research/2026-11-29-gfx1030-roofline-audit.md` (committed `bd9de9a`)
- `bespoke-infer/cores/cherry-inkling2-vulkan/research/2026-11-29-gfx1030-90pct-prefill-playbook.md` (committed `07c05ca`)
- `bespoke-infer/cores/cherry-inkling2-vulkan/research/2026-11-29-gfx1030-90pct-decode-playbook.md` (committed `07c05ca`)
- `bespoke-infer/cores/cherry-inkling2-vulkan/research/2026-11-29-gemm-mmq-v5-isa-analysis.md` (untracked — full RDNA2 ISA forensics & v5 blueprint)

---

## 5. Exact Prioritized Roadmap to Resume

1. **Check & harvest the 4 in-flight worker logs** (`ps -ef | grep omp` + `tail -n 60` on the 4 logs above).
2. **Commit the verified Decode Wave 1 + `conv_kv_fused` checkpoint** (`gpu.rs`, `tune.rs`, `engine.rs`, `selftest.rs`, `conv_kv_fused.comp`) after running `spec-check` to confirm 0 greedy flips!
3. **Integrate & Benchmark the Winning Shaders (one clean wave at a time, cross-auditing with spare workers before wiring)**:
   - **Prefill v5 (`gemm_mmq_v5.comp`)**: If `omp-hungerg-worker`'s RX 6900 XT microbench shows `FP4_LO/HI[256]`, coalesced staging, `RM=4, RN=8` (`64×128`), or k4 prefetch beating v4, wire into `gemm_mmq.comp`/`engine.rs` and push 4k prefill from `2.75s` toward **`< 2.0s` (`> 2,000 tok/s`)** (also check `IQ3 RAW=0` vs `RAW=1` on v5, and producer-fused `Q8_1` in RMSNorm/SiTU if needed).
   - **Decode P3 (`mmv6_ksplit.comp`)**: If `omp-deepseek-worker`'s RX 6900 XT microbench shows `KS=2`/`KS=4` beating `mmv6` on `q`/`gate`/`o`, fold consumer-side `KS` sums into `qkvr.comp`, `attn_merge.comp`, and post-attn `conv.comp` (zero extra `ksum` dispatch!), targeting **`12.3 ms → ~10.5–11.0 ms` (`~90–95 tok/s` W=0 solo decode!)**, gated by KL + `spec-check`.
   - **Decode P5 (`router_dedup.comp` + `mmv6_moe_dedup.comp`)**: If `omp-cc-worker`'s cold-DRAM (`>192 MB`) microbench shows real speedup on 40%-dup experts with `UNR=1`, wire both into `engine.rs` (with dedicated boot-zero `rdone_dedup` and the `shader_audit.md` host assertions!) to slash `n=4` (`35.2 ms`) and `n=8` (`38.8 ms`) verify latency bit-exactly (`spec-check` 0 flips!).
   - **Decode P2.3 (`mix_a_32.comp` + `mix_b_32.comp`)**: Add explicit `requiredSubgroupSize = 32` pipeline option in `gpu.rs` (mix-only; never wave32 `mmv6`), wire into `engine.rs`, and A/B `n=1` wall time.
   - **Decode P2.5 (projection uber-dispatches)** if still pushing toward `~10 ms`.
4. **Full End-to-End Live `:8088` Evaluation & Deployment**:
   - Decide whether `CHERRY_MMQ=1` (and `CHERRY_ATTN_PF_F16=1`, if KL stays `< 5e-4`) should become default in `engine.rs` / `shell-cherry-inkling2.toml`.
   - Run paired 12–16 prompt live `:8088` benchmark (both TTFT/prefill tok/s AND DFlash-2 `T=1.0` decode tok/s with bootstrap 95% CIs) + `spec-check` + `spec-mt`.
   - Copy release binary to `/mnt/dura/inkling/bin/cherry-inkling2-vulkan`, update `/mnt/dura/inkling/shell-cherry-inkling2.toml`, restart `inkling2-bespoke.service`, and verify `:8088` healthy.
   - Update `bespoke-infer/cores/cherry-inkling2-vulkan/README.md` with the new best-known config and verified prefill/decode numbers.
   - Push `main` cleanly to both `origin` (VENE) and `github` (`vene-xif/bespoke-infer`).

---

## 6. Quick Copy-Paste Commands

```bash
# Service stop / restart (transient user systemd unit)
systemctl --user stop inkling2-bespoke.service
systemctl --user reset-failed inkling2-bespoke.service
systemd-run --user --unit=inkling2-bespoke.service \
  --description="Inkling 2 Mini bespoke-shell" \
  /mnt/dura/inkling/bin/bespoke-shell /mnt/dura/inkling/shell-cherry-inkling2.toml

# Build release binary
cd /home/vene/Projects/Bespoke && cargo build --release --bin cherry-inkling2-vulkan
BIN=/home/vene/Projects/Bespoke/target/release/cherry-inkling2-vulkan
MODEL=/mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf

# GPU selftests (safe even while service is up)
DISPLAY="" WAYLAND_DISPLAY="" $BIN --model $MODEL selftest --filter gemm_mmq
DISPLAY="" WAYLAND_DISPLAY="" $BIN --model $MODEL selftest --filter conv_kv_fused
DISPLAY="" WAYLAND_DISPLAY="" $BIN --model $MODEL selftest --filter situ_fuse
DISPLAY="" WAYLAND_DISPLAY="" $BIN --model $MODEL selftest --filter kv

# Prefill 4k / 16k benchmark (stop service first!)
DISPLAY="" WAYLAND_DISPLAY="" CHERRY_MMQ=1 CHERRY_ATTN_PF_F16=1 AUX_PROF=1 \
  $BIN --model $MODEL forward --chunk 1024 --last-only /tmp/mmq_v2_bench/tok4096.u32 /tmp/out.f32

# Decode & verify benchmark (stop service first!)
DISPLAY="" WAYLAND_DISPLAY="" $BIN --model $MODEL bench-depth --depths 0 --seqs 1 --steps 20
DISPLAY="" WAYLAND_DISPLAY="" $BIN --model $MODEL bench-depth --depths 0 --seqs 4 --steps 12
DISPLAY="" WAYLAND_DISPLAY="" $BIN --model $MODEL bench-depth --depths 0 --seqs 8 --steps 12

# RDNA2 ACO VGPR / spill / occupancy check
DISPLAY="" WAYLAND_DISPLAY="" MESA_SHADER_CACHE_DISABLE=1 RADV_DEBUG=shaderstats \
  $BIN --model $MODEL selftest --filter gemm_mmq
```
