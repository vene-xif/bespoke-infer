# gemm_mmq_gu_q8 — RADV/ACO ISA micro-profile on RX 6900 XT (gfx1030)

Cold-cache (MESA_SHADER_CACHE_DISABLE=1) ACO compile of the shipped specialization
`[FMT=9, MOE=1, TX=16, RN=4, TK=32, KS=1, WSKIP=1, RAW=1, KO=0, XQ=1, SOA=0]`, plus an isolated
Vulkan microbenchmark that reproduces the real dispatch (indirect item list, canonical IQ3_XXS
`row_bytes=882`, expert_bytes=2,032,128, K=2304, M=ff=1152, TN=64, top-k=8, 128 experts).

- Card: AMD Radeon RX 6900 XT (RADV NAVI21), 80 CU, gfx1030, sustained 2.49–2.52 GHz @ ~302 W during the runs.
- Driver: mesa-vulkan-drivers 26.0.8-1ubuntu0.3, libvulkan 1.4.341.0; wave32 forced
  (`VkPipelineShaderStageRequiredSubgroupSizeCreateInfo{32}`), matching `mmq_pipe`/`pipe_w32`.
- Artifacts: `/tmp/guprobe/` (`vkbench.c`, `gu9.spv`, variants `gu_*.comp/spv`, ISA dumps).
  Reproduce: `cd /tmp/guprobe && RADV_DEBUG=shaders,shaderstats MESA_SHADER_CACHE_DISABLE=1 ./vkbench --spv gu9.spv --reps 10 --grid 18,0,1 --cap 64 --ntok 2048`.

> Shape note [INFERENCE from SPEC §D1/D3 + NMAX=2048 + the reported 1.89 s]: the model runs 48 MoE slots
> per pass, so 96 visits = 48 slots × 2 chunks of **2048 tokens** (4096-token prefill, 4096/1.89 s = 2167 tok/s
> ≈ the 2028 tok/s commit). The alternative (chunk 1024, 2048-token prefill) would imply 1084 tok/s and is
> ruled out by the reported throughput. Confirm with the `AUX_PROF` per-tag count vs chunk size.
> Budget used below: **6.86 ms per 2048-token dispatch**.

## 1. ACO shader stats (the shipped kernel, cold cache)

| | value |
|---|---|
| VGPRs | **128** (pre-sched 125), SGPRs 108 |
| spills / scratch | **0 VGPR, 0 SGPR, ScratchSize 0** |
| LDS | **29,696 B** (declared 29,696; 256-B aligned) |
| WGs/CU | **2** (LDS-limited: 2×29,696 = 59,392 ≤ 64 KiB; 3 would need ≤21,845 B) |
| RADV occupancy report | 8 subgroups/SIMD (4 when LDS > 32 KiB); VGPRs are not the cap — the LDS pad A/B moves 1↔2 WGs with VGPR fixed at 128 |
| code size / static instructions | 17,336 B / 3,082 |
| loop body per 32-K step | 1,332 static instructions (72 steps at K=2304) |
| pipeline hash | 1258382033204646201 |

Instruction mix, **per 32-K-step loop body** (BB177–BB446: stage → dots → flush → barrier):

| group | count | notes |
|---|---|---|
| `v_dot4c_i32_i8` / `v_dot4_i32_i8` | **224 + 32 = 256** | 32 init the 32 `iacc[i][j]` accumulators, 224 accumulate; 8 k4 × 8 rows × 4 tokens |
| LDS reads | **66** | `ds_read_b64` 56, `ds_read_b32` 10 — **zero `ds_read_b128`** |
| LDS writes | 5 static | `ds_write2st64_b32` 3, `ds_write_b32` 2 (+`ds_write_b64` 1 elsewhere) |
| global loads | 29 static | 16 `global_load_dword` (13 = raw superblock prefetch + 2 XQ + 1), 13 `global_load_ushort` (raw row tails); raw block runs 1/8 steps |
| `s_waitcnt` | 42 | mostly `lgkmcnt` around the LDS tiles |
| branch/exec-mask/scc | 122 | 13-iteration `raw_load` validity/div-mod branches dominate |
| FP32 arithmetic (flush) | 67 | 33 `v_mul_f32`, 30 `v_fmac_f32` (the `float(iacc)*(ws*xs)` scale flush) |
| `v_cvt_f32_i32` | 32 | one per `iacc` → `g_acc` flush |
| VALU int/addr/misc | 563 | address math, IQ3 decode (rb16/rb32 + shifts), div/mod by RWW=25 |
| SALU other | 149 | |

Notes:
- **ACO never emits `ds_read_b128` on this shader**, although the source loads 4 contiguous ints per
  thread (`Wi[b][k4][rbase0..3]`, `Xi[b][k4][tbase..]`). It merges only to `ds_read_b64` pairs
  (`ds_read_b64 v[34:35], v46 offset:17920`). Forcing `uvec4` shared tiles changed nothing:
  still 60×`ds_read_b64`, VGPR 128→**160**, time **+42 %** (§3.9). Wide-LDS is not available here.
- Epilogue (SiTU+Q8_1) in the whole-shader mix: 32 `v_exp_f32`, 73 `v_rcp_f32`, 236 `v_mul_f32`,
  `v_add_f32_dpp`/`v_mul_f32_dpp` 40 (subgroup XORs), 32 `v_rndne_f32`, 32 `v_med3_i32`,
  8 `global_store_dwordx2` — measured **<1 %** of kernel time (§3.8). SiTU is not a cost centre.
- `VOPD = 0`: no dual-issue packing exists on gfx1030; nothing to recover there.

## 2. Microbenchmark: what one dispatch really costs

Real shape, chunk 2048 (pairs = 16384, items capped at 64 tokens): **310 items → 5,580 WGs**
(18 row tiles × 310 items). Isolated, reps=10, best-of-5:

| variant | ms/dispatch | vs shipped | VGPR | LDS | WGs/CU |
|---|---|---|---|---|---|
| **shipped** (RN4, cap 64) | **4.88** | — | 128 | 29,696 | 2 |
| stage-only (dots replaced by 1 consume) | **4.91** | +1 % | 128 | 29,696 | 2 |
| dots-only (no stage/no barriers, both LDS buffers primed) | 3.17 | −35 % | 112 | 14,336 | 4 |
| dots from registers (no LDS operand reads) | 2.09 @1024 | −24 % | 80 | 17,408 | 3 |
| shipped, LDS padded to 33,792 (1 WG/CU) | 7.02 | **+44 %** | 128 | 33,792 | 1 |
| shipped, barriers deleted | 2.57 @1024 | −7 % | 128 | 29,696 | 2 |
| shipped, raw superblock stage deleted (padded to same 29,696) | 2.18 @1024 | −22 % | 128 | 29,696 | 2 |
| shipped, WT/SM lookups deleted | 2.69 @1024 | −3 % | 128 | 27,648 | 2 |
| shipped, 32 flush muls deleted | 2.78 @1024 | 0 % | 128 | 29,696 | 2 |
| shipped, SiTU epilogue deleted | 4.85 | −0.8 % | 128 | 29,696 | 2 |
| shipped, all experts alias one 2 MB slab (weight traffic −98 %) | 2.71 @1024 | −2 % | — | — | — |
| shipped, XQ address pinned L1-hot | 2.76 @1024 | 0 % | — | — | — |

**Attribution.** `stage-only == full` (4.91 vs 4.88 ms). The kernel is a two-phase pipeline
(stage K-step N+1 into buffer nb, dot K-step N from buffer b, one barrier per 32 K values); with two
WGs/CU, one WG's stage phase overlaps the other WG's dot phase, so per-CU throughput is
`max(stage_phase, dot_phase)`. **Staging is the critical phase; the dot phase (65 % of it) is
fully hidden.** This is why:
- adding/removing dot work barely moves the full kernel: RN=8 @1024, 64-token items with the second dot half skipped = 2.30 ms vs 128-token items computing both halves = 2.37 ms (**+50 % dots for +3 % time**);
- removing 22 % of the staging loop (raw superblock stage + its decode consumers) removes 22 % of time;
- weight DRAM traffic is irrelevant (aliasing 260 MB→2 MB saves 2 %): it is staging *instructions and
  synchronization*, not bytes.

Staging cost per dispatch: 310 items × 128 rows × 2304 K × 882 B = **630 MB staged per dispatch**
(1.6× the 260 MB gate_up tensor, because 310 items over 128 experts = 2.4 items/expert), executed as
13 dword loads/thread per 256-K superblock through `div/mod RWW=25` + a per-row validity branch, then
13 LDS stores, then a decode that fetches it back out of LDS. At 6.86 ms that is only 92 GB/s — so it
is issue/latency/sync bound, not bandwidth bound.

Per-visit profile 6.86 ms vs isolated 4.88 ms = **1.41× system residual** (sustained clocks,
co-scheduled kernels). The relative deltas below should carry over.

## 3. Measured optimizations, ranked

### 3.1 RN=8 / TN=128 with 128-token gate_up items — the real win
`gu_jgskip.spv`: RN=8 (TN=128), `dots_jg(b,1)` guarded per 16-token wave group by
`wt0 + 4*TY < g_n_tok`, items capped at 128 tokens (moe_route `p.items` cap; `p.items2`/down keeps 64).

| shape | shipped RN4 | RN8 cap128 | delta |
|---|---|---|---|
| chunk 2048 (16384 pairs, 310→182 items) | 4.88 ms | **2.95 ms** | **−40 %** |
| chunk 1024 (8192 pairs, 187→128 items) | 2.77 ms | **2.00 ms** | **−28 %** |

Stats: **128 VGPR / 0 spills / 0 scratch / LDS 25,600 B** (BUF=1 for RN>4). LDS operand reads per dot
halve (RN4: 56 b64 per 256 dots; RN8: ~64 b64 per 512 dots), and — decisively — the number of
weight-staging passes drops 310→182 (aligned with the stage-phase model: 2.95/4.88 = 0.60 ≈ 182/310).

Caveats:
- `main`'s epilogue only writes `g_acc[..][0..3]` (tokens 0–63); **TN=128 currently needs an epilogue
  half-extension** (a `jg` loop over both halves). SiTU+store costs <1 % (§3.8), so the extension is
  expected to add ≲0.05 ms, not eat the gain. The measured 2.95 ms already excludes the second half's
  SiTU/stores.
- Host: split caps — `p.items` cap 128 for gate_up, `p.items2` cap 64 for down (moe_route already
  writes both); spec RN=8; selftest must cover counts >64 (bit-exact vs the RN=4 twin).
- At chunk 1024, mean pairs/expert is 64, so ~half the 128 columns are wasted; it *still* wins because
  dots are hidden. At chunk 2048 it is also near the dot-phase floor (dots-only = 3.17 ms).

Projection on the 659 ms: −40 % GU time ≈ **−264 ms**, −14 % of the 1.89 s prefill (assuming the 1.41×
system factor is unchanged).

### 3.2 Stage-phase instruction diet (the other 60 %)
The raw superblock path is 0.60 ms of 2.78 ms @1024 (22 %). Its cost is per-word `div/mod RWW=25`,
per-row validity branches (122 branch/exec ops per step body), 13 dword + 13 ushort loads and 13 LDS
stores per thread per 256 K. A row-mapped staging (one thread owns one 882-B row slice, hoist the
mod-25 and the misalignment out of the word loop, keep the same coalesced dword loads/bytes) removes
most of that ALU without changing LDS bytes or occupancy. Projected −0.2…−0.4 ms/dispatch
(−3…−6 % of GU) — needs implementation + shaderstats gate; the bytes fetched are identical.

### 3.3 Occupancy: 3 WGs/CU is blocked by RW, and X-in-registers cannot unlock it
Exact LDS arithmetic (64 KiB/CU; 3 WGs needs ≤21,845 B):

| change | LDS | WGs/CU | evidence |
|---|---|---|---|
| shipped | 29,696 | 2 | §1 |
| drop `Xi`+`Xs` (register-resident X, Wave-D) | 25,088 | **still 2** | arithmetic; savings only 4,608 B |
| drop `RW`+`RMIS` (RAW=0, decode from global) | 16,384 | 4 | measured **3.68 ms @1024 vs 2.77 = +33 %** (uncoalesced b16/b32 global decode, latency exposed per step) |
| RAW128 (RW 6,656, RMIS deleted, SM 192) | ~21.2 K | 3 | already refuted on hardware for `gemm_mmq`: +48 ms/4096 tok (L-054/W1); same bytes with 2× the load instructions |

The occupancy sensitivity is real (1→2 WGs/CU = **+44 %**; §2), but the only LDS block big enough to
buy the third WG is `RW`, and both ways to remove it cost more than they gain. 2→3 WGs is also
diminishing (inference: ~+10–15 %, ~⅓ of the 1→2 gain). **Verdict: do not chase 3 WGs/CU for this
kernel; the RN=8 item reduction is strictly better and orthogonal.**

### 3.4 Barriers / step count
72 barriers per WG per dispatch. Deleting them: 2.77→2.57 ms @1024 (−7 %, ~0.35 ms at chunk 2048).
Cheap partial win: the extra `(k0&255)==224` superblock barrier is 1 of 8; hoisting `raw_commit` out of
the loop instead would remove it (structural change, gate on bit-exactness). TK=64 (halve the step
count) doubles `Wi`/`Xi` (+12 KB) → 1 WG/CU → rejected.

### 3.5 Flush / decode micro-costs are noise
Removing the 32 `v_mul_f32` scale-pair multiplies: 0 %. Removing the WT/SM LDS lookups: −3 %.
Removing SiTU: −0.8 %. There is no meaningful arithmetic win left in the decode or epilogue.

### 3.9 Dead end confirmed: wide LDS
Rewriting `Wi`/`Xi` as `uvec4` shared tiles (same bytes, same 16-B-aligned addresses) leaves ACO
emitting `ds_read_b64` pairs, raises VGPR to 160 (occupancy 8→6 subgroups/SIMD) and costs **+42 %**
(3.92 vs 2.77 ms @1024). ACO's gfx1030 LDS lowering does not expose `ds_read_b128` from this pattern.

## 4. Answers

**Where the 659 ms is spent.** 96 dispatches × 6.86 ms at chunk 2048. Per dispatch the GPU runs
5,580 workgroups in 72 synchronized 32-K steps; the per-workgroup cost is set by the *weight staging
phase* (global→LDS superblock prefetch, IQ3 decode, XQ stage, four LDS writes, barrier), not by the
integer dots: staging-only reproduces the full 4.91 ms, dots-only is 3.17 ms (65 %), and doubling the
dot half at RN=8 changes total time by 3 %. Within staging, the raw superblock path is 22 % of time, the
barrier cadence 7 %, WT/SM decode 3 %, the SiTU/Q8 epilogue <1 %. The 1.41× gap between 6.86 ms and the
isolated 4.88 ms is system-level (sustained clocks/co-scheduled kernels), not shader instructions.

**What will actually shave ms.**
1. **TN=128/RN=8 + 128-token gate_up items + per-half epilogue** — measured −40 % (4.88→2.95 ms at
   chunk 2048) at 128 VGPR / 0 spills / LDS 25,600. Projected −264 ms of the 659 ms (−14 % prefill).
   This is the only change with a double-digit win.
2. **Row-mapped, div/mod-free raw staging** — targets the measured 0.60 ms/dispatch raw cost;
   projected −0.2…−0.4 ms (−3…−6 % of GU), same bytes, same occupancy.
3. **Trim the 1-in-8 superblock barrier** (hoist `raw_commit`) — ~−0.05 ms; low risk, gate on bit-exactness.
4. **Do not** pursue Wave-D register-resident X for 3 WGs/CU (saves 4.6 KB of 8.1 KB needed; still
   2 WGs/CU), RAW128 (refuted; 2× load instructions), RAW=0 (+33 %), wide LDS (+42 %), barrier removal
   (−7 %), or SiTU/flush math (<1 %).

**Caveats.** Weights/x are synthetic zeros; the kernel has no data-dependent branches or dot
throughput dependence, and aliasing/X-hot controls changed ≤2 %, so timings are data-independent.
`best_ms` is best-of-5, 10–20 reps per dispatch; run-to-run spread ≤3 %. The RN=8 timing is with the
current (64-token-only) epilogue, i.e. it *under*-counts the TN=128 epilogue by <1 %.
