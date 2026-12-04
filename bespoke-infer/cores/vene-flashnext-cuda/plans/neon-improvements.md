# Neon Audit: Missed High-Value Optimizations (VENE GGUF Engine)

Written 2026-11-19 (read-only code & `LOG.md` audit at commit `8cf1009`, Gate g14 / `L-223` baseline).
Supplement to [WORKPLAN.md](../WORKPLAN.md).

**Scope:** Active VENE engine (`bespoke-infer/cores/vene-flashnext-cuda` + `bespoke-infer/crates/cpu` + `bespoke-infer/sdk/serve`), RTX 3090 (`sm_86`: 82 SMs, 100 KB SMEM/SM, 142 TF f16/f32-acc, 936 GB/s GDDR6X, 6 MB L2) + i5-12400F (6P/12T AVX2+FMA+F16C+AVX-VNNI, DDR4-3200), Qwen3.8 Flash Next unsloth `UD-IQ3_XXS` GGUF (`configs/shell-vene-gguf.toml`, q8 KV streamed 32k resident at 256k context, lossless on-disk Huffman PLE ≤ 500 MiB hot set, MTP, CPU expert tier).

**Context from Gate g14 (`L-223`) & traces (`L-212..L-217`):**
- **Prefill** is already **+15.2% to +33.4% ahead** of Strata (8k 2,675 / 32k 2,973 / 128k 2,797 / 256k 2,607 tok/s), with another **~12–23%** available (especially at 256k).
- **Decode** is the active parity / +10% gap (sampled 32k −3.4%, 128k −10.1%; greedy −3.5% to −13.9%). Remaining traced per-round gaps vs Strata: PCIe staging `+3.98 ms`, dense GEMVs `+0.99 ms`, expert GEMVs `+0.67 ms`, route/plan `+0.61 ms`, attention/QSA `+0.42 ms` (growing steeply at 128k–256k), CPU wait at depth `+0.83 ms/row` (128k), host/rollback/MTP overhead `~0.45` vs `~0.2 ms`.

Every item below was cross-checked against `engine/LOG.md` (`L-001..L-227`) and `engine/SPEC.md` (determinism: no float atomics in reductions; every optimization toggle-gated; byte-identical via `sim/pfab-wt.sh` / fingerprint match, or KL-gated via 4-case prefill + 21-case decode KL). Where an item touches an earlier rejected path, the concrete **reopen condition** is explicitly noted.

---

## Master Ranked Summary (Most Impactful → Least Impactful)

| Rank | Focus | Area / Optimization | Gate | Est. Impact | Status |
|---:|---|---|---|---|---|
| **1** | Decode (Kernel) | **GGUF decode GEMVs** (kill emulated `__vsub4`/`__vsubss4`, `LDG.E.U16` `ld32`, `iq4_tab` global load, `G_KSIGNS_IQ2XS` LUT; `gq_gemv2` `NT`-template + coalesced 16-lane Q6_K; `gq_moe_guq` `w[8]` reg reuse → 3 blk/SM; `L=8` guq / `L=4` dn) | Exact + KL | **1.2–2.2 ms/round** (−0.45–0.85 ms/tok) | `[ ]` |
| **2** | Decode (128k–256k) | **QSA score + select at depth** (`qsa_score_g` reopen at ≥128k + SMEM `qs` + fp16/int8 `block_keys`; `qsa_select_core` 8× uncoalesced stride-64 & SMEM atomic fix) | Exact + KL | **1.1–2.3 ms/round** at 128k–256k (+192–288 MiB VRAM) | `[ ]` |
| **3** | Decode (CPU Tier) | **CPU expert tier overhaul** (`#[target_feature]` inlining wall, `SpinPool` `Mutex` herd, 35–45 allocs + 40 KB `x` copy/post, false sharing, buggy pipeline order; `SIGNED_IQ3XXS`, `+128` bias on IQ4_NL/IQ2_S, 2-row blocking + AVX2 SwiGLU) | Exact (int8) | **0.8–1.2 ms/round** direct; **unlocks cap > 2** vs +3.98 ms PCIe staging | `[ ]` |
| **4** | Decode (Kernel) | **Decode HC kernels** (`hc_up_mix_v3<T>` decoupled from `hc_down_inj_v3` + `if (q==0)`; Q8_1 `dp4a` `hc_down_inj_q8_t<T>` fused into `hc_inject_norm` or `T`-templated `HR=2`) | KL / Exact | **0.8–1.8 ms/round** (KL) / **0.45–0.80 ms/round** (Exact) | `[ ]` |
| **5** | Decode (Graph) | **Verify & MTP CUDA graph hygiene** (95× multi-row `hc_inject_norm`, 48× existing `gate_sg.weight`, 48× dup `gq_quant`, 36× `gg_perm`, 30× MTP HC, dead MTP `indexer`/`qsa_index2`, MTP 32k ring, 5–8 MB dead `logits` D2D, ~3,600 memalloc nodes) | **Byte-identical** | **0.80–1.50 ms/round** (+128.7 MiB VRAM) | `[ ]` |
| **6** | Decode (128k–256k) | **VRAM & expert-cache retention bugs** (`restore_chunks` before `trim_mem_pool()`, `ensure_kv` drops elastic pool & never regrows, `n_stage=320` under `strata`) | **Byte-identical** | **+500–1,400+ MiB VRAM** at 128k–256k (miss-rate & staging drop) | `[ ]` |
| **7** | Decode (Kernel) | **GDN architecture overhaul** (deferred `gdn_commit` fused into next `gdn_rows` saving 113.2 MB/round; fuse `conv4_rows` + 13→3 barriers/tok + 96/192-CTA `dv`-split) | **Byte-identical** | **0.65–1.00 ms/round** (all depths) | `[ ]` |
| **8** | Decode + Prefill | **Fix `mtp_kv_rows` & `attn_rows(kv_only)`** (graph-capture in `spec_rollback`; GPU `gg_emb_into`; drop discarded 12,288-col `q_proj` + `index_qk_proj` + `qsa_rows` + `kv_stage_in/publish`; fix `keep>=4` falling into 128-row prefill GEMM) | **Byte-identical** | **Decode: 0.25–0.55 ms/round** · **Prefill: 220–350 ms/pf32k (+2.0–3.2%)** | `[ ]` |
| **9** | Decode (Kernel) | **Attention + MTP draft head** (`gemv_q4_rows` `dp4a`/magic-bias + 492 CTAs; `attn_partial_gqa3` conflict-free `sq` + bit-exact `__hmul2` `kvr8`; `attn_merge` 256× redundant `expf` + 96 CTAs) | KL / Exact | **0.50–1.00 ms/round** | `[ ]` |
| **10** | Decode (Kernel) | **Route/plan & small GEMVs** (`gq_uplan2` forgotten parallel `sres`; redundant 2nd `__threadfence_system()`; skip-softmax top-10 in `gq_route_warp_body`; `gemv_rows_vt_t` `R=4` / 64-thr) | Exact + KL | **0.35–0.70 ms/round** | `[ ]` |
| **11** | Decode (Host) | **Host overhead bugs (`0.45 → ~0.12 ms/round`)** (`flush_cache()` at `L5548` neutering `flush_late()`; pageable 100 KB `resid_host`; 2× pageable D2H `cache_collect`; mapped draft top-32; 10 KB zero-copy; 400+ `Config::clone` & 50 `env::var`/round; $O(N^2)$ `Detok`) | **Byte-identical** | **0.30–0.45 ms/round** host | `[ ]` |
| **12** | Decode (128k–256k) | **KV streaming overlap + staging L2 hygiene** (`kv_resolve`+`kv_copy_q8` on `mix_stream` overlapped with QKV; `__stcs`/`__ldcs` in `gq_stage_part`; `dma_pump` gate+up/down split) | **Byte-identical** | **0.20–0.65 ms/round** at 128k–256k | `[ ]` |
| **13** | Prefill (256k) | **Prefill QSA at depth** (`qsa_score_tc` backwards grid reading `block_keys` 16× → swizzle + f16 + `ldmatrix`/`mma`; `qsa_select_rows2` 2-pass coalesced `float4` radix) | Exact (+ KL opt) | **~5.5–7.0 s off pf256k (+5.5–8% at 256k)** | `[ ]` |
| **14** | Prefill (Kernel) | **Prefill MoE GEMMs (`gg_moe_hg8` + `gg_moe_gemmh`/`gemmhg`)** (pre-packed `tab32/16` selectors, `nib8`/`0x6400+HMUL2` IQ4_NL/XS, Q2_0 4-entry LUT, IQ4_NL `STR=18` `LDS.64`, IQ4_XS half-group `cp.async`, `uint2` SwiGLU; upgrade `<64`-row kernel to `ldmatrix`+fused SwiGLU + route `<64` remainders) | **Byte-identical** | **370–560 ms/pf32k (+3.5–5.2% across 8k–256k)** | `[ ]` |
| **15** | Prefill (Kernel) | **Prefill GDN suite** (fuse `conv4_par` into `gdnc_prep_tc`/`gdnc_scan`; `gdnc_scan` `ldmatrix.trans` + hoist `nw`/`inv` + 48 MB dead alloc + `dv`-split 96 CTAs; `gdnc_prep_tc` SMEM alias 41.5→33 KB + 1× `expf` + reg-col tri-solve; `gdn_ab_rows` merged `in_proj_ab` + split-K) | Exact + KL | **370–470 ms/pf32k (+3.5–4.4% across 8k–256k)** | `[ ]` |
| **16** | Prefill (MoE Pipe) | **Prefill MoE combine & sync** (`f16`/`bf16` `ye` [KL] or `blockDim=128` + parallel meta + `__ldcs`/`__stcs` [Exact]; fix `SHARED_EARLY` `self.copy` bug via dedicated `d2h_stream` + `out` init; delete dead 1.31 MB/layer `rows_d`/`widx_d` upload; wire `tail` event; double-buffer `zc`) | Exact + KL | **200–480 ms/pf32k (+2.0–4.5% across 8k–256k)** | `[ ]` |
| **17** | Prefill (Kernel) | **Prefill `attn_q8b`** (fix blocking `LDG.U16` scale load breaking `cp.async` pipeline; shrink SMEM 32.1→23.7 KB for 4 blks/SM; SMEM `s_keys`; fuse `att_h` f16 output; drop 24 MB `gate` copy; optional INT8 `m16n8k32` `Q·K` / bias-hoist) | Exact (+ KL opt) | **200–320 ms/pf32k (+2.0–3.0% across 8k–256k)** | `[ ]` |
| **18** | Prefill (Kernels) | **Prefill HC, dequant & elementwise** (kill dead 10.5 MB/ubatch `mh`/`mb` + `mixed_all` D2D copies; `hc_upmix2rt` `hg4_sw` `ST=3` + 16× `wnorm` hoist; `gg_deq_f16_*` `uint4`; `gg_hg7_*` wraparound ptrs + `float4` epilogue; vectorized `f32_to_f16`/`bf16`; `qsa_rows` FP64 `pow`/RoPE hoist; `ple_conv_par`) | **Byte-identical** | **280–450 ms/pf32k (+2.6–4.2%)** | `[ ]` |
| **19** | Prefill (I/O & Depth) | **Pass-0 n-gram streaming + pass persistence + resident KV gather** (start pass-0 gather at `prefill_impl`, stream per-ubatch into pinned RAM; persist `pool_buf`+`borrowed` across passes; async once/layer `kv_publish`; gather 32k resident KV cells in VRAM) | **Byte-identical** | **+5–8% at 8k**, ~180–280 ms/pf32k, **~700–1,000 ms at 256k** | `[ ]` |
| **20** | Decode (Polish) | **`topk32` (121→12 barriers), `argmax`, `gg_gemv_bf16` `uint4`, `gg_combine_rows` `float4`, `ple_core_rows` fusion + transposed `ple_hist`, `__constant__` `inv_freq` + YaRN block-key bug fix, `ple.key/value` Q8_0** | **Byte-identical** | **0.35–0.65 ms/round** (+31 MiB VRAM + bug fix) | `[ ]` |

---

## Tier 1 — Highest-Impact Decode Wins

### 1. Decode GGUF GEMVs: Cross-Cutting Primitives, Dense/Head `Q6_K`, and Routed Experts
- **Files:** `cores/vene-flashnext-cuda/engine/kernels/gguf.cu:431-818, 1138-1347, 2602-2657, 2873-2885, 3086-3269`; `gguf_tables.cuh:9-26, 261-264`; `engine/src/flashnext.rs:7725`.
- **Targets:** `+0.99 ms/round` dense gap + `+0.67 ms/round` expert gap vs Strata (`L-216`), plus 521.5 MB Q6_K `lm_head`.

#### 1A. Four Cross-Cutting SASS Bugs in `wunit32` / `wunit32m` / `mmvq_q6k` (Byte-identical, −0.4–0.7 ms/round)
1. **Software-emulated `__vsub4` & `__vsubss4` on `sm_86`** (`gguf.cu:438, 501, 552, 613, 664, 2884`): Ampere removed Kepler's hardware `VSUB4`. CUDA emulates `__vsub4` in ~6–7 insts and `__vsubss4` (`mmvq_q6k_body:2884`) in ~15–18 insts.
   - *IQ2_S / IQ3_XXS `sapply`*: every codebook magnitude is strictly in `[1..127]` (never 0), so `(g_k ^ 0xFF) + 1 <= 255` can never carry across bytes:
     ```cpp
     const unsigned s1 = ((b & 15u) * 0x00204081u) & 0x01010101u;
     return (int)((g ^ (s1 * 0xFFu)) + s1); // LOP3 + IADD3
     ```
     Saves **80–96 insts per gate+up pair** in `gq_moe_guq`.
   - *`Q6_K` (`v ∈ [0..63]`)*: `((vil | vih | 0x80808080u) - 0x20202020u) ^ 0x80808080u` (3 insts, zero borrow).
   - *`Q2_0` (`v ∈ [0..3]`)*: `((v | 0x80808080u) - 0x01010101u) ^ 0x80808080u` (3 insts).
2. **`ld32` (`gguf.cu:431`) emits two `LDG.E.U16` + shift + OR per 4 B** (32 `LDG.E.U16` per Q6_K sub-block, 16 per Q8_0, 8 per IQ4_NL). All rows (`row_bytes ∈ {360, 820, 980, 2100, 2720}`) are divisible by 4, and `ptr & 2` parity is statically known from `sl & 1` / `(sb >> 3) & 1`. Align down to `uint32_t` / `uint2` / `uint4` loads and extract odd-parity words via `__funnelshift_r(w_i, w_{i+1}, 16)`.
3. **`iq4_tab` (`gguf.cu:449-453`) loads `G_KVALUES_IQ4NL` from global memory** (`LDG.E.32`×4) due to external linkage. Replace with 4 immediate constants: `t0 = 0xbfad9881u; t1 = 0xf6eaddcfu; t2 = 0x26190d01u; t3 = 0x71594535u;`.
4. **`G_KSIGNS_IQ2XS[128]` (`gguf_tables.cuh:9-26`) is algebraic even parity**: `s7 | ((__popc(s7) & 1u) << 7)`. Eliminates 4 bank-conflicted `LDS.U8` (or divergent `LDG.E.U8`) per 32-weight unit and 128 B SMEM.

#### 1B. Dense & `lm_head` GEMVs (`gq_gemv2_body`, −0.5–0.9 ms/round)
- **Byte-identical:** Template `gq_gemv2_body<T, L, R, NT>` on `NT ∈ {1, 2, 3, 4, 8}` (eliminates 8 runtime `if (r >= t) break` branches in the K-loop + frees 8–12 regs at `T ≤ 4`), hoist `x0, x1` load outside `j < R`, instantiate for `IQ4_NL`/`IQ4_XS`/`Q6_K`/`Q8_0`, and enable at `T = 1..2` (`flashnext.rs:7725` currently falls back to unoptimized `gq_gemv_body` with no `__launch_bounds__`).
- **KL-gated:**
  1. Specialize `dot32` for single-scale formats (`s0 == s1`: `Q8_0, IQ4_NL, IQ4_XS, IQ3_XXS, Q2_0`) to merge `(float)(a + c)` into **1 quarter-rate `I2F.S32`** instead of 2.
  2. **Coalesced 16-lane Q6_K GEMV** (no SMEM / no cross-warp sync unlike `mmvq_q6k`): lanes `0..7` = half 0, `8..15` = half 1; lane `sl & 7` loads `ql0` (4 B), `ql1` (4 B), `qh` (4 B) **once** (100% coalesced 32-B sectors, 0 duplicate `ql`/`qh` loads, **4.4× fewer `LDG`s**: 64 vs 280 per super-block), unpacks all 4 quarters via the 3-inst formula, dots via `dp4a`, reduces via `group_sum<16>`.

#### 1C. Routed Expert GEMVs (`gq_moe_guq*`, `gq_moe_dn*`, −0.3–0.6 ms/round)
- **Byte-identical:**
  - `gq_moe_guq_body_u` (`gguf.cu:1246-1258, 3123-3135`) holds **`wg[8]` AND `wu[8]` (20 regs) live simultaneously**, pushing `MQ=4` to >52 regs (2 blks/SM = 67% occupancy, spilling 216–680 B under `_lb3`). Decode `grow` into `w[8]` → dot `gs[0..MQ-1]`, then **reuse the same `w[8]`** for `urow` → `us[0..MQ-1]` (frees ~10 regs → **3 blks/SM = 100% occupancy with zero spills**; `xq` for `T ≤ 4` is 10 KB, 100% L1 hit).
  - Guard `tab` + `__syncthreads()` with `if constexpr (T == GT_IQ2_S || T == GT_IQ3_XXS)` (`gq_moe_dn_iq4_nl` currently syncs on a no-op load); guard trailing `BAR.SYNC` at `L3160` with `if (j0 + MQ < cnt)`; hoist `tab` load outside the `phase >= 16` `u_` loop.
- **KL-gated:**
  - **`gq_moe_guq` at `L = 8` lanes/row, 256 thr/block (`32` rows × `8` lanes):** Keeps 32-row fused SwiGLU+quantize, aligns all 8 lanes onto **1 single 256-weight super-block** instead of straddling two, cuts `group_sum` to 3 shuffles, and raises occupancy to **4–6 blks/SM**.
  - **`gq_moe_dn` (`K = 640`) at `L = 4` lanes/row, 128 thr/block (`32` rows/block):** `20 / 4 = 5` exact iters (fixes the 50% idle warp tail on `it = 2` at `L = 8`). *Reopen note (`L-133`):* `L-133` measured +3% at `L=4` (256 thr) but hit an unexplained KL drift — verify `rows_per_block = 32` grid match cleanly at 128 thr.

---

### 2. 128k / 256k Decode QSA Score & Select (`qsa_score_g` Reopen + `qsa_select_core`)
- **Files:** `engine/kernels/flashnext.cu:20-23, 1527-1553, 3618-3707`; `engine/src/flashnext.rs:4112-4115, 6332-6342`.
- **Est. Impact:** **1.1–2.3 ms/round at 128k–256k** (+192–288 MiB VRAM).

1. **Reopen `BESPOKE_QSA_G=1` (`qsa_score_g`) at ≥ 128k (`L-193` reopen condition):** `L-193` only tested `qsa_score_g` at 8k/32k (where `block_keys` = 1–4 MB fits inside the 6 MB L2 cache → neutral). At **128k/256k**, `block_keys` is **16–32 MiB/layer** (>6 MB L2 → 0% L2 hit across `T` rows), so default `qsa_score_r` streams **1.54 GiB/round** at 256k `T=4` vs 384 MiB for `qsa_score_g` (**−0.7–1.4 ms/round**).
   - *Kernel fixes inside `qsa_score_g` (`flashnext.cu:1527-1553`):*
     - **Byte-identical (−0.10–0.25 ms/round):** Stage `qs[T][4][128]` (2–16 KB) into SMEM/registers once instead of reloading from global memory on every block (`65,536 × 4 × T` `LDG.128`s/layer); split `b < nb_lo` branch-free + template `T` + unroll `b` by 2–4; coalesce warp stores via SMEM.
     - **KL-gated (−0.25–0.45 ms/round + 192–288 MiB VRAM):** Store `block_keys` as **FP16** (numerics already validated by `g_qsaf16` at `L20–23`) or **INT8 + fp16 scale** (130 B vs 512 B = 3.94× less BW/VRAM).
2. **`qsa_select_core` / `qsa_select2_r` (`flashnext.cu:3618-3707`, Byte-identical, −0.4–0.9 ms/round at 128k–256k):**
   - Passes 5 & 6 (`L3659–3689`) use `b0 = tid * per` (`per = 64` at 256k) — adjacent threads read 256 B apart (**8× L2 sector amplification, TWICE**).
   - Pass 0 (`shift = 24`) histograms non-negative floats' top byte → >99% of scores hit **4–6 buckets** out of 256, serializing 1,024 threads on 4 SMEM `atomicAdd` addresses.
   - 6 full DRAM scans of `scores` on 1 CTA/row + redundant `__syncthreads()` at `L3599`.
   - *Fix:* **2-pass coalesced `float4` 11-bit radix** on bits `[30:20]` (`hist[2048]` = 8 KB SMEM) using warp `__match_any_sync` + `__popc` to cut atomics 8–32×; Pass 2 reads warp-contiguous coalesced tiles, emits `bin > B*` as `int4` directly, compacts only `bin == B*` (~50–400 items) in SMEM to resolve exact threshold + ascending tie-break. Drops 256k latency ~50–80 µs → ~6–10 µs/layer × 12.

---

### 3. CPU Expert Tier Overhaul (Unlocks Attacking the +3.98 ms/round PCIe Staging Gap)
- **Files:** `crates/cpu/src/gguf.rs:114-640`; `crates/cpu/src/lib.rs:357-474`; `engine/src/gg_cpu.rs:6-7, 209-282`; `engine/kernels/gguf.cu:921-936`.
- **Est. Impact:** **0.8–1.2 ms/round direct** at cap 2 (2-expert post ~155–195 µs → ~100–130 µs, ~50–65 µs/expert), AND reopens raising CPU miss share above cap 2 (`L-168` showed ~50 µs/expert hides CPU wait completely, directly cutting the **+3.98 ms/round** PCIe staging gap!).

1. **Zero-alloc, zero-copy dispatch (`gg_cpu.rs:219-280`, `crates/cpu/src/gguf.rs:525-571`) — −12–15 µs/post (~0.6–0.7 ms/round):**
   - `gg_cpu.rs:219-231` allocates a heap `vec![q]` for **every routed expert including ~20 VRAM hits** (then ignores them at `L249`), and `L263` heap-copies 10–40 KiB of `x` from already-immutable mapped host memory (even when `n == 0`!).
   - `crates/cpu/src/gguf.rs:525-571` performs **13 more `Vec` heap allocs + zero-fills** on every layer post.
   - *Fix:* Reusable 64B-aligned `CpuScratch`, stack `[i32; 8]` job lists, skip non-misses before dedup, read `x` directly from mapped host memory, early-out on `n == 0`, and add `__syncthreads_or(miss)` in `gq_cpu_doorbell_body` to skip the 40 KB `x` copy & doorbell completely on 0-miss layers.
2. **`SpinPool` global `Mutex` thundering herd (`crates/cpu/src/lib.rs:357, 446, 469`) — −2–5 µs/post:** All 5 waking workers immediately call `self.job.lock().unwrap()` on the same `std::sync::Mutex` just to copy a 16-byte fat pointer, plus `done.fetch_add` bounces 1 cache line. Replace with 64B-padded `UnsafeCell<JobPtr>`, `epoch.store(Release)`, and per-worker 64B-padded `worker_done[i]`.
3. **`#[target_feature]` inlining barrier (`crates/cpu/src/gguf.rs:516, 589-630`) — −3–6 µs/expert:** `forward()` and its `pool.run` closure lack `#[target_feature(enable = "avx2,fma,f16c,avxvnni")]`, forcing **3,840 out-of-line calls/expert** to `dot_rows`/`dot4_iq4nl` with repeated `match`, `OnceLock`/`ab_arm()` atomics, and AVX2 constant reloads. Monomorphize `gu_chunk::<N, TY, G>` and `dn_chunk::<N, TY>` with `#[target_feature]`.
4. **AVX2-VNNI kernel rewrites (~15–25% faster compute):**
   - **IQ3_XXS (21/48 layers):** 16 KiB `SIGNED_IQ3XXS[16][256]` collapses 2 gathers (`vpgatherdd` + `vpgatherdq`) into **1 `vpgatherdd`** + unsigned `x_u8 = x_i8 + 128` (`2 * 255 * 62 = 31,620 ≤ 32,767`, zero i16 saturation) → deletes `N` `vpsignb` uops/sub-block (**+6–8% at T=1, +12–18% at T=3–4**; microbenchmarked in `crates/cpu/LOG.md` L-002, never built).
   - **IQ2_S (26/48 layers = 54% of model, untuned):** `sign_mask32` + `_mm256_set_epi64x` hits ~5–6 port-5 uops/sub-block. Use `vpgatherdq` on 2 KiB `SIGNS_8[256]` + `x_u8 = x_i8 + 128` (`2 * 255 * 43 = 21,930 ≤ 32,767`) for `N >= 2` (**+8–15%**).
   - **IQ4_NL (45/48 down layers):** (a) 256-bit `vpand`/`vpshufb` instead of 2× 128-bit; (b) **biased unsigned codebook `G_KV4_U8 = KVALUES_IQ4NL + 128`** (`[1..241]`): `vpdpbusd` accumulates to exact `i32`, eliminating **all `1 + N` `vpsignb` uops/block** (8 `vpsignb`/iter in `dot4_iq4nl`) with `-128 * x.s[blk]`; (c) add `dot2_iq4nl::<N>` for `k = 2..4` (currently `dot4_iq4nl` only triggers at `k == 1`!) + `_mm_prefetch` in `dot4_iq4nl`.
   - **2-row blocking (`dot2_sb`) + contiguous 32-row gate → 32-row up + AVX2 SwiGLU:** Stops ping-ponging across a 525–627 KiB gap every row, halves L1d `xv` loads competing with gathers on p2/p3, and replaces 640×`k` scalar `libm expf` calls with 8-wide AVX2 polynomial SiLU.
   - **Dead `s` pass & unused rows (`gguf.rs:427-430, 528-531`):** Compute `s` in-register during pass 1 when needed (skip for `ty_gu`), and quantize only rows touched by `jobs`.
5. **Pipeline ordering bug & cache-line false sharing (`crates/cpu/src/gguf.rs:556-565`, `gg_cpu.rs:6`, `gguf.cu:929`):**
   - `gguf.rs:557-563` queues ALL `gu(0)` then ALL `gu(1)` then ALL `dn(0)` — so at default `nj = 2`, `dn(0)` never overlaps `gu(1)`! Pad `done[]`/`ready[]` to 64 B, prefer ready `dn` beside `gu`, and taper final `gu` chunks `4 → 2 → 1` to kill straggler spin.
   - `gg_cpu.rs:6`: `done` (`host[16]`, byte 64) and `t` (`host[31]`, byte 124) share **cache line 1**, so every GPU doorbell invalidates `done`! Move `t` to `host[32]+`.

---

### 4. Decode Hyper-Connection Kernels (`hc_up_mix_rows` + `hc_down_inj_rows`, 97×/round)
- **Files:** `engine/kernels/flashnext.cu:1280-1290, 6234-6314, 6406-6441`.
- **Est. Impact:** **0.8–1.8 ms/round (KL-gated)** or **0.45–0.80 ms/round (Exact)** (baseline 3.12 ms/round in `L-107`).

1. **`hc_up_mix_rows` (`L6277-6314`) — reopen condition from `L-118`:**
   - `nv = 320 / 8 = 40` with 32 lanes → **75% of every warp idle on iteration 2**; AND all 32 lanes redundantly compute `sigm(v) * normed[...]` (`L6307`) even though only `lane == 0` stores.
   - *Why `L-118` rejected `hc_v3`:* `hc_v3_on()` coupled `hc_up_mix_v3` with `hc_down_inj_v3` (KS=5 split-K atomics + `__threadfence()`), AND `hc_up_mix_v3` (`L6437`) also forgot `if (q == 0)`.
   - *Fix:* Decouple **`hc_up_mix_v3<T>` standalone** (8 lanes/stream → `40 / 8 = 5` exact uniform iters, 3 shuffles, `a` staged in SMEM, templated `T=1..8`, `if (q == 0)` guard → **−0.5–0.9 ms/round KL-gated**; or byte-identical `T`-templated `hc_up_mix_rows` + SMEM `a` + `if (lane == 0)` → **−0.25–0.45 ms/round**).
2. **`hc_down_inj_rows` (`L6234-6275`):**
   - `W_down` (`320 × 10240`, Q8_0 `wtype=3`) is only 3.48 MB, yet 324 blocks each read `T × 40 KB` of FP32 `x` = **6.3 GB/round of L2 traffic** + `3.28M I2F + 3.28M FMUL` per HC block (`load_w8` uses `uint2` and reloads each f16 scale 4×).
   - *Why `L-107`'s `HR=4` regressed:* untemplated `T=8` × `HR=4` = 32 acc regs tanked occupancy.
   - *Fix:* **KL-gated (−0.6–1.0 ms/round):** quantize `normed` to **Q8_1 on-the-fly inside `hc_inject_norm`** (0 extra launches, 4× less L2 traffic) and run **`hc_down_inj_q8_t<T>`** (`HR=2`, `uint4` loads, `__dp4a`, 4 BF16 `inj` rows keep FP32 `x`). **Exact alternative (−0.20–0.35 ms/round):** `T`-templated `HR=2` FP32.

---

### 5. Verify & MTP CUDA Graph Hygiene (100% Byte-Identical)
- **Files:** `engine/src/prefill.rs:2092-2344`; `engine/src/flashnext.rs:3429-3444, 5674-5761, 6166-6218, 7818-7829, 8085-8459`; `engine/kernels/flashnext.cu:3102-3142`.
- **Est. Impact:** **0.80–1.50 ms/round** + **128.7 MiB VRAM freed**.

1. **95 unfused `inject_rows` + `rmsnorm_1p_g` in `step_body_multi`** (`prefill.rs:2134..2337`): extend `hc_inject_norm` (`flashnext.cu:3102`) to `grid(T * hc)` (also fixing `rmsnorm_1p_g`'s double global read and `bsum`'s 2 redundant barriers → **−0.25–0.45 ms/round**).
2. **48 separate `shared_expert_gate.weight` 1-CTA GEMVs** (`flashnext.rs:8085, 8459`): `Engine::new` (`flashnext.rs:3429-3444`) **already builds and pins merged `.mlp.gate_sg.weight` (128.7 MiB VRAM)**, unused by `moe_gq`! Wire `gate_sg.weight` with `ld=513` (removes 51 launches/round, frees 128.7 MiB dup weights → **−0.10–0.15 ms/round**).
3. **48 duplicate `gq_quantize(x)` in `moe_gq`** (`flashnext.rs:8342, 8448`) + **`lins()` MMVQ bug** (`flashnext.rs:7818-7829` launches both `gq_quantize` and `q81_quantize` when `BESPOKE_MMVQ=1`): pass `(&xq, &xd)` to `shared_expert.{gate,up}_proj` (**−0.08–0.12 ms/round**).
4. **36 `gg_perm` launches in GDN `out_proj`** (`prefill.rs:2254, 2310`, `gguf.rs:612`): fuse into `gq_quant_perm` or have `gdn_rows` write tiled V-head order directly (also unlocks `mmvq_q6k` on all 36 `out_proj`s → **−0.08–0.14 ms/round**).
5. **MTP draft graph (`mtp_body`, ×3/round):**
   - Calls unfused `gated_residual` + 2 `inject`s = **30 wasted launches/round** (`flashnext.rs:5706-5713`); switch to `gated_residual_fused`.
   - Runs **dead `indexer.index_qk_proj` + `qsa_index2`** (`flashnext.rs:5761, 6166-6180`) even though `mtp_dense_window = 32768` skips QSA selection.
   - Runs `seq_sel` (32k ints) + 1-CTA `kv_resolve` (32k remaps) + `kv_copy_q8` every draft (`flashnext.rs:6188-6218`) despite MTP's VRAM pool holding the full 32k window → circular 32k ring buffer (`slot = pos % ring_cells`, **−0.15–0.30 ms/round** + 32 MiB VRAM).
6. **5 redundant D2D copies in `step_body_multi`** (including **2.43–8.0 MB `lg -> logits_m_dev` at `prefill.rs:2340`** that is dead in `cands_mode`!) + **~3,600 `cuGraphAddMemAllocNode`/`MemFreeNode` pairs** (plus dead `ucount`/`hbuf` at `flashnext.rs:8152, 8356`): replace per-layer `tmp()` in decode/verify/draft graphs with a <15 MiB pre-allocated scratch arena (**−0.06–0.12 ms/round**).

---

### 6. 128k / 256k VRAM & Expert-Cache Retention Bugs
- **Files:** `engine/src/prefill.rs:1418-1426`; `engine/src/flashnext.rs:483, 771-803, 2480, 3572-3574`.
- **Gate:** **Byte-identical** · **Est. Impact:** **+500–1,400+ MiB VRAM recovered** at 128k–256k (+250–700 resident expert slots → lower miss rate & less PCIe staging).

1. **`restore_chunks` called BEFORE `trim_mem_pool()` (`prefill.rs:1418-1426`):** After long prefills release base chunks, `restore_chunks(gpu, 1536 MiB)` runs *before* `trim_mem_pool()` (which runs inside `elastic_grow()` at `L1426`). The CUDA pool still holds 1–2 GB of freed prefill buffers, so `mem_get_info()` under-reports free VRAM and leaves **1–4 sized base chunks (300–1,200 MiB) permanently unrestored**, replacing them with uniform elastic slots (20–30% fewer experts/GiB). Call `trim_mem_pool()` first (as `restore_snap` already does at `flashnext.rs:523`).
2. **`ensure_kv` calls `elastic_shrink()` and NEVER regrows (`flashnext.rs:2480`):** Crossing `kv_cap` mid-decode permanently drops ~500–1,200 MiB of elastic expert slots for the rest of the reply! Call `elastic_grow()` at the end of `ensure_kv` when not inside prefill.
3. **Under opt-in `BESPOKE_CACHE_POLICY=strata` (`flashnext.rs:3572-3574`):** `n_stage = 320` wastes **~450–650 MiB** (staging slots are never admitted/relabelled → reset `stage_ctr = 0` per layer and allocate `n_stage = 32–48`); cap `adapt_swaps` from 160 (~320 MB H2D burst) down to ~16–32.

---

### 7. Decode GDN Recurrence: Deferred `gdn_commit` + `conv4_rows` Fusion + 96/192-CTA Split
- **Files:** `engine/kernels/flashnext.cu:309-428`; `engine/src/prefill.rs:1924-1948`.
- **Gate:** **100% Byte-identical** · **Est. Impact:** **0.65–1.00 ms/round** (36 layers = 75% of model).

1. **Deferred `gdn_commit` fused into next round's `gdn_rows` (−0.30–0.40 ms/round):** `gdn_commit` reads 113.2 MB + writes 113.2 MB of `S` on the critical path before MTP drafting — even though **MTP drafting (layer 48) never touches the 36 GDN states!** Then the next `gdn_rows` immediately re-reads 113.2 MB of `S`. Defer `S` commit via `pending_keep` (commit only ~200 KB `conv_state`/`ple_hist`/`last_hs`), apply `pending_keep` in registers at the start of the next `gdn_rows`, write committed `S` once, and proceed with `st[128]` hot in registers (existing `gdn_settle()` flushes on non-spec transitions). Saves **113.2 MB/round** of GDDR6X reads.
2. **`gdn_rows` + `conv4_rows` overhaul (−0.35–0.60 ms/round):**
   - `gdn_rows` runs **48 CTAs on 82 SMs** (34 SMs idle!), runs **13 `__syncthreads()` per token** (65 barriers/layer at T=5), and computes `sigm`/`softplus`/`expf` on all 128 threads (`-expf(alog)` is loop-invariant!).
   - `conv4_rows` adds 36 launches + 14.4 MB `conv` round-trip + stride-3 uncoalesced `state[c*3]`.
   - *Fix:* Fuse `conv4_rows` into `gdn_rows` (planar `conv_state[3][ch]` + `conv_w[4][ch]`); merge `qn`/`kn` reduction into 1 barrier + double-buffer `q/kk` SMEM (**13 → 3 barriers/token**); hoist `-expf(alog)` + thread-0 `beta/decay`; split `dv=128` across **4 warps = 192 CTAs (32 thr/CTA)** with a 4-entry atomic last-block head-norm finish (exact warp `0..3` sum order, 100% SM saturation).

---

## Tier 2 — High-Impact Decode & Cross-Cutting Wins

### 8. Fix `mtp_kv_rows` & `attn_rows(kv_only)` (Hits BOTH Decode & Prefill!)
- **Files:** `engine/src/prefill.rs:623-636, 1918-1923, 3190-3342`.
- **Gate:** **100% Byte-identical** · **Est. Impact:** **Decode: 0.25–0.55 ms/round** · **Prefill: 220–350 ms/pf32k (+2.0–3.2% across 8k–256k, ~2.0–2.8 s at 256k)**.
- **Root causes:** In both decode `spec_rollback` (every round with `keep > 1`, >80% of rounds — **eagerly outside any graph**) and prefill:
  1. Uses CPU `ck.row_f32` + pageable blocking `clone_htod(&emb)` instead of GPU `gg_emb_into`.
  2. Copies `hs` slice via `memcpy_dtod` instead of `HsAlias`.
  3. In decode for `keep >= 4` (`n * hc = 12 > 8`), `exl3_rows("mtp.fc_hidden", &hn, 12)` falls past `t <= 8` into **128-row prefill `gg_rows_gemm`** (91% wasted compute + pageable H2D).
  4. Calls unfused `gated_residual_rows(..., combine=true)` computing discarded `inject`.
  5. `attn_rows(kv_only=true)` computes the entire **12,288-col `q_proj` (~85% of FLOPs!)**, allocates 48 MB `q`+`gate`, runs 24/26 `attn_prep_rows` blocks for Q, runs `index_qk_proj` + `qsa_rows` for `iq`, and in decode runs `kv_stage_in` + `kv_publish` (H2D + 2×D2H) — **then discards all of it at `L3341`!**
- **Fix:** Graph-capture a lean `mtp_kv_append_rows(keep - 1)` inside `graphs_rb[(0, keep)]` (and fix `attn_rows(kv_only=true)` in prefill): GPU `gg_emb_into`, `HsAlias`, chunk `fc_hidden` to `<=8` rows, `combine=false`, compute **only `k_proj` + `v_proj`** via shared `lins()`, and append straight to MTP's KV ring.

---

### 9. Decode Attention (`attn_partial_gqa3`, `attn_merge`) & MTP Draft Head (`gemv_q4_rows`)
- **Files:** `engine/kernels/flashnext.cu:52-72, 1471-1495, 2696-2808, 6977-7021`; `engine/src/flashnext.rs:4057-4065`.
- **Est. Impact:** **0.50–1.00 ms/round**.
- **`gemv_q4_rows` (`L6977-7021`, 438 MiB/round across 3 MTP drafts):** Runs **128 quarter-rate `I2F.S32` + 128 scalar `LDS.32`** (reloading `xc` 4× across `r=0..3`) per 32-weight `uint4` × 4 rows, and launches `656` CTAs when sm_86 fits `82 × 6 = 492` (tail wave).
  - *KL-gated (**−0.25–0.45 ms/round**):* Quantize single 2560-float `x` to Q8_1 in SMEM in the prologue (<0.2 µs), unpack nibbles with 2 `LOP3`, run **8 `__dp4a`** + `-8 * xsum[c]`.
  - *Byte-identical (**−0.15–0.30 ms/round**):* IEEE FP32 magic-bias unpack (`0x4b000000`, 0 `I2F`), precompute `sum_xc[c]`, pad `sxp` to stride 36 for `float4` `LDS.128` hoisted outside `r=0..3`, launch `492` CTAs.
- **`attn_partial_gqa3_body` + `kvr8`/`kvr1` (`L52-72, L2696-2808`, Byte-identical, −0.15–0.35 ms/round):**
  - Permute `sq[12][256]` → `sq[12][2][128]` (eliminates **2-way bank conflicts on every `LDS.128`**, 96×/chunk).
  - Replace `kvr8`'s 16 `F2F` + 8 `I2F` + 8 `FMUL` with `__hmul2(__halves2half2(__short2half_rn(q0), __short2half_rn(q1)), __half2half2(sh))` + `__half22float2` (**100% bit-identical** since 7 + 11 = 18 ≤ 24 bits; or drop fp16 round-trip under KL).
  - Guard tail chunk `ca < cnt`/`cb < cnt`, serialize `pa`/`pb` reductions to free 16 regs, add `__launch_bounds__(256, 4)`, and *(KL-gated)* `ATT_CHUNK = 256` on MTP 32k (cuts `pacc` 12.6 → 3.15 MB/draft).
- **`attn_merge_body` (`L1471-1495`, Byte-identical, −0.10–0.20 ms/round):** On MTP 32k (`nch = 512`), runs **24 CTAs on 82 SMs** and **256× redundant `expf`** (3.1M SFU ops/draft). Compute `s_w[c]` cooperatively once in SMEM and launch `grid(nh * 4, T)` × `64` thr (**96 CTAs**).

---

### 10. Decode Route/Plan (`gq_route_plan`, `gq_uplan2_body`) & Small Dense GEMVs (`gemv_rows_vt_t`)
- **Files:** `engine/kernels/gguf.cu:921-936, 2661-2747, 3272-3350`; `engine/kernels/flashnext.cu:2527-2586, 5044-5098`.
- **Est. Impact:** **0.35–0.70 ms/round** (targets `+0.61 ms/round` route gap vs Strata in `L-216`).
1. **Forgotten parallel `sres` load in `gq_uplan2_body` (`gguf.cu:2670, 2695, 2703, 2746`, Byte-identical):** `__shared__ int sres[128]` is declared and cast `(void)sres;`, while thread 0 executes up to **160 serialized global `resid[...]` loads** (twice per leader!). Load `sres[tid]` in parallel, share with `gq_cpu_doorbell_body` in SMEM (cuts global `idx` round-trip & 8→4 barriers), and use warp `__ballot_sync` + `__popc` prefix sums.
2. **Redundant second `__threadfence_system()` (`gguf.cu:933-935`, Byte-identical):** `L933` already fenced all host writes; `L935` fences a device-only `*seq = s2` write (~50–150 µs/round across 48 layers).
3. **Dead full-512 softmax in `gq_route_warp_body` (`gguf.cu:3281-3324`) & `route_warp` (`flashnext.cu:5057-5097`, KL-gated):** `z` cancels algebraically in `(e_j/z) / sum_{top10}(e_i/z)`. Select top-10 directly on raw logits `v[0..15]`, then exponentiate & normalize only the 10 winners (16→1 `MUFU.EX2`/lane, 0 `z` reductions).
4. **`gemv_rows_vt_t` (`flashnext.cu:2527-2586`, 48× `mlp.gate` + 36× `in_proj_ab`):** For `in = 2560`, `nv = 320` on 256 threads leaves **75% of threads idle on iter 2** and re-reads `x` for **1.23 GB/round** L2 traffic. Add `R=4` multi-row sharing (**Byte-identical**) or `blockDim = 64` (**KL-gated**, `320/64 = 5` exact iters) → **−0.10–0.20 ms/round**.

---

### 11. Decode Host Overhead Bugs (`0.45 → ~0.12 ms/round`, Byte-Identical)
- **Files:** `engine/src/flashnext.rs:1146, 2080, 5022-5603`; `cores/vene-flashnext-cuda/src/main.rs:1506-1548`; `sdk/serve/src/server.rs:310, 891-901, 1269`; `sdk/sample/src/lib.rs:175-222`.
- **Est. Impact:** **0.30–0.45 ms/round host**.
1. **`flush_late()` completely neutered (`flashnext.rs:5548` vs `5601`):** `mtp_run` calls `self.flush_cache()?` on its very first line *before* launching `graphs_mtp`, running `cache_apply` synchronously off-overlap (**−0.06–0.12 ms/round**).
2. **Pageable 100 KB `resid_host` (>64 KB blocking driver bounce) + unconditional `resid_dirty` (`flashnext.rs:1146, 2080, 5022, 5284`):** Allocate `resid_host` pinned (`cuMemHostAlloc`); dirty only on real swaps; skip `stage_tab_dev` upload when `!relabel` (**−0.05–0.08 ms/round**).
3. **`cache_collect` 2× pageable blocking `clone_dtoh` + 97 heap `Vec`/HashMap allocs (`flashnext.rs:5090-5141`):** Put `route_all` (7.7 KB at T=4) in mapped pinned host memory written directly by `gq_route_plan` (0 D2H copies); replace `seen: Vec<i32>` with `[u64; 8]` bitset; `select_nth_unstable_by` in `adapt_strata` (**−0.05–0.09 ms/round**).
4. **Per-draft overhead (`flashnext.rs:5399-5409, 5573-5575`):** Guard 10 KB zero-`emb` alloc+copy behind `if self.emb_tab == 0`; pack draft top-32 into a single 256-byte mapped pinned buffer (eliminates 2 pageable D2H copies/draft × 3); launch `mtp_draft_topk` before `ngram.prefetch(ids)`, reuse `pending_ids` in `verify`, write `ngram.rows_into` directly into pinned `ng_m_host` (**−0.07–0.13 ms/round**).
5. **Hot-path churn:** Wrap `Config` in `Arc` (`self.cfg.clone()` currently clones 48 heap `String`s 8–10×/round = **~400–500 malloc/frees/round**!), cache ~50 uncached `std::env::var` calls/round in `OnceLock`, use stack `[_; 32]` in `dist_from_cands`, and fix **$O(N^2)$ `Detok::push`** (`server.rs:891-901`, currently stealing a physical core from `GgCpu` during long streamed replies).

---

### 12. Decode KV Streaming Overlap & Staging L2 Hygiene (128k–256k, Byte-Identical)
- **Files:** `engine/src/flashnext.rs:5780-5810`; `engine/kernels/flashnext.cu:7062-7222`; `engine/kernels/gguf.cu:2791-2814`; `engine/src/dma_pump.rs:104-136, 182-190`.
- **Est. Impact:** **0.20–0.65 ms/round at 128k–256k**.
- **Overlap `kv_resolve` + `kv_copy_q8` with QKV:** Move onto `mix_stream` before the join event (when `BESPOKE_QSA_BRANCH=1` puts `qsa_index_select` there), hiding KV PCIe misses behind `q/k/v_proj` + `attn_prep_r`.
- **Kernel cleanup:** In `kv_resolve`, warp-reduce `s_lookups` before `atomicAdd` (1024→32), replace 64-bit `%` in CLOCK sweep (`L7106`) with conditional subtract, emit `int4` in Step 4; in `kv_copy_q8`, use `blockDim=64` 2× unrolled (4 PCIe loads in flight) + `__stcs`.
- **Staging L2 hygiene:** Use `__ldcs` on host `src` and `__stcs` on VRAM `dst` in `gq_stage_part` / `gq_fetch_full` so concurrent staging stops trashing L2 for phase-0 resident experts (which currently slow down 44–55% under overlap).
- **If `dma_pump` is re-tested:** Split into `[all gate+up → landed_gu]` then `[all down → landed_dn]`, use `cuStreamWriteValue32_v2` instead of 4-byte `cuMemcpyHtoDAsync_v2`, fuse `dma_post_rows` into `gq_route_plan`, pin `dma-pump` off `GgCpu` cores, and fix `cuMemFreeHost` leak in `Drop`.

---

## Tier 3 — Highest-Impact Prefill Wins (+12–23% on Top of Gate g14)

### 13. Prefill QSA at Depth (`qsa_score_tc` + `qsa_select_rows2`)
- **Files:** `engine/kernels/prefill.cu:804-863`; `engine/src/prefill.rs:3365-3381`; `engine/kernels/flashnext.cu:3618-3722`.
- **Est. Impact:** **~5.5–7.0 s off pf256k (+5.5–8% at 256k)** (root cause of the +13 s mixer growth from 0→256k).
1. **`qsa_score_tc` (~4–5 s off pf256k):** `grid = (nb_max/64, T/64)` (`prefill.rs:3367`) streams all 33.5 MB FP32 `block_keys` from DRAM **16 separate times per micro-batch (103 GB per 16k pass!)**. Transpose/swizzle grid so query tiles share `block_keys` in L2 (10–15× less `block_keys` DRAM traffic), store FP16 `block_keys`/`iq`, and rewrite on `ldmatrix.x4` + `mma.m16n8k16` + `cp.async` double-buffered `128×128` tile (**Byte-identical** to current `qsa_score_tc`; optional FP16 `scores` halves 268 MB scratch & `qsa_select_rows2` BW under KL).
2. **`qsa_select_rows2` (Byte-identical, ~1.5–2.0 s off pf256k):** Same 2-pass coalesced `float4` 11-bit radix + `__match_any_sync` rewrite as Item #2 (**4–6× speedup** over 6 full scans of 256 MB `scores` = 295 GB/16k pass + stride-62 uncoalesced reads).

---

### 14. Prefill MoE GEMMs (`gg_moe_hg8` Producers + `<64`-Row `gg_moe_gemmh`/`gemmhg`)
- **Files:** `engine/kernels/gguf.cu:1448-1521, 3376-3942`; `engine/src/prefill.rs:4100-4107`.
- **Gate:** **100% Byte-identical** · **Est. Impact:** **370–560 ms/pf32k (+3.5–5.2% across 8k–256k)**.

1. **`gg_moe_hg8` producer pack (−150–260 ms/pf32k):**
   - **Pre-pack `prmt` selectors in SMEM `tab` (`L3607, L3642`):** `IQ2_S` shrinks 8 KB → **4 KB `uint32_t tab32[1024]`** (1 `LDS.32` instead of `LDS.64`, deletes 40 insts/unit); `IQ3_XXS` shrinks to **512 B `uint16_t tab16[256]`** (with algebraic `__popc` for `G_KSIGNS_IQ2XS`).
   - **Faster f16 sign spread (`L3609`):** `((b & 15u) * 0x10204080u) & 0x80808080u` fuses `&` + `^` into one `LOP3`, deleting 8 `IMAD`s/unit.
   - **IQ4_NL & IQ4_XS `hg8_half` rewrite (`L3514-3541, L3618-3633`):** `IQ4_XS` currently falls into the slow `else` path (`32× hg8_s8f + 32× FMUL + 16× F2F`) despite sharing `kv[16]`. Replace with either (a) 8-nibble `nib8` on `L[4]/H[4]` (120→84 insts, 0 `IMAD`s, single-`prmt` de-interleave+interleave `0x6240`/`0x7351`), or (b) `nib8` on **4 compile-time constant `uint8` regs `K0..K3 = kv[n] + 128`** (0 per-stage table build, 0 `F2FP`) + fused `prmt(a/b, 0x64006400, 0x5240/0x5341)` + `HADD2(-1152h)` + `HMUL2(dd)` (**~85 total insts**: 52 INT/PRMT + 32 on the idle FP16 pipe, bit-identical).
   - **IQ4_NL `rawst` bank-conflict & `LDS.U16` fix (`L3379, L3400-3406`):** `STR = 22` has `gcd(22, 32) = 2` (2-way bank conflicts) + 10 scalar `LDS.U16`/stage. Switch to `STR = 18` + **2× `LDS.64` + 1× `LDS.32`** (0% bank conflicts per half-warp on `sm_86`, 3 `LDS` vs 10). Cache `dh` across all `SG=8` stages for IQ2_S/IQ3_XXS; spread `prefetch.global.L2` to 1/group instead of an 8-prefetch burst on `g == 0`.
   - **Enable half-group `cp.async` staging for `IQ4_XS` (`SG = 4`, 64 B `qs` → 16–18 KB SMEM, fits inside 99 KB)** + **4-entry byte-plane LUT for `Q2_0`** (`{-d, 0, d, 2d}` → ~60 insts vs ~260).
   - **Pack `hg8` fused SwiGLU epilogue into `uint2` (`STG.E.64`) stores (`L3901-3921`)** via 1 quad-XOR shuffle.
2. **`gg_moe_gemmh`/`gemmhg` (`L1448-1521`, 0.48 s/pf32k) & `<64`-row remainders (`prefill.rs:4100-4107`) (−220–300 ms/pf32k):** Replace the pre-`hg7` 64×64 kernel (no `ldmatrix`, no `cp.async`, no double-buffering, 32× `I2F.S8`, no fused SwiGLU) with a 2-stage `64×128×32` `cp.async` + `ldmatrix` + `hg8_half` + **fused SwiGLU** kernel (deleting `gg_swiglu_items`, `work_guc`, `tok_c`, and the `gu` f32 buffer), and route all `(n - m) < 64` remainder tiles from `big` experts to it.

---

### 15. Prefill GDN Suite (`conv4_par` Fusion, `gdnc_scan`, `gdnc_prep_tc`, `gdn_ab_rows`)
- **Files:** `engine/kernels/prefill.cu:492-521, 2512-2908`; `engine/src/prefill.rs:896-921, 3019-3168`.
- **Est. Impact:** **370–470 ms/pf32k (+3.5–4.4% across 8k–256k, ~3.0–3.7 s at 256k)**.
1. **Fuse `conv4_par` + SiLU into `gdnc_prep_tc` (Q/K) and `gdnc_scan` (V) (Byte-identical, −115–127 ms/pf32k + 42 MB VRAM):** Read 3 halo rows directly from `qkv` (+ 1.5 KB rolling SMEM buffer for V), deleting `conv4_par` and the 42 MB `conv` buffer.
2. **`gdnc_scan` (`prefill.cu:2667-2908`, 420 ms/pf32k):**
   - *Byte-identical (**−35–50 ms/pf32k + 48 MB VRAM**):* Replace 256× `LDS.U16` `ld2()` (`L2884`) with `ldmatrix.m8n8.x4.trans` (and `ldmatrix` for B-loads); hoist loop-invariant `nw`/`inv` (`L2833-2834`) outside the 32-chunk loop; skip allocating dead 48 MB `oraw`+`out` (`prefill.rs:3043, 3057`) when `normf && out_h.is_some()`.
   - *KL-gated (**−140–200 ms/pf32k total**):* `grid = (48, 1)` leaves **41.5% of 82 SMs idle**. Split `dv = 128` across **2 blocks/head (`grid = (48, 2) = 96` blocks, 4 warps/block)** + single-FP16 normalized `K/Q` (halves `skq` SMEM 69.6→34.8 KB so 2 blks/SM fit, cuts `mma3` 3→2/1).
3. **`gdn_ab_rows` (`prefill.rs:896-921`, 100 ms/pf32k):** Launches two 48-col segments on 128-wide `hg7bf` = **16 blocks on 82 SMs** (80% idle). Use existing merged `in_proj_ab.weight` (`N = 96`, **Byte-identical: −35 ms**) + split-K `hg7s_bf16` `ks=8` (**KL-gated: −75–80 ms/pf32k**).
4. **`gdnc_prep_tc` (`prefill.cu:2512-2645`, 116 ms/pf32k, 22% occupancy):**
   - *Byte-identical (**−45–65 ms/pf32k**):* Alias `skk`/`sqk`/`sa` onto `sk`/`sq` after `L2580` (**41.5 → 33 KB SMEM = 3 blks/SM**, +50% occupancy); compute `expf(gt - gam)` **once** instead of twice (`L2623` & `L2639`, saving 512 SFU ops/warp); hold lane column `col[32]` in registers + `__shfl_sync` for the tri-solve (0 SMEM loads, 0 `__syncwarp()`, deletes `sa`); `float4`/`uint2` I/O.
   - *KL-gated (additional):* 2 warps/value head (**6 of 8 warps active** instead of 3 of 8) doing parallel 16×16 diagonal block inversion + `-(T_11 @ A_10) @ T_00`.

---

### 16. Prefill MoE Combine & Sync Pipeline
- **Files:** `engine/kernels/gguf.cu:1945-1979`; `engine/src/prefill.rs:2574-2590, 3923-4394`.
- **Est. Impact:** **200–480 ms/pf32k (+2.0–4.5% across 8k–256k)**.
1. **MoE `ye` / `gg_combine_tok4l` (362 ms/pf32k + 8.5% `hg8` down epilogue):**
   - *KL-gated, **deterministic** (**−200–250 ms/pf32k + 160 MB VRAM**):* Store `hg8` down output `ye` in **`f16`/`bf16`** — halves `hg8` down's 64 KB/tile epilogue write BW (`L-212`) and halves `gg_combine_tok4l`'s 314 GB/pf32k read traffic while keeping exact deterministic summation order. *(Footnote: fusing weighted `atomicAdd` into `hg8` down would save ~350–400 ms + 320 MB VRAM, but violates `SPEC.md`'s no-float-atomics determinism rule unless explicitly relaxed for prefill.)*
   - *Byte-identical (**−60–80 ms/pf32k**):* `blockDim = 128` (`640/128 = 5` exact iters vs 50% idle tail at 256), parallel lane `0..k-1` metadata load, `__ldcs` on `y` + `__stcs` on `ye`, pack all 7 `up!()` chunk arrays into 1 `HtodRing` upload, `[usize; 512]` instead of `HashMap`, skip reading zero `out` on chunk 0.
2. **Eliminate per-layer `s.clone_dtoh(&idx)` GPU drain (`prefill.rs:3923-4024`, −150–240 ms/pf32k):**
   - *Reopen condition for `BESPOKE_PF_SHARED_EARLY=1` (`L-159`/`L-198`):* Failed because (a) holding 160 MB `ysh` OOM'd 16k passes, AND (b) `L3928` queued `clone_dtoh(&idx)` **on `self.copy` behind 410 H2D expert copies**.
   - *Fix:* Delete **dead 1.31 MB/layer `rows_d`/`widx_d` upload** (`prefill.rs:3962-3963`, unused on `grouped == true`, **Byte-identical**); transfer `idx` on a **dedicated `d2h_stream`** while `shared_rows` writes `sigm(glg) * ysh` directly into `out` (**0 extra VRAM**, kills `alloc_zeros(out)` + `moe_add_shared`, KL-gated for init order); reuse `x16` in `shared_rows` + fused f16 `sa` (**Byte-identical**); wire `tail` event (`L4393`) to layer `l+1`'s pool copy wait + double-buffer `zc` chunk staging (**Byte-identical**, −25–60 ms).

---

### 17. Prefill `attn_q8b` (956 ms/pf32k)
- **Files:** `engine/kernels/prefill.cu:2263-2432`; `engine/src/prefill.rs:3389-3395`.
- **Est. Impact:** **200–320 ms/pf32k (+2.0–3.0% across 8k–256k, ~1.6–2.6 s at 256k)**.
- **Byte-identical (−170–260 ms/pf32k):**
  1. **Blocking `LDG.U16` scale load inside `gather()` (`prefill.cu:2305`) breaks the entire `cp.async` pipeline.** Stage all 8 scales (16 contiguous, 16B-aligned bytes at `+512`) via 32 `cp.async.cg` across the block instead of 128 blocking `LDG.U16`s.
  2. **Shrink SMEM 32.1 → 23.7 KB → 4 blks/SM (+33% occupancy):** `KR = 64` with 16B XOR swizzle, `part[4][12][33]`, alias `sP` onto `part[0]`, `__launch_bounds__(128, 4)`.
  3. Cache the 32 `sel` keys once/chunk in `__shared__ int s_keys[32]` (eliminates 44 redundant global `sel` loads/chunk).
  4. Write `att_h` (FP16) directly for `o_proj` (skips `gg_f32_to_f16` + 24 MB `att` alloc) and read `gate` directly from `q_raw` (stride `2*hd`, eliminating `attn_prep_rows`'s 24 MB `gate` copy = 9.2 GB/16k pass).
- **KL-gated (additional):** (a) Hoist the `1152` bias out of `q8_h2b` (deleting all 64 `HADD2`s/chunk by subtracting `1152 * sum(Q)` / `1152 * sum(P*svs)` once), or (b) run `Q·K` on **INT8 Tensor Cores `mma.m16n8k32.s32.s8.s8.s32`** (2× FP16 peak TOPS, 2× fewer `ks` steps, 0 `q8_h2b` on `K`).

---

## Tier 4 — Remaining Prefill & Decode Polish Wins

### 18. Prefill HC, Dequant & Elementwise Polish (100% Byte-Identical, −280–450 ms/pf32k)
- **Dead `mh`/`mb` writes & `mixed_all` D2D copies (`prefill.rs:2628-2656, 4018`):** All 48 MLP HCs write **10.5 MB/ubatch of `mh`+`mb` and drop them unread** (`L2656`), all 12 QSA HCs write dead 5.2 MB `mb`, and `L2650-2651` copies 16.1 GB/pass into `mixed_all`/`inj_all`. Write directly via `HsAlias`; write MLP `mh` directly into pass-wide `mixed_all_h` (replacing `moe_rows_gg`'s `x16`) → **−95–120 ms/pf32k**.
- **`hc_upmix2rt` (`gguf.cu:2416-2596`):** `LD = 40` halves causes **2-way bank conflicts on every `ldm_x4`**, and `L2559` reloads loop-invariant `1.f + gg_ldw(wnorm)` **16× per stream (64×/thread)**. Switch to `hg4_sw` `ST = 3` (48 KB = 2 blks/SM), fragment double-buffering, hoist `wn_val[4]`, `float4` `rs` load; write `hc_reduce_dn` directly to FP16 → **−60–100 ms/pf32k**.
- **`gg_deq_f16_*` (`gguf.cu:301-310`):** Byte-by-byte `deq8` + 8 scattered `STG.E.16` (12.5% store efficiency) + 50% idle tail on 320 chunks. Rewrite on `wunit32`/`hg8_half` + coalesced **`uint4` (`STG.E.128`)** stores → **−60–120 ms/pf32k**.
- **`gg_hg7_*` (`gguf.cu:2931-3081`):** *(Respecting `L-164`: keep `UNR=false, SERP=false`)* — replace runtime `kt % 3` in `gg_hg7_128` (`ST = 3`) with incremental wraparound SMEM pointers + port `hg8`'s `float4` quad-XOR epilogue; vectorize `gg_f32_to_f16`, `gg_f32_to_bf16`, `gg_swiglu_gu_h`, `hc_inject_rows`, `dense_reduce`, `moe_add_shared` to `float4` → **−40–80 ms/pf32k**.
- **`qsa_rows` / `qsa_blocks` / `rope_cs_rows` (`prefill.cu:51-69, 719-779`):** Precompute `inv_freq` + YaRN constants in `__constant__` and hoist `sin/cos` out of `hh` loop in `qsa_rows` (**−40–60 ms/pf32k**).
- **`ple_conv_seq` (`prefill.cu:1197-1224`):** Sequential over `T = 1024` (40 blks/82 SMs) + separate `k_add` + `eu` D2D copy → parallel `ple_conv_par` fused into `hs +=` (**−5–10 ms/pf32k** + frees 42 MB peak VRAM, preventing warm-up OOM retries).

---

### 19. Prefill Pass-0 N-Gram Streaming, Pass Persistence & Resident KV Gather (Byte-Identical)
- **Files:** `engine/src/prefill.rs:1368, 2435-2697, 2904-2956`; `engine/src/flashnext.rs:5817-6035`.
- **Pass-0 n-gram streaming (`L1368, L2450, L2613`):** Spawn pass-0 reader at `prefill_impl` entry (before `flush_cache`/`ensure_kv`/embedding), stream per-1024-token ubatch directly into pinned host RAM (sort-scatter, zero `binary_search`), upload async via `self.copy` → **−150–250 ms flat (+5–8% at 8k, +1.5–2% at 32k)** + ~250 ms at 256k (kills sync pageable H2D).
- **Persist `pool_buf` + `borrowed` across passes (`prefill.rs:2525-2567, 2693-2697`)** + **async once-per-layer `kv_publish` on copy stream** (`flashnext.rs:6001-6025`, currently serializes 16×2 D2H copies/layer on compute stream) → **~350–550 ms at 256k**.
- **Resident 32k KV gather in VRAM (`flashnext.rs:5860, 5955`):** Gather already-resident q8 records directly in VRAM instead of re-copying over PCIe (100% of pass-2 KV PCIe at 32k, 25% at 128k).

---

### 20. Decode Polish Kernels & Bonus Correctness Fix (Byte-Identical, −0.35–0.65 ms/round)
- **`topk32_part*` / `topk32_merge*` & `argmax_*` (`flashnext.cu:6565-6742`):** Currently **121 `__syncthreads()` barriers per top-32 call** (55 + 66 bitonic barriers, discarding that the 64 lists of 32 are already sorted!), scalar `logits` loads, and 1-thread serial `argmax_final`. Switch to `float4` loads + warp top-32 + pre-sorted merge (**~12 barriers**) + 1-warp `argmax_final` + fuse online-`z` into `topk32` for `mtp_mode == 3` (**−0.08–0.18 ms/round**).
- **`gg_gemv_bf16` (`gguf.cu:30-35, 198-232`), `gg_combine_rows` (`gguf.cu:354-363`), `gq_cpu_gather` (`gguf.cu:1035-1050`), fuse `gg_swiglu`→`gq_quant` (`gguf.cu:347, 404`):** `uint4` 128-bit BF16 loads + 16 lanes; `float4` 2D-grid `gg_combine_rows`; parallelize `gq_cpu_gather` across all 8 blocks (69% threads currently idle); fuse shared-expert `gg_swiglu`+`gq_quant` (48 fewer launches/round) (**−0.20–0.35 ms/round**).
- **`ple_core_rows` (`flashnext.cu:831-883`):** Fuse `rmsnorm(key) + rmsnorm(hs) + ple_gate_rows`, fuse `ple_conv_rows` into `hs +=`, transpose `ple_hist` `[10240][9]` → `[9][10240]` (eliminates 9× uncoalesced stride-36 reads) (**−0.04–0.08 ms/round**); load `ple.key_proj`/`value_proj` as Q8_0 wtype-3 (`gguf.rs:664-665`, frees **31 MiB VRAM**).
- **RoPE `__constant__` `inv_freq` + bonus YaRN bug fix (`flashnext.cu:492, 5115-5123, 5197-5205`):** Precompute `1.0 / pow(theta, 2i/rot)` in `__constant__ double[128]` and compute `sincos` once for `d < half_r` (**−0.05–0.12 ms/round**). **Bug:** `qsa_index2` (`L5120-5122`) and `qsa_index2_r` (`L5202-5204`) call raw `sin(a2)`/`cos(a2)` instead of `rope_sc(...)` for block keys, diverging from `qsa_index` whenever YaRN is enabled.

---

## Suggested Execution Batches

1. **Batch A — Zero-Risk Byte-Identical Decode Wins (~2.5–3.8 ms/round):**
   Items #6 (VRAM retention bugs), #11 (host bugs), #5 (verify & MTP graph hygiene), #8 (graph-captured `mtp_kv_append`), #1A+1C (kill `__vsub4`/`ld32`/`iq4_tab`/`G_KSIGNS` + `gq_moe_guq` `w[8]` reg reuse), #2 (`qsa_score_g` at ≥128k + `qsa_select_core` 2-pass fix).
2. **Batch B — Deep Decode Kernel + CPU Tier Wins (~2.5–4.0+ ms/round):**
   Items #3 (CPU tier zero-alloc + lock-free `SpinPool` + `#[target_feature]` + `SIGNED_IQ3XXS`/`G_KV4_U8`, then re-test CPU miss share > cap 2), #7 (deferred `gdn_commit` + `conv4` fusion + 192-CTA `gdn_rows`), #4 (decoupled `hc_up_mix_v3<T>` + Q8_1 `dp4a` `hc_down_inj_q8_t<T>`), #1B (coalesced 16-lane Q6_K GEMV), #9 (`gemv_q4_rows` `dp4a` + `attn_partial_gqa3`/`attn_merge`), #10 (`gq_uplan2` `sres` + fence + skip-softmax), #12 (KV streaming overlap + staging L2 hygiene).
3. **Batch C — Prefill +12–23%:**
   Items #13–#19 (`qsa_score_tc` swizzle + `qsa_select_rows2`, `gg_moe_hg8` producer pack + `<64`-row kernel, `attn_q8b` `cp.async` scales, `conv4` fusion + `gdnc_scan`/`prep`, MoE combine & sync, pass-0 n-gram streaming).
