# Bespoke workplan

Updated 2026-11-20 (Hy4 track added; Flash Next sections unchanged since 2026-11-19). The full previous version (every old phase, its numbers and done items) is archived at
`docs/archive/WORKPLAN-2026-11-18.md`; older ones sit beside it. Measurements and decisions live in the engine LOG
(`bespoke-infer/cores/vene-flashnext-cuda/engine/LOG.md`, "L-nnn"), progress in `docs/WORKLOG.md`.

How to use this file: plan here before starting a step, keep "Next up" ordered, move an item to "Done" (one line, with
its LOG entry) when it is finished, and write a WORKLOG entry after every step.

> **Active track (owner, 2026-11-23, first priority): the Ling-3.2-air core** — new VENE core `vene-ling32-cuda` for
> inclusionAI's Ling-3.2-air (FP8 checkpoint, our own Q4_K_M quant), targets ≥ 80 tok/s sampled decode and ≥ 2,000
> tok/s prefill at 256k. Plan and pinned decisions: [plans/ling32-core.md](plans/ling32-core.md) (P0 FP8 reference →
> P1 quantize → P2 correct core → P3 speed → P4 MTP → P5 vision). Hy4 waits.

> **Paused track (owner, 2026-11-20): the Hy4-Flash core** — a new VENE core `vene-hy4-cuda` for Tencent's Hy4-Flash
> (Maya-M GGUF), targets ≥ 50 tok/s decode and ≥ 1,500 tok/s prefill at 8k-256k. Full plan:
> [plans/hy4-core.md](plans/hy4-core.md) (P0 measurements → P1 correct core, KL vs Maya, no MTP → P2 parity with
> Maya → P3 big wins → P4 DFly2 drafter → P5 Flash Next features). The Flash Next items below (checkpoint
> `checkpoint-g15`) wait while this runs.

> **Supplement (2026-11-19):** Exhaustive kernel, CPU-tier, CUDA-graph, and pipeline optimization audit in
> [plans/neon-improvements.md](plans/neon-improvements.md) (ranked #1–#20 across decode and prefill, cross-checked
> against `LOG.md` `L-001..L-227` and `SPEC.md`).

---

## 1. Goal and scope

- **Engine:** the VENE core only (`bespoke-infer/cores/vene-flashnext-cuda`, RTX 3090). Cherry is another agent's
  work; the harness is out of scope; the web UI comes after the core work.
- **Model:** fixed — unsloth UD-IQ3_XXS GGUF of Qwen3.8 Flash Next, bundle `configs/shell-vene-gguf.toml`.
- **Target:** parity with Strata on the same quant, then a stable **+10 %**, on decode (sampled is the metric, greedy
  too) and prefill, at 8k and 32k first, then at depth (64k-200k).

## 2. Where we stand

Gate g14 (2026-11-19, `sim/gate.sh`, head-to-head, interleaved, seeds 11 / 22 × 2, means; LOG L-223):

| Point | Strata | Ours | Gap |
|---|---|---|---|
| Prefill 8k | 2,006 tok/s | 2,675 | **+33.4 %** |
| Prefill 32k | 2,547 | 2,973 | **+16.7 %** |
| Prefill 128k | 2,428 | 2,797 | **+15.2 %** |
| Prefill 256k | 2,246 | 2,607 | **+16.1 %** |
| Decode 8k, sampled | 10.71 ms/token | 10.50 | +2.0 % (ahead) |
| Decode 32k, sampled | 10.40 | 10.77 | −3.4 % |
| Decode 128k, sampled | 11.46 | 12.74 | −10.1 % |
| Decode 256k, sampled | 12.49 | 12.40 | +0.8 % (ahead) |
| Decode, greedy (8k / 32k / 128k / 256k) | 9.24 / 9.90 / 11.14 / 10.80 | 10.10 / 10.78 / 11.55 / 12.54 | −8.5 / −8.1 / −3.5 / −13.9 % |

What we know about the remaining gaps:
- **Decode:** g12 sampled: we emit more tokens per round than Strata but verified ~30 % more rows per round (more,
  less likely drafts); per row we are not dearer except for miss handling (PCIe staging + CPU-tier wait ~3.2 ms per row
  vs ~2.2). At equal width our 128k verify is ~7 % slower (ours T2 / T3 19.9 / 23.9 ms, Strata T 2.28 19.6). Done since:
  L-216 (n-gram rows early), L-217 (cut 0.85), L-218 (Strata's MoE split). Method: in-run A/B only (sim/dabl.sh with
  BESPOKE_AB, sim/abres.py) — single served runs measure the text. Gate g13 pending.
- **Prefill:** ahead at 8k, parity at 32k, ~+6 % at 128k / 256k after L-211. Kernel time at pf32k is level with
  Strata's (10.28 vs 10.37 s). The MoE is compute-bound (L-211): its expert GEMM runs at ~40 % of the unlocked
  tensor-core peak — the largest lever left at every depth. Attention is at parity (950 vs 938 ms at pf32k).

## 3. Rules (details in HANDOFF §3)

- Copy Strata's whole mechanism (read its source first); for a kernel, read the reference kernel's name and launch
  config from the trace and port its design (CUTLASS is open source) before inventing; then beat it for our card.
- Every optimization is a toggle; a default changes only on a measured win.
- Quality: byte-identical where claimed (`sim/pfab-wt.sh`); otherwise KL — 4-case prefill, 21-case decode — no
  regression beyond noise.
- Fixed: KV q8 at 256k context; the n-gram table stays on disk (≤ 500 MiB hot set in RAM); benchmarks sample at
  temperature 1.0.
- VENE: GPU work under `flock /mnt/barbara/bespoke/gpu.lock`, one engine at a time, never build during a benchmark.

---

## 4. Next up (in order)

1. **Prefill MoE: expert GEMM on the unlocked tensor cores** — [plan](plans/expert-gemm.md). Ours 3.85 s of
   expert GEMMs per pf32k at ~55 TF (40 % of the 142 TF peak); Strata 3.80 (int8 MMQ, gains nothing from the unlock).
   Steps: (0) ncu baseline [done], (1) hg8m — hg7's 4-stage mainloop with warp-specialized weight decode [done, L-212:
   experts −30..−38 % clock-locked, pf32k +7 %; down still ~16 % behind gate/up per FLOP], (2) SwiGLU in the gate/up epilogue
   [done, L-213], (3) fewer chunks [done, L-214: 32k-row chunks, pf128k 3,111, pf256k 2,769], (3) fewer chunks per layer →
   cheaper combine (0.52 vs 0.23 s), (4) MoE idle: routing grouped on the device, staged-expert copies queued up
   front. All byte-identical. Expected ~12-15 % off prefill at every depth.

2. **Prefill at 256k** — [plan](plans/ple-prefill-depth.md). g11: 256k −3.8 % (32k-128k at parity); PLE reads are
   hidden. Five improvements, in order: (1) 16k+ passes at depth [done, L-211: +8 %], (2) drop the unused f16 staging
   copy [done, L-211], (3) don't re-stage KV cells already in VRAM, (4) measure, then stage only selected blocks,
   (5) per-kernel traces of what makes the mixers grow with depth. Goal: 256k ≥ +10 % over Strata. Why 16k passes
   gained 8 % rather than the estimated 20 %: the MoE was never PCIe-bound (L-211); see item 1.

3. **Decode: draft policy** — the biggest gap (+6 % at 32k, +10 % at 128k). Levers and both engines' code:
   [draft-policy.md](plans/draft-policy.md); method: [draft-policy-calibration.md](plans/draft-policy-calibration.md).
   - Engine work first: exactness tests for every acceptance rule, the calibration log, max-length mode, an N-arm
     in-run A/B, the new levers (draft temperature, list size, full-softmax confidence, per-position thresholds,
     Gumbel-coupled drafts).
   - Then: A/A noise floor → logging runs (8k-256k, code and prose) → offline replay of stop policies and analytic
     screening of draft styles → racing over the shortlist → confirmation on held-out prompts → gate.
   - Done when: the pre-registered rule adopts a winner (or none beats the default), and sampled ms/token at 8k-256k
     is ≤ Strata's or the remaining difference is explained.

4. **Prefill leftovers** (32k is now −1.3 %):
   - GDN prep kernel (~50 ms per pf32k): 22 % occupancy, three of eight warps run the serial triangular solve.
   - The MoE's remaining f32 → f16 conversions (15-30 ms each).
   - The first pass's wait on n-gram reads (~0.5 s; drive-bound, L-197 — only overlap can help).

5. **HC4 — packed HC weights for decode** ([plan](plans/hc/hc4-decode-hc-pack.md)). Measurement only, from step 3's
   decode traces: build the pf3z decode only if the decode HC kernels turn out DRAM-bound (L-115 found them
   latency-bound).

6. **Final parity gate.** Interleaved served A/B vs Strata — sampled and greedy, seeds 11 / 22, 8k / 32k / 128k /
   256k, ≥ 2 reps;
   KL on every adopted non-identical change. Parity = ours ≤ Strata on every point. Then the +10 % work and depth.

### Open backlog (re-measure before working on any of these; numbers are from before L-192)

Decode per-window cost (L-202 found windows level at equal width, so these are small now):
- Host work around each window (ours ~0.4-0.5 ms vs Strata ~0.2).
- MoE tail fusions (Strata's post-combine: hit rows added in the combine, CPU-row copy fused with its wait).
- Router + plan stage (~33 vs ~21 µs per layer).
- QSA attention core at T4 (+0.3 ms per window when measured).
- Strata's sm_86 default switches not yet audited: SIDE_MIXER=2, ATTN_DAILY, GR_UP75, QSA_ROWS.
- Bug: CUDA OOM on the request after a decode when the CPU-tier cap is above 2.

Prefill structure:
- A persistent expert ring across passes (pass start costs ~130 ms: drain, trim, query, allocate).
- MTP parking: lend the MTP layer's expert VRAM to the prefill pool during long prefills (Strata's "prompt room").

Long context:

---

## 5. Done (most recent first)

| Item | Result | LOG |
|---|---|---|
| Default deploy L-021: QSA + host-RAM KV + Intuit DSpark W3 + L-020b p0 recipe; QSA re-arm on state moves | 64/64 live checks (54 + S11), 0 FAIL; selftest 0 FAIL, vision 6/6, spec-mt 6/6, state 8/8, park 12/12; 17.45 ms 131k host, 3.4 GiB VRAM free; live 131k single-shot prefill still hits the pre-existing ~95 s wedge | L-021 |
| Decode: Strata's MoE pipeline + miss split in the bundle | in-run −1..−2 % (per-row window time) | L-218 |
| Decode: draft confidence cut 0.7 → 0.85 | in-run −3..−5 % ms/token, 8k-256k | L-217 |
| Decode: n-gram rows ready before the verify | ple_wait 2.46 → 1.51 ms per round (traced) | L-216 |
| 32k-row MoE chunks, compact gate/up buffer, fixed-size chunk buffers | MoE + combine 3.24 → 2.74 s per pf32k (kernels); pf128k 3,111, pf256k 2,769 | L-214 |
| SwiGLU fused into hg8's gate/up epilogue | gate/up + SwiGLU −6.7 % clock-locked, identical | L-213 |
| Expert GEMM hg8 (warp-specialized, staged raw bytes, codebook tables) | experts −30..−38 % (clock-locked), pf32k +7 %, identical | L-212 |
| Attention vs Strata at pf32k | parity (950 vs 938 ms); the gpu-forward 1.54 s was the f16 path | expert-gemm.md |
| Prefill at depth: 16k passes, records-only staging | 256k +8 % (2,379 vs Strata 2,249), 128k ~+6 % | L-211 |
| 256k prefill out-of-memory | one score scratch per pass + allocation retry; 3 of 3 runs pass | L-210 |
| Gate g11 with 128k / 256k | standing table above | L-209 |
| HC3 norm folded into the down GEMM | closed: stage B net-negative after HC2, stage A′ measured +59 ms | L-208 |
| HC2 norm kernel, FlashInfer's design | −27 % of the norm, KL-gated | L-207 |
| HC1 upmix (raster, stores, batched loads) | −9 %, identical | L-206 |
| HC down + inject GEMM (CUTLASS sm80 port, inject in tile padding) | −39 % of the HC projections; faster per row than Strata's cuBLAS | L-205 |
| Router + shared gate / PLE key + value as one launch; HC split-K 4 | small, identical / KL-gated | L-201, L-203 |
| Prefill: int8 codes by byte permute, GDN a/b one launch, 128-wide tiles, warm-up OOM fix | −386 ms of pf32k kernels | L-200 |
| HC GEMM 128-token tiles, GDN norm in the scan, per-layer f16 weights | identical / KL-gated | L-199 |
| Strata differences SD0-SD8 ([plans](plans/sd/)) | SD0, SD1, SD4 done; SD2b propose-last adopted; SD3 / SD6 covered by L-195..L-207; SD5 not needed (our combine is cheaper, L-193); SD2a / SD2c / SD2d / SD8 neutral, opt-in; SD7 drive-bound | L-192..L-198 |
| n-gram table in Huffman pages + Strata-style direct reader | 69 GB table; cold prefill +2-8 % | L-186, L-187 |
| Verify candidates in the graph, MTP KV pool sized, CPU tier at 32k | | L-185 |
| Exact router / float tensors (BF16), HC from the file's Q8_0, grammar-constrained `tool_choice: auto` | | WORKLOG 2026-11-16 |

---

## 6. After parity + 10 % (owner: not before)

- **Per-layer KV quantization** (RadianceMemory's autoquant): cheapest K / V layout per attention layer within KL
  noise of q8; KVarN as one candidate layout.
  - *Cherry (`L-007`, `L-018`) proven findings to transfer:* per-slot mixed-precision block-32 (`q6_0`/`q5_0`/`q4_0`)
    + **LDS-staged KVarN-4/5** (exact `1024 B` axis block `Ak f32 | Bk f16 | Ck f16`, single-`uvec4` bit unpack,
    per-128-token-tile shared-memory axis staging) hits 95–99 % of `q6_0` decode speed (faster than `q8_0`) with
    +15–33 % more KV pages at `~balanced` KL. Skip `fp8` (no native FP8 Tensor Cores on `sm_86`) and skip `kvarn8`
    (`q8_0` already dominates at 8-bit without tail-ring overhead).
- **Two-level KV residency & host-RAM offloading** *(Cherry `L-011`)*: zero-copy `detach_slot` while VRAM has room +
  single-stream `cudaMemcpyAsync` `park`/`unpark` of idle KV pages & recurrent/GDN state checkpoints into lazy pinned
  host-RAM `HostSlots` + shared-prefix pinning. Eliminates prompt-cache thrashing across interleaved agent sessions.
- **Prefix-cached & multi-turn speculation resume** *(Cherry `L-014`, `L-019a`)*: hot zero-DMA drafter resume when
  continuing the active sequence + host-RAM `DraftSnap` snapshot/restore on interleaved chats & forks, so speculation
  stays active on cached agent turns (not just turn 1).
- **Compact gather sparse attention + pinned host-RAM full KV (`--ram-kv`)** *(Cherry `L-017`/`L-017b`)*: single
  contiguous pinned host-RAM KV arena (`cudaHostAlloc`/UVA) paired with compact block-ID gather attention (`attn_qsa`)
  for the full-attention layers only — frees gigabytes of VRAM for 256k–512k contexts at ~50+ tok/s from host RAM.
- **Vision** — full plan in [plans/vision.md](plans/vision.md).
  - *Cherry (`L-010`, `L-015`) proven pattern:* RAM-resident streaming vision tower (`0 MiB` persistent VRAM) with
    ping-pong host→device copy streams, full-row GEMM occupancy, and cached `mmproj` SHA-256 at load (~2× faster encode).
- **Serving hardening & live stress gate** *(Cherry `L-012`, `L-013`)*: `64 MiB` axum body limit, `catch_unwind` →
  `503 Health::Failed`, full OpenAI `logprobs`/`top_logprobs`, grammar-constrained `response_format`/`tool_choice`,
  and the 54-check live `tools/e2e_stress.py` suite as a pre-deploy gate.
- **Ideas from the Strata forks** (`bespoke-infer/tools/parity/forks/`): decode without PCIe staging (all misses on the
  CPU tier), smaller expert-cache slots, adamant's tuned MTP drafter (ask before downloading).

## 7. Research (past the main goals)

- **GPU simulator for tuning without blocking the 3090** (owner: promising, its own work). Accel-Sim, trace-driven
  (NVBit traces captured once on the GPU), per kernel at real shapes. Validate first: it must reproduce the orderings
  measured in L-205..L-208, including the non-gains. Download needs the owner's OK. Details: WORKLOG 2026-11-18.
- **R1 IndexCache on QSA:** top-k selections correlate across adjacent layers (arXiv 2603.12201); a training-free search
  for which of the 12 indexers can reuse a neighbour's selection.
- **R2 Expert prefetch with a routing-path predictor** (ExpertFlow, arXiv 2410.17954); `docs/kb/expert-prefetching.md`.
  Hy4 (2026-11-24): next-layer prefetch with the frozen router is served (−4.5 %); learned predictors need far more
  routing data than 12k tokens — `docs/research/hy4-expert-prefetching.md`.
- **R3 AdaSD adaptive draft stopping** (entropy of rejected tokens as the threshold; lossless, no training).
- **R4 MTP router → main routing; draft-time expert prefetch** (owner 2026-11-18).
  - Idea: the MTP draft layer has its own MoE router. If its picks predict the main model's picks for the same token,
    the experts the verify will miss can be copied into VRAM while the drafts run (verify windows spend ~9 ms on
    missed experts vs Strata's ~6, L-185). Lossless.
  - Step 1, measurement only: log per verify row the MTP layer's top-10 experts and the main model's top-10 per layer
    (greedy and sampled, 8k / 32k). Report per layer the overlap and the share of cache misses the MTP picked; compare
    with a cheap baseline (the previous token's experts at the same layer).
  - Step 2 only if a predictor covers a material share of misses: prefetch during drafting, measure staging per window.
  - Related, separate: Strata's residency-biased routing (`STRATA_ROUTE_RESIDENT`) — changes outputs, needs the KL gate.
  - Rejected: choosing draft tokens by residency (routing is unknown before verify; a non-top draft is mostly rejected).

## 8. Later and parked

- **CHERRY (`cherry-inkling2-vulkan`) — Inkling-2-Mini DFlash 2 block-diffusion drafter** *(parked — do NOT auto-start after `L-021`; wait for explicit owner go-ahead)*:
  - Source: [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) (5-layer Qwen3 non-causal block-diffusion drafter, `block_size=8` / 7 parallel draft tokens, `sliding_window=2048` on all 5 layers → fixed `40 MiB` SWA KV per seq vs DSpark's `272 MiB` @ 131k, `944 MiB` BF16 / `~500 MiB` Q8_0 weights, same visit-capture hook points `target_layer_ids=[5, 23, 41, 48]`, 2-tap dynamic conv + rank-256 `top_k=16` path selector).
  - Expected RX 6900 XT profile: effortless VRAM fit post-`--qsa --ram-kv`; single parallel `batch=8` draft pass (~3–3.5 ms); main bottleneck is `n=8` MoE verify fan-out (~38–42 ms vs ~28 ms for `n=4`, so ~+10–20% over Intuit DSpark `W=3` on code/math and ~even on chat unless paired with `block_size=6` or a faster batched `n=8` MoE verify kernel).
  - Scope when started: (1) `safetensors` → Q8_0/Q6_K GGUF converter, (2) non-causal SWA + target-feature KV injection + 2-tap dynamic conv, (3) rank-256 `top_k=16` selector + `n=8` verify loop.
- **CHERRY (`cherry-inkling2-vulkan`) — Selective Wave32 A/B on VGPR-heavy RDNA2 kernels** *(parked — cheap experiment for future scope)*:
  - Currently [gpu.rs](bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/gpu.rs) forces `required_subgroup_size(64)` on all compute pipelines. On native Wave32 RDNA2 (`gfx1030`), A/B testing `required_subgroup_size(32)` on VGPR-heavy / occupancy-limited kernels (`gemm2`, `attn3`, `mmv6`/`mmv7` — noting `mmv6`/`mmv7` currently assume 64-lane `WGS = 64 * WAVES` while `attn3` already branches on `gl_SubgroupSize`) is cheap to try and may improve occupancy / reduce VGPR pressure.
- **CHERRY (`cherry-inkling2-vulkan`) — Prefill `gemm2` / `mm_moe` workgroup tile swizzling (Infinity Cache)** *(parked — cheap prefill/TTFT experiment)*:
  - Remap `(gl_WorkGroupID.x, gl_WorkGroupID.y)` into small `M×N` super-tiles (e.g. `4×4` / `8×4` tile groups) in `gemm2` / `mm_moe` to keep weight and activation tiles resident in the RX 6900 XT's 128 MB Infinity Cache across all 80 CUs. ~10 lines of GLSL, bit-identical output; potential ~5–10% long-context prefill / TTFT speedup if not purely IQ3 dequant/ALU-bound.
- **CHERRY (`cherry-inkling2-vulkan`) — MoE cost-aware adaptive draft length `W` + AdaSD confidence-gated stopping** *(parked — low-effort, lossless spec-decode win; EVICT `2605.00342`, Cascade `2506.20675`, AdaSD `2512.11280`)*:
  - Dynamically choose per-round draft length `W` (stopping early on low-confidence / high-entropy draft tokens) against our profiled MoE verify cost curve (`n=1` 14 ms → `n=4` 28 ms → `n=8` 40 ms). Target verification stays 100% lossless; expected +3–8% spec tok/s (stacks with DSpark and future DFlash 2).
- **CHERRY (`cherry-inkling2-vulkan`) — Pass-1 self-speculation for `inkling2_loop`** *(parked — research/future; Wake/Late Entry `2611.24576`, LoopSkim `2611.19896`, LoopFill `2611.19649`)*:
  - Use Pass 1 (first 24 visits) of the 2-pass loop as a zero-extra-weight drafter verified by Pass 2. Ceiling ~1.1–1.3× at `T=2`; requires an exact-verify gate before any engine work.
- **Secondary Workplan — Transferable Gems Mined from `Chromadera/nib`** *(parked — next optimization wave; all 5 also applicable to the future **Qwen Flash Next / VENE** core)*:
  1. **Exact `m`-row speculative verify** *(CHERRY + future QFN/VENE core)*: generalize `L-024a`'s bit-exact single-weight-read multi-row verify to arbitrary exact `m = 2..8` (no power-of-two bucket padding, no per-row fallback).
  2. **DSpark shortlist head (`32,834` rows vs `201,024`) + head folding** *(CHERRY + future QFN/VENE core drafter)*: ~6× smaller drafter `lm_head` VRAM read per draft step + fold final RMSNorm/scale into head weights at load time (100% lossless under main-model verify).
  3. **Confidence-gated adaptive drafting (`m = 2..8`)** *(CHERRY + future QFN/VENE core)*: dynamically draft 1–7 tokens/round based on drafter confidence, stopping early on uncertain tokens and bursting up to 7 on JSON/code. Prerequisite on CHERRY: resolve the pre-existing QSA `W=0↔W=3` depth tie drift (`22/27` mismatches at 2040/32k) before widening `W`.
  4. **MoE epilogue fusion** *(CHERRY + future QFN/VENE core)*: fuse `SwiGLU` into `gate_up` and router-weighted scatter-add into `down` in registers across all 48 visits, cutting kernel launches, barriers, and intermediate memory round-trips.
  5. **16-byte-aligned IQ/quant SoA weight repacking at load time** *(CHERRY + future QFN/VENE core for unaligned GGUF IQ/K-quant blocks)*: repack 98-byte `IQ3_XXS` (or unaligned K-quant) blocks on GPU at startup into coalesced 16-byte-aligned Structure-of-Arrays layouts (scales / indices / signs) to eliminate unaligned `u32h` funnel loads and push MoE decode closer to the 507 GB/s DRAM ceiling.
- **Quantization track** (owner: after enough inference work). Lead idea: unsloth UD's per-tensor bit allocation with a
  better coder (EXL3-style trellis or entropy-coded uniform). `docs/quant-study/08`, `09`. Also look at Basalt's /
  adamant's own quant format.
- **Parked:** web UI, harness, cherry, quant choice.
