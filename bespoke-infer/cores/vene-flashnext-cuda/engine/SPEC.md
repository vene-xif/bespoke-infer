# SPEC: cuda (Flash Next on sm_86)

> Input artifact (DESIGN §5.4a).

**Version:** 2 · **Status:** adopted · **Owner review:** pending

## Purpose

All GPU work of the `vene` / Qwen3.8-Flash-Next bundle: EXL3 linears, hyper-connections, Gated DeltaNet, QSA
attention, MoE with an expert cache, PLE, head, sampling, and the decode step as one CUDA graph.

## Scope

- **Bundle(s):** `vene` / Qwen3.8-Flash-Next / `turboderp/Qwen3.8-Flash-Next-exl3:3.18bpw_h6_ng8` + official BF16
  n-gram table (v2, owner 2026-11-11: size parity with Strata's IQ3_S; v1 was `3.68bpw_h6_ng8`, still runs).
- **Device / API:** RTX 3090, sm_86, CUDA 13.2 driver API via cudarc; kernels compiled by nvcc to cubins.
- **Architecture:** `qwen4_exp` text model (M0-PLAN §1).
- **Shapes:** hidden 2560 (×4 streams), 48 layers (36 GDN + 12 QSA attention), 512 experts top-10 at 640, vocab
  248,320. EXL3 widths as stored: 7-bit dense / shared / attention, 3.5–4-bit routed experts, 6-bit head.
- **Batch buckets:** decode m = 1, 2, 4 (MTP verify later), prefill ubatch up to 4096.

## Interface

Coarse: `Gpu` (context, stream, modules) and, per bundle, a `FlashNext` engine with `prefill(tokens)` /
`decode_step()` returning logits, owning its KV / state buffers. No op-level plugin API.

## Correctness

- **Oracle cases:** every kernel vs its plain reference kernel or the CPU reference (`bespoke-model::flashnext`),
  on random inputs and real weights. End to end: KL / top-1 vs the published references (tune split), then held-out.
- **Tolerances:** EXL3 reconstruct bit-exact; GEMV/GEMM rel. error ≤ 1e-3 vs f32 reference (f16 MMA accumulate
  allowed); end-to-end KL within noise of the CPU reference's.
- **Determinism:** a row's results independent of batch composition and step width (DESIGN §4.7): fixed reduction
  orders, no float atomics in reductions.
- **Adversarial checks:** NaN/Inf scans on outputs, shapes off the test grid (m = 3, odd tile counts).

## Performance

- **Targets (M0):** ≥ 50 t/s decode and ≥ 500 t/s prefill on W1–W5.
- **Roofline ceiling:** decode bytes/token ≈ 3.2 GB dense + 0.48 GB head + hits × 1.03 GB experts at ~936 GB/s;
  misses over PCIe gen4 ×16 (~25 GB/s). Every kernel reports % of bandwidth (decode) or compute (prefill).
- **Measured how:** CUDA events, medians of ≥ 20 runs after warm-up, at the 280 W cap.

## Graph hygiene (decode / verify; D.S.W12 X1, 2026-11-14)

- No new device-to-device copy nodes in the decode, verify, draft or rollback graphs: a producer writes its result
  where the consumer reads it (pass the destination slice, or a row stride, instead of copying a temporary). The
  8k profile of 2026-11-14 had ~550 D2D copies and ~2,340 kernels per verify round; every copy node costs a launch
  slot and ~1–8 µs on the main stream.
- New kernels that touch per-row data take a row stride rather than requiring a contiguous temporary (examples: z /
  a / b strides of `gdn_rows`, the router's row stride in `route_topk2`, the gate stride of `combine_uniq`).
- Prefer launching one kernel over several tables (descriptor tables of count > 1) to launching the same kernel per
  tensor, when the per-tensor arithmetic (splits, tiles, order) stays the same.

## Constraints

- **Memory:** 24 GB VRAM: weights + KV + state + scratch, the rest is expert cache (M0-PLAN §2).
- **Licence:** Apache-2.0. Ported designs from exllamav3 (MIT), listed in NOTICE when code is ported.
- **Dependencies:** cudarc (MIT/Apache-2.0), half.

## Out of scope

- Other GPUs and Vulkan (separate modules for `cherry` / `aux1`).

## Version history

| Version | Date | Change | Why |
|---|---|---|---|
| 1 | 2026-11-06 | initial | M0 |

---

## Batched decode step (speculative verify) — v0.1, 2026-11-07

**Why.** MTP speculation (LOG L-007) only pays if verifying the draft — a forward over T = 1 + k tokens, k ≤ 4 —
costs little more than one decode step. The prefill path at T = 2–5 does not: per-layer host routing syncs and
64-row tensor-core tiles. Strata's ~2.2× decode comes from exactly this.

**Interface.** `Engine::step_multi(tokens: &[u32], ngram_ids: &[Vec<u64>]) -> Vec<Vec<f32>>`: consume T tokens at
positions pos .. pos+T-1, return T logit rows; `Engine::rollback(n)`: forget the last n positions (KV is
positional; recurrent GDN / conv state needs a checkpoint before the verify — taken by step_multi itself and
restored for the rejected tail by re-running the accepted prefix, or by keeping per-row states, see below).

**Pieces.**
1. Multi-row EXL3 GEMV (`batch_gemv_rows`): the v4 GEMV with T ≤ 8 input rows; each lane decodes its 8 weights
   once and applies them to every row (weights read and decoded once). Same for the dense f16 GEMV.
2. Row kernels from prefill: RMSNorm, HC mix / inject, conv4_seq, gdn_seq2 (T sequential steps, state in
   registers), attn_rows2 with p0 = pos (causal within the T rows), QSA rows.
3. MoE for T tokens without a host sync: route on the GPU, union of experts over the T rows built on the GPU
   (residency table → slot or staging or zero-copy pinned host, as `moe_build_desc`), one descriptor batch with
   per-(expert, row) work.
4. GDN state for rejection: the verify keeps the state after each row (T × state per GDN layer, 36 × 48 × 64 KB
   × T — 0.5 GB at T = 4, too much) → instead save the pre-verify state (one copy, 110 MB) and, after acceptance
   of a < T rows, restore and re-run only the a accepted rows through the GDN/conv kernels (cheap: no weights).
   Attention KV for rejected rows is simply overwritten later.
5. CUDA graph per T.

**Acceptance gate.** step_multi logits vs T sequential `step` calls: KL ≤ 1e-3 per row (summation order); greedy
speculative decoding output identical to plain greedy decoding on the tune cases.
