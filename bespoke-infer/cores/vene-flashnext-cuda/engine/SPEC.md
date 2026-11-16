# SPEC: cuda (Flash Next on sm_86)

> Input artifact (DESIGN §5.4a).

**Version:** 3 · **Status:** adopted · **Owner review:** pending

## Purpose

All GPU work of the `vene` / Qwen3.8-Flash-Next bundle: GGUF (and EXL3) linears, hyper-connections, Gated DeltaNet,
QSA attention, MoE with an expert cache and a CPU expert tier, PLE, head, sampling, MTP speculation, and the decode /
verify step as CUDA graphs.

## Scope

- **Bundle(s):** `vene` / Qwen3.8-Flash-Next / unsloth **UD-IQ3_XXS GGUF** (shards 1-3 + the checkpoint's MTP) +
  the official n-gram table in lossless pk12 packing on disk (≤ 500 MiB hot set in memory); KV q8 at 262,144 tokens,
  native RoPE, KV streaming; config `bespoke-infer/configs/shell-vene-gguf.toml` (v3, owner 2026-11-14 / 16). v2 was
  `turboderp/Qwen3.8-Flash-Next-exl3:3.18bpw_h6_ng8` (still runs; `configs/shell-vene.toml`).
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

- **Targets (v3, owner 2026-11-16):** parity with Strata on the same quant, then a stable +10 %, on decode
  (dec8k / dec32k), prefill (pf8k / pf32k) and both at 32k / 64k / 128k / 200k (`docs/WORKPLAN.md`). M0's
  ≥ 50 / ≥ 500 t/s were met.
- **Roofline ceiling:** decode bytes/token ≈ 3.2 GB dense + 0.48 GB head + hits × 1.03 GB experts at ~936 GB/s;
  misses over PCIe gen4 ×16 (~25 GB/s). Every kernel reports % of bandwidth (decode) or compute (prefill).
- **Measured how:** kernels — CUDA events, round-robin medians after warm-up, at the 280 W cap; served — the matched
  scripts (sim/ds.sh vs sds.sh, sim/pfs.sh), interleaved A/B, ≥ 2-3 reps, under the VENE GPU lock.

## Graph hygiene (decode / verify; D.S.W12 X1, 2026-11-14)

- No new device-to-device copy nodes in the decode, verify, draft or rollback graphs: a producer writes its result
  where the consumer reads it (pass the destination slice, or a row stride, instead of copying a temporary). The
  8k profile of 2026-11-14 had ~550 D2D copies and ~2,340 kernels per verify round; every copy node costs a launch
  slot and ~1–8 µs on the main stream.
- New kernels that touch per-row data take a row stride rather than requiring a contiguous temporary (examples: z /
  a / b strides of `gdn_rows`, the router's row stride in `route_topk2`, the gate stride of `combine_uniq`).
- Prefer launching one kernel over several tables (descriptor tables of count > 1) to launching the same kernel per
  tensor, when the per-tensor arithmetic (splits, tiles, order) stays the same.

## GGUF weights (WORKPLAN Phase G, draft 2026-11-14)

Source of the mapping: llama.cpp `conversion/qwen4exp.py` + `qwen.py` (`_LinearAttentionVReorderBase`,
`Qwen3NextModel`) — what the GGUF holds relative to the HF checkpoint our EXL3 path reads. Strata's `src/core/layer.cpp`
consumes the same tensors. GGUF dims are [in, out(, experts)].

| GGUF | HF / ours | transform in the GGUF (undo or honour at load) |
|---|---|---|
| `token_embd`, `output` | embed_tokens, lm_head | — (Q6_K) |
| `blk.N.attn_q/k/v/output`, `attn_q_norm/k_norm` | self_attn.q/k/v/o_proj, q_norm/k_norm | norms +1 |
| `blk.N.indexer.q_proj` + `k_proj` | indexer.index_qk_proj (split q rows, k rows) | concat back; norms +1 |
| `blk.N.attn_qkv`, `attn_gate` (GDN layers) | linear_attn.in_proj_qkv, in_proj_z | V heads grouped → tiled (rows) |
| `blk.N.ssm_alpha/beta` (F32) | in_proj_a / in_proj_b | V heads tiled (rows) |
| `blk.N.ssm_a` (F32) | A_log | −exp(A_log); V heads tiled |
| `blk.N.ssm_dt.bias` | dt_bias | V heads tiled |
| `blk.N.ssm_conv1d` [4, 10240] | conv1d [10240, 1, 4] | squeezed; V channels tiled |
| `blk.N.ssm_norm` | linear_attn.norm | none (no +1) |
| `blk.N.ssm_out` | linear_attn.out_proj | **input columns** V-tiled: not undoable in 256-blocks → GDN writes its output in tiled head order (v head j ↔ k head j mod 16) or a gather before out_proj |
| `blk.N.hc_{attn,ffn}_{up,down,norm,inject}`, `output_hc_*` | hyper-connection params | norms +1 (check per tensor) |
| `blk.N.ffn_gate_inp` (F32), `ffn_gate_inp_shexp` | mlp.gate, shared_expert_gate | — |
| `blk.N.ffn_{gate,up}_shexp` (Q6_K), `ffn_down_shexp` (Q8_0) | shared_expert.* | — |
| `blk.N.ffn_{gate,up,down}_exps` [in, out, 512] | experts.E.* | stacked; slice per expert |
| `blk.1.ple_{key,value}` (Q8_0), `ple_conv1d`, `ple_norm_*` | ple.* | conv squeezed; norms +1 |
| `per_layer_token_embd` (shard 4) | ngram_embedding shards | not used: pk12 table |
| MTP file `blk.48.*`, `blk.48.nextn.{eh_proj,enorm,hnorm,hc_head_*}` | mtp.* | as above |

Load rules: Q8_0 dense → wtype 3 (lossless repack); BF16 → wtype 1; F32 small tensors → f32 buffers where kernels take
them, else bf16 only if exact; Q6_K / IQ types → new descriptors. Norm weights: kernels compute (1 + w); pass w' − 1.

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
