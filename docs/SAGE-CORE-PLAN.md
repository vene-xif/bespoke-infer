# SAGE CORE — plan for `cores/cherry-sage-vulkan`

Draft, 2026-11-14. Owner: vene. Sage track; the VENE Flash Next agent runs in parallel on the same tree.

## Goal

Serve Sage A1.5 on CHERRY, through the shell, in the VENE core's shape.
Keep the flow. Drop the parts Flash Next needs and Sage cannot use.

## Non-goals (v1)

QSA, KV paging, PLE / n-gram, hyper-connections, sparse indexer, vision tower, tensor-core prefill, GGUF weights.

## Verified state (checked 2026-11-14)

| Fact | Value |
|---|---|
| Weights | `/mnt/off/30-work/2026-11_bespoke-data/models/Sage-A1.5-exl3-4.0bpw`, 19.0 GB, 5 shards |
| Arch | `qwen3_5_moe_text`: 40 layers, 10 attention (interval 4), 30 GDN |
| Attention | 16 heads, 2 KV heads, head_dim 256, partial rotary 0.25 (rot 64) |
| MoE | 256 experts, top-8, moe_inter 512, shared expert 512 |
| MTP | 1 layer, weights present in the checkpoint |
| Vocab | 248,320, untied embeddings |
| Old engine | `crates/vulkan/src/sage.rs`, 1,327 lines: 884 dispatches/token, 21 ms/token, f32 KV, outside the shell |
| CPU reference | `crates/model/src/flashnext.rs` handles `qwen3_5_moe_text`; validated vs JunkInfer, 94/94 greedy, KL 1e-4..7e-4 |
| SDK gaps | `sdk/vk` has f16 gemm and gemv only: no trellis decode, no MoE, no expert residency |
| Machine | CHERRY: 15.98 GiB usable VRAM, 31 GB RAM, idle |

## Flow copied from the VENE core

1. Layout `engine/` (lib, kernels, SPEC.md, LOG.md) plus `src/main.rs` (thin CLI).
2. The engine holds weights, state and the command graph. The CLI only parses arguments.
3. `sdk/serve` `Backend` trait: prefill, step, snapshot, restore, checkpoints, job_report.
4. Config in `configs/*.toml`. Every toggle is an env switch with a measured effect.
5. Expert store: VRAM slots plus host-resident experts read zero-copy.
6. Two gates only: KL against the reference, and greedy fingerprints.

## What changes for Sage

- Per-layer MoE: router, top-8, shared expert. The old engine implements this already.
- Dense attention on 10 layers. No indexer and no sparse selection.
- MTP speculation. The checkpoint holds the head, and the old engine ignores it.
- q8 KV. Sage has 10 attention layers, so KV paging earns nothing.

## Stages

| Stage | Work | Gate |
|---|---|---|
| S0 | Reference set: logits from the CPU forward for 8 cases, plus continuations | Files match the `refs/flash-next` layout |
| S1 | Core skeleton: port `sage.rs` into `cores/cherry-sage-vulkan`, engine plus CLI | KL ≤ 1e-4 vs S0, greedy identical, ms/token within 5 % of 21 ms |
| S2 | Behind the shell: `Backend`, `configs/shell-cherry.toml`, launcher | `tools/serve_matrix.py`, one Pi session |
| S3 | Speculation: MTP draft k ≤ 4, verify T ≤ 8 | Greedy fingerprints spec == plain, acceptance, ms/token |
| S4 | q8 KV at 262k | KL vs the f32 arm, VRAM measured |
| S5 | Prompt cache: GDN state checkpoints, snapshot / restore, `cached_tokens` | Reuse % on a multi-turn Pi run |
| S6 | Vision: patch embed, position embedding, block stack, merger, image preprocessing | Same text for a test image, image token count, latency |

Each stage writes its SPEC and LOG entry before the next one starts.

## Status (2026-11-14)

- S1 scaffolding landed: `cores/cherry-sage-vulkan` (thin CLI) plus the `bespoke-sage-vk` engine crate.
- Release build clean. Greedy smoke test on CHERRY: 21.98 ms/token against the old engine's 21.3 ms, 6,760 experts in VRAM and 3,480 in host memory at a 10 GiB expert budget.
- S0 inputs: the Flash Next and Sage tokenizers are byte-identical (same vocab and added-token hashes). The Flash Next corpus and vocab therefore apply to Sage unchanged.
- Workspace members on CHERRY now list both new crates.

## Memory budget (measured arithmetic)

- Experts: 10,240 × 1.57 MB = 16.1 GB. Non-expert weights: about 2.9 GB.
- KV f32: 1.25 GiB at 32k, 2.5 at 64k, 10.0 at 262k.
- KV q8: 0.31 GiB at 32k, 2.5 at 262k.
- Consequence: q8 KV at 262k costs the VRAM that f32 at 65k costs today. Four times the context for free.
- The old engine holds 8,080 experts in VRAM and 2,160 in GTT, about 3.4 GB of RAM.

## Decisions (pinned by the owner, 2026-11-14)

1. Context 262k with q8 KV. The old engine's f32 KV is retired.
2. Weights stay EXL3 4.0bpw. GGUF is not a candidate here, for quality reasons.
3. The vision tower is in scope. Sage is a conditional-generation model and the owner wants the image path.
4. Full parity with the VENE core's flow.

## Risks

- Two agents share one working copy on CHERRY. Stage only our paths; never `git add bespoke-infer`.
- RAM limits CHERRY, not VRAM. The GTT experts and the page cache must fit in roughly 15 GB.
- 21 ms/token is the bar. The rewrite must not regress it.
