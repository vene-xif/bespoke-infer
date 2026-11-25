# SPEC: aux-sensenova-vulkan engine

> Input artifact (DESIGN §5.4a). The requirements this module starts from. Change only deliberately, and bump the
> version on every change. Every section is required. Write "none" rather than deleting a section.

**Version:** 1 · **Status:** adopted · **Owner review:** pending | 2026-11-25, pending

## Purpose

Run SenseNova-Loop-9B v3 (GGUF, not HQ) on one of AUX1's RX 580 gfx803 cards, replacing `aux-inkling2` there while keeping
the inkling files and unit stopped but intact; v1 targets one slot, 64k context, q8_0 KV and text only, gated by KL against
a reference and by decode/prefill at ≥ 85 % of measured bandwidth/compute rooflines. This version covers only the P0
tensor inventory: a pinned-file GGUF dump that answers whether looped layers are stored twice, how many bytes go on the GPU,
and which quant types are present.

## Scope

- **Bundle(s):** aux / SenseNova-Loop-9B-8GB-v3 GGUF (file pinned by P0/W0.2; sha256 gate pending)
- **Device / API:** RX 580 gfx803 (card A `06:00.0`), Vulkan; current `inventory` command is host-only, no Vulkan API yet
- **Architecture:** SenseNova-Loop: looped layers, GDN blocks, full-attention blocks, dense FFN
- **Shapes:** read from GGUF at runtime; plan expects physical blocks 0..55 with blocks 32..55 revisiting earlier layers
- **Batch buckets:** v1 target 1 slot; not implemented in this phase

## Interface

| Name | Direction | Dtype | Shape | Layout | Owner / lifetime |
|---|---|---|---|---|---|
| `inventory --model <gguf>` | in | GGUF v3 bytes | one file or shard set | mmap via `bespoke-sdk-weights` | caller, read-only for the command |
| `inventory --out <md>` | out | UTF-8 markdown | tensor table + Answers | deterministic sorted sections | written once per invocation |

Preconditions: the GGUF is complete and every tensor span lies inside its file (enforced by the shared reader).
Postconditions: the markdown contains every tensor with name, shape, ggml type, byte count and data offset context; the
byte-accounting line matches the file size. Runs on the host; no GPU queue is involved.

## Correctness

- **Oracle cases:** the pinned v3 GGUF (W0.2) plus synthetic GGUFs with aliased and unique blocks; every tensor must appear exactly once in the table.
- **Tolerances:** exact byte counts and exact data offsets; alias detection requires identical shape, type, size and offset (bit-exact, no tolerance).
- **Determinism:** tensors sorted by name, blocks and metadata sorted by key; repeated runs produce byte-identical markdown.
- **Adversarial checks:** missing tokenizer model / chat template, unknown ggml type (flagged), partial block alias, split shards, trailing padding.

## Performance

- **Targets:** none for the host-only inventory (single sequential mmap pass).
- **Roofline ceiling:** none; P2 will measure bandwidth/compute ceilings for the kernels.
- **Measured how:** none.

## Constraints

- **Memory:** inventory mmaps the model (~6.19 GB host virtual); VRAM budget for the eventual core: weights ≈ 5.11 GB after excluding token embeddings (less if loop tensors are stored twice), q8_0 KV ≈ 2.0 GB at 64k, recurrent state ≈ 0.09 GB, scratch ≈ 0.2–0.4 GB, 512 MiB safety margin.
- **Licence:** Apache-2.0 compatible only. Ported sources: none
- **Dependencies:** `bespoke-sdk-weights` GGUF reader (no second parser); anyhow, clap, serde_json (declared with the sibling core, unused in P0)

## Out of scope

- Oracle logits, kernels, GPU weight loading, KV management, serving, prefill/decode, tuning, harness changes — all P1+.
- Editing `Bespoke-inkling` or `Bespoke` worktrees.

## Version history

| Version | Date | Change | Why |
|---|---|---|---|
| 1 | 2026-11-25 | initial: P0 crate skeleton + tensor inventory | W0.1/W0.3 gate needs a written inventory before weight loading |
