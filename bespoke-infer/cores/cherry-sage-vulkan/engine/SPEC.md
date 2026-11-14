# SPEC — bespoke-sage-vk (Sage A1.5 engine, CHERRY)

## Purpose

Own the Sage A1.5 weights, sequence state and compute graphs for CHERRY, in the VENE core's shape: the engine is a
library, the binary is thin, and clients reach it through `sdk/serve` and the shell.

## Scope

- One sequence per process, one GPU (RX 6900 XT, 16 GiB, ReBAR), Vulkan via `crates/vulkan`.
- Models: `qwen3_5_moe_text` (Sage A1.5 35B-A3B, EXL3 4.0bpw).
- Text only in v1. The vision tower is stage S6 of `docs/SAGE-CORE-PLAN.md`.

## Interface

`Model<'a>` borrows a `Checkpoint` and owns a `SagePipeline`:

| Method | Meaning |
|---|---|
| `load(ck, dir, Opts)` | Build the pipeline: `device`, `expert_gib`, `ctx`, routing `counts`, multi-stage `stages` |
| `step(token)` | Consume one token, return its logits |
| `prefill(tokens)` | Consume a run of tokens on the prefill path, return the last row's logits |
| `snapshot()` / `restore(prompt, max_pos)` | Checkpoint and rewind the recurrent state |
| `tokens()`, `reset()`, `describe()`, `dispatches()` | Sequence and placement introspection |

The binary `cherry-sage-vulkan` exposes `serve`, `gen` and `forward`. `serve` implements `sdk/serve`'s `Backend` trait;
`forward` writes oracle logits in the published layout so `bespoke eval kl` can score the engine.

## Correctness

- Gate: KL against the CPU reference forward (same checkpoint), per case, plus top-1 agreement.
- Gate: the old engine (`bespoke vk-forward`) and this core must agree, since both run the same shaders.
- Every gate records positions, non-finite count and the case list; no gate runs on a subset without saying so.

## Performance

- Bar: the pre-core engine's 21.3 ms/token decode on the same checkpoint and expert budget.
- Report ms/token from `gen`, and VRAM / host expert counts from `describe`.

## KV cache format (v2, stage S4)

Two buffers per attention layer, `[position][kv head][dim]`, 2 kv heads, dim 256, 10 attention layers:

| Tensor | Format | Bytes at 262,144 |
|---|---|---|
| K | f16, packed 2 per uint | 2.68 GB |
| V | int8, packed 4 per uint, one f32 scale per 32 dims | 1.34 GB + 17 MB scales |

Why asymmetric: the attention scores are exponential in K, so K error moves the softmax directly; V error averages
out over the weighted sum. An int8/int8 cache measured KL 0.0130 against the f32 arm (0.0827 on `structured_257`);
this split is the fix, and it still cuts the cache 3× against f32 while fitting 262k in VRAM.

Against f32 at 262k (10.0 GiB) the cache is 4.0 GiB, and against the f32 cache the engine ran before (65,536 tokens,
2.5 GiB) it is 1 GiB at four times the context.

## Constraints

- 15.98 GiB of usable VRAM, 31 GB of RAM shared with the owner's other work.
- No second engine on CHERRY, ever. The launcher refuses to start one.
- Push constants are capped at 128 bytes; the two prep shaders sit at 112 and 120.

## Out of scope

QSA, KV paging, PLE / n-gram tables, hyper-connections, tensor-core prefill.

## Version history

| Version | Date | Change | Why |
|---|---|---|---|
| 1 | 2026-11-14 | initial | S1 scaffolding |
| 2 | 2026-11-14 | KV cache: K f16 / V int8 p32, 262k | stage S4, owner's 262k at q8 quality |
