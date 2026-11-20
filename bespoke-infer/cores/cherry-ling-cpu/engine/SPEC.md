# SPEC — bespoke-ling-cpu (Ling-3.0-tiny CPU engine, CHERRY)

> Input artifact (DESIGN §5.4a). Plan: `docs/LING-CORE-PLAN.md`.

**Version:** 1 · **Status:** adopted · **Owner review:** pending

## Purpose

Own the Ling-3.0-tiny (`bailingmoe3`, 7.9B total / 1.3B active) weights, KDA + MLA sequence state, and AVX2 decode /
prefill step program on CHERRY (Ryzen 5 5500, 6C/12T, AVX2 + FMA + F16C, no VNNI), in the VENE and Sage cores' shape:
the engine is a library, the binary is thin, and clients reach it through `sdk/serve` and the shell.

## Scope (Milestone 1)

- Single stream, decode + prefill up to 32k context.
- Weights: existing `/mnt/dura/models/Ling-3.0-tiny-i-quality.gguf` (`Q6_K` / `Q5_K` / `IQ4_XS` / `Q8_0` / `F32`).
- Target: parity with TinyInfer's engine (`TIE`) on the same GGUF, then beat it (+10 %), gated on KL against
  TinyInfer's BF16 KLD reference files (`bf16_c4096_3ch.kld`, `bf16_c32768_1ch.kld`).

## Model constants (`bailingmoe3`)

- 24 layers (`0..24`), hidden `1536`, vocab `157,184`, untied output head, RMSNorm `eps = 1e-6`, RoPE `theta = 6e6`.
- 18 **KDA** layers (all except `3, 7, 11, 15, 19, 23`): 16 heads × `128`, short conv `kernel = 4` on `q/k/v`, safe
  gate with lower bound `-5.0`, recurrent state `16 × 128 × 128` fp32 per layer (`18.9 MB` total).
- 6 **MLA** layers (`3, 7, 11, 15, 19, 23`): 16 heads, `q_lora = 256`, `kv_lora = 512`, `rope = 64` (interleaved),
  `qk_nope = 128`, `v_head_dim = 128`, cached latent `[512 + 64] = 576` per token per layer.
- Layer 0: dense SwiGLU FFN (`intermediate = 4608`).
- Layers `1..24`: MoE with `128` routed experts (`moe_inter = 512`), top-8 + `1` shared expert (`512`), grouped sigmoid
  routing (`8` groups, top-`4` groups, `exp_probs_b` selection bias, normalized weights × `2.5`).

## Interface

`Model` owns the loaded `Gguf`, sequence state (`KdaState` + `MlaCache`), and thread pool:

| Method | Meaning |
|---|---|
| `load(gguf_path, Opts)` | Open GGUF, verify `bailingmoe3` metadata and tensor table, allocate state for `ctx` |
| `step(token)` | Consume one token at the current position, return `157,184` logits |
| `prefill(tokens)` | Consume a token slice on the prefill path, return the last row's logits |
| `snapshot()` / `restore(prompt, max_pos)` | Checkpoint and rewind KDA state + MLA cache position |
| `tokens()`, `reset()`, `describe()` | Sequence and model introspection |

The binary `cherry-ling-cpu` exposes `serve`, `gen`, `info` and `kld`.

## Version history

| Version | Date | Change | Why |
|---|---|---|---|
| 1 | 2026-11-20 | initial skeleton | `docs/LING-CORE-PLAN.md` scaffolding |
