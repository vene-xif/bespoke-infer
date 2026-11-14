# KV cache, KV streaming, QSA sparse attention

Flash Next has 12 full-attention layers with a QSA indexer: 4-token pooled block keys are scored and the top 512
blocks (2,048 tokens) plus the query's incomplete block are attended (budget 2,048, ratio 4).

## KV precision
- **f16 KV:** ADOPTED (L-015: KL 0.0716 → 0.0743; capacity matters more).
- **q8 KV (Strata's kv_q8: int8 codes + one fp16 scale per 64 values):** ADOPTED / CONFIG at 256k (WORKPLAN Q.2): no
  measurable KL vs fp16 (decode 0.1650 vs 0.1684, prefill 0.1706 vs 0.1651, 9 cases). Host copy = 528 B records per
  cell.
- **f16 indexer block keys:** OPEN (WORKPLAN W13 A7 probe, `BESPOKE_QSA_F16=1`). DSA-style indexers run in FP8
  without measurable loss (research notes).

## KV streaming (page the KV to pinned RAM, keep a VRAM window)
- **Mechanism (Strata's method):** the authoritative K / V and raw keys live in pinned, device-mapped RAM; each
  attention layer keeps a 32k-cell page window in VRAM; QSA's selection says which pages a step needs; block keys stay
  resident for scoring.
- **Verdict:** CONFIG on VENE (L-103 bit-identical; L-104 prefetch, checkpoints, raw keys in RAM; L-105 hardening).
- **Why it matters:** without it, KV at long context ate the expert cache (262k: 8.3 GiB of cache left; 512k: none,
  engine wouldn't start; L-101). The enabler was paging, not CPU expert compute (L-102).
- **Pitfalls:** one async copy may not span two pinned registrations (cut at 32 MiB multiples, `pin_split`); a prefill
  pass's staging copy grows with depth, so fit the pass with it (the W5 64k OOM, L-105).

## Context length and RoPE
- **YaRN ×2 for 512k:** measured, OFF (L-105): costs short-context KL. Context is 256k native since 2026-11-14 (owner).

## QSA selection and scoring
- **Selection v2:** ADOPTED (L-022: QSA 1.46 → 0.29 ms per token).
- **Selection semantics:** complete blocks scored, top budget/ratio, tail as raw tokens, like exllamav3, the reference
  engine (L-125). Strata / ggml select 2,051 cells (≤ 3 cells' difference).
- **Prefill block scores on tensor cores:** ADOPTED (L-075: 32k prefill −5 %, KL neutral).
- **Decode / verify scores in one pass over the block keys, fixed grid:** OPEN (WORKPLAN W13 A3, `BESPOKE_QSA_G=1`):
  per-row kernels re-read all keys T times and their grids are sized by `kv_cap`, not live depth.
- **QSA select at 128k–256k:** to be measured (W13 A4); radix / AIR top-k if costly.

## Attention kernels
- **Decode GQA-shared attention:** ADOPTED (L-010). **v2** (32-key chunks, one butterfly): OPT-IN, KL slightly worse
  (L-073). **v3** (Strata's chunk kernel): OPT-IN, neutral (L-091).
- **Verify attention batched over draft rows:** ADOPTED (L-083).
- **Prefill attention on query tiles:** ADOPTED (L-052: 852 → 394 ms per 8k). **Over the compacted union of the
  selected keys:** ADOPTED (L-097; attention was 31.6 % of kernel time at 64k).

## Correctness at depth
- **Finding (L-119, L-121):** NLL by position flat to falling up to 61k (deep64k); prefill and decode paths agree
  (NLL 1.79 vs 1.81 at the same positions). Public KL references stop at 4,097 tokens.
