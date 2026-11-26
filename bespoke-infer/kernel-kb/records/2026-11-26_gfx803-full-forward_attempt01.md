---
task: SenseNova-Loop-9B v3 full single-token forward on gfx803 — Q8_0 embedding row, 56 executions (14 full-attention with q8_0 KV, 42 GDN with recurrent state), two mHC streams with kind 1/2/4, 4096-wide final RMSNorm, 248320x4096 Q4_K LM head, f32 logits
platform: gfx803
stage: draft
state: memory-bound (8.12 GB of weights per token plus depth-dependent KV; ~42 ms roofline at 195 GB/s, measured ~122 ms/token including dispatch and readback on correctness bring-up)
action: extended the audited per-sublayer kernels to a 56-execution chain with per-execution KV/GDN slots, block-wise online softmax for arbitrary prompt length, wrapped per-token scratch rows, and a kind-2 mHC leave kernel; added head + forward CLI
compiled: yes
correct: yes
tolerance: chain l_out / result_norm rel_l2 <= 1e-2 with explicit non-finite rejection; gate heldout position-weighted mean KL(ref||ours) <= 0.01 and top-1 >= 97 %
latency_ms: 122 (median ms/token on 238-581-token held-out/tune cases, AUX1 card A; long prompt in engine/kl-gate.md)
speedup_vs_baseline: unknown (no tuning in W6.2; correctness first)
verifier: `layer-check --device 06:00.0 --model ~/sensenova/models/SenseNova-Loop-9B-8GB-v3.gguf --refs ~/sensenova/refs/layers --layers 0-55 --part chain` on AUX1 card A; `forward ... --tokens ~/sensenova/refs/ref/<id>.tokens --out ~/sensenova/ours/<id>.f32 --keep-last <positions_written>` scored by `tools/cmp_logits.py`
verdict: adopted
---

## Evidence
CHERRY `cargo build --release -p aux-sensenova-vulkan`, clean, no warnings; binary sha256
`7bc03b0fb4bee81c18096769d673ee0f0e739de6038ede4a4aa63e81fde49e56` identical on CHERRY and AUX1.
`layer-check --part chain --layers 0-55` PASS: 56 layers x 24 positions x 281 compared tensors; worst `l_out`
relative L2 3.05e-3 (`l_out-55`), `result_norm` 3.06e-3, `result_output` KL mean 3e-6, top-1 100 %, no non-finite
rows. The 32-case logits gate (`engine/kl-gate.md`) passes: tune weighted KL 4.3e-5 / top-1 99.91 %, heldout
weighted KL 2.7e-5 / top-1 99.92 %; worst case `t_summary_01` KL mean 2.54e-4. Median ms/token 122-124 for
prompts up to 2286 tokens, 166.6 for `h_long_01` (7584 tokens). Determinism repeats on two held-out cases were
bit-identical. No GPU hang.

## Why it worked or failed
The kernel was not the hard part; the graph semantics were. Four defects are recorded in `deadends.md`:
a shared KV base address made all 14 full-attention executions overwrite each other's rows; the original
`score[64]` decode kernel only attended to the first 64 keys; a first rewrite reduced the V accumulator across
the workgroup, giving every 4-wide output chunk the same vector; and executions 27/51 are kind 2 in the GGUF's
`mhc.layer_kinds`, so their `l_out` is `0.5*(a+b)`, not stream a. Each produced a distinct dump signature
(divergence at exec 27 pos 0, rel_l2 ~1 in `attn_pregate`, rel_l2 0.19 in `l_out-27`).

Attention now scores 64 keys per block (one key per lane, f32 QK dot over dequantized q8_0 K), stores the scores
in a workgroup-shared array, and folds each block into a running softmax with `exp(m_old-m_new)` rescaling of the
numerator and denominator. Every lane keeps its own 4 output dims and reduces only the softmax denominator;
that is the shape the original 24-token kernel validated. Scratch rows are indexed by `pos % 24` (buffers hold
24 token rows) while rope position and the KV cache row keep the true `pos`.

## When to apply
Correctness path for all 56 executions of this pinned model at batch 1, including prompts longer than the 24-token
dump. One command buffer per token: the reset is its own single submission before the token loop. The head reuses
the audited `ffn_norm` shader (one workgroup per row) with `output_norm.weight`, and `MatVec` over `output.weight`.

## When not to apply
No prefill, batching, MTP/spec-decode, or performance tuning is implied. At ~122 ms/token this path is a
correctness oracle, not a competitive decode implementation; the dispatch count (~1000+ per token) is the next
thing to attack, not the softmax math.
