# Bespoke knowledge base

One entry per technique, with its measured verdict per machine/model (WORKPLAN P.3). The module LOGs stay the record of
truth (dated, with full numbers). This KB is the distilled, technique-first view, for choosing what to try on the next
machine or model. Every new LOG verdict adds or updates an entry here.

Entry format: **mechanism** · **verdict** (machine / model, LOG ids) · **when it pays** · **pitfalls** ·
**pointers** (code, env switch).

Verdict words: ADOPTED (default on) · CONFIG (on in a machine's serving config) · OPT-IN (kept behind a switch,
not default) · REJECTED (measured, not kept; *reopen if* in the LOG) · OPEN (built, not yet gated).

Unless a file says otherwise, entries were measured on VENE (RTX 3090, PCIe 4.0, 24 GB) with Qwen3.8 Flash Next
(`cores/vene-flashnext-cuda`, LOG ids `L-nnn` = its `engine/LOG.md`): EXL3 3.18 / 3.68 bpw up to ~L-127, the unsloth
UD-IQ3_XXS GGUF from L-128 on (the bundle since 2026-11-14; sections marked "GGUF"). cherry / aux1 (Vulkan,
Sage A1.5) are in vulkan-amd.md.

| Area | File |
|---|---|
| Expert cache, residency, CPU tier, prefetch | [expert-cache.md](expert-cache.md) |
| Expert prefetching (RPP) | [expert-prefetching.md](expert-prefetching.md) |
| Speculative decoding (MTP drafting, windows, sampling) | [speculative-decoding.md](speculative-decoding.md) |
| Decode GEMV, EXL3 kernels, rotations, prefill GEMMs | [kernels.md](kernels.md) |
| KV cache, KV streaming, QSA sparse attention | [kv-and-attention.md](kv-and-attention.md) |
| Sparse attention gates (post-training) | [sparse-attention-gates.md](sparse-attention-gates.md) |
| Model-specific layers: GDN, hyper-connections, PLE / n-gram tables | [model-layers.md](model-layers.md) |
| Serving: graphs, host gaps, prompt cache, checkpoints | [serving.md](serving.md) |
| Quantization: EXL3 quant choice, CPU-tier encoding | [quantization.md](quantization.md) |
| Vulkan engine on AMD (cherry, aux1) | [vulkan-amd.md](vulkan-amd.md) |
| Measurement method (how not to fool yourself) | [methodology.md](methodology.md) |
| Finding a speed gap against a reference engine (parity hunting) | [parity-hunting.md](parity-hunting.md) |
