# Bespoke knowledge base

One entry per technique, with its measured verdict per machine/model (WORKPLAN P.3). The module LOGs stay the record of
truth (dated, with full numbers). This KB is the distilled, technique-first view, for choosing what to try on the next
machine or model. Every new LOG verdict adds or updates an entry here.

Entry format: **mechanism** · **verdict** (machine / model, LOG ids) · **when it pays** · **pitfalls** ·
**pointers** (code, env switch).

Verdict words: ADOPTED (default on) · CONFIG (on in a machine's serving config) · OPT-IN (kept behind a switch,
not default) · REJECTED (measured, not kept; *reopen if* in the LOG) · OPEN (built, not yet gated).

So far every entry was measured on VENE (RTX 3090, PCIe 4.0, 24 GB) with Qwen3.8 Flash Next (EXL3, 3.18 / 3.68 bpw;
`cores/vene-flashnext-cuda`, LOG ids `L-nnn` = `engine/LOG.md`). cherry / aux1 (Vulkan) entries come with Phase C / S.

| Area | File |
|---|---|
| Expert cache, residency, CPU tier, prefetch | [expert-cache.md](expert-cache.md) |
| Speculative decoding (MTP drafting, windows, sampling) | [speculative-decoding.md](speculative-decoding.md) |
| Decode GEMV, EXL3 kernels, rotations, prefill GEMMs | [kernels.md](kernels.md) |
| KV cache, KV streaming, QSA sparse attention | [kv-and-attention.md](kv-and-attention.md) |
| Model-specific layers: GDN, hyper-connections, PLE / n-gram tables | [model-layers.md](model-layers.md) |
| Serving: graphs, host gaps, prompt cache, checkpoints | [serving.md](serving.md) |
| Measurement method (how not to fool yourself) | [methodology.md](methodology.md) |
