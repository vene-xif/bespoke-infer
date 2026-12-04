# Expert Prefetching: Routing Path Predictor (RPP)

> **Hy4-Flash results (2026-11-24):** `bespoke-infer/cores/vene-hy4-cuda/research/hy4-expert-prefetching.md` — survey of cross-layer predictors,
> offline studies on Hy4 (learned predictors 0.88 in-domain but 0.39 cross-domain on 12k tokens; frozen next router 0.54;
> confident top-2/4 picks 87-91 % precise), and the served next-layer prefetch (−4.5 %, bounded by the ~37 GB/s RAM bus).

## Goal

Train a lightweight routing path predictor for Sage 35B-A3B that forecasts expert
activations across all MoE layers in a single forward pass, before any MoE layer
executes. Enables early prefetching and coordinated expert cache management.

## Source

ExpertFlow: Efficient Mixture-of-Experts Inference via Predictive Expert Caching
and Token Scheduling. arXiv 2410.17954 (v2, revised Apr 2026).
He et al. Code: github.com/awesome-pro/expertflow (community implementation).
Paper: https://arxiv.org/abs/2410.17954

## Why this matters

Bespoke runs Sage 35B-A3B: MoE with 512 experts, top-10 + shared expert, 48 layers.
Expert cache with CPU tier and Belady-style eviction is already in place. The routing
gap (predicting which experts will be needed before they're needed) limits prefetch
effectiveness. ExpertFlow's RPP addresses this directly.

## Architecture

T5-style encoder-decoder. Encoder embeds the full input sequence. Decoder generates
routing predictions in one pass. L lightweight heads (one per MoE layer), each
producing logits over E experts.

- Input: token embeddings (input tokens, not backbone hidden states)
- Output: binary matrix r ∈ {0,1}^{L×E} — which experts each layer will activate
- Size: 7.21 MB (feed-forward dim 2048, hidden size 32)
- Training: multi-label classification, binary cross-entropy loss

## Training process

### Step 1: Collect routing data

Run Sage 35B-A3B on input sequences. For each sequence, record the routing bitmap:
which experts each MoE layer activated for each token.

- Dataset: 10,000 input sequences (paper used 3 runs per sequence for diverse
  output tokens; for input-only routing, 1 run suffices)
- Each sequence: 256-512 tokens (shorter = faster collection)
- Output per sequence: L×E binary matrix per token (48 layers × 512 experts)
- Store as input-output-path triples

### Step 2: Train the RPP

- Architecture: T5 encoder-decoder, 7.21 MB
- Loss: BCE over L×E binary targets
- Optimizer: standard (AdamW, lr 1e-3)
- Convergence: fast (small model, BCE loss)
- Training time: minutes to hours on a single GPU

### Step 3: Evaluate

- Batch-level accuracy: fraction of correctly predicted (layer, expert) pairs
- Target: >90% in-domain, >80% cross-domain
- Per-layer accuracy decay: early layers matter most for prefetching

## Architecture (full system)

ExpertFlow has three components:

1. **RPP** (Routing Path Predictor) — covered above
2. **TS** (Token Scheduler) — rebatches tokens across batches to group similar routing paths
3. **ECE** (Expert Cache Engine) — predictive expert caching with adaptive slot allocation

### Token Scheduler (TS)

Reorganizes tokens across adjacent batches to group similar routing paths. Problem: in
decode, each small batch activates almost all experts while each expert gets only one
token — terrible utilization. TS merges two batches, computes routing similarity
(Hamming distance on binary routing matrices), re-splits into two groups of similar
tokens. K-means clustering, converges in <10ms on CPU. Result: 3-17% throughput
improvement. Tradeoff: perturbs token order, needs KV cache merge/reindex primitives.

Note: TS is for batching, not single-request decode. Less relevant to Bespoke's
single-user serving model.

### Expert Cache Engine (ECE)

Two parts:

**PLEC (Predictive Locality-aware Expert Caching):** Uses RPP predictions to allocate
cache slots across layers adaptively. Instead of fixed per-layer allocation (LRU/LFU),
slots go where predicted demand is highest. Prefetches predicted experts before
execution. Reuses freed slots at runtime (early-layer experts finish first, their
slots load later-layer experts).

**Real-time correction:** Handles RPP mispredictions during execution.

**Results:** 91.96% cache hit ratio (vs LRU 36-77%). Memory reduction up to 93.72%.
10× throughput on offloading baselines.

**Relevance to Bespoke:** PLEC could replace Belady-style eviction with prediction-driven
allocation. The real-time correction handles the 10% misprediction rate. This is the
most transferable component after the RPP itself.

---

## Requirements

- Sage 35B-A3B must be runnable on VENE (CUDA) to collect routing data
- ~10,000 input sequences (can be shorter, 256 tokens)
- GPU time for data collection: ~3-6 hours at 256 tokens per sequence
- RPP training: minutes to hours on a single GPU
- No backbone changes needed

## Key results from paper

- 90%+ in-domain accuracy, 80-90% cross-domain
- 7.21 MB model size
- Generalizes across datasets (trained on Alpaca, tested on XSUM/WMT16)
- Outperforms temporal-locality and spatial-locality heuristics by 70+ points
- PLEC cache hit ratio: 91.96% (vs LRU 36-77%)

## Caveats

- Tested on small models (Switch, Mixtral-8, Qwen1.5) — not 35B+ with 512 experts
- Single-GPU offloading focus, not integrated serving stacks
- Token scheduler (rebatching) is for batching, not single-request decode
- Cross-domain generalization shows 5-10% accuracy drop
- Data collection requires running the full model

## Status

Research/viability. Not yet started. Data collection is the first step.
KB: docs/kb/expert-prefetching.md
Paper survey: docs/research/2026-11-16-paper-survey.md (entry 3)
