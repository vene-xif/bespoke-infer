# Sparse Attention: Post-Training Gate Design for Sage 35B-A3B

## Goal

Add trained sparse attention to Sage 35B-A3B (the model Bespoke runs on VENE) without
retraining the backbone. Two independent gates, one for prefill and one for decode,
trained via lightweight self-distillation on the frozen model.

## Why not QSA (the model's own indexer)

QSA requires 200B tokens of joint backbone+indexer training during continued
pretraining. The backbone must adapt to the sparse pattern. This is not feasible
for a post-training project. The 35B ablation in the QSA paper (arXiv 2608.30320)
confirms the design works at this scale but uses the same full training recipe.

## Why SeerAttention instead

SeerAttention (arXiv 2410.13276) and SeerAttention-R (arXiv 2506.08889) train
only a small gate module via self-distillation on a frozen backbone. The backbone
never updates. Training cost scales with model size but stays in the ~100 GPU-hour
range, not the thousands.

Key property from the Routing Absorption paper (arXiv 2603.02227): post-hoc
distillation on frozen models converges to near-oracle routing in ~1,000 steps.
Joint training gives only ~2% benefit because the model co-adapts to the mask.
The frozen-backbone approach is the right strategy.

## Architecture: two independent gates

### Prefill gate (SeerAttention style)

Applied during prefill. Pools Q and K along the sequence dimension.

- Input: pre-RoPE Q and K tensors (before rotary embedding)
- Pooling: avg on Q, max+min+avg on K (concatenated, then linear)
- Block size: 64 (aligned with FlashAttention tiling)
- Output: block-level gating scores, [seq/64, seq/64] per head
- Block-level RoPE with reduced theta (theta' = theta/64) for context extrapolation
- Binary mask via TopK or threshold

Gate parameters: two linear layers (W_q, W_k) per head, d_gate=32.
For 35B with GQA: number of gate heads = number of KV heads.

### Decode gate (SeerAttention-R style)

Applied during decode. No Q pooling (single token). K pooling as in prefill.

- Input: pre-RoPE Q (single token) and K (full sequence)
- Q branch: linear layer reduces each GQA query group to one head
- K branch: max+min+avg pooling along sequence (block size 64), then linear
- Block-level RoPE with reduced theta
- K Compression Cache: stores pooled K representation, updated every 64 tokens
- Output: block-level gating scores per KV head
- Binary mask via TopK (token budget) or threshold

Gate parameters: W_q per GQA group (d_gate x g*d), W_k per KV head (d_gate x 3*d).
K Compression Cache overhead: <1% of KV cache size.

### Switching

- Prefill phase: prefill gate active, decode gate inactive
- Decode phase: decode gate active, prefill gate inactive
- Transition: when prefill ends, populate decode gate's K Compression Cache
  from the prefilled K tensors (pool + project, one pass)

## Training

### Prefill gate training

- Frozen backbone: Sage 35B-A3B EXL3 4.0 bpw
- Ground truth: 2D-MaxPooled attention map from backbone's full attention
- Loss: KL divergence between gate scores and ground truth
- Data: RedPajama-style, chunked to 64k, BOS/EOS
- LR: 1e-3, cosine decay
- Steps: 500-1000 (scale from 8B: 500 steps for 8B)
- Batch: 16 sequences of 64k
- Token budget: ~2B tokens (4x the 0.5B used for 8B)
- GPU hours: ~160 on MI300x-class (4x the 40 hours for 8B)
- Custom FlashAttention kernel needed for 2D max-pooled ground truth

### Decode gate training

- Frozen backbone: same checkpoint
- Ground truth: 1D column-max pooled attention map, max-pooled within GQA groups
- Loss: KL divergence
- Data: OpenR1-MATH-220k or similar reasoning data, packed to 32k
- LR: 1e-3, cosine decay
- Steps: 800 (scale from 8B: 800 steps for 8B)
- Batch: 16 sequences of 32k
- Token budget: ~1.6B tokens (4x the 0.4B used for 8B)
- GPU hours: ~50 on MI300x-class (4x the 12.2 hours for 8B)
- Custom FlashAttention kernel needed for 1D column-max ground truth

### Total cost

- ~3.6B tokens, ~210 GPU hours
- Both gates train on the same frozen checkpoint
- Order: train prefill gate first, then decode gate (or parallel if compute allows)

## QFN-specific: IndexCache cross-layer reuse (zero-cost first step)

Flash Next has 12 full-attention layers (the rest are Gated DeltaNet). QSA replaces
those 12 with a trained indexer + sparse attention. IndexCache (arXiv 2603.12201)
shows that top-k selections are 70-100% correlated across adjacent layers, so most
indexer computations are redundant. The training-free greedy search identifies which
indexer layers are critical and which can reuse a neighbor's indices.

**Cost:** 66 forward passes (12×11/2), no weight updates, no training.
**Potential savings:** retain ~3 of 12 indexers, eliminate 9 of 12 O(L²) indexer passes.

### Procedure

1. Run Flash Next on a representative calibration set (long-context prompts, 32k-256k)
2. Greedy search: start all-12-F, flip layers to S one at a time, keep flip that
   minimizes LM loss. Repeat until 3 F layers remain.
3. Measure: LM loss, KL, and speed vs. all-12-F baseline.
4. If loss-neutral, adopt the pattern. If not, try training-aware (multi-layer
   distillation) during the next training run.

### Caveats

- QSA's indexer was trained jointly with the backbone (which adapted to it). Cross-layer
  correlation may differ from DSA's distilled indexer. Need to measure.
- The greedy search needs the model in a runnable state on VENE (CUDA). Use the
  existing engine binary with a calibration script.
- Only applies to the 12 full-attention layers. GDN layers have no indexer.

### Relation to SeerAttention gates

If IndexCache reduces the number of active QSA indexers, the SeerAttention prefill
gate (which replaces the QSA indexer entirely) has fewer targets to learn. The two
optimizations compose: IndexCache reduces indexer count, SeerAttention replaces
the remaining indexers with a cheaper gate.

### Source

IndexCache: arXiv 2603.12201 (2026). Training-free greedy search, no weight updates.
Cross-layer top-k overlap 70-100%. 1.82x prefill speedup, 1.48x decode speedup on 30B DSA.

---

## Future research options (not ready)

### FlashMemory-DeepSeek-V4 style (arXiv 2606.09079)

Backbone-free decoupled training: train the indexer as a dual-encoder retrieval model
independently, never loading the backbone. 1 H20 GPU hour for the indexer.

**Why not now:**
- Frozen keys, shallow interaction, no joint optimization (structural limitations)
- MRCR collapse: 76% → 48% (can't balance precision/recall extremes)
- Context length ceiling: indexer generalizes only 2× training context
- Context-independent leak: Sigmoid leaks background probability across long sequences
- Requires DeepSeek-V4-style CSA+HCA hybrid architecture (not applicable to Flash Next directly)

**What would make it viable:**
- Better label generation (cross-layer majority voting is a start)
- Hybrid training: some layers decoupled, some jointly trained
- Accept the MRCR tradeoff (understanding tasks only, not retrieval tasks)
- Compute budget for joint optimization of keys

**Status:** Not applicable to current hardware or model. Revisit if compute budget allows
and MRCR-type tasks are not required.

---

## Training-free approaches (no gates, no training)

### Quest (arXiv 2406.10774 · Tang et al., MIT HAN Lab)

Page-level KV selection using a provably correct upper bound on attention scores.

**Mechanism:** For each page (16 tokens), store channel-wise min and max of each Key
dimension. For a given Query Q, compute the upper bound attention score per page:
sum over channels of max(Q_i × min_i, Q_i × max_i). This is guaranteed to be ≥ any
token's actual attention score in that page. Select top-K pages by this bound. Run
attention only on selected pages.

**Properties:**
- Query-aware: criticality changes per query (unlike H2O which uses historical attention)
- No training: purely heuristic, works on any model
- Provably correct: won't miss a page that could be critical
- First two layers skipped (low sparsity there)
- Memory reduction: 1/S + K×S/L (page size S, seq len L, selected pages K)

**Results:** 7.03× self-attention speedup at 32K. 2.23× end-to-end with 4-bit weights.
Near-lossless on LongBench, PG19, passkey retrieval. Lossless at 1/6 to 1/10 sparsity.

**Useful for:** Zero-cost sparse attention on any model without training. Complements
the trained SeerAttention gates — Quest for immediate deployment, SeerAttention for
higher sparsity after training.

**Status:** In progress in JunkInfer (JDE `attn_meta/score/topk`, `JI_SPARSE`). Porting
min/max bound as alternative to JunkInfer's mass estimate.

**Source:** arXiv 2406.10774 (Tang et al., 2024). Code: github.com/mit-han-lab/Quest.

---

## What this does NOT solve

- Prefill and decode gates remain separate (unified single gate is unsolved as of mid-2026)
- Decode gate only: prefill gate only covers prefill
- Gate overhead: 1% of layer latency (SeerAttention measured this)
- Only block-level sparsity (64-token blocks), not token-level

## Sources

- SeerAttention: arXiv 2410.13276 (Gao et al., Microsoft, 2024)
- SeerAttention-R: arXiv 2506.08889 (Gao et al., 2025)
- Routing Absorption: arXiv 2603.02227 (2026) — post-hoc distillation on frozen models works; joint training does not
- QSA (for comparison): arXiv 2608.30320 (Qwen Team, 2026) — requires 200B token joint training
- NSA (for unification comparison): arXiv 2502.11089 (DeepSeek, 2025) — unifies via native training only

## Status

Design only. Not implemented. Candidate for post-MVP work.
Training infrastructure (MI300x or equivalent) not yet available.
Gate kernels (prefill + decode block-sparse) need to be written for the target hardware (ROCm/Vulkan or CUDA).
