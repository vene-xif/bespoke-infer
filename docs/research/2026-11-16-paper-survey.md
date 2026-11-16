# Bespoke research log — papers considered

## New finds (2026-11-16)

### 0. SeerAttention: Learning Intrinsic Sparse Attention in Your LLMs
arXiv 2410.13276 · Gao et al. (Microsoft) · 2024 (revised 2025)

Abstract: Attention is the cornerstone of modern Large Language Models (LLMs). Yet its quadratic complexity hinders efficiency and scalability, especially for long-context processing. A promising approach is to leverage sparsity in attention. However, existing sparsity-based solutions predominantly rely on predefined patterns or heuristics at the attention head level, struggling to adapt dynamically to different contexts efficiently. We propose SeerAttention, a simple yet effective attention mechanism that directly learns the block-level attention sparsity from the LLM itself. Inspired by the gating mechanism in Mixture of Experts (MoE), SeerAttention augments the conventional attention with a learnable gate that selectively activates important blocks within the attention map. Specifically, the gate first pools the query (Q) and key (K) tensors along the sequence dimension and processes them through learnable linear layers. The resulting matrices are then multiplied together to produce the gating scores, which are used to predict block-level attention sparsity. Combined with our block-sparse FlashAttention kernel, SeerAttention can achieve significant speedup on GPUs. When applied to pre-trained LLMs, SeerAttention only requires training the gate parameters in a lightweight self-distillation manner, allowing rapid convergence. Our evaluation results demonstrate that SeerAttention achieves better model accuracy and lower latency for long-context pre-filling compared to prior methods.

Relevance: The closest match to a bolted-on sparse attention indexer. Trains only the gate parameters via lightweight self-distillation on a pre-trained LLM. No backbone retraining. Rapid convergence. Directly answers whether a custom indexer can be trained without the 200B token joint training that QSA requires.

### 0b. IndexCache: Accelerating Sparse Attention via Cross-Layer Index Reuse
arXiv 2603.12201 · 2026

Abstract: Long-context agentic workflows have emerged as a defining use case for large language models, making attention efficiency critical for both inference speed and serving cost. Sparse attention addresses this challenge effectively, and DeepSeek Sparse Attention (DSA) is a representative production-grade solution: a lightweight lightning indexer selects the top-k most relevant tokens per query, reducing core attention from O(L^2) to O(Lk). However, the indexer itself retains O(L^2) complexity and must run independently at every layer, despite the fact that the resulting top-k selections are highly similar across consecutive layers. We present IndexCache, which exploits this cross-layer redundancy by partitioning layers into a small set of Full layers that run their own indexers and a majority of Shared layers that simply reuse the nearest Full layer's top-k indices. We propose two complementary approaches to determine and optimize this configuration. Training-free IndexCache applies a greedy search algorithm that selects which layers to retain indexers by directly minimizing language modeling loss on a calibration set, requiring no weight updates. Training-aware IndexCache introduces a multi-layer distillation loss that trains each retained indexer against the averaged attention distributions of all layers it serves, enabling even simple interleaved patterns to match full-indexer accuracy. Experimental results on a 30B DSA model show that IndexCache can remove 75% of indexer computations with negligible quality degradation, achieving up to 1.82x prefill speedup and 1.48x decode speedup compared to standard DSA.

Relevance: Training-free greedy search on a calibration set — no weight updates at all. Removes 75% of indexer computation. A candidate for reducing sparse attention overhead on the 35B without training.

### 0c. FlashMemory-DeepSeek-V4: Lightning Index Ultra-Long Context via Lookahead Sparse Attention
arXiv 2606.09079 · Wang et al. · 2026

Abstract: Conventional LLMs keep the full KV cache loaded during decoding, causing a severe GPU memory bottleneck for ultra-long context serving. In this report, we propose Lookahead Sparse Attention (LSA), a novel inference paradigm powered by a Neural Memory Indexer built upon the DeepSeek-V4 architecture. Rather than passively attending to all historical tokens, LSA proactively predicts future context demands and preserves only the query-critical KV chunks in the GPU memory. Crucially, we instantiate this architecture via a backbone-free decoupled training strategy. By formulating the indexer as a standard dual-encoder architecture, we train it independently using standard retrieval training frameworks without ever loading the massive backbone model into GPU memory. We demonstrate that this "less is more" paradigm significantly maximizes serving efficiency while acting as an effective attention denoiser in tasks that rely on long-term global memory. Across primary long-context evaluation suites (e.g., LongBench-v2, LongMemEval, and RULER), FM-DS-V4 compresses the average physical KV cache footprint down to merely 13.5% of the full-context baseline, while consistently preserving or slightly elevating downstream accuracy (+0.6% absolute margin on average). At 1M context, per-decode-token compute drops to 0.30x of the baseline and GPU KV cache shrinks by 90% (3.73 to 0.37 GB), translating into 2.8x aggregate throughput and 2.7x concurrency gains in PD-disaggregated serving on 8xH20 GPUs.

Relevance: The most extreme bolted-on approach — trains the indexer entirely independently, never loading the backbone. Dual-encoder formulation. Achieves 13.5% KV cache footprint. Directly addresses whether a custom indexer can be built without touching the base model.

---

## New finds (2026-11-16)

### 1. Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference
arXiv 2406.10774 · Tang et al. (MIT HAN Lab) · 2024

Abstract: As the demand for long-context LLMs increases, models with context windows of up to 128K or 1M tokens are becoming increasingly prevalent. However, long-context LLM inference is challenging since the inference speed decreases significantly as the sequence length grows. This slowdown is primarily caused by loading a large KV cache during self-attention. Previous works have shown that a small portion of critical tokens will dominate the attention outcomes. However, we observe the criticality of a token highly depends on the query. To this end, we propose Quest, a query-aware KV cache selection algorithm. Quest keeps track of the minimal and maximal Key values in KV cache pages and estimates the criticality of a given page using Query vectors. By only loading the Top-K critical KV cache pages for attention, Quest significantly speeds up self-attention without sacrificing accuracy. We show that Quest can achieve up to 2.23x self-attention speedup, which reduces inference latency by 7.03x while performing well on tasks with long dependencies with negligible accuracy loss.

Relevance: Bespoke already uses QSA on Flash Next. Quest's page-level criticality estimation is a different mechanism — a complement worth testing.

### 1b. On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability
arXiv 2608.30320 · Qwen Team · 2026

Abstract: We describe the architecture and ablations of Qwen3.8-Flash-Next, a sparse mixture-of-experts model with 125B parameters, 6B activated per token, and additional 51B parameters of n-gram embedding tables held off the accelerator. On fourteen pre-training benchmarks the model leads the 397B-A17B predecessor on eight and trails it on the rest by at most 2.6 points, at 1/3 the activated parameters, 1/3 the training tokens, and roughly 1/9 the training FLOPs. Token mixing uses a layer-wise hybrid of Gated DeltaNet (GDN) and global attention, with one full-attention layer in every four; at continued-pretraining time those full-attention layers are replaced by Qwen Sparse Attention (QSA), which scores context at micro-block granularity with a compressed lightweight indexer. The residual stream is widened to four branches and read through an elementwise gate, a design we call the Gated Residual (GR). Capacity is added outside the backbone by a single n-gram embedding layer whose tables are prefetched from host memory. We evaluate every candidate change along three axes: loss together with downstream benchmarks; the cost of the change in training, prefill and decode; and its effect on the optimal hyperparameters and training stability. Loss and downstream accuracy do not always move together: enlarging the n-gram vocabulary lowers loss monotonically while downstream accuracy saturates. The architecture and the Muon optimizer together shift the optimal learning rate and batch size upwards, render batch-size warmup unnecessary, and substantially improve stability under stress tests. Loss, benchmarks, efficiency and stability form one design problem. Solved jointly, they yield a recipe that is simultaneously more efficient, more capable and more stable.

Relevance: This is the paper behind the QSA indexer Bespoke already uses on Flash Next. It describes the trained indexer that scores context at micro-block granularity (4-token blocks, top 512 kept). The architecture is the model Bespoke runs; the paper's ablations include the cost of QSA in prefill and decode, which is the direct reference for what the indexer is supposed to achieve.

### 2. EvolKV: Evolutionary KV Cache Compression for LLM Inference
arXiv 2509.08315 · 2025

Abstract: Existing key-value (KV) cache compression methods typically rely on heuristics, such as uniform cache allocation across layers or static eviction policies, however, they ignore the critical interplays among layer-specific feature patterns and task performance, which can lead to degraded generalization. In this paper, we propose EvolKV, an adaptive framework for layer-wise, task-driven KV cache compression that jointly optimizes the memory efficiency and task performance. By reformulating cache allocation as a multi-objective optimization problem, EvolKV leverages evolutionary search to dynamically configure layer budgets while directly maximizing downstream performance. Extensive experiments on 11 tasks demonstrate that our approach outperforms all baseline methods across a wide range of KV cache budgets on long-context tasks and surpasses heuristic baselines by up to 7 percentage points on GSM8K. Notably, EvolKV achieves superior performance over the full KV cache setting on code completion while utilizing only 1.5% of the original budget, suggesting the untapped potential in learned compression strategies for KV cache budget allocation.

Relevance: Bespoke's D1 track is per-layer KV quantization. EvolKV's evolutionary search could replace the fixed q8-at-256k allocation with a task-driven allocation.

Status: Reviewed 2026-11-16. Not adopted. EvolKV searches over KV cache *budget* (token count per layer), not *precision* (quantization level). The principle (CMA-ES, group-wise, task-driven) transfers to D1's per-layer quantization search, but D1 already plans this kind of search independently. No new information needed.

### 3. ExpertFlow: Efficient Mixture-of-Experts Inference via Predictive Expert Caching and Token Scheduling
arXiv 2410.17954 · He et al. · 2024 (revised 2026)

Abstract: Sparse Mixture-of-Experts (MoE) models can outperform dense large language models at similar computation by activating only a small set of experts per token. However, stacking many expert modules introduces substantial parameter memory, which makes MoE models difficult to deploy in memory-constrained environments such as single-GPU devices. Offloading alleviates this issue by storing inactive experts in CPU memory and loading them on demand, but existing methods remain limited: static caches disregard input-dependent routing, and methods that train separate models to predict expert usage ahead of time are often inaccurate or require significant training cost. We propose ExpertFlow, a lightweight MoE inference system that addresses this routing dependency through three coordinated components: 1) a transformer-based routing path predictor that estimates expert usage across all MoE layers in a single forward pass, 2) a token scheduler that groups tokens with similar predicted routes to improve expert utilization, and 3) a predictive expert cache that loads only the required experts while correcting mispredictions at runtime. Together, these components enable efficient expert loading and execution, reducing GPU memory usage by up to 93.72% and improving inference throughput by up to 10x over strong offloading baselines on a single GPU.

Relevance: Bespoke's MoE has 512 experts with an expert cache and CPU tier. ExpertFlow's routing predictor and token scheduling map directly onto the routing gap and expert residency work.

### 4. Speculative Verification (SV): Exploiting Information Gain to Refine Speculative Decoding
arXiv 2509.24328 · Kim et al. · 2025 (ACL 2026 Findings)

Abstract: LLMs have low GPU efficiency and high latency due to autoregressive decoding. Speculative decoding (SD) mitigates this using a small draft model to speculatively generate multiple tokens, which are then verified in parallel by a target model. However, when speculation accuracy is low, the overhead from rejected tokens can offset the benefits, limiting SD's effectiveness, especially at large batch sizes. To address this, we propose Speculative Verification (SV), an efficient augmentation to SD that dynamically predicts speculation accuracy and adapts the verification length to maximize throughput. SV introduces a companion model – a small auxiliary model similar in size to the draft model – to estimate the alignment between draft and target model distributions. By maximizing the information gain from quantifying this alignment, SV refines verification decisions, reducing wasted computation on rejected tokens and improving decoding efficiency. Moreover, SV requires no modifications to the draft or target models and is compatible with existing SD variants. It improves SD performance by up to 2x, with an average speedup of 1.4x in large-batch settings (batch sizes 32-80).

Relevance: Bespoke runs MTP speculation (not separate draft model). SV's companion model approach could adapt to MTP. Candidate ledger lists SV as CANDIDATE. Key issues: companion model overhead (10% prefill), batch-size dependence (best at 32-80), MTP mismatch, profiling requirement.

### 4b. SpecDec++: Boosting Speculative Decoding via Adaptive Candidate Lengths
arXiv 2405.19715 · Huang et al. · 2024 (COLM 2025)

Abstract: Speculative decoding reduces the inference latency of a target large language model via utilizing a smaller and faster draft model. Its performance depends on a hyperparameter K — the candidate length, i.e., the number of candidate tokens for the target model to verify in each round. However, previous methods often use simple heuristics to choose K, which may result in sub-optimal performance. We study the choice of the candidate length K and formulate it as a Markov Decision Process. We theoretically show that the optimal policy takes the form of a threshold policy, i.e., the current speculation should stop and be verified when the probability of getting a rejection exceeds a threshold value. Motivated by this theory, we propose SpecDec++, an enhanced version of speculative decoding that adaptively determines the candidate length on the fly. We augment the draft model with a trained acceptance prediction head to predict the conditional acceptance probability of the candidate tokens. SpecDec++ will stop the current speculation when the predicted probability that at least one token gets rejected exceeds a threshold.

Relevance: Alternative to SV without companion model overhead. Augments draft model with a tiny prediction head. Theoretically grounded (MDP → threshold policy). 7-11% improvement over baseline SD. Could apply to MTP draft head. Requires training the prediction head (weighted BCE + token mixing).

### 4c. AdaSD: Adaptive Speculative Decoding for Efficient Language Model Inference
arXiv 2512.11280 · 2025

Abstract: Adaptive speculative decoding. Achieves adaptive candidate lengths without a companion model. Different approach to the same problem as SV/SpecDec++.

Relevance: Another alternative for dynamic verification-length adaptation. Needs review to determine if it offers advantages over SV/SpecDec++.

### 4d. Margins, Not Windows: Training-Free Per-Step Lossy Speculative Decoding
arXiv 2609.02897 · 2026

Abstract: Training-free per-step lossy speculative decoding. No training needed for dynamic candidate length selection.

Relevance: Training-free alternative. Could be a zero-cost first step before investing in SpecDec++ training.

---

## Future plan (noted 2026-11-16)

Trial a dflash or dspine speculative draft model for Qwen Flash Next. This would change the speculative decoding landscape: a separate draft model (not MTP) would make SV, SpecDec++, and related approaches directly applicable. Dflash/dspine would provide a dedicated draft model that can be paired with a companion model (SV) or augmented with a prediction head (SpecDec++). This is a future research direction, not on the current plan.

### 5. CECAR: Cache & Expert Co-Aware Routing Accelerates MoE Inference
NeurIPS 2026 poster

Abstract: Despite growing interest in on-device LLM deployment, large-scale Mixture-of-Experts (MoE) models remain impractical on resource-constrained devices, as sparse expert activation still requires all expert weights to be memory-resident. To address this, we identify three key observations for on-device MoE inference: (a) cache hit rates are fundamentally bounded even under Belady's optimal policy; (b) these bounds are insufficient for low-latency on-device inference; and (c) prior cache-aware routing based on binary cache presence can induce routing instability. Based on these insights, we propose CECAR (Cache & Expert Co-Aware Routing), a MoE inference system that jointly considers expert routing and cache management. Unlike prior cache-aware routing methods, CECAR uses an ML-based cache policy to predict the expected reuse distance of each expert and prioritizes routing and execution toward experts with smaller predicted reuse distances. On the Qwen3-30B-A3B model, CECAR achieves 12.5 tokens/s on a consumer-grade GPU with only 16 GB of VRAM, where non-resident experts are fetched from SSD, delivering a 4.5x speedup over conventional MoE inference and exceeding the decode speed of baselines that keep the entire model fully resident in DRAM.

Relevance: Bespoke runs Sage on CHERRY with expert offload — exactly the scenario CECAR targets. The reuse-distance prediction improves on the Belady-style eviction in Bespoke's expert cache.

---

## Already considered and rejected (from JunkInfer candidate-ledger)

Sparse attention (JunkInfer, AUX-1, EXL3 4.0 bpw):
- Gate-weighted ranking JI_SP_NORM=2 (-3% KL for -4% speed as built) — rejected
- Dipole page mass (JI_SP_BG=3) — rejected
- Variance coefficient != 0.5 — rejected
- Global log-mass offset — rejected
- Log-I0 RoPE pairs — rejected (moot after raw basis)
- Budget 24k/32k (no KL gain) — rejected
- Miss substitution (KL 0.002-0.05) — rejected
- Speculative-position substitution (KL 0.05) — rejected
- Monopole tail (Multipole Attention) — rejected 2026-10-23: KL same as variance term
- Two-tier precision tail S4 — dropped 2026-10-24: not on the Pareto front
- Continuum Attention — rejected (different operator, trained from scratch)
- ShadowKV — noted, targets batch throughput / CPU offload
- ParisKV — noted, heavier indexing
- RetroInfer — noted
- SeerAttention / DeepSeek-V3.2 lightning-indexer — post-MVP, not yet tried
- Geodesia-KV — post-MVP
- Activation-Beacon tail summaries — post-MVP

System / quant:
- Sparse decode: gate-weighted ranking, dipole, variance coefficient, global log-mass offset, log-I0 RoPE pairs, budget 24k/32k, miss substitution, speculative-position substitution — all rejected
- Sparse prefill: raw-basis statistics as built (code-gen regression), semi-dense tail, PV-skip (never triggers)
- System: PCIe MaxReadReq 4096, THP always, CPU share of misses, iommu=pt: no gain
- MTP on one card (all quants ~3x slower than no speculation) — rejected
- u24 multiply in trellis decode (not the limiter) — rejected
- Codebook lookup tables (64k entries: too big for LDS, TA-bound through L1) — rejected
- FA2 head-dim split (kernel already avoids the register problem) — rejected
- Low-rank / SVD experts (full rank) — rejected
- Static pruning beyond ~12.5% — rejected
- IQ4_NL transcode of the host expert copy — rejected
- LM head IQ4_NL (KL 0.00033 -> 0.0044) — rejected 2026-10-20
- Dynamic top-k (KL 0.0016/0.0008 -> 0.031/0.0062) — rejected 2026-10-20
- Dense projections in mainline formats (KL 0.012-0.013, 35x) — rejected 2026-10-20
- Clustered LM head (SV-Decode) — not applicable to EXL3 head
- vLLM on gfx803 — rejected (all software axes exhausted)
- HIP backend on AUX-1 — risky
- Quest page selection — IN PROGRESS (JDE `attn_meta/score/topk`, `JI_SPARSE`)
- Tail estimation — OPT-IN, PASSES KL AT 128k
- Adaptive top-p budgets (Twilight) — CANDIDATE
- KVarN KV cache — ACCEPTED (step 5)
- EXL3 weights — CANDIDATE (step 6)

MoE / speculative:
- MTP on one card — rejected (~3x slower than no speculation)
- Grouped verify (JI_X3_GROUP) — tried, not faster (LDS occupancy, 16-30% duplicates)
- Lossless grouped verify — rejected

Not planned by user:
- GPU over/under-clocking
- RDNA2 port (6900 XT on CHERRY) — estimated 1-2 days to run, ~1 week to retune hot kernels
