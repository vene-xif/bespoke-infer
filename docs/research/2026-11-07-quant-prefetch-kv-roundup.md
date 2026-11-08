# Research roundup: own quants, expert prefetch, KV quant (2026-11-07)

Brainstorm material, not a plan. Four Haiku scouts searched the literature; the findings below are
their summaries plus my synthesis. **Paper numbers are unverified leads**: I caught several errors
in the scout reports (listed at the end), so check the primary source before relying on a figure.

Context: Bespoke on VENE (RTX 3090 24 GB, PCIe 4.0, AVX2 CPU, large host RAM), Flash Next
(48 layers: 36 GDN + 12 attention, 512 experts top-10 + shared, MTP). ~32% of experts fit in VRAM;
decode is miss-bound (~85–87% hits). Quality first, speed second. Pruning, expert merging, expert
skipping and expert compression are **out** (owner's prior tests: too lossy).

## 1. Expert prefetching and caching

- **Same-layer pre-attention prediction** (arXiv 2511.10676, Nov 2025). Two small linear maps from
  a layer's pre-attention hidden state to its expert ranking. Reported top-k accuracy 93–98%
  (DeepSeek-V2-Lite 93%, Qwen3-30B 95%). Lead time is a whole mixer, and our GDN mixers are long.
  Needs a tiny fitted model per layer; cheap to fit on VENE.
- **Draft-informed prefetch for verify**: SP-MoE (2510.10302), MoE-SpeQ (2511.14102,
  "Expert Lookahead Buffer", >96% hits vs 29–77% LRU), SpecMD (2602.03921), SpecPrefetch
  (2607.24787). Drafts reveal the verify batch's experts ahead of time. Key for k=4, because verify
  is where misses multiply.
- **Cross-layer gate similarity**: Fate (2502.12224). Adjacent gate inputs have >83% cosine
  similarity. Reported 99% hits, but on edge-scale models.
- **Token-ID routing correlation**: MoE-Beyond (2508.17137), ST-MoE (2606.15453). Routing
  correlates with token identity, which can drive a cheap table that helps prefill planning.
- **Cache policy**: router-score-aware eviction and Belady approximations using the predictor's
  lookahead. A cheap upgrade on top of our decayed LFU.
- **CPU/GPU hybrid**: HybriMoE (2504.05897), KTransformers (AMX; not applicable), Apto
  (2611.01859), DALI (2602.03495). Scout's generic verdict: "CPU not worth it". That doesn't account
  for a table-lookup CPU format (see 2), so it's still open.
- Methodology: "Reproducible Evaluation of MoE Expert Caching" (2608.07911), on replay semantics
  and workload contamination. Worth reading before we benchmark cache policies.

## 2. Own quantization: formats and tiers

- **Three tiers**: GPU-resident (quality per bit), PCIe-streamed (fewest bits that pass KL,
  decoded on GPU), CPU-computed (cheapest format to decode on AVX2). Allocation uses both
  sensitivity and routing frequency, and the objective includes residency (KL vs decode speed
  under 24 GB), not just file size.
- **Dynamic tiers**: DynaExq (2511.15015) and HOBBIT (2411.01433). Experts keep high- and
  low-precision versions; router hotness promotes or demotes them at runtime.
  *Catch*: output then depends on cache state (reproducibility, quality floor). Any low-precision
  path must pass KL on its own under worst-case residency.
- **Nested / residual encodings**: an expert stored as a base plus residual stage(s). The streamed
  tier fetches the base; the resident tier adds the residual when the expert is hot. One copy on
  disk; changing tier is just choosing which layers to fetch. Matryoshka Quantization (2502.06786)
  needs training (out). Post-training residual stages are possible, at some quality cost versus a
  direct encoding at the same bits. Measure it.
- **CPU-tier formats**: table-lookup GEMV (T-MAC, T-MAN 2511.11248, Vec-LUT 2512.06443,
  BitNet.cpp TL kernels). Fast 2–4-bit matvec on AVX2. My earlier "CPU 5× slower than PCIe" came
  from the trellis (EXL3) format. **Deciding number**: CPU ms per expert in a table-lookup format vs
  PCIe ms per expert. A small prototype answers it.
- **GPU quality-per-bit formats**: QTIP (2406.11235), EXL3 (QTIP-derived; what we use now),
  QuIP#, AQLM (too slow to quantize), VPTQ (2409.17066), HIGGS (data-free).
- **Allocation**: HIGGS "linearity theorem" (NAACL 2025): end-to-end KL is roughly the sum of
  per-layer error terms. If it holds for us, allocation becomes a knapsack over cached per-tensor
  measurements with no full-KL ablations; validate with a few real KL runs. Related: MoPEQ
  (2509.02512, Hessian-trace allocation), Colla-Q (2609.18131), KVTuner-style knapsack.
- **Sparse calibration for cold experts**: MoEQuant (2505.03804, expert-balanced self-sampling),
  EAQuant (2506.13329), EAC-MoE (ACL 2025). Pooling a layer's statistics for cold experts also
  limits storage (full per-expert Hessians for 48×512 experts could be hundreds of GB).
- **Routing drift under quantization**: "Value-and-Structure Alignment" (2606.05688). Keep the
  router and gates precise enough that routing doesn't shift.

## 3. Requantization cost and the pipeline

- **Once**: calibration text (tuning half and judging half, disjoint), per-tensor / per-layer
  statistics (Hessians or imatrix-like), routing traces, and optionally candidate encodings at
  several bit widths. Roughly a GPU-day (estimate).
- **Per profile change**: re-run the allocator (minutes), re-encode only experts whose tier or bits
  changed, KL check on held-out text. Hours (estimate).
- The BF16 source must stay on disk (new formats, recalibration).
- Evaluation: KL on held-out text plus top-1 agreement; multiple domains; log the eval-set hash.
  Add draft acceptance to the oracle (see 4).

## 4. KV cache (future; fp16 stays for now for the Strata apples-to-apples comparison)

- **KVarN** is published (arXiv 2606.03458): Hadamard rotation plus dual-axis variance
  normalization, calibration-free, 2–4 bits. JunkInfer's KVarN-6: 6-bit affine, KL 0.00136 at
  130k, 23.5% fewer bytes than q8_0, +4.2% decode at 200k on TP2.
- **RadianceMemory AutoQuant** was already run on Flash Next: per-layer layout search (i8h, fp8,
  k6_v4, k5_v4, k4h_v4, …, plus free transforms: Hadamard, V-mean centring, V predicted from K),
  with a knapsack against a BF16-cache reference. Results: near-lossless 9.56 KiB/token at KL
  0.0065; fp8-equivalent −22%; compact −44% (ΔNLL +0.0008). Noise floor from prefill chunk-size
  variation: KL 0.0243.
  **Caution**: the MTP drafter is V-bit sensitive (2-bit V cut acceptance from 0.63 to 0.41).
- **Combinable**: yes. KVarN becomes one candidate layout in the per-layer search.
- Literature: KVTuner (2502.04420, layer-wise mixed K/V precision), TurboQuant / PolarQuant,
  KVLinC (2510.05373), OTT (2505.10938), KIVI, SKVQ, GEAR, ZipCache, IntactKV.
- The GDN recurrent state is a separate problem; no good GDN-specific source found yet.

## 5. N-gram table

- bf16 is **not** what slows Bespoke. Strata reads the same-format table from the same drive at
  full speed; our per-row FUSE fetch pattern is the problem (fix the read path).
- No literature on quantizing n-gram tables; row-wise int8 is standard for embedding tables.
  Low priority.

## Candidate combination (for discussion)

1. Pre-attention prediction plus draft-informed prefetch, to cut misses.
2. Base-plus-residual expert encodings, so tiers are fetch choices rather than separate quants.
3. A table-lookup CPU format for the cold tier, if the prototype beats PCIe per expert.
4. A linearity-style allocator over cached stats, with residency in the objective.

## Known errors in the scout reports

- "EXL3 needs no calibration": wrong; EXL3 uses Hessian statistics.
- "Quamba2 quantizes Gated DeltaNet state": Quamba2 targets Mamba-style SSMs, not GDN.
- Fate's 99% hit rate is on small, edge-scale models; don't extrapolate.
- Some speedup and expected-gain figures are internally inconsistent (e.g. "+2–5% hit rate" next
  to "+0.5–1% tok/s").
- Several dates and venues look wrong; verify before citing.

## 6. CPU expert tier: kernels and handoff (scouts, 2026-11-08)

VENE: i5-12400F (6P/12T, AVX2 + AVX-VNNI, no AVX-512), 128 GB DDR4-3200 dual channel
(51.2 GB/s theoretical, ~40–45 practical). One expert = 3 × 2560×640 ≈ 4.9M weights ≈ 2.5 MB at
4 bits, so the bandwidth floor is ~55–65 µs per expert on all cores; scout estimate 60–80 µs (≈70%
of peak).

Kernels:
- Design: 4–5-bit non-uniform codes (IQ4_NL-like), `_mm256_shuffle_epi8` 16-entry lookup to int8,
  activations quantized to int8 (Q8_K-style), `_mm256_dpbusd_avx_epi32` (VNNI) dot products;
  row-interleaved repacked layout (ik_llama.cpp `_R4`/`_R8`) so one activation load serves 4–8
  rows; Hadamard rotation on the input for quality (the GPU kernel for the same format does the same).
- Lookup-table methods (T-MAC, T-MAN, BitNet TL) only pay at ≤3 bits; not for this tier.
- Bandwidth: custom spin thread pool pinned to cores, disjoint outputs per thread (no false
  sharing), software prefetch, huge pages for the weight image. Small batches (verify T=3–5) read
  the weights once for all rows, so the CPU looks best exactly there.
- References: ik_llama.cpp discussion #164; KTransformers AVX2 backend; T-MAC (2407.00088).

Handoff (GPU → CPU → GPU mid-layer, ~48× per token):
- Avoid `cudaLaunchHostFunc` (~50 µs) and `cudaStreamSynchronize`.
- GPU writes the activations into pinned mapped host memory, `__threadfence_system()`, then a flag.
  A pinned CPU worker busy-polls (no sleep: C-state wake-up can be 100 µs+), computes, writes the
  results and a done flag in host memory; the stream waits on it with `cuStreamWaitValue32`
  (capturable in graphs via batch mem-op nodes; needs the device attribute for host-pointer
  mem-ops).
- Thread pinning with `pthread_setaffinity_np` (userspace, no system config).
- KTransformers "expert deferral": a CPU expert's output is added one layer late, to hide CPU time.
  This changes the maths (an approximation): out for the main model under quality first unless
  measured negligible; fine to try in the drafter.
- Scout errors: its per-token throughput maths ("16 µs/token", "330 t/s") is wrong; ignore.
  Handoff latency figures (1–5 µs per flag) are unverified; measure on VENE.

## 7. Cheap quantization, cheaper pipelines, EXL3 tooling, CPU formats (scouts, 2026-11-08)

Cheap and good (no long searches, no training):
- **any4 / any3** (Meta, arXiv 2507.04610, ICML 2025): a learned 16-entry (or 8-entry) codebook
  per row (k-means), with tiny calibration. Beats int4/fp4/nf4 at 4 bits. **Important for the CPU
  tier**: a per-row 16-entry table still decodes with one `pshufb`, since the row's table is just a
  different register; with row-interleaving it's 4–8 tables. (The CPU-format scout claimed it has
  no pshufb path; that's wrong.)
- **SINQ** (Sinkhorn-normalized, data-free, second-axis scales): seconds per model, large gains
  over plain RTN at ≤4 bits; stacks on other quantizers.
- **HIGGS** (Hadamard + MSE-optimal grids, data-free; linearity theorem for allocation), **HQQ**
  (data-free, minutes), **LeanQuant** (loss-aware grids; ~4 h for 123B on one L40S), **CafeQ**
  (calibration-free learned transforms), **KurTail** (single-GPU rotation; cheaper than SpinQuant).
- Out on cost: AQLM, PV-tuning, QAT, SpinQuant at full scale.

Cheaper pipeline:
- Statistics once: diagonal (imatrix-like) or diagonal-plus-low-rank Hessians; per layer, with tail
  experts' statistics pooled. Full per-expert Hessians are unnecessary and too big.
- Calibration: imatrix-style statistics plateau around 50k–200k tokens; use expert-balanced
  sampling (MoEQuant EBSS) and pool cold experts.
- Proxies: Hessian- or Fisher-weighted per-layer error summed (HIGGS linearity); validate
  finalists only. Allocation as a multiple-choice knapsack (ILP solves in seconds); greedy for
  exploration.
- Stream the BF16 checkpoint layer by layer from NVMe; never hold the full model.

EXL3 / exllamav3:
- `convert.py` options: `-b` average bits, `-hb` head bits, `-eb` embed bits, MTP bits, `-rcp`
  per-tensor YAML **recipes** (wildcards; every tensor covered), `-r` resume, checkpoints, custom
  calibration data (`-cd`, default 250×2048 rows), `-mae` MoE affinity option, output-scale modes.
  Recipes give the kit per-tensor/per-expert bit control through exllamav3.
- Cost: 70B in 2–3 h on a 4090; ~121B MoE on a 3090 plausibly 4–8 h (unverified). MoE models
  supported (Qwen3-235B, GLM, DeepSeek). No documented reuse of Hessians between runs.
- Quality: EXL3 4.0 bpw KLD ~0.025 vs Q4_K_M 0.040 (larger file); EXL3 5.0 ≈ Q6_K.
- "SC" (self-calibrated): scouts couldn't verify what it is or costs. Owner: much more expensive;
  treat the existing quant as not reproducible on VENE.
- Ampere decode is noted upstream as less tuned.

CPU-tier formats:
- ik_llama.cpp IQ4_K / IQ5_K (non-linear grids per 16-weight block, super-blocks of 256, `_R4`
  interleaved variants) clearly beat block-uniform Q4_K/Q5_K at equal bits and decode via `pshufb`.
- Candidates for our CPU tier: IQ4_K/IQ5_K-style, or **any4-style per-row codebooks** (same decode
  cost, learned table), with SINQ-style dual scales and optional Hadamard. Quantize with
  importance-weighted rounding plus light scale search (minutes); GPTQ-style error feedback
  optional.
- Scout errors: "EXL3 @ 1.6 bpw", "stock llama.cpp has no CUDA K-quant kernels" and the IQ4_K
  layout details are wrong; ignore those numbers.

BF16 checkpoint: download of `Qwen/Qwen3.8-Flash-Next` started 2026-11-08 to
`/mnt/barbara/bespoke/models/Qwen3.8-Flash-Next-bf16` (144 files).
