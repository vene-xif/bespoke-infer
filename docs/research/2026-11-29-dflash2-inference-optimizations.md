# DFlash / DFlash-2 inference-time optimizations for RX 6900 XT + Inkling-2-Mini — 2026-11-29

**Mode:** web survey only. No GPU was touched; no code, config or existing doc was modified. Paper numbers are
attributed to their sources. Anything labelled **[INFERENCE]** is my arithmetic on our own measured costs, not a
measurement. Losslessness is judged against the rule we already enforce: *the draft may be wrong, the verify may
never be*.

## 0. The cost inversion that decides the ranking

Our measured decode budget (brief + `docs/WORKPLAN.md:206`, `docs/research/2026-11-28-cherry-rdna2-inkling2-survey.md`):

| Term | Measured | Notes |
| --- | --- | --- |
| Verify `n=1` | 13.5 ms | AR-equivalent |
| Verify `n=4` (W=3) | 25–28 ms | ≈3.8 ms/extra row |
| Verify `n=8` (W=7) | 31.9–40 ms | ≈1.75 ms/extra row at the top end |
| DFlash-2 draft pass (8-row block, incl. 200 k LM head) | 1.3–3.5 ms | flat in block size |
| Acceptance, W=7 | τ ≈ 4.8 code/math, 3.9 chat (official card, T=1) | |

So `D/(D+V) ≈ 0.03–0.10`. **Every published draft-side optimization therefore buys at most 3–10 % of a step**, while
**every acceptance loss is charged against a term 12–30× larger**. That single ratio flips two of the internet's
standard recommendations (FR-Spec, big draft trees) and promotes one that the literature treats as plumbing (cost-model
driven W). Scoring rule used below:

```
Δtok/s ≈ (Δτ/τ) · V/(D+V)  −  ΔD/(D+V)      [INFERENCE]
```

## 1. Ranked shortlist

Ranked by expected real-world decode gain **on our box**, losslessness first, then effort.

| # | Change | Lossless? | Expected gain | Effort | Evidence |
| --- | --- | --- | --- | --- | --- |
| 1 | Step-level `W` from a profiled `C(W, batch, ctx)` LUT + per-slot survival from draft logits + **W=0 rung** | 100 % | **+3–10 %** (concentrated in low-α content and at batch ≥ 2); ~1 % if current calibration is already good at batch 1 | Low | vLLM adaptive verification, EVICT, Fergus Finn |
| 2 | Selector `top_k` 16 → 24/32 | 100 % | **+1–4 %** τ at T=1 (raises the proposal-support ceiling; verify rows unchanged) | Low | DFlash-2 blog recall table |
| 3 | Drafter `Q8_0` → `Q4_K_M` / `IQ4_XS` | 100 % (verify untouched) | **+1–1.5 %** (−0.3…−0.5 ms/step), acceptance unchanged within noise | Low | GGUF card, llama.cpp PR #27342 threads |
| 4 | Fold final RMSNorm into the head; batch the 5-layer KV-injection projection into the verify epilogue | 100 % | **+0.5–1 %** (removes a serial prologue from the draft pass) | Med | SGLang/LMSYS "immediate materialization" |
| 5 | Draft LM-head shortlist, 200 058 → 32 k rows (FR-Spec style; DSpark's 32 834-row head) | 100 % output, **−τ** | **−1…−3 % net**, *worse*: −0.7 ms draft vs −3…−8 % τ | Low–Med | FR-Spec; must gate on measured OOV rate |
| 6 | 2–3 extra branch rows at slots 0–1 (small tree) | 100 % | **−2…+5 %**, must be measured; MoE fan-out is the tax | Med | DDTree vs EVICT/MoE-Spec |
| 7 | Long-context drafter adaptation (fine-tune) | 100 % | keeps τ from decaying past ~4 k ctx — protects the *depth* goal, not batch-1 speed | High | DFlash §5.4 |
| 8 | XPress-style causal refiner head (Jacobi, K≈4) | 100 % (with q returned) | +30 % τ on a *plain* diffusion drafter; our selector already gets +0.34/+0.47 | Very high | XPress |

## 2. Item by item

### 2.1 Cost-aware `W` (the only lever with real headroom)

Three independent 2026 sources converge on the same construction, and none of them use a scalar confidence threshold:

- **vLLM `adaptive_verification`** (<https://docs.vllm.ai/en/latest/features/speculative_decoding/adaptive_verification/>).
  Each `(request, position)` slot is scored by its **survival probability** — the running *product* of that request's
  per-position acceptance estimates — and the highest-scoring slots across the whole batch are admitted until a global
  budget is spent. The budget comes from a **startup-profiled per-shape cost model** that "picks the token count that
  maximizes expected accepted tokens per second". Estimates come from a tiny **logistic model on the draft logits,
  recalibrated during serving** against the target's verification results. Supported for DFlash explicitly.
- **vLLM PR #52559, graph-aware adaptive K for DFlash** (<https://github.com/vllm-project/vllm/pull/52559>): K picked
  from graph-compatible sizes `{0,1,3,7,15}`, policy = startup-measured drafter/target costs × EMA of accepted-prefix
  survival × calibrated overhead; **K=0 skips the drafter and trims the batch to ordinary decode**. On H200, conc 32:
  fixed K15 4505 tok/s vs AR 6863 tok/s — fixed K is a *regression* at load; automatic K 4528 tok/s, 100 % exact-match.
- **EVICT** (arXiv [2605.00342](https://arxiv.org/abs/2605.00342), EMNLP-F 2026): maximise
  `U(k) = C_AR · Ê[A(T_k)] / C(k)` where `Ê[A] = Σ_v Π_{u∈path} q(u)` is the sum of *path-products* of draft
  probabilities over the verified prefix, and `C(k)` is an **offline-profiled per-length verify cost table**.
  Result on Qwen3-30B-A3B: 1.21× over EAGLE-3, **−74.7 % verified tokens, −32.5 % activated experts, −26.6 % verify
  latency**. Its ablations are the important part: pure score-coverage truncation (a confidence threshold, i.e. what we
  have) and DDD both lose to the cost-aware selection — "adaptive truncation alone is insufficient; explicitly modelling
  target-side verification cost is crucial". It also shows the dynamic decision must be fused into the graph; in eager
  mode the CPU bookkeeping eats the entire gain.
- **Fergus Finn, adaptive speculation** (<https://fergusfinn.com/blog/adaptive-speculation/>): the objective is
  `throughput_B(γ) = B(E[accepted|γ]+1) / C(B,γ)`, argmax over γ **including 0**, with `C` the real roofline of the
  whole step; α_k ≈ α^k is good enough. Simulated priced-γ matches best-in-hindsight fixed γ; any static γ is mistuned
  once load varies.

Why this is #1 for us: our verify cost curve is *convex* (13.5 → 25–28 → 32–40 ms), so the marginal row is cheap at
high `W` and expensive at low `W`. With a≈0.5 (prose/chat) the per-token cost at W=7 is ~18 ms vs ~12 ms at W=1 **[INFERENCE]**;
with a≈0.84 (code/math) W=7 wins at ~7.6 ms. A single scalar threshold calibrated on average α cannot express that
split. Concretely, the gap versus what we have:

1. `C(W)` must be profiled per **(batch, context length)**, not assumed. At 2–4 concurrent subagents every row costs
   materially more than 1.75 ms, and vLLM's data shows the optimal K falling by 2–3 rungs.
2. Add the **W=0 rung**; it wins only below a≈0.45 at batch 1 **[INFERENCE]** but wins immediately at batch ≥ 2.
3. Replace the scalar cumulative confidence with the **path-product survival** per slot, and calibrate the
   logit→acceptance map online (isotonic or a 2-parameter logistic on the top-1/top-2 margin + entropy). This is
   exactly vLLM's estimator and it is cheap: a few hundred floats of state.

Expected: +3–10 % decode, 100 % lossless, no new kernels. Our current implementation is W∈1..7 with calibrated T=1
cumulative confidence, so items (1)–(3) are policy work.

### 2.2 Selector `top_k` 16 → 24/32 (cheap, lossless, T=1 only)

DFlash-2 keeps the **top 16 candidates per slot** and walks a path through them; at T>0 the walk returns `q` over those
K candidates for the rejection step, so the proposal's support is *exactly* those 16 ids. The blog's own numbers for
its Qwen3.5-4B drafter (<https://inco.ai/blog/dflash2/>) — the mechanism, not the absolute values, is what transfers:

| Slot | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Recall@1 | 85.4 | 80.3 | 79.4 | 78.3 | 77.5 | 75.9 | 72.9 |
| Recall@16 | 99.5 | 97.3 | 94.8 | 92.6 | 90.8 | 89.4 | 87.8 |

Acceptance under sampling cannot exceed `Σ_c min(p,q) ≤ Σ_{c∈K} p` — i.e. **recall@K is a hard ceiling** on each slot,
and at slot 6 it is already 87.8 %. Widening K to 32 moves that ceiling up a couple of points with **zero extra verify
rows**: the extra cost is scoring more lattice edges in `dflash2_select` (in vLLM, the whole selector is 0.061 ms of a
20.7 ms step at bs=1; the vocab top-k dominates it). Caveat: the checkpoint was trained with K=16, so the extra
candidates' q may be under-calibrated — measure Δτ, don't assume. This is the single highest gain-per-hour item at
Inkling's default sampling (T=1.0, top-p 1.0, top-k off — <https://huggingface.co/incoai/Inkling-2-Mini-DFlash2>).

### 2.3 Drafter quantization Q8_0 → Q4_K_M / IQ4_XS

Three independent measurements say drafter quantization is free at the acceptance level and cheaper at the bandwidth
level:

- Official GGUF card (<https://huggingface.co/incoai/Qwen3.8-27B-DFlash2-GGUF>): acceptance BF16 5.28, Q8_0 5.13,
  **Q4_K_M 5.39** — i.e. Q4_K_M is not worse than BF16 inside noise.
- llama.cpp PR #27342 (<https://github.com/ggml-org/llama.cpp/pull/27342>): M5 Pro 19.31 / 18.43 / 18.89 tok/s for
  BF16 / Q8_0 / Q4_K_M; V100 note "Q8_0 was consistently slower than Q4_K_M while costing ~0.9 GiB more VRAM"; a
  Strix Halo Vulkan run has BF16 ~9–10 % behind Q8_0 because weight traffic, not acceptance, dominates.
- SGLang exposes `--speculative-draft-model-quantization` separately from the target precisely because the optimum
  differs (<https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/speculative_decoding.mdx>).

For us: 501.9 MiB Q8_0 includes 104.2 MiB of selector codebooks that are *gathered* (16 rows/slot), so the streamed
body is ~398 MiB → ~230 MiB at Q4_K. That is ~0.33–0.45 ms off every draft pass at 507 GB/s **[INFERENCE]**, roughly
+1–1.5 % end-to-end. The real reason to do it is headroom: at 768 MiB reserve + 21.9 MiB rings + ~93 MiB scratch, a
−170 MiB draft weight cut buys a larger KV pool or a k8v8 bump. Also check the selector codebooks: if the shader
multiplies the *dense* 201 024×256 codebooks instead of gathering K rows, that is another 104 MiB/step (~0.2 ms)
available for free.

### 2.4 Draft-pass prologue: fold the norm, batch the KV injection

SGLang's DFlash integration runs the draft KV projection **ahead of** the rest of the draft forward ("immediate
materialization"), using "a layer-batched linear projection and a fused Triton kernel for the norm+RoPE
post-processing" (<https://www.lmsys.org/blog/2026-06-15-next-generation-speculative-decoding-dflash-v2/>). The same
report credits the V2 overlap scheduler with 11.4 → 15.3 ktok/s (+33 %) at concurrency 32 — irrelevant for us at batch
1, but the *structure* is the point: everything the draft needs from the verify's output rows should be produced in the
verify's epilogue, not as a serial prologue. Concrete items for us:

- Batch the 5 layers' KV projection of the `n` verified rows into one dispatch inside/adjacent to the verify epilogue.
- Fold `norm.weight` / the final RMSNorm scale into the head rows at load (the WORKPLAN already wants this for DSpark).
- The 4 tap planes are already captured for DSpark, so the `fc` (9216→2304) fusion for all `n` rows can move there too.

Each is 0.05–0.2 ms; together they are worth ~0.5–1 % and they shorten the *serial* chain, which is what matters at
batch 1.

### 2.5 Vocabulary truncation / FR-Spec — charge the acceptance, not just the read

The mechanism and the numbers are solid:

- **FR-Spec** (arXiv [2502.14856](https://arxiv.org/abs/2502.14856), ACL 2025;
  <https://github.com/thunlp/FR-Spec>): draft LM head restricted to a frequency-ranked subset, verification untouched →
  output-equivalent. LM head was **49 %** of EAGLE-2 draft time at 128 k vocab (62 % with softmax, vs 33 % for the
  transformer layer). 32 k is the sweet spot: +11.8–12 % over EAGLE-2 at Llama-3-8B, +24.2 % on the 1 B model.
  Acceptance-length cost (their Table 1, SlimPajama / ShareGPT): **64 k −2.3/−3.1 %, 32 k −6.7/−8.2 %,
  16 k −12.6/−14.7 %, 8 k −19.5/−21.3 %**.
- SGLang ships it as `--speculative-token-map` and documents the exact semantics we care about: "its proposal
  distribution is scattered onto the target vocabulary through the `d2t` map, which lowers acceptance but does not
  change the output distribution".
- Trained-reduced-vocab is now mainstream: Speculators' DFlash config carries `draft_vocab_size` (64 k draft vs 128 k
  target) with `t2d`/`d2t`
  (<https://docs.vllm.ai/projects/speculators/en/stable/reference/speculators/models/dflash/>); EAGLE-3 defaults to a
  32 k draft vocab.
- **SpecVocab** (arXiv [2602.13836](https://arxiv.org/abs/2602.13836)) is the better version of the idea: pick the
  subset *per step* instead of statically; +8.1 % throughput over EAGLE-3 and higher acceptance than FR-Spec.

Why it ranks low for us: the payout is `ΔD/(D+V) ≈ 0.7/35 ≈ 2 %`, the charge is `(Δτ/τ)·V/(D+V) ≈ 2–3 %` at 64 k and
6–8 % at 32 k. **Net negative on this box.** It only becomes a win if (a) the measured OOV rate for our workload is
< ~0.5 %, or (b) the target verify gets much cheaper. Note this contradicts the WORKPLAN's parked "DSpark shortlist
head (32 834 rows) ~6× smaller lm_head read" — that one is fine because for DSpark the head *is* most of the drafter
(a whole 1–2 ms GEMV per step), whereas for DFlash-2 the head is ~1/3 of a 3 % slice. Different maths, same idea.

### 2.6 Tree verify from the `top_k=16` selector — measure 2 rows before believing 35 %

The pro-tree evidence:

- **DDTree** (arXiv [2604.12989](https://arxiv.org/abs/2604.12989),
  <https://github.com/liranringel/ddtree>): best-first tree from DFlash's per-position distributions, ancestor-only
  mask, budget B∈{16…1024}, sweet spot 256–512. +35–43 % speedup over vanilla DFlash, including **Qwen3-Coder-30B-A3B
  (MoE): 6.09× → 8.22× on HumanEval**, lossless (figures as reported in the DDTree write-up,
  <https://maloyan.xyz/blog/dflash-ddtree-block-diffusion-speculative-decoding>; H200, batch 1, bf16).
- **PRESTO** (arXiv [2607.22634](https://arxiv.org/abs/2607.22634)): prefix-aligned scoring fixes the
  "tree built from marginals" mismatch; ~1.5× average over the diffusion-drafter baseline.
- **JetSpec** (<https://github.com/hao-ai-lab/JetSpec>, arXiv [2606.18394](https://arxiv.org/abs/2606.18394)): causal
  parallel tree drafting — one forward pass for the whole tree with branch-wise conditioning. Requires a trained head.

The anti-tree evidence, which is the one that applies to us:

- **MoE-Spec** (arXiv [2602.16052](https://arxiv.org/abs/2602.16052)): on a MoE target, verify cost scales with the
  **union** of experts across the tree. OLMoE: a 127-token tree activates 54/64 experts per layer, and EAGLE-3's
  speedup "peaks at tree size 31 then declines as expert loading dominates"; at tree 255, 54 experts buy 1.85× where
  a budgeted 32 experts buy 2.1×. Heavy-tailed routing: the top 32/64 experts carry 93 % of routing weight.
- **EVICT** (same finding, different lever): verify fewer nodes → −32.5 % activated experts → −26.6 % verify latency.
- **SpecMQuant** (arXiv [2505.22179](https://arxiv.org/abs/2505.22179)): on 4-bit weight-quantized targets the memory
  benefit of quantization is *consumed* by tree verification compute; the paper's fix is to collapse trees into
  sequences. Our target is ~3-bit; the same direction, one notch worse.
- **XPress** (arXiv [2608.02438](https://arxiv.org/abs/2608.02438)) on tree drafting generally: "the required sparse,
  irregular tree attention is expensive and complex to serve… its gains fade quickly at large batch sizes".

Our own arithmetic **[INFERENCE]**: chain rows are highly correlated, so their marginal cost is the cheap 1.75 ms/row
end of the curve; divergent branch rows pick new experts and sit at the expensive end. 3 extra rows ≈ +5–9 ms against a
τ gain of maybe +0.4–0.7 (DDTree's +35 % does not scale down linearly — their B is 20–50× the node count we could
afford). Break-even needs
`Δτ > τ·ΔV/V ≈ 4.8·8/32 ≈ 1.2` tokens. Unlikely, but **cheap to falsify**: our verify is already exact for arbitrary
m, so feed 2 rows (slot-0 top-1 and top-2) and log Δms and Δτ for 200 rounds. That experiment is the deliverable, not a
tree implementation. If it fails, the same information is better spent on 2.2 (wider K at fixed rows) and 2.1.

### 2.7 Long-context drafter adaptation (protects the depth goal)

DFlash §5.4 (arXiv [2602.06036v2](https://arxiv.org/html/2602.06036v2), Table 4): a base drafter trained at 4 k loses
acceptance badly with depth (qasper τ 5.50 at 2 k → 4.17 at 8 k; gov_report 3.93 at 4 k → 2.09 at 32 k); a 1.6 k-sample
LongAlign fine-tune (3 epochs) restores *and improves* it (5.62 at 8 k, 3.56 at 32 k). Our drafter is SWA-2048 on all 5
layers, so beyond 2 k it only ever sees a window; a light adaptation is the only known way to stop τ decaying at
depth. Training work, so it is last on speed but first on *depth* — one of the three headline goals.

### 2.8 Causal refinement of the draft (XPress) — research, but note the mechanism

XPress adds a rank-256, strictly-lower-triangular mixer over the block's hidden states + previous-token embeddings,
producing an additive logit bias resolved by **Jacobi** iterations (K≈4–7; each iteration +75 µs on H200). It fixes the
"per-position marginals have no causality" problem: +30 % τ average, up to +56 %; 6.2× vs 4.9× throughput at T=0, and
at T=1 it beats the DSpark Markov head 4.38 vs 4.13 τ on MT-Bench. Our selector is the same class of fix — a learned
correction over the drafter's own candidates (DFlash-2's own +0.34 τ at T=0 / +0.47 at T=1 over vanilla DFlash). The
transferable insight is the **Jacobi re-walk**: the selector already holds all K×K edge scores, so re-walking with the
previous iterate is a few µs and needs no weights. It will not recover XPress's +30 % (that gain comes from new
parameters), but it is a 30-minute experiment on top of 2.2.

## 3. Negative results worth recording (so nobody re-derives them)

| Idea | Verdict | Evidence |
| --- | --- | --- |
| Raise block size 8 → 16 | **No.** The b8-trained model gains nothing at b16 (τ 5.21 → 5.02) while a b16-trained model reaches 6.33; the generalisation is one-way (big-trained → small works, small-trained → big does not). Our checkpoint's conv taps and mask layout are block-8. | DFlash Table 8 |
| Shrink the drafter (3 L instead of 5 L) | **No.** 3 L vs 5 L is 4.69× vs 4.71× on H200 because drafting is ~1/3 of their step. Ours is 3–10 % of the step, so the τ loss dominates. | DFlash Table 5 |
| Partial block drafting (compute fewer than 7 slots to save draft time) | **Nothing to save.** The draft's LM head is a weight-read-bound GEMV over 200 k×2304; rows are ~free. Draft cost is flat in block size by construction. Only the *verify* length is worth shrinking. | DFlash §3.2; [INFERENCE] on 507 GB/s |
| `block_size > 5` does something in llama.cpp | Implementation artifact: their `n_extract=5` (drafter depth) clamps it, throughput identical for 5 and 8. Don't generalise their sweep to us. | llama.cpp #27342 comment |
| W=0 at batch 1 | Not useful: the n=2 verify plus a 3.5 ms draft still beats plain decode for α > 0.45, and α is rarely that low. Keep W=0 for batch ≥ 2 and the compute-bound regime. | [INFERENCE] on 13.5/25/32 ms |
| Big trees (B ≥ 64) | No: MoE expert fan-out turns them into a regression on a 507 GB/s card. | MoE-Spec, EVICT |
| MoE expert budgeting (MoE-Spec truncation/substitution) | Not lossless — it changes the verify's output. Out of bounds for us. | MoE-Spec §3.3 |

## 4. Five measurements to run before any engine work

1. **Profile `C(W, batch, ctx)`** for W=0..7 at batch 1/2/4 and 2 k/32 k context; store a LUT. (Prerequisite for 2.1;
   ~30 min of bench time.)
2. **Per-slot survival calibration**: log draft top-1/top-2 margin + entropy per slot and the observed accept/reject for
   ~5 k rounds; fit the logit→α map. Compare `E[accepted]/C` against today's scalar threshold. (2.1)
3. **Selector K sweep**: τ and wall time at K=16/24/32 at T=1 on GSM8K + HumanEval + MT-Bench. (2.2)
4. **Two-row branch probe**: verify slot-0 top-1 and top-2 as two rows for 200 rounds; log Δms and Δτ. (2.6 go/no-go)
5. **Draft-head OOV rate** on our three workloads (share of emitted tokens outside the top-32 k frequency set); only
   then is 2.5 worth anything.

## 5. Sources

DFlash-2 and drafter: <https://inco.ai/blog/dflash2/> · <https://github.com/z-lab/dflash> ·
<https://huggingface.co/incoai/Inkling-2-Mini-DFlash2> ·
<https://huggingface.co/incoai/Qwen3.8-27B-DFlash2-GGUF> ·
<https://huggingface.co/collections/z-lab/dflash-2>
DFlash paper: <https://arxiv.org/abs/2602.06036> · <https://arxiv.org/html/2602.06036v2> ·
<https://z-lab.ai/projects/dflash/>
Engine integrations: <https://github.com/sgl-project/sglang/pull/35371> ·
<https://github.com/vllm-project/vllm/pull/52816> · <https://github.com/ggml-org/llama.cpp/pull/27342> ·
<https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/speculative_decoding.mdx> ·
<https://www.lmsys.org/blog/2026-06-15-next-generation-speculative-decoding-dflash-v2/>
Adaptive verification: <https://docs.vllm.ai/en/latest/features/speculative_decoding/adaptive_verification/> ·
<https://github.com/vllm-project/vllm/pull/52559> · <https://arxiv.org/abs/2605.00342> ·
<https://fergusfinn.com/blog/adaptive-speculation/>
Vocabulary: <https://arxiv.org/abs/2502.14856> · <https://github.com/thunlp/FR-Spec> ·
<https://docs.vllm.ai/projects/speculators/en/stable/reference/speculators/models/dflash/> ·
<https://arxiv.org/abs/2602.13836>
Trees: <https://arxiv.org/abs/2604.12989> · <https://arxiv.org/abs/2607.22634> ·
<https://arxiv.org/abs/2606.18394> · <https://arxiv.org/abs/2602.16052> · <https://arxiv.org/abs/2505.22179> ·
<https://arxiv.org/abs/2608.02438>
