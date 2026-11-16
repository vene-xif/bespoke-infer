# Expert cache, residency, CPU tier, prefetch

MoE models whose experts don't all fit in VRAM: experts live in pinned RAM and a VRAM cache holds the hot set. On VENE
(Flash Next: 512 experts per layer, 48 layers + the MTP layer, top-10; an expert is ~2.4 MB, L-012) decode speed follows the hit rate, not
the depth (L-012). A miss costs one PCIe copy (~25 GB/s).

## Decayed-LFU cache with admission by score
- **Mechanism:** per (layer, expert) score, multiplied by a decay per cache update; a miss enters if its history score
  beats the weakest resident; at most `admit` per update.
- **Verdict:** ADOPTED (L-013, L-025 clock fix). Policy sweeps (admit 64–512, decay 0.9–0.997) changed little: the
  cache is capacity-limited with a long tail (L-013).
- **Decay 0.98** (was 0.997): ADOPTED (L-058). The decay counts cache updates, not tokens: a verify round of T rows is
  one update, so a per-token-tuned decay keeps a T× longer horizon. Found with `tools/placement_sim.py`, confirmed on
  held-out cases (−3.5 % per round).
- **Pitfall:** the simulator didn't model the drafter's own misses (drafting got slower while it predicted faster).
- **Pointers:** `ExpertCache::update` (engine/src/flashnext.rs); `BESPOKE_DECAY`, `BESPOKE_ADMIT`.

## Cache size: elastic and chunked, lent to prefill and KV
- **Mechanism:** the cache is allocated in chunks; long prefills and KV growth borrow chunks and give them back
  afterwards (L-018, L-041); the prefill pass is fitted to free VRAM (L-035).
- **Verdict:** ADOPTED. Capacity is the main lever (L-012: the fixed prefill margin alone cost ~650 slots).
- **Pitfall:** borrowing plus elastic slots plus a prefill pool once caused an Xid 31 copy-engine MMU fault on a later
  prefill (L-057, fixed). Move staging indices out before releasing a chunk (L-120).

## Staging and admission without copies
- **Staged-only admission** (only experts copied this step enter the cache, device to device): CONFIG on VENE
  (L-092: sampled W1 +3.8 %); first REJECTED with the CPU split (L-060), then kept alone.
- **Admission by relabelling** (the staging slot becomes the resident slot, no D2D copy): ADOPTED (L-117 / L-120,
  W10 M4; with M3 −0.85 ms per round).
- **Verify dedup + learning from every verify row:** ADOPTED (L-021).
- **Finding (L-100):** at ≤ 128k the staged miss copy is already overlapped with compute; the exposed wait is small.

## Cold start vs post-prompt transient
- **Finding (L-124):** after a deep prompt on a warm core the miss surge lasts ~16 rounds (0.1–0.3 s per prompt).
  The first reply after a core load runs ~48 rounds at 2–10× round time (~+4 s).
- **Post-prompt refill from history:** OPT-IN, neutral (L-093, L-123). Not worth a policy.
- **Preload at load from a profile** (Strata: `--expert-profile`): OPEN (WORKPLAN W13 A5b, `BESPOKE_CACHE_PROFILE`).

## Prefetch (predict the next layer's experts)
- **Decode next-layer prefetch:** REJECTED (L-029): precision too low, wasted copies compete with demand misses.
- **Verify-step prefetch** (next layer's router on this layer's MoE input): REJECTED (L-089).
- *Reopen if* prediction precision improves a lot (a learned predictor).

## Drafter (MTP layer) experts
- **Skip non-resident draft experts:** REJECTED (L-043): acceptance 0.75 → 0.43; the drafter's misses matter.
- **Draft-layer score boost:** no gain (L-043, L-058 addendum): its experts displace main-layer ones one for one.
- **Pin the whole MTP layer:** REJECTED three times (L-066, L-086, L-118; +1 ms per round): the drafter's cost isn't its
  misses, and the pinned slots shrink the main cache.
- **Drafter-only top-m experts:** OPEN (WORKPLAN W7, `BESPOKE_MTP_TOPK`).

## CPU expert tier (compute some misses on the CPU, Strata's `--pcie-frac`)
- **Mechanism:** non-resident experts computed on the CPU (AVX2), handed back via mapped memory and stream waits.
- **Verdict on VENE:** NOT VIABLE NOW (L-037, L-046, L-060, L-072, L-090). Handoff is cheap (L-044: ~16 µs), but a
  CPU expert on the EXL3 encoding costs more than a staged GPU copy; at ≤ 1/3 of misses it's worth ≤ ~4 %.
- **When it pays:** a cheap CPU format (≤ ~0.1 ms per expert, Strata's GGUF ~85 µs) and a cache too small to hold the
  hot set. **Pitfall:** L-101 claimed it was mandatory at 512k; wrong: KV paging was the fix (L-102).

## Cache-aware routing (research)

### CECAR (NeurIPS 2026 poster)
- **Mechanism:** ML-based cache policy predicts expected reuse distance per expert. Routes tokens toward
  experts likely to remain cacheable. Prioritizes experts with smaller predicted reuse distances.
  Replaces Belady-style eviction (fundamentally bounded) with learned reuse-distance prediction.
- **Results:** 12.5 tokens/s on Qwen3-30B-A3B with 16 GB VRAM, experts fetched from SSD. 4.5× speedup
  over conventional MoE inference. Exceeds decode speed of baselines that keep entire model in DRAM.
- **For Bespoke:** Directly addresses expert cache eviction on CHERRY (Sage 35B-A3B offloaded to SSD).
  Candidate ledger already lists CECAR for expert cache track. Requires training reuse-distance predictor
  on routing data.
- **Caveats:** Poster (not full paper). Tested on Qwen3-30B-A3B (similar scale to Sage 35B-A3B). ML
  model adds overhead per routing decision.
- **Source:** NeurIPS 2026 poster 152287. No code released.

### Prefetch-Steered Routing (PSR, arXiv 2610.34721)
- **Mechanism:** Routing conditions on a deterministic logical cache. At most n experts predicted by
  the next layer's router are inserted per layer/token. Physical copies affect only latency, not routing
  decisions. Solves the timing-dependence problem: cache-aware routing + async prefetching makes outputs
  depend on transfer timing, so harnesses that don't simulate timing no longer evaluate the deployed model.
- **Results:** OLMoE-1B-7B: 2.2-2.3× faster than exact routing with LRU. Moonlight-16B-A3B: 1.9×.
  Qwen3.6-35B-A3B: keeps advantage on likelihood benchmarks but not speed (copies cheap relative to
  computation). Speculative decoding with block-level expert selection was 2.1-2.9× faster than any
  autoregressive configuration.
- **For Bespoke:** Batch-1 focused (matches our serving model). Tested on Qwen3.6-35B-A3B (same scale
  as Sage 35B-A3B). Deterministic — no training needed. The speculative decoding + block-level expert
  selection finding is relevant to the dflash/dspine future plan.
- **Caveats:** Batch-1 only. Qwen3.6-35B-A3B speed advantage lost (copies cheap relative to compute).
  Speculative decoding comparison used 64 prompts only.
- **Source:** arXiv 2610.34721 (2026). Batch-1 offloading engine with CUDA graphs.

### Cache-Aware Joint Router Adaptation (arXiv 2609.04895)
- **Mechanism:** Model-side post-training of lightweight auxiliary routers (Temporal Router, Spatio Router)
  jointly with the MoE backbone. Native Top-K routing preserved — auxiliary routers only control
  residency. Temporal Router: post-access retention (no proactive transfers). Spatio-Temporal: adds
  pre-access refinement (proactive loads).
- **Results:** Temporal Router improves hit rate and reduces traffic. Full mode: +1.15-18.03 adjusted hit
  rate points, -4.6-53.3% traffic on Qwen3. Joint post-training achieves substantially higher coverage
  than auxiliary-only.
- **For Bespoke:** Model-side approach — requires full-model post-training (expensive). Not worth it
  unless Belady-style eviction + ExpertFlow RPP + CECAR all prove insufficient.
- **Caveats:** "Results establish neither wall-clock speedup nor energy savings" (simulation only).
  Requires full-model post-training. Only tested on Qwen3 and GPT-OSS. Cache capacity sensitivity
  studied only on Qwen3/GSM8K.
- **Source:** arXiv 2609.04895 (2026). Not adopted — cost too high for uncertain benefit.

---

## GGUF bundle (UD-IQ3_XXS, from L-128)
- **CPU expert tier on GGUF:** CONFIG (bundle: `BESPOKE_GQ_CPU=2` on 5 pinned workers `2,4,6,8,10`, Strata's layout).
  The i-quant CPU kernels make it viable where the EXL3 encoding was not (above).
- **Dealt pool split** (Strata's "tasks/phase"): ADOPTED (L-163; `BESPOKE_CPU_TASKS`, default 3 chunks per participant).
  A static split waits for the slowest core; on a shared desktop machine one core runs ~45 % slow. −3.4 % per token.
- **Gathered IQ3_XXS decode** (Strata's Fmt32<118>): ADOPTED (L-163; `BESPOKE_IQ_GATHER=0` off): 4-7 % per expert,
  same bits. In-engine ~98 µs per expert at cap 3 (was ~170).
- **Strata's miss split** (PCIe takes floor(M · pcie_frac), the CPU the rest, uncapped): OPT-IN (L-165;
  `BESPOKE_PCIE_FRAC`). Alone 25-40 % slower: it rests on Strata's cache adaptation and its smaller verify windows.
  CPU cap 3 ≈ cap 2. A cap > 2 currently triggers a CUDA OOM on the next prefill (WORKPLAN A4).
- **Adaptive tier** (Strata's `--adapt-swaps` / `--adapt-min-gain`: background swaps of hot non-resident experts for cold
  residents, copies on their own stream, residency on landing): OPT-IN (L-166; `BESPOKE_ADAPT`). Keeps hits up when the
  CPU serves many misses; neutral alone. **Pitfall:** the copies must wait for the main stream's queued work (it may
  still read the victim's slot) and every slot-moving path must settle in-flight copies first.
- **Admission of staged experts only:** CONFIG (L-092, `BESPOKE_ADMIT_STAGED=1`): H2D admissions on the main stream
  cost ~3.8 %; the adaptive tier is the off-critical-path way to admit CPU-served experts.
