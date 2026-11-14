# STATUS

> Live state of Bespoke development (DESIGN §9a). Updated and pushed at every meaningful step. History lives in git
> and in module LOG.md files; this file shows only the current state.

**Updated:** 2026-11-14 evening (Phase Q done; VENE GPU on hold by the owner — book-keeping only)

## Now

- **VENE GPU on hold (owner, 2026-11-14): no GPU runs until the owner says otherwise.** Book-keeping only.
- **Phase Q done (2026-11-14).** Serving config is now 256k context, native RoPE, q8 KV (Strata's kv_q8 format,
  KL ≈ fp16), KV streaming, pk12 n-gram table. Strata's comparison configs match (int8 KV, 262,144, no rope scaling).
  - KL vs BF16, all 21 reference cases (32,359 positions), decode / prefill path: **3.18 0.166 / 0.158**,
    **3.68 0.088 / 0.086**, **5.05 0.052 / 0.051** (top-1 0.900 / 0.920 / 0.943). 3.68 beats 3.18 on every case.
  - Decode 3.68 vs 3.18: greedy speculative 64.2 vs 68.5 t/s (8k), 61.5 vs 68.3 (32k); sampled through the shell
    15.3 vs 13.6 ms/token (8k), 15.8–16.8 vs 14.0–14.2 (32k). 3.68 costs ≈ 11–15 % decode for −47 % KL.
  - N-gram table packed losslessly (pk12, 77 GB vs 102; 1M rows verified, identical outputs, same speed warm).
  - Dense-weight packing (wtype 5): exact but no decode gain (+0.3 ms per round, −250 MB VRAM) → opt-in
    `BESPOKE_HC_PACK=1` (L-115).
- **Decode now (3.18, sampled, through the shell):** ≈ 13.5–13.8 ms/token at 8k, ≈ 14.0–14.5 at 32k; greedy ≈ 40 ms
  per verify round. Strata measured 12.8 ms/token at 8k at the old 512k / fp16 config — to recompare at the new config.
- **Next (planned, needs the GPU):** W0f GDN-rows gate (script ready), W11 G1 (verify without state writes; code half
  done, committed opt-in 9eb12c6), then the engine-review order W10 M1 → M4 → G2 → M3 → X1 → M2 → G3 (≈ −3.5 … −5 ms
  per round expected), then D.4 decode test vs Strata.

- **Decode gap work (Phase D, 2026-11-14, cuda LOG L-106 – L-111).** Same rounds as Strata; each round costs ~36 ms vs
  ~24. Following docs/recipe/KERNEL-TUNING.md: decode GEMVs now chosen per shape (batch_gemv15 expert gate+up,
  batch_gemv16 elsewhere; bit-identical): plain decode +3.5–5 %, speculative ms per round −1 to −3.5 %. Rejected with
  measurements: fused output rotation, HC rows, gemv12/13/14, layout repack, split-K, warp rotations. Next: per-kernel
  nsys breakdown of rotations, then attention / QSA, draft head, GDN.

- **KV streaming works and is on (2026-11-13, cuda LOG L-103 / L-104, WORKPLAN Phase K).** Strata's method, read from
  its source: whole K / V (+ indexer raw keys) in pinned RAM, a 32k-cell page window per attention layer in VRAM,
  CLOCK-managed on the device between the QSA selection and the attention; prefill stages each layer's prefix once per
  pass, prefetched on the copy stream. Bit-identical to the resident engine (token fingerprints, greedy md5s). At the
  owner's 512k context the expert cache is now 15.3 GiB (was: engine could not start). Cost: ~1 % prefill, ≤ 2 %
  decode at the smallest window. VENE config now `--ctx 524288` + BESPOKE_KV_RESIDENT=32768. Open: YaRN past 262k
  (owner decision); parity re-baseline at 512k running.

- **Long-context enabler is KV paging, not CPU compute (2026-11-13, L-102).** Strata pages KV: 32k resident in VRAM
  (`--kv-resident 32768`) + full 512k KV in 40 GiB RAM, streaming the QSA-selected blocks (budget 2048). So its VRAM
  KV is ~0.75 GiB and its expert cache stays large at 512k. Ours has **no KV paging** (verified) — all KV resident,
  grown from the expert cache, so it collapses at 512k (L-101) even though decode attention reads only ~2048 selected
  blocks. The gap is KV paging exploiting QSA sparsity; with it, the expert cache stays big and misses stay cheap
  (L-100 regime), and CPU expert compute is secondary. KV-paging scoping is the next long-context work.
- **Context correction (2026-11-13, L-101): the expert cache collapses at long context.** Our benches ran 65k ctx
  (14.8 GiB expert cache, 91–98 % hit) while the owner runs Strata at 512k fp16 KV. Measured: 65k → 14.8 GiB experts,
  256k → 8.3 GiB, **512k → 0 slots (engine will not start)**. So L-100's "miss path is cheap / decode is
  compute-bound" holds only at ≤~128k; at the owner's real context the expert cache is crushed by KV and **CPU expert
  compute (or off-GPU expert streaming) is mandatory** — Strata's design, and the true decode-at-depth gap. Blocker:
  our EXL3 CPU expert is 652 µs vs Strata's ~85 µs → needs a cheap CPU expert format (Phase-3 quant kit). Re-baseline
  parity at matched context next.

- **Prefill at depth (2026-11-13):** 32k fresh prefill 16.5–18.3 s (Strata 1,647 t/s: we lead), 64k (48,949 new
  tokens) 26.4–26.6 s (~1,845 t/s, 0.95 of Strata; was 0.72 this morning). Union-compacted prefill attention (L-097),
  8-warp ldmatrix EXL3 GEMMs (L-094 – L-096), fused HC up-mix (L-098). Decode (~0.7 of Strata) is the biggest gap
  left; full parity re-run next.

- **Steps 0–8 (2026-11-09/10), summary:** W1 through the shell now: prefill mean 1,442 t/s (was ~1,395 yesterday
  morning), decode 58.6 t/s overall (was ~56; single runs are noisy ±10 %). Strata baseline: prefill ~1,260 in W1,
  1.4–2.0k on warm depth prompts; decode ~89. Adopted: cache decay 0.98 (L-058), CPU-tier empty-layer skip (L-059),
  prefill split-K / gate+up fusion / chained rotations (L-061–L-063, 8k prefill −4–5 %), prefill independent of pass
  length (L-064). Rejected with data: the Strata-style CPU miss path on VENE (L-060: a CPU expert costs 150–700 µs in
  place vs ~107 µs PCIe), MTP-layer boost, many-block CPU handoff, huge pages for exports. Corrected: decode GEMVs are
  not integer-decode bound (ncu). Xid 31 bug fixed 2026-11-10 (L-057). Step 7 done: pinned
  prompt-cache arena (export ~120 → 15–18 ms, import → 19–20 ms) and one prefill pass with mid-pass checkpoints
  (L-065: fresh ~6.5k prompt −0.3 to −0.8 s, cached turn −10 to −40 ms). Open: cold first prefill after load 7.8 s.

- **Strata parity (Phase N, 2026-11-12):** baseline gap table, profiles of both engines, and a gap loop (WORKLOG "N.1"
  – "N.3g", cuda LOG L-066 – L-086). Adopted: checkpoints every 16k prompt tokens (W5 64k −29 % wall time per case),
  n-gram warming between prefill passes, QSA block scores on tensor cores (prefill −5 % at 32k, −8 % at 64k),
  Strata's draft settings k = 4 / cut 0.70 from the first draft (greedy −9 %, sampled W1 +3.5 %), two-phase draft
  picks (−1.2 %), device sampling candidates (+1 %), verify attention batched over rows (−1.5 % at 1k, −2.7 % at 4k,
  identical), **our tensor-core chunked GDN prefill scan** (GDN kernel time −60 %, 32k prefill −5.6 %, KL equal).
  Rejected with method parity checked: pinned draft experts, DMA staging, CPU share on EXL3 (0.55 ms per expert vs
  Strata's 0.085 on IQ), f16 GEMM accumulation, shared-expert-early, verify GDN rows (not bit-identical), GEMM v3,
  64-register GEMM, GDN v3, 24 GiB prompt cache. Last full bench (before L-080..L-085): decode ~0.62–0.78 of Strata,
  fresh-prompt prefill 0.66–0.82, summed prompt time at 16k–60k 1.39–1.51×. In test: int4 draft heads (drafting
  1.1–1.9 ms per call vs Strata's 0.6; the EXL3 head GEMV alone is 0.64 ms). Full parity re-run after that.

- **Step 2 done (2026-11-09): GPU hardware counters (ncu) work on VENE without sudo** (owner approved the reboot).
- **Step 1 done (2026-11-09): expert-placement simulator** (`bespoke-infer/tools/placement_sim.py`). Replays routing
  traces through a replica of the engine's expert cache (hit rates within 0.5 pt of the engine) and a cost model
  (step time error 1–3 % on held-out cases). Its first prediction, a faster cache decay, was confirmed on held-out
  deterministic runs and adopted: −3.5 % time per decode round (cuda LOG L-058). It also says VRAM for experts is the
  biggest decode lever (~+3 t/s per 1,000 slots) and sizes the Strata-style CPU tier for step 3.

- **Bug FIXED 2026-11-10 (L-057):** a GPU memory fault (Xid 31) on a later prefill when elastic expert slots, the
  prefill expert pool and borrowed cache slots meet (engine LOG L-057). Seen only in a multi-case eval so far, not in
  serving, but serving uses the same path. Workaround `BESPOKE_ELASTIC=0`.

- **Step 0 done (2026-11-09):** Flash Next on VENE now runs as core `vene-flashnext-cuda` behind the shell
  (`bespoke-infer/tools/vene-shell.sh start`, http://192.168.1.2:8095, web UI there too). Verified: logits
  byte-identical to the old engine, speculative output identical, API matrix all pass, W1 unchanged (prefill
  1,318–1,444 t/s, decode 54–62 t/s), Pi works, prompt cache works. Working through WORKPLAN steps 1–8 next
  (simulator first).

- **Prefill progress (2026-11-08/09 night):** tiled tensor-core prefill attention (cuda LOG L-052: attention 2.2×
  faster, better KL) and warp-shuffle rotations (L-048): **8k prefill ~1,640 t/s** (was ~1,500 measured the same
  way), 18.5k ~1,400 t/s. Strata: 1,573–2,040 at 8k–60k; target ≥ 1.2× of each. Decode unchanged (~62 t/s at 4k and
  at 18.5k; Strata 80–98). **W1 (owner harness, single run, 2026-11-09): prefill mean ~1,395 t/s (Strata ~1,260 →
  1.11×; was ~1,180), decode ~56 t/s (Strata ~89; varies with draft acceptance).** Also RoPE table (L-056, −1.9 %).

- **For the owner — decode +20 % with the pinned quant looks out of reach (2026-11-08 night, details WORKLOG).**
  A speculative round on a 4k code prompt is ~38.5 ms (≈ 62 t/s): verify 32.4 ms (EXL3 GEMVs ~13.5 ms, other kernels
  ~14, waiting for missed experts ~4.8), two drafts 3.9, host turnaround 1.9. [Corrected 2026-11-09 with ncu: decode GEMVs are NOT at an integer-decode ceiling — large ones ~65 % of DRAM bandwidth, small ones latency-bound; WORKLOG "Step 6".] EXL3 GEMVs are bound by the integer work
  of decoding weights (not bandwidth), and VENE's GPU is power-capped at 280 W (sustained clocks −23 % vs bursts).
  Removing every idle and the obvious waste still leaves ~31 ms (~78 t/s) vs the ≥ 107 t/s W1 needs. The CPU expert
  tier makes VENE slower (RAM bandwidth shared with PCIe staging). Likely needed: a cheaper-to-decode weight format
  and/or lower-bit dense layers (more VRAM for experts) — a quant decision for you; I keep the pinned quant until you
  say otherwise and continue with the measurable wins (verify picks on the GPU, pruned draft vocabulary, prefill rows).
  Evidence from Strata's own log: its speculative round is ~22 ms (1.4 drafts, 2.1 tokens per round), ours ~38 ms
  (2.4 tokens); our plain step is 18.6 ms. Draft-length / confidence sweeps move us only ±3 %.

- **Handoff point (2026-11-08 13:10):** see `docs/HANDOFF.md`. CPU tier: GPTQ with 30 % damping is the first
  near-neutral encoder (KL 0.0799 vs 0.0784 without the tier, layers 0–11). Cherry: KV cache is f32 in the Vulkan engine
  (q8 KV is now an MVP item; 262k doesn't fit until then); generic launcher `tools/bespoke-serve.sh` + `configs/`.
- **CPU expert tier: viable (WORKPLAN 3.2, 2026-11-08).** Decode is PCIe-bound (prefetch can't help a saturated
  link), so a second path for misses is the lever, as in Strata. New `bespoke-cpu` kernel (4.5-bit lookup format,
  AVX2/VNNI): 89 µs per expert on 6 cores (≈ one PCIe copy, but in parallel with it); GPU↔CPU handoff 16 µs per layer
  inside a graph. Quality first look (`bespoke-quant q4l-error`, new quant-kit crate): 4.5-bit CPU encoding is as
  close to BF16 as the current 3.5-bit EXL3 experts in weight error. Then integrated into the engine (plain decode
  and verify, opt-in `BESPOKE_CPU_TIER`): plain decode +6–10 %, but in serving it doesn't pay yet and it costs KL
  (0.078 → 0.086): the rounding-only 4.5-bit encoding is worse in output than the 3.5-bit EXL3 experts, int8 activations
  add some error, and RAM is tight beside the 51 GB pinned store. Next: GPTQ-style encoding with per-layer Hessians,
  better activation precision, freeing RAM. Off by default.
- **Phase 2 (speed) in progress, 2026-11-08.** Depth sweep (`tools/depth_sweep.py`, same prompts on both engines):
  Bespoke prefill now flat ~1,020–1,270 t/s from 8k to 60k (was 735 at 16k and out of memory at 32k: fixed with a
  chunked expert cache that lends VRAM to long prefills and KV growth, plus a 9 % MoE combine fix); Strata 1,040–2,040
  at 16k, 1,393–1,983 at 60k. Decode at depth: Bespoke 45–58 t/s, Strata 80–98. Routing traces confirm "globally hot
  ≈ 50 %" and that adaptive residency is worth ~15 points of hits over the best static set. Tried and rejected: drafter
  skipping non-resident experts (acceptance collapses); longer drafts with a confidence cut don't pay yet (k=2 stays).
- **MVP serving done (WORKPLAN Phase 1, 2026-11-08).** `bespoke serve` now handles: thinking controls from every
  client dialect, developer role, text-only refusal, Pi-recognisable context overflow, cached-token usage, a
  multi-conversation prompt cache (alternating ~6.5k-token conversations: 5 s → 0.7 s per turn), constrained decoding
  (`response_format`, `tool_choice` via llguidance; ~0 speed cost), llama.cpp endpoints (`/props`, `/tokenize`,
  `/apply-template`, `/completion` + `n_probs`). Validated with Pi (real coding tasks), the OpenAI SDK, and Strata's
  server + Control (Bespoke runs as a Strata engine: `strata-bespoke-flashnext.json`). W1 after the changes: decode
  mean ~63 t/s, prefill ~1,180 t/s with warm n-gram rows; speculative output still bit-identical. **For you:** load
  "bespoke-flashnext" in the Strata app once to confirm the GUI path. Client table: `docs/MVP.md`.
- **Work order: `docs/WORKPLAN.md`** (Phase 0 housekeeping → Phase 1 MVP serving → Phase 2 speed → Phase 3 quant
  kit). Step-by-step handoff log: `docs/WORKLOG.md`. MVP scope and client audit: `docs/MVP.md`. Pinned design
  decisions from the 2026-11-07/08 brainstorm: `docs/research/2026-11-08-plan-so-far.md`.

- **VENE track (Flash Next, CUDA): VENE is back (power-cycled ~07:50).** Strata stopped again (user unit). CUDA graph decode verified (+8%, bit-identical). Batched prefill had two bugs, both fixed (row RMSNorm weight indexing; QSA top-k threshold overflow, which **also broke decode past 2,048 tokens**). Prefill ~190–210 t/s on 2–4k tokens, fidelity on par with decode. Next: prefill speed (M0: ≥ 500), server, W1–W5. cuda LOG L-005.
- **cherry/aux1 track (Sage A1.5, Vulkan): usable on cherry's RX 6900 XT.** `bespoke vk-serve`: OpenAI chat with thinking, tool calls, streaming, multi-turn prefix reuse.
  - **Decode ~124 t/s** (12 prompts × 192 tokens, median; ~85–90 t/s in the server at ~3k context). **Prefill 650–750 t/s** on 2–3k-token prompts.
  - Fidelity vs our CPU reference: KL 1e-5 on short cases; at 2k context prefill KL 3.5e-4, decode path 2.1e-3 (f16 x in the decode gemv: a fidelity toggle to measure).
  - Sage CPU reference matches JunkInfer's served Sage (94/94 greedy, top-20 KL ≤ 7e-4).
  - JunkInfer on aux1 (2× RX 580, TP2): 65–70 t/s with MTP. That's the aux1 bar, and aux1 comes before cherry's gate. Cherry's bar (2× tuned llama.cpp with hot experts + q8 KV) is **not measured yet** (see Requests).

## Gap to the Strata target (honest read)

The owner's re-baseline of Strata on the official model is in (`vene:/mnt/chonker/projects/backends-ab/gsq-run-1`, 2026-11-06): W1 decode ~88–93 t/s (MTP drafting, ~88 % acceptance), prefill ~1,130–1,260 t/s at 4–8k tokens (earlier campaigns reach ~1,500–1,850 t/s at 32–64k). The goal is +20 % on every row.

**Bespoke on vene now (2026-11-07, evening):**
- Plain decode: 16.3 ms/token (61 t/s) on warm long text (gpu-depth design_4096, depth 3,000); on fresh generations
  (6 corpus cases, 256 tokens each) 54.9 t/s. A cache bug (decay clock = sequence position, reset per prompt) had held
  fresh-text hit rates at 51–58 %; fixed (cuda LOG L-025), now 84–89 %.
- Speculative decoding (MTP drafts, batched verify, exact-match acceptance) is in `bespoke serve`
  (BESPOKE_MTP=1, BESPOKE_SPEC_K=2 default). gpu-spec-eval over 6 cases: 66.6 t/s (1.22×), 2.5 tokens per round.
  Verify of 3 / 4 rows ≈ 1.7× / 2.1× a single step (tensor-core GEMV v11, L-025).
- The server now returns llama.cpp-style `timings` (incl. draft counts), honours `logit_bias` and
  `reasoning_effort: none`, so the owner's W1–W5 harness (`backends-ab`) runs against it unchanged.
- **W1 pass 1 (owner's harness, 4 × 7.3–8.8k prompts, 5,000 tokens, temp 1, EOS bias):** prefill 368–393 t/s (mean
  ~384), decode 48.9–55.3 t/s (mean ~51), draft acceptance 57–70 %. Strata on the same cases: ~1,260 / ~89 t/s, 77 %.
  Gap: decode 1.75×, prefill 3.3×. (Harness note: `bench_ab.py` imports `turnbench` from a path that no longer exists;
  run with PYTHONPATH pointing at a layout rebuilt from `backends-ab/xolotl-corpus-src` — same corpus, 2,486,463 chars.)
- **Prefill (8k-token prompt, gpu-forward): 406 → ~1,230 t/s** this evening (attention scores on tensor cores, L-032) (whole-prompt passes, tensor-core GEMMs
  that decode EXL3 tiles straight into mma fragments, dense f16 GEMM v3, an expert pool filled during the mixers;
  cuda LOG L-027, L-028).
- **W1, latest (owner's harness, server --ctx 65536, speculative sampling, n-gram read-ahead):** prefill
  1,091–1,174 t/s (mean ~1,127; Strata ~1,260), decode 53.1–73.3 t/s (mean ~61.2; Strata ~89), acceptance 0.70–0.82.
  Prefill ~10 % short, decode ~1.46× short (miss-bound, see below).
- **W2 pass 1 (12 fresh 6–7.6k prompts, 512 tokens):** prefill ~647 t/s (Strata ~1,220) — 5–6.5 s per prompt of cold
  n-gram reads (Bespoke's per-row read pattern through ntfs-3g; Strata reads the same table format from the same
  drive at full speed, so it's ours to fix: WORKPLAN 0.2 / 2.7); decode ~55.5 t/s (Strata ~83.3).
- **W4 pass 1 (8 short chat prompts, temp 1):** decode ~50.6 t/s (Strata ~81.0). Prefill t/s not comparable: our
  template gives 37–71 prompt tokens where Strata reports ~250; time to first token is similar (0.5–0.8 s vs ~0.66 s). Occasional slow prefills (640–820 t/s) seen in some W1 runs did not reproduce under
  per-phase timing; suspect: the 102 GB n-gram table read through ntfs-3g (FUSE) when other IO hits `/mnt/chonker`
  (read-path test on the `/mnt/barbara` copy: WORKPLAN 0.2). Next: prefill attention (SIMT, 1.6 s per 8k prompt) and the verify / draft cost.
- **Decode on W1-like text is bound by expert misses (honest read):** at 8k depth on fresh code the warm hit rate is
  85–87 % (VRAM holds ~32 % of the 24,576 experts), ~58 misses per token; a 3-row verify is ~33 ms of GPU time, of
  which ~5–6 ms is waiting for miss copies after each layer's routing. Ruled out this evening: next-layer prefetch
  (wasted PCIe on wrong guesses, L-029), more copy blocks, more staging slots, k = 3 drafts; CPU compute of misses
  (EXL3 decode on the 6-core i5 is ~5× slower than PCIe per expert). Strata's edge here is its 3.4 bpw dense weights
  (~1.6 GB more VRAM → ~700 more expert slots) plus CPU expert compute on IQ3_S. **For the owner:** reaching Strata
  +20 % on W1 decode probably needs a quant with lower-bit dense layers (frees VRAM for experts); I am not changing
  the pinned quant without you. Kernel work continues meanwhile (verify HC rows fusion, prefill attention).
- **W3 (multi-turn, base 4k):** turn prefill 2× Strata's (63 new tokens 1.13 s vs 0.66 s; 479 new 2.40 s vs 1.00 s):
  small batches still touch most experts, which we stream over PCIe; Strata computes low-count experts on the CPU.
  CPU expert compute for EXL3 measured (L-037): 5× slower than PCIe per expert on this CPU — deferred.
- **W5 (32k / 64k) not run yet:** a fresh 32k prompt means ~520K n-gram row reads through ntfs-3g (~25 s) — after the
  read-path fix (WORKPLAN 0.2, 2.1).
- Working files on VENE live in `/mnt/chonker/bespoke-data/scratch/` (inputs, serve script, corpus shim, dumps).
- Strata (W1): ~88–93 t/s decode, ~1,250 t/s prefill. Remaining gap mostly: verify cost (expert GEMVs at 3.5 bit are
  ~500 GB/s, unique experts per verify ~2.5× a step), draft cost 2.2 ms, prefill ~2×.

### Decode risk: bytes per token (for the owner)

The pinned quant (`3.68bpw_h6_ng8`) keeps the dense layers at **7 bits**. Per token the engine reads ~5.2 GB: dense EXL3 ~2.5 GB, hyper-connection weights (f16) ~1.26 GB, experts ~1 GB, head ~0.5 GB. Strata's IQ3_S build reads roughly ~3.7 GB (≈ 3.4 bpw dense). **Corrected 2026-11-11 (WORKLOG "3.0"): excluding routed experts we read 4.54 GB vs IQ3_S's 4.18 GB per token (~0.36 GB more); the 5.2 GB figure included routed experts.** At the 3090's 936 GB/s that caps plain decode near ~125 t/s even at 70 % efficiency (today: GEMV at ~45–50 % of peak, 17.4 ms per token warm at shallow depth). Beating Strata's ~90–110 t/s by 20 % therefore needs both near-roofline kernels *and* MTP speculation with a cheap verify. If that proves out of reach, the lever is a quant with lower-bit dense layers (better KL than Strata's IQ3_S is still plausible) — your call, not changed without you.

## Latest numbers

- **Decode 39.4 t/s** on the 1,025-token held-out case (36.4 on short cases), fidelity vs BF16 unchanged (KL 0.1157, better than the 3.05 bpw quant's 0.155 on the same case). cuda LOG L-004.
- Earlier: **decode 26.4 t/s** (en_prose_129, single stream, M0 target 50), bit-for-bit equal to the CPU reference. Round 1 log: cuda LOG L-003 (biggest wins: embedding row fix, pinned experts + VRAM cache at 85 % hits, parallel router top-k).
- **GPU engine v0 correct** (cuda LOG L-002): matches the CPU reference to KL 2e-12 (max logit diff 3e-5), same fidelity vs BF16 (KL 0.0415). Speed 1.77 t/s with plain kernels and cold experts: now optimizing toward M0's 50 t/s.

- **Model reading validated end to end** (model LOG L-001): CPU reference forward on the pinned quant vs the official BF16 references, KL 0.0189 (arithmetic_65) / 0.0511 (en_prose_129), top-1 0.82 / 0.87, EAR 0.94 / 0.91. That's lower than the published 3.05 bpw quant's 0.039 / 0.074 on the same cases. QSA selection is still untested (needs > 2048-token cases).

- **First CUDA kernels on `vene`:** EXL3 reconstruct bit-exact vs the CPU decoder (0 / 78.6 M mismatches), matvec rel. err ~3e-7 (cuda LOG L-001). `strata.service` is stopped (as agreed).
- **EXL3 CPU reference decoder verified** (exl3 LOG L-001): the same tensors decoded from the 3.68 and 6.05 bpw quants agree at cosine 0.9999 (7 vs 8 bit dense) and 0.995 (3.5 vs 6 bit experts, half-integer path). Finding: the pinned quant is 7-bit dense / 3.5-bit experts, so dense reads are ~3.2 GB per token (M0-PLAN §2 corrected).
- **Oracle (O2) verified:** `bespoke eval kl` matches the reference set's `compare.py` to ≤ 2.1e-12 per position, top-1 identical, 3.8× faster (9 short Flash-Next cases, XeStrata 3.05 bpw candidate: KL 0.1231, top-1 0.9011, EAR 0.9039, KL p99 2.15). LOG: `bespoke-infer/crates/oracle/LOG.md`.

## Next step

See `docs/WORKPLAN.md` (current step marked `[~]`).

## Requests to the owner

- **Quant decision:** stay on 3.18 (speed) or switch the working quant to 3.68 (KL −47 %, decode −11…−15 %)? Numbers
  under "Now". 5.05 has the best KL (0.052) but was VRAM/PCIe-bound (~0.6–0.8× of 3.18's decode) in earlier tests.
- Resume GPU work on VENE when you're ready (on hold since 2026-11-14 evening).

- **FYI, additive changes in your Strata repo (WORKPLAN 1.5):** `strata-bespoke-flashnext.json` (a run config whose
  engine is Bespoke via `bespoke-infer/tools/strata-engine.sh`), a Strata Control profile `bespoke-test`, and its log
  `strata-bespoke-flashnext.log`. The Strata app should now list "bespoke-flashnext" and load it like a native model.
  Delete the file and profile to undo.

- ~~GPU profiler access on vene~~ resolved (ncu counters enabled by the owner). Old text: five tiling experiments on the EXL3 / f16
  prefill GEMMs (cuda LOG L-050, L-051, L-053) were bit-identical but not faster; without hardware counters I can't
  see their real limiter. Previously optional: Nsight Compute needs admin (`RmProfilingAdminOnly: 1`). Running `sudo ncu` on the small standalone probe (`bespoke cuda-gemv-probe`, ~30 MB of weights, not the 51 GB engine) was blocked by the harness's permission check. Either allow that command, or set the driver option `NVreg_RestrictProfilingToAdminUsers=0`. Without it, GEMV tuning is empirical.

- **`/mnt/chonker` (NTFS via ntfs-3g) took damage from the hard power-off.** One file written during the hang (`projects/bespoke/.../flashnext.cu`) read back as an I/O error; I replaced it from git. Other files written around 03:00 on 2026-11-07 may be affected too. When convenient: `chkdsk /f` from Windows, or `ntfsfix` (limited). Not urgent for Bespoke: its repo is intact (`git fsck` clean) and mirrored on cherry.

- **Cherry baseline (llama.cpp):** measuring "tuned mainline llama.cpp + hot expert cache + q8 KV" needs a mainline llama.cpp build on cherry and a ~4 bpw GGUF of Sage A1.5. Building external code was blocked once by the auto-mode check (exllamav3). If you have a llama.cpp build or a Sage GGUF already, point me to them; otherwise I'll try the build when I get to the cherry gate.
- Re-baseline Strata 0.1.56 on the official model (`gsq-iq3s` pack): W1–W5 + KL run (owner agreed to run it).
- ~~Reference-logit search~~ done: report on cherry `/mnt/off/30-work/2026-11_kld-reference-datasets/`, folded into DESIGN §5.1 and M0-PLAN §3.

## Decisions changed on evidence (for review)

- The BF16 n-gram/PLE table on VENE (`Strata-data/ple/ple-bf16.gguf`) belongs to **Swift 1.5**, per its own notes. The official model needs its own table, so it's being fetched (`tools/fetch_ngram_table.py`, ~102 GB, to `bespoke-data/models/flash-next-ngram-bf16/`).

## Running in the background on VENE

- Nothing (GPU on hold by the owner). Shell/core stopped, Strata inactive, llama-swap idle.
