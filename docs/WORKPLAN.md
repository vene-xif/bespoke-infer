# Bespoke workplan (from 2026-11-16)

The previous workplan (Phases 0-4, N, K, D, D.S, Q, G, S, C, P, 3) is archived at
`docs/archive/WORKPLAN-2026-11-16.md`; its LOG references stay valid. Plan here first, then a WORKLOG entry after
every finished step (see HANDOFF §3).

## Scope (owner, 2026-11-16)

- **VENE engine only** (`bespoke-infer/cores/vene-flashnext-cuda`). Cherry is built by a different agent: no cherry
  work here. Bespoke-Harness is out of scope. The web UI is an eventual goal after the core work — not on this plan.
- **Model fixed:** unsloth UD-IQ3_XXS GGUF (Qwen3.8 Flash Next) with the bundle `configs/shell-vene-gguf.toml`. No
  quant decisions on this plan.
- **Goal, every track:** parity with Strata on the same quant, then a stable, consistent **+10 %** — decode, prefill,
  and both at depth. Measured with the matched scripts, interleaved, ≥ 2-3 reps.

## Standing rules (details in HANDOFF §3)

- Copy Strata's **whole mechanism** (read its source first); a transplanted Strata setting that makes us slower means
  we copied it wrong. Ours may differ or be better.
- Quality gates: output-identical where the change claims it (pfab byte compare, unit tests); otherwise KL — 4-case
  prefill (sim/pfab.sh) and 21-case decode (sim/g1kl2.sh) — no regression beyond noise.
- Fixed constraints: KV q8 at 256k context; n-gram table lossless and on disk (only a ≤ 500 MiB hot set in memory);
  target sampling as the benchmarks run it (temperature 1.0), never greedy.
- Every optimization is a toggle with measured speed / memory / quality; defaults change only on a measured win.
- VENE: GPU work under `flock /mnt/barbara/bespoke/gpu.lock`; one engine at a time; build in your own worktree.

## 0 · Quick wins (do first)

- [ ] Q1 **Grammar-constrained `tool_choice: auto`** (owner, 2026-11-16). Today only `required` / named tool choices and
      `response_format` are constrained (sdk/serve/src/constrain.rs); `auto` calls are parsed after the fact, so a
      malformed call (bad JSON, wrong argument types, unknown tool) can reach the client. Grammar: free text (and
      reasoning), then zero or more well-formed calls of the declared tools — the strict part entered on the model's
      tool-call opener (llama.cpp's "lazy grammar" idea), with llguidance and the per-request Lark grammar we already
      have. Gates: tools/serve_matrix.py (all 32 checks, on the GGUF bundle), a Pi session, unit tests in constrain.rs,
      no measurable speed cost (spec rows masked as today).

## Execution order (owner, 2026-11-16)

1. Q1 grammar-constrained `tool_choice: auto` (above).
2. **Current-state pass S** (owner: one pass — section S below): the A0 step map, the depth sweeps (M1 / C2), the
   drafter's matched-text test (A1.1) and the 200k reproduction (C1). Then the **decode plan:** A1 drafter (A1.1 matched-text test, then A1.2 / A1.3 as the result says) →
   A5 dense Q6_K GEMVs (Strata's MMVQ in-engine, launches) → A6 routing. Details in track A below.
3. **MTP parking during prefill** (Strata's "prompt room", moved into parity by the owner): B5 below — shares its
   work with A1.3 (all 512 MTP experts resident in decode, their VRAM lent to prefill).
4. Then the rest of A / B / C in their listed order; D only after parity + 10 %.

## S · Current-state pass (one pass, before the decode plan; owner 2026-11-16)

Goal: one consistent picture of both engines on current main — every point the plan targets, the per-round step maps,
the drafter on identical text, and the 200k crash. Nothing gets optimized in this pass.

- [ ] S1 **Inputs** (no GPU): 32k = W5 code-1 32k, 64k = W5 code-1 64k (backends-ab/w5-prompts-rafid-clean.json);
      128k and 200k = `sim/deep200k.txt` truncated to exactly 131,072 / 204,800 prompt tokens by our tokenizer (both
      engines get the same text; check Strata's prompt_n matches within the template's few tokens). 8k / dec8k as
      prof_points. Every depth point is a cold prefill of a distinct prompt, then 512 decoded tokens on that prefix.
- [ ] S2 **Tooling** (no GPU):
  - `tools/depth_points.py` (prof_points' protocol and sampling, temperature 1.0, owner's EOS bias): points
    pf/dec at 32k, 64k, 128k, 200k; MODE=greedy (temperature 0) for S4; per point prompt_n / prompt_ms, predicted_ms,
    rounds, drafts, accepted; beside it a 1 Hz `nvidia-smi` sampler (VRAM used, SM clock, power, throttle reasons) →
    peak VRAM per point and a drift record.
  - `sim/depth.sh` (ENGINE=bespoke|strata, SEED, MODE, R=tree, POINTS): ours with the bundle config, Strata with
    `parity/wrap/strata-ud3xxs.json` (or the dtime variant for its per-window timing); one engine at a time under the
    GPU lock; copies the engine log next to the points.
  - Engine instrumentation: `BESPOKE_VRAM_LOG=1` prints free / used VRAM at prefill start / end, before the first
    verify / draft graph, and on any allocation failure (with the requested size and site), so an OOM names its buffer.
- [ ] S3 **Depth sweep** (GPU): both engines × seeds 11 and 22, all points, sampled. Our runs with BESPOKE_STAGE_STATS,
      BESPOKE_CPU_STATS, BESPOKE_PF_TIME, KV stats; Strata with decode timing.
- [ ] S4 **Drafter on identical text (A1.1)**: MODE=greedy, both engines, dec8k / dec32k / 64k / 128k (same text up to
      numerical ties) → drafts / round, acceptance, tokens / round; plus sampled seeds 33 / 44 / 55 at dec8k / dec32k
      for the means. Decision rule as A1.1.
- [ ] S5 **Step maps (A0)**: nsys node traces of dec8k and dec128k for both engines → catprof per category and per
      kernel (as A5 / A6); graph-level traces of pf32k and pf128k for both → catpf. Output: which categories grow with
      depth faster in ours than in Strata's (attention / QSA indexer + select, KV streaming, staging, MTP-layer
      attention, host gaps).
- [ ] S6 **C1 reproduction**: the 200k point through the serving path with BESPOKE_VRAM_LOG=1. If it fails: the
      failing allocation (from the log), the VRAM budget at that moment (expert cache, prefill pool, KV window, MTP KV,
      graphs), and which of the suspects it is — a context-sized buffer at the prefill → decode switch (verify / draft
      graph capture, QSA score / select scratch, MTP-layer K/V) or KV growth past the 32k window. Fix in C1.
- [ ] S7 **Report**: LOG entry + HANDOFF §5 table — per depth: prefill tok/s, decode ms/token, tokens / round, drafts /
      round, acceptance, peak VRAM, both engines, Δ %; step maps 8k vs 128k side by side; the drafter verdict; C1 status.
      Then re-order tracks A / B / C by the measured gaps. Expected GPU time ~3-4 h (load ~1.5 min per run; a 200k
      prefill ~80-90 s per engine).

## M · Measurement

- [x] Matched decode (sim/ds.sh vs sim/sds.sh, dec8k / dec32k) and prefill (sim/pfs.sh, pf8k / turn512 / pf32k).
- [ ] M1 Depth matrix script for both engines: the W5 depth prompts at **32k, 64k, 128k, 200k** — prefill tok/s and
      decode ms/token, same seeds and sampling; Strata's twin as sds.sh. (200k-ok implies 262k-ok — owner.)
- [ ] M2 Baseline table of all points for both engines (current main), recorded in HANDOFF §5 and LOG.

Current matched numbers (2026-11-16): decode ~12.2 ms/token vs Strata 10.65 (~13 % behind); pf8k ~2,350-2,440 vs
2,520; pf32k ~2,480-2,560 vs 2,817.

## A · Decode → parity → +10 %

Known per-round map (L-156, node traces of 2026-11-15, before L-163..L-167): staging 7.53 vs 3.05 ms · dense GEMVs 9.15
vs 6.85 · experts 6.80 vs 6.03 · routing 0.89 vs 0.25 · attention fixed (L-157) · HC ours faster. Strata dec8k (seed
not matched): 233 rounds, 1.58 drafts / round, 76 % accepted, 23.0 ms / round; ours 228 rounds, 1.89 drafts, 66 %,
27-29 ms. **Caveat (L-136):** draft statistics depend on the generated text, which differs between the engines (their
samplers draw differently); L-136 found dec8k favouring Strata and dec32k favouring us, and Q8_0 MTP dense weights
changed nothing (greedy 155 vs 157 drafts accepted). The drafter must be compared on identical text first (A1.1).

- [ ] A0 **Fresh step map** of current main for both engines (node traces, same seed, sim/ds.sh / sds.sh + catprof.py
      per kernel): the 2026-11-15 traces predate the CPU-tier, adapt and draft-rule work.
- [ ] A1 **Drafter** (owner: likely the biggest difference — prove it first).
  - [ ] A1.1 Matched-text comparison, both engines: (i) greedy target on the same prompts (dec8k, dec32k, 4 W5
        documents) — same text, so drafts / round, acceptance and tokens / round compare directly; (ii) sampled at
        seeds 11 / 22 / 33 / 44 / 55, means. Decision: tokens per round within ~3 % → the drafter is not the gap; effort
        goes to per-round cost (A5 / A6 / staging).
  - [ ] A1.2 (if A1.1 shows a gap) Calibration on fixed text (teacher-forced, gpu-mtp-eval): acceptance vs draft p, and
        drafts per round under Strata's rule, for each drafter variant against ours:
        - draft head: our int4 subset head (BESPOKE_MTP_DHEAD) vs Strata's — the main head's own Q6_K rows of the 106k
          subset through MMVQ with q8_1 input (src/core/mtp.cpp record_rest: native_mmvq over dhead_, row_top_prob);
        - MTP dense: EXL3 3.18 checkpoint (bundle) vs unsloth's Q8_0 MTP GGUF (BESPOKE_GGUF_MTP, built, L-136) vs
          Strata's rt (q8_0 projections, bf16 HC / router, f32 norms; tools/mtp_rt.py from Strata-data/mtp/mtp-q2_0.gguf);
        - MTP experts: EXL3 through our cache (can miss) vs Strata's Q2_0 blobs, all 512 resident (707 MB).
        Strata's draft p is the softmax probability of the argmax over the subset logits — the same quantity as our
        greedy path's argmax_final (our sampled path's top-32 p overstated it; fixed in Strata mode, L-167).
  - [ ] A1.3 Port what A1.2 shows, in order of effect: Q6_K subset head (mmvq_q6k port, A5); Strata's MTP weights
        (load its rt files or our own q8_0 / Q2_0 repack of the BF16 MTP); all 512 MTP experts resident with Strata's
        "prompt room" (src/core/mtp.cpp experts_lend / experts_reclaim: their VRAM lent to prefill, restored after —
        the owner's MTP-parking idea is this Strata mechanism; D3); the window rule + argmax drafts (BESPOKE_SPEC_STRATA,
        built). Gate: tokens / round and ms / token, sampled seeds, both engines.
- [ ] A2 **Expert cache adaptation** (BESPOKE_ADAPT, built, L-166 pending: works — hits hold under a high CPU share —
      but neutral alone). Re-test with A1; tune swaps / gain / decay to Strata's.
- [ ] A3 **Miss split** (BESPOKE_PCIE_FRAC / cap, L-165): re-test on top of A1 + A2 (the CPU share only pays once
      misses fall to Strata's ~3 per layer).
- [ ] A4 **Bug:** CUDA OOM on the request after a decode (turn512 prefill) whenever the CPU cap > 2 (cap 3 / 8).
- [ ] A5 **Dense GEMVs** (9.15 vs 6.85 ms per round). Per kernel (2026-11-15 traces): our Q6_K GEMVs gq_gemv_q6_k /
      gq_gemv2_q6_k_16 / _32 take 6.08 ms in ~249 launches vs Strata's native_q6_k_mmvq + b6_mmvq_rows 3.64 ms in ~197;
      bf16 (HC weights): Strata bf16_f32_mmvf(_multi) 1.67 ms vs our gemv_rows_* / gg_gemv_bf16 ~1.1 ms; our int4 draft
      head gemv_q4_rows 0.53 ms (2.7 launches, ~196 µs each). Steps:
  - [ ] A5.1 Wire the ported Strata MMVQ (kernels/gguf.cu mm_q81_quant + mmvq_q6k_c1..8, L-156: equal in isolation)
        behind BESPOKE_MMVQ=1 for the Q6_K decode / verify GEMVs, the q8_1 input quantized once per activation and reused
        by every projection that reads it (Strata's QDEDUP); in-engine A/B — isolation was never the question.
  - [ ] A5.2 Launch count / shape: one multi-row launch per matrix for all verify rows (Strata's b6_mmvq_rows: 2 rows
        per block, 4 warps); fold same-input projections into one launch (descriptor tables, SPEC graph hygiene).
  - [ ] A5.3 Draft head: Strata's Q6_K subset rows through MMVQ (A1.3) vs our int4 head — speed and acceptance.
- [ ] A6 **Routing** (0.89 vs 0.25 ms per round): ours route_topk2 (8.4 µs × ~51) + gq_uplan2 (9.6 µs × 48, the
      per-layer unique-expert plan on the GPU); Strata route_multi (4.7 µs × 33) + route (× 17), its plan built on the
      host by the CPU pool (src/core/expert_source.cpp). Steps: read route_multi and port its kernel; fold the plan into
      the route kernel (one launch per layer) or build it on the host as Strata does; target ≤ 0.3 ms per round.
- [ ] A7 Expert kernels (6.80 vs 6.03 ms): Strata's MMVQ-style expert GEMV (G.7 in the archive).

## B · Prefill → parity → +10 %

Known pf32k gaps (L-158): n-gram waits, dense GEMM +620 ms, HC +200, GDN prep +170, routing +100, pass-start pool
mapping ~+130, host gaps ~170. Attention and experts at parity or better.

Code comparison (2026-11-16, Strata src/prefill/prefill.cpp vs our engine/src/prefill.rs; no new measurements):
Strata reads a prompt chunk-major in 8,192-token chunks with a persistent 384-slot expert ring; from that chunk size on
an issuer thread streams every non-resident expert of every layer in a fixed order (entry k into slot k % ring, issued
once entry k − ring is consumed), so copies run continuously through the attention halves. Ours is layer-major in
passes of up to 16k rows; each layer's non-resident set streams into a pool while that layer's mixers run (also
routing-independent), but the pool is allocated per pass and each layer's copies start only when the main stream
reaches the layer.

- [ ] B1 **Routing on the device** (routing +100 ms, most host gaps ~170 ms at pf32k): our MoE reads the routing back
      at every layer (`s.clone_dtoh(&idx)` in prefill.rs, a full sync, 48 per pass) to group tokens by expert on the
      host; Strata stays stream-ordered (`route` → `mmq::group` on the GPU → grouped expert GEMMs). Port: a GPU counting
      sort by expert (counts, offsets, token lists) feeding the grouped expert kernels from device-side lists (grid over
      all experts, empty ones exit), stats / traces read once per pass. Output-identical (same per-expert token order).
- [ ] B2 **Persistent ring + continuous issue** (pass start ~130 ms): we drain both streams, trim the memory pool,
      query free VRAM and allocate the pool synchronously at every pass start; Strata's ring is persistent (borrowed
      cache slots + the MTP experts' VRAM, B5). Port: allocate / borrow the ring once per prompt (or keep it), and issue
      copies one ring ahead across layer boundaries (slot reuse guarded by per-slot consumed events) instead of
      layer-start → layer-end.
- [ ] B3 **f16 producers** (dense GEMM input conversion, ~0.18 s per pf32k, and the GDN norm pass): Strata's HC writes
      the mixed activation in f32, bf16 and f16 at once (`gr_mix_r` / `gr_upmix` outputs mixed / mixed_bf / mixed_h) and
      its projections read f16 directly; its GDN recurrence applies the gated norm and writes f16 (`y_h`) for the out
      projection. Ours converts f32 → f16 in `hg4_rows` before every dense GEMM and runs the gated RMSNorm as its own
      pass writing f32. Port: HC / mixer kernels emit the f16 copy; the chunked GDN scan fuses the gated norm and
      writes f16; the GEMMs take f16 input directly.
- [ ] B4 **Dense GEMM** (+620 ms in L-158, before hg5 / hg7): served effect of hg7 (L-164) in S5; then the remaining
      shapes (narrow N / M tails; peer session's hg7 work).
- [ ] B6 **N-gram first pass**: the first pass's gather is exposed (later passes hidden by the double buffer, L-159);
      Strata's first chunk is ≤ 8,192 tokens (and its table is in RAM — not allowed for us). Port: a smaller first pass
      (e.g. 4,096 rows) so the exposed gather is short, then full passes; measure the extra pass's cost (L-152).
- [ ] B7 **HC / GDN kernels** (+200 / +170 ms in L-158): after B1-B3, compare per kernel with Strata's sequence (HC:
      gr_norm_rs → bf16 down GEMM → gr_silu → gr_upmix (up + mix fused) → inject GEMM → gr_mix_r; GDN: qkv / gate from
      f16, alpha / beta bf16 GEMMs, gdn_gates, gdn_conv, recurrence with fused norm) using S5's step map.
- [ ] B8 **Pass structure and turn-sized prefills**: Strata's prompt CPU share (on for chunks ≤ 3,072 tokens; its log:
      answers differ slightly, mean KL ~0.004-0.01) vs ours (G.S3 PfTask) — compare at turn sizes. turn512 is not like
      for like: Strata re-reads its own reply (checkpoint at the prompt's end: reused 7,687, read 1,032), we keep the
      decode state (reused 8,196, read 520) — compare at equal tokens read, and keep our advantage.
- [ ] B5 **MTP parking during prefill** (owner's idea 2026-11-08; Strata does it — src/core/mtp.cpp experts_lend /
      experts_reclaim, the prompt path's "room" slots are the MTP experts' bytes): release the MTP layer's experts
      (and draft head) VRAM to the prefill expert pool during long prefills, restore in place before decode (graphs
      keep their addresses); gate on pf8k / pf32k / turn512 and the first decode round's latency.

## C · Long context → parity → +10 % (alongside A / B)

- [ ] C1 **Show-stopper:** OOM after a ~200k-token prefill (archive D.9, L-127; was gpu-spec-eval, KV streaming on).
      Reproduce on the GGUF bundle at 200k, fix.
- [ ] C2 Depth matrix (M1) both engines; find the steps that scale worse than Strata's (attention / QSA indexer and
      select, KV streaming, staging at depth).
- [ ] C3 Attention / QSA at depth: re-evaluate the archived W13 items on the GGUF core (QSA select at 128k-256k,
      single-pass verify scoring, f16 indexer keys) — port Strata's method where slower.
- [ ] C4 Prefill at depth (64k-200k) and decode at depth to parity, then +10 %.

## D · After parity + 10 % on A / B / C (owner, 2026-11-16: not before)

- [ ] D1 **Per-layer KV quantization** (RadianceMemory's autoquant, DESIGN §5.3, CARRYOVER R2): per attention layer,
      K and V separately, the cheapest layout whose KL stays within noise of q8 (tune / held-out split). Smaller KV →
      more cells in the VRAM window, less streaming at depth, more VRAM for the expert cache.
- [ ] D2 **KVarN as a candidate layout in D1's search** (arXiv 2606.03458: Hadamard rotation + dual-axis variance
      normalization, 2-4 bits; JunkInfer's KVarN-6 KL 0.00136). Slower per cell but smaller; per-layer KVarN inside an
      autoquant search is, as far as we know, new (research roundup 2026-11-07).
- [ ] D4 **Vision** (owner, 2026-11-16: after parity + 10 %). Strata's design (serve/server.py `Vision`, configs'
      "vision" section): a separate encoder (`strata-vision` = llama.cpp mtmd + the BF16 mmproj, ~870 MB) started on the
      first image and stopped after 120 s idle (`elastic`), the engine's expert cache keeping 2 GiB free while it runs;
      embeddings cached on disk by image hash; the engine takes embeddings plus a per-cell (t, h, w) rotary table
      (`--vision`). Ours: our own encoder forward (from-scratch rule: no llama.cpp), the same on-demand / borrowed-VRAM
      pattern and hash cache, 3-D rotary positions in attention, OpenAI `image_url` parts in the shell.
      **Second design, also to build (owner, 2026-11-16): inspired by the HyperQwen vLLM fork** — the vision tower's
      weights stay in (pinned) RAM and a small fixed VRAM budget (owner's figure: ~300 MB for Qwen 27B) is reserved for
      the tower's forward passes (weights streamed through it layer by layer). Not researched yet: read the fork's code
      before designing; compare both designs on VRAM held, first-image latency and decode impact.
- (D3 MTP parking moved into parity work as B5 — owner, 2026-11-16: it is a Strata mechanism.)

## Parked (not on this plan)

- Web UI (owner: after the core work). Harness (out of scope). Cherry (other agent). Quant kit / quant choice.
- Archived ideas not carried over (EXL3-era branch work, K.8 / K.9 stretch items): see the archive if needed.
