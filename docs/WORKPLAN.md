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
2. **Current-state pass** (owner: one pass): A0 fresh step map together with M1 / C2 depth sweeps (32k / 64k /
   128k / 200k, prefill and decode, both engines; reproduces or clears C1). Then the **decode plan:** A1 drafter (A1.1 matched-text test, then A1.2 / A1.3 as the result says) →
   A5 dense Q6_K GEMVs (Strata's MMVQ in-engine, launches) → A6 routing. Details in track A below.
3. **MTP parking during prefill** (Strata's "prompt room", moved into parity by the owner): B5 below — shares its
   work with A1.3 (all 512 MTP experts resident in decode, their VRAM lent to prefill).
4. Then the rest of A / B / C in their listed order; D only after parity + 10 %.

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

- [ ] B1 Served effect of hg7 (L-164) on pf8k / pf32k; the narrow-N / M-tail shapes; f16 producers for the dense
      inputs.
- [ ] B2 HC, GDN prep, routing host time, pass-start mapping, per-chunk host gaps — each against Strata's source.
- [ ] B3 N-gram reads: table on disk, drive at its IOPS limit (L-160) — overlap only (first-pass gather vs early layers).
- [ ] B4 GGUF prefill pass-length dependence (L-152).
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
- (D3 MTP parking moved into parity work as B5 — owner, 2026-11-16: it is a Strata mechanism.)

## Parked (not on this plan)

- Web UI (owner: after the core work). Harness (out of scope). Cherry (other agent). Quant kit / quant choice.
- Archived ideas not carried over (EXL3-era branch work, K.8 / K.9 stretch items): see the archive if needed.
