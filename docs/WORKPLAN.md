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

## M · Measurement

- [x] Matched decode (sim/ds.sh vs sim/sds.sh, dec8k / dec32k) and prefill (sim/pfs.sh, pf8k / turn512 / pf32k).
- [ ] M1 Depth matrix script for both engines: the W5 depth prompts at **32k, 64k, 128k, 200k** — prefill tok/s and
      decode ms/token, same seeds and sampling; Strata's twin as sds.sh. (200k-ok implies 262k-ok — owner.)
- [ ] M2 Baseline table of all points for both engines (current main), recorded in HANDOFF §5 and LOG.

Current matched numbers (2026-11-16): decode ~12.2 ms/token vs Strata 10.65 (~13 % behind); pf8k ~2,350-2,440 vs
2,520; pf32k ~2,480-2,560 vs 2,817.

## A · Decode → parity → +10 %

Known per-round map (L-156): staging 7.53 vs 3.05 ms · dense GEMVs 9.15 vs 6.85 (kernels equal in isolation) ·
experts 6.80 vs 6.03 · routing 0.89 vs 0.25 · attention fixed (L-157) · HC ours faster. Strata dec8k: 233 rounds,
1.58 drafts / round, 76 % accepted, 23.0 ms / round; ours 228 rounds, 1.89 drafts, 66 %, 27-29 ms.

- [ ] A1 **Drafter.** Strata's draft probabilities are lower / better calibrated than ours (with its rule ported,
      L-167 pending: ours 2.2 drafts at ~60 % vs its ~1.5 at 76 %). Find what Strata's MTP (`Strata-data/mtp/rt`,
      draft head, draft-layer weights / quant, probability definition) does differently; port it. Then its window rule
      (BESPOKE_SPEC_STRATA, built) and argmax drafts against the sampled target (exact-match parity).
- [ ] A2 **Expert cache adaptation** (BESPOKE_ADAPT, built, L-166 pending: works — hits hold under a high CPU share —
      but neutral alone). Re-test with A1; tune swaps / gain / decay to Strata's.
- [ ] A3 **Miss split** (BESPOKE_PCIE_FRAC / cap, L-165): re-test on top of A1 + A2 (the CPU share only pays once
      misses fall to Strata's ~3 per layer).
- [ ] A4 **Bug:** CUDA OOM on the request after a decode (turn512 prefill) whenever the CPU cap > 2 (cap 3 / 8).
- [ ] A5 Dense GEMVs in-engine (+2.3 ms per round while equal in isolation): placement, launch gaps, L2 pressure —
      profile against Strata's round.
- [ ] A6 Routing / plan host time (0.89 vs 0.25 ms per round).
- [ ] A7 Expert kernels (6.80 vs 6.03 ms): Strata's MMVQ-style expert GEMV (G.7 in the archive).

## B · Prefill → parity → +10 %

Known pf32k gaps (L-158): n-gram waits, dense GEMM +620 ms, HC +200, GDN prep +170, routing +100, pass-start pool
mapping ~+130, host gaps ~170. Attention and experts at parity or better.

- [ ] B1 Served effect of hg7 (L-164) on pf8k / pf32k; the narrow-N / M-tail shapes; f16 producers for the dense
      inputs.
- [ ] B2 HC, GDN prep, routing host time, pass-start mapping, per-chunk host gaps — each against Strata's source.
- [ ] B3 N-gram reads: table on disk, drive at its IOPS limit (L-160) — overlap only (first-pass gather vs early layers).
- [ ] B4 GGUF prefill pass-length dependence (L-152).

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
- [ ] D3 **Park the MTP head during prefill** (owner's tip 2026-11-08, archive 2.9): release the MTP layer / draft head
      VRAM to the prefill expert pool during long prefills, restore before decode; gate on pf8k / pf32k / turn512 and
      the first decode round's latency.

## Parked (not on this plan)

- Web UI (owner: after the core work). Harness (out of scope). Cherry (other agent). Quant kit / quant choice.
- Archived ideas not carried over (EXL3-era branch work, K.8 / K.9 stretch items): see the archive if needed.
