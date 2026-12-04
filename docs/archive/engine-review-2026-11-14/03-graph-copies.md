# Engine review 03 · Small copy nodes in the decode graphs (2026-11-14)

Cross-cutting item of the engine review. WORKPLAN D.S.W12.

## Evidence

`/mnt/barbara/bespoke/prof/bespoke-1114dec/dec8k.sqlite` (8k greedy, ~211 rounds): **2,350 kernels and 550 D2D
copies per round**; the copies take 1.56 ms per round. Each copy node under ~250 KB costs 1.07–1.55 µs regardless of
size (our numbers; research §3 agrees that graph nodes cost ~1–2 µs each whatever they do).

| bytes | per round | what (code) | removed by |
|---|---|---|---|
| 1,862,400 / 2,169,600 | 76 + 16 | expert admissions (`ExpertCache::update`) | MoE M4 |
| 3,145,728 / 122,880 | 38 + 56 | GDN state snapshot / restore | GDN G1 |
| 24,576 | 103 | per-row GDN outputs (`step_body_multi`, non-rows path) | G1 (W0f) |
| 384–960, 49,152–204,800 (t × row) | ~60 | `spec_gdn_in` rollback inputs | G1 |
| 40 | 73 | `route_idx` / `stage_rec` last-row records (`moe_multi_dedup`) | MoE M3 |
| 80–280 (t × 40) | ~73 | `route_all` / `rec_all` | MoE M3 |
| 40,960 / 81,920 / 10,240 | ~25 | PLE per-row loop (hidden row and n-gram row out / in, `step_body_multi`, `spec_rollback_body`) | X1 |
| 993,280 × t | < 1 | logits `lg → logits_m_dev` / `logits → logits_dev` | X1 |
| others (hidden-state handoffs `hs → hs_m_dev`, `→ last_hs`, embedding → `hs`) | ~20 | `step_body`, `step_body_multi`, `mtp_body` | X1 |

Small copies (< 250 KB) are ~0.42 ms per round; M3 and G1 remove ~0.38 of it. X1's own share is small (~0.05 ms per
round) — this item is mostly a rule for new code plus the leftovers.

## X1 · Producers write their destinations (expected −0.05 … −0.1 ms per round after M3 / G1)

1. **Rule** (add to `engine/SPEC.md`): no new D2D copy nodes inside decode / verify graphs; a kernel that produces a
   buffer someone keeps writes it in place (pass the destination slice), and graph inputs are read where they are.
2. **Leftovers:**
   - logits: `lin` / `lin_rows("lm_head")` get an output-into variant (`exl3_stage_out_into` already exists) so the head
     writes `logits_dev` / `logits_m_dev` directly (two 1–5 MB copies per round, rare but large);
   - `step_body_multi`: `hs` is the graph's own working buffer — allocate it as `hs_m_dev` itself (removes the copy to
     `hs_m_dev` at the end) and copy the embedding rows straight from the pinned staging into it (one H2D instead of
     H2D + D2D);
   - `last_hs`: the MTP body reads `hs_m_dev` row keep-1 via a device-side row index instead of a copy (needs the MTP
     element's review; leave if it complicates the draft graph);
   - PLE per-row loop: replaced when the PLE element is reviewed (a rows variant of `ple_core`, as `ple_rows_dev` does
     for prefill) — not here.
3. Count per round before / after with the same sqlite query (copyKind 8 grouped by bytes, ÷ rounds).

Gate: fingerprints identical; copies per round; ms per round.

## Not doing

Megakernels / persistent kernels for the round: batch-1 reports are mixed (research §3: large gains on H100 for
dense models, an independent test found no gain at batch 1), and L-106 showed our per-round cost is the work inside
the small kernels, not their number. Revisit only after the W10–W12 items land.
