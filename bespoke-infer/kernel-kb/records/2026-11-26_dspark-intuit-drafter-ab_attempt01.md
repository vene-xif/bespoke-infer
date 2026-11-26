---
task: DSpark chain drafter swap A/B - intuit/Inkling-2-Mini-dspark (instruction/finance-tuned, 3-layer dflash backbone 2304/24Q/8KV SWA[0,2] block 8 + rnn_hidden markov head rank 256) vs stock dspark-Inkling-2-Mini-Q8_0, engine spec_round W in {0,3,5,7}
platform: gfx1030 (RX 6900 XT)
stage: draft
state: memory-bound (unchanged engine path - weights-in, kernels untouched)
action: converted the intuit MTP safetensors release to the stock dflash Q8_0 GGUF layout (engine/tools/todspark_gguf.py) and ran the engine's own spec-check / spec-mt / live :8088 harnesses against the stock drafter
compiled: yes
correct: yes (bit-exact: 0 mismatches, max |dlogit| 0.00e0, greedy streams bit-identical, all corpora x all widths, spec-mt all six conv scenarios)
tolerance: bit-exact acceptance harness (spec-check W=0 vs W>0, spec-mt multi-turn, live-output SHA across 13 arm runs)
latency_ms: decode path unchanged; drafter round ~1.1-10 ms extra over W=0 depending on W (engine L-006/L-014 numbers hold for both drafters)
speedup_vs_baseline: live chat T1 (W=0 65.6 tok/s): stock W3 63.7 / intuit W3 69.5; T2 cached: stock 76.1 / intuit 79.3; corpus continuation long: stock 70.5 / intuit 66.0
verifier: spec-check long+deep+deep131072 (prompt 300 AND 131008) widths 0,3,5,7; spec-mt long+deep+deep131072; live :8088 4-domain x 2-turn x 2-rep greedy, byte-equal outputs across all 13 service arms
verdict: adopted (as the live bundle drafter; stock stays the CLI default)
---

## Evidence

Same architecture, same 54 GGUF tensors, only the weights differ (intuit trained 3 epochs on
open-perfectblend + finance with target-regenerated responses). The conversion is mechanical once the
L-006 6B dim-order lesson is applied: torch `[out, in]` -> GGUF dims `[in, out]`, q8_0 rows out-contiguous,
norms/bias/fuse f32, and the chain-head trio (markov_w1, joint_proj.weight, dspark_hidden_out.weight) kept
raw BF16 exactly like the stock file; metadata mirrors stock (`dflash.*`, target_layers [5,23,41,48],
swa pattern [T,F,T]).

Head-to-head (W=3 unless noted, ms/step + accept, RX 6900 XT, balanced KV, 1088 pages):

| workload                | stock W3          | intuit W3         |
|-------------------------|-------------------|-------------------|
| long.tokens prompt 300  | 14.2 / 40.2 %     | 15.2 / 38.7 %     |
| deep.tokens depth 12k   | 14.5 / 45.2 %     | 15.1 / 41.4 %     |
| live :8088 chat T1      | 63.7 tok/s / 54.9 % | **69.5 / 61.7 %** |
| live :8088 chat T2      | 76.1 tok/s        | **79.3 tok/s**    |

The split is workload, not engine: the stock drafter is tuned to the target's raw continuation distribution
(document/code corpora), the intuit drafter to instruction chat (its HF README: 2.98x vs 2.67x on
MT-Bench/GSM8K/HumanEval/finance). The deployed workload is chat, so intuit wins the bundle; the corpus
loss (40.2 -> 38.7 % accept) costs only offline corpus runs.

W ordering is identical for both drafters (W=3 > W=5 > W=7 on every live domain); the W=7 accept
(31.8 % stock / 37.8 % intuit) never pays back the 3 extra chain head mat-vecs.
