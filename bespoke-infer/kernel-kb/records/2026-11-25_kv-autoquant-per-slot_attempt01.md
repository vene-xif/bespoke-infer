---
task: cherry Inkling 2 Mini per-slot KV AutoQuant (L-008) - uniform screening of the L-007 block
formats, 18-axis one-slot-at-a-time (K,V)-separate sensitivity sweep over the 8 full pool slots +
the 40 SWA rings, byte-knapsack + on-device coordinate refit to three named recipes, held-out
generalization, DSpark acceptance and 250k depth gates; RX 6900 XT
platform: gfx1030
stage: measured
state: memory-bound (decode KV read path at depth); search runs prefill-launch-bound (chunk-64 dumps)
action: built tools/kv_autoquant.py (forward + paired per-position KL/dNLL/top1 vs a kept bf16-KV
reference, dump deleted after scoring) + sweep/knapsack/gate scripts; measured the chunk-order noise
floor, screened 12 uniform configs, ran 162 one-axis runs, solved and refit 3 recipes on-device,
re-checked KVarN with rotation and gauge renormalization
compiled: yes
correct: yes (recipes ship as KvCfg shorthands; engine gates G1-G4 + spec-check in LOG L-008)
tolerance: KL vs same-engine bf16-KV reference (chunk-64); chunk-order noise floor measured ~0
(engine KV is chunk-invariant); golden KL gates as L-007
latency_ms: 22.1 (balanced) / 21.2 (compact) / 25.2 (near-lossless) vs k6v6 23.4 - ms/step 1 seq at 250k depth
speedup_vs_baseline: balanced 1.06x at 250k with -14 % KV bytes and better KL vs k6v6; compact 1.10x, -31 % bytes
verifier: tools/kv_autoquant.py + tools/kv_knapsack.py + tools/k2_gate.sh + tools/k3_gate.sh;
cherry-inkling2-vulkan selftest / forward+cmp_logits.py / multi-check / decode-check / state-check / spec-check
verdict: adopted
---

## Evidence

Noise floor first (K1 rule): this engine's KV is prefill-chunk-invariant (L-005 spec-verify
bit-invariance), so bf16-KV @ chunk 64 vs 32 vs 64 gives **KL exactly 0.0000** - paired KL vs a
bf16-KV reference dump is a clean signal, no floor subtraction needed. (The plan's
"chunk 512 reference" is impossible with full-logit dumps: `NOUT=64` caps outputs per batch,
so every run here uses chunk 64; uniform 512-chunk dumps would need --last-only.)

Uniform screening (long.tokens 3462 tok, chunk 64, KL vs bf16-KV; winner rotation per format):

| fmt | rot | bytes/token | KL | dNLL | top1 |
|---|---|---|---|---|---|
| q8_0 | auto(0) | 17,408 | 0.00402 | +0.0013 | 97.23 % |
| q6_0 | 1 | 13,312 | 0.00510 | +0.0052 | 96.74 % |
| q5_0 | 1 | 11,264 | 0.00749 | +0.0003 | 95.61 % |
| q4_1 | 1 | 10,240 | 0.01202 | +0.0018 | 95.06 % |
| q4_0 | 1 | 9,216 | 0.01603 | +0.0128 | 94.66 % |
| iq4_nl | 1 | 9,216 | 0.01501 | +0.0087 | 94.97 % |

`q6_0/q5_0/q4_1/q4_0` rot=0 is clearly worse (q4_0 0.02719 vs 0.01603); `iq4_nl` ties q4_0 on
KL/bytes but is +49 % ms/step at 250k (L-007: LUT decode compute-bound) - excluded (dominated).

The 18-axis sweep (one slot side quantized, everything else bf16) - **the first pass was wrong**:
running the axes with `CHERRY_KV_ROT=1` (the per-format winning rotation) applies the GLOBAL
override mask 7 to *every* visit, i.e. it also Hadamard-rotates the bf16 slots' scratch rows;
bf16-store-after-rotation re-rounds ~0.3 % of every channel and adds a flat ~0.003 KL floor that
erased the real per-slot structure (all axes read ~0.0032). Re-ran with the rotation mask left to
the engine's auto per-slot rule: the floor disappeared (bf16 slot axis KL 3e-6) and the true
sensitivity profile appeared. Rerun cost 72 forward runs; the q8_0 axes (rot=0) were clean.

Clean sensitivity table (KL vs bf16, quantized axis only; q6_0 / q4_0 columns):

axis      | q6_0 K | q6_0 V | q4_0 K | q4_0 V
---|---|---|---|---
slot 0 | 0.00338 | 0.00316 | 0.00486 | 0.00397
slot 1 | 0.00199 | 0.00170 | 0.00342 | 0.00261
slot 2 | 0.00088 | 0.00073 | 0.00206 | 0.00147
slot 3 | 0.00004 | 0.00001 | 0.00070 | 0.00015
slot 4 | 0.00064 | 0.00038 | 0.00149 | 0.00082
slot 5 | 0.00020 | 0.00015 | 0.00060 | 0.00040
slot 6 | 0.00015 | 0.00008 | 0.00068 | 0.00025
slot 7 | 0.00005 | 0.00003 | 0.00047 | 0.00014
SWA rings | 0.00419 | 0.00461 | 0.00819 | 0.01055

Structure: **slot 0 and the SWA rings are the two dominant axes** (slot 0 alone ~2/3 of the
uniform q6_0 KL; SWA V at q4_0 alone exceeds the whole uniform q4_0 budget), slot 3 is almost
free, K slightly more sensitive than V. KL is strongly sub-additive: uniform KL / axis-sum is
0.23-0.37 per format (and ~0.24 for the chosen mixed recipes) - bit-knapsacks on raw axis sums
are far too pessimistic; price axes with alpha-scaled KL, then verify/refit on the device.

Device-verified Pareto points (long; every row measured):

| config | bpt | KL | dNLL | top1 |
|---|---|---|---|---|
| q8_0 | 17,408 | 0.00402 | +0.0013 | 97.23 % |
| nl6 = q8_0:q6_0 x8; swa q8_0 | 15,360 | 0.00426 | -0.0001 | 96.85 % |
| k6v6 | 13,312 | 0.00510 | +0.0052 | 96.74 % |
| rl.b = balanced | 11,456 | 0.00498 | +0.0018 | 96.88 % |
| k5v5 | 11,264 | 0.00749 | +0.0003 | 95.61 % |
| com.e = compact | 9,216 | 0.01090 | +0.0045 | 95.00 % |
| k4v4 | 9,216 | 0.01603 | +0.0128 | 94.66 % |

Refit rounds: the DP near-lossless/compact solutions (13,888 B/tok; 9,216 + SWA q4_0) were
dominated on the device (0.00509; 0.01603) - the SWA V ring must stay >= q5_0 and SWA at q8_0
pays for the cheap full slots. CHERRY_KV_TAIL {0,128,256}: byte-identical logits with block
formats (tail is KVarN-seal plumbing only, engine warns "tail unused") - no tail lever for
block recipes; a recent-window in front of the pool would have to be built, recorded here.

Named recipes shipped (KvCfg::from_env + configs/kv-recipes/):
- near-lossless `full=q8_0:q6_0 x8;swa=q8_0:q8_0` - 15,360 B/tok (-12 % vs q8_0), KL 0.00426 long /
  0.00514 heldout, dNLL ~0 (below k8v8 on both corpora)
- balanced `q6_0:q6_0 x3, q5_0:q4_0, q5_0:q5_0, q5_0:q4_0, q5_0:q4_0, q4_1:q4_0;swa=q8_0:q8_0`
  - 11,456 B/tok (-14 % vs k6v6), KL 0.00498 long / 0.00661 heldout (better than k6v6 on both)
- compact `q4_0 x8;swa=q5_0:q5_0` - 9,216 B/tok (-31 % vs k6v6), KL 0.01090 long, top-1 95.0 %

## KVarN re-check (user question, L-007 deadend01)

Why t256/t128/t1040 gave identical KL on 181-token short.tokens: `seal_after` seals **every tile
fully covered by committed positions** (`hi = (pos0+nres)/128*128`, engine.rs), independent of
tail_cap - on 181 tokens tile 0 (positions 0..127) is always sealed, tail only stages the
unsealed suffix; the tail ring is not a "wait until context exceeds it" mechanism. No plumbing
bug: identical sealed-tile sets = identical logits.
Re-test with Hadamard rotation ON (`CHERRY_KV_ROT=7`) and with Sinkhorn gauge renormalization
before the f16 axis casts (`CHERRY_KV_GAUGE=1`, new in kvarn_seal.comp): kvarn6 t256 long KL vs
bf16-KV = 0.1039 (r0/g0), 0.1050 (r0/g1), 0.1055 (r7/g0), 0.1046 (r7/g1); ppl 8.56-8.57 vs 7.79.
Neither fix moves the plateau - the failure mechanism stays the one deadend01 identified:
min/max affine pricing over 128-token columns clips the bulk of outlier channels into one step,
and rotation (tested this time, contrary to the deadend's reopen-if) does not shrink tile
range/RMS enough. **KVarN remains rejected**; the gauge toggle stays in the shader (off by
default) as the measured artifact.

## Why it works

Quantizing per slot with the rotation the format actually wants (auto mask) and paying
full price only on the two dominant axes (slot 0, SWA V) buys the whole byte saving:
the nibble formats are free on slots 3-8 where the sweep says the logits barely look.

## When to apply

Per-model KV precision: noise-floor -> uniform screen -> per-axis sweep with the auto per-slot
transform -> alpha-knapsack -> device verify + coordinate refit. Re-measure the noise floor per
engine; a chunk-invariant engine makes paired KL exact.

## When not to apply

Never sweep mixed formats with a global transform override (CHERRY_KV_ROT=1 on a mostly-bf16
card re-rounds the bf16 slots and fabricates a flat KL floor ~0.003). Do not trust summed
per-axis KL: sub-additive by ~4x. CHERRY_KV_TAIL is a KVarN-only knob; with block formats it
is a verified no-op. iq4_nl stays excluded at depth (LUT decode compute-bound on gfx1030).
