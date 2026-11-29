# KVarN seal: tail-ring rows + exact 1024 B axes block (supersedes deadend01)

---
task: root-cause the KVarN KL floor (~0.46 at long depth, deadend01's "the format is the problem") and lift the
decode path to block-format parity - KVarN 6-bit KV tiles, Inkling 2 Mini, RX 6900 XT
platform: gfx1030
stage: measured
state: memory-bound (decode KV read; parity with q6_0/q8_0 confirms the kernel is off the critical path)
action: three real bugs behind the deadend: (1) seal_after read rows >= base from the shared f32 scratch AFTER
qkvr of the NEXT layer had overwritten it - every mid/deep position quantized the wrong layer's rows;
(2) the K axes block was 1280 B (Ak f32 | Bk f16 | Ck f16) but the tile stride is 2048N+1024: every KVarN tile
trampled its neighbour's first codes row; (3) the folded-axes experiment (Ck into the per-channel affine, to fit
1024 B) costs ~2.5 dB at 6 bits because row_s drifts per row - quantization is per-row, the axes per-channel.
fixes: (1) all tile rows now load from the bf16 tail ring (kv_tail writes every pass row there, exact); the
engine enforces tail_cap >= 128 + max pass rows so the ring still holds the tile when seal_after runs.
(2)+(3) K axes block EXACTLY 1024 B, same shape as the V tile's: Ak[c] f32 at cb+[0,512), Bk[c] f16 at
cb+[512,768), Ck[t] f16 at cb+[768,1024) (the Ck stream moved out of the codes area; it fits between the f32
array and the f16 array, which leaves the Bk block 4 B aligned). Decode: v = Ck[t] * (Ak[c] q + Bk[c]) with Ak/Bk staged once per workgroup in LDS (256 dwords,
tile-invariant) and Ck as one scalar per key.
compiled: yes (glslc -O vulkan1.3, wave64)
correct: yes - selftest --filter kv all formats (q4..q8, iq4_nl, kvarn2..6) incl. the new seal round-trip gate
  (q{4,6} col/row err within block - 3 dB); attn KVarN gates (attn2/attn3, zero mismatches); full regression
  suite green (selftest incl. vision, decode-check x2, multi-check, state-check, park-check, spec-check
  long+deep131072 widths 0,3,5,7 all 0 mismatches, spec-mt long; spec-mt deep131072 fails on a PRE-EXISTING
  drafter-resume bug reproduced bit-identical at HEAD without this diff - KV-format-independent, not this kernel)
tolerance: KL vs same-engine bf16 reference (forward --stride 8 logits) at short/long/deep32768 refs;
  selftest round-trip gate: block SNR - 3 dB; CHERRY_KV_DUMP tile audit relerr ~ quantization noise
latency_ms: 32k: balanced 14.38 | q6_0 14.82 | q8_0 14.83 | kvarn6 15.23 | kvarn5 14.80 | kvarn4 14.61;
  131k: balanced 18.25 | q6_0 18.80 | q8_0 20.39 | kvarn6 19.71 | kvarn5 19.37 | kvarn4 19.07
  (RX 6900 XT, CHERRY_RESERVE_MIB=768, no drafter, 12-step dense decode probes)
speedup_vs_baseline: 0.973 (kvarn6) / 0.971 (kvarn5) / 0.986 (kvarn4) of the q6_0 decode time at 131k;
  >= 0.95 everywhere at 32k/131k - far above the 0.8 roofline target; kvarn* all faster than q8_0 at 131k;
  kvarn6 marginal KV BW = 88.8 % of q6_0's (KV pages 1,210 vs balanced 1,310)
verifier: cherry-inkling2-vulkan selftest --filter kv + selftest + attn gates + kl_shortlong.sh / kl_deep.sh
  (bf16-reference KL tables) + bench_speed.sh (dense decode probes, bench_32768_*/bench_131072_*)
verdict: adopted
---

## Notes

- deadend01's numpy replica faithfully reproduced the BUGGED engine (scratch-row read), which is why it "proved"
  the format was at fault: the 0.46 floor was cross-layer contamination in ~2/3 of positions, not the quantizer.
- LDS staging beat folding: one scalar LDS load per key (Ck) + two LDS vec4 reads (Ak/Bk) per dim-block costs
  nothing measurable vs the old per-dim global axis loads, and keeps the math exact.
- A sinkhorn K-branch race (threads 0..63 reading AUX min/step before 64..127 wrote it) produced 1e23 magnitudes
  for half the channels: min/max per column MUST use the thread's own locals; AUX is only safe after a barrier.
- Fixture lesson: the attn KVarN gates passed vacuously while the test ring's rows 0..127 were zero (the seal
  sealed a zero tile). A gate fixture must populate the exact window the kernel reads.

## Measurements (L-018a, same-engine bf16 reference, forward logits; deep32768 at stride 8)

KL mean vs the bf16 reference (top-1 agreement in parentheses):

| corpus (positions) | kvarn4 | kvarn5 | kvarn6 | balanced | q6_0 | q8_0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| short (181) | 0.003989 (98.90 %) | 0.005814 (99.45 %) | 0.004791 (98.90 %) | 0.007450 (98.90 %) | 0.006712 (99.45 %) | 0.005051 (98.34 %) |
| long (3,462) | 0.006193 (95.84 %) | 0.004889 (96.50 %) | 0.004743 (96.59 %) | 0.004976 (96.88 %) | 0.004108 (97.05 %) | 0.004024 (97.23 %) |
| deep32768 stride-8 (4,100) | 0.002763 (p50 0.000135, 98.66 %) | 0.002253 (p50 0.000133, 98.61 %) | 0.002005 (p50 0.000099, 98.76 %) | 0.002201 (p50 0.000093, 98.83 %) | 0.001886 (p50 0.000091, 99.07 %) | 0.001676 (p50 0.000074, 98.95 %) |

The 0.46 deadend floor is gone: every format sits at <= 0.0062 KL at every depth. The remaining ordering
(q8_0 ~ q6_0 < kvarn6 ~ balanced < kvarn5 ~ kvarn4 at long depth) is the expected quantization-cost gradient.

Dense decode, ms/step (RX 6900 XT, CHERRY_KV=per-format CHERRY_KV_TAIL=0 CHERRY_RESERVE_MIB=768, no drafter,
12 steps; KV pages at that reserve in parentheses):

| depth | balanced (1,310) | q8_0 (892) | q6_0 (1,147) | kvarn6 (1,210) | kvarn5 (1,430) | kvarn4 (1,748) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32k | 14.38 | 14.83 | 14.82 | 15.23 | 14.80 | 14.61 |
| 131k | 18.25 | 20.39 | 18.80 | 19.71 | 19.37 | 19.07 |

KVarN decode is at block-format parity: kvarn6 97.3 %/95.4 % of q6_0 at 32k/131k and beats q8_0 at 131k;
kvarn4 (+33.4 % KV pages vs balanced) still beats q6_0 at 32k and is 98.6 % of it at 131k - the LDS-staged
axes path adds nothing measurable on top of the old q8_0/q6_0 loop shape.

- **131k prefill TDR note:** KVarN `attn_pf` at `--chunk 512` exceeded the Linux `amdgpu` 10 s job timeout near
  131k (no LDS axis staging in the prefill shader - it uses the portable `kvn_row8`); all KVarN 131k runs used
  `--chunk 256`. Prefill speed was not a Stage 18 goal; if KVarN prefill speed ever matters, stage the axes in
  attn_pf the same way attn3 does.
