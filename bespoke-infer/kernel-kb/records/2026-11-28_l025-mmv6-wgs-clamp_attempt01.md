---
task: mmv6 decode WAVES floor (CHERRY_DENSE_WGS_MIN 80/160) on q/o/attn_gate and NVFP4 MoE down, gfx1030 batch-1 decode
platform: gfx1030
stage: refine
state: unknown
action: lower tuned mmv6 WAVES until the grid reaches a minimum workgroup count, keeping the 3000/3100 codebook class
compiled: yes
correct: yes
tolerance: bitwise (forward f32 compare + spec-check 0 mismatches)
latency_ms: 14.9 -> 15.3 ms per decode step at 0 tokens (net loss; q alone 1.98 -> 1.67)
speedup_vs_baseline: 0.97 (rejected)
verifier: AUX_PROF=1 bench-depth --depths 0,32768 --seqs 1 --steps 24, 3 interleaved runs per arm; spec-check widths 0,3; forward bitwise
verdict: rejected
---

**Evidence.** Tune cache v19 picks `3008` for q/attn_gate (m=3072) and `3004` for o (m=2304), giving 48 / 72
workgroups on 80 CUs. `mmv6_min_wgs` lowers WAVES to reach 160 WGs; q drops 1.98 -> 1.67 ms/step but
attn_gate rises 0.13 -> 0.59 and o 1.00 -> 1.02. Whole-step 15.0 -> 15.3 (depth 0), 16.8 -> 17.0 (32k); GPU
sum 12.71 -> 12.92 / 14.14 -> 14.35. Restricting the clamp to q by shape did not help (gate shares m=3072);
restricting by label still left the whole-step loss. The MoE pair-multiplied grid change (down 144 -> 288 WGs)
was within noise. `CHERRY_DENSE_WGS_MIN` stays 0.

**Why it failed.** Row reassignment is bit-exact (verified), but WGs redundantly stage `x` and the codebook
(`XP[G*17]` ~9.8 KB/WG). For these cache-resident dense tensors the extra staging and occupancy cost exceeds
the CU-fill benefit; the per-stage q win does not survive in the serialized command buffer.

**When to apply.** Reopen only with a staged-x sharing scheme across waves (one x stage per workgroup, not per
wave) or a tensor measured to be DRAM-bound at fewer than 80 WGs. Do not adopt on a single stage's AUX_PROF delta.

**When not to apply.** Cache-hot RDNA2 dense tensors, or any cell whose whole-step median is neutral/slower.
