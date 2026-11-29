---
task: DSpark block attention phase-3 dual parity accumulators and f16 score staging (dspark_attn.comp), gfx1030
platform: gfx1030
stage: refine
state: unknown
action: remove AV[24][128] and ML[48] by computing both key parities in one thread; probe f16 S in a specialization constant
compiled: yes
correct: yes
tolerance: bitwise (forward f32 compare + spec-check 0 mismatches) for the FP32 path; token identity for F16S
latency_ms: neutral (32k W3 13.8 -> 13.8 ms/step); F16S 300-tok W3 15.8 -> 18.7
speedup_vs_baseline: 1.00 (AV removal adopted for LDS/barrier, F16S rejected)
verifier: glslc+spirv-val, selftest --filter dsd/kv, forward bitwise vs baseline, spec-check widths 0,3 at 300 and 32k
verdict: adopted/rejected
---

**Evidence.** The old phase 3 used 256 threads: 128 even-key partials in registers, 128 odd-key partials in
`AV[24][128]`, then a barrier and an add. The rewrite gives threads `t < 128` both parities as
`a_even[24]` / `a_odd[24]`, accumulating even keys ascending then odd keys ascending and adding last — the same
association as before. `forward` output is byte-identical and spec-check reports 0 mismatches. LDS falls from
49,152 to 36,864 B (QS 12 KiB + f32 S 24 KiB) and one barrier disappears. `F16S=1` stores S/S-exponentials in
`float16_t` with unused arrays specialized to size 0: LDS is exactly 24,576 B (2 workgroups/CU), greedy tokens
still match (0 mismatches) but W3 is neutral at 32k and 18 % slower at 300 tokens, so it stays off.

**Why it worked / failed.** Removing AV is free occupancy with no arithmetic change; the residual f32 S tile is
the 24 KiB floor for a 256-key chunk. f16 halves that tile but the drafter attention is a small fraction of a
verify round, so the extra conversions buy no wall time on this card.

**When to apply.** Take the dual-parity AV removal on any gfx1030 variant of this kernel. Reopen F16S only if a
drafter-bound round appears (attention becomes a measured top-3 stage) or a wider chunk is introduced.

**When not to apply.** Do not change the parity addition order — it breaks the bit-exact gate and flips draft
ids. Do not combine F16S with a claim of bit-exact logits; it changes the draft stream only, not committed tokens.
