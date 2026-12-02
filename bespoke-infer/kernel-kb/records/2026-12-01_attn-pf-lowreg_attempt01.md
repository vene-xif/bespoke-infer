---
task: cherry-inkling2 attn_pf prefill attention, 21-row tile x 8 KV heads, KB=16, RT=21; gfx1030 (RX 6900 XT). Wave B: move per-query relb vectors and staged relb rows into LDS behind specialization id 6 (0=HEAD, 1=inline bias, 2=Tb kept with LDS operands).
platform: gfx1030
stage: refine
state: unknown (memory-bound hypothesis from the relb traffic model; no GPU profile in this pass)
action: Add LOWREG spec id 6 plus a 520-vec4 LDS table; write RQ once per segment (sl == 0) and stage <=36 relb rows per kb block; add one barrier after RB staging for the variant-2 bias phase; wire a strict opt-in env knob, replay bit 23, the f32+KVarN clamp and a 7-word pspec; replace the vacuous selftest with non-zero r/sink/relb and to_bits() cross-arm identity at n=3 and n=8.
compiled: yes (98/98 .comp files glslc -O --target-env=vulkan1.3 -Iengine/shaders + spirv-val --target-env vulkan1.3 --scalar-block-layout; cargo build --release --bin cherry-inkling2-vulkan)
correct: yes (both arms bitwise exact vs HEAD; KL 0.000000)
tolerance: 0 bit diffs across LOWREG 0/1/2 on every word of every part slot (to_bits()); CPU mirror rel 1e-3 (m, l) / 2e-3 (acc), same tolerance as the HEAD pf_case
latency_ms: LOWREG=2 attn_pf 279.09 vs 272.16 ms HEAD (+6.93); LOWREG=1 334.89 vs 272.16 ms (+62.73); whole run 1.97 / 2.03 vs 1.96 s
speedup_vs_baseline: 0.975 (LOWREG=2), 0.813 (LOWREG=1) on attn_pf — both regress
verifier: glslc + spirv-val (98 shaders), cargo build --release --bin cherry-inkling2-vulkan, cargo test --release -p bespoke-cherry-inkling2 (35 passed); owner GPU gate: selftest --filter attn_pf (all three arms, n=3 and n=8), spec-check CHERRY_ATTN_PF_LOWREG=0/2, paired ABBA 4096 tok (bitwise exact, KL 0.000000)
verdict: rejected (GPU A/B regression at both LOWREG=1 and =2; code reverted cleanly, spec id 6 and replay bit 23 free)
---

**Evidence (static, 2026-12-02):** 98/98 shaders compile and validate; release build succeeds;
35/35 unit tests pass, including the CPU mutation-control test that proves the new bias fixture is
non-vacuous and that a `dlo + 1` staging shift changes a score. `CHERRY_ATTN_PF_LOWREG` parses only
0/1/2 and defaults to 0. Bit 23 is in `TIER2_ARMS`, so the replay key takes it from the recorded
batch size (`rec_n`) exactly like the dispatch's `pf_visit(k)`; `spec == 2` is pinned to HEAD by
`pf_lowreg` and `src32` with `debug_assert`s at both sites. `resolve_pf_lowreg` clamps variant 2 to
variant 1 for f32 + KVarN (34,112 B true / 34,816 B allocated LDS; 2 WGs would need 69,632 B).

**Corrected LDS accounting** (see `hardware/gfx1030/occupancy.md`; +4 B `seg_end` and the dead 16-B
LRL placeholder included; allocation in 1 KiB blocks, RDNA2 64-bank x 4-B layout):

| arm | true B | allocated B | 2 WGs B |
|---|---:|---:|---:|
| HEAD | 16,624 | 17,408 | 34,816 |
| LOWREG=1 | 20,660 | 21,504 | 43,008 |
| LOWREG=2 | 24,912 | 25,600 | 51,200 |
| LOWREG=2 f32 block | 31,056 | 31,744 | 63,488 |
| LOWREG=1 f32 KVarN | 29,844 | 30,720 | 61,440 |
| LOWREG=2 f32 KVarN | 34,128 | 34,816 | 69,632 (clamped) |

**Why it should work:** the arithmetic identity is preserved: both arms compute `acc0` in the same
i/x,y,z,w order and subtract the same sink before adding `d * scale`, so every `part` word should be
bit-identical. Variant 2 replaces 16 LDG.128 with 16 DS_READ.128 and removes 16 persistent VGPRs;
variant 1 removes Tb and 16 global relb rows at the cost of 4x-replicated inline bias FMA per lane.
The one added barrier sits immediately after RB staging and before K/V staging; no barrier is added
inside `t < 160u` (wave64 threads 128..191 straddle that predicate). The `dist - dlo < 40u` guard
plus global fallback turns a broken `pos_last - pos_first <= RT-1` assumption into a slowdown, not
wrong logits.

**When to apply:** only after the GPU gate: shaderstats Pre-Sched <=128 / VGPR <=128 / 0 spills /
0 scratch for every recipe row, cross-arm `to_bits()` identity at n=3 and n=8, spec-check parity,
and >=3 % paired prefill win at 4096 tokens with no 32768 regression. Then flip the code default to
2 (with 1 kept where the clamp applies), keeping `=0` as the opt-out.

**When not to apply:** `spec == 2` verify, decode, f32 + KVarN variant 2 (clamped), or any build
where the extra barrier loses occupancy. The 2-WG ceiling is measured RADV/ACO behaviour on this
toolchain, not a hardware law; `[MEASURED occupancy pending]` applies to the 152-VGPR KVarN claim.

**GPU mutation control (supervisor):** build a throwaway `attn_pf.comp` with `dlo + 1u` in the RB
staging index, run `selftest --filter attn_pf`, require the first-differing-word assert to fire, then
restore the shader and delete the throwaway build. The CPU half of that control already runs in
`cargo test`. No traffic-model row is filed yet: the ms delta and which of the bytes-vs-instructions
models is falsified are GPU measurements, not static conclusions.

## Postscript — owner GPU result (2026-12-02): rejected, reverted cleanly

| arm | attn_pf (ms) | delta vs HEAD | whole run (s) | quality |
|---|---:|---:|---:|---|
| HEAD (`LOWREG=0`) | 272.16 | — | 1.96 | reference |
| `LOWREG=2` (Tb kept with LDS operands) | 279.09 | +6.93 ms | 1.97 | bitwise exact, KL 0.000000 |
| `LOWREG=1` (inline bias, Tb dropped) | 334.89 | +62.73 ms | 2.03 | bitwise exact, KL 0.000000 |

Both arms are numerically correct on the card (0 bit diffs, KL 0.000000), so the static
arithmetic-identity claim holds. The traffic model does not: the shipped scalar path is already
123-127 VGPR / 2 WG/CU, so freeing relb VGPRs buys no extra residency, and the relb reads already
hit the 128 MB Infinity Cache. Staging ~34-35 KiB more per workgroup only adds LDS writes/reads and
one barrier; the small table can no longer pay for itself. Variant 1's 4x-replicated inline bias FMA
accounts for the much larger +62.7 ms.

**Why it failed:** the dead-end hypothesis ("relb traffic is DRAM-bound") was falsified by the
cache residency measurement, not by a correctness bug. No occupancy lever exists at 2 WGs/CU with
123-127 VGPR. Do not retry LDS relb staging on gfx1030. The code was reverted cleanly: spec id 6,
replay bit 23 and the `CHERRY_ATTN_PF_LOWREG` toggle are gone from the shipped engine; a dead-end
row is filed in `kernel-kb/deadends.md`.
