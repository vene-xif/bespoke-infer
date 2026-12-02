---
task: DFly2-KV draft on gfx1030; fix Q8_0 weight decode (Tensor.fmt 2 vs GGUF 8) and replace one-WG draft GEMVs (MTP 4608x2304, wo_ud 3072x2304, 9 correction projections up to 4608x8192) with native multi-CU mmv/ew kernels
platform: gfx1030
stage: refine
state: launch-bound (owner diagnosis: up to 8192x4608 GEMVs on 1 of 80 CUs -> 1370 ms/step draft)
action: corrected df_wget format ids and split MTP/merge/correction shaders into staging-epilogue modes around ko.mmv/k8.mmv/k8.ew/dspark_act; correction attention now dispatches 24 workgroups, one per query head, with per-WG LDS staging
compiled: yes
correct: unknown
tolerance: owner's pre-fix run had 0/128 spec-check mismatches; post-fix spec-check not yet run (no GPU in this pass)
latency_ms: unknown
speedup_vs_baseline: unknown (baseline owner-reported 1370 ms/step draft)
verifier: glslc -O --target-env=vulkan1.3 -Iengine/shaders + spirv-val --target-env vulkan1.3 --scalar-block-layout (3/3 changed shaders); cargo test --release -p bespoke-cherry-inkling2 --lib (58/58); cargo build --release -p cherry-inkling2-vulkan; CPU-only cherry-inkling2-vulkan --model <target> selftest --filter dfly2kv
verdict: inconclusive
---

**Evidence.** All three changed shaders compile and validate. The release lib tests (58/58) and the
release binary build are clean; the CPU-only drafter fixture still reports 71 tensors / 3 layers /
64 KiB scratch / 0 B draft state. Owner's card run before this change: 0 GPU faults, 0/128
spec-check mismatches, 0.0 % acceptance, 1370 ms/step draft. No post-change GPU measurement was
made in this pass.

**Why it should work.** `df_wget` previously tested `fmt == 8` for Q8_0 while `Tensor.fmt` encodes
Q8_0 as 2 and IQ4_NL as 10 (model.rs::fmt_of); every Q8_0 MTP and correction weight was therefore
read with the IQ4_NL block stride/decoder. The fix uses the engine's real format ids. Separately,
the platform's mmv kernels tile output rows across workgroups; routing all 12 former in-shader
GEMVs through `ko.mmv`/`k8.mmv` (n=1 or 8, tick from otick/dtick) replaces one-CU serial dot loops
with the engine's tuned multi-CU path, and the 24-head correction attention now uses one WG per
head with `QS[128]`/`PR[1024]` per-WG LDS instead of a single `DF_QH*DF_RE` shared staging row.
Stage B qk writes clipped q into `Draft.q` so `d.qraw`/`d.rraw` remain the raw mmv outputs that
correction MODE 2 scales and clips (no double application).

**When to apply.** Only with the DFly2-KV drafter GGUF on the target qsa chain, with `otick[0]=otick[2]=1`
written every round (`engine.rs::write_draft_ctl`) and the existing 35-word boot-stable descriptor
table. All per-tick values remain in ctl/dtick/sel_ctl/desc; the replay key is unchanged.

**When not to apply.** Do not claim acceptance or speed improvement from this record. The owner
must re-run `spec-check --widths 0,1,3,7` (0 mismatches required), the 15-prompt acceptance A/B and
a paired draft-time A/B against the 1370 ms/step baseline; if acceptance stays 0 % after the format
fix, investigate the correction numerics on card before any further kernel tuning.
