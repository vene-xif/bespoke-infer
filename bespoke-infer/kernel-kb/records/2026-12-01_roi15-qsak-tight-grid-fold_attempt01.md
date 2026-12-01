---
task: ROI #15 — tight replay-safe qsa_k grids ceil(nb/4) and QKB=4 KBf+KT fold, gfx1030 / gfx1030 do not run here
platform: gfx1030
stage: refine
state: unknown (no GPU measurement in this task)
action: replace the (8,(n/4+3)*2,8) KBs slack grid with (8,ceil(nb/4),8), and fold the standalone (8,1,1) KT append into KBf as QKB=4 (wy==0 only)
compiled: yes (glslc -O --target-env=vulkan1.3 + spirv-val --target-env vulkan1.3 --scalar-block-layout on qsa_k and qsa_union/_8)
correct: unknown (host byte-equality selftest written; no GPU selftest / ckpt / spec-check run)
tolerance: exact byte comparison of kc f16 and kt f32; CPU key oracle maxabs 1e-2 retained
latency_ms: unknown (grid arithmetic: KBs 384 -> 64 WGs at n=2; 8 dispatches/barriers per step removed by the fold)
speedup_vs_baseline: unknown
verdict: inconclusive (static gates only, CHERRY_QSA_KB_GRID=0 and CHERRY_QSA_KB_FOLD=0)
---

**Evidence.** Grids derive from `k.n`, the RECORDED batch bucket, never `tick_n` at replay; completed
blocks per run are `floor((pos0+nseq)/4) - floor(pos0/4) <= ceil(n/4)`, so the tight bound drops no
block. `SLICES` stays `const uint SLICES = 8u` (the shader hardcodes 288 dims/slice and qsa.rs sizes
kps for 8); no slices knob was added. QKB=4 runs the exact old QKB=0 `r0` tail loop under
`gl_WorkGroupID.y == 0u`, then the unchanged KBf epilogue; `red[]` and `kc` remain per-WG/disjoint,
so no extra barrier is required. The non-sliced prefill path (QKB=1 + QKB=0) is untouched by folding.
Host toggles are boot-time strict 0/1, both default 0. Selftest adds `nseq 1..=8 × pos0%4 0..=3`
legacy-vs-tight and tight-vs-folded byte-equality cases (including zero-completed-block KT-only),
plus a two-run tick with an absent run checked for no foreign tail writes. Build 0 warnings;
28/28 unit tests.

**Why it worked or failed.** The old grid was (n/4+3)×2 blocks over 8 slices; at n=2 that launches
384 WGs with at most 1 completed block, so most WGs exit immediately. The fold removes 8 separate
KT dispatches and their barrier epochs per decode step. Neither change reorders the k dot, the
RMS/f16 pack, or the `prev_vd`/Cv KVarN state; the only new writes are the same tail bytes in a
different workgroup.

**When to apply.** Decode/verify `qsa_k` visits with the recorded `nb` known; after paired A/B
confirms the grid and fold gains and `spec-check` / `ckpt` are byte-identical.

**When not to apply.** Any grid derived from live `tick_n` in a replayed CB; non-sliced prefill
fold; slices other than 8 without the full KL/0-64 gate (288 dims/slice and kps sizing are fixed).
