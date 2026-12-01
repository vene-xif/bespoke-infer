---
task: ROI #17a — 4x unroll of the three strided chunk walks in attn_merge.comp / attn_qsa_merge.comp
platform: gfx1030
stage: refine
state: memory-bound
action: Hoisted four GF32 partial loads per lane per unrolled step in the max, exp-weighted-sum and accumulator walks; kept every max/exp/multiply/add in ascending-c order with a scalar tail from the last multiple of 4.
compiled: yes
correct: unknown
tolerance: bitwise (all n*3072 dst f32 bits vs the verbatim pre-change reference shaders)
latency_ms: unknown
speedup_vs_baseline: unknown
verifier: glslc -O --target-env=vulkan1.3 -Iengine/shaders <shader>.comp; spirv-val --target-env vulkan1.3 --scalar-block-layout <shader>.spv; cargo build --release -p cherry-inkling2-vulkan; cargo test -p bespoke-cherry-inkling2; selftest --filter attn_merge (supervisor GPU gate)
verdict: inconclusive
---

**Evidence.** Static gates clean (both candidate and the two test-only `*_ref.comp` shaders compile and validate; release build 0 warnings; 28/28 Rust unit tests). GPU parity fixture added with chunks {0,1,3,4,5,7,16,128,129,512,1024} plus 1200 for attn_merge's scalar fallback, n in {1,4}, rot {0,4}, bg 0/1, wave32 and wave64 pipelines, tie/NaN partials, union and non-union QSA counts. No GPU run in this pass.

**Why it should work / risks.** The first two loops advance `c` by 4*128 (512) and store cm/ce at four distinct lane indices; mloc folds `max(mloc, mc0..3)` strictly in ascending order and lloc adds `valX * eX` in the same order, so NaN and rounding are untouched. The accumulator loop loads four values then adds `A += qX * ce[cX]` in ascending order. No tree fold, no fma reassociation introduced at source level; RADV contraction is caught by the bitwise fixture. `chunks == 0` skips all loads (M=0, L=1, o=0); `chunks > 1024` stays scalar in attn_merge.

**When to apply.** Both dense and QSA merge pipelines on gfx1030 after the GPU bit-parity gate passes; fall back to unroll factor 2 (not wave64) if shaderstats exceeds 64 VGPRs for wave32 or spills appear.

**When not to apply.** If any fixture case differs by one bit: do not relax the test; restore scalar arithmetic order or reduce the unroll factor. The KL path in the spec is not a shortcut.
