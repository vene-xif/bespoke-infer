---
task: Wave E — cherry gfx1030 prefill qkvr: 4-row workgroups + KV=0 grid.y 64 -> 48 head trim (`CHERRY_PF_QKVR_OPT`, replay bit 25)
platform: gfx1030
stage: refine
state: launch-bound (hypothesis: 16 no-op K/V workgroups plus one row per WG; unmeasured on the card)
action: Remap heads 24..47 onto R heads 40..63 when KV=0 and gl_NumWorkGroups.y == 48, move the emu tail body under `if (live)` after the existing uniform barrier, OR 4-row rows into `qkvr_rows` for spec != 2, dispatch gy = 48 only when conv_kv_fused owns K/V, add a strict default-0 toggle plus replay bit 25, and extend the `qkvr_rows` selftest to a 30-case geometry/emu matrix.
compiled: yes (98/98 .comp files glslc -O --target-env=vulkan1.3 -Iengine/shaders + spirv-val --target-env vulkan1.3 --scalar-block-layout; cargo build --release --bin cherry-inkling2-vulkan, 0 warnings)
correct: unknown (GPU selftest not run here; 34/34 host tests green)
tolerance: 0 raw u32 word diffs on q/k/v/r between every geometry and the reference; K/V buffers must stay bit-identical to input under KV=0
latency_ms: unknown (owner paired ABBA pending; target qkvr -8 ms or better)
speedup_vs_baseline: unknown
verifier: 98/98 glslc+spirv-val, cargo build --release --bin cherry-inkling2-vulkan, cargo test --release -p bespoke-cherry-inkling2 (34/34), selftest --filter qkvr_rows (30 cases, not executed here), spec-check --widths 0,1,2,3,4,7, RADV_DEBUG=shaderstats,nocache, paired ABBA bench-ram 32768
verdict: inconclusive (strict default 0 until the owner's GPU gate; no default flipped)
---

**Evidence (static, 2026-12-02):** the remap sits immediately after `uint head = gl_WorkGroupID.y` and is gated by `KV == 0u && gl_NumWorkGroups.y == 48u`, so a legacy gy=64 dispatch keeps heads 40..63 untouched. `barrier()` stays in the workgroup-uniform `if (p.emu != 0u)` branch; the OOB fix is `if (live) { … }` *after* the barrier, closing before the block's `}`. No early return before any barrier was introduced. The push stays 88 B, the pipe spec stays `[KV, 64*qrows]`, and no spec constant or push word was added. `CHERRY_PF_QKVR_OPT` parses only 0/1 (unset = 0); it ORs into `qkvr_rows` only for `spec != 2`, and `qkvr_trim_arm` additionally requires `pf_visit && conv_kv_fuse_arm`. The arm bit is 25, included in the rec_n-masked `TIER2_ARMS`, so a cached CB cannot mix grid shapes. `spec 2` remains 1 row / gy=64 with bit 25 clear (whatever `CHERRY_QKVR_4ROW` says).

**Why it should work:** under `conv_kv_fused` the K/V heads 24..39 are dead work; a 48-row grid remaps those 16 workgroups onto the R heads they were skipping, removing ~25 % of qkvr's workgroups without changing any written word. The 4-row form keeps one 64-lane subgroup per row, so `subgroupAdd` equals the old `wg_sum`. Shaderstats (VGPR <= 32, 0 spills/scratch/LDS), bit-exact selftest and owner ABBA still decide.

**When to apply:** wave64/RDNA2 prefill visits with plain `spec != 2` and `conv_kv_fused` owning K/V, only after the GPU matrix, shaderstats, spec-check and paired ABBA pass. `CHERRY_PF_QKVR_OPT=1` then arms it; `=0` restores the exact HEAD dispatch and shader path.

**When not to apply:** decode, spec=2 verify, emu, profile mode, non-wave64 cards, or any dispatch where `conv_kv_fused` does not own K/V. A future KV=0 dispatch with gy=48 remaps by shader contract; the engine must not set gy=48 outside `qkvr_trim_arm`.

**Selftest matrix:** n 2/4/5 x KV 1/0 x rot 0/1/2/4/6 x emu 0/1 = 30 cases; each compares raw u32 words for A (256/64), B (64/48), A+B (256/48), plus a grid-guard control (256/64) and K/V-untouched checks under KV=0. Non-vacuity: per-head Q/R clips change bits, head inputs are distinct, and n=5 + 4 rows + emu=1 exercises the guarded tail. Manual negative control (not committed): deleting the remap line makes the B case fail with R heads 40..63 still raw. The guard term alone is not a useful negative control: at gy=48 the remap is identical with or without it.

**Pending GPU evidence:** no shaderstats table, A/B pair or end-to-end logit parity was measured in this pass; those numbers must be appended here before any default flip.
