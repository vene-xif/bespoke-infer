task: ROI #12 — fused Q8_1 (`x_quant`) epilogue in `rmsnorm.comp` on gfx1030
platform: gfx1030
stage: refine
state: static-gates-only (GPU oracle/A/B owner-pending)
action: Added three opt-in Q8_1 destination addresses to rmsnorm's scalar push (104 + 24 = 128 B) and a 12 KiB LDS row staging array; the existing 256-thread phase-1 strided RMS reduction is untouched. When a triple's xq address is nonzero, the output loop stages the normalized f32 into LDS, then two passes of 4-lanes-per-32-channel-block emit full 40-byte Q8_1 blocks with x_quant.comp's exact max/sum/xor-1/xor-2/round/clamp/pack math. Host wires only the attention-input `rmsnorm_n` in `visit()`; `CHERRY_XQ_FUSE=1` is strict opt-in, default 0.
compiled: yes
correct: GPU byte-compare pending (fixture written; no GPU binary run in this task)
tolerance: bit-identical f32 y (f32::to_bits) AND byte-identical 40-B Q8_1 blocks vs separate rmsnorm(xq=0) + x_quant.comp; 0 mismatches
latency_ms: unknown
speedup_vs_baseline: unknown ([INFERENCE] target -0.25..-0.30 ms/step from the audit's 153 x_quant dispatches; not measured here)
verifier: glslc -O --target-env=vulkan1.3 -Ishaders shaders/rmsnorm.comp; spirv-val --target-env vulkan1.3 --scalar-block-layout; cargo build --release -p cherry-inkling2-vulkan; cargo test -p bespoke-cherry-inkling2; selftest --filter rmsnorm_xq (owner GPU gate)
verdict: inconclusive
---

**Evidence.** Static gates only: `spirv-dis` shows 8 `Round` ext-insts, 4 `OpGroupNonUniformShuffleXor` (widths 1/2) and 0 `OpFma` in the fused epilogue — the same opcode set as `x_quant.comp`. Release build 0 warnings, lib tests green. The new selftest covers n=1/4 × D=2304/3072 × count=1/3 × shared/distinct (16 cases), including zero/negative/tie/large rows and a second submission of the same recorded CB after poisoning y/xq. No GPU command was run by this task.

**Why it should work / risks.** Phase 2 consumes the normalized row from LDS using x_quant's exact 4-lane ownership (`blk=(t>>2)+pass*64`, `part=t&3`), so XOR-1/2 stay inside the 4-lane group: no new subgroup width, no operator reordering, no FMA. One WG-uniform barrier publishes `Y[]`; all-zero xq addresses take the old path with zero extra barriers and zero LDS writes. Shared norms pass `[xq0,0,0]`: only triple 0 writes the shared region; the host still returns `[xq0,xq0,xq0]` to the existing readers. Bounds are checked as byte OFFSETS into `b.xq` (never GPU VAs), and decode keeps the three regions inside `Q4_PF_MAX` so ROI #17b's `o` region cannot be clobbered. `Rec::dispatch`'s existing post-barrier is the single RAW epoch before the L1071 reader group; no new `rec.barrier` was added.

**When to apply.** `CHERRY_XQ_FUSE=1`, D multiple of 32 and <= 3072, batched rmsnorm on the attention-input norms in `visit()` (`rq.is_none()`, not messages, batch_norm on, non-emu/non-prof), and only where `x_quant_pf` or `q4_pf` would have hoisted those norms. The dispatch is outside the reader group, so no in-group writer/reader overlap is introduced.

**When not to apply.** Toggle off (default), `CHERRY_NO_BATCH_NORM=1`, loop-message norms (`ctrl.comp`), the `rq.is_some()` mix_b norm path, post-ctrl/post-FFN norms, prelude embedding norm, final head (norm produced in mix_b, `x_quant` on `b.hg`), `o`/MoE-down/per-GEMM fallbacks. `ctrl_post_w4.comp` and the decode `mix_b` FFN `b.xn` norm are explicit negative findings in `deadends.md` (wrong buffer / 16 channels per WG; zero quantizing consumers). No default flip until paired GPU A/B and 0-diff oracle pass.

**Owner gates before adoption (ground rule 4):** on-card `selftest --filter rmsnorm_xq` (16/16, 0 f32 bit diffs and 0 Q8_1 byte diffs, replay included), `AUX_PROF=1` dispatch drop for `x_quant`, `spec-check` 0,1,3,5,7 at short + 32k (0 mismatches), `spec-mt`, `RADV_DEBUG=shaderstats` 0 spills / 0 scratch / expected 12 KiB LDS, paired fresh-process `bench-ram 32768` A/B with 95 % CI, then ledger row + default flip only if the win clears the adoption threshold.
