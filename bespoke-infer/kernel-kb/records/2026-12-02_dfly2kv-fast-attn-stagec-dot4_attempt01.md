---
task: DFly2-KV stage-B attention (`dfly2kv_attn`, `dfly2kv_merge`), stage-C `dfly2kv_corr` MODE 2, Stage-C slot trimming and draft GEMV dot4 restoration; f16 SWA rings + KVarN full slot 3, 8 draft rows x 24 query heads x 128 dims, gfx1030 / Vulkan 1.3, 256-thread workgroups
platform: gfx1030
stage: refine
state: unknown (owner profiling: stage-B FFN 2.96 ms/round, stage-C corr 2.80 ms/round, all-7-slot Stage C 10.68 ms/round; no shaderstats/nsys in this pass)
action: Dynamic chunk grid `(nch+1, 8, 8/RWG)` for both attention pipes (RWG 1 SWA / 4 QSA, 3*RWG pairs per WG), hoisted f16 ring planes with direct `U4`/`f16_at` loads, `nch = grid.x-1` merge fold, `+31` QSA chunk slack; corr MODE 2 split 4 WGs/head (96 WGs) with hoisted ring geometry, 2-B f16 V loads, one `PR[u]/z` pass and LDS `RR[16]`; Stage-C CB keyed by `w` and recorded only for slots 1..=w; correction GEMV fans ungrouped so `mmv_l_q4` takes the Q8_1 dot4 path; `sampled_pairs` candidate row fixed for DFly2-KV.
compiled: yes (8/8 `dfly2kv_*.comp` glslc -O --target-env=vulkan1.3 -Iengine/shaders + spirv-val --target-env vulkan1.3 --scalar-block-layout; the RWG=4/MODE=1 and DSPLIT=4 specializations validated from a /tmp copy; `cargo build --release -p cherry-inkling2-vulkan` clean, 0 warnings)
correct: unknown (no GPU in this pass; bit-identity argued statement-by-statement below, GPU buffer compare pending)
tolerance: 0 raw u32 diffs on `part[]`, `d.ctx[]`, `dids`/`cand` rows; `spec-check --widths 0,1,2,3,4,7` 0 mismatches
latency_ms: unknown (owner on-card A/B pending)
speedup_vs_baseline: unknown
verifier: 8/8 glslc+spirv-val (plus RWG=4/QSA and DSPLIT=4 copies), `cargo test --release -p bespoke-cherry-inkling2 --lib` 58/58, `cargo build --release -p cherry-inkling2-vulkan`, then owner: `spec-check --widths 0,1,2,3,4,7` at p0 in {0,1,255,256,300,1000,1024,1025,2048,8192}, paired decode ms/step, RADV_DEBUG=shaderstats
verdict: inconclusive (no default flipped; behaviour is bit-identical by construction, speed pending)
---

**Evidence (static).** `dfly2kv_nctx_qsa(kblk,qw) = ceil((4*kblk + qw + 31)/256)`; the shader aligns the
window start down (`kme = (p0-qw) & ~31`), so the old bound was up to one chunk short at
`(4*kblk+qw) % 256 > 225`. `dfly2kv_nch_qsa` bounds `4*min(kblk,ncand) + (p0-kme)` with
`ncand = kme/4` under `CHERRY_QSA_EXCLUDE_QW` (qsa_sel.comp's own `ncand`) and `p0/4` otherwise; both are
upper bounds on `nsel`. SWA bound is `ceil(min(p0,1023)/256)`. Host writes `ctl[5]/[6] = nch` and
`dtick[8]/[12] = nch+1`; merge folds `nch = grid.x-1` and never reads an unwritten chunk (removed chunks
were `(-1e30, 0, 0)`, the exact fold identity). `p0=300` gives a `3x8x2` QSA / `3x8x8` SWA grid instead of
`21x8` / `5x8`; full depth is unchanged.

**Bit-identity.** No sum is re-associated: every `pp` pair keeps its own score/V chain in one thread and the
same ascending key order; WGs only partition the disjoint pair set (attention) or the disjoint output-dim
set (corr). The f16 fast paths load the same bytes as `kv_row8`'s fmt-7 arm (`f16_unpack8(U4(data+l*16))[e]`
= `f16_at(data+2*d)`). `PR[u]/z` is the identical f32 division, hoisted once. The 4-key V unroll keeps four
separate `acc +=` statements in ascending `u`.

**Stage-C trimming.** Correction slot `s` attends `blk_k/v[0..=s]` and slots run ascending, so recording
only `1..=w` preserves every executed slot's inputs; W=1 pays one slot instead of seven. The CB cache key
becomes `(w, flag)` so each width replays its own recording.

**dot4.** `mmv_l_q4` sets `xq = 0` inside `group_begin_t`, which drops the Q8_1 dot4 kernel for every
grouped GEMV. Ungrouping the correction fans restores it for the Q8_0 correction linears; the IQ4_NL
backbone FFN has no dot4 kernel, so its group is kept (decided from `Tensor.fmt`, boot-stable).

**When to apply.** The shipped `--dynamic high` recipe (IQ4_NL backbone, Q8_0 MTP/correction) on gfx1030
with QSA on the target. **When not:** any target without the SWA/full/SWA slot triple (the existing
`write_draft_ctl` ensure already rejects it) or a QSA-less target.
