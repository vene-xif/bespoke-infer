---
task: ROI #20 Task A — fold qkvr's K clip (+ rot&2 Hadamard) and V rmsnorm (+ rot&4 Hadamard) into conv_kv_fused.comp on gfx1030; C=1024 K/V rows, 64 lanes per head
platform: gfx1030
stage: draft
state: launch-bound (96 qkvr + reltab dispatches and their barrier epochs per decode step are the targeted cost; no GPU timing in this task)
action: Retile conv_kv_fused to 64 lanes covering one 128-dim head (grid.x = 2 * C.div_ceil(128) = 16), keep both conv dims in registers from conv_out and apply qkvr's verbatim clip_head / fwht / rmsnorm math behind a WG-uniform kv push word
compiled: yes
correct: unknown
tolerance: 0 bit differences in k, v, conv state and L-006 history (new selftest --filter conv_kv_rope)
latency_ms: unknown
speedup_vs_baseline: unknown
verifier: glslc -O --target-env=vulkan1.3 -Ishaders + spirv-val --target-env vulkan1.3 --scalar-block-layout; cargo build --release; cargo test --lib; GPU selftest / paired bench-ram pending owner
verdict: inconclusive
---

**Evidence.** `conv_kv_fused.comp` now maps lane `t` to dims `t` and `t+64` of one head (exact qkvr partition), and `conv_row` keeps `(x0,x1)` in registers from `conv_out` — no store-then-reload of `y` and no intra-row RAW hazard. `clip_k` reproduces qkvr `clip_head(nd=128, usesc=false, mul=1.0)` expression for expression (`ss += x*x`, `wg_sum`, `sqrt(ss)+1e-6`, `clamp(thr/nrm,0,1)`, `vals*f*1.0`); `rms_v` reproduces the V arm's `wg_sum(x0*x0+x1*x1)`, `1/sqrt(ss/128+eps)`; `fwht` is qkvr's XOR-shuffle butterfly with the same 1/sqrt(128) constant. Push grows 128 -> 144 B (`kv`, `rot`, `thr`, `eps`) with host `assert_eq!(len,144)` and a <= 256 B assert. Mode 1 and `commit`/`capture` are untouched. qkvr gains a clean `constant_id = 0` `KV = 1u` spec constant that only kills heads 24..39 when explicitly specialized to 0; every unfused engine dispatch passes `[1]`. `glslc`+`spirv-val` green on `conv_kv_fused.comp` and `qkvr.comp`; release build 0 warnings; lib tests 31/31. New `selftest --filter conv_kv_rope` compares kv=1 against kv=0 + qkvr across hd=0/128, modes 0/2 and rot=0/2/4/6 (not yet run — no GPU binary in this task).

**Why it worked or failed.** The clip and Hadamard reductions are position-independent once the lane partition matches qkvr's, so the same expression shape on registers is bit-identical on RADV (the mmv6_proj_uber / mix-a-conv lesson: do not change FMA shape or grouping). Keeping `(x0,x1)` in registers removes the store→load epoch inside a row; the state/history paths still read `xin`/`past` only, so row order is unchanged. Not measured here: the launch/barrier saving still needs the owner's GPU gates.

**When to apply.** Only for decode/verify visits that also take the attn3 QB+TAB arm (`afuse`): `CHERRY_CONV_KV_ROPE=1 AND CHERRY_ATTN3_QB=1`, non-emu, non-prefill, no `AUX_NO_ATTN3`, and not a QSA-armed full slot. All 40 SWA visits and non-QSA full visits qualify under `--qsa`. `kv=0` keeps the old kernel bit-for-bit and leaves qkvr intact.

**When not to apply.** Prefill / attn_pf / attn2 / emu / QSA full layers: they need qkvr's Q+R arms and the standalone reltab table. Never flip the default ON before the owner's 0-bit-diff selftest, `shaderstats` (0 spills / 0 scratch), spec-check and paired `bench-ram 32768` A/B win ≥ +1 %.
