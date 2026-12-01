---
task: ROI #20 Tasks B/C — fold the qkvr Q clip/tau/Hadamard and the reltab R bias into attn3.comp (spec ids QB=8, TAB=9), gfx1030 decode attention
platform: gfx1030
stage: draft
state: launch-bound (two dispatches per visit removed: 96/decode step at 48 visits)
action: Add WG-uniform, constant-guarded Q and R staging passes and an in-loop exact reltab bias evaluation; no change to the score / softmax / V accumulation order
compiled: yes
correct: unknown
tolerance: 0 bit differences in all `part` partial words (new selftest --filter attn3_qb)
latency_ms: unknown
speedup_vs_baseline: unknown
verifier: glslc -O --target-env=vulkan1.3 -Ishaders + spirv-val --target-env vulkan1.3 --scalar-block-layout; cargo build --release; cargo test --lib; GPU selftest / shaderstats / spec-check / bench-ram pending owner
verdict: inconclusive
---

**Evidence.** `constant_id` audit before coding: 4 = KMAX, 5 = NSUB, 6 = QGRAN, **7 = MLP (ROI #6)**, so QB must be 8 and TAB must be 9 (both `0u` default). `QB=1`: lanes t<64 clip the three Q heads (`F32(q) * F32(qclip)`, verbatim `sqrt(ss)+1e-6` / `clamp` / `(vals*f)*tau` shape, `tau = 1 + alpha*log(max((pos+1)/floor,1))` on full layers), apply qkvr's XOR-shuffle fwht when `rot&1`, publish `QCF[3][32]` behind a WG-uniform `barrier()` and feed the existing QS staging read. Every `wg_sum` is called by all 256 lanes (zero contributions outside the active wave) with a barrier between calls — zero divergent barriers. `TAB=1`: lanes t<16 clip each 16-dim R head with `rclip + h*16*4` (red-team fix: NOT 128*4), publish `RR[3][16]` and `SK[3] = sink[row*24+h]`, then the key loop replaces `ldf(p.tab, ...)` with reltab's exact 16-product accumulation order (`acc += rv.x*b.x; ...` over four vec4s) followed by `- SK[h]`; `dist == extent` skips the dot exactly like reltab's zero pad. Push grows 148 -> 212 B because raw R is not otherwise in attn3's push (five u64: `r, qclip, rclip, relb, sink`; four f32; two u32), with host `assert_eq!(len,212)` plus a <= 256 B assert. `attn2` ignores the trailing words; the unfused 8-word spec keeps the pre-#20 pipeline. `glslc`+`spirv-val` green; release build 0 warnings; lib tests 31/31. New `selftest --filter attn3_qb` covers full/SWA, rot 0/1, n=1/4, 256/64-key chunks, KVarN + f16 SWA and dist-extent clamp (not yet run — no GPU binary in this task).

**Why it worked or failed.** Q and R clipping are per-head wave64 reductions that can be recomputed redundantly in every chunk workgroup without changing any value. reltab's bias is a pure function of `(clipped r, sink, relb, dist)`, so evaluating it in the key's lane preserves the accumulation order and avoids the tab round trip. Keeping the score `d*scale + bias` expression and the softmax/V loops verbatim is what makes bit-parity achievable; changing the fp grouping here would break the oracle.

**When to apply.** Only with `afuse`: both `CHERRY_CONV_KV_ROPE=1` and `CHERRY_ATTN3_QB=1`, non-emu, non-prefill, `AUX_NO_ATTN3` unset, and not a QSA full slot with `qsa_slot_ok(i)`. The arm rides replay-key bit 5 so toggles never replay a stale CB.

**When not to apply.** Prefill (`attn_pf`), QSA full layers (`attn_qsa`/`_u`), `attn2` and emu keep qkvr + reltab. Do not flip defaults before the owner's 0-bit-diff selftest, shaderstats (0 spills / 0 scratch, no LDS growth), spec-check widths 0,1,2,3,4,7 and paired `bench-ram 32768` A/B win ≥ +1 %. If inline-bias VGPRs spill, split QB and TAB into independent toggles and record which arm spilled.
