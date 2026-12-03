# Spec Red-Team Pass 1 — IC-resident pure-INT8 dense prefill GEMM
Spec: `scratch/spec_pf_ic_dense_i8.md` vs `bespoke-infer/cores/cherry-inkling2-vulkan` @ `a7630a8`.

## Scope checked
1. `dequant_w_i8.comp` indexing/bounds (fmt 2/3/4/5, M∈{1024,2304,3072}, K∈{2304,3072}).
2. `gemm_i8_pure.comp` 64×128 tile: barriers, LDS bounds/bank conflicts, split_k (k/v ks=2, rel ks=4) k0 math, tail-M/tail-N.
3. Ring buffer sizing & barrier sync between dequant and GEMM across q/k/v/gate/o.
4. Wave D (`CHERRY_DENSE_Q8_REGX=1`, default ON, bit 24) + replay bit 26 / `spec != 2` parity.
5. Selftest non-vacuity.

Citations use `engine/src/engine.rs:LINE` unless noted.

---

## BLOCKERS

### B1 — `row_bytes == t.k()` verification is false for every quantized format
Spec §5.2: "Verify `t.k() % 32 == 0`, `t.row_bytes == t.k()`, and `M` from dims." But `Tensor::row_bytes` is canonical GGUF bytes (`sdk/weights/src/gguf.rs:147`, `GgmlType::bytes`): Q8_0 = K/32·34, Q4_K = K/256·144, Q5_K = K/256·176, Q6_K = K/256·210. None equal K except F32. The dequant shader itself correctly uses `d.row_bytes` as the source stride (`rowp = src + row*row_bytes`), so the assertion would reject every staged tensor at load and abort boot. Fix: replace with `t.row_bytes == t.ty.bytes(t.k())` (or fmt-specific block multiple), and keep the `k()%32==0` check. For Q6_K, also require `k()%256==0`.

### B2 — `gemm_i8_pure` has no split-K path, but k/v (ks=2) are staged
Spec §5.4 asserts `split_k == 1` and says "our five shapes always are." False: `split_k()` (`engine.rs:1555`) doubles ks while `rows*ks*2 <= 2048` and tiles suffice. For M=1024 (k/v) with K=2304: ks=2 (1024·2·2=4096? wait 1024*2*2=4096 > 2048 — recompute: condition `rows * ks * 2 <= rows_cap(2048)`. At ks=1: 1024*1*2=2048 <= 2048 true; tiles 8*1=8<32; K%32==0; K/2=1152>=128 → ks becomes 2. At ks=2: 1024*2*2=4096 > 2048 → stop. So ks=2). q/gate/o have M≥2304 → ks=1. rel has ks=4 (excluded by slot). Thus the i8 route condition `ks == 1` silently excludes k/v, losing the projected k/v win, OR (if someone removes the assert) dispatches a no-slice shader over full K with grid z=1 while the engine expects partial sums → wrong results / OOB `gsplit` reads.

The shader has no `gl_WorkGroupID.z` slice, no `k0` base offset, no partial-sum buffer, no `ksum`. Fix: either (a) force `ks = 1` in the i8 branch (override before eligibility) — simplest, and k/v tiles (16×(n/128)) are already sufficient for occupancy; or (b) add split-K to the shader (grid z, `kb = z*(K/KS)`, `Y` partial via `gsplit`, trailing `ksum`). Recommend (a): change `gemm_inner` to compute an `i8_ks = 1` when the staged-tensor path is eligible and use it for both the eligibility check and `rec.dispatch(..., (gx,gy,ks))`. Remove the assert.

### B3 — `spec == 2` / decode parity: `pf()` gating and buffer allocation
Spec §5.5 says buffers allocated only when `pf_dense_i8()`, and `spec == 2` never takes the path. But `pf_dense_i8()` is a pure env toggle (`cfg01`, default false) with no `spec` awareness. The route correctly checks `self.spec != 2`, but the allocation site (`Engine::new`) runs at construction before `spec` is known? Need verify `Engine::new` has access to spec. If allocation is gated only on `pf_dense_i8()`, a `spec == 2` verify run with the env var set would allocate 27.6 MB and the descriptor table would be built, changing VRAM/pool sizing and violating "spec=2 bit-identical to pre-change binary." Fix: gate allocation and table build on `pf_dense_i8() && self.spec != 2` (or `!self.emu` equivalent), and ensure `Engine::new` reads spec. Also decode (`!k.pf()`) must skip dequant dispatch; spec places it inside `if !skip("proj")` within the prefill layer body — verify that body is not entered on decode. Confirm by citing the guard at the call site.

### B4 — Wave D interaction: `x_quant_pf` still emits XQ2 transposes for staged tensors when both toggles on
Spec §5.5 says i8 takes precedence and skips `xq2_transpose` in `gemm_inner`. But the transpose is emitted earlier in `x_quant_pf` (`engine.rs:2830`) gated only on `self.regx_on()`. If `pf_dense_i8()` is on while `dense_q8_regx()` is on (default true), `regx_on()` stays true, so `x_quant_pf` transposes canonical regions for q/gate/o/k/v into `xq2`, then `gemm_i8_pure` ignores `xq2` and reads canonical `xaddr`. Result is wasted work and, more importantly, the i8 GEMM's `xaddr` is canonical Q8_1 (correct), so no wrong answer — but the spec's claim "XQ2 transpose is skipped for them" is false, and the recorded command buffer gains transposes that the replay key (both bits set) must cover. Worse, if a future change makes i8 read xq2, it reads stale transposed data. Fix: in `x_quant_pf`, gate the transpose loop on `self.regx_on() && !pf_dense_i8()` (or per-region: skip regions whose norm input feeds only staged tensors; since all three feed at least one staged tensor, global gate is acceptable when i8 on). Document that the i8 gate runs with `CHERRY_DENSE_Q8_REGX=0` (as §5.5 already recommends) and make the toggle combination either asserted or explicitly supported.

### B5 — Dequant push constant `layer` / descriptor table indexing vs. per-layer re-dequant
Spec §5.3 dispatches one dequant dispatch per layer with `layer` in the push. The shader computes `zi = p.layer * p.ndesc + gl_WorkGroupID.z`. Table size 24·5 = 120. Correct only if `layer` is 0..24. But the engine's layer loop index must be verified; if layers are processed in a non-0..24 order (e.g., pipeline-parallel or the 48-layer conv path), `zi` goes out of range → OOB descriptor read (GPUVM fault). Fix: assert `layer < 24` at the call site and in the shader (`if (p.layer >= 24) return;`), and document the layer-index contract. Also, since W8 holds one layer and is overwritten, a dispatch recorded for layer L must not replay for layer L' — the replay key includes `layer`? The arm bit covers dispatch-set changes but not the per-layer push value. Command buffers are recorded per layer already (not replayed across layers), so okay, but the spec must state that dequant dispatches are recorded inside the per-layer CB, not hoisted.

---

## MAJOR

### M1 — Dequant Q8_0 scale copy and q payload: 34-B stride alignment
Shader copies `U16W(sdst).v[0] = U16W(blk).v[0]` (2 B) then byte-loops 32 q. Correct because `blk` is 2-B aligned at best (stride 34 alternates 2/4/6/0 mod 8). Good. But the spec's note "the prototype's byte stores are only for clarity — use four 8-B loads/stores" for Q8_0 is wrong: the source q starts at `blk+2`, whose alignment cycles through 2/4/6/0 mod 8, so **no uniform 8-B load is legal**. The reference's byte stores are mandatory, not clarity. Fix: keep byte/2-B granular reads; the only legal optimization is coalescing destination writes (wdst is 8-B aligned), not source reads. Update §3 and Appendix A.2 wording to avoid a future "optimization" reintroducing the misread-every-other-block bug.

### M2 — Dequant grid `max_blocks=96` is a fixed host constant; tail workgroups early-return
Grid `(12, 96, 5)` with `kb >= d.K/32` early return. Fine for correctness but 96·K/32 for K=2304 is 72, so 24 fully-idle workgroups per slot per layer. Not a correctness issue but the spec's cost estimate (0.06–0.12 ms/layer) must be re-measured with this tail. Minor perf; no fix needed beyond measurement.

### M3 — `gemm_i8_pure` stage_w tail handling leaves LDS uninitialized for out-of-range rows
`stage_w` guards with `if (t < TM && m0 + t < p.M)`, so for tail M the slots for rows ≥ M are never written. `dots()` still reads `Wi[b][q][rbase+i]` for those row lanes and `flush` computes `ws*dx` for them, but the epilogue skips `row >= p.M`. No wrong output for in-range rows, but the shader reads uninitialized shared memory (could be stale from a previous tile in the same WG? No — each WG has its own LDS). However, across the double buffer, `nb` slots written in the next iteration may still contain old data for tail lanes; still only consumed for out-of-range rows, which are skipped. Add an explicit zero-fill or guard `dots`/`flush` to skip out-of-range rows to make the "poison" selftest meaningful (§6 item 4). Fix: in `stage_w`, when `m0+t >= p.M`, write zeros to `Wi[b][*][t]` and `Ws[b][t]`; similarly in `stage_x` for `t >= TN`/tail tokens already writes zeros. This makes the poison test non-vacuous.

### M4 — Tail-N col mapping in epilogue
`col = (j >> 2u) * 4u * TY + ty * 4u + (j & 3u)` with TY=16 → `(j/4)*64 + ty*4 + (j%4)`. For j=0..3: ty*4+0..3; j=4..7: 64+ty*4+0..3. Correct for 128 tokens. But `TY` is `256/TX = 16`; if someone changes TX, breaks. Fine as-is. The `n0 + col >= p.n` skip is correct. No fix.

### M5 — `Xs` (f32 dx) stored via `floatBitsToUint` in a `uint` shared array; unpack via `uintBitsToFloat`. Correct. But `Ws` stored as `uint` fp16 bits and unpacked via `unpackHalf2x16(Ws[...]).x`. Correct. Note: `unpackHalf2x16` expects the fp16 in the low 16 bits; the dequant stores `uint16_t(packHalf2x16(vec2(sc,0)))` which is the low 16 bits. Good. But if the implementation widens to `uint` store without masking, the high bits must be zero; spec should state mask to 16 bits. Fix: store `uint16_t` (as in Appendix) and ensure the host-side buffer is u16. Already correct in reference.

### M6 — Selftest toggle/env not specified; risk of vacuous pass
§6 items 2/3 require the i8 path to actually run. `mmq_active()` requires `CHERRY_MMQ=1` (default false unless env set) and `MMQ_SUPPORT`. `pf_dense_i8()` defaults false. If the selftest runs without setting these env vars, the route's `i8` is false and `gemm_i8_pure` is never dispatched → the "GEMM vs CPU oracle" and "twin vs v5" tests pass vacuously (or skip). Fix: the selftest filter `dense_i8` must (a) assert `mmq_active()` and `pf_dense_i8()` are true (panic otherwise with a clear message), (b) set `CHERRY_PF_DENSE_I8=1` and `CHERRY_MMQ=1` internally or document them as required env, and (c) count dispatched i8 GEMMs and fail if zero. Also item 3's twin must use shapes with ks=1 (M≥2304) or force ks=1; otherwise k/v shapes (ks=2) make i8 eligibility false and the twin compares v5 to v5.

### M7 — Replay identity (§6 item 6) and command-buffer recording
Spec says record the same prefill batch twice and require bit-identical second submission. But dequant dispatches are recorded per layer with a `layer` push value; if the replay cache keys only on arm bits + batch shape, a CB recorded for layer 0 could replay for layer 1 with wrong weights. Need confirm the replay cache is per-layer/per-CB (it is, by construction — each layer records its own CB). The spec must state this explicitly and add a check that replay count > 0 on the second pass (otherwise the test is vacuous). Fix: add to item 6: "assert the second pass reports ≥1 replay hit and zero mismatches; a pass with 0 replays fails the filter."

### M8 — `dequant_dense_i8` placement and `skip("proj")`
Spec places dequant "immediately before `rec.group_begin_t("L1071")`" at `engine.rs:4141`. But `x_quant_pf` (`engine.rs:4133`) runs before that. If dequant is inserted after `x_quant_pf`, it runs outside the group (good) but after the x_quant barriers. Ordering between dequant (writes W8/W8S) and GEMM (reads W8) is still ensured by the dispatch's pending barrier. However, if `skip("proj")` is true, the whole block (including dequant) is skipped — good, no wasted work. But the spec's snippet `if dense_i8_on(k) { k.dequant_dense_i8(rec, lw, layer_index)?; }` must be inside the `if !skip("proj")` block; if placed outside, it runs on skipped layers. Fix: place inside, before `x_quant_pf` or after, but inside the guard. Prefer before `x_quant_pf` so W8 is ready even if x_quant is hoisted.

### M9 — `i8_slot` assignment and descriptor table `fmt = 0xFFFFFFFF` routing
Spec §5.2 says fmt 3/4/5 records written with `fmt = 0xFFFFFFFF` when `!pf_dense_i8_kq()` and routed to v5. But the route condition in §5.4 checks `t.fmt == 2 || (pf_dense_i8_kq() && matches!(3|4|5))`. If a K-quant tensor has `i8_slot != 0xFF` but `pf_dense_i8_kq()` false, `i8` is false → falls through to v5. Good. But the descriptor table still has the record with `fmt=0xFFFFFFFF`; the dequant shader would skip it (not fmt 2/3/4/5). However, dequant is dispatched for all 5 slots regardless; for `fmt=0xFFFFFFFF` records, the shader's `if (fmt==FMT_Q8_0) else` branch runs the K-quant requant path with an unknown fmt → garbage. Fix: dequant shader must `if (d.fmt == 0xFFFFFFFF || d.fmt > FMT_Q6_K) return;` (treat as not-staged), OR host must mark those slots' descriptors with `M=0` so `row >= d.M` returns. Recommend host sets `M=0` for disabled slots (cleaner, no shader change) and document it. Also add `i8_slot = 0xFF` check is redundant with fmt routing; keep both.

---

## MINOR

### m1 — `dequant_w_i8` uses `maxM`/`kblocks` push fields unused
Appendix A.2 push struct has `maxM, kblocks` but the shader never reads them (grid is host-fixed). Either remove from push (saving 8 B, but push is 40 B fixed; removing changes to 32 B — update assert) or use them for bounds instead of `d.M`/`d.K`. Recommend keep shader's per-record bounds and drop the two fields, updating the 40-B push assert to 32 B. If kept, document as reserved.

### m2 — `gemm_i8_pure` push assert 56 B; verify zero-padding
Spec §2.5 says 56 B push. Shader struct is 4 u64 (32) + 4 u32 K/M/n/ldy (16) + 2 u32 scm/acc (8) = 56. Host sends exactly those. `gpu::push_layout` assert. Good. But `acc` field: spec says `acc = y +=`. Shader does `if (p.acc != 0) v += F32B(ya)`. Good. Ensure host passes 0 for overwrite path. Fine.

### m3 — Q8_0 native copy: `I8W` stores int8_t but source `b8` returns uint
`I8W(wdst+j).v[0] = int8_t(int(b8(...)))`. If b8 returns 128..255, int8_t conversion is implementation-defined? In GLSL, `int8_t(x)` conversion from int follows modulo 2^8 for signed? Actually converting out-of-range int to int8_t in GLSL is undefined for signed? The spec guarantees no -128 output only for K-quants; Q8_0 native bytes can be -128 (GGUF Q8_0 uses signed i8 including -128). Storing `int8_t(int(128..255))` may be problematic. Fix: store via a byte buffer `I8 { int8_t v[] }` with a helper, or cast `int8_t(uint(b8(...)))` (conversion from uint to int8_t is modulo). Recommend: change buffer to `buffer I8B { int8_t v[]; }` and `I8B(wdst).v[j] = int8_t(b8(blk+2+j))` (uint→int8 modulo). Verify with spirv-val.

### m4 — `Ws` shared array type and indexing
`shared uint Ws[2][TM]` stores fp16 bits in a 32-bit word. Access `Ws[b][t]` is a uint. `unpackHalf2x16(Ws[...]).x` reads low 16 bits. Good. But if the compiler pads `shared uint Ws[2][64]` to 4-B alignment (already 4), fine.

### m5 — Barrier count in gemm loop
Loop runs K/32 iterations, each with one `barrier()` after `dots()`, plus initial barrier. Total K/32 + 1 barriers per dispatch. For K=3072, 97 barriers. The spec says "one barrier() per 32 K." Correct. But `stage_w`/`stage_x` for the next block are called before `dots()` and before the barrier, so global loads overlap the dot block. Good. No fix.

### m6 — `local_size_x = 256` fixed (spec §4.5 invariant 1). Good. Do not use specialization constants for tile geometry.

### m7 — Selftest item 1 tail sizes include M=127 (not a multiple of 256)
The dequant grid uses 256-wide workgroups; M=127 means the single workgroup has 129 tail rows that early-return. Good coverage. But K tail not tested (K ∈ {2304,3072}, both multiples of 32). Add K=33 (not multiple of 32) to ensure `kb >= K/32` early return and the last partial block? Actually K must be multiple of 32 for Q8_1. K=32 is the minimum. Add K=32 to cover single-block. Minor.

### m8 — Descriptor table `reserved[8]` zeroing
Spec says 64-B records. Host must zero reserved fields. Not stated. Fix: explicitly zero `reserved` on write; the selftest layout oracle (item 5) should check bytes 32..64 are zero.

---

## Interaction summary (Wave D / bit 26 / spec != 2)

- Bit 24 (`ARM_DENSE_Q8_REGX`) and bit 26 (`ARM_PF_DENSE_I8`) are independent; both can be set. Replay key includes both, so a CB recorded under one combination never replays under another. Good.
- `regx_on()` (`engine.rs:2471`) requires `mmq_w32() && supports_w32()`; the i8 route does not. If the device lacks wave32, i8 can still run (wave64 pipe) while regx is off — fine. But if i8 on and regx off, no XQ2 transposes at all (x_quant_pf gated on regx_on) — even better.
- `spec != 2` and decode: route checks `self.spec != 2` and `self.pf()`. But `dense_q8_regx()` comment says default 0; code default is true. The task states default ON. The spec's `pf_dense_i8()` default 0. No conflict. But if an implementer copies the `dense_q8_regx` default-true pattern for `pf_dense_i8`, the default flips to on — must keep `cfg01` (default false) per §5.1. Flag in code review.
- The spec's recommendation to run the i8 gate with `REGX=0` should be enforced by the selftest (set `CHERRY_DENSE_Q8_REGX=0`).

---

## Selftest non-vacuity verdict

Items 1, 5 are non-vacuous as written (exact byte comparison / CPU oracle). Items 2, 3, 4, 6 have vacuity risks addressed by M6, M3, M7. The single strongest check is item 3 (to_bits equality vs v5) — must be kept and must use ks=1 shapes or forced ks=1. Without B2's fix, item 3 is vacuous for k/v shapes.

---

## Recommended edit order
1. Fix B1 (row_bytes assertion) — one line.
2. Fix B2 (ks override) — engine.rs gemm_inner.
3. Fix M9 (disabled-slot M=0) + B3 (spec gating) — allocation + table build.
4. Fix B4 (x_quant_pf transpose gate) — one condition.
5. Fix B5 (layer assert) + m1 (push fields) — shader + host.
6. Fix M3 (zero-fill tail LDS) + m3 (Q8_0 byte store cast) — shader.
7. Fix M6/M7 (selftest env + replay count) — selftest.rs.

After these, the spec's claims become internally consistent with the engine's existing split-K, mmq, and replay invariants.
