# Wave-4 ROI #16 + #17 — implementation spec (`cherry-inkling2-vulkan`, gfx1030)

Status: READ-ONLY SPEC. Implementer may change only files named below; this file is the contract.
Date: 2026-12-01. Target: `bespoke-infer/cores/cherry-inkling2-vulkan` on CHERRY (RX 6900 XT,
`gfx1030`, RADV, 507 GB/s measured DRAM ceiling).

## 0. Ground rules and shared harness

1. Read `bespoke-infer/kernel-kb/index.md`, `deadends.md` and `hardware/gfx1030/` before coding.
   Every attempt (including rejected ones) gets a record per `kernel-kb/README.md` and an `index.md`
   line; a new dead end gets a `deadends.md` line. Never rewrite earlier records.
2. One wave at a time. Do not mix ROI #16 and #17 wiring in one binary when A/B numbers are taken.
3. All GPU work serialized; service hygiene from `docs/HANDOFF-2026-11-29-gfx1030-90pct-sprint.md` §2:

   ```bash
   systemctl --user stop inkling2-bespoke.service
   trap 'systemd-run --user --unit=inkling2-bespoke.service --collect \
     /home/vene/.local/bin/inkling2_bespoke fg; systemctl --user is-active inkling2-bespoke.service' EXIT
   export DISPLAY="" WAYLAND_DISPLAY=""
   flock /tmp/cherry-inkling2-gpu.lock <gpu command>
   ```

   Use the lock for microbench/selftest; for full-model gates keep the service stopped for the whole
   run and still restart it in the EXIT trap.

4. Constants used below (from `engine/src/engine.rs`): `D = 2304`, `NMAX = 2048`, `NOUT = 64`,
   `TOPK = 8`, 48 logical layers, `attn_output.weight` has K = 3072, router weight is F32
   `128 x 2304`, `row_bytes = 9216`. `b.xq` holds `[rows][K/32]` 40-byte Q8_1 blocks.
5. Build: `cargo build --release --manifest-path bespoke-infer/cores/cherry-inkling2-vulkan/Cargo.toml`.
   Keep the pre-change release binary as `/tmp/roi1617/baseline` for paired A/B.
6. Shader compile gate for every new/changed `.comp`:

   ```bash
   S=bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders
   glslc -O --target-env=vulkan1.3 --scalar-block-layout -I"$S" "$S/<shader>.comp" -o /tmp/roi1617/<shader>.spv
   spirv-val --target-env vulkan1.3 --scalar-block-layout /tmp/roi1617/<shader>.spv
   ```

7. GPU shader-quality gate: run the filtered selftest with `RADV_DEBUG=shaderstats`; record
   `VGPRs`, `spills`, `scratch` for each touched pipeline. Acceptance: **0 spills, 0 scratch**;
   `attn_merge`'s wave32 pipeline must stay at **<= 64 VGPRs** (current 64; wave64 is 72 — see
   `engine.rs:3648-3652`). If unrolling exceeds the budget, reduce the unroll factor to 2 rather
   than switching the default pipeline to wave64.
8. Correctness gates (all must pass on the final candidate binary, default env unless the ROI
   explicitly says otherwise): full `selftest` (currently 0 FAIL, vision 6/6), new filtered
   selftests below, `spec-check --widths 0,3` on `ref/long` and `g2/deep131072` with 0 mismatches
   and max |dlogit| `0.00e0`, plus `forward`/KL only for the conditional 17a fallback.
9. Performance gate: paired `bench-ram 32768` A/B, baseline and candidate alternately, 3+ reps of
   `--steps 24 --warm 4` each, identical env and binaries built from adjacent commits. Report
   median ms/step for both arms and the delta; no win is claimed from a single run or from a
   microbench alone. Replay-cache warm-up is covered by `--warm 4`.

```
MODEL=/mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf
QSA=/mnt/dura/models/inkling2/qsa-indexer/inkling2-qsa-indexer-v3t.bin
BIN=/tmp/roi1617/candidate
DISPLAY="" WAYLAND_DISPLAY="" $BIN --model $MODEL --device 03:00.0 --qsa $QSA --ram-kv \
  bench-ram 32768 --steps 24 --warm 4
DISPLAY="" WAYLAND_DISPLAY="" AUX_PROF=1 $BIN --model $MODEL --device 03:00.0 --qsa $QSA --ram-kv \
  bench-ram 32768 --steps 8 --warm 2     # dispatch/label counts
```

---

# ROI #16 — wire `n=1` bit-exact fused router GEMV + `max8`

## 16.1 Evidence and hard boundaries

Source evidence: `engine/src/engine.rs:3650-3720` (router dispatch site), `engine/shaders/router*.comp`,
`bespoke-infer/kernel-kb/records/2026-11-30_router-gemv-max8-fusion_attempt01.md`,
`bespoke-infer/kernel-kb/deadends.md` lines 11 and 72, `/tmp/router_gemv_opt_fused.comp`,
`/tmp/router_gemv_opt_report.md`.

- Prototype: 16/16 seeds exact `ids` and routing-weight bits vs `mmv(F32) + promoted router`;
  `rdone` returns to zero. Hot 8.240 -> 7.040 us (1.170x), cold 9.320 -> 6.880 us (1.355x),
  64 warm-up + 128 samples, 192-copy 226 MB rotating pool. Projected 48-visit saving
  0.0576 ms hot / 0.1171 ms cold per step. **This is a projection, not an end-to-end result.**
- Byte floor is 0.11176 ms/step; fused cold projection is 0.3302 ms/step. Do **not** claim the
  floor is reached; remaining gap is launch/relay/tail latency.
- **Forbidden dead ends**: (a) K-split (KS=2/4): hot 17.040 baseline vs 17.280/17.240, cold
  25.720 vs 28.400/23.880 with p90 33.640 us; changed reduction order is not bit-exact.
  (b) `router_fused_dedup` / full `router_fused` for n>=2: 0.85x/0.76x/0.76x at n=1/4/8 in the
  old attempt; the serial closing-WG tail plus dedup table does not pay. The prototype's n=1-only
  result is the *explicit exception* called out in the KB record ("revisit as an n=1-only
  production candidate"). (c) `O(ne^2)` rank scan — keep the max/ballot `max8` selector.
- The existing `CHERRY_ROUTER_FUSED=1` arm (`arms` bit 0) stays untouched and off by default for
  n>=2. The new path is a separate arm and must never be mistaken for, or silently enable, that arm.

## 16.2 Files

- **New** `engine/shaders/router_gemv1.comp` — n=1-only shader.
- `engine/src/engine.rs` — toggle near `router_fused_on()` (~line 337), new arm bit in `arms_for`
  (~4307-4325), dispatch branch in the router block (~3718-3755).
- `engine/src/selftest.rs` — new `router_gemv1` fixture and filter hook (~1092, near `l027_card_cases`).
- `bespoke-infer/kernel-kb/index.md`, `records/2026-12-01_router-gemv1_attempt02.md`
  (and `deadends.md` only if rejected).

## 16.3 Shader contract — `router_gemv1.comp`

Derived from `/tmp/router_gemv_opt_fused.comp` **plus** the production safety clauses of
`router_fused.comp`. Structural n=1-only design: no `NB` specialization array, no `for (b...)` row
loop, no dedup worklist, no K split.

- `layout(local_size_x = 64) in;`; dispatch grid `(128, 1, 1)`; `row = gl_WorkGroupID.x`;
  `units = kdim >> 3` (288 for K=2304), `u0 += 64` stride exactly as `mmv.comp`'s FMT=0 body:
  one `V4` weight load (8 floats), one `V4` activation load, the same eight products and the same
  left-to-right `acc += w0*a.x + ... + w7*b.w` order. `wg_sum(acc)` from `common.glsl` unchanged.
- No `EMU`, no dequant, no rounding of x, no `alpha` other than 1.0. `if (t == 0u) GF32(p.rlog).v[row] = alpha * s;`
  (`b*rlog` indexing is unnecessary at n=1; keep the row-addressed form used by `router.comp`).
- Push layout **identical** to `router_fused` (104 bytes; assert in host and selftest):

  ```
  w, x, rlog, bias, ids, rw, rdone, tick, tabs          (9 x u64 = 72 B)
  row_bytes=9216, m_exp=128, kdim=2304, top_k=8        (4 x u32 = 16 B)
  wscale, eps=1e-20, alpha=1.0, grid_x=128             (2 f32 + 2 u32 = 16 B)
  ```

- Relay: `memoryBarrier(); barrier();` then `subgroupElect() && gl_SubgroupID == 0u` does
  `atomicAdd(GU32(p.rdone).v[0], 1u, gl_ScopeDevice, gl_StorageSemanticsBuffer, gl_SemanticsAcquireRelease)`;
  `s_won = (done == grid_x - 1u)`; `barrier()`; only the winning WG runs the tail. **No invocation
  ever polls another workgroup.** Closing WG does
  `atomicExchange(..., 0u, gl_ScopeDevice, gl_StorageSemanticsBuffer, gl_SemanticsRelease)` before exit.
- Tail: exact copy of `router.comp`'s wave64 selector — lane `t` owns experts `t` and `t+64`;
  `sigmoid(logit) + bias`, `-3e38` for NaN and invalid experts, `top_k=8` rounds of
  `subgroupMax / subgroupMin(index) / subgroupBallot / subgroupShuffle`, ties by lower expert id,
  and the **k > ne empty-ballot guard** (`lane = winners.x != 0 ? findLSB(winners.x) :
  (winners.y != 0 ? 32 + findLSB(winners.y) : 0)`) that the raw prototype lacked. Write
  `U32(p.ids).v[t] = top_id[t]` and `F32(p.rw).v[t] = top_pr[t] * inv * wscale` with
  `inv = 1/(sum top_pr + eps)` for `t < 8`. Uses `#pragma use_vulkan_memory_model` and the three
  subgroup extensions from `router_fused.comp`; `#extension GL_KHR_memory_scope_semantics` before
  `common.glsl`.
- `GF32` (coherent) for rlog across WGs; `GU32` for the counter. Plain `U32/F32` for ids/rw matches
  `router.comp` and is ordered by the CB barrier before the expert GEMVs.

## 16.4 Host wiring

1. Toggle near `router_fused_on()`:

   ```rust
   /// ROI #16: n=1-only bit-exact fused router GEMV + max8. Off until the paired A/B lands.
   fn router_gemv1_on() -> bool {
       std::env::var("CHERRY_ROUTER_GEMV1").is_ok_and(|v| v == "1")
   }
   ```

   `arms_for`: add `const ARM_ROUTER_GEMV1: u8 = 1 << 4;`. New arm requires
   `!k.pf() && !(k.n >= 2 && pf_fam("dense")) && !k.emu && !self.prof && router_gemv1_on()
   && k.n == 1`, router tensor `fmt == 0 && row_bytes == k()*4`, and
   `k.mmv_eff(t, "router", 1)? == 0` (the tuned F32 `mmv` choice). If both this and
   `CHERRY_ROUTER_FUSED` are set at n=1, the **new arm wins**: set bit 4 and clear bit 0.
   `arms` already rides the replay key (`engine.rs:4304, 4375`), so a re-tune/env flip can never
   replay a CB recorded with the old router pair.

2. Dispatch block, inserted as the first arm of the existing router `if`:

   ```rust
   if k.arms & ARM_ROUTER_GEMV1 != 0 {
       let rt = lw.get("ffn_gate_inp.weight");
       let p = g.pipe("router_gemv1", &[])?;
       let push = Push::new()
           .p(rt.addr).p(b.xn.addr).p(b.rlog.addr)
           .p(lw.get("exp_probs_b.bias").addr).p(b.ids.addr).p(b.rw.addr)
           .p(b.rdone.addr).p(k.tick).p(b.tabs.addr)
           .u(rt.row_bytes as u32).u(hp.n_exp as u32).u(rt.k() as u32)
           .u(hp.top_k as u32).f(hp.wscale).f(1e-20).f(1.0).u(rt.rows() as u32);
       assert_eq!(push.0.len(), 104, "router_gemv1 push layout");
       ensure!(k.n == 1 && hp.n_exp == 128 && hp.top_k == 8 && rt.fmt == 0, "router_gemv1 contract");
       rec.fill(g, &b.rdone, 4, 0);          // in-CB reset: replay-safe, no host fill
       rec.tag = Some("router_gemv1");
       rec.dispatch(g, &p, &push, (rt.rows() as u32, 1, 1));
       rec.tag = None;
   } else if k.arms & 1 != 0 { /* existing router_fused arm, unchanged */
   } else { /* existing mmv_l + router/router_dedup pair, unchanged */ }
   ```

   `b.rdone` is never shared with `b.dedup_rdone` (`engine.rs:1024-1027`); dedup cannot be active
   at n=1 anyway (`(2..=8).contains(&k.n)` gate). Keep normal `rec` barrier behavior; do not add a
   barrier that would erase the dispatch saving. No new buffer/slice; no host-side `rdone` write is
   allowed between recording and replay.

3. Replay-CB compatibility checklist (must be checked, not assumed):
   - `rec.fill` is recorded, so every replay of the cached CB clears a poisoned/stale counter.
   - `grid_x = 128` is a recorded push constant derived only from tensor shape; the replay key's
     `(m, nb, spec, arms, ...)` guarantees `n = 1` and the same arm.
   - `AUX_POISON_SCRATCH=1` fills `b.rdone` with zeros and `rlog` with NaN in `record_into`
     (`engine.rs:4409-4414`); the fused arm must still produce correct ids/rw under this env.
   - `AUX_NO_REPLAY=1` (always re-record) and the cached path must produce identical outputs.

## 16.5 Selftest (`selftest --filter router_gemv1`)

Add a fixture modeled on the `router_fused` block at `selftest.rs:5461-5513`, but **n=1 only**:

- Real `blk.0.ffn_gate_inp.weight` (F32, 128x2304) plus random activation row, bias with
  deterministic LCG. 16 seeds minimum (matching KB record), including forced equal scores and a
  NaN bias element. Tick with `n=1, nout=1`.
- Lane A: `mmv` FMT=0 NB=1 -> `router.comp` (the promoted pair, current production default).
  Lane B: poison `rdone` with `0xDEADBEEF`, `rec.fill(...,0)`, dispatch `router_gemv1` with the
  104-byte push. Submit each lane in its own CB.
- Compare `rlog` (128 f32), `ids` (8 u32), `rw` (8 f32) **bitwise** (`to_bits()`/integer compare);
  assert `rdone == 0` after the fused lane. Zero mismatches = pass; any mismatch prints seed and
  index. Repeat submission of the **same recorded CB twice** with different scratch poison to
  exercise replay; both submit results must be bit-identical.
- Hook: `if filter.is_empty() || filter == "router_gemv1"` near `selftest.rs:1092`; include in full selftest.

## 16.6 Acceptance gates for ROI #16

1. `glslc`/`spirv-val` clean (§0.6); `RADV_DEBUG=shaderstats` 0 spills/0 scratch, VGPR count
   recorded and compared with `router_fused` NB=1.
2. `selftest --filter router_gemv1`: 0 mismatched words, 16/16 seeds, rdone zero.
3. Full `selftest` exit 0; `spec-check --widths 0,3` on `ref/long` and `g2/deep131072`: 0 mismatches.
4. `AUX_PROF=1` count check: baseline has one `router` + one `router`-labeled GEMV per visit;
   candidate has one `router_gemv1`, no `router` tail.
5. Paired `bench-ram 32768` A/B (§0.9). Land only if the candidate median is faster in **all**
   reps; expected target ~0.06-0.12 ms/step saving, not the byte floor. If neutral/regressive,
   keep the toggle off, record a `deadends.md` line with the measured numbers, and do not wire it
   as default.
6. Kernel-KB record with fields from `README.md` (`latency_ms`, `speedup_vs_baseline`, exact
   verifier commands, verdict). Toggle stays opt-in until end-to-end numbers justify a default.

---

# ROI #17 — unroll merge load chains; fold `o`'s Q8_1 into `attn_merge`

Two independent phases. Land 17a first (bit-exactness check), then 17b; separate A/B binaries.

## 17a — 4x unroll of dependent `GF32` chunk load chains

### 17a.1 Evidence and scope

- `engine/shaders/attn_merge.comp` and `attn_qsa_merge.comp` each perform three strided walks over
  the `[chunk][392 f32]` partial layout (`b = (r*8 + g)*nch`, `j = h % 3`, `d = lane`):
  1. max scan: `mc = ldg(part,(b+c)*392+j)`, `cm[c] = mc`, `mloc = max(mloc,mc)`, `c = d; c < chunks; c += 128`;
  2. weighted-sum scan: `e = exp(cm[c]-M)`, `ce[c] = e`, `lloc += ldg(part,(b+c)*392+3+j)*e`;
  3. accumulator scan: `for c in 0..chunks: A += ldg(p.part, base_d + c*392) * ce[c]` (`base_d = b*392 + 8 + j*128 + d`).
- The first two loops are stride-128, latency-bound dependent chains; the third is a serial chain of
  392-float-strided loads. 4x unrolling lets four `GF32` loads be in flight per lane per iteration.
- `attn_merge` bits: chunks from tick (`ck`, `nch`, `window`, `bg`, sink at 0), serial fallback for
  `chunks > 1024`, `cm/ce[1024]` LDS, wave32 or wave64 pipeline (`CHERRY_ATTN_MERGE_W64=1`).
  `attn_qsa_merge` bits: `nc = p.nch` or `GU32(uhead).v[1] + p.wch` capped by `p.nch`, no fallback,
  56-byte push. Do not alter the partial layout, `wg_max/wg_sum`, sink, gate, `rot & 4` Hadamard,
  or `oi = r*3072 + h*128 + d`.

### 17a.2 Shader changes

- In **both** shaders, wrap each of the three loops with `[[unroll]]`-style 4-wide bodies and a
  scalar tail. For `c = d; c < chunks; c += 128`:
  - Issue four candidate loads at `c`, `c+128`, `c+256`, `c+384` (guard each with `< chunks`) into
    four local floats; store `cm[cX]` for each valid slot; fold `mloc = max(mloc, mc0)`,
    `max(mloc, mc1)`, `max(mloc, mc2)`, `max(mloc, mc3)` **in ascending c order**.
  - Second loop: same index set; load `ldg(part, (b+cX)*392 + 3 + j)` and compute
    `eX = exp(cm[cX] - M)`; store `ce[cX]`; accumulate `lloc += valX * eX` in ascending c order.
    `L = exp(-M) + wg_sum(lloc)` unchanged, so the per-lane summation order is preserved.
  - Accumulator loop: `for (c = 0; c + 3 < chunks; c += 4)`, load four `base_d + cX*392` values
    into locals, then `A += q0*ce[c]; A += q1*ce[c+1]; ...` in ascending order; scalar loop for the
    remaining `chunks % 4`.
- **Order invariant (bit-exactness)**: loads may be hoisted, but every `max`, `exp`, multiply and
  add must be evaluated in the original scalar order. No tree reductions, no `fma`-contracted
  `A += q*ce`, no swapping of `exp` across `M`, no reassociation of `lloc`. A compiler that
  contracts these must be rejected by the selftest below.
- Keep `mloc` initialised to the sink logit `0.0`; NaN handling is whatever the current `max`
  produces — the selftest includes a NaN-partial case to detect any change.
- `attn_merge`'s `chunks > 1024` fallback stays scalar (it is unreachable with engine chunking);
  `cm/ce[1024]` bounds and all pushes are unchanged in 17a.

### 17a.3 Verification (17a)

- Keep the pre-change kernels as test-only references `attn_merge_ref.comp` /
  `attn_qsa_merge_ref.comp` (verbatim copies with a header comment "selftest reference; never
  dispatched by engine"). Add a `selftest --filter attn_merge` fixture that dispatches ref and
  unrolled pipelines over identical synthetic partials and gates and compares `dst` **bitwise**:
  - shapes: `n in {1, 4}`, `h in {0, 1, 23}` (all three `g/j` combinations), `chunks/nc in
    {1, 2, 3, 4, 5, 7, 16, 128, 129, 512, 1024}` plus a `chunks > 1024` case for `attn_merge`;
  - `rot in {0, 4}`, gate values including 0 and negative, one partial with NaN and one with
    equal maxes (tie path), `bg` 0/1 for `attn_merge`, qsa union (`uhead != 0`, `wch > 0`) and
    non-union for `attn_qsa_merge`;
  - both `g.pipe("attn_merge", &[])` and `g.pipe_w32("attn_merge", &[])` when `supports_w32()`;
    qsa uses the existing 56-byte push, assert length in the fixture.
- Zero bit differences required. If any case differs, **do not relax the test**: identify the
  reassociation/contraction, restore scalar order (e.g. `[[unroll]]` only on the load phase with
  explicit ordered arithmetic, or unroll factor 2), and re-run.
- Conditional KL fallback (only if preserving order proves impossible): mark the deviation in the
  kernel-KB record, capture `forward --chunk 1024 --last-only <tokens> /tmp/roi1617/<arm>.f32`
  for baseline and candidate on `ref/long.tokens` and `g2/deep131072`, compute per-position
  KL(baseline||candidate) after softmax. Acceptance: mean <= 5e-4, p90 <= 1e-3, top-1 agreement
  100%, **and** an explicit note that `spec-check` bit-identity can no longer be claimed for this
  arm. Default-on only with owner sign-off; otherwise leave `CHERRY_ATTN_MERGE_UNROLL4=0`.
  Prefer the bit-exact path; the KL path is not a shortcut around the selftest.
- Shaderstats gate (§0.7) applies to both wave32 and wave64 variants.

## 17b — emit `o`'s Q8_1 input in `attn_merge`'s epilogue

### 17b.1 Evidence and scope

- `engine.rs:1957-1970` `x_quant()` writes `[rows][K/32]` 40-byte Q8_1 blocks: words 0..7 packed
  i8 (`pack4`), word 8 `dx = max(abs(x[0..31]))/127`, word 9 `sum(x[0..31])`. It is bracketed by
  **two** `rec.barrier()` calls and dispatched once per GEMM.
- `engine.rs:3659-3662`: the `o` projection is `k.mmv_l(..., b.att.addr, b.opre.addr, false, "o")`.
  With the L-037 dot4 path on (`mmv7_q8_dot4` for Q8_0, `mmv7_q5_q6_dot4` for fmt 4/5 with
  `K % 256 == 0`, `1 <= n <= 8`, decode/verify), `mmv_l_q4` calls `x_quant` at `engine.rs:1882`
  — 48 visits x 1 dispatch + 2 barriers = **48 dispatches + 96 barriers per step**. The dot4
  consumer reads Q8_1 blocks from its `tick` push pointer (`mmv7_q8_dot4.comp:55-107`).
- `attn_merge` WG layout: 128 lanes, `h = gl_WorkGroupID.y` (0..23), `d = lane`, output channel
  `oi = r*3072 + h*128 + d`; grid `(n, 24, 1)`. A 32-channel Q8_1 block is exactly
  `d/32` within the WG, so WG `h` owns blocks `h*4 .. h*4+3` — **no extra barriers or cross-WG
  communication are needed**. Four lanes own one block (`part = d & 3`, values `8*part..8*part+7`)
  and `subgroupShuffleXor(..., 1/2)` stays inside a 32-lane subgroup (wave32: one subgroup per
  block; wave64: two blocks per subgroup, XOR width 4 still intra-block). Verify both pipelines.

### 17b.2 Shader changes (`attn_merge.comp` only)

- Extend push with `uint64_t xq_o` and `uint o_blocks` (`o_blocks = 3072/32 = 96`), appended after
  `bg`. New host push length **60 bytes** (`48 + 8 + 4`, `Push::align` handles padding); add
  `assert_eq!(push.0.len(), 60, "attn_merge push layout")`. `xq_o == 0` = legacy path (no Q8_1
  emission). `attn_qsa_merge` push stays 56 bytes; 17b does not apply to the QSA arm.
- In the epilogue, after `float o = A / L`, the Hadamard undo and the gate multiply, compute
  `float v = o * sigmoid(ldf(p.gate, oi))` once. Keep `stf(p.dst, oi, v)` as the f32 output (golden
  parity output; no consumer change, no bandwidth claim beyond dispatch removal).
- If `p.xq_o != 0u && d < 4u*p.o_blocks`: (i.e. always for the 128-lane WG when enabled), emit the
  Q8_1 block for this lane group:
  - `blk = (gl_WorkGroupID.y << 2u) + (d >> 2u)`, `part = d & 3u`;
  - read the eight already-computed values `v` from the four lanes of the block via
    `subgroupShuffleXor(v, 1u)` and `subgroupShuffleXor(v, 2u)` — **do not re-read `part`/`att`**;
    assemble `v[8]` in the same lane order as `x_quant.comp` (`part` owns values `8*part..8*part+7`);
  - reproduce `x_quant.comp` bit-for-bit: `[[unroll]] for j in 0..8: mx = max(mx, abs(v[j])); sum += v[j];`
    then `mx = max(mx, shuffleXor(mx,1)); mx = max(mx, shuffleXor(mx,2)); sum += shuffleXor(sum,1);
    sum += shuffleXor(sum,2); dx = mx/127.0; inv = dx > 0.0 ? 1.0/dx : 0.0;
    q[j] = clamp(int(round(v[j]*inv)), -127, 127);`; no NaN guard (inputs are finite, same as x_quant).
  - `dst = p.xq_o + (uint64_t(r)*p.o_blocks + blk)*40u`; lanes write
    `U32(dst + (2*part)*4)` and `U32(dst + (2*part+1)*4)` via `pack4` in the same uint order as
    `x_quant.comp`; `part == 0` writes `F32(dst+32) = dx`, `F32(dst+36) = sum`.
  - Use the same non-coherent `U32/F32` stores as `x_quant.comp`; the host barrier at the
    merge -> `o` boundary (below) is the visibility edge.
- Guard `o_blocks` against LDS/pointer overflow with `if (blk >= p.o_blocks) return;` in the Q8_1
  tail only. For the enabled layout `h*4 + d/32 < 96` always holds; the guard protects a mismatched
  grid during selftest.

### 17b.3 Host changes

1. **Dedicated scratch region.** Do not overwrite the `q4_pf`/`x_quant_pf` regions that start at
   `b.xq.addr` and are read earlier in the same CB. Pass
   `xq_o = b.xq.addr + Q4_PF_MAX` with `Q4_PF_MAX = 3 * 8 * (D/32) * 40 = 69_120` bytes (aligned
   to 64 B; the buffer is `NMAX * max(D,3072)/32 * 40`, far larger). Define this constant next to
   `q4_pf` and assert `xq_o + n*o_blocks*40 <= b.xq.bytes`. No new buffer/slice. If a future `q4_pf`
   region grows, both host and shader must be updated together.
2. **Gate** (new toggle `CHERRY_ATTN_MERGE_Q4O=1`, off until A/B lands): equivalent to the `q4`
   eligibility in `mmv_l_q4` at `engine.rs:1870-1877` for `attn_output.weight`, plus
   `!k.pf() && !(k.n >= 2 && pf_fam("dense")) && !k.emu && !self.prof && !qattn` and
   `1 <= k.n <= 8`. Mismatched weight format/acc/prefill -> old `x_quant` path.
3. **Push** at `engine.rs:3654-3657`: `.p(if fused { xq_o } else { 0u64 }).u(o_blocks as u32)`;
   assert 60 bytes. The QSA push at `engine.rs:3642-3646` is unchanged (56 bytes).
4. **`mmv_l_q4`**: add a way to pass the pre-quantized `o` input (e.g. `xq_pre` argument on
   `mmv_l`/a `mmv_l_prexq` wrapper used only at the `o` call site). Relax the current
   `&& (xq_pre == 0 || t.k() == D)` condition at `engine.rs:1876` to accept a caller-provided
   region when `t.k() % 32 == 0` and the caller proves the region holds `n * t.k()/32 * 40` bytes.
   `o`'s K = 3072 is intentionally **not** D = 2304; do not special-case D in the shader.
   Update the doc comment at `engine.rs:1853-1861` to state that `K` may differ from `D` for a
   caller-supplied region.
5. **Barriers**: x_quant's two barriers per visit disappear. The pre-barrier (WAR against earlier
   xq readers) is already covered by `rec.group_end(g)` at `engine.rs:3638`, which precedes the
   merge dispatch. The post-barrier (RAW into the dot4 reader) must be preserved: emit exactly one
   `rec.barrier(g)` after the fused `attn_merge` dispatch and before the `o` `mmv_l` call. Report
   the honest count — **96 x_quant barriers removed, 48 RAW barriers re-emitted, net −48 barriers
   and −48 dispatches per step**. Only if a replay/stress gate proves coherent cross-dispatch reads
   (`GU32` in the consumer) are safe may this last barrier be removed in a later attempt; it is not
   part of this ROI. Do not use `AUX_NO_GROUPS=1` results as proof.
6. Keep `b.att` f32 writes on in this attempt: they are the golden parity output and no code
   change is needed for other readers. Do not remove them "while here".

### 17b.4 Verification (17b)

- Extend the `selftest --filter attn_merge` fixture:
  - Dispatch baseline `attn_merge_ref` with `xq_o = 0`, then `x_quant.comp` on the resulting f32
    `att` row(s) into a reference Q8_1 slice; dispatch candidate `attn_merge` with `xq_o != 0` on
    identical partials/gate; compare **all `n*96*40` bytes** (packed i8 words and the dx/sum f32
    bits) byte-for-byte, plus the f32 `att` output bitwise. Cover `n in {1, 4, 8}`, `rot in {0,4}`,
    wave32 and wave64 pipelines, and zero/negative/NaN-free gate values.
  - Verify `xq_o == 0` candidate path is bit-identical to the reference shader (legacy fallback).
  - Run the fixture with `AUX_POISON_SCRATCH=1` and with two submissions of the same CB to catch
    stale-region and replay issues.
- Full gates: compile/spirv-val, `RADV_DEBUG=shaderstats` (0 spills/scratch, wave32 <= 64 VGPRs),
  full `selftest`, `spec-check --widths 0,3` on `ref/long` and `g2/deep131072` 0 mismatches.
- `AUX_PROF=1` gate: baseline `bench-ram 32768` must show 48 `x_quant` dispatches attributable to
  `label = "o"` per step; candidate must show 0 for that label and an unchanged count for the
  q/k/v/head/MoE labels. If other labels change, the gate failed.
- Paired `bench-ram 32768` A/B as in §0.9. Land only if candidate median wins in all reps with
  identical greedy output. Otherwise leave `CHERRY_ATTN_MERGE_Q4O=0` and record the numbers.

## 17.5 Files touched by ROI #17

- `engine/shaders/attn_merge.comp`, `engine/shaders/attn_qsa_merge.comp` (unroll).
- New test-only `engine/shaders/attn_merge_ref.comp`, `engine/shaders/attn_qsa_merge_ref.comp`.
- `engine/src/engine.rs` (~1957-1970, 3654-3666, 1870-1885): push, gate, barrier, `mmv_l` xq_pre.
- `engine/src/selftest.rs` (new `attn_merge` filter + fixture).
- `bespoke-infer/kernel-kb/index.md`, `records/2026-12-01_attn-merge-unroll_attempt01.md`,
  `records/2026-12-01_attn-merge-q4o_attempt01.md` (and `deadends.md` on rejection).

---

## 18. Final acceptance matrix

| Item | Gate | Pass condition |
| --- | --- | --- |
| ROI #16 shader | `glslc`, `spirv-val`, shaderstats | clean, 0 spills/scratch |
| ROI #16 correctness | `selftest --filter router_gemv1` | 16/16 seeds, `rlog`/`ids`/`rw` bits equal, `rdone == 0`, replay clean |
| ROI #16 parity | `spec-check --widths 0,3` long + deep | 0 mismatches |
| ROI #16 speed | paired `bench-ram 32768` A/B | candidate faster in all reps; numbers recorded, no floor claim |
| 17a correctness | `selftest --filter attn_merge` vs ref shaders | 0 bit differences in every listed shape; KL path only with sign-off |
| 17b correctness | Q8_1 byte compare + `spec-check` | all 40 B/block equal, 0 spec mismatches |
| 17b dispatch count | `AUX_PROF=1 bench-ram` | `o` x_quant 48 -> 0, other labels unchanged |
| 17a/17b speed | paired `bench-ram 32768` A/B | candidate faster in all reps; both opt-out toggles verified |
| Regression | full `selftest`, vision 6/6, service `:8088` healthy | 0 FAIL, service active after EXIT trap |
| Knowledge | kernel-KB records + index + any dead-end lines | every attempt documented with commands and measured numbers |

Rollback: `CHERRY_ROUTER_GEMV1` unset, `CHERRY_ATTN_MERGE_UNROLL4=0`,
`CHERRY_ATTN_MERGE_Q4O` unset restores the current default path in one env change each. The
known-good fallback remains `/mnt/dura/inkling/lkg-L013/` (tag `lkg-L013`); never modify it.
