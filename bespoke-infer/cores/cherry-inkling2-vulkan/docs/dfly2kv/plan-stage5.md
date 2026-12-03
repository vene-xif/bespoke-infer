# Stage 5 Plan: Decode Graph Fusions, Deduplicated Loop Controls, On-Device Top-K & Prefill Tuning (`L-005`)

## Context & Ground Rules
We are working on `bespoke-infer/cores/cherry-inkling2-vulkan` in `/home/vene/Projects/Bespoke-inkling` on CHERRY (`AMD Radeon RX 6900 XT`, `gfx1030`, 16 GiB VRAM, RDNA2 wave32, Mesa RADV).
Current state after `L-004`:
- Decode (`CHERRY_KV=k6v6`, 1 seq, replay ON, median of 64 steps):
  - depth 0: `10.8 ms` (`92.7 tok/s`)
  - depth 8k: `12.0 ms` (`83.6 tok/s`)
  - depth 32k: `12.8 ms` (`77.8 tok/s`)
  - depth 131k: `16.2 ms` (`61.7 tok/s`)
  - depth 250k: `20.4 ms` (`49.1 tok/s`)
- Dispatches per token: `1,715`
- Temporary `.f32` logit dumps for G2 (`cmp_logits.py`) MUST be written to `/mnt/off/bespoke/g2/` and deleted immediately after comparison (NEVER write multi-GB files to `/tmp` or `/`).
- Follow `CLAUDE.md` ground rules:
  - Every optimization gets a ledger toggle (`CHERRY_NO_*=1`).
  - Record every kernel attempt (adopted, neutral, or rejected) in `bespoke-infer/kernel-kb/records/2026-11-25_<operator>_<attemptNN>.md` and update `bespoke-infer/kernel-kb/index.md` (and `deadends.md` if rejected).
  - Append `L-005` to `bespoke-infer/cores/cherry-inkling2-vulkan/engine/LOG.md` and update `SPEC.md` if needed.

---

## Task 1: Loop-Control Pre-Norm Deduplication + Batched 3-Output `rmsnorm` (`ctrl` & `rmsnorm`)

### Problem Analysis
Look at `Engine::control_stages` (`engine/src/engine.rs:1278-1332`) and `rmsnorm.comp`:
1. On passes 2 and 3 (24 slots per token), `visit()` runs `self.controls(k, rec, lw, &cs)` for the 3 attention inputs `(q, k, v)`:
   `cs = [(0, src[0], msg(0), Some((b.nrm[0].addr, gains[0]))), (1, src[1], msg(1), Some((b.nrm[1].addr, gains[1]))), (2, src[2], msg(2), Some((b.nrm[2].addr, gains[2])))]`.
2. In `control_stages`:
   - First, `ctrl` mode 0 runs 3 dispatches (`grid = (k.n, 2, 1)`), each norming `cur` (`half_ = 0`) into `c.cg[0..D)` and `msg` (`half_ = 1`) into `c.cg[D..2D)`.
   - **Redundancy on all 20 SWA loop slots (`!full`)**: `src[0] == src[1] == src[2] == b.inp[0].addr`! So for `i = 1, 2`, `cur` is the **exact same vector** `src[0]` being RMS-normed 3 times into `ctl[0].cg[0..D)`, `ctl[1].cg[0..D)`, `ctl[2].cg[0..D)`!
   - Even better: look at `ctrl.comp` mode 0 (`engine/shaders/ctrl.comp:19-36`):
     Can a single `ctrl` mode-0 dispatch handle up to 3 controls at once, OR when `i > 0 && cur == cs[0].1` can `ctrl` mode 0 write `norm(cur)` to all 3 `ctl[0..3].cg` buffers in one workgroup while norming `msg(0), msg(1), msg(2)` in `half_ = 1, 2, 3` (`grid.y = 4` instead of `3 × 2 = 6` workgroups in 3 dispatches)?
     Let's check! If `ctrl.comp` mode 0 takes `cur0, cur1, cur2, msg0, msg1, msg2, cg0, cg1, cg2` (or if we pass an array in push constants, or keep `ctrl.comp` simple):
     Wait — check how many push constants fit (`128` bytes max on some devices, RADV supports 128–256 bytes, let's check current max push constant size in `shaders/*.comp`: `mix_b.comp` has `6*8 + 8 + 8 + 8 + 8 + 3*8 + 4*4 + 4 = 124` bytes!).
     Even simpler and cleaner:
     In `ctrl.comp` mode 0, if we support batching up to 3 `(cur, msg, cg)` triples or sharing `cur`:
     Wait: if `cs.len() == 3` and `cs[0].1 == cs[1].1 && cs[1].1 == cs[2].1` (which is true on all 20 SWA loop slots where `src[0] == src[1] == src[2]`!):
     - When `half_ == 0`: the workgroup norms `cur` once and stores `x[j] * sa` to `cg0[0..D)`, `cg1[0..D)`, AND `cg2[0..D)`!
     - When `half_ == 1, 2, 3`: the workgroup norms `msg(half_ - 1)` and stores to `cg_{half_-1}[D..2D)`!
     - And on the 4 full-attention loop slots where `src[0], src[1], src[2]` are contiguous in `b.inp[0..3]` (`stride = NMAX * D`) and `msg(0..3)` are contiguous in `b.msgs` (`stride = NMAX * D`), 1 dispatch with `grid.y = 6` (`half_ = 0..5`) can norm all 3 `cur`s and all 3 `msg`s in a **single dispatch** instead of 3 dispatches!
3. Second, look at the trailing `ctrl_norm` after `ctrl_post` (`engine/src/engine.rs:1320-1330`):
   - Currently, after `ctrl_post`, it loops `for c in cs` and issues **3 separate `rmsnorm` dispatches** of `(k.n, 1, 1)` workgroups each (`72` dispatches per token!).
   - Look at `rmsnorm.comp`: at `k.n = 1`, each dispatch launches **only 1 workgroup of 256 threads** (using 1 of 80 CUs!) and does scalar `F32` loads.
   - If we extend `rmsnorm.comp` (or add a mode / grid.y in `rmsnorm.comp`) so that `gl_WorkGroupID.y` indexes up to 3 `(x, y, w)` triples (`x0, y0, w0, x1, y1, w1, x2, y2, w2` in push constants, `grid = (n, count, 1)` where `count in 1..=3`), then:
     - All 3 post-`ctrl_post` norms in `control_stages` run in **1 dispatch** (`grid = (k.n, 3, 1)`) instead of 3 dispatches (`48` dispatches/token eliminated)!
     - Also on Pass 1 full-attention layers without `rq` (`engine.rs:1056-1058`), the 3 `rmsnorm` dispatches collapse into 1 dispatch!
   - Also check `rmsnorm.comp` itself: `D = 2304 = 256 * 9` (an exact multiple of `256` and `1024 = 256 * 4`, `3072 = 256 * 12`). Using `vec4` loads (`V4`) when `D % 1024 == 0` or keeping the 12-float unrolled loop with batched `grid.y` makes `rmsnorm` both fewer dispatches and faster.
   - Gate this behind `CHERRY_NO_BATCH_NORM=1`.

---

## Task 2: Fused Router Projection + Top-8 Selection (`router_fused.comp`) AND `ctrl_down` Tuning

### Problem Analysis
Look at the ungrouped depth-0 profile:
- `router` (`ffn_gate_inp` `[2304 -> 128]` F32 mat-vec + `router.comp` top-8 selection):
  - Currently **2 dispatches + 1 barrier per visit** = **96 dispatches + 48 barriers per token**, costing `0.64 ms/step`!
  - Why? `ffn_gate_inp.weight` is `[K=2304, M=128]` in `F32` (`128 * 2304 * 4 = 1,179,648` bytes = 1.125 MiB).
  - At batch 1 (`k.n == 1`), `mmv.comp` launches 128 waves (1 wave of 64 threads per row), writes 128 floats to `b.rlog` in VRAM, hits a full pipeline barrier, and then `router.comp` launches **1 workgroup** of 128 threads to read `b.rlog`, add bias, rank top-8, and write `ids[8]` + `rw[8]`.
- What about `ctrl_down` (`loop_{q,k,v,ffn}_ctrl_down.weight`, `[K=4608, M=64]` in `F32`, `64 * 4608 * 4 = 1,179,648` bytes = 1.125 MiB)?
  - On passes 2 and 3, `ctrl_down` runs 4 times per visit × 24 visits = **96 dispatches/token**, costing `0.63 ms/step`!
  - In `tune-03-00.0.json`, both `v15-f0-k2304-m128-rb9216-dense-nb1` (`ffn_gate_inp`) and `v15-f0-k4608-m64-rb18432-dense-nb1` (`ctrl_down`) picked choice `0` (`mmv.comp`)!
  - Why did `mmv6` lose to `mmv` on `FMT=0 (F32)` when `M=64` or `M=128`?
    Look at `gpu::mmv6_rpw(0, k)`:
    For `K=2304` (`G=72`) or `K=4608` (`G=144`), `mmv6_rpw` returns **`8` rows per wave** (`8` lanes per row)!
    At `M=64` and `RPW=8`: `64 / 8 = 8` waves total across the ENTIRE GPU (with `WAVES=4`, only **2 workgroups** on an 80-CU GPU — 97.5% of the CUs sit completely idle!).
    At `M=128` and `RPW=8`: `128 / 8 = 16` waves total (with `WAVES=4`, only **4 workgroups** on an 80-CU GPU!).
    Whereas `mmv.comp` has `1` row per 64-lane wave (`64` workgroups for `M=64`, `128` workgroups for `M=128`), so `mmv.comp` occupies 64–80 CUs!
  - Look at why `mmv.comp` itself can be improved or `mmv6` can beat it for `FMT == 0`:
    1. In `mmv.comp` (`FMT=0`, `K=2304` or `4608`):
       Each wave of 64 threads processes 1 output row (`M=64` or `128` workgroups). If we have `WAVES = 2` or `4` rows per workgroup in `mmv` (or in `mmv6` with `RPW = 1` or `2` when `FMT == 0`!), then all 2 or 4 rows in the workgroup share `XS` (the input vector `x` staged in LDS once per workgroup!), AND `K=2304` has `G=72` groups of 32 floats (`576` `vec4`s).
       Wait: with `64` lanes per row (1 wave per row, `RPW = 1`), `576` `vec4`s divided by `64` lanes is **9 `vec4`s (`36` floats) per lane** — an EXACT multiple of 64 (`64 * 9 = 576` `vec4`s = `2304` floats; for `K=4608`, `64 * 18 = 1152` `vec4`s = `4608` floats)!
       Whereas in `mmv.comp`, a unit is `8` floats (`2` `vec4`s), so `K=2304` is `288` units: `288 = 4 * 64 + 32`, which means on the 5th iteration (`u0 = 256`), **32 of the 64 lanes in `mmv.comp` are predicated off (`act = false`) and do nothing!**
       Read `mmv.comp:78-99` again!
       `uint units = p.K >> 3;` (`2304 >> 3 = 288`).
       `for (uint u0 = 0u; u0 < units; u0 += 64u)` -> iterations `u0 = 0, 64, 128, 192, 256`. At `u0 = 256`, `u = 256 + t < 288` is only true for `t < 32`! On `gfx1030` (wave32), subgroup 0 (`t = 0..31`) does 5 iterations while subgroup 1 (`t = 32..63`) does 4 iterations and waits at the `wg_sum` barrier!
       And for `K=4608` (`units = 576 = 9 * 64`), `576` is a multiple of 64, so `mmv.comp` does 9 full iterations, reading `x` from cache in every single workgroup.
    2. What if in `mmv6.comp` (or `gpu::mmv6_rpw`), for `FMT == 0` when `M <= 128` ( wait: `mmv6_rpw` currently takes `(fmt, k)`, not `m`! If we pass `m` or add a small-`M` F32 mode, or even simpler: in `mmv6_rpw(fmt, k, m)`):
       Wait: in `mmv6.comp`, `LPR = 64 / RPW` lanes per row, where each lane processes `group_dot(wr, g)` for `g = ib, ib + LPR, ... < G` (each group `g` is 32 floats = 8 `vec4`s).
       For `K = 2304` (`G = 72`) and `K = 4608` (`G = 144`):
       - At `RPW = 2` (`LPR = 32` lanes per row, i.e. 1 RDNA2 wave32 per row!): `72 % 32 != 0`.
       - At `RPW = 8` (`LPR = 8` lanes per row): `72 / 8 = 9` groups/lane, `144 / 8 = 18` groups/lane (exact!), and `M = 64` has `8` waves (`8` WGs at `wv=1`), `M = 128` has `16` waves (`16` WGs at `wv=1`).
       - Why didn't `mmv6` win on `K=4608, M=64`? Because at `RPW = 8`, `M = 64` only launches `8` waves (`8` CUs out of 80)!
       - What if for `FMT == 0` in `mmv.comp` (when `EMU == 0 && NB == 1 && MOE == 0`), we add a fast path for `FMT == 0 && (p.K & 255u) == 0u` where each of the 64 threads strides by `vec4` (`V4(wr).v[i]` dotted with `V4(xr).v[i]` for `i = t; i < (p.K >> 2); i += 64u`)?!
         Let's check that math!
         For `K = 2304`: `p.K >> 2 = 576` `vec4`s. `576 / 64 = 9` `vec4`s per thread!
         Every single one of the 64 threads in the workgroup does **exactly 9 `vec4` loads (`V4`)** — ZERO idle threads on the 5th iteration, ZERO `dq8()` function overhead, and coalesced 16-byte `V4` loads across consecutive lanes (`t = 0..63` reads `vec4` `0..63` = `1024` floats = `4096` bytes coalesced per step)!
         And for `K = 4608`: `p.K >> 2 = 1152` `vec4`s. `1152 / 64 = 18` `vec4`s per thread! Coalesced 16-byte `V4` loads across all 64 threads!
         Let's compare memory access pattern in `mmv.comp` today vs `V4` coalesced stride:
         Today in `mmv.comp`: thread `t` calls `dq8(0, ..., wr, u, w)` which reads `F32(wr + u * 32)` (32 bytes per thread = 2 `vec4`s per thread, stride 32 bytes between lanes), and `K=2304` has `288` units so iteration 5 has 32 idle threads!
         With `V4` stride (`i = t; i < K4; i += 64u`): thread `t` reads `V4(wr).v[i]` and `V4(xr).v[i]` (stride 16 bytes between adjacent lanes = **perfect RDNA2 L0/L1 cache-line coalescing**, 128 bytes per 8 lanes!), and `576` is an exact multiple of 64 (`9` iterations, 100% lane utilization on both `K=2304` and `K=4608`)!
         AND on `ctrl_down`, in `control_stages`, for the 3 attention controls `(q, k, v)`, we currently issue 3 separate `mmv_l("ctrl_down")` dispatches of `64` workgroups each (`192` WGs across 3 dispatches). That's already in a `group_begin_t("L1293")` group (no barrier between the 3 dispatches)!
    3. Even better for `router`: can we ALSO test fusing `ffn_gate_inp` (`[2304 -> 128]` F32) + `router.comp` into a single dispatch or testing the `V4`-coalesced `mmv.comp`?
       Wait: why not test BOTH:
       - First, add the `FMT == 0 && EMU == 0 && (p.K & 255u) == 0u` coalesced `V4` fast path in `mmv.comp` (gated or specialization constant, bit-identical or within FP reassociation — check G1/G2/G3/G4!).
       - Second, check if fusing `ffn_gate_inp` + `router` into `router_fused.comp` (or keeping `mmv` + `router` if 128 WGs + 1 WG is faster than 1 WG of 128 rows) is a win!
       Wait: think carefully about `router_fused.comp`!
       If `router_fused.comp` runs 1 workgroup per batch row `r` (`grid.x = k.n = 1`), then **1 single workgroup** of 256 or 512 threads would have to read the entire `1.125 MiB` `ffn_gate_inp.weight` matrix (`128 × 2304` floats)!
       On an 80-CU GPU (40 WGPs), 1 workgroup on 1 CU cannot saturate 500+ GB/s VRAM/Infinity Cache bandwidth (a single CU only gets ~15–25 GB/s, which would take `1.125 MB / 20 GB/s = 56 µs × 48 = 2.7 ms` — the exact same trap as `mix_fused` in `deadends.md`!).
       Aha!! Good catch! Do NOT fuse `ffn_gate_inp` (`1.125 MiB`) into a single workgroup!
       Instead, why did `ffn_gate_inp` + `router` take `0.64 ms` and `ctrl_down` take `0.63 ms`?
       Because both `ffn_gate_inp` (`128` rows × `2304` F32) and `ctrl_down` (`64` rows × `4608` F32) use `mmv.comp` (`FMT = 0`), where:
       - `dq8(0, ...)` loads 8 scalar `F32(row + u * 32u).v[j]` floats per thread (32-byte stride across lanes, uncoalesced scalar loads!)
       - For `K = 2304` (`units = 288`), `288 % 64 = 32`, leaving the second wave32 subgroup idle on the 5th iteration!
       - And for `ctrl_down` (`M = 64`), `mmv.comp` only launches `64` workgroups of 64 threads (`2` waves32 per WG = `128` waves32 total).
       What if in `mmv.comp` (for `FMT == 0 && EMU == 0`) we use `V4` coalesced loads (`i = t; i < (p.K >> 2); i += 64u`), AND what if in `mmv6.comp` we allow `RPW = 2` (`32` lanes per row = 1 wave32 per row, `2` rows per 64-thread wave, with `XLDS = 1` staging `x` in LDS!) when `FMT == 0 && G % 32 != 0`?
       Wait: in `mmv6.comp`, a "group" `g` is 32 floats (`8` `vec4`s). For `K=2304`, `G=72`; for `K=4608`, `G=144`.
       What divisors do `72` and `144` share?
       `72 = 8 × 9 = 4 × 18 = 2 × 36`.
       Wait: `LPR` (lanes per row) in `mmv6.comp` must be a power of two (`<= 64`) because of the butterfly reduction:
       ```glsl
       if (LPR >= 32u) acc += subgroupShuffleXor(acc, 16u);
       if (LPR >= 16u) acc += subgroupShuffleXor(acc, 8u);
       if (LPR >= 8u) acc += subgroupShuffleXor(acc, 4u);
       if (LPR >= 4u) acc += subgroupShuffleXor(acc, 2u);
       if (LPR >= 2u) acc += subgroupShuffleXor(acc, 1u);
       ```
       And `72` is divisible by `8` (`72 / 8 = 9`), and `144` is divisible by `16` (`144 / 16 = 9`) and `8` (`144 / 8 = 18`)!
       Wait: what if in `mmv.comp`, for `FMT == 0 && EMU == 0`, each lane `t` (`0..63`) reads `V4(wr).v[i]` and `V4(xr).v[i]` for `i = t; i < K4; i += 64u`?
       At `64` threads per row:
       - For `K = 2304`, `K4 = 576 = 64 × 9` (exact! Every lane does 9 `vec4` dots!).
       - For `K = 4608`, `K4 = 1152 = 64 × 18` (exact! Every lane does 18 `vec4` dots!).
       - For `K = 64`, `K4 = 16` (`mmv6` handles `K=64` with `RPW=32`).
       Let's also check: in `control_stages`, for the 3 attention controls `(q, k, v)`, we have 3 `ctrl_down` matrices (`loop_q_ctrl_down`, `loop_k_ctrl_down`, `loop_v_ctrl_down`), each `[4608 -> 64]` F32. They are already dispatched inside `rec.group_begin_t("L1293") .. rec.group_end(g)`. With `mmv.comp` using coalesced `V4` loads (`9` or `18` `vec4`s per lane), both `ffn_gate_inp` (`48` calls/tok) and `ctrl_down` (`96` calls/tok) will use 100% of all 64 lanes with 16-byte coalesced `V4` loads!

---

## Task 3: On-Device Top-K / Argmax Candidate Reduction for Decode (`topk.comp`)

### Problem Analysis
Look at `Engine::run` (`engine/src/engine.rs:1610-1613`):
```rust
let lg = &c.mb[0].logits;
let out = (0..nout).map(|r| lg.read::<f32>(r * self.hp.vocab, self.hp.vocab_used)).collect();
```
On **every single decode token**:
1. The GPU writes `200,058` floats (`800,232` bytes ≈ 0.8 MB) into `mbb.logits` (`Place::Readback`, host-cached system RAM over PCIe 3.0 ×16).
2. Then the CPU allocates a new `Vec<f32>` of `200,058` floats (`800 KB`) and `memcpy`s all `800 KB` out of `mbb.logits`.
3. Then in `bench-depth`, the returned `Vec<Vec<f32>>` is immediately dropped without even looking at it!
4. And in `serve.rs` (`sample_next`), when `job.n_probs == 0`, `job.constraint.lock().unwrap().is_none()`, and `bespoke_serve::sampler::cands_exact(&job.params)` (or `job.params.temperature <= 0.0` greedy):
   We only need the **top-32 `(token_id, logit)` pairs** (`256` bytes!) instead of reading and scanning `200,058` floats (`800 KB`) on the CPU!

Let's design this cleanly so it accelerates both `serve` AND `bench-depth` without breaking `forward`, `multi-check`, `decode-check`, or `state-check`:
1. Create `engine/shaders/topk.comp`:
   - Finds the top-32 `(token_id, logit)` pairs per output row `r in 0..nout` from a device-local logits buffer (or from `mbb.logits`) in two fast stages (or 1 workgroup of 256 threads if 2-stage: stage 1 across `64` workgroups per row reduces `200,058` logits to `64 × 32 = 2048` candidates, or even simpler: `head` writes `mbb.logits_dev` in `DeviceOnly` VRAM when using `topk`, OR `head` writes `mbb.logits` as today, and `Engine::run_cands` / `Engine::run_bench` avoids the 800 KB CPU alloc+copy!).
   - Wait: let's check where `mbb.logits` lives!
     In `Card::new` (`engine.rs:435`): `let logits = rb.alloc(&g, NOUT * hp.vocab * 4)?;` where `rb` is `Place::Readback` (system RAM mapped cached on CPU, written by GPU over PCIe).
     Wait: when `head` (`mmv6`, `201,024` rows) writes `201,024` floats to `mbb.logits` (`Place::Readback`), those `804 KB` of writes go over PCIe 3.0 ×16 during `head`, and then `lg.read::<f32>(0, 200_058)` on the CPU copies `800 KB` from the mapped `Readback` buffer into a newly allocated `Vec<f32>`!
     Wait: how long does the CPU `lg.read::<f32>(0, 200_058)` + `Vec<f32>` allocation take in `bench-depth`?
     In `bench-depth` (`src/main.rs:163-172`), `let t = std::time::Instant::now(); e.run(...)?; times.push(t.elapsed())` measures the wall-clock time of `e.run()`, which INCLUDES:
     - `write_tick` (writing `1` embedding row = 9 KB + tick block = 32 KB to BAR)
     - `gpu::submit` + `gpu::wait`
     - `lg.read::<f32>(0, 200_058)` (allocating 800 KB on the heap + copying 800 KB from `Readback` memory on the CPU!)
     And if `mbb.logits` is in `Place::Readback`, what if `mbb.logits_dev` is in `Place::DeviceOnly` (VRAM) and `mbb.cands` (`NOUT * 32 * 8` bytes = `16 KB`) is in `Place::Readback`?
     Let's check!
     - When `Engine::run(&mut self, batch: &Batch)` is called (by `forward`, `state-check`, `multi-check`, `decode-check`, or `serve` when full logits are needed for grammar constraints / penalties / `n_probs > 0`), we need full `[nout][vocab_used]` logits in `mbb.logits` (`Place::Readback`).
     - When `Engine::run_cands(&mut self, batch: &Batch) -> Result<Vec<Vec<(u32, f32)>>>` is called (by `serve` when `cands_exact(&job.params) || job.params.temperature <= 0.0` and no grammar constraint / `n_probs == 0`, AND by `bench-depth` unless `CHERRY_NO_TOPK=1`):
       1. `head` writes to `b.logits_dev` in `Place::DeviceOnly` (VRAM, `NOUT * hp.vocab * 4` = `51.4 MiB` — zero PCIe write traffic during `head`!).
       2. `topk.comp` runs on the GPU, reducing the `200,058` logits in `b.logits_dev` to the top-32 `(u32 token, f32 logit)` pairs per output row in `mbb.cands` (`Place::Readback`, only **256 bytes** per output row over PCIe!).
       3. The CPU reads only `32` `(u32, f32)` pairs (**256 bytes** instead of **800,232 bytes**!) from `mbb.cands`!
     Let's check how fast `topk.comp` is on `200,058` floats in VRAM:
     `200,058 × 4 bytes = 800 KB`. At 500 GB/s VRAM bandwidth (+ Infinity Cache, where `head` just wrote those 800 KB!), reading 800 KB from Infinity Cache takes **< 2 µs**!
     Whereas writing 800 KB over PCIe 3.0 ×16 + allocating 800 KB on the CPU + copying 800 KB on the CPU + scanning 800 KB on the CPU in `sampler::sample` takes **~200–400 µs per token**!
   - Let's verify how `topk.comp` should work so it is 100% exact (ties broken by lower token id, matching `bespoke_sdk_sample::top_k_ids`):
     - Two-pass or single-pass? Two tiny dispatches (or 1 dispatch for stage 1 + 1 dispatch for stage 2):
       - **Stage 1 (`topk.comp`, `STAGE = 0`)**: `grid = (64, nout, 1)`, `local_size_x = 256`.
         For output row `r = gl_WorkGroupID.y`, workgroup `wg = gl_WorkGroupID.x` (`0..64`) scans tokens `i = wg * 256 + t` with stride `64 * 256 = 16,384` up to `vocab_used` (`200,058`, ~13 tokens per thread).
         Wait: in Stage 1, do we even need top-32 per workgroup, or can each of the 256 threads in `wg` find its own local top-1 (or top-2), or can `topk.comp` find top-32?
         Wait: if a single cluster of 32 tokens all fell into the same workgroup mod 16384, keeping only top-1 per thread (`256` threads) could theoretically miss if 2 of the global top-32 landed on the same thread `i % 16384`!
         Wait: if each workgroup `wg in 0..64` reduces its slice to its **exact top-32** in LDS (or if each thread `t in 0..256` keeps its local top-1 when we only need argmax, NO — for top-32 exactness, any of the 32 winners could collide on a thread if a thread checks 13 tokens!).
         How do we guarantee **100% mathematical exactness** for top-32 with zero possibility of thread collision?
         Simple! In Stage 1 (`64` workgroups of `256` threads):
         Have the 256 threads in workgroup `wg` cooperatively find the top-32 of the `~3,126` tokens assigned to `wg` (`tok_start = wg * 3136`, `tok_end = min((wg + 1) * 3136, vocab_used)`):
         Wait: `3136 = 256 * 13` (`64 * 3136 = 200,704 >= 200,058`)!
         Each thread `t` loads at most `13` tokens `v[0..12]` into registers (`id[0..12] = tok_start + t + 256 * j`).
         Then in a loop of `k = 0..32` iterations:
         - Each thread finds the max `(best_v, best_id)` among its 13 registers.
         - A single workgroup reduction (`wg_max` on `best_v`, then `subgroupMin` / `wg_min` on `best_id` among threads with `best_v == max_v`) selects the workgroup's `k`-th winner `(win_id, win_v)`, writes it to `part_cands[(r * 64 + wg) * 32 + k]`, and the thread holding `win_id` sets that register to `-3.0e38`!
         - Then **Stage 2 (`topk.comp`, `STAGE = 1`)**: `grid = (1, nout, 1)`, `local_size_x = 256`.
           Reads the `64 * 32 = 2,048` candidate `(id, val)` pairs (`8` pairs per thread in registers!) and runs the exact same 32-step workgroup max-and-clear loop to write the final 32 `(id, val)` pairs to `mbb.cands[r * 32 .. (r + 1) * 32]`!
         Let's check that!
         - Does any top-32 candidate EVER get dropped? **Never!** Because Stage 1 extracts the exact top-32 from each of the 64 disjoint partitions of `0..200,058`, and Stage 2 extracts the exact top-32 from the union of those `64 × 32 = 2,048` candidates!
         - How many registers per thread? `13` floats in Stage 1, `8` floats + `8` uints in Stage 2!
         - How long does Stage 1 (64 WGs reading 800 KB from Infinity Cache) + Stage 2 (1 WG reducing 2,048 pairs) take? **~15–20 µs total on GPU**, while saving **800 KB of PCIe write + 800 KB of CPU alloc/memcpy + 800 KB of CPU top-k scan (~300+ µs)**!
         - Add a selftest for `topk.comp` in `selftest.rs` comparing GPU top-32 against CPU `top_k_ids` on random 200,058-element logit vectors (including ties) to verify bit-identical `(id, logit)` pairs!
         - Gate behind `CHERRY_NO_TOPK=1`.

---

## Task 4: Prefill `gemm2` & `split_k` RDNA2 80-CU Tuning

### Problem Analysis
Look at `split_k` in `engine/src/engine.rs:197-203`:
```rust
fn split_k(rows: usize, k: usize) -> usize {
    let mut ks = 1;
    while std::env::var("AUX_NO_SPLITK").is_err() && rows * ks * 2 <= 2048 && rows.div_ceil(128) * ks < 32 && k % (16 * ks * 2) == 0 && k / (ks * 2) >= 128 {
        ks *= 2;
    }
    ks
}
```
- The threshold `rows.div_ceil(128) * ks < 32` was sized for the 36-CU RX 580 (`gfx803`) on `aux`!
- On CHERRY's 80-CU RX 6900 XT (`gfx1030`), test raising the tile threshold in `split_k` (e.g., `CHERRY_SPLITK_TILES` default `64` or `80`, vs `32`) and benchmark prefill throughput with:
  `target/release/cherry-inkling2-vulkan forward /mnt/dura/models/inkling2/ref/long.tokens /mnt/off/bespoke/g2/pf.f32 --last-only --chunk 512` and `--chunk 1024`.
- Also test `AUX_GU` / `AUX_DN` tile combinations on `long.tokens --last-only --chunk 512` and `--chunk 1024`. Keep whatever improves prefill throughput and passes G2/G3/G4.

---

## Verification & Deliverables (`L-005`)
1. Run `cargo build --release -p cherry-inkling2-vulkan`.
2. Run G1: `target/release/cherry-inkling2-vulkan selftest` (must pass 100%, including the new `topk` and `mmv` F32 tests).
3. Run paired A/B benchmarks on `bench-depth --depths 0,8192,32768,131072,250000 --seqs 1 --steps 64` with `CHERRY_KV=k6v6` comparing default (`L-005`) vs each new toggle (`CHERRY_NO_BATCH_NORM=1`, `CHERRY_NO_MMV_F32_V4=1`, `CHERRY_NO_TOPK=1`).
4. Run ungrouped profile `CHERRY_KV=k6v6 AUX_NO_GROUPS=1 AUX_PROF=1 target/release/cherry-inkling2-vulkan bench-depth --depths 0,250000 --seqs 1 --steps 16` to verify per-stage time and dispatch count reduction.
5. Run prefill benchmark on `long.tokens --last-only --chunk 512` and `--chunk 1024`.
6. Run G2 (`forward` on `short.tokens` and `long.tokens` at `k8v8` and `k6v6`, output to `/mnt/off/bespoke/g2/`, verify with `python3 bespoke-infer/cores/cherry-inkling2-vulkan/tools/cmp_logits.py`, then delete the temporary `.f32` files), G3 (`multi-check` and `decode-check`), and G4 (`state-check`).
7. Record kernel-kb entries in `bespoke-infer/kernel-kb/records/2026-11-25_*`, update `bespoke-infer/kernel-kb/index.md`, append `L-005` to `bespoke-infer/cores/cherry-inkling2-vulkan/engine/LOG.md`, and run `bespoke-infer/cores/cherry-inkling2-vulkan/deploy/install.sh`.
