# Loop controls: audit + plan to cut 1.29 ms/step by >=40 %

Date 2026-11-30. Core `bespoke-infer/cores/cherry-inkling2-vulkan` (gfx1030, RX 6900 XT, D = 2304).
Read-only audit: no repo file, service, cargo or GPU run. Line anchors are the working tree now
(`engine.rs` is mid-edit by another worker; every anchor quotes its symbol).

---

## 1. What the 1.29 ms actually is

`controls()` (engine.rs:3018) -> `control_stages()` (3032), called twice per message visit
(attn cs = 3 controls at 2369, ffn cs = 1 at 2850). 24 message visits/step (12 loop layers x
passes 2-3). Per visit: 4 barrier groups x 2 calls, 12 dispatches.

| stage (tag) | dispatches/step | grid at n=1 | bytes/step | measured | effective BW |
|---|---:|---|---:|---:|---:|
| pre-norm `ctrl` mode 2 / mode 0 | 48 | (1,4..6) = 4-6 WG x256 | 3.5 MB | 0.18 | latency only |
| `ctrl_down` | 96 | (64,1,1), 64 thr = **64 waves** | 113 MB | 0.61 | **186 GB/s** |
| `ctrl_post` gain+forget+gate | 96 | (36,1,1) = **36 WG x128** | 113 MB | 0.50 | **227 GB/s** |
| `ctrl_norm` (rmsnorm_n) | 48 | (1,3;1) | 1.8 MB | ~0 (inside mix tags) | - |
| **total** | **288 / 192 epochs** | | **~232 MB** | **1.29** | 175 GB/s |

Byte floor at 507 GB/s = **0.457 ms**. So 0.83 ms is *not bytes*.

### Root cause: parallelism, not bandwidth (and not the tanh)

* `ctrl_down` at n=1 runs `mmv` ch 0 (tune key `v20-f0-k4608-m64-rb18432-dense-nb1: 0`,
  `~/.cache/cherry-inkling2/tune-03-00.0.json`), not mmv6: **one 64-thread WG per output row = 64
  WGs on 80 CUs, 0.8 waves/CU**, each lane walking 9 x 32 B of a runtime-bound loop (~1-2 loads in
  flight). Correction to roofline audit §6.1, which modelled RPW=8/8 waves for this row: the 0.61 ms
  measurement stands, the wave column does not.
* `ctrl_post` uses 36 WGs of 128 threads = **36 of 80 CUs busy** -> 227/507 = 45 % ~= 36/80. Pure
  CU-coverage limit.
* Per-visit the four stages are four true dependencies (pre-norm writes cg, down reads cg and writes
  cgate, post reads cgate and writes nrm, norm reads/writes nrm), so no in-group overlap can save
  them; 192 of the step's ~1064 epochs are control epochs.
* Bytes are irreducible: the three F32 low-rank matrices are 1.18 MB per control
  (`4608x64` + 2 x `64x2304`), 4 controls x 24 visits = 226 MB/step, each weight read exactly once.

Two variants already exist and are **selftest-proven bit-identical per item** but are gated behind
`CHERRY_CTRL_PACKED=1` *and* `k.n >= 2` (engine.rs:198, 3289): `ctrl_down_packed.comp` (grid
`(64,1,3)` = 192 WGs, 3x the waves of one today) and `ctrl_post_packed.comp` (grid `(36,n,3)` = 108
WGs). At n=1 - the decode path that owns the 1.29 - neither is armed.

---

## 2. Plan (three increments, each independently shippable + measurable)

Expected values use effective BW at the stated CU coverage: 36/80 CU ~= 230 GB/s, 100 % CU with 4-8
lanes of independent vec4 ~= 400-450 GB/s.

### P0 - arm the existing packed kernels at n=1 (bit-exact, no new shader)  `-0.30 .. -0.40 ms`

1. `fn ctrl_pack1() -> bool { std::env::var("CHERRY_NO_CTRL_PACK1").is_err() }` next to
   `ctrl_packed_on()` (198). Leave the n>=2 env gate exactly as it is (L-027 measured it neutral
   there).
2. engine.rs:3289 `let ctrl_ok = batch_norm() && k.n >= 1 && ...` and drop `ctrl_packed_on()` only
   for the `n == 1` case: `&& (if k.n == 1 { ctrl_pack1() } else { ctrl_packed_on() })`. Everything
   else in `arms_for` (fmt 0 / row_bytes = 4K / `mmv_eff(..) == 0`) already holds for the shipped
   tune file, so bits 2 and 4 arm.
3. `control_stages` needs no change: 3076 and 3102 already switch on `k.arms & 2` / `& 4`, and the
   FFN control (cs.len() == 1) keeps the unpacked path (one item is not worth packing).
4. Add a `rec.group_begin_t("ctrl_pack")`-visible stage tag or note that `!self.prof` (3289) keeps
   the packed path off under `AUX_PROF=1`: **stage tags will keep reporting the unpacked path**, so
   the A/B must be wall-clock (`bench-depth --steps 64`, paired n=3), not stage sums.

Expected: `ctrl_down` 96 -> 48 dispatches, attn pairs run 192 WGs (0.61 -> ~0.40-0.45);
`ctrl_post` 96 -> 48 at 108 WGs (0.50 -> ~0.30-0.35). Correctness is already proven by the
`ctrl_packed` selftest row (n = 1, 2, 4, 16, "mismatched words 0") and the kernel body is the mmv /
ctrl_post body verbatim.

Note: bit-identity holds *because* the shipped tune file picks `mmv` ch 0 for the `k4608/m64` key;
the existing `mmv_eff(..) == 0` guard in `arms_for` already makes a future retune fall back to the
unpacked path instead of silently changing bits.

Gate: selftest 85/85, `decode-check` + `spec-check` bit-identical, `state-check` bit-identical.

### P1 - wave-rich GEMV layouts (row-invariant, spec=2 safe)  `+ -0.25 .. -0.35 ms`

P0 does not fix the *single-item* FFN control (24 dispatches at 64 / 36 WGs) nor give `ctrl_down`
enough lanes. P1 changes only the summation *order*, never the row mapping, so every row sees the
same order (spec-check stays 0 mismatches) but bits move vs today.

* **`ctrl_down`**: K-split `S = 8` slices of 576 values, grid `(64, S, items)` = 512 WGs/item
  (1536 packed; 6.4-19 waves/CU), 64 threads, each lane one 32 B unit -> all loads independent.
  Write per-slice partials `cgp[item][s][row]` (`n*64*S` f32 per item; extend `Ctl::new`,
  engine.rs:663, from `n*64` to `n*64*S`). No extra dispatch: `ctrl_post[_packed]` already stages
  the 64-float cgate in LDS (`XS[16]`, ctrl_post.comp:15) - sum `S` vec4 banks in fixed `s` order
  there.
* **`ctrl_post`**: 4 lanes per row (K = 16 per lane, 4 independent vec4), 128 threads, 32 rows/WG ->
  72 WGs/item (216 packed) instead of 36. Reduces with 2 extra `subgroupShuffleXor`, fixed order.
* Keep both under `CHERRY_CTRL_KLSPLIT=<S>` (0 = off), default 8, and record the toggle in the
  ledger.

Expected: `ctrl_down` 113 MB at ~400-450 -> 0.25-0.28; `ctrl_post` 113 MB -> 0.28-0.32.

Gate (not bit-exact): KL/logits vs golden inside the L-005 band (short k6v6 0.0052 / >=97.8 % top-1),
zero non-finite rows; `spec-check` 0 mismatches across n = 1..8; plus a standalone differential
harness (the `mix_a_conv` pattern) reporting max-ulp vs the current chain, not equality.

### P2 - two fused kernels, 288 -> 96 dispatches / 192 -> 96 epochs  `+ -0.10 .. -0.15 ms`

Only phase *scheduling* changes; each phase body is the current shader verbatim, so P2 can stay
bit-identical to the P1 state (and, with P1 off, to today).

* `ctrl_pre_down.comp` (64 thr): phase A - elect the `(x=0..1, y=0..S-1)` WGs to compute the two
  half-norms into `cg` with the exact `ctrl.comp` mode-0/2 body (256-thread tree preserved by
  running the norm on WGs of 64 threads with a 64x9 lane map only if the bit-identity to
  `rmsnorm`/ctrl mode 0 is re-proven; otherwise accept a row-invariant tree); `grid_sync`;
  phase B - the S-split down of P1.
* `ctrl_post_norm.comp` (128 thr): phase A - gate (P1 layout), writing `nrm[j]`; `grid_sync`;
  phase B - the exact `rmsnorm.comp` body (256-lane map needs a 256-thread WG, so use 256 threads
  for this kernel and give phase A 8 lanes/row to keep the same 32 rows/WG).
* Barrier: `shaders/gridsync.glsl` (`grid_sync(gbar, nwg)`), two fresh 8-byte `gbar` slices in
  `Bufs` (sense reversal self-resets; no per-step fill). **Residency is a hard requirement**:
  assert `WGs <= 512` for the 256-thread variant and `<= 1024` for 64-thread in the Rust helper,
  and mirror the `conv_kv_fused`/`router_dedup` relay comments. Reuse the `gridtest` stress case.

Expected: fixed cost per dispatch ~96 x ~1.5 us removed plus the pre-norm's 3.5 MB round trip ->
controls **0.60-0.72 ms**, i.e. **-44 .. -54 %**.

---

## 3. Not worth doing / out of scope

* Merging the 4th (FFN) control into the packed triple: it consumes `b.mx`, produced by the FFN mix
  after the post-attn conv - a real dependency, not a scheduling artifact.
* Folding the pre-norm into the depth mix epilogue (mix_b): its output norm uses the Gram trick
  (`o2 = sum p p' rms rms' G`, mix_b.comp:47-52), a different reduction from the 256-lane row sum,
  so it cannot be made bit-exact; and it is only 0.18 ms.
* Reducing bytes: needs bf16 ctrl weights = a model/bundle regeneration plus a KL gate, not a
  shader task. It is the only route below ~0.45 ms (floor would halve to ~0.23).
* Touching the prefill path (`k.pf()`): the control path is decode-only (`!k.pf() && !self.emu`);
  keep `gf_grouped` / `CHERRY_NO_CTRL_POST` semantics untouched (LOG L-020 race).

## 4. Risks

1. RADV may serialize the three z-items of the packed dispatch instead of co-scheduling them; then
   P0 pays only the dispatch/epoch cut (~-0.1..0.15, cf. L-027's "wall-neutral") and P1 is required.
   Measure P0 alone before writing any new shader.
2. `grid_sync` deadlocks if the dispatch exceeds residency - the single largest correctness hazard;
   the host assertion is mandatory, and P2 stays behind a toggle.
3. The K/lane splits move logits by ~1 ulp in a tanh-gated path; if the KL gate trips, keep P0
   (still ~-30 %) and drop P1/P2.
4. `AUX_PROF` disables the packed arm (`!self.prof`), so profiling will silently under-report the
   new path; report wall time, or add the packed dispatch under its own tag.

## 5. Verification and record-keeping

Per increment: `cargo build --release -p cherry-inkling2-vulkan`; `selftest --filter ctrl`;
`bench-depth --steps 64` paired A/B (toggle on/off, n=3) at depths 0 / 8k / 32k / 131k / 250k;
`decode-check` / `multi-check` / `state-check` / `spec-check` + golden logits. Do not stop or
restart `inkling2-bespoke.service` from the worker; the Architect runs the full A/B. Every adopted
step needs a `kernel-kb/records/2026-11-30_ctrl-*.md` entry (ground rule 0) and a ledger toggle with
its measured delta (ground rule 4).

**Expected net: 1.29 -> 0.60-0.72 ms/step (-44 .. -54 %), floor 0.457 ms.**
