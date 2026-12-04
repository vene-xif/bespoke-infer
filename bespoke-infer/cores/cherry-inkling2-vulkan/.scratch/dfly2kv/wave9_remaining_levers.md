# Wave 9 — three remaining levers, zero-GPU audit

2026-11-30. **READ-ONLY**: no repo file written, no shader built, no GPU job, service untouched.

Evidence sources (all read in this pass):

* `engine/src/dspark.rs`, `engine.rs`, `tune.rs`, `gpu.rs` (cherry-inkling2-vulkan)
* `engine/shaders/gemm2.comp`, `gemm_mmq_v5.comp`, `attn3.comp`, `mmv7_q8_dot4.comp`
* GGUF header of `dflash2-Inkling-2-Mini-IQ4_NL-dyn-lite.gguf` and of the UD-IQ3_XXS target (parsed locally with
  `GgmlType::block()` byte rules)
* `~/.cache/cherry-inkling2/tune-03-00.0.json` (v23 choices)
* `kernel-kb/records/2026-11-30_mmv7-q8-dot4_attempt01.md`, `..._mmv7-q5-q6-dot4_attempt01.md`,
  `..._mmv6-proj-uber_attempt01.md`, `..._mmq-v5-moe-tn128_attempt01.md`
* `/tmp/mmv8_final.log`, `/tmp/mmv8_bench_sweep.log` (cold-DRAM per-shape table), `/tmp/prefill_aux_bench.log`,
  `/tmp/prefill_aux_ctrl.log`, `/tmp/prefill_aux_opt_test.c` (task-6197)
* live AUX_PROF tables already captured in this session (0.62–0.72 ms/step `attn3` at n=1)

Anything not directly measured is marked **[INFERENCE]**.

---

## 0. Verdict in one table

| # | Lever | Real size | Verdict |
|---|---|---|---|
| 1a | `mmv7_q8_dot4` / `mmv7_q5_q6_dot4` for DFlash-2 Q8_0 layers + Q5_K head | **already wired, default ON** (L-037/L-038) | ~0.025 ms left (in-group q/k/v; `selector.hidden` adds 0.004). Not a lever. |
| 1b | `mmv8` FP32-X on IQ4_NL | **−0.106 ms/round** (only the two M=2304 shapes; M=6912 *regresses* 0.84–0.90×) | Real but small (≈ −0.3 % of a W=7 round). Gate per shape. |
| 1c | IQ4_NL × Q8_1 dot4 (in flight) | **−0.73 ms/round** (1.14 ms → 0.41 ms) | The only IQ4_NL item worth a wave. Unmeasured; floor 0.366 ms. |
| 2 | `attn3` SWA chunk 256 → 128 | **−0.2…−0.4 ms/step at n=1** (2–3 %), ~0 at n=4/8 | Real; 32/80 WGs measured at ~130 GB/s. **`chunk=64/128` as a 1-line edit is a no-op** — see §2.3. |
| 3 | `RM4` tile for prefill `ctrl_down`/`ctrl_gf` | **−1.9 ms @ 4k / −7.7 ms @ 16k** (bit-exact, 1 line) | Cheap and safe; the headline −6.5/−26 ms needs the *packed* gemm2 from `/tmp` (2 new shaders), not in the repo. |

Premises corrected by this pass:

1. **`mmv7` already decodes IQ4_NL.** `gpu::mmv7_fmt` = `matches!(fmt, 0..=5) || fmt == 10` (`gpu.rs:676`) and
   `CANDIDATES_VERSION = 23` (`tune.rs:142`), so the fmt-10 draft GEMVs are tuned mmv7, not `mmv3`.
2. **"mmv8 beat mmv7 by 1.27–1.34×" holds only for `M=2304`.** Measured cold-DRAM, NB=8 (`/tmp/mmv8_bench_sweep.log`,
   `/tmp/mmv8_final.log`): K=4096/M=2304 → **1.34–1.36×**, K=6912/M=2304 → **1.16–1.27×**, K=2304/M=4096 → 1.03–1.07×,
   K=2304/**M=6912 → 0.84–0.90× (slower)**. The geomean over the four shapes is 1.123×.
3. **Q8_0 layers and the Q5_K head already take dot4.** `mmv7_q8_dot4()`/`mmv7_q56_dot4()` default ON
   (`engine.rs:239,252`); the head at `dspark.rs:939` is outside any group, `rows=201024 ≥ 512`, `fmt 4`,
   `k=2304 % 256 == 0`, `n=8` → `mmv7_q5_q6_dot4` at 464 GB/s (686 µs, 91.6 % of floor). Nothing to wire.

---

## 1. DFlash-2 draft round — exact bytes, exact routing, honest payoff

### 1.1 Mandatory read set per round (parsed GGUF + code paths)

Tensor bytes from the drafter GGUF (IQ4_NL = 18 B/32, Q8_0 = 34 B/32):

| Set | bytes | MiB | floor @ 502 GB/s |
|---|---:|---:|---:|
| `ffn_gate/up` IQ4_NL, 2304×6912 ×10 | 89,579,520 | 85.43 | 178.4 µs |
| `ffn_down` IQ4_NL, 6912×2304 ×4 (blk.4 is Q8_0) | 35,831,808 | 34.17 | 71.4 µs |
| `attn_output` IQ4_NL, 4096×2304 ×5 | 26,542,080 | 25.31 | 52.9 µs |
| `attn_q` IQ4_NL, 2304×4096 ×4 (blk.0 is Q8_0) | 21,233,664 | 20.25 | 42.3 µs |
| `attn_k`+`attn_v` IQ4_NL, 2304×1024 ×8 | 10,616,832 | 10.13 | 21.1 µs |
| **IQ4_NL subtotal** | **183,803,904** | **175.29** | **366 µs** |
| `fc` Q8_0, 9216×2304 | 22,560,768 | 21.52 | 44.9 µs |
| `blk.4.ffn_down` Q8_0, 6912×2304 | 16,920,576 | 16.14 | 33.7 µs |
| conv weights Q8_0, 2304×576 ×10 | 14,100,480 | 13.45 | 28.1 µs |
| `blk.0.attn_q` Q8_0, 2304×4096 | 10,027,008 | 9.56 | 20.0 µs |
| `blk.0.attn_k` / `attn_v` Q8_0, 2304×1024 | 5,013,504 | 4.78 | 10.0 µs |
| `selector.hidden` Q8_0, 2304×256 (m=256) | 626,688 | 0.60 | 1.2 µs |
| norms + conv bases F32 | 484,352 | 0.46 | 1.0 µs |
| **drafter subtotal (backbone + fc + `selector.hidden`)** | **253,537,280** | **241.79** | **505 µs** |
| target `output.weight` Q5_K 201024×2304 (**`dspark.rs:939`**) | 318,422,016 | 303.67 | 634.3 µs |
| draft KV ring read, 5 L × 2 planes × 2048 keys × 8 heads × 136 B | 22,282,240 | 21.25 | 44.4 µs |
| live selector codebook rows (272 B + 32×272 B, topk 32) | 89,760 | 0.09 | 0.2 µs |
| **LIVE TOTAL** | **594,331,296** | **566.79** | **1.184 ms** |

`selector.predecessor/successor.weight` (2 × 54,678,528 B = 104.3 MiB) are **not** streamed — one predecessor row and
32 successor rows per slot. Byte accounting reproduces the earlier 1.18 ms floor exactly.

### 1.2 What each GEMV actually runs today (v23 tune file + code path)

`k8.n = DBLOCK = 8` (`dspark.rs:866`), `pf()` is false (`n < gemm_min() = 16`, `engine.rs:338/1611`), all `acc = false`.

| call site | tensor | fmt | choice | kernel | measured NB=8 |
|---|---|---|---|---|---|
| `dspark.rs:899-901` **in `df2_qkv` group** | `blk.0.attn_q` (Q8_0) / `blk.0.attn_k/v` (Q8_0) / `blk.1-4.attn_q` (IQ4_NL) / `blk.1-4.attn_k/v` (IQ4_NL) | 2 / 10 | 4004 / 4 / 4004 / 4 | mmv7 / mmv3 | f32-X, 250-300 GB/s [INFERENCE] |
| `dspark.rs:918` | `attn_output` (IQ4_NL) | 10 | 4004 | **mmv7** | 120–122 GB/s (44.0 µs) |
| `dspark.rs:933` | `ffn_down` (IQ4_NL) | 10 | 4004 | **mmv7** | 130–132 GB/s (68 µs) |
| `dspark.rs:927-928` **in `df2_gu` group** | `ffn_gate/up` (IQ4_NL) | 10 | 4004 | **mmv7** | 197–200 GB/s (45 µs) |
| `dspark.rs:939` | target head | 4 | — | **`mmv7_q5_q6_dot4`** | 464 GB/s (686 µs) |
| `dspark.rs:950` | `selector.hidden` | 2 | 0 | `mmv` (rows 256 < 512) | ~150 GB/s (4 µs) |
| `inject()` `dspark.rs:625` | `fc` | 2 | — | **`mmv7_q8_dot4`** | 399–414 GB/s (54 µs) |
| `inject()` `dspark.rs:629-630` | `attn_k/v` (Q8_0 blk.0 / IQ4_NL rest) | 2/10 | 4 | mmv7 / mmv3 | ~8 µs each |

Per-round kernel sum **[INFERENCE: per-dispatch cold-DRAM numbers × visit counts, no on-GPU draft profile exists —
`spec_draft` records its CB with profiling off]**:

```
IQ4_NL   4×33.6 (q) + 5×44.0 (o) + 10×45.0 (gate/up) + 4×68.0 (down) + 8×8 (k/v)   1140 µs
Q8_0     fc 54 + blk.4 down 41 + blk.0 q 24 + k/v 12 + convs 34 + hsel 4              169 µs
head     mmv7_q5_q6_dot4                                                              686 µs
KV ring  ~50 µs        selector ~30 µs        attn/conv/elementwise ~30 µs
---------------------------------------------------------------------------------------------
         ≈ 2.05 ms GPU kernel time   (floor 1.184 ms)   + 65 groups/barriers ≈ 0.1–0.3 ms
```

So the round is **~2.1–2.4 ms of GPU** against a 1.18 ms floor; the 0.9 ms gap is almost entirely the IQ4_NL stream
(1140 µs vs 366 µs floor).

### 1.3 Proposal A — `mmv7_q8_dot4` / q56 for the Q8_0 layers + head: already done

* Head (`dspark.rs:939`): q56 dot4, 686 µs at 91.6 % of floor. Remaining headroom 0.05 ms at best.
* `fc`, `blk.4.ffn_down`, the 10 `*_conv` weights, `blk.0.attn_k/v`: outside groups, `rows ≥ 512` → dot4.
  Combined 169 µs vs 139 µs floor → 30 µs of headroom.
* **Two genuine gaps**:
  1. `blk.0.attn_q/k/v` sit **inside `df2_qkv`** (`dspark.rs:899-901`). `mmv_l_q4` refuses to quantize X inside a group
     (`engine.rs:1730-1734`: `else { 0 }`), so those three fall back to the tuned mmv7 path — 15.0 MiB of Q8_0 on
     f32-X. Fix = one hoisted `q4_pf` region for `xn2` before `group_begin_t("df2_qkv")` (the same L-037 pattern the
     engine already uses for q/rel/gate/sink). Worth **≈ 0.02–0.03 ms/round** [INFERENCE].
  2. `selector.hidden` (m=256) is below the `t.rows() >= 512` gate: 0.6 MiB, **≈ 0.004 ms**. Ignore.

### 1.4 Proposal B — `mmv8` FP32-X on the IQ4_NL stream

Exact measured deltas at NB=8 (cold DRAM, 245 MiB rotating pools), applied to this round:

| tensor | vis/round | mmv7 | mmv8 | Δ/round |
|---|---:|---:|---:|---:|
| K=4096 M=2304 (`attn_output`) | 5 | 44.0 µs (120–122 GB/s) | 32.5 µs (161–166 GB/s) | −58 µs |
| K=6912 M=2304 (`ffn_down`) | 4 | 68.0 µs (130 GB/s) | 56.0 µs (153–167 GB/s) | −48 µs |
| K=2304 M=6912 (`gate/up`) | 10 | 45.0 µs (197–200 GB/s) | 50–53 µs | **+50…+80 µs** |
| K=2304 M=4096 (`attn_q`) | 4 | 33.6 µs | 31.5–33.2 µs | −4 µs |
| **net, M=2304 only** | | **492 µs** | **386 µs** | **−106 µs** |
| net if enabled everywhere | | 1140 µs | ~1245 µs | **+105 µs (worse)** |

⇒ `mmv8` must be gated to `t.rows() <= 2304 && t.k() >= 4096` (i.e. `attn_output`, `ffn_down` only). **−0.106 ms/round**,
≈ −0.3 % of a ~35 ms W=7 round. Not the "10–15 %" the earlier plan sketched; that sketch assumed the whole 150 MB IQ4_NL
stream moved, which the per-shape data refutes.

### 1.5 The one IQ4_NL item that pays: IQ4_NL × Q8_1 dot4

The 16-entry IQ4_NL codebook is exact signed int8 (`-127..113`), so the block is `f16_scale * int8[32]` and the whole
stream can run on `v_dot4_i32_i8` like the Q8_0/Q5_K kernels: 175.3 MiB at 440–464 GB/s = **0.40–0.42 ms** vs today's
1.14 ms ⇒ **−0.73 ms/round** [INFERENCE, target bandwidth copied from the measured Q5_K head 464 GB/s; the prototype
`/tmp/mmv8_iq4nl_q8_proto.comp` is in flight and had no number at the time of writing].

Per-round ranking, lever 1 (of ~35 ms wall at W=7 → tok/s):

| item | ms/round | % tok/s |
|---|---:|---:|
| IQ4_NL×Q8_1 dot4 | −0.73 | +2.1 % |
| `mmv8` M=2304 shapes | −0.106 | +0.3 % |
| hoist q4 for `df2_qkv` | −0.025 | +0.07 % |
| head / Q8_0 dot4 | 0 (done) | — |

Gate for 1.5: `AUX_PROF` draft labels (`df2_*` exist but the CB is recorded profile-off — needs a one-line
`rec.tag`-preserving profile run or a wall/round A/B), `spec-check --widths 0,1,3,7` = 0 (draft ids will change:
different accumulation order), acceptance ±1 pp over ≥128 steps, and `--filter dflash2` selftest.

---

## 2. `attn3` SWA chunk size — `write_tick`

### 2.1 Exact code

```
engine.rs:2676   let (cks, nchs) = chunking(n, maxkeys_swa, 256);        // SWA: hardcoded min 256
engine.rs:2684   w[6] = cks;  w[7] = nchs;                               // attn3 reads ck/nch from here
engine.rs:2690   w[12] = nchs; w[13] = 8; w[14] = n;                     // indirect grid (nch, 8 kv heads, rows)
engine.rs:177-181
                 fn attn_chunk(n, maxkeys, min) {
                     let nch_max = (PART_BYTES / (n * 8 * 392 * 4)).max(1);
                     let ck = maxkeys.div_ceil(nch_max).max(min).next_multiple_of(256);
                     (ck, maxkeys.div_ceil(ck))
                 }
engine.rs:3258   let ck = attn_chunk(k.n, MAXPAGES*256, if which==0 {ckf_min()} else {256}).0;  // LDS cap only
engine.rs:3260   let kmax = ck.min(want).next_power_of_two().clamp(256, 1024);                    // KMAX = 256 either way
engine.rs:3262   rec.dispatch_indirect(g, &p3, &push, &c.mb[m].tick.sub(48, 12));                 // grid = w[12..15]
```

`PART_BYTES = 256 MiB` (`engine.rs:465`) ⇒ `nch_max` is 20 820 at n=1 and 2 602 at n=8, both ≫ 1024 ⇒ the `.max(min)`
term always wins and `ck = 256` for the 1024-key window.

### 2.2 Grid at W = 1024 (hp.window = 1024, target metadata)

| n | ck=256 (today) | nch | WGs = nch×8×n | of 80 CUs |
|---:|---:|---:|---:|---|
| 1 | 256 | 4 | **32** | 40 % |
| 4 | 256 | 4 | 128 | 160 % |
| 8 | 256 | 4 | 256 | 320 % |
| 1 | **128** | 8 | **64** | 80 % |
| 1 | **64** | 16 | **128** | 160 % |

SWA traffic at n=1, depth ≥ 1024: 20 SWA layer-visits (`sliding_window_pattern` = 20×1 + 4×0 from the target GGUF) ×
1024 keys × 8 kv heads × 128 dims × 2 B × 2 planes = **80 MiB/step** (if the loop schedule yields 16 SWA visits instead,
64 MiB — the conclusion only gets stronger). Measured `attn3` at n=1 in this session's AUX_PROF runs:
**0.62–0.72 ms/step** (12.6–12.8 ms/step total at W=0) ⇒ **~103–130 GB/s = 20–26 % of 502**. 32 of 80 CUs busy
explains it; per-CU ceiling on Navi 21 is ~6.4 GB/s, so 32 CUs cap at ~205 GB/s and we see 130.

### 2.3 The "1-line change" is a no-op — exact fix

`chunk = 64` or `128` at `engine.rs:2676` changes nothing: `max(…, 128).next_multiple_of(256) == 256`. Minimal correct
patch (2 lines, SWA only):

```rust
// engine.rs:177-181
fn attn_chunk(n: usize, maxkeys: usize, min: usize) -> (usize, usize) {
    let nch_max = (PART_BYTES / (n * 8 * 392 * 4)).max(1);
    let gran = if min <= 128 { 128 } else { 256 };          // NEW
    let ck = maxkeys.div_ceil(nch_max).max(min).next_multiple_of(gran);
    (ck, maxkeys.div_ceil(ck))
}
// engine.rs:2676
let (cks, nchs) = chunking(n, maxkeys_swa, 128);            // was 256
```

All other call sites pass `min ∈ {512, 256}` and keep `gran = 256` ⇒ **full-attention chunking (decode and prefill,
`attn_pf` gz at `engine.rs:3203`) and the LDS `KMAX` sizing are byte-for-byte unchanged**.

### 2.4 Is it safe / bit-exact?

* **LDS / occupancy unchanged**: `kmax` is still `clamp(256,1024)` = 256 (`S[3][256]`, `VAD/VSC[256]`) — the kernel
  takes the real `ck` from `w[6]`, exactly as it already handles short tail chunks (`k1 = min(pos+1, k0+ck)`).
* **Spec-check stays 0**: `ck` is a function of `maxkeys` and `min` only, and the `min` clamp dominates for every
  `n ∈ 1..=8` (`nch_max ≥ 2602`) ⇒ `ck = 128` for solo, W=3 and W=7 alike ⇒ verify rows remain bit-identical to the
  solo stream. This is the property that must not be broken; a *conditional* chunk (e.g. "only when n == 1") would
  break it.
* **NOT bit-identical to today's binary**: `attn_merge` folds `nch` partials in chunk order, so 8 chunks ≠ 4 chunks in
  the last bits. `spec-check` is a same-binary test, so it still passes; a **KL gate is mandatory** for the commit
  (short/long `.tokens`, mean KL ≤ 2× self-noise). Expect KL ~0, top-1 100 %.
* **Sparse path**: `MSK[8]` covers `32 << QGRAN` keys per word from `w0 = k0 >> 3`; halving `ck` only reduces the words
  touched per chunk. Safe.
* **Depth < 128**: `ck = max(ceil(maxkeys/…), 128).next_multiple_of(128) = 128`, `nch = 1` — identical to today, zero
  risk in the W=0 short-context benchmark.

### 2.5 Payoff

32 → 64 WGs (80 % of CUs). At the per-CU rate implied by today's 130 GB/s (4.1 GB/s/CU) ⇒ ~260 GB/s ⇒ 0.31 ms,
i.e. **−0.31 ms/step** at n=1; if per-CU efficiency holds (205 GB/s cap at 32 CUs was theoretical) the real range is
**−0.2…−0.4 ms (−1.6…−3.2 % tok/s at n=1)**, growing with depth (the SWA window saturates, attn3 measured 1.32–1.62
ms/step on deeper runs).

Cost at n=4/8: grid is already 128/256 WGs, so no parallelism gain; `nch` 4→8 doubles `attn_merge`'s chunk loop
(measured 0.052 ms at n=1; +~0.05 ms at n=8 with 8 rows) ⇒ expect **neutral to −0.05 ms/verify** there. Net still
positive because verify is ~4× the per-token cost of solo.

Follow-up (measure, don't ship blind): `chunk=64` (128 WGs) crosses into attn3's `nk <= 64` short-chunk phase-3 path
(L-004) and 16 partials — 0.18 ms if it reaches 450 GB/s, but that path was tuned for SWA tails. A/B it after 128.

---

## 3. `RM4` tile for `ctrl_down` / `ctrl_gf` in prefill

### 3.1 Exact line

Prefill controls: `controls()` → `k.n > CTL_GROUP_ROWS (64)` ⇒ one `control_stages` per control, `grouped = false`
(`engine.rs:3571-3578`). Then:

* `ctrl_down` = `k.mmv_l(..., "ctrl_down")` at **`engine.rs:3721`** → `mmv_l_q4`'s prefill branch (`self.pf()` true) →
  `gemm()`.
* `ctrl_gain` / `ctrl_forget` = `k.mmv_l(..., "ctrl_gf")` at **`engine.rs:3789-3790`** (ungrouped in prefill: L-020).
* `mmq_on(0)` is false — `mmq_fmt = {2,3,5,9,11}` (`engine.rs:207`), these are **F32** — so both land in
  **`gemm2`**, whose spec is built at **`engine.rs:1941`**:

```rust
self.g().pipe("gemm2", &[t.fmt, 0, 16, 8, 16, ks as u32, 0, 0, 8, wskip(), gemm2_f16(), gemm2_swizzle(false)])?
//                                                     constant_id 8 = RM = 8  ^
```

`gemm2.comp` supports `RM = 4` today (`accl[RM][RN]`, `for gq < RM/4`, LDS `Wt[TK][TM/4]`, TM = RM·TX = 64); the
"8 or 16" comment on `constant_id 8` is stale.

`ctrl_down` is `[64 × 2D = 4608]` ⇒ `TM = 128` wastes the upper 64 rows of every tile. `split_k(64, 4608) = 16`
(`engine.rs:909`: rows·ks·2 ≤ 2048, k % (32ks) = 0, k/(2ks) ≥ 128) ⇒ 17 dispatches (16 slices + `ksum`) per control.

### 3.2 The one-line patch

```rust
// engine.rs:1941 — RM 4 for the 64-row F32 tensors (ctrl_down), 8 otherwise
let rm = if t.rows() <= 64 { 4 } else { 8 };
self.g().pipe("gemm2", &[t.fmt, 0, 16, 8, 16, ks as u32, 0, 0, rm, wskip(), gemm2_f16(), gemm2_swizzle(false)])?
```

`gx` needs no change: `t.rows().div_ceil(128)` == `t.rows().div_ceil(64)` == 1 for `rows = 64` (`engine.rs:1967`).
Only `ctrl_down` satisfies `rows ≤ 64` in the prefill graph (router is 128 rows, head 201024, gain/forget 2304), so this
is scoped to exactly the intended tensor. `ctrl_gain/forget` must keep `RM = 8` — `RM4` there is 36 tiles of 64 rows
instead of 18 of 128 with no waste to remove.

### 3.3 Measured effect (task-6197, `/tmp/prefill_aux_bench.log`)

```
ctrl_down+gf     base RM8 1.0215 ms | base RM4 1.0015 ms | packed RM4 0.9538 ms | packed RM8 1.0285 ms
ctrl_down+gf     best packed RM4 saves +0.0677 ms/visit (6.6%) | @4k x96: +6.5 ms
attr             RM4 tile alone +0.0200 ms | packing alone (RM8) -0.0070 ms
```

`/tmp/prefill_aux_ctrl.log`: `ctrl_down[0..3]` 0/65536 bit diffs, `ctrl_gain/forget` 0/2 359 296, rel L2 0.0 ⇒ **RM4 is
bit-exact** (RM only remaps row→thread; each output element accumulates K in the same ascending slice/step order, and
`ksum`'s 16-slice order is unchanged).

| change | lines | @4k (96 visits) | @16k (384) |
|---|---:|---:|---:|
| **RM4 tile only (this section)** | **1** | **−1.9 ms (0.07 %)** | **−7.7 ms (0.07 %)** |
| + packed `ctrl_down`×4 / `ctrl_gf`×8 (grid-z item lists) | new shaders + path | −6.5 ms (0.25 %) | −26 ms (0.23 %) |

### 3.4 What the headline −6.5/−26 ms additionally needs

The packed half uses two shaders that exist **only in `/tmp`**, not in the repo: `gemm2_batch_down4_rm4.comp` (4 items,
one grid-z per control → the existing `ctrl_down_packed` push layout is nearly reusable) and `gemm2_batch_gf8_rm8.comp`
(8 items, gain+forget side by side), plus `ksum_batch.comp`. Note the launch-time constraint: `engine.rs:3783` keeps
gain/forget **ungrouped** in prefill because grouped (barrier-free) gain/forget GEMMs produced nondeterministic prefill
logits (L-020). A *single packed dispatch* with `grid.z = 8` is deterministic and sidesteps that hazard; re-serializing
two dispatches would not.

Gate: `--filter` prefill selftest bit-diff against the current binary (`ctrl_down`/`ctrl_gain`/`ctrl_forget` dumps are
already bit-exact: 0/65536, 0/2359296), then the 4k/16k prefill wall and the KL gate (bit-exact ⇒ KL unchanged by
construction, but re-run it since the packing changes dispatch order).

---

## 4. Priority, with sizes (all in the W=7 round ≈ 35 ms / ~100 tok/s live)

1. **IQ4_NL × Q8_1 dot4** (§1.5): −0.73 ms/round ⇒ **+2.1 %** — largest single item; unmeasured, one new shader plus an
   `mmv7_fmt`-style branch in `mmv_l_q4` (`fmt == 10 && k % 32 == 0 && rows >= 512`). Must not change the Q8_0/Q5_K
   paths that are already at 87–92 % of floor.
2. **`attn3` SWA chunk = 128** (§2): −0.2…−0.4 ms/step at n=1 (**+1.6…3.2 %**), ~neutral at n=4/8, 2 lines, needs a KL
   gate because merge order changes. `chunk = 64` as a follow-up measurement only.
3. **`mmv8` for `M=2304` IQ4_NL only** (§1.4): −0.106 ms/round (**+0.3 %**), per-shape gate mandatory — a blanket swap
   makes the round 0.1 ms *slower*.
4. **Prefill `ctrl_down` RM4** (§3.2): 1 line, bit-exact, −1.9 ms @ 4k / −7.7 ms @ 16k (0.07 %); the packed variant is
   worth 3× more but is a shader + path change, not a line.
5. `q4_pf` hoist for `df2_qkv` (§1.3): −0.025 ms/round — do it only if someone is already in that function.

## 5. Not verified here (needs GPU)

* No draft-round AUX_PROF exists (`spec_draft` records profile-off), so §1.2's 2.05 ms is an arithmetic sum of
  per-kernel cold-DRAM measurements, not an in-engine number.
* The IQ4_NL×Q8_1 dot4 bandwidth (assumed 440–464 GB/s from the Q5_K kernel) is the one unmeasured assumption behind the
  +2.1 % claim.
* `attn3` at 64 WGs is estimated from the 130 GB/s / 32-CU baseline, not measured; the n=4/8 merge cost delta is
  unmeasured.
* Prefill `@4k/@16k` deltas are task-6197's microbenchmark scaled by visit count, not engine wall-clock.
