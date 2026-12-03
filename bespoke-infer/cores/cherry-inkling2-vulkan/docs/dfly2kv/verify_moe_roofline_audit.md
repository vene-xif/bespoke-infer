# Verify (W=3/7) MoE roofline audit — ZERO-GPU, read-only

Inputs read: `/tmp/wave2_decode_verify_prof.log` (Steps 1-4), `/tmp/wave2_v23_verify.log`
(the clean warm interleaved A/B of the same flags), `cherry-inkling2-vulkan/engine/shaders/{mmv6.comp,
mmv6_moe_dedup.comp,mmv6_moe_dedup_body.glsl,mmv6_moe_dedup_epilogue.glsl,mix_b.comp,mmv.comp}`,
`engine/src/{engine,gpu,tune,model}.rs`, `src/main.rs`, `kernel-kb/records/2026-11-29_mmv6-moe-dedup-*`,
`kernel-kb/hardware/gfx1030/membw_and_matvec_baseline.md`, and the sealed GGUF tensor table of
`/mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf` (11,111.6 MiB of tensors, contiguous;
parsed, no GPU).

Roofline reference used throughout: **507.1 GB/s** streaming dword read and **491.8 GB/s** for a real
Q5_K mmv6 mat-vec (the anchor `output.weight` measures 0.645 ms / 318.4 MB = **494 GB/s** at n=1 in
this very log, i.e. the floor model below is calibrated by an in-log kernel).

---

## 0. Three measurement-frame traps that must be corrected before any number means anything

These are not stylistic. Numbers in the log are *not* per verify pass, and the profiled step is *not*
the production step.

### 0.1 The printed `ms/step` at W=3/7 is per **emitted token**, not per verify pass

`dump_prof(&mut e, emitted.len())` (`src/main.rs:917`) and the `W={w}` line both divide by the token
count, not by the number of verify rounds. In this run:

* W=3 and W=7 both ran **8** verify passes (`drafted 24` = 8×3, `drafted 56` = 8×7);
* the loop exits when `emitted.len() >= steps=16`, i.e. at **18** emitted tokens (8 passes + 10 accepted).

Hence:

| quantity | divisor | per-pass factor |
|---|---|---|
| profiled kernel `ms/step` | `emitted.len()` = 18 | **×2.25** |
| wall `ms/step` | `steps` = 16 | **×2.00** |
| W=0 (1 token/round, 16 rounds) | 16 / 16 | ×1.00 |

Proof inside the log (dispatch counts are raw totals over the 8 passes): `kv_tail` 128/16 = 8 per pass
= the **8 full-attention visits** (layers 5/11/17/23, twice each); `kv_commit` 640/16 = 40 per pass = the
**40 window visits**; `head` 16/16 = 1 per pass; `moe_down` 32/16 = 4 per pass = exactly the **4
IQ4_NL coda layers** (20-23), which are the only visits that skip `mmv6_dedup_down` (`engine.rs:3351`
gates on `fmt == 11`); `moe_down_dedup` 352/16 = **44** = the 44 NVFP4 visits. Every count lands only
under the "48 visits, 8 passes" model.

**Consequence:** the numbers quoted in the task are the Step-4 values ×2.0, which is the *wall* factor,
but the profiled ms need ×2.25 (11 % low). Corrected:

| kernel | log (per token) | ×2.25 = per pass | quoted |
|---|---|---|---|
| moe_gate_up_situ n=4 | 3.330 | **7.49 ms** | 6.66 |
| moe_gate_up_situ n=8 | 6.339 | **14.26 ms** | 12.68 |
| moe_down_dedup n=4 | 2.332 | **5.25 ms** | 4.66 |
| moe_down_dedup n=8 | 3.822 | **8.60 ms** | 7.64 |
| mix_b n=4 / n=8 | 0.710 / 0.701 | **1.60 / 1.58 ms** | 1.42 / 1.40 |
| attn3 n=4 / n=8 | 0.621 / 0.659 | **1.40 / 1.48 ms** | 1.24 / 1.32 |
| moe_gate_up_situ n=1 | 2.125 | 2.13 ms (×1) | 2.13 |

So the real n=4 verify pass costs **28.7 ms of GPU** (prof sum 12.743 × 2.25), the n=8 pass **45.1 ms**
(20.037 × 2.25), and the W=0 pass 12.4 ms. The "~23.3 ms / ~35.7 ms" figures do not correspond to any
scaling of this log; the true GPU sums are 28.7 / 45.1.

### 0.2 `AUX_PROF=1` runs a **de-fused** step, not production

Three production fusions are gated off by `!self.prof`:

* `router_fused` (`engine.rs:3758`) → router becomes `mmv` GEMV + tail (2 dispatches/visit);
* `ctrl_down_ks8` / `ctrl_post_w4` (`engine.rs:3430`, the `ks8` predicate) → controls fall back to the
  64-row `mmv` + `ctrl_post` pair;
* command-buffer replay (`engine.rs:3799`).

Therefore `ctrl_down` 2.22 ms, `router` 1.17 ms and part of `ctrl_post` are **profiler-only costs**.
They are still worth fixing (the non-fused shapes are real code, and the fused ones are only 1.4-1.5×
better), but they are not "the production step".

### 0.3 Kernels inside one `group_begin/group_end` share an epoch — do not read them individually

`q`, `rel`, `gate`, `sink`, `k`, `v` are six dispatches inside one group (`engine.rs:2672-2685`), as are
`attn3`+`kv_commit` and `mix_a`/`mix_b`. Their timestamps telescope: only the **sum** is a real time.
`q = 2.06 ms` is really the six-projection fan-out at **2.93 ms**; `attn3 = 1.40` includes `kv_commit`.

With those three corrections the log becomes self-consistent: prof sum 12.426 (n=1) vs wall 12.6;
12.743×2.25 = 28.7 vs wall 16.0×2.0 = 32.0; 20.037×2.25 = 45.1 vs wall 22.4×2.0 = 44.8. The W=0 prof
sum (13.94 in Step 3) exceeding the *measured* Step-2 wall step (12.6) for **identical code** is by
itself proof of a clock/DPM difference between the Step-3 and Step-2 processes.

---

## 1. `CHERRY_MOE_DEDUP_SORT` A/B — what actually happened

### 1.1 The flag is inert at W=0: Step 3 vs Step 4 at n=1 is a **null A/B**

* `dedup = moe_dedup_on() && !prefill && !grouped && arms&1 == 0 && (2..=8).contains(&k.n)`
  (`engine.rs:3167-3170`). At `n = 1` it is **false** → no `router_dedup`, no Phase-3 mirror.
* `dedup_sorted = dedup && moe_dedup_sort()` (`engine.rs:3175`) → false.
* `mmv_moe_situ`'s `sorted = pairs <= 64 && (moe_sorted() || dedup_sorted)` (`engine.rs:2025`), and
  `moe_sorted()` defaults **off** (`CHERRY_MOE_SORTED == "1"`, `engine.rs:44-47`) → `sorted = false`.

So `CHERRY_MOE_DEDUP_SORT=0` and `=1` emit a **byte-identical command stream at n=1**, and indeed the
Step-2 wall is identical (0.81 s / 0.81 s). Yet the two profiled processes differ by 11 % on the sum and
17 % on `moe_gate_up_situ` (2.564 → 2.125), 16 % on `attn3`, 14 % on `router`, 28 % on `gate`, while `q`
is bit-identical (1.763/1.763) and `v` is *worse* in the faster run (+23 %). That is a clock/power/DPM
signature, not a kernel effect.

Magnitude: **the run-to-run bias between two consecutive profiled processes is ≥11 % on the sum and
~17 % on `moe_gate_up_situ`.** That is the noise floor for every Step-3/4 comparison.

### 1.2 In the same log, the W=3/W=7 deltas are the same size as that null delta

| quantity | Step 3 (SORT=0) | Step 4 (SORT=1) | Δ |
|---|---|---|---|
| W=0 `moe_gate_up_situ` (**identical code**) | 2.564 | 2.125 | **−17.1 %** |
| W=3 `moe_gate_up_situ` | 4.051 | 3.330 | −17.8 % |
| W=7 `moe_gate_up_situ` | 6.606 | 6.339 | −4.0 % |
| W=0 prof sum (**identical code**) | 13.940 | 12.426 | −10.9 % |
| W=3 prof sum | 14.842 | 12.743 | −14.1 % |
| W=7 prof sum | 20.693 | 20.037 | −3.2 % |

The W=3 "win" for SORT=1 is exactly the size of the null bias. Where sorting could actually matter —
n=8, where the routed gate_up set (64 × ~1.9 MB ≈ 124 MB) straddles the 128 MB Infinity Cache — the
delta is only 4 %, and the Step-2 wall delta is **0.8 % in the opposite direction** (1.33 vs 1.34 s).

### 1.3 The clean A/B already exists and says "zero"

`/tmp/wave2_v23_verify.log` runs sort=1, sort=0, sort=1 warm and interleaved (64-step wall clock):

| width | sort=1 | sort=0 | sort=1 | spread |
|---|---|---|---|---|
| W=0 | 12.6 ms/step | 12.7 | 12.7 | 0.8 % |
| W=3 | 14.6 | 14.6 | 14.5 | 0.7 % |
| W=7 | 20.7 | 20.8 | 20.8 | 0.5 % |

### 1.4 Mechanism: why the flag cannot pay here

`SORTED=1` changes one load and the WG→expert mapping (`mmv6.comp:301-305`:
`pair = SORTED != 0 ? ids[64+z] : z`). Dispatch count, per-pair arithmetic, weight bytes are unchanged.
Its only possible benefit is turning duplicate-expert DRAM re-reads into Infinity-Cache hits:

* at n=4 the per-visit routed set is 32 × ~1.9 MB ≈ 62 MB (+48 MB down) — comfortably **inside** the
  128 MB IC, so duplicates already hit;
* at n=8 it is ~124 MB (+95 MB) — the only regime where order matters, and there the measured effect is
  ≤4 % / ≤0.8 %;
* and both MoE kernels run at **322-387 GB/s**, i.e. 64-76 % of roofline. Cutting DRAM bytes cannot help
  a kernel that is not DRAM-limited.

**Verdict (conclusive):** `CHERRY_MOE_DEDUP_SORT=1` neither helps nor hurts `moe_gate_up_situ` beyond
noise. Step 2's W=3 `1.06 vs 0.93 s` is a one-off (that pair of runs is 20 s apart inside one script; the
interleaved 3-way A/B reproduces neither value), and Step 3's "slower" first profiled run is the DPM
state, not the flag. Keep it **on** — it is strictly free (zero extra dispatches, replaces the L-025 pass)
and is the safer behaviour on a cold or deeper-cache-pressure step. Stop spending wall-clock sessions on
it: the effect is below the 10-12 % process-to-process spread. The real dedup lever is the *kernel*
(`CHERRY_MOE_DEDUP_GU=1`, reads each unique expert once), not the *order*.

---

## 2. Cold-DRAM byte floors vs measured `AUX_PROF`

### 2.1 Byte model (derived from the sealed GGUF, verified against dispatch counts)

Per verify pass = **48 layer-visits**: prelude 0-5 (1×), loop core 6-17 (3×, `loop.count=3`), coda 18-23
(1×). The model is **mixed-quant**, which invalidates any single-`rb` arithmetic:

| tensor | formats present | per-expert bytes |
|---|---|---|
| `ffn_gate_up_exps` (2304×2304) | IQ3_XXS 13 layers, IQ2_S 9, IQ2_XS 1, IQ2_XXS 1 | 2,032,128 / 1,700,352 / 1,534,464 / 1,368,576 |
| `ffn_down_exps` (1152×2304) | NVFP4 20 layers, IQ4_NL 4 | 1,492,992 (**both**) |

Visit-weighted, **per unique expert**:

* gate_up = **90.74 MB / pass** (sum over the 48 visits of the layer's expert bytes)
* down = **65.69 MB / pass** over the 44 NVFP4 visits (the 4 IQ4_NL visits add 5.97 MB)

Dense (read once per pass regardless of batch rows — `mmv.comp` holds NB rows in registers, weights are
fetched once, `shaders/mmv.comp:112-135`): q 321.8, k 116.0, v 118.0, o 352.4, gate 346.0, rel 41.7,
sink 5.3, router 56.6, ctrl_down 169.9, ctrl_gain/forget 169.9, **head 318.4** MB ⇒ **2.016 GB/pass**
fixed.

Total floor = `(2.016 GB + U·0.15643 GB) / 507 GB/s`. With the routing expectation
`U = 128·(1 − (127/128)^P)` for P = 32 / 64 expert draws (28.3 / 50.6) this reproduces the established
floors: **13.0-13.1 ms (n=4)** and **19.9-20.3 ms (n=8)**. The requested 13.10 / 20.25 are exactly this
model at ~507 GB/s (`U ≈ 29.4 / 51.4`, the repo's own per-token form of the same expectation).

**Caveat that must be carried:** the cold bench's realised routing is more skewed (20 unique/32 pairs,
38/64). At that routing the floors are **11.0 ms / 17.6 ms** — 16 % lower. The unique count per visit is
already computed on-GPU (`items[0]`, written by `router_dedup`) and is **not** in any log. Dumping it once
per visit (one `printf` in the bench harness, no shader change) makes every floor below exact.

### 2.2 Floors vs measured, per pass (U=29.4 / 51.4, 507 GB/s)

| n=4 item | ms/pass | weight bytes | floor | ratio | eff BW |
|---|---:|---:|---:|---:|---:|
| moe_gate_up_situ | 7.49 | 2668 MB | 5.26 | **1.42×** | 343 |
| moe_down_dedup | 5.25 | 1932 MB | 3.81 | **1.38×** | 354 |
| q+rel+gate+sink+k+v (one epoch) | 2.93 | 949 MB | 1.87 | 1.57× | 324 |
| o | 1.65 | 352 MB | 0.69 | 2.37× | 214 |
| ctrl_down | 2.22 | ~108 MB¹ | 0.21 | 10.4× | 49 |
| router | 1.17 | 57 MB | 0.11 | 10.5× | 48 |
| mix_b | 1.60 | ~30 MB | 0.06 | 26× | 19 |
| ctrl_post | 0.62 | 170 MB | 0.34 | 1.9× | 273 |
| head | 0.83 | 318 MB | 0.63 | 1.32× | 386 |
| attn3 | 1.40 | KV, depth-dependent | ~0.2-0.6 | ~2-7× | — |
| **sum** | **28.7** | | **13.1** | **2.19×** | |

| n=8 item | ms/pass | floor | ratio | eff BW |
|---|---:|---:|---:|---:|
| moe_gate_up_situ | 14.26 | 9.20 | **1.55×** | 322 |
| moe_down_dedup | 8.60 | 6.66 | **1.29×** | 387 |
| ctrl_down | 3.81 | 0.21 | 18× | 28 |
| q+rel+gate+sink+k+v | 4.31 | 1.87 | 2.30× | 220 |
| o | 2.22 | 0.69 | 3.19× | 159 |
| router | 1.80 | 0.11 | 16× | 31 |
| mix_b | 1.58 | 0.06 | 26× | 19 |
| attn3 | 1.48 | — | — | — |
| head | 1.14 | 0.63 | 1.82× | 280 |
| **sum** | **45.1** | | **20.3** | **2.22×** |

¹ 96 dispatches × 1.125 MB (`loop_*_ctrl_down`, F32 64×4608), not the visit-weighted 170 MB.

Requested individual answers:

* **gate_up** n=1 2.13 (U≈7.8, floor 1.40) → **1.5×**; n=4 **7.49 vs 5.26 → 1.42×**; n=8 **14.26 vs 9.20
  → 1.55×**. At the bench's skewed routing (20/38) the ratios become 2.09× / 2.10× — that spread *is*
  the routing uncertainty, so quote the kernel's ceiling instead: **343 / 322 GB/s = 70 / 65 % of the
  491.8 GB/s measured mmv6 ceiling** (68 / 63 % of the 507 GB/s stream). That statement is
  routing-independent and is the actionable one.
* **down** n=4 **5.25 vs 3.81 → 1.38×**; n=8 **8.60 vs 6.66 → 1.29×** (354 / 387 GB/s). This kernel is
  already close to roofline; it is the *second-largest* cost but the *smallest* relative loss of the two.
* **q, o, k, v** (n=4 → n=8, per pass): q 2.06→2.38 (floor 0.635, 3.2×/3.7×), o 1.65→2.22 (floor 0.695,
  2.4×/3.2×), k 0.49→0.75 (floor 0.229, 2.1×/3.3×), v 0.19→0.24 (floor 0.233, **<1×** — IC-resident).
  These are one epoch (group L1071); the honest number is the group: **2.93 → 4.31 ms vs 1.87 floor**.
  The `q`-only reading (150-170 GB/s) is a timestamp artifact of the overlapping group.
* **mix_b** n=4 **1.60 ms** (not 1.42), n=8 **1.58 ms**, for **120 dispatches per pass** (960 total over
  8 passes) → **13.2 µs per dispatch** against a **0.06 ms** byte floor (19 GB/s). Why:
  1. the grid is `(n, D/64) = (4, 36)` (`engine.rs:2252`) but the vec4 body tiles **256** channels per
     WG (`mix_b.comp:73`: `i = sl*64 + t*4`, t ∈ [0,64)), so 9 tiles already cover `[0, 2304)`; the
     surplus 27 tiles re-run the 9×60 partial sum and the softmax and then rewrite the same outputs
     bit-identically (benign for the value, 4× the state reads and 4× the stores). Correct grid:
     `(n, 9)`.
  2. 144 WGs of 64 threads = 9216 lanes = 1.8 WGs/CU; each thread does 6 dependent vec4 loads plus a
     `barrier()` between the partial reduction and the body, then a full pipeline barrier + timestamp
     epoch per dispatch.
  3. 120 dispatches for a kernel whose entire input is 221 KB.
* **attn3** n=4 1.40 / n=8 1.48 ms for 48 dispatches = **29-31 µs per visit, independent of batch
  rows** (n=1 is also 28 µs). At depth 0 the KV read is a ≤1024-key window (≤6.3 MB/visit) ⇒ the cost is
  fixed per-visit latency (indirect dispatch + 144 B push + the split/merge pair), not bytes; at 32k+ it
  becomes the KV stream (L-024d territory). Not a top-3 item at W≤7.

---

## 3. Top-3 remaining bottlenecks and the fixes

Gap to close: n=4 **+15.6 ms** (28.7 vs 13.1), n=8 **+24.8 ms** (45.1 vs 20.3). Ranked by absolute
excess over floor.

### #1 — `moe_gate_up_situ`: 7.49 ms (n=4) / 14.26 ms (n=8), 26-32 % of the pass, +2.2 / +5.1 ms

The only kernel that is both the largest and >1.4× off. Root causes, in order:

1. **Redundant pair reads.** 32/64 pairs over ~29/51 unique experts: 8 % / 20 % of the weight stream is
   the same expert read again. `mmv6_dedup_gate_up` (`engine.rs:2106`, `CHERRY_MOE_DEDUP_GU=1`) with the
   PAIR_N specialization (`mmv6_moe_dedup.comp:146-172`) reads each unique expert once and does PAIR_N
   dots on the decoded group — *this is a byte cut, not a reordering*. The cold bench's "parity" verdict
   (kernel-kb 2026-11-29 attempt 02: 1.00×) was measured at 60-70 % of DRAM where bytes were not the
   limit; at n=8 (322 GB/s) it should show. **Action:** flip the existing toggle, run it in the 3-way
   interleaved harness (never one-shot), gate on spec-check (already bit-exact per the 2026-11-30
   promotion record).
2. **Load-instruction pressure of the IQ2/IQ3 group fields.** Every lane decodes 32 weights from
   `q01`/`q23`/`aux` read as `u32h(a) = u16(a) | u16(a+2) << 16` (`mmv6.comp:150-153`,
   `mmv6_moe_dedup.comp:126-129`) — that is **6-7 load instructions per 8-weight group per lane**, and
   the 8 lanes of a row re-read the same 98 B superblock header (`d`, `aux`) 8×. The Q6_K path already
   uses `ld8`/`ld8e` (3 aligned dwords + funnel shift, `mmv6.comp:169-187`); route the IQ group fields
   through the same helpers, and broadcast `d`/`aux` from one lane per superblock (`subgroupShuffle`).
   13 of 24 layers are IQ3_XXS, 11 are IQ2. Est. **8-12 %** of gate_up.
3. **The tune key ignores the pair count.** `mmv6_spec` is tuned with `choice_s(t, true, 1, true)`
   (`engine.rs:2021`) — nb=1, 8 pairs — then launched with `grid.z = 32/64` at `WAVES=8` (512-thread
   WGs). WAVES/UNR swing 10-20 % on these grids (kernel-kb: UNR=0 costs 0.61-0.72×; the dedup promotion
   was won at W8). **Action:** put `pairs` in the tune key and re-rank cold (rotating expert pool — the
   tuner's 8-expert replay is IC-resident, per the existing roofline audit).
4. Architecture ceiling: 8 lanes/row reading 14 B each per superblock is 7 instructions for 8 weights.
   Only a `uint4`-load + `subgroupShuffle` redistribution (one 16 B load per lane covers the block once)
   gets IQ2/IQ3 past ~85 % of roofline.

### #2 — the control / router small-GEMV chain: 6.1 ms (n=4) / 7.6 ms (n=8) for ~0.5 GB, +5.6 ms

`ctrl_down` 2.22 + `router` 1.17 + `mix_b` 1.60 + `ctrl_post` 0.62 + `mix_a_conv` 0.52. Every one of
these is a 32-128-row F32 GEMV or a 64-thread glue kernel launched on a grid that fills 10-20 % of 80 CUs:

* `ctrl_down` = `[4608 → 64]` F32. Tune picks `mmv` (one wave per output row ⇒ 64 WGs of 64 threads,
  0.8 WG/CU; `mmv6` would be 8 WGs at RPW=8). 2.22 ms at 49 GB/s for 108 MB (the F32 GEMV bench is
  88 GB/s). **Fix:** the repo already has `ctrl_down_ks8`
  (K split over grid.y=8 → 64 WGs, measured 1.38×/1.54×, `engine.rs:265-273, 3473-3508`) — it is
  production-default but **disabled under `AUX_PROF`** (`engine.rs:3430`). Pack the four per-visit gates
  into one `[4608 → 256]` dispatch (32 WGs) instead of 2-4 separate ones.
* `router` = `[2304 → 128]` F32; 1.17 ms for 48 GEMV dispatches at **46 GB/s** (24 µs each; the F32 GEMV
  bench is 88 GB/s). Production's `router_fused` is one dispatch; again off under the profiler. Fix the
  profiler gate so the profile measures the shipped path.
* `mix_b`: grid `(n, D/64)` must be `(n, D/256)` — one-line change at `engine.rs:2252`, removes 3/4 of
  the WGs and 3/4 of the redundant state/partial re-reads (est. −0.4 ms). Then fuse phase 1 into phase 2
  (the partials are 540 floats per row — keep them in LDS in `mix_a_conv`, write only the final mix),
  deleting 120 dispatches and 120 barrier epochs per pass (est. −0.5 ms and −0.2 ms of epoch tax).
* `mix_a_conv` 0.52 ms for a 9-WG (n=4: 36-WG) kernel is the same story; the wave32 72-slice twins exist
  but are dead because `mix_conv_fuse` forces `conv.is_some()` (`engine.rs:2243`).

### #3 — `moe_down_dedup`: 5.25 ms (n=4) / 8.60 ms (n=8), +1.4 / +1.9 ms

Closest to roofline (387 GB/s at n=8), so only structural wins are left:

1. **Route the 4 IQ4_NL coda layers through the same kernel** — `engine.rs:3351` gates on `fmt == 11`;
   fmt 10 has the identical 648 B/row expert bytes and the same PAIR_N body. (−0.1 ms, and it makes the
   down path uniform.)
2. **`MAXR = 4` splits every expert that owns >4 pairs** into multiple items, each re-reading `x` and
   re-running the epilogue. At n=8 (64 pairs) that is a fifth of the items. `DEDUP_MAXR = 8` is within 1 %
   on FMT11 cold (kernel-kb attempt 02) and removes the splits.
3. **Fuse the top-k combine** (`rw·dn` sum) into the dedup epilogue: it already owns `(pair, row, acc)`,
   so the later `conv` combine and the `b.dn` round trip (8 rows × D per visit) disappear, and the
   down→combine barrier with them.

### Close 4th — the dense `nb > 1` GEMV path: 4.8 ms (n=4) / 7.7 ms (n=8), 1.5-2.4× floors

`mmv6` is force-disabled for `nb > 1` (`engine.rs:1653-1660`), so verify runs `mmv`, one WG per output row,
re-reading the activation row per output row (3072 rows × 4 × 9.2 KB ≈ 113 MB of x traffic per `o`
dispatch at n=4). In-log proof of the penalty on identical bytes: `output.weight` = **494 GB/s at nb=1**
(0.645 ms) vs **280 GB/s at nb=8** (1.14 ms). Fix: add an NB register tile to `mmv6` (decode the 32-weight
group once, dot NB rows; `XLDS` already stages x in LDS once per WG). Per-row arithmetic and lane
reduction are untouched ⇒ bit-identical to nb=1 ⇒ spec-check stays green. Est. q-group −1.0/−2.1, o
−0.8/−1.3, head −0.15/−0.4 ms.

**Realistic landing zone:** #1-#4 = ~3.4 ms at n=4 (28.7 → ~25) and ~6.5 ms at n=8 (45.1 → ~38.5); with
the routing floors (11.0 / 17.6) that is 2.2× / 2.2×. Getting near the *uniform-routing* floors also
requires a lower-byte gate_up (dedup) and closing the 30 % IQ2/IQ3 issue gap — i.e. #1 is the only item
big enough to move the pass by itself.

---

## 4. One-paragraph answer set

* **DEDUP_SORT:** neutral. Inert at n=1 (proof: ~17 % per-kernel spread on identical code), ≤4 % at n=8,
  and the clean interleaved A/B shows 0.5-0.8 % at every width. Keep it on (free), stop A/B-ing it; the
  dedup win is `CHERRY_MOE_DEDUP_GU`, not the order.
* **AUX_PROF absolute values:** not per pass (×2.25) and not production (router/ctrl fusions off), plus
  ±11 % process-to-process clock drift. Use it for ratios within one process, or fix §0.1-0.2 first.
* **The verify gap is 2.2× the DRAM floor at both widths, and ~70 % of the n=4 excess is four things:**
  the gate_up stream at 63-68 % of the mmv6 ceiling, ~5.4 ms of 8-64-WG F32 GEMVs and a 4×-oversubscribed
  `mix_b`, the dense `nb>1` GEMV penalty, and the down kernel's last 30 %.
