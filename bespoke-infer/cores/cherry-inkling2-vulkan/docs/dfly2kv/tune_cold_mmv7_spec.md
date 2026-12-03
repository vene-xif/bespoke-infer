# Zero-GPU read-only audit: cold-DRAM `mmv7` vs single-row `mmv` in cherry tuner

Date 2026-11-30. No GPU processes, builds, or engine runs. Read only:
`bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/tune.rs` (308 lines),
`engine/src/engine.rs` (5 833 lines), `engine/shaders/{mmv,mmv7}.comp`, `engine/src/gpu.rs`,
`~/.cache/cherry-inkling2/tune-03-00.0.json` (675 keys), `tune-03-00.0.json.v20.bak`,
the mainline GGUF header (tensor shapes/types), and existing cold-bench reports in `/tmp`
(`mmv8_q8_q6_report.md`, `mmv8_q8_q6_bench.log`, `mmv7_dbuf_report.md`,
`.system_generated/tasks/task-6197.log`). The only write is this spec.

Reader key: choice `0` = single-row `mmv` (NB rows per wave, weights reused in registers),
`1..=64` = `mmv3 R{choice}`, `100+r` = `mmv4 Rr` (batch-1), `3000+...` = `mmv6`,
`4000+w` = `mmv7` with `WAVES=w`. `CANDIDATES_VERSION = 21` (`tune.rs:131`), and all current
keys in the JSON are `v21-*` or older; only `v21-*` keys are live.

## 1. Every dense `nb=2/4/8` shape currently NOT on `mmv7`

`v21` has **62** dense `nb=2/4/8` keys: **42 non-`mmv7`**, **20 already `mmv7`**.
Format ids from `model.rs:106-124`; names from the GGUF header and `engine.rs:2673-2682,3123`.
"main" = target model (`Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf`); "drafter" = DFlash-2 /
IQ4_NL Q8_0 exception tensors (`f10` = IQ4_NL draft inject).

| fmt | K×M | nb | choice | dispatched as | engine tensor / role |
|---|---|---:|---:|---|---|
| f0 F32 | 2304×128 | 2 | 0 | `mmv` | loop control (F32) |
| f0 F32 | 2304×128 | 4 | 0 | `mmv` | loop control (F32) |
| f0 F32 | 2304×128 | 8 | 0 | `mmv` | loop control (F32) |
| f1 BF16 | 2304×24 | 2 | 0 | `mmv` | `attn_sink_proj` |
| f1 BF16 | 2304×24 | 4 | 0 | `mmv` | `attn_sink_proj` |
| f1 BF16 | 2304×24 | 8 | 0 | `mmv` | `attn_sink_proj` |
| f1 BF16 | 2304×32 | 2 | 0 | `mmv` | `attn_k/v_conv_proj` |
| f1 BF16 | 2304×32 | 4 | 0 | `mmv` | `attn_k/v_conv_proj` |
| f1 BF16 | 2304×32 | 8 | 0 | `mmv` | `attn_k/v_conv_proj` |
| f2 Q8_0 | 2304×256 | 8 | 0 | `mmv` | drafter `fc`/head |
| f2 Q8_0 | 2304×384 | 2 | 4 | `mmv3 R4` | `attn_rel` (main, 33 visits/step) |
| f2 Q8_0 | 2304×384 | 4 | 0 | `mmv` | `attn_rel` (main, 33 visits) |
| f2 Q8_0 | 2304×384 | 8 | 0 | `mmv` | `attn_rel` (main, 33 visits) |
| f2 Q8_0 | 2304×576 | 8 | 4 | `mmv3 R4` | drafter ffn |
| f2 Q8_0 | 2304×1024 | 4 | 0 | `mmv` | `attn_k`/`attn_v` (main, 42+44 visits) |
| f2 Q8_0 | 2304×1024 | 8 | 0 | `mmv` | `attn_k`/`attn_v` (main, 42+44 visits) |
| f2 Q8_0 | 3072×2304 | 2 | 0 | `mmv` | `attn_output` (main, 43 visits) |
| f2 Q8_0 | 6912×2304 | 8 | 0 | `mmv` | drafter `ffn_down` |
| f2 Q8_0 | 9216×2304 | 2 | 0 | `mmv` | drafter `ffn_down` |
| f2 Q8_0 | 9216×2304 | 4 | 0 | `mmv` | drafter `ffn_down` |
| f3 Q4_K | 2304×3072 | 8 | 4 | `mmv3 R4` | `attn_q` (main, 3 visits) |
| f4 Q5_K | 2304×384 | 2 | 0 | `mmv` | `attn_rel` (main, 2 visits) |
| f4 Q5_K | 2304×384 | 4 | 0 | `mmv` | `attn_rel` (main, 2 visits) |
| f4 Q5_K | 2304×384 | 8 | 0 | `mmv` | `attn_rel` (main, 2 visits) |
| f4 Q5_K | 2304×1024 | 2 | 0 | `mmv` | `attn_k` (main, 3 visits) |
| f4 Q5_K | 2304×1024 | 4 | 0 | `mmv` | `attn_k` (main, 3 visits) |
| f4 Q5_K | 2304×1024 | 8 | 0 | `mmv` | `attn_k` (main, 3 visits) |
| f4 Q5_K | 2304×3072 | 2 | 4 | `mmv3 R4` | `attn_q`/`attn_gate` (main) |
| f5 Q6_K | 2304×384 | 2 | 0 | `mmv` | `attn_rel` (main, 13 visits) |
| f5 Q6_K | 2304×384 | 4 | 0 | `mmv` | `attn_rel` (main, 13 visits) |
| f5 Q6_K | 2304×384 | 8 | 0 | `mmv` | `attn_rel` (main, 13 visits) |
| f5 Q6_K | 2304×1024 | 2 | 0 | `mmv` | `attn_k`/`attn_v` (main, 3+4 visits) |
| f5 Q6_K | 2304×1024 | 4 | 0 | `mmv` | `attn_k`/`attn_v` (main, 7 visits) |
| f5 Q6_K | 2304×1024 | 8 | 0 | `mmv` | `attn_k`/`attn_v` (main, 7 visits) |
| f5 Q6_K | 2304×3072 | 2 | 0 | `mmv` | `attn_q` (main, 12 visits) |
| f5 Q6_K | 2304×3072 | 4 | 0 | `mmv` | `attn_q` (main, 12 visits) |
| f5 Q6_K | 2304×3072 | 8 | 0 | `mmv` | `attn_q` (main, 12 visits) |
| f10 IQ4_NL | 2304×1024 | 2 | 0 | `mmv` | drafter inject GEMV |
| f10 IQ4_NL | 2304×1024 | 4 | 0 | `mmv` | drafter inject GEMV |
| f10 IQ4_NL | 2304×1024 | 8 | 0 | `mmv` | drafter inject GEMV |
| f10 IQ4_NL | 4096×2304 | 8 | 0 | `mmv` | drafter inject GEMV |
| f10 IQ4_NL | 6912×2304 | 8 | 4 | `mmv3 R4` | drafter inject GEMV |

Already `mmv7` at `nb=4/8` (so **no** saving from this fix):
f2 Q8_0 2304×3072 (`attn_q`/`attn_gate`, 4002), f2 Q8_0 3072×2304 (`attn_output`, 4004),
f4 Q5_K 2304×3072 (`attn_q`/`gate`, 4002/4008), f4 Q5_K 2304×201024 (`output.weight`, 4002/4004),
f5 Q6_K 3072×2304 (`attn_output`, 4002/4004), f2 2304×4096, f2 9216×2304 nb8, f3 2304×3072 nb4,
f10 2304×4096/6912 and f2 2304×1024 nb2. **This contradicts the headline's implicit assumption
that q/o Q8_0 are on single-row `mmv`: they are not in v21.**

Engine-side detail (`engine.rs:1652-1662`): for n=4/8, `nb = next_power_of_two(n)`, one dispatch per
shape. `chunk=16`; `mmv_l` rewrites `(100..4000)` to `0` for `nb>1` (so any tuned `mmv4` would be
single-row), but `4000+w` survives as `mmv7`. `mmv7` is disabled only by `AUX_NO_MMV7` (debug).
`mmv_l:1639` forwards to `gemm` only when `AUX_PF_FAM` contains `dense` (default off) or `acc` is set;
the head path (`engine.rs:4100-4104`) uses the same rules. Therefore table above is the live
verify dispatch. `pf()`/prefill is a different path and out of scope.

`v20.bak` shows how noisy these picks are: 24 of the 62 keys flipped `mmv7`↔`mmv`/`mmv3` from v20
to v21 (e.g. `f5-k3072-m2304 nb8 0→4004`, `f5-k2304-m3072 nb2 4002→0`,
`f2-k3072-m2304 nb8 0→4004`, `f4-k2304-m1024 nb4/8 4→0`). Near-ties in a warm bench, not a
kernel property.

## 2. How `tune.rs` benchmarks `nb>=2` today

- `tune_one` allocates one weight tensor, one `x` (`16*k*4` B), one `y` (`nb*m*4`), ids/tick;
  the **same `t.addr` is used for all 8 dispatches of every candidate** (`tune.rs:173-178, 243-290`).
  The 8 dispatches are recorded back-to-back in one `Rec`, submitted and GPU-timestamp-profiled;
  `per = ns / cnt` where `cnt=8` (`tune.rs:262-275, 286-298`).
- Comment `tune.rs:297` says "skip the first (cold) run by using the mean of all" — factually wrong:
  the mean **includes** the cold run, and 7 of 8 reads are hot. For per-layer dense weights
  (0.7–7 MB) the whole tensor fits the 128 MB Infinity Cache after dispatch 1; for the 318 MB head
  it does not, which is why the head retains `mmv7`. This is the exact mechanism that lets
  single-row `mmv` (and `mmv3`) win in-tuner while losing 1.4–3.1× on cold DRAM
  (`/tmp/mmv8_q8_q6_bench.log`: Q8_0 k/v n8 0.0187 vs 0.0080 ms, q n8 0.0564 vs 0.0183).
  `mmv.comp` decodes each weight once and keeps NB accumulators, so its cold loss is not NB×
  weight traffic; the measured gain comes from `mmv7`'s 8-lane/row superblock decoding and LDS-staged X.
- Candidate set (`tune.rs:194-241`):
  * `0` (`mmv`) is unconditional for every non-situ shape, including all `nb>1`.
  * `mmv3` R4/R8/R16 if `r*ceil(row_bytes/4) <= 8192`.
  * `mmv6` only when `nb==1 || moe` (so **never** for dense `nb>=2`).
  * `mmv7` (`4000+w`, `w in [1,2,4,8,16]`) when `!situ && nb>1 && !moe && gpu::mmv7_fmt(fmt)
    && k%256==0` and neither `CHERRY_MMV7` nor `AUX_MMV7` is `"0"` (`tune.rs:221-233`).
  * `mmv4` only when `nb==1 || moe`.
  * `situ` keys are mmv6-only, irrelevant here.
- Answer on coverage: **yes**, every Q8_0/Q6_K/Q5_K/Q4_K/IQ4_NL dense `v21` shape at
  `nb=2/4/8` has `mmv7` in its candidate set: all their K values (2304/3072/4096/4608/6912/9216)
  are `%256==0`, and `gpu::mmv7_fmt` covers fmt `0..=5 | 10` (`gpu.rs:676-678`). Excluded: fmt
  6–9/11 (`gpu.rs` comment), MoE `nb=1`, and any K not divisible by 256. `CHERRY_MMV7=0` opts out.
  The problem is purely **ranking**, not absence of the candidate.
- No `DBUF` candidate exists: `mmv7_spec` emits `[fmt, nb, k/32, waves, 64*waves]` only
  (`gpu.rs:681-684`), and the repo shader double-buffers `XC` only for `FMT==10`
  (`mmv7.comp:18,158-159`). Task-6197's FMT≤5 `DBUF=1` kernel lives only in `/tmp/mmv7_dbuf.comp`.
- mmv6's candidate filter was tried and rejected before (kernel-kb
  `2026-11-25_tune-cold-cache-candidate-filter_attempt01.md`: 0.2–0.3 ms/step slower). That
  experiment removed mmv3/mmv4 where mmv6 applied (batch-1 kernels), not single-row `mmv` where a
  purpose-built batched `mmv7` applies. Do not cite it to reject this narrower filter.

## 3. Exact minimal fix

**Primary (one file, no shader change, no engine change): disqualify `c==0` for `nb>1` exactly
when `mmv7` is a candidate, and bump the cache version.**

In `tune.rs`, compute the eligibility once before candidate construction (move the existing
predicate at lines 227-229 up), e.g.:

```rust
let mmv7_ok = !moe && nb > 1 && gpu::mmv7_fmt(t.fmt) && t.k() % 256 == 0
    && [std::env::var("CHERRY_MMV7"), std::env::var("AUX_MMV7")]
        .iter().flatten().all(|v| v != "0");
let mut cands: Vec<Choice> = if situ || mmv7_ok { Vec::new() } else { vec![0] };
```

then replace the long `if` at lines 227-229 with `if mmv7_ok { for wv in [1,2,4,8,16] { cands.push(4000 + wv); } }`.
Keep `mmv3` R4/8/16 and every other candidate as-is. Bump `CANDIDATES_VERSION` **21 → 22**
(`tune.rs:131`) and update its doc comment, so the 42 stale keys are re-tuned rather than read
from JSON. `mmv_l`/`mmv_eff` need no edit: they already dispatch `4000+w` for `nb>1`.

Why this and not a cold-weight-pool tuner as the *minimal* fix:
- A rotating pool needs ≥128 MB of distinct weight bytes, a second device arena, a pointer
  substitution in `mk_push` (`t.addr` → rotated address), and per-tensor copy setup; for the
  318 MB head it needs ≥2 copies. It changes every cached choice (full re-tune) and can alter mmv6
  picks that are already correct. Much larger blast radius; keep it as a separate follow-up
  experiment with its own version bump and A/B, not part of this fix.
- Disqualifying `c==0` only removes a kernel that cold-bench loses by 1.39–3.11× at these shapes;
  it retains `mmv3`, so the 2026-11-25 failure mode (removing useful LDS-staging kernels) is avoided.
  mmv3 picks that remain (f2 2304×384 nb2, f2 2304×576 nb8, f3 2304×3072 nb8, f4 2304×3072 nb2,
  f10 6912×2304 nb8) should get their own cold bench later; do not blanket-remove them.

Validation after applying (not done here — zero-GPU audit): full `v22` re-tune, G2/G3/G4 gates,
then the 1-row/4-row/8-row spec-check bit-identity check (`engine.rs:1647-1649`). A/B verify
stage times at n=4 and n=8 with `AUX_PROF=1`, and confirm no regression on the tiny F32/BF16
control shapes (their `mmv7` grid is 1–4 WGs; if they regress, add a `rows>=...` guard to
`mmv7_ok` rather than excluding the whole format).

### `DBUF=1` for FMT≤5: yes, but as a separate gated candidate

Task-6197 (`/tmp/mmv7_dbuf_report.md`) is bit-exact and spill-free; K-loop barriers drop 2→1.
Cold, per verify step: Q8_0 3072×2304 nb8 **+3.6 µs (+10.5 %)**, Q8_0 1024×2304 nb8
**+1.1 µs (+8.7 %)**, Q8_0 2304×3072 nb8 +0.8 µs, Q8_0 2304×3072 nb4 +0.2 µs,
Q6_K 2304×3072 nb8 +0.8 µs; but Q5_K 2304×201024 (`output.weight`) nb8 **−65.6 µs (−6.1 %)**
because 6,282 WGs already hide the barrier and 17.4 KiB LDS cuts residency 4→3 WGs/CU.
Recommendation:
1. Do **not** fold DBUF into the `4000+w` range: add a new candidate family (e.g. `5000+w`)
   with a sixth shader specialization constant, a version bump ≥23, and the exact shader delta
   from `/tmp/mmv7_dbuf.comp`. Keep the FMT==10 double-buffer path unchanged.
2. Gate it to `fmt <= 5 && t.rows() <= 6912` (excludes the 201,024-row head); only fmt 2/5 have
   measured wins. fmt 3/4 parity was verified but no cold timing was taken — either benchmark
   them first or leave them out of the DBUF candidate set.
3. At nb=8 the LDS cost is real even on small M; if the tuner's warm bench disagrees with the
   cold numbers, keep the shape gate external (do not let a hot L2 measurement promote DBUF
   on a large-M shape).

## 4. Verify ms saved at n=4 and n=8

Cold per-visit `mmv → mmv7` deltas from `/tmp/mmv8_q8_q6_bench.log` (same GPU, ~240 MiB rotating
pool), visits per step from the mainline GGUF and `slot_layer` schedule (48 visits: layers 0–5
and 18–23 once, 6–17 three times):

| shape / role | visits/step | Δ n=4 | Δ n=8 |
|---|---:|---:|---:|
| Q8_0 2304×1024 `k`+`v` | 42+44 = 86 | 0.0110−0.0076 = 0.0034 | 0.0187−0.0080 = 0.0107 |
| Q8_0 2304×3072 `q`/`gate` | 30/42 | 0.0328−0.0178 = 0.0150 | 0.0564−0.0183 = 0.0381 |
| Q8_0 3072×2304 `o` | 43 | 0.0320−0.0179 = 0.0141 | 0.0555−0.0184 = 0.0371 |
| Q6_K 2304×3072 `q` | 12 | 0.0445−0.0150 = 0.0295 | 0.0841−0.0191 = 0.0650 |
| Q6_K 3072×2304 `o` | 5 | 0.0434−0.0157 = 0.0277 | 0.0834−0.0203 = 0.0631 |

Reconstruction of the reported **~1.73 / ~4.52 ms/step**: the Q8_0 total used visit counts
86/30/48 and the `mmv7` deltas (0.2924+0.4500+0.6768 = **1.4192** n4;
0.9202+1.1430+1.7808 = **3.8440** n8), then added the **mmv8** (not mmv7) Q6_K-q saving
12×0.0263 = 0.3156 and 12×0.0568 = 0.6816 → **1.7348 / 4.5256**. So the headline mixes two
kernels and counts Q8 `o` at 48 rather than its actual 43.

Correct answer for "every dense nb=4/8 visit uses `mmv7`": per v21, Q8 `q`/`gate`, Q8 `o`,
Q5 `q`/`gate`, Q5 head and Q6 `o` are **already `mmv7`** at nb=4/8. Removing them from the
headline and using the real Q6 `mmv7` delta gives, for the shapes with measured cold numbers:

- **n=4:** 86×0.0034 + 12×0.0295 = 0.2924 + 0.3540 = **0.6464 ms/step measured**
  (equivalently 1.7348 − 0.4500 − 0.6768 + (0.3540−0.3156)).
- **n=8:** 86×0.0107 + 12×0.0650 = 0.9202 + 0.7800 = **1.7002 ms/step measured**
  (equivalently 4.5256 − 1.1430 − 1.7808 + (0.7800−0.6816)).

These are exact lower bounds from measured shapes. Residual unmeasured visits (all currently
`mmv`/`mmv3`): Q8 `attn_rel` 33 visits, Q6 `attn_rel` 13, Q6 `attn_k`/`v` 7, Q5 `attn_k` 3,
Q5 `attn_rel` 2, Q4 `attn_q` nb8 3, plus tiny F32/BF16 controls and drafter-only shapes.
Extrapolating from their byte counts at the measured 130–420 GB/s band gives roughly
+0.1–0.2 ms (n=4) and +0.2–0.4 ms (n=8) **[INFERENCE — needs a cold bench]**; a realistic total
is ≈0.7–0.85 ms/step at n=4 and ≈1.9–2.1 ms/step at n=8. Do not quote 1.73 / 4.52 as the
additional saving from the tune.rs fix.
