# Prefill chunk 4096 + MoE TN=128 on the RX 6900 XT — feasibility & exact accounting

**Repo:** `bespoke-infer/cores/cherry-inkling2-vulkan` @ `a7630a8`, read-only.
**Deploy:** `configs/shell-cherry-inkling2.toml` — `--slots 2`, `--ctx 262144`, `--ram-kv`, QSA v3t,
DFlash-2 IQ4_NL drafter, all-KVarN recipe, `CHERRY_MMQ=1`, `CHERRY_ATTN_PF_F16=1`,
`CHERRY_RESERVE_MIB=384`. Live service `:8088`, core `:8098`.
**Card:** 16,368 MiB; owner's live figures: 13,631 MiB used → **2,737 MiB free with `--ram-kv`**,
**558 MiB free without**.

---

## 0. Verdict

| question | answer |
|---|---|
| Is chunk 4096 worth it? | **No, not by itself.** It is a **−20…−55 ms** net lever on the 4k prefill (1–2.7 % of the 2.02 s wall), for **+1.80 GiB VRAM** on the unmodified KV path. |
| What is the real lever hiding here? | **TN = 128, already in the tree, 0 MiB.** `CHERRY_MOE_TN128=1` is not set in the deployed TOML. Predicted **−143 ms** on the 4k MoE (966 → 823 ms), before any NMAX change. |
| Does NMAX=4096 fit with `--ram-kv`? | **Yes, but tight:** 2,737 − 1,802 = **935 MiB free** after (551 MiB above the engine's own 384 MiB reserve). With the two KV-path fixes below: **1,895 MiB free = comfortable**. |
| Does it fit without `--ram-kv`? | **Hard no.** Even the most aggressive cap set needs **+842 MiB** against 558 MiB free; the unmodified correct path needs +1,802 MiB. It also crosses the drafter's 1,024-page boot floor. |
| Are the premises right? | **Two are 2× off.** 976 ms is the **chunk-1024** point; the chunk-2048 record is **966 ms**. At chunk 2048 the mean is **128 tok/expert, not 64**; at 4096 it is **256, not 128**. The “2× weight reuse” is real only for **2048/TN64 → 4096/TN128**; TN128 alone is **1.67×**, chunk doubling adds the last **1.20×**. |

The clean decision: **run the quiet-card TN=128 A/B at the current NMAX=2048 first** (correctness is
already proven bit-identical at 181/1024/2048 rows). Only pursue 4096 if the measured TN128 win is
large enough to justify a second, much larger change.

---

## 1. Where the 966 ms actually is (and the premise correction)

Measured, `records/2026-12-01_pf-iq2-iq4nl-mmq_attempt01.md`: 4,096 tok, `--chunk 2048 --last-only`,
96 visits (2 chunks × 48 slot visits):

| kernel | ms / 4k request | inferred dot | inferred weight-stage |
|---|---:|---:|---:|
| `gemm_gu_situ_q8` | 652.13 | ~405 | ~247 |
| `gemm_down` | 313.55 | ~203 | ~111 |
| **total** | **965.7** | **~608** | **~358** |

The dot/stage split is the report's measured 405/257 + 203/111 (`rt_pf_ic_moe_i8.md` §8) against the
chunk-1024 numbers; the dot half is chunk-invariant and is carried over. `[INFERENCE ±5 %]`

**Code truth for tokens/expert.** `moe_route` gets `np = n · top_k` pairs (`moe_route.comp:16`,
`engine.rs:3274-3295`); `n_exp=128`, `top_k=8` (`model.rs:96`). Therefore

```
μ = tokens/expert = n · top_k / n_exp = n / 16
n=1024 → 64      n=2048 → 128      n=4096 → 256
```

So the report's “64 tok/expert” is the **1024-row dispatch** (`bespoke-infer/cores/cherry-inkling2-vulkan/research/2026-11-29-gemm-mmq-v5-isa-analysis.md:310`
says exactly this), and the measured 966 ms at chunk 2048 already runs **128 tok/expert**. The
“full TN=128 tile” already exists at chunk 2048; 4096 gives **two** full tiles + a half tail.

**Why more tokens did not fix it.** The item cap is `moe_gu().0` / `moe_dn().0` (`engine.rs:1159-1197`),
**64** unless `CHERRY_MOE_TN128=1` and MMQ v5 are both on. The deployed TOML sets `CHERRY_MMQ=1`
(v5 is eligible) but **does not set `CHERRY_MOE_TN128`**, so the live tile is TN=64. Each expert's `C`
tokens are split into `ceil(C/TN)` items, and each item re-stages its whole W row block.
`gemm_mmq_v5.comp:562-572,653` masks tokens `>= g_n_tok`, so the **dot work is constant**; only the
**number of W stages** grows with `ceil(C/TN)`. **NMAX is not the MoE lever; the item cap is.**

With `C ~ Binomial(np, 1/128)` and large `μ`, `E[ceil(C/T)] ≈ μ/T + (T−1)/(2T)`:

| n (rows) | μ | TN | items/expert | per-token W stages | vs live |
|---:|---:|---:|---:|---:|---:|
| 1024 | 64 | 64 | 1.49 | 0.02331 | 1.20× |
| **2048 (live)** | **128** | **64** | **2.49** | **0.01947** | **1.00×** |
| 4096 | 256 | 64 | 4.49 | 0.01755 | 1.11× |
| 2048 | 128 | 128 | 1.50 | 0.01169 | 1.67× |
| **4096** | **256** | **128** | **2.50** | **0.00975** | **2.00×** |

The last row is exactly the requested “2×”: it is **1.67× from TN 64→128** and **1.20× from the
chunk doubling**. Raising the chunk without TN128 buys 1.11× — noise.

**It is decode-issue-bound, not DRAM-bound.** W bytes/request ≈ 638 items × 2.03 MB (IQ3 gate_up)
+ ~638 × ~1.33 MB (NVFP4 down) ≈ **2.1 GB**, ≈4 ms at 514 GB/s, versus 358 ms measured stage.
The cost is IQ3/NVFP4 LUT decode per staged tile, so the tile-count model is the correct one.

---

## 2. Exact MoE speed model

Stage time scales with the per-token W-stage rate; dot stays at 608 ms. Baseline 966 ms.
All numbers below are 4,096-token prefills.

| config | stage ratio | predicted gu+dn | Δ vs live | Δ vs TN128@2048 |
|---|---:|---:|---:|---:|
| 2048 / TN64 (live) | 1.000 | 966 | — | +143 |
| 2048 / TN128 | 0.600 | **823** | **−143 ms (−14.8 %)** | — |
| 4096 / TN64 | 0.901 | 931 | −35 ms (−3.7 %) | +108 |
| 4096 / TN128 | 0.501 | **787** | **−179 ms (−18.5 %)** | **−35 ms (−4.3 %)** |

**Non-GEMM / dispatch scaling:**

| term | effect at 4096 vs 2048 |
|---|---|
| MoE visits | 96 → 48 (2 chunks × 48 → 1 × 48) |
| dispatch/barrier | −10…−30 ms (0.2–0.6 ms/visit; the 0.62 ms/unit figure in `rt_pf_ic_moe_i8.md` §M3 is a 64-dispatch staging upper bound) |
| `attn_merge` at 4k keys | **+10…+17 ms**: `nch_max = PART_BYTES/(n·8·392·4)` halves 10→5, so `ck` falls 3584→1792 and row×nch rises 6,144→12,288 (+100 %) |
| `attn_pf` kernel | unchanged row-key work at 4k keys (both ~7.34 M/dispatch) |
| other dense GEMMs / LM head | same FLOPs, half the dispatch count (small) |

**Net chunk-4096 marginal over TN128@2048 ≈ −20…−55 ms**, i.e. **1–2.7 %** of the 2.02 s wall.
Upside *not* counted: the TN128 tile is `RM=4 → 64×128`, **128 VGPR / 8 subgroups** versus the
TN64 `RM=8` tile's 160 VGPR (`records/2026-11-30_mmq-v5-moe-tn128_attempt01.md`), so the dot half may
also improve. The dense N=128 tile measured 41.2 TOPS vs 34.0 for the MoE TN64 shape; a 10 % dot
improvement would be another −61 ms. **No clean in-situ TN128 latency exists yet** (the 2026-11-30
A/B was polluted by a co-resident benchmark), so this is not claimed.

At depth the absolute saving grows (stage time × tokens), e.g. 32k prefill ≈ 8× the 358 ms stage, so
the 1.20× chunk term is ≈ −0.57 s, plus 768→384 visits. But `serve.rs:46-47` drops to
`DEEP_PF_CHUNK=512` past `DEEP_PF_FROM=24576`, so the live 4096-row window is **frontier < 24,576**.
Only offline `forward --chunk 4096` can use it deeper, and only to ~32k before the TDR budget (§4.3).

---

## 3. Exact VRAM delta, NMAX 2048 → 4096

All sizes are `engine.rs:2187-2290` (`Bufs`), `2271-2283` (`MbBufs`), `dspark.rs:451-520` (drafter),
`engine.rs:2286-2290` (rings/tail), with `D=2304, ff=1152, top_k=8, n_exp=128, nres=2, ntslots=8`;
256-B arena alignment; exact-size chunks (`chunk_bytes=0`, `engine.rs:2188`).

### 3.1 Buffers that scale with NMAX (Δ MiB, 2048→4096)

| alloc | @2048 | @4096 | Δ | note |
|---|---:|---:|---:|---|
| `gu` (= `dn` alias), `np·max(2ff,D)·4` | 144.0 | 288.0 | **+144.0** | largest; MoE gate/up output for 32,768 pairs |
| `act`, `np·ff·4` | 72.0 | 144.0 | **+72.0** | down-projection input |
| `msgs`, `4nD·4` | 72.0 | 144.0 | +72.0 | depth-mix message banks |
| `ctl[0]` (+2×64-row sets) | 72.5 | 145.0 | +72.5 | controls |
| `inp`, `3nD·4` | 54.0 | 108.0 | +54.0 | 3 input planes |
| `nrm`, `3nD·4` | 54.0 | 108.0 | +54.0 | 3 norm planes |
| `x,opre,mx,xn,hn`, `5nD·4` | 90.0 | 180.0 | +90.0 | mostly sequential scratch → aliasable (§3.3) |
| `q`(=`att`), `gte`, `2n·3072·4` | 48.0 | 96.0 | +48.0 | `q`/`att` alias |
| `k,v,kpre,vpre`, `4n·1024·4` | 32.0 | 64.0 | +32.0 | attn_pf staging |
| `bkv`, `N·8·512` | 8.0 | 16.0 | +8.0 | batch K/V planes (f16 recipe) |
| `xq`, widest MoE-down blocks | 22.5 | 45.0 | +22.5 | `N·top_k·ff/32·40` |
| `xq2`, `3D+O+XQ2_RECORD` | 21.94 | 43.88 | +21.94 | **must update `assert!(XQ2_BYTES == 23_003_200)`** → 46,006,336 |
| `gsplit`, `N·2048·4` | 16.0 | 32.0 | +16.0 | split-K partials; invariant scales with it |
| `mixp`, 2× | 8.44 | 16.88 | +8.44 | |
| `r`,`sink`,`kdyn`,`vdyn`,`rlog`,`ids`,`rw`,`plist`,`pitems*` | ~4.9 | ~9.8 | +4.9 | |
| **`Bufs` subtotal** | | | **≈ +720.3** | |
| `MbBufs`: `emb, b[4], bank_b12, bank_out, pre_out` (8×nD) + tick | 144.1 | 288.2 | **+144.1** | required concurrently |
| **Bufs + MbBufs** | | | **+864.4** | |

Drafter (`dspark.rs:451-475`): `taps` + `tapcat` (4×nD each) + `xn_ctx` (nD) + `kc`,`vc` (n·1024 each)
= **+177.8 MiB** at 4096.

KV-path, forced by correctness (not the MoE):

| alloc | trigger | @2048 | @4096 | Δ |
|---|---|---:|---:|---:|
| `rings`, `nres·40·pair_bytes(RING)` | **RING > NMAX** (`engine.rs:1230-1237`) | 650.0 | 1,290.0 | **+640.0** |
| `tail`, `nres·ntslots·2·tail_cap·2048` | **`tail_cap−128 ≥ 127+NMAX+seal_lag`** (`engine.rs:1501-1515`) | 168.0 | 288.0 | **+120.0** |

### 3.2 Scenario totals (free VRAM after)

| scenario | Δ MiB | free after `--ram-kv` | free after no-`--ram-kv` | shippable? |
|---|---:|---:|---:|---|
| **A** RING/tail unchanged (only Bufs+mb+drafter) | +1,042.4 | 1,695 | −484 | **NO — silent nondeterminism + seal-lag loss** |
| **B** correct KV path (RING 4128, tail 4336) | **+1,802.4** | **935** | **−1,244** | yes with ram-kv; no without |
| **C** B + PART 512 MiB (TDR headroom) | +2,058.4 | 679 | −1,500 | overkill; buys nothing at 4k keys |
| **D** KV commit/seal chunked, RING 2080/tail 2304 | +1,042.4 | 1,695 | −484 | yes with ram-kv; no without |
| **E** D + drafter taps capped at 2048 + `xq2` cap | **+842.4** | **1,895** | **−284** | **best correct case** |

“Comfortable” (≥1.5 GiB free after) is **B: no** (0.94 GiB), **E: yes** (1.90 GiB).
Without `--ram-kv` even E is 284 MiB over; the boot gate `ensure!(npages >= need_pages)` with
`need_pages = 262144/256 = 1024` (`engine.rs:2470-2473`, `serve.rs:265`) makes it a **hard boot
failure**, not a depth tax, at the audit's current ~1,337-page pool. Dropping the drafter or halving
`--ctx` is the only no-`--ram-kv` path, and it is not the live service.

### 3.3 Which buffers can be capped/reused, and for how much

| item | saving | cost/risk |
|---|---:|---|
| `rings` (RING 4128 → 2080) | **−640** | rewrite `kv_commit` to commit a pass in groups ≤ RING (two 2,048-row dispatches per visit). The 2026-11-30 ring-wrap record proves the single-dispatch mechanism; chunked commits restore the invariant. **Recommended.** |
| `tail` (4336 → 2304) | **−120** | run `kvarn_seal` at the same 2,048-row boundary. Keep the boot assert so a future bump fails loudly instead of silently clamping `seal_lag → 0`. **Recommended.** |
| drafter `taps`/`tapcat`/`xn_ctx`/`kc`/`vc` | **−177.8** | process drafter prefill capture in 2,048-row slices; the drafter itself is ≤7 rows. |
| `xq2` | **−21.9** | cap the arena at 2,048 groups; dense Q8 prefill already runs per-tile, but `regx_region`/transpose must slice. |
| `x,opre,mx,xn,hn` alias | −72…−90 | lifetime proof across the pass; several overlap (residual, mix). Higher risk. |
| `inp`,`nrm` reduction | −54…−108 | the three planes are live simultaneously in the loop-control path; not obviously aliasable. |
| `gsplit` cap at 1,024 rows | −8 | breaks `ks·NMAX·rows·4 ≤ gsplit.bytes` unless split-K is sliced too. |
| `gu`/`act` | 0 | fundamental to 32,768 MoE pairs; cannot shrink without re-slicing the MoE (which defeats the chunk). |
| `MbBufs` | 0 | all 8 planes are live per microbatch. |

Realistic floor without a major scratch-lifetime rewrite: **842 MiB (scenario E)**.

---

## 4. Hard limits at NMAX = 4096

### 4.1 Sequence ring — correctness, silent
`RING` must stay `> NMAX` (`engine.rs:1230-1237`). The 2026-11-30 `nmax2048-ring-wrap` record measured
byte-divergence from the first position after a wrapped pass when `RING=1056` and passes were 2,048
rows: one unordered `kv_commit` puts two rows on the same `pos % RING` cell. At 4096 the same defect
returns unless `RING ≥ 4128` (**+640 MiB**) or the commit is split. Nothing fails at boot; the run is
just nondeterministic.

### 4.2 KVarN tail — quality, silent
`engine.rs:1515`: `max_lag = (tail_cap−128) − (127+NMAX)`. With `tail=2304, tail_cap=2688`, NMAX=4096
saturates `max_lag` to **0** and `seal_lag` becomes 0 with no error — the exact L-020a3 drift class the
current default (256) exists to prevent. Raise `tail` to **4,336** (`tail_cap` 4,608, **+120 MiB**), or
seal mid-pass. Add the assertion `NMAX + 127 + seal_lag ≤ tail_cap − 128`.

### 4.3 `attn_pf` row-key / 10 s TDR
`attn_chunk_with_budget` (`engine.rs:561`) sizes `ck` from partial capacity and `PF_ROWKEY_BUDGET=7.3M`
(`engine.rs:541`). Per-dispatch work `n·ck`:

| frontier keys | n=2048: ck / work | n=4096: ck / work | ratio |
|---|---:|---:|---:|
| 4,096 | 3584 / 7.34 M | 1792 / 7.34 M | 1.00 |
| 8,960 | 3584 / 7.34 M | 1792 / 7.34 M | 1.00 |
| 12,288 | 3584 / 7.34 M | 2560 / 10.5 M | 1.43 |
| 24,576 | 3584 / 7.34 M | 5120 / **21.0 M** | 2.86 |
| 32,768 | 3584 / 7.34 M | 6656 / **27.3 M** | 3.72 |

The 2,048-row path is budget-clean to ~35.8k keys; the 4,096-row path only to **~8,960**. At serve's
`DEEP_PF_FROM=24576` the dispatch is 21.0 M row-key units — under the 50.3 M “proven-safe”
(2,048×24,575) envelope, but 2.9× the 7.3 M target. **TDR gate required** at 4k/12k/24k. `PART_BYTES`
512 MiB (+256 MiB) only moves the budget-clean boundary to ~18k and cuts the 24.5k case to 13.6 M;
it does not fix 32k. Not recommended for a 4k benchmark.

### 4.4 Dispatch grid, replay keys, 16-bit indices
* **Grid:** no limit hit. MoE indirect `grid.y = items` ≈ 319 (TN128) / 575 (TN64) vs the Vulkan
  65,535 limit (`moe_route.comp:4-5,35-38`); `pitems` capacity is `128 + NMAX·8/32 = 1,152` items.
  `attn_pf` `grid.x ≈ n/21 = 196`; GEMM grids scale in `M/TM`, `n/TN`.
* **Replay keys:** the row bucket is `usize` (`engine.rs:1917`); 4096 is a new power-of-two bucket.
  `nrun: u16` is the **sequence count** (≤2), not rows. No key truncation. **Must add 4096 to serve's
  warmup buckets** (`serve.rs:248-300`) or the first 4k prompt records lazily.
* **16-bit indices:** none for rows. The only 16-bit quantities are f16 payloads and QSA block ids
  (`nblk ≤ 65536`, ctx/32, independent of NMAX). No shader hardcodes NMAX; the `2048`s in
  `attn*.comp`/`gemm*.comp` are KVarN tile/fmt constants.
* **Compile-time:** `const _: () = assert!(XQ2_BYTES == 23_003_200)` (`engine.rs:1144`) must become
  46,006,336. `regx_region`'s `n ≤ NMAX` assert still holds.
* **Split-K:** `gsplit = NMAX·2048·4` and `ensure!(ks·NMAX·rows·4 ≤ gsplit.bytes)` scale together;
  `ks` depends on `rows_cap=2048`, not NMAX, so the invariant is unchanged.
* **Tests already anticipate 4096:** `budget_invariants` (`engine.rs:8724`) iterates `n ∈ {128…4096}`
  and `n·8·chunk·1568 ≤ PART_BYTES` holds (257.2 M ≤ 268.4 M at `nch=5`).
* **Serve budget:** `PF_CHUNKS·NMAX` doubles to 8,192 rows per submit (`serve.rs:49,592`); keep
  `PF_CHUNKS=2` for pipelining or drop to 1 if decode interleave regresses.

### 4.5 Tile ceiling
TN=256 is not available: the v5 TN128 tile is already `RN=8`, 128 VGPR, 8 subgroups. RN=16 → 256
VGPR, over the 2-WG/CU bar. **256 tok/expert is necessarily 2×TN=128**, which is why the chunk term is
only 1.20× and not 1.67×.

---

## 5. Recommendation

**Step 0 (do now, free):** quiet-card A/B of `CHERRY_MOE_TN128=1` at the current NMAX=2048.
Correctness is already proven byte-identical at 181/1024/2048 rows (2026-11-30 record); only the
latency A/B is missing. Prediction: **−143 ms** on the 4k MoE, ~**−7 %** of the 2.02 s wall, 0 MiB.
Accept if the paired median is ≥20 ms; the 2.02 s → 1.88 s target follows from the model, not a new
kernel.

**Step 1 (only if 4096 is still wanted):**
1. Chunk `kv_commit` at ≤RING = 2,080 rows; run `kvarn_seal` at the same boundary. This removes the
   **+760 MiB** RING/tail tax and the silent-drift hazard.
2. Slice drafter prefill capture at 2,048 rows (**−177.8 MiB**); cap `xq2` at 2,048 groups
   (**−21.9 MiB**).
3. `NMAX=4096`; update the XQ2 const assert, serve warmup buckets, `main.rs:245` help text, and the
   `serve.rs:41-47` comment.
4. Gates: determinism pair (`--chunk 4096 --stride 32`, cmp, twice); ring-wrap and seal-lag asserts;
   `budget_invariants`; `attn_pf` TDR at 4k/12k/24k keys; spec-check widths 0/1/3/7; 4,096-token KL;
   boot VRAM print with `--ram-kv` (expect ≈1.9 GiB free).
5. Do **not** raise `PART_BYTES` for the 4k benchmark; do **not** ship without `--ram-kv`.

**Do not confuse the two levers.** TN128 is a free 15 % MoE win that the deployed TOML is leaving on
the table. Chunk 4096 is a 4 % increment that costs 0.84–1.80 GiB and touches the KV correctness path.
If only one ships this cycle, ship TN128.

---

## 6. Method

* Sizes recomputed from the exact allocation expressions in `engine.rs` (`Bufs` 2187-2290, `MbBufs`
  2271-2283, `XQ2_BYTES` 1140-1144, `RING` 1230-1237, tail 1501-1515) and `dspark.rs:451-520`, with
  256-B alignment and `nres=2, ntslots=8, D=2304, ff=1152, top_k=8, n_exp=128`.
* Cross-check: the same script reproduces the 1024→2048 audit's **+574.2 MiB** with RING held at 2,080
  (the published `chunk2048_audit.md` figure), and **+894.2 MiB** with the actual RING raise to 2,080 —
  so the earlier audit under-counted the real 2048 adoption by ~320 MiB. The 2048→4096 numbers above
  use the same method.
* Speed: measured 966 ms split 608 dot / 358 stage; tile expectation `μ/T + (T−1)/(2T)`; stage scales
  linearly with tiles (proven by the masked-tail code and the 2026-12-01 IQ2/IQ4NL per-kernel record).
  No new GPU run was made in this audit; the TN128 latency is the one missing measurement.
