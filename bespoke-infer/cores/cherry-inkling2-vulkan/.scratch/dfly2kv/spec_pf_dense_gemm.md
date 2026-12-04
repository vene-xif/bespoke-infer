# Spec: dense prefill GEMM — A256 attribution, decoupled tile knobs, zero-VRAM wins (CHERRY / gfx1030)

Date 2026-12-01. Read-only research: no repo file edited, no GPU binary run, no service touched.
Target core: `bespoke-infer/cores/cherry-inkling2-vulkan/` (the user's `engine/src/...` paths). The VENE core has no `engine.rs`/v5 shader.

Evidence labels: **[M]** = source / measurement already in repo or owner-supplied; **[I]** = arithmetic projection from [M], not measured; **[G]** = gate before adoption. All wall numbers are per **2048-token chunk** unless stated; the owner's 4096-token A/B numbers are 2-chunk sums.

---

## 0. Bottom line

1. **`CHERRY_A256=1` cannot change a dense GEMM's spec constants in this checkout.** [M] `mmq_a256()` / `moe_gu_a256()` (`engine.rs:681-691`) are read only by `moe_gu_rows()` (`:863-871`) and `gemm_moe()` (`:2819,2833-2835`). `gemm_inner()` (`:2637-2658`) never calls either. The -5.32 ms gate / -3.70 ms q is therefore **not** a dense tile/LDS/occupancy change; it is a second-order effect (cache/clock/attribution) or A/B noise. Do not use it as evidence for a dense A256 tile. [I]
2. **Decoupling is already structurally free**: dense and MoE spec-word construction live in separate functions. Add strict boot-time knobs in `gemm_inner()` only; leave `mmq_a256()` / `moe_gu_a256()` untouched. `CHERRY_DENSE_A256` should **not** be created as an alias for the MoE tile — dense is already `RM=4/TM=64, RAW=0`; the real dense levers are `TK` and `RN`. [M]
3. **Q5_K and BF16 dense projections are not v5 at all.** `mmq_fmt()` = `{2,3,5,9,11}` (`engine.rs:607-609`); fmt 4 (Q5_K) and fmt 1 (BF16: sink/kdyn/vdyn) go to `gemm2`. The v5 shader's Q5_K-shaped `else` branch (`gemm_mmq_v5.comp:279-343`) has no Q5_K decode and is unreachable from production dispatch. [M]
4. Highest-confidence zero-VRAM win: `TK=64→32` (2→4 WGs/CU; projected 195→150-175 ms). Next: RN=8→4 and Wi reuse across the two token halves. Reaching **110-130 ms is not supportable by micro-opts alone**; it needs a numeric/tile change beyond the verified gates. [I]

---

## 1. Why did `CHERRY_A256=1` appear to speed up dense gate and q?

### 1.1 Exact code path (proof of no direct coupling)

| site | reads `mmq_a256` / `moe_gu_a256`? | effect |
|---|---|---|
| `mmq_a256()` `engine.rs:681-683` | definition | strict `CHERRY_A256 == "1"`; default OFF. The doc comment at `:677-680` still says "ON by default / `CHERRY_NO_A256`" — **stale; code wins**. |
| `moe_gu_a256(t)` `:688-691` | definition | requires `fmt==9 && tn==64 && tx==16 && K%64==0` — dense tensors have fmt 2/3/5 and `MOE=0`, so predicate is false even with the env set. |
| `moe_gu_rows(t)` `:863-871` | yes | changes MoE `moe_route` gate_up row tiles 128→64. |
| `gemm_moe()` `:2819,2833-2835` | yes | selects MoE v5 A256 spec `[9,1,16,4,64,1,WSKIP,0,KO,1,4,SOA]` (TM=64, TN=64, TK=64, RAW=0). |
| `mmv_l_q4()` `:2370-2372`, `gemm_inner()` `:2637-2697` | **no** | dense spec `[fmt,0,16,8,TK,ks,WSKIP,0,KO,XQ,4]`: `MOE=0, TX=16, RN=8, RM=4`, grid `gx=ceil(rows/64), gy=ceil(n/128), gz=ks`. Identical with the env on or off. |
| `Engine::forward` projection fan-out `:3754-3777` | **no** | `q/rel/gate/sink/k/v/kdyn/vdyn` all go through `gemm_prexq` with the same xq regions. |

No spec word, grid, push, LDS allocation, replay bit, or scratch buffer on the dense path depends on `CHERRY_A256`. [M]

### 1.2 What the measured numbers actually are

Owner's 4096-token A/B (2 chunks): dense gate `118.28→112.96` (-5.32), q `107.45→103.75` (-3.70), total -9.02 ms; MoE gate_up +54 ms. The control numbers match `prefill_audit_gemm.md:6-8` per chunk (gate 59.01, q 54.10): 2×59.01=118.02, 2×54.10=108.20. [M]

So the "dense win" is **≤4 % of the gate+q bucket**, in the opposite direction from the MoE regression, and cannot come from a tile change. Plausible second-order causes [I]: (a) A256's 64-row MoE tiles emit ~2.48× more items but with `RAW=0` and 80 VGPRs, changing L2/IC pressure and dispatch interleaving inside the same prefill CB; (b) AUX_PROF's per-label timing attribution of back-to-back GPU dispatches; (c) clock/thermal drift across ABBA arms. **Treat -9.02 ms as unattributed until a two-arm A/B with only `CHERRY_DENSE_*` toggled reproduces it.** Net of the measured +54 ms MoE loss, the env is still strongly negative.

---

## 2. Decoupling and exact dense format/geometry table

### 2.1 Proposed knobs (boot-time, strict parse, default OFF)

In `gemm_inner()` at `engine.rs:2653-2658` only:

```rust
// exact "1" only; boot-time LazyLock like the other CHERRY knobs
let force32 = std::env::var("CHERRY_DENSE_TK32").is_ok_and(|v| v == "1");
let rn4     = std::env::var("CHERRY_DENSE_RN4").is_ok_and(|v| v == "1"); // new: TN 128->64
let tk = if force32 {
    assert!(t.k() % 32 == 0 && (t.k() / ks) % 32 == 0, "DENSE_TK32 needs K%32==0 and K/ks%32==0");
    32
} else if t.k() % 64 == 0 && (t.k() / ks) % 64 == 0 { 64 } else { 32 };
let rn = if rn4 { 4 } else { 8 };
self.mmq_pipe("gemm_mmq_v5", &[t.fmt, 0, 16, rn, tk, ks as u32, wskip(), 0, ko, xq as u32, 4])?;
...
let gx = t.rows().div_ceil(64);       // unchanged: RM=4/TM=64
let gy = self.n.div_ceil(rn * 16);   // 128 tokens/WG today, 64 with RN4
```

- Keep `RM=4` in both arms (dense already has the 64-row tile; no `CHERRY_DENSE_A256` needed). [M]
- `TK=32` is bit-exact by construction: `stage()` calls `stage32(k0,b,q)` once instead of twice with `blk32=0,1`; `kb=k0>>5` and per-format `g4/hi/n/quarter` stay unchanged (`gemm_mmq_v5.comp:228-278,348-350`). `dots()` visits the same two 32-blocks in the same order. [M]
- `RN=4` is bit-exact per token: `dots()` already guards `if (RN > 4u) dots_jg(b,1u,q)` (`:483-488`) and the epilogue loops `jg < RN/4` (`:584`). Only the token grid changes. [M]
- No replay bit needed: these are boot-time pipe specs on the prefill-only path; recorded decode CBs never contain `gemm_mmq_v5` dense dispatches. Do **not** reuse bits 0–10 (`engine.rs:735-751`). [M]
- `CHERRY_DENSE_A256=1` as a name would either be a no-op (RM=4 already) or a different RM/TN tile; **reject** the name to avoid the misattribution in §1. [I]

### 2.2 Every dense projection: format, dispatch, LDS, occupancy

Formats below were read from the pinned GGUF header `/mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf` (744 tensors, v3, read-only parse), counts per 24 layers. `fmt_of()` mapping: Q8_0=2, Q4_K=3, Q5_K=4, Q6_K=5, BF16=1 (`model.rs:105-121`). [M]

| label / tensor | rows × K | v5-eligible formats (layers) | NOT v5 (layers) | v5 grid WGs @n=2048, RN8 |
|---|---|---|---|---|
| `q` `attn_q.weight` | 3072 × 2304 | Q8_0 12, Q6_K 6, Q4_K 3 | Q5_K 3 → gemm2 | 48×16 = **768** |
| `gate` `attn_gate.weight` | 3072 × 2304 | Q8_0 18, Q6_K 1 | Q5_K 5 → gemm2 | **768** |
| `o` `attn_output.weight` | 2304 × 3072 | Q8_0 19, Q6_K 5 | — | 36×16 = **576** |
| `k` `attn_k.weight` | 1024 × 2304 | Q8_0 18, Q6_K 3 | Q5_K 3 → gemm2 | 16×16 = **256** |
| `v` `attn_v.weight` | 1024 × 2304 | Q8_0 20, Q6_K 4 | — | **256** |
| `rel` `attn_rel.weight` | 384 × 2304 | Q8_0 13, Q6_K 9 | Q5_K 2 → gemm2 | 6×16 = **96** |
| `sink` `attn_sink_proj.weight` | 24 × 2304 | — | BF16 24 → gemm2 | 1×16 = **16** (gemm2) |
| `kdyn` / `vdyn` `attn_*_conv_proj.weight` | 32 × 2304 | — | BF16 4 (full layers) → gemm2 | 1×16 = **16** each (gemm2) |

`ks=1` for every one of these at n=2048 (`split_k()` `:1364-1372`: rows·ks·2 ≤ 2048 fails already at ks=2 for rows≥384). `AUX_PROF` 195.41 ms/chunk covers only gate+q+o+k+v; `rel/sink/kdyn/vdyn` are outside that bucket. [M]

**v5 LDS arithmetic** (`gemm_mmq_v5.comp:22-36`; `TM=RM*TX=64`, `TN=RN*TY=128`, `TY=16`, `NK=TK/32`, `K4=8*NK`, `BUF=2` for `RAW=0`):

| array | TK=64, RN=8 | TK=32, RN=8 | TK=64, RN=4 |
|---|---:|---:|---:|
| `Wi[BUF][K4][TM]` int | 8,192 | 4,096 | 8,192 |
| `Xi[BUF][K4][TN]` int | 16,384 | 8,192 | 8,192 |
| `Ws` float | 1,024 (Q8/Q4) / 2,048 (Q6, half-scale) | 512 / 1,024 | 1,024 / 2,048 |
| `Xs` float | 2,048 | 1,024 | 1,024 |
| Q4_K `Wm`+`Xsum` | 3,072 | 1,536 | 3,072 |
| singleton tables | ~16 | ~16 | ~16 |

Declared totals vs documented **shaderstats** (`prefill_audit_gemm.md:171`, `spec_pf_gemm_occupancy.md:262-276`):

| format | declared (TK64/RN8) | shaderstats (TK64/RN8) | projected shaderstats (TK32/RN8) | projected (TK64/RN4) |
|---|---:|---:|---:|---:|
| Q8_0 fmt2 | 27,672 | **26,112** | **12,288** | ~18,432 |
| Q6_K fmt5 | 28,696 | **28,672** | **14,336** | ~19,456 |
| Q4_K fmt3 | 30,736 | **30,720** | **15,360** | ~21,472 |
| Q5_K fmt4 | 27,672 (unreachable) | n/a | n/a | n/a |

The declared-vs-shaderstats gaps are compiler elision/rounding; **use the shaderstats column for residency gates**, and re-measure it for every new spec combination. [M + I]

**VGPR / residency / waves** (wave32 is default via `mmq_w32()`/`mmq_pipe()`, `:2246-2255,670-675`):

| arm | VGPR | LDS cap | WGs/CU | wave32 waves/SIMD resident | waves/WG | total waves/CU over q's 768 WGs |
|---|---:|---:|---:|---:|---:|---:|
| shipped TK64/RN8 | **128** [M audit] | 26–31 KiB | **2** | **4** of 8 | 8 | 76.8 |
| TK32/RN8 | expect ≤128 [G] | 12–15 KiB | **4** | **8** of 8 | 8 | 76.8 (2× K loops, same WGs) |
| TK64/RN4 | expect ≤128 [G] | 18–21 KiB | **3** (strict ceiling 65,536/3 = 21,845 B) | **6** | 8 | 153.6 (2× WGs) |

At 128 VGPR a WG already occupies 4 of 8 SIMD slots by registers, so LDS is the binding constraint today; at TK32 LDS drops below the 16,384 B threshold and registers become exactly full. [I]

**gemm2-only dense paths** (fmt 1/4): spec `[fmt,0,16,8,16,ks,0,0,RM,wskip(),0,1]` (`:2666-2667`), `TM=RM*TX` with `RM=4` for rows≤64 (sink/kdyn/vdyn) and `RM=8` otherwise; LDS from `gemm2.comp:27-48` is `Wt[TK][TM/4] + Xt[TK][TN/4] + WT[DQ16_GRID_+128]` ≈ 3.7 KiB for the small BF16 tiles (declared arithmetic, **not** shaderstats-verified). Neither `CHERRY_DENSE_TK32` nor RN4 affects them. [M + I]

---

## 3. Zero-VRAM micro-architectural wins inside `gemm_mmq_v5.comp`

Baseline ISA (`bespoke-infer/cores/cherry-inkling2-vulkan/research/2026-11-29-gemm-mmq-v5-isa-analysis.md:116-120`, `prefill_audit_gemm.md:126-130`): Q8_0 dense RN8 = 932 instr/step, 512 dot4, 72 LDS reads, 42 `s_waitcnt`, 0.455 instr/MAC; Q6_K = 1,217 instr/step, 488 non-dot VALU, 76 LDS reads, 51 waits, 0.594 instr/MAC. All items below add **no device memory**.

| rank | change (exact site) | mechanism | projected dense wall [I] | risk / gate |
|---:|---|---|---|---|
| 1 | **`CHERRY_DENSE_TK32`** (`engine.rs:2657`; shader NK/K4 arrays `:26-36`, `stage()` `:348-350`) | 4 WGs/CU, 8 wave32/SIMD vs 4; same dot count and K order, 2× barriers/steps. WSKIP skips only `dots()`, never `stage()` (`:229,577-582`), so empty-token waves pay doubled stage. | 195 → **150-175 ms** | [G] selftest bit-exact, shaderstats VGPR≤128/0 spills, quiet-card ABBA at n=512/1024/2048. |
| 2 | **`CHERRY_DENSE_RN4`** (`engine.rs:2658,2689`; `dots()` `:483-488`) | Xi/Xs halve → 3 WGs/CU; token grid doubles; per-WG dots halve but total dots unchanged. Better tail fit at n not multiple of 128; worse at n=2048 if extra WG waves dominate. | 195 → **160-180 ms** | [G] grid/push change is replay-sensitive; keep prefill-only + bit-exact selftest. |
| 3 | **Reuse `Wi` across both `jg` halves** (`dots_jg()` `:390-481`, `dots()` `:483-488`) | Today `dots_jg(0)` and `dots_jg(1)` each reload the same `Wi[b][k4][row]` fragment. Hold `wc` once in registers, widen `iacc[RM][4]→[RM][8]`, dot x0..x3 of both token halves per k4. Cuts roughly half of Wi LDS reads (≈32 of 72/step) and the dependent load→dot chain. | 195 → **175-185 ms** (−5…−8 %) | [G] +32 int accumulators/thread may push 128→160 VGPR and undo occupancy; abort if shaderstats spills or WGs/CU drops. |
| 4 | **Q6_K sign/scale ALU fold** (`:244-263`) | `is_neg = (q&0x20202020)^0x20202020; (is_neg<<2)|(is_neg<<1)|is_neg` = 3 shifts+2 ORs per packed word; try multiply-by-7 or a byte-LUT-free bitfield formulation. Also hoist `d * I8(scales[..])` per half (already once per half; keep). Q6_K has 488 non-dot VALU/step vs Q8_0's 235. | Q6_K share only (28 of 120 v5 layer-visits): **−5…−8 ms** overall | [G] bit-exact byte compare on all Q6_K tensors; no LDS growth. |
| 5 | **Q4_K min-term fold** (`:290-301,474-479`, `dq.glsl:381-396`) | `wm[i]*xsum[j]` is a separate 16-FMA flush per `jg`; try fusing it into the same epilogue as `ws*xs` by pre-adding the two scales where algebra permits (min term uses a different unpacked scale, so not trivially mergeable). | q's 3 Q4_K layers: **≤3 ms** | [G] numeric gate; likely not worth the correctness risk. |
| 6 | **Wi LDS bank swizzle** (`:31,360-369`) | Row-major `Wi[b][k4][rbase0+0..3]` with `tx=0..15` gives stride-4-word accesses (2-way bank reuse); XOR-swizzle the stored row index to decorrelate. | **≤5 ms** | [G] audit `:173-178` says bank conflicts are not dominant; measure ISA/wall before adopting. |
| 7 | **3-ahead k4 prefetch / wider `ds_read_b128`** (`:354-468`) | 2-ahead prefetch is already implemented; a third in-flight fragment raises register pressure and `b128` was already refuted (ACO emits `ds_read_b64`, `deadends.md` 2026-11-28). | **0** (reject) | [M] do not retry declaration-only vectorization. |

**Rejected / not viable without a numeric change** [I]: deferring the f32 flush across 32-K blocks (per-block Q8_0 `d` and Q8_1 `dx` scales make a shared integer accumulator wrong); `v_dot2_f32_f16` via SPV_VALVE (dead end, ROI #18); any new pre-unpacked weight plane (costs VRAM, violates “zero-VRAM” and the 539 MiB free budget); padded token waves (TN=128 divides 2048 exactly, so `WSKIP` has nothing to recover at the audited chunk size).

**Honest ceiling:** rank 1 alone gives 150-175 ms. Rank 1 + 3 + 4 might reach ~130-150 ms [I]. The requested **110-130 ms** implies ≥1.5× over 195 ms and cannot be obtained from these issue/LDS tweaks at 0.455-0.594 instr/MAC; it needs a different arithmetic path (pre-scaled weights with fewer flushes or a verified mixed-precision dot), which is outside the zero-VRAM contract.

---

## 4. Gates, implementation map, rollout

**Files:** `engine/src/engine.rs:294-302` (pattern for strict boot-time knob), `:2637-2697` (dense spec + grid), `:2246-2255` (wave32 pipe), `:681-691` (leave MoE A256 alone). Shader: `engine/shaders/gemm_mmq_v5.comp:22-36,228-350,354-488,490-600`. Selftest: `engine/src/selftest.rs:27-52,151-231` — add TK32 and RN4 arms to the existing `(2,5,3)` dense fmt matrix; require `diffs == 0` vs the TK64/RN8 control, 0 nonfinite.

**Kernel-kb:** open a record in `bespoke-infer/kernel-kb/` before any shader edit (ground rule 0), including the rejected A256 attribution and every losing arm.

**Gate order:**
1. `glslc -O --target-env=vulkan1.3` + `spirv-val` for each new spec; boot asserts on LDS ≤ 16,384 (TK32 Q6) / ≤ 21,845 (RN4 Q4), `K%32==0 && K/ks%32==0`.
2. `RADV_DEBUG=shaders,shaderstats`: VGPR ≤128, 0 spills, LDS equals the projection table in §2.2, dot4 count 512/step at TK64/RN8, 256 at TK32/RN8 or TK64/RN4; verify **actual** WGs/CU residency (4 and 3), not just declared LDS. RADV silently permits OOB LDS and emits NaNs (2026-11-25 `deadends.md`).
3. `selftest --filter gemm_mmq` (all dense fmt 2/5/3, both wave sizes, both new specs) bit-exact; `forward` KL/top-1 on short.tokens vs f32 reference.
4. Quiet-card (`AUX_NO_REPLAY=1`, `pf_bench_gate.sh ab`) paired ABBA at n=512/1024/2048: per-label `AUX_PROF` dense gate/q/o/k/v **and** end-to-end wall, logit sha256, KL(A‖B). Adopt only if total wall wins and no other stage regresses; keep the knobs default-off until then.
5. Record measured deltas in `engine/LOG.md` and `kernel-kb/`; delete any arm that stops paying for itself.

**Do not** toggle `CHERRY_A256`, `CHERRY_MOE_TN128`, or any MoE route row-tile setting in these A/Bs — the +54 ms / +481 ms MoE regressions would swamp the dense signal.
