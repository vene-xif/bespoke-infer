# Prefill Tier 3 — ROI #17 (`attn_pf` int8 dot4 QK+PV + quantized rel bias) and ROI #19 (fused gate+up→SiTU→Q8_1) implementation spec

**Status:** read-only spec authored 2026-12-01, revised 2026-12-01 after red-team pass 1 (`rt1_pf_roi17_19.md`) and again to align the ROI #19 64-K record layout/indexing with the corrected occupancy `spec_pf_gemm_occupancy.md` §2.1; every BLOCKER/MAJOR/MINOR there is resolved below (resolution map at the end of each ROI). No repo file edited, no GPU binary run. `[M]` = fact read from source/measurement, including owner-supplied `AUX_PROF`; `[I]` = arithmetic projection, not measured. Target: CHERRY / `cherry-inkling2-vulkan` (gfx1030, 80 CU, wave64 default for `attn_pf`, wave32 default for MMQ; `shaderIntegerDotProduct` available), UD-IQ3_XXS. Line numbers are those observed while authoring; the engine file is being edited concurrently — use symbol names as the anchor.

**Ordering:** ROI #17 first (attention dominates at depth: 103 ms @2k, ~405 ms/chunk @16k, ~730 ms/chunk @32k; `prefill_audit_attn.md` §3/§7); ROI #19 second (25–45 ms @2k `[I]`, `prefill_audit_gemm.md` #4). Both are prefill-only; neither may change decode kernels or replayed CBs.

**Ground rules:** every attempt (including rejection) gets a `bespoke-infer/kernel-kb/` record before timing. Do not retry known dead ends: GLSL packed f16 / `v_dot2_f32_f16` on ACO (`deadends.md` 2026-11-28), unconditional SWA key split (2026-11-28), per-visit values in recorded pushes (2026-12-01), `mix32` fusion that recomputes transcendentals per consumer (2026-11-23/12-01), `RAW=0` A256 gate_up as a default (this revision, §19.1).

---

# ROI #17 — `attn_pf` int8 `v_dot4_i32_i8` QK + PV + quantized relative bias

## 17.0 Baseline and target

| item | fact |
|---|---|
| WG shape | 256 threads; `RT=21` rows × 3 q-heads = 63 queries, 4 lanes/query (`sl=t&3`), lane owns 32 dims as 8 vec4; `KB=16` keys staged/block (`attn_pf.comp:25-26,71-74`) |
| Staging today | f32 `Ks/Vs[16][36]` (18 KiB) or packed-f16 `Ks16/Vs16[16][36]` (9 KiB, toggle `CHERRY_ATTN_PF_F16`, default 0); KVarN tile axes `AKS/BKS/CVS[2][128]` (`attn_pf.comp:31-56,124-215`) |
| Hot loop | 8 `dot(vec4,vec4)` QK + 8 `fma(vec4,vec4)` PV per lane per key, f32 only; 4 B LDS per FMA; 2 barriers per 16 keys; VGPR 128 → 1 WG/CU (`attn_pf.comp:233-268`; `prefill_audit_attn.md` §2/§3) |
| Pair mix | SWA = 79 % of depth-0 pairs (40 layers × 1024 keys); full = 21 % but 2.5× dequant cost; at depth SWA is constant and full grows (`prefill_audit_attn.md` §1/§3) |
| Dispatch | `attn_pf.comp` spec word `[kf,vf,kbf,vbf,FP16,SRC32]`; `engine.rs` `attn_pf_f16()` (id 4), `SRC32` (id 5), push carries `relb` f32 table pointer (`engine.rs:3992-4007,4151-4156`) |
| CPU oracle | `selftest.rs:5099-5204`: `m,l` rel 1e-3, `acc` rel 2e-3; 4-case prefill KL 2.9e-4 + top-1 gate (`prefill_audit_attn.md` §8) |
| Dot4 precedent | `dotPacked4x8EXT(int,int)` → `v_dot4_i32_i8` proven in `gemm_mmq*.comp`; both operands signed i8; gfx1030 has no mixed-sign dot acceleration (`gemm_mmq.comp:7-10`) |

Target `[I]`: 103 → ~40 ms @2k; ~405 → ~140 ms/chunk @16k; ~730 → ~260 ms/chunk @32k. Mechanism: 4 MAC/dot instruction, 1 B/MAC LDS, lower VGPRs, 2 WGs/CU. **SWA must use the same dot4 path** — otherwise only 21 % of the work improves.

## 17.1 Exact arithmetic

Notation: `t` = key position, `c` = channel, `tc` = KVarN tile of `t` (`t>>7`), `u_tc` = unsigned N-bit code (N=2..8 from `kv_nbits`), lane's 32 dims = one 32-d block, `w = 0..7` = packed int words of 4 dims each (`sidx` mapping), `qa` = signed i8, `D4 = Σ_w dotPacked4x8EXT(...)` (do not confuse with `sc[16]`, the FA2 score array). All dot operands are **signed** i8: KVarN N=8 codes need an explicit offset (below); SWA/SWA-tail codes are quantized from signed f32 into `[-127,127]` and need none.

### Full attention (KVarN pool, formats 12..18 = N=2..8) — code-domain hoist

`kv.glsl:17-19,283-294` gives `K_tc = Ck_t·(Ak_c·u_tc + Bk_c)`, `V_tc = Cv_c·(Av_t·u_tc + Bv_t)`. Per (query, lane, 128-token tile half `h∈{0,1}`), computed when the tile axis changes. Compile-time offsets for the signed-dot domain (format-specific, K and V may differ):

```
KOFF = kv_nbits(KQ) == 8u ? 128 : 0;    VOFF = kv_nbits(VQ) == 8u ? 128 : 0
Ku[t][w] = pack4(int(u_tc) - KOFF);      Vu[t][w] = pack4(int(u_tc) - VOFF)
```

N=8: `u∈[0,255]` becomes `u-128 ∈ [-128,127]`, exactly representable in signed i8 (no mixed-sign dot exists on gfx1030). The offset is **folded into beta**, not into the dot output:

```
mxq[q][h] = max_c |q_c · Ak_c[h][c]| / 127
s[q][h]   = mxq[q][h] > 0.0 ? mxq[q][h] : 0.0        // zero-scale guard
inv_s     = s[q][h] > 0.0 ? 1.0 / s[q][h] : 0.0
qa[q][h][w] = s[q][h] > 0.0 ? pack4(clamp(round(q_c·Ak_c[h][c]·inv_s), -127, 127)) : 0
beta_q[q][h] = Σ_c fma(q_c, Bk_c[h][c] + KOFF·Ak_c[h][c], beta_q)   // ascending c, one FMA/c
q·K_t = Ck_t · [ inv_s·Σ_w dotPacked4x8EXT(qa[q][h][w], Ku[t][w]) + beta_q[q][h] ]   (1)
```

`Ck_t` is the existing row scalar (`attn_pf.comp:161`). `Ku/Vu` hold packed signed i8 **code bytes with the offset applied**; no per-key scale and no dequant in the dot loop. For N≤7 the offset is 0 and `u` is zero-extended as before. Precision: `u-128` is an exact integer, so the only error is the shared `qa` quantization (band already in §17.5 gate 2); `beta_q` is accumulated in the same ascending-c order as the f32 dequant.

**Per-key tile half is mandatory.** A 16-key block can straddle a 128-token tile boundary. Inside BOTH dot loops the half is selected **per key**:

```
h(t) = (kpos >> 7) == (kb >> 7) ? 0u : 1u;
```

and `qa[q][h(t)]`, `inv_s[q][h(t)]`, `beta_q[q][h(t)]`, `AKS[h(t)]`, `BKS[h(t)]`, `CVS[h(t)]`, `Ck(t)`, `Av(t)`, `Bv(t)` are indexed by `h(t)`, never by the block's `kb>>7`. This mirrors the existing staging selection at `attn_pf.comp:161` (M3 in the audit).

PV (V codes, same lane/tile): stage `Av[t]`, `Bv[t]` row scalars into LDS; `Cv_c` stays in `CVS[h][c]`. Per (query, 16-key block) choose `sW = max_t |Av[t]|·VOFF-independent / 127` with a zero guard, `w8_t = sW>0 ? round(p_t·Av_t/sW) : 0`, and `beta_v[q] = Σ_t p_t·(Bv_t + VOFF·Av_t)` (16 ascending-key FMAs). Then

```
acc_c += Cv_c · [ sW·Σ_t dotPacked4x8EXT(rep4(w8_t), Vu[t][w]) + beta_v[q] ]                (2)
```

`rep4(x) = x | x<<8 | x<<16 | x<<24`. `Cv` is per channel, so apply it *after* the dot chain, not inside `w8`; do not fold `Cv` into `w8`: that would change the arithmetic and break the oracle. Use `CVS[h(t)]` per key (8 vec4 muls/key) when the block straddles a tile; one multiply per block on the fast path where all keys share a tile (same operand order). Guard `sW==0` ⇒ all `w8_t=0` and (2) reduces to `Cv·beta_v`, never `0/0`.

### Sliding window (f16/fmt-7 KV, f16 ring tail, q8/q4 batch cells) — quantize staged K/V to i8

At staging, after the existing decoder produces `v[8]` f32 for each 8-dim group (`attn_pf.comp:152-189`), reduce max over the 4 groups of a lane's 32 dims with `subgroupShuffleXor(mx,1/2)` on the 4 lanes that share the 32-d block (`l8 = sl*4..sl*4+3`), then:

```
mx = max_j |v_j|                       // abs is mandatory; max(v) alone mis-scales negative rows
sK[t][sl] = mx > 0 ? mx/127 : 0;  Ku[t][sidx(2*l8+e)]   = sK>0 ? pack4(round(v[0..3]/sK)) : 0
                                  Ku[t][sidx(2*l8+e)+1] = sK>0 ? pack4(round(v[4..7]/sK)) : 0
```

identically for `Vu/sV` (with its own `mx` and guard). Per (query, lane), quantize the f32 `qv[8]` once per segment into `sq[q]`, `qa[q][8]` with the same abs-max/guard/round/clamp. Score and output:

```
d  = sq[q]·sK[t][sl] · Σ_w dotPacked4x8EXT(qa[q][w], Ku[t][w])                                (3)
sP = max_t p_t / 127;  sP = sP > 0 ? sP : 0;  p8_t = sP > 0 ? round(p_t/sP) : 0                 // per 16-key block
acc_w += sP·sV[t][sl] · dotPacked4x8EXT(rep4(p8_t), Vu[t][w])                                   (4)
```

`p_t` is the existing `exp2((sc[t]-m)*LOG2E)`; `sP` is computed in a first, exp-only pass over the 16 keys and `p8_t` stored in LDS (`P8[63][16]` int, 4032 B) so the second pass needs no extra `exp2`. An all-zero-probability block gives `sP=0, p8=0`, so (4) contributes 0 instead of NaN/Inf. (3) and (4) are the SWA analogue of (1)/(2); both hit 8 dot4 per lane per key, 4× the MAC rate, and read 144 B/key (K) + 144 B/key (V) vs 512+512 B f32.

### Relative bias (R7) — i8, shared by the 3 heads of a row

`r` is per (row, head, 16 dims), `relb[dist]` is a shared table of 16 f32 per distance, `dist = min(pos-kpos, extent)`, `extent=1024` fixed. Precompute once (new 1-WG dispatch `attn_relb_quant`, or extend `reltab.comp`; prefill does **not** dispatch `reltab` today):

```
rbs[dist]   = max_c |relb[dist][c]| / 127;   relbs[dist] = rbs > 0 ? rbs : 0
relb8[dist][16] : i8 = relbs>0 ? round(clamp(relb[dist][c]/relbs,-127,127)) : 0
rqs[row,head]   = max_c |rq[c]| / 127;       rqs = rqs > 0 ? rqs : 0
rq8[row,head][4] : i8 = rqs>0 ? round(clamp(rq[c]/rqs,-127,127)) : 0
bias = rqs · relbs[dist] · Σ_{i=0..3} dotPacked4x8EXT(rq8[i], relb8[dist][i]) - snk            (5)
```

Zero scale on either operand ⇒ its bytes are zero and the dot term is zero; never divide by zero. Invalid/`dist >= extent` keys still write the existing `-1e30` / zero bias path; do not change mask order.

**Sharing:** the 4 lanes of `hj=0` of each row stage `relb8[dist]` for all 16 keys of **that row's block** into `Rb8[ri][key][4]` (+ `Rbs[ri][key]`), behind the barrier already at `attn_pf.comp:225`. `pos` (hence `dist`) differs per row even inside one segment, so the table is shared by the 3 heads of a row but **never hoisted across rows**. All 3 heads reuse the same staged bytes; only the 4 dot4 with their own `rq8` differ. This removes 3× duplicate 64-B global reads per (row,key) and shrinks the bias to 4 dot4.

## 17.2 LDS layout (`DOT4=1`, `KB=16`, `RT=21`; compile-time sized to 1 element when `DOT4=0`)

`DOT4=1` forces `FP16=0` in that pipeline (assert `!(DOT4 && FP16)`), so `Ks16/Vs16` are already `[1][1]` and dead. The old f32 `Ks/Vs[KB][36]` arrays must also be compiled out of the DOT4 build: `shared vec4 Ks[DOT4!=0u ? 1u : KB][DOT4!=0u ? 1u : 36u]` (same for `Vs`). Without this the Full build pays an extra 18,424 B and exceeds the gate (audit B2/m1).

| array | type / shape | bytes | purpose / build |
|---|---|---:|---|
| `Ku`, `Vu` | `int[16][36]` | 2304 ×2 | packed signed i8 codes/quantized K,V; old `sidx(v4)=(v4>>3)*9+(v4&7)` bank mapping, 8 used + 1 pad word per 32-d slice |
| `Kscl`, `Vscl` | `float[16][4]` | 256 ×2 | SWA per-(key,slice) scale |
| `AV`, `BV` | `float[16]` | 64 ×2 | Full V row scalars (Full-only) |
| `Rq8`, `Rqs` | `int[63][4]`, `float[63]` | 1008 + 252 | rq bytes + scale (all 3 heads) |
| `Rb8`, `Rbs` | `int[21][16][4]`, `float[21][16]` | 5376 + 1344 | relb row-shared by 3 heads |
| `Tb` | `float[63][17]` | 4284 | final logits, unchanged |
| `P8`, `Ps` | `int[63][16]`, `float[63]` | 4032 + 252 | quantized probabilities (SWA PV only; Full uses scalar `w8`) |
| `Qa`, `Qs`, `Qb` | `int[63][2][8]`, `float[63][2]`, `float[63][2]` | 4032 + 504 + 504 = 5040 | Full qa/per-tile inverse-scale/beta (Full-only) |
| `AKS`,`BKS`,`CVS` | `float[2][128]` ×3 | 3072 | KVarN tile axes (dead-strip in SWA spec when neither KQ nor VQ is KVarN) |
| `Ks`, `Vs` (f32) | `vec4[1][1]` ×2 when `DOT4=1` | 0 live | old staging, kept only for the `DOT4=0` shader |

Per build (dead arrays are compile-time sized to 1 element, not runtime-skipped):

* **Full** (`DOT4=1`, KVarN, no `P8/Ps`, no `sc` in LDS): 4608 + 512 + 128 + 1008 + 252 + 5376 + 1344 + 4284 + 5040 + 3072 = **25,624 B = 25.02 KiB** (allocates to 25,856 B after 256-B rounding).
* **SWA** (`DOT4=1`, no `Qa/Qs/Qb`, no `AV/BV`; `AKS/BKS/CVS` still staged for a KVarN pool slot): 25,624 − 5040 − 128 + 4284 = **24,740 B = 24.16 KiB** (allocates to 24,832 B).
* `DOT4=0` keeps today's `Ks/Vs[16][36]` layout byte-for-byte.

Both builds ≤ 28 KiB and 2 WGs/CU on 64 KiB/CU (2×25,856 = 51,712 B ≤ 65,536). `sc[16]` stays in registers (§17.3). Do **not** size `P8` into Full or `Qa/AV/BV` into SWA; compile-time specialization is the only reason both fit (audit m3).

## 17.3 Register budget and loop skeleton

Baseline is 128 VGPR / 1 WG/CU (`prefill_audit_attn.md` §2), so the ≤80 target is a *design gate*, not an observed fact. The naive count (audit M1) omitted `rq[4]` (16 VGPR), the KVarN staging temporaries `la/lb/ba/bb` (16) and `beta` intermediates; those cannot all be live with `acc[8]`, `sc[16]`, `qa[8]` and `qv[8]` (32) at once. The intended phase-lifetime budget is:

| phase | live set | VGPR `[I]` |
|---|---|---:|
| quantize preamble (`qv[8]`, `rq[4]`, tile axes) | `qv` 32 + `rq` 16 + addresses ≈ 16 | ~64 |
| K/V + relb staging | `acc[8]` 32 + `la/lb/ba/bb` 16 + addresses/loop ≈ 20 | ~68 |
| phase 1/2 dot loops (SWA) | `acc` 32 + `sc[16]` 16 + `qa[8]` 8 + `sq` 1 + addresses/m/l/valid ≈ 20 | ~77 |
| phase 1/2 dot loops (Full) | `acc` 32 + `sc` 16 + `sq` 1 + addresses ≈ 20 (qa/Qa in LDS) | ~69 |

Invariants: `qv[8]` is dead after the once-per-segment/tile quantization (reloaded from `p.q` for a new KVarN tile, 512 B/query/tile `[I]`); `rq[4]` is read from `Rq8` only while staging a block's bias, then dead before phase 1; `beta_q/beta_v` are LDS (`Qb`, scalar `beta_v`), not live across the 8-dot loop. If ACO keeps any preamble array live across the barrier, the budget is blown — measure with `RADV_DEBUG=shaderstats` on both wave64 and (if used) wave32 twins **before** claiming ≤80. Fallback order if >80 or any spill: (1) move SWA `qa[8]` to LDS (`Qa8[63][8]` int, 2016 B; +8 LDS reads/key) — do this before touching numerics; (2) move `sc[16]` into `Tb[qi][key]` after the bias is consumed (+16 LDS writes/reads per 16-key block); (3) drop the f32 `qv` reload optimization. Never drop `acc[8]` (f32 softmax accumulator) or reorder the dot chains.

Loop (all `[[unroll]]`ed so `sc[KB]` stays a static register, as today):

1. Per segment: load `q`, quantize to `qa/sq` (and `rq8/rqs`, bias table, `P8` staging arrays) → **barrier**.
2. Per 16-key block: existing KVarN axis staging if tile changed (Full), then cooperative K/V staging writing `Ku/Vu` + scales; fill `Rb8/Rbs` with `hj=0` lanes → **barrier**.
3. Phase 1: for `key=0..15`, 8 dot4 + guarded scale multiply (eq. 1/3), per-key `h(t)` selection, XOR-1/2 cross-lane sum, `Tb[qi][key] = d*p.scale + bias - snk`, update `m_blk`, `any_valid`.
4. Phase 2: rescale `l/acc` once per block (`exp2((m-m_blk)*LOG2E)`), compute `p_t`/`sP`/`p8_t` (or `w8_t, beta_v`), then 8 dot4 PV + f32 accumulate (eq. 2/4) with the same per-key `h(t)`.
5. Epilogue `part` writes unchanged (392 f32 slot, 8 vec4 stores, L-034).

Exactness rules: keep the existing ascending key order, ascending channel order for `beta_q/beta_v`, the two-phase softmax rescale point, and the `m=-1e30 / l=0 / acc=0` empty-partial writes. Only the MAC primitive and operand representation change. Zero-scale guards must write zeros, not skip the dot (all lanes stay subgroup-uniform).

## 17.4 Engine, toggle, replay

* New spec constant **`DOT4` at `constant_id = 6`** in `attn_pf.comp` (ids 0–3 `kv.glsl`, 4 `FP16`, 5 `SRC32` — `attn_pf.comp:31` already owns id 5; audit B1). `DOT4=1` sets `FP16=0`. New pipe names `attn_pf_dot4` / `attn_pf_dot4_w32`; spec `[sp[0], sp[1], sp[2], sp[3], 0, src32, 1]` (`SRC32` kept if armed; `DOT4` trailing). Update **every** `g.pipe("attn_pf", &pspec)` site (currently `engine.rs:4151-4156`) with the new 7-word spec for the DOT4 pipes; never mutate the existing `attn_pf` pipeline/spec.
* Toggle `CHERRY_ATTN_PF_DOT4` parsed strict `0|1` (`0`/unset = existing shader), gated on the same device integer-dot support as `MMQ_SUPPORT` (`engine.rs` `set_mmq_support`/`mmq_active`). Explicit `=1` on an unsupported device fails boot, matching `CHERRY_ATTN_PF_F16` policy.
* New GPU buffer for `relb8/relbs` (1025×20 B ≈ 20 KiB) allocated beside `attn_rel_bias.weight`; built once per process by `attn_relb_quant`, pointer pushed in the DOT4 push only (separate push layout, separate pipe). Table is static ⇒ recorded-CB safe.
* Replay: **`ARM_PF_DOT4 = 1 << 15`** (audit M4). Live bits today are 0..10 (`engine.rs:655-670`); 11/12/13 are reserved for ROI #9/#10/#11; 14 is taken by `ARM_GU_FUSE_Q8` (§19.5); 15 is the last free `u16` bit and is claimed here. Add the constant and the `arms_for()` predicate (mirror the toggle+format gate used at dispatch, i.e. `pf_visit && CHERRY_ATTN_PF_DOT4==1 && dot-capable`, not the per-tick push values). Because the bit depends only on env-static choices and the visit's KV format, it is immune to the actual-`n` vs `nb` asymmetry noted in `rt2_pf_roi9_11.md`.
* Decode (`attn3`/`attn_qsa`, `n<=8`, spec-check) never dispatches `attn_pf`; verify this predicate is unchanged. `attn_merge`, `conv_kv_fused`, `qkvr` untouched.

## 17.5 Gates

1. `RADV_DEBUG=shaderstats`: VGPR ≤80, spills == 0, LDS ≤28 KiB; gate both wave64 and (if used) wave32 twins. If phase-lifetime liveness fails, apply §17.3 fallbacks and report the measured VGPR; no occupancy claim without the measurement.
2. `selftest --filter attn_pf` with **two** CPU mirrors: (a) the current f32 mirror (`selftest.rs:5155-5205`) kept as a drift canary at widened band `m/l 5e-3`, `acc 2e-2`; (b) a new deterministic mirror of eq. (1)/(3)/(5) — same i8 rounding, same `KOFF/VOFF` fold, same zero-scale guards, same scale order — held to the existing **1e-3 / 2e-3 band**. Include N=2,3,4,5,6,7,8 pools (N=8 must cover codes ≥128), all-zero slices, all-zero probability blocks and zero `relb/rq` vectors. Never switch to byte compare; f16 already failed that (`deadends.md` 2026-11-28).
3. 4-case prefill KL ≤ 2.9e-4 and top-1 identical; 32k `spec-check` 0 mismatches under the documented acceptance band.
4. `AUX_PROF=1` before/after on `attn_pf`; `attn_merge`, `qkvr`, `kvq`, `qsa_k`, GEMM labels must not move. Target `[I]` 103→40 ms @2k, ~140 ms/chunk @16k, ~260 @32k; 131k TDR probe only if chunking changes (it does not).
5. Decode paired bench `n=1/4/8` + `spec-check 0,1,3,7` bit-identical.

## 17.6 Risks

* i8 rounding adds ~1/127 relative per operand; code-domain `qa` uses original f32 `q·Ak` (no double quantization) — do not compute `qa` from already-i8 `q`.
* `sW` from `max|Av|` (not `max p·Av`) costs accuracy only in the low-probability tail; if KL fails, switch to `sW = max_t(p_t|Av_t|)/127` with `p_t` staged in `P8`-style LDS before quantizing `w8` (retain the zero guard).
* K-block straddling two KVarN tiles must use **per-key** `h(t)` for `Ck/Cv/Ak/Bk`, `qa`, `inv_s`, `Qb` and `beta_q`; a stale half is the same class of bug as the 48k split drift.
* Quantized rel bias error lands directly on logits; the KL gate is mandatory, not optional. `Rb8` is per row, never per tile across rows.
* N=8 fallback if the offset fold ever fails the oracle: gate the DOT4 path to N≤7 (`kv_nbits(KQ)<=7 && kv_nbits(VQ)<=7`) and let N=8 use the unchanged f32 `attn_pf`. No `u8x4` mixed-sign dot is available on gfx1030, so do not propose one.

### Red-team pass 1 resolution (ROI #17)

| finding | resolution |
|---|---|
| B1 id-5 collision | `DOT4` at id 6; spec `[sp0..3, FP16=0, SRC32, DOT4]`; all `attn_pf` pipe call sites updated (§17.4) |
| B2 LDS overflow | `Ks/Vs` sized `[1][1]` when `DOT4=1`; byte sums recomputed to 25.02 / 24.16 KiB (§17.2) |
| B3 N=8 signed | `-128` code offset, folded into `beta_q/beta_v`; N≤7 fallback recorded (§17.1, §17.6) |
| B4 missing `abs` | abs-max in K/V/SWA/PV/relb quantization (§17.1) |
| M1 VGPR | phase-lifetime budget + measured gate + ordered fallbacks (§17.3) |
| M2 zero scale | `s>0 ? 1/s : 0`, `p8=0`, `w8=0`, `relb8/rq8=0` on zero scale (§17.1) |
| M3 per-key half | `h(t)` indexing spelled out for every array and both phases (§17.1, §17.3) |
| M4 replay bit | `ARM_PF_DOT4 = 1<<15`; 11–13 reserved, 14 taken by fused GEMM (§17.4) |
| m1/m2/m3 | §17.2 arrays, per-row `Rb8` wording, compile-time `P8`/`Qa` elimination |

---

# ROI #19 — fused gate+up + SiTU + Q8_1 in the gate_up GEMM epilogue

## 19.0 Baseline

`ff=1152`, `2·ff=2304`, `top_k=8`, `n=2048` (`model.rs`, `prefill_audit_gemm.md` §1). Prefill chain (`engine.rs` `gemm_moe` / situ block, read at `:4529-4605`):

`moe_route` → `gemm_moe(gate_up)` writes `b.gu[pair][0..2ff]` f32 → `situ_q8.comp` reads gate row `i` and up row `i+ff`, applies `situ_act` (`situ.glsl:5-9`), quantizes 40-B Q8_1 blocks into `b.xq` → `gemm_moe(down, xq_pre=true)`.

* `b.gu` traffic: `2048·8·2304·4 = 151 MB/pass × 48 = 7.25 GB` write **and** another 7.25 GB read by `situ_q8` `[M]` audit §1.3; `b.xq` writes `2048·8·36·40 = 23.6 MB/pass × 48 = 1.13 GB` `[I]`.
* `situ_q8` costs ~30.36 ms at 4k/chunk-2048 vs the unfused `situ`+`x_quant` pair (L-034).
* Shipped gate_up tile: v4+LUT `gemm_mmq` `[9,1,16,4,32,1,WSKIP,RAW=1,KO,1,SOA]`, TM=128/TN=64/TK=32, 28,672 B LDS, 128 VGPR (`engine.rs:2760-2761`, audit §1.1). `moe_gu_rows` returns 128 here; `moe_route` gu tiles = `2·ff/128 = 18`.
* XQ block contract (`x_quant.comp`, `situ_q8.comp`): per (row, 32-d block) 40 B = 8 packed i8 words (little-endian 4-d groups) + f32 `dx = max(|v|)/127` at +32 + f32 `sum(v[0..31])` at +36; `q = clamp(round(v*inv), -127,127)`, `inv = dx>0 ? 1/dx : 0`. The 32-dim `mx/sum` reductions use XOR 1 and 2 across the 4 lanes that own the block (`situ_q8.comp:48-68`); sum order is ascending channel; no `isnan` guard.

## 19.1 Why RAW=1 (not A256 RAW=0) is the fused tile — and the perf arithmetic

**Owner measurement `[M]`:** the opt-in A256 `RAW=0` gate_up tile (`gemm_mmq_v5.comp` plane-aware global-read path, `engine.rs` `mmq_a256()` + `CHERRY_A256=1`, default OFF despite the `+14.8 %` ragged-shape note) **lost +54 ms** on the audited n=2048 gate_up. Its static ISA looks better (605 vs 728 instr/step, 21 vs 28.7 KiB LDS, 3 vs 2 WG/CU, `prefill_audit_gemm.md:126-127,168`), so the regression is a memory/occupancy interaction, not arithmetic: `RAW=0` re-reads `d`/`aux`/grid bytes as scattered 16/32-bit global loads from every 32-K step (no LDS `RW` reuse) and its 64-row/64-K tile changes the wave/item mix. **Do not promote `RAW=0` to the fused default** (audit M5).

Traffic budget for fusing `[I]`:

* Removing `gemm_moe(gate_up)`'s `b.gu` write and `situ_q8`'s read removes 7.25 + 7.25 GB/pass; replacing them with 1.13 GB of `b.xq` writes nets **~13.4 GB**. At the measured 507 GB/s streaming ceiling that is ~26 ms, consistent with the shipped `situ_q8` −30.4 ms (kernel-kb 2026-11-30). Plus one fewer dispatch/visit.
* Sharing `Xi/Xs` between the gate and up accumulator chains removes the duplicate X staging of the *two-loop* option A (one barrier/step instead of two), but **does not reduce traffic versus the shipped single gate_up GEMM**, which already stages each XQ block once. Be honest in the A/B attribution: the win is `b.gu` elimination, not a new XQ read reduction.
* The +54 ms `RAW=0` debt is larger than the ~26–30 ms fusion saving `[I]`. Even if the two effects are not additive, a fused `RAW=0` arm cannot be claimed a win without a paired A/B.

**Chosen pairing:** fuse on **`RAW=1` with 64-K raw records** from `spec_pf_gemm_occupancy.md` §2.1, not on A256 `RAW=0`. That plan keeps the staged-`RW` decode path (hence the v4/v5 numerics and the sign LUT), cuts `RW` from `TM·25·4` to `TM·7·4` per 64-K record (12,800 → 3,584 B at TM=128; 6,400 → **1,792 B** at TM=64) and raises occupancy without the global-decode regression. It is an independent toggle: `RAWCS` (`0` = shipped 98-B records, `1` = 64-K records) is opt-in behind `CHERRY_MMQ_RAWCS=1` for the unfused gate_up A/B, and the fused shader uses `RAW=1, RAWCS=1` from its first landing. Static proof only; the fused net win still needs the quiet-card A/B.

Work-sharing options (updated):

| option | LDS / VGPR | work per WG | verdict |
|---|---|---|---|
| A. Two sequential K-loops, gate then up, stage `Xi/Wi` twice | baseline (~21 KiB RAW0 tile) | 2× XQ reads and 2× barriers/token item | fallback only if fused spills |
| B. Fused K-loop, two accumulators, one `Xi/Xs` per K step, **one row pair's `Wi/Ws` resident**, `TK=32, RAW=1, RAWCS=1, RM=4, TN=64, BUF=2` | 13.5 KiB, ~100–112 VGPR | one XQ read/quant per token per K step; one publish barrier + one raw-commit barrier per 64 K | **chosen** |
| C. `RM=2` halves (TM=32) | ~7 KiB, ~50–60 VGPR, 4+ WGs/CU | 36 fused row tiles/item (vs 18) ⇒ 4× XQ traffic and 4× staging preambles | reject; tuning knob only |
| D. `RAW=0` A256 variant of B | ~16 KiB, 80 VGPR | fewer global staging instructions but owner-measured +54 ms on gate_up | reject as default; separate `CHERRY_GU_FUSE_RAW0=1` A/B only |

New shader `gemm_gu_situ_q8.comp`, forked from `gemm_mmq_v5.comp` with the `RM=4/TK=32/RAW=1` path (`:228-350,390-488,541-572,584-599`) plus the 64-K `raw_load/raw_commit/stage` edits of `spec_pf_gemm_occupancy.md` §2.1. New spec constant `RAWCS` at **`constant_id = 12`** in this shader (v5 ids 0–11 are FMT,MOE,TX,RN,TK,KS,WSKIP,RAW,KO,XQ,RM,SOA). Full spec word (13 values, no omission of `RAW` — audit M6):

```
[FMT=9, MOE=1, TX=16, RN=4, TK=32, KS=1, WSKIP, RAW=1, KO, XQ=1, RM=4, SOA=t.soa_flag(), RAWCS=1]
```

Gate rows `m0=gx·64 + tx·4 + i` (`i=0..3`), up rows `m0+ff + tx·4 + i`; `m0 < ff`, so `gx = 0..17`. `p.acc` stays 0 (gate_up writes no accumulator today).

### 19.1.1 64-K raw-record mechanics (bit-exact staging)

An IQ3_XXS superblock is 98 B = `d` 2 B + `qs` 64 B (8 groups × 8 B) + `aux` 32 B (8 groups × 4 B). A 64-K record holds TWO groups `2q, 2q+1` of quarter `q=(k0>>6)&3` (`ib=kb&7`, `ib64=ib&1`), re-packed from two separate qs/aux chunks at the superblock base — not a contiguous `q*26`/`q*24` slice (`spec_pf_gemm_occupancy.md` §2.1):

```
d   = b16(row + sb*98u)   // superblock base, NOT +q*26; canonical -> record bytes mis..mis+1 with mis=2*(sb&1); SOA -> bytes 0..1, bytes 2..3 pad
qs  = 16 B at 2 + 16*q (canonical) / 16*q (SOA plane A)  -> record bytes q0..q0+15
aux = 8 B  at 66 + 8*q (canonical) / 64 + 8*q (SOA plane A) -> record bytes q0+16..q0+23
q0 = SOA ? 4u : mis + 2u;  RWW64 = 7 words (28 B, odd for bank decorrelation); RW64 = TM*7*4 B
```

`stage32` then reads `o = RMIS[r]`, `q0 = SOA ? 4u : o + 2u` (Mis is per row; SOA has a 2-B pad after `d`, so its local offsets equal a `mis=2` canonical record), `d = unpackHalf2x16(rb16(r,o)).x`, `ib64 = kb & 1u` (which 32-K half of the two-group record), `aux = rb32(r, q0 + 16u + 4u*ib64)`, `qq = rb16(r, q0 + 8u*ib64 + 2u*l)`. The previous `g = (kb&7)>>1` with `18+4*g` / `2+8*g`, and the full-superblock `q0+64+4*g` offset, are wrong for a 2-group record: they read beyond its 28 B. All offsets are even and in 0..25/27, so `rb16/rb32` stay legal and no byte-addressed LDS type is needed. Loop: prefetch record `q+1` at `(k0&63)==0`, commit at `(k0&63)==32` (last of the two TK=32 blocks in the record), stage the next half from the new record; all barriers stay wave-uniform and the `wave_tok0 < g_n_tok` WSKIP guard is unchanged (`deadends.md` 2026-11-28, LOG L-020). Commit rate rises 1→4 per 256 K (`~+0.5 barrier/step [I]`), hidden by 4 WGs/CU instead of 3 **[G]**.

Correctness invariant **[G]**: `wsc = d*(0.5+float(aux>>28))*0.5`, sign nibble `si = (aux >> (7*l)) & 127`, grid word `qq`, K order and scale-flush points are byte-identical to the 98-B path; `selftest --filter gemm_mmq` must be bit-identical, not just within rel-L2.

### 19.2 LDS and register budget (hard gates)

```
Wi_g[2][8][64] + Wi_u[2][8][64]  int    = 4096 B (BUF=2, TK=32, RM=4, TM=64 each half)
Ws_g[2][1][64] + Ws_u[2][1][64]  float  =  512 B
Xi[2][8][64] int + Xs[2][64] float      = 4608 B  (shared by both halves)
WT[384] + SM[256]                       = 2560 B  (IQ3 codebook + sign masks)
RW64[64][7] + RMIS[64]                  = 2048 B  (64-K records, RAW=1)
-------------------------------------------------- 
total                                   = 13,824 B (13.5 KiB) <= 28.7 KiB; 4 WGs/CU
```

Fallback ladder: `RAWCS=0` (98-B records) adds 4,608 B → 18,432 B (3 WGs/CU); then `BUF=1` for `Wi` saves 2,048 B (+1 barrier/step) if VGPRs spill; never drop `RM`, `TK=32` or the byte-exact XQ contract. `TK=64` would need ~29.5 KiB and is rejected. VGPR: `g_acc_g[4][4] + g_acc_u[4][4]` = 32; `wc/wn` prefetch for both halves = 32; `xc/xn` = 8; `xs/ws` scales = 12; addresses/loop/temps ≈ 16–28 ⇒ **~100–112, gate ≤128, 0 spills**; if ACO exceeds it, drop `BUF` before `RM`. No epilogue LDS is needed: the Q8_1 reduction is register + subgroup shuffles (§19.4).

### 19.3 K loop

1. `g_xa/g_xok` computed once from `p.list` (unchanged, `gemm_mmq_v5.comp:518-523`); `x_row(tok) = list[off+tok]/xdiv`.
2. Per `k0` (step 32): `stage32_g(k0,b)` and `stage32_u(k0,b)` write the two `Wi/Ws` slots from the same IQ3 weight tensor at row bases `m0` and `m0+ff`; `stage_x(k0,nb)` writes the next X block into the shared Xi buffer `nb=b^1`; raw 64-K record load/commit follows §19.1.1.
3. **barrier** (publish Wi_g/Wi_u/Xi_nb, retire previous). `dots_jg` gate with packed operands `(wc_g,wn_g)` and `dots_jg` up with `(wc_u,wn_u)`, both using the same `xc/xn` loaded once. Flush each 32-K block into its own accumulator: `g_acc_g[i][j] += float(iacc_g[i][j])*(ws_g[i]*xs[j])`, same expression/order for up. Keep the `s_waitcnt` pattern and wave-uniform `WSKIP` guard unchanged; every wave executes all barriers.
4. `k0 += 32`; at end `b ^= 1`. No `p.acc` term, no reordering of dot chains.

Grid comes from `pitems` indirect args: `items[1]=row_tiles=ff/TM=18` (was `2ff/TM`), `items[2]=item_count`, `items[3]=1`. `moe_route`'s gu_tiles must be `ff.div_ceil(64)` in the fused arm; `moe_gu_rows()` must report 64 for this arm, otherwise the known NaN/tile-mismatch bug recurs (`deadends.md` 2026-11-25). Down list/tiles untouched.

### 19.4 Epilogue — direct, byte-exact 40-B Q8_1 stores

For `RN=4`, thread `(tx,ty)` holds rows `m=m0+tx·4+i` (`i=0..3`) and tokens `tok=ty·4+j` (`j=0..3`). With `TM=64`, a thread's 4 gate rows are all in **one** 32-d Q8_1 block: `blk = (m0>>5) + (tx>>3)`, part `p=(tx&7)>>1` covers dims `8p..8p+7`; `tx^1` holds the other four dims of that part, and the 8 threads `tx&7 = 0..7` cover all 32 dims. Use the **gate-side `blk`** for both halves (never the physical up-row block index `blk + ff/32` — the activation vector has only `ff/32 = 36` blocks). For each live `tok`:

```
for i=0..3:  v[i] = situ_act(g_acc_g[i][j]*sc, g_acc_u[i][j]*sc, beta, lb)   // sc BEFORE situ_act
mx = max(max(abs(v0),abs(v1)), max(abs(v2),abs(v3)))                          // abs is mandatory
sum = (((v0+v1)+v2)+v3)
vp[0..3] = subgroupShuffleXor(v[0..3],1u)                                     // tx^1: dims 8p+4..+7
mx = max(mx, max(max(abs(vp0),abs(vp1)), max(abs(vp2),abs(vp3))))
sum += vp0; sum += vp1; sum += vp2; sum += vp3                                // ascending dims 0..7
mx = max(mx, subgroupShuffleXor(mx,2u));  sum += subgroupShuffleXor(sum,2u)    // 16 dims
mx = max(mx, subgroupShuffleXor(mx,4u));  sum += subgroupShuffleXor(sum,4u)    // all 32 dims
dx = mx/127; inv = dx>0 ? 1/dx : 0
q[i] = clamp(round(v[i]*inv), -127,127); q[4+i] = clamp(round(vp[i]*inv), -127,127)
dst = p.xq + (token_row*(ff/32) + blk)*40
if ((tx&1)==0) { U32(dst+8p) = pack4(q0..q3); U32(dst+8p+4) = pack4(q4..q7); }
if ((tx&7)==0) { F32(dst+32) = dx; F32(dst+36) = sum; }
```

`token_row = list[g_off+tok]` (the routed pair). XOR 1 → 2 → 4 is the 8-thread analogue of `situ_q8.comp:53-57`'s 4-lane XOR 1 → 2: each 4-d thread sum is ascending, XOR1 pairs them into the same 8-d sum, XOR2 into 16 d, XOR4 into all 32 d, with the same f32 tree shape and byte-identical `dx/sum` on the first lane (audit B4/B5/M7). `situ_act` is applied **after** the GEMM scale `sc`, matching `b.gu` semantics; never fold `sc` into the accumulator earlier and keep `acc=0` (no `p.acc`) as in `gemm_moe` (m4). XOR stays inside the 16-lane `tx` group for both wave widths; no cross-subgroup reduction. Ordering of `sum` and `round/clamp/pack4` is byte-identical to `situ_q8.comp:40-61`; no `isnan` guard, no fixed `mx` (that was only needed for the `o` region, ROI #17b). `ff%32==0` and `ff<=2048` keep the geometry legal; host asserts `n*top_k*(ff/32)*40 <= b.xq.bytes` as today. Fused writes go to `b.xq` base — never to `Q4_PF_MAX`, never to decode regions.

### 19.5 Engine wiring and A/B

* New pipe `gemm_gu_situ_q8` with 13-word spec §19.1 and distinct push: `w/xq/tick/list/items/scale/tabs`, `row_bytes,K,M,n,ldx,ldy,expert_bytes,xdiv,acc,soa...`, plus `F`, `beta`, `lb` (`p.y = b.xq.addr`; `p.acc = 0`). Strict opt-in `CHERRY_GU_FUSE_Q8=1`, default 0; entry asserts `ff % 32 == 0 && ff <= 2048 && n*top_k*(ff/32)*40 <= b.xq.bytes` before dispatch (m5); predicates: `prefill && situ_q8_on() && hp.ff%32==0 && hp.ff<=2048 && mmq_on(dn.fmt) && tn∈{64,128} && tx==16 && mmq_xq()`, plus `gu.fmt==9 && (gu.row_bytes == 98*(gu.k()/256) || gu.soa.is_some())` (IQ3 canonical/SoA only — RAW=1 staging is IQ3-only).
* On fused: skip `gemm_moe(gate_up)` **and** `situ_q8`; dispatch the fused GEMM; set `dn_xq=true` so `gemm_moe(down, xq_pre=true)` skips its internal `x_quant`. `b.gu` is not read or written by this arm. All other arms (grouped/decode mmv7, mmv6 fused SiTU, dedup gate_up, plain `situ`) remain byte-identical.
* No VRAM growth (`b.gu` becomes dead for the fused visit; `b.xq` unchanged).
* Replay: **`ARM_GU_FUSE_Q8 = 1 << 14`** (audit M8). The fused arm removes `gemm_moe(gate_up)` + `situ_q8`, adds `gemm_gu_situ_q8` and changes the indirect grid's row-tile count (36 → 18) even though the item count is unchanged, so the dispatch set differs from an unfused CB. Mirror `ARM_PF_NO_KVQ` in `arms_for()`: arm iff the fused predicate above holds. Bit 15 is reserved for `ARM_PF_DOT4` (§17.4); 11–13 stay reserved for ROI #9–#11.
* `CHERRY_GU_FUSE_RAW0=1` is a **separate** opt-in for a RAW=0 diagnostic arm only; it must carry its own arm bit only if it ever changes a recorded grid (use bit 15 if ROI #17 is off in that binary, else refuse the combination — the two opt-ins are mutually exclusive by assertion).

### 19.6 Gates

1. `RADV_DEBUG=shaderstats`: ≤128 VGPR, spills 0, LDS ≤28.7 KiB; both wave pipelines. Static `RW64/RWW64` assert: `RW64[64][7]` fits and no `rb16/rb32` offset is odd.
2. **Byte-compare** every emitted 40-B block of `b.xq` against `gemm_moe(gate_up) → situ_q8` on identical inputs with the selftest fixture (`n` 1/4/16/2048, IQ3 canonical + SoA, `ff=1152`, top_k 8, `beta/lb` from hparams); zero differing bytes. Then 4-case KL ≤2.9e-4 + top-1, 32k `spec-check` 0 mismatches.
3. `AUX_PROF=1`: `gemm_gate_up` label disappears or drops by ≥25 ms, `situ_q8` label disappears, `gemm_down` and all decode/GEMM labels unchanged. Quiet-card paired A/B at n=2048/4096 against the **shipped RAW=1 v4+LUT + situ_q8** pair; accept only if net **−25…−45 ms** `[I]` with byte-exact XQ. `RAWCS=1` must also be measured in the unfused gate_up A/B (`CHERRY_MMQ_RAWCS=1`) to attribute any occupancy gain separately. No `RAW=0` promotion without its own positive A/B against the recorded +54 ms regression.
4. Decode paired bench `n=1/4/8` + `spec-check 0,1,3,7` unchanged.

### 19.7 Risks

* `sum` accumulation order, missing `abs`, and a 8-dim-instead-of-32-dim reduction are the byte-exact failure modes; XOR 1/2/4 and the fixed lane order in §19.4 are mandatory. Any reorder fails gate 2 even if KL passes.
* Two accumulators + two weight prefetch chains are the spill risk; measure before adopting `TK=64`; drop `BUF` before `RM`.
* `moe_route` gu tiles and shader `TM` disagreeing causes NaN (`deadends.md` 2026-11-25) — assert 18/64 in the fused arm.
* The RAW=1 64-K record commit adds ~0.5 barrier/step `[I]`; if the paired A/B shows the barriers outweigh the LDS win, fall back to `RAWCS=0` (18,432 B) before considering any RAW=0 arm.
* Do not combine with ROI #15/#16 in the first landing; fuse one mechanism at a time so the A/B attribution is clean.

### Red-team pass 1 resolution (ROI #19)

| finding | resolution |
|---|---|
| B4 `mx` without `abs` | abs-max in §19.4, matching `situ_q8.comp:50` |
| B5/M7 8-dim reduction | XOR 1→2→4 over 8 threads; byte-identical f32 tree (§19.4) |
| M5 RAW=0 regression | RAW=1 + 64-K records chosen; +54 ms quantified vs ~26–30 ms fusion saving; strict A/B gate (§19.1, §19.6) |
| M6 `RAW` omitted from spec | 13-word spec with `RAW=1` and `RAWCS` at id 12 (§19.1) |
| M8 replay set | `ARM_GU_FUSE_Q8 = 1<<14` (§19.5) |
| m4 `sc` order | `situ_act(g_acc*sc, ...)`, `acc=0` (§19.4) |
| m5 host assert | `ff<=2048 && ff%32==0` + xq bytes at fused entry (§19.5) |
| post-rt1 MAJOR (64-K record layout/indexing) | §19.1.1 now matches corrected occupancy §2.1: two-group record (`d` at `row+sb*98u`; `qs` 16 B at `2+16*q`/`16*q`; `aux` 8 B at `66+8*q`/`64+8*q`), stage32 uses `ib64 = kb&1u`, `q0 = SOA ? 4u : RMIS[r]+2u`, `aux = rb32(r,q0+16+4*ib64)`, `qq = rb16(r,q0+8*ib64+2*l)` |

---

## Cross-cutting verification order

1. Land spec + kernel-kb record for each attempt before timing.
2. Static/compile gates (shaderstats, push layout asserts, tile/host assertions, spec-word length asserts).
3. Byte/band oracles (ROI #19 byte compare; ROI #17 quantized CPU mirror + canary band).
4. KL/top-1 + 32k spec-check, then quiet-card paired `AUX_PROF` and `bench-ram`.
5. Decode regression suite last. A win that moves another label or decode number is an attribution shift, not a win.
