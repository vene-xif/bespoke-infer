# Implementation blueprint — ROI #17-QK: `attn_pf` INT8 `v_dot4_i32_i8` QK + quantized relative bias

Core: `bespoke-infer/cores/cherry-inkling2-vulkan`. Basis: `rt2_pf_roi17_19.md` (Pass 2) + source read of
`shaders/attn_pf.comp`, `shaders/kv.glsl`, `engine/src/{engine.rs,selftest.rs,gpu.rs}`.
Read-only pass: nothing below is applied yet. Symbol names are authoritative (line numbers drift).

---

## 0. Decisions locked by this blueprint (all RT2 blockers resolved)

| RT2 | Resolution here |
|---|---|
| **B1** PV-int8 unsound (`dot4` is a reduction) | **QK-only**. PV keeps the shipped `Vs`/`Vs16` f32/f16 `fma` loop, verbatim. No transposed staging, no shared PV scale. |
| **B2** `Qa` per-lane but sized per-query | `qa*` **registers only** (never LDS). 8 VGPR per (half, variant). Correct size is irrelevant. |
| **B3** no Full/SWA build split; union LDS | **one** pipeline, `qa` in regs, `P8/Ps` dropped (`sP ≡ 1/127`, RT2 m4), i8 K staging **replaces** `Ks`/`Ks16` (sized 1×1 under DOT4). Worst case 19,988 B → LDS permits 3 WG/CU. |
| **M1** no test reaches the shader; 3 spec sites | all **3** sites pass **7** words; new `pf_case(..., dot4, w32)` arms; KVarN `13`/`17` fixtures added; new integer mirror. |
| **M3** wave32 twin + names | **no new shader name**; `pipe`/`pipe_w32` on `"attn_pf"`; w32 predicate gains `|| pf_dot4` (§1). |
| **M4** staging contract unspecified; `Ck` missing | staging switched to `kvn_codes8`+`kvn_codes_q`+`pack4(u-KOFF)`; `Ck[KB]` LDS added (+64 B, owner `l8==0` K thread). |
| **m1** `Ks` write guard | guards become `DOT4 == 0u` **in declarations and in writes**. |
| **m2** preamble timing | `qa_ak` built **after** the axes-staging barrier, per tile change (never in the segment preamble). |
| **m3** bias fallback | `-snk` for `dist >= extent`; `relb` read gated on `dist < p.extent`; `kpos > pos` → 0. |
| **m5** `extent` is a push | table sized `extent+1`; scale base = `p.relb + (extent+1)*16`. |

Target: **≥1.5×** on `attn_pf`'s QK phase (measured), 1.6–1.9× inner-loop estimate; the 2.5× of the old §17.0 is withdrawn
(PV untouched). Everything is an **opt-in** (`CHERRY_ATTN_PF_DOT4`, default `0`).

---

## 1. ABI / identity (no push-layout change)

- **Spec constants** (`attn_pf.comp`): ids 0–3 = `KQ,VQ,KVB,VVB` (kv.glsl), 4 = `FP16`, 5 = `SRC32`,
  **6 = `DOT4` (new, default `0`)**. `Gpu::pipe` maps `spec[i] → constant_id = i` (`gpu.rs:424`), so a site that omits
  word 6 silently builds the legacy shader — that is exactly the vacuity RT2 M1 found.

  ```
  let pf_dot4 = pf && k.spec != 2 && attn_pf_dot4() != 0;   // same gate as src32 (ROI #7 precedent, engine.rs:3849)
  let pspec = [sp[0], sp[1], sp[2], sp[3], attn_pf_f16(), src32 as u32, pf_dot4 as u32];   // 7 words
  ```

  Exactly **three** `attn_pf` pipeline sites exist (verified by `grep -n '"attn_pf"'`); all three take the 7 words:

  | site | call |
  |---|---|
  | `engine.rs:4289` | `g.pipe_w32("attn_pf", &pspec)` |
  | `engine.rs:4291` | `g.pipe("attn_pf", &pspec)` |
  | `selftest.rs:5394` | `g.pipe[_w32]("attn_pf", &[f.kf, f.vf, f.kbf, f.vbf, attn_pf_f16(), src32 as u32, dot4 as u32])` |

- **Push stays 160 B.** `p.relb` is *reused*: `pf_dot4` → `b.relbq.addr`, else
  `lw.get("attn_rel_bias.weight").addr`. The `assert_eq!(push.0.len(), 160)` stays at both push sites
  (`engine.rs:4321`, `selftest.rs:5401`).
- **Wave predicate** (`engine.rs`, pf arm):
  `if (attn_pf_f16() != 0 || pf_dot4) && g.supports_w32() && CHERRY_ATTN_PF_W64 unset { pipe_w32 } else { pipe }`.
  Both calls use the name `"attn_pf"` (`spirv::get` matches file stems; a `_w32` stem would panic).
- **Replay bit** `const ARM_PF_DOT4: u16 = 1 << 15;` (0–14 used: bits 11–14 by Batch 3A/L-052, 15 recorded free).
  In `arms_for`: `if pf_visit(k) && k.spec != 2 && attn_pf_dot4() { a |= ARM_PF_DOT4; }` — the `k.spec != 2` filter is
  **mandatory** and mirrors `ARM_PF_NO_KVQ` (`engine.rs:5231`): `attn_pf` serves verify batches too, but a spec=2 verify
  batch must stay bit-identical to the W=0 decode path it follows, so DOT4 is armed (and its spec word set, §1 pspec)
  only for spec 0/1; a bit set without the spec-word gate — or vice versa — would make verify replay a CB recorded
  for the other specialization.
- **Toggle**: `pub fn attn_pf_dot4() -> u32 { static ON: LazyLock<bool> = LazyLock::new(|| cfg01("CHERRY_ATTN_PF_DOT4")); (*ON && dot4_supported()) as u32 }`
  (`cfg01` = strict `0`/`1`, panics otherwise; cached once so dispatch and the replay key cannot disagree).
  Add `pub fn dot4_supported() -> bool { MMQ_SUPPORT.load(Relaxed) }`, and in `gpu.rs`'s `if !dot_i8 { … }` block
  hard-fail a requested toggle (`anyhow::ensure!(!want_dot4, "…: shaderIntegerDotProduct unsupported but CHERRY_ATTN_PF_DOT4=1")`),
  mirroring the existing `CHERRY_ATTN_PF_F16` gate.
- FP16 and DOT4 stay **orthogonal** (4 shader variants); DOT4 never forces FP16 on.

---

## 2. `attn_pf.comp` — the QK path

### 2.1 New LDS / declarations (RT2 m1 included)

```glsl
layout(constant_id = 6) const uint DOT4 = 0u;     // NEW: ROI #17-QK i8 QK + quantized bias; PV unchanged
#extension GL_EXT_integer_dot_product : require    // NEW (float16 / control_flow_attributes already there)

// K staging: the f32/f16 mirrors exist only when the i8 path is off (declaration AND write guards).
shared vec4  Ks   [DOT4 == 0u && FP16 == 0u ? KB : 1u][DOT4 == 0u && FP16 == 0u ? 36u : 1u];
shared f16vec4 Ks16[DOT4 == 0u && FP16 != 0u ? KB : 1u][DOT4 == 0u && FP16 != 0u ? 36u : 1u];
// i8 K codes: 32 dims = 8 dwords per (key, slice); stride 12 dwords (48 B, 16-B aligned -> 2x ds_read_b128,
// 4 distinct slice bases per wave: banks {0,12,24,4} -> conflict free).
shared uint  Ki8[KB][4][12];
shared float Ks8[KB][4];       // SWA path: per-(key,slice) i8 scale (source-agnostic, RT2 §3.5)
shared float Ck[KB];           // Full path: per-key row gauge Ck[t] (owner: the key's l8==0 K thread)

uint pack4(int a, int b, int c, int d) {          // per-shader copy, the repo's convention (7th copy)
    return (uint(a) & 255u) | ((uint(b) & 255u) << 8u) | ((uint(c) & 255u) << 16u) | ((uint(d) & 255u) << 24u);
}
```

`kv.glsl` gains one helper next to `kv_nbits`:

```glsl
// ROI #17-QK: the signed code offset of a KVarN tile. Codes are unsigned u in [0, 2^N); u - KOFF is exact
// in i8 for every N in 2..8, so the dot4 sees signed bytes and KOFF folds into the per-query beta.
uint kvn_koff(uint f) { return 1u << (kv_nbits(f) - 1u); }
```

**LDS budget** (one pipeline, both visit kinds, 256 threads):

| variant | arrays (B) | total | WG/CU by LDS |
|---|---|---:|---:|
| DOT4=1, FP16=1 | Tb 4284 + Ki8 3072 + Ks8 256 + Ck 64 + Vs16 4608 + AKS/BKS/CVS 3072 + seg 8 (+8 dead Ks16) | **15,372** | 4 |
| DOT4=1, FP16=0 | same + Vs 9216 (+16 dead Ks) | **19,988** | 3 |
| DOT4=0 (shipped) | unchanged | 25,796 / **16,608** | 2 / **3** |

Shipped FP16=1 is 16,608 B (Ks16 4,608 + Vs16 4,608 + dead Ks/Vs 32 + Tb 4,284 + seg 4 + AKS/BKS/CVS 3,072), not the
11,996 B an earlier draft listed (that undercounted by one 4,608-B f16 staging plane) → 3 WG/CU, matching the shader's
`~16.5 KiB -> 3 WG/CU` comment. The 11,996 figure is withdrawn.

19,988 → 20,480 with 512-B granularity; 3 × 20,480 = 61,440 ≤ 65,536 ✓ (gate: ≤ 21,845 B = `65536/3`).
**LDS is only half the occupancy leg**: with `local_size_x = 256` (8 wave32) the VGPR leg is
`WG/CU = floor(2048 / VGPR / 8)` → ≤128 VGPR = 2, ≤80 = 3, ≤64 = 4 (playbook §3.1). The DOT4 arm must be gated on the
*measured* count (`RADV_DEBUG=shaderstats`, `MaxWaves`), never on LDS alone (RT2 M2).

### 2.2 Query preamble (registers, RT2 B2)

Segment preamble (`DOT4 != 0`, once per segment, before the key loop):

```glsl
// plain variant: for tail / batch / non-KVarN pool keys
float mp = 0.0;
for (e < 8) for (k < 4) mp = max(mp, abs(qv[e][k]));
mp = max(mp, subgroupShuffleXor(mp, 1u));  mp = max(mp, subgroupShuffleXor(mp, 2u));   // 4-lane XOR max = 128-dim max
float sqp = mp / 127.0, invp = sqp > 0.0 ? 1.0 / sqp : 0.0;
for (e < 8) { qa_p[2e] = pack4(clamp(int(round(qv[e].x*invp)),-127,127), …y…, …z…, …w…);
              qa_p[2e+1] = <same, bytes 4..7>; }        // qa_p[8] uint, 8 VGPR
```

Per **tile change** (RT2 m2 — inside the existing axes-staging `if`, immediately after its `barrier()`, for `h ∈ {0,1}`,
compile-time guarded `if (kvn_fmt(KQ))`):

```glsl
// Ak/Bk of this lane's 32 channels (h = 0: tile of key kb, h = 1: tile of key kb+KB-1)
vec4 ak[8], bk[8];  load AKS[h][32*sl + i], BKS[h][32*sl + i];       // 8 x ds_read_b128 each
float ma = 0.0, Sa = 0.0, Sb = 0.0;
for (i < 32) { float qc = qv[i>>2][i&3];
               float t = qc * ak[i];  Sa += t;  ma = max(ma, abs(t));  Sb = fma(qc, bk[i], Sb); }
ma = max(ma, shflXor(ma,1)); ma = max(ma, shflXor(ma,2));             // shared scale across the 4 lanes
sqa[h] = ma / 127.0;  inva = sqa[h] > 0.0 ? 1.0/sqa[h] : 0.0;
qa_a[h][8] packed from round(qc*ak[i]*inva), clamp [-127,127];
Bet[h] = fma(float(kvn_koff(KQ)), Sa, Sb);                            // exact: KOFF*sum(q*Ak) + sum(q*Bk)
```

Registers (steady state, per thread): `qa_a[2][8]` 16 + `qa_p[8]` 8 + `sqa[2]`/`sqp`/`Bet[2]` 5 + `acc[8] vec4` 32 +
`sc[16]` 16 + `Ck`/scale scalars + addressing ≈ **95–115**. Plan the gate accordingly (§6) and keep the fallback honest:
if VGPR > 80 the LDS win is banked but residency stays 2.

Free wins, apply them: load `q16[]` only when `FP16 != 0u && DOT4 == 0u` (16 VGPR back under DOT4); `rq[4] vec4`
(16 VGPR) becomes `rq8[4] uint + srq` (5 VGPR, §2.5).

### 2.3 Staging loop (the only structural rewrite)

Per (kv, key, l8) task — the existing `kpos < khi` body is kept verbatim as the `else` branch:

```glsl
bool poolq = (kpos >= 128u && kpos < sealed && kvn_fmt(kv_fmt_b(kv)));
if (DOT4 != 0u && kv == 0u && poolq) {
    // Full/KVarN: codes only, no dequant, no re-quantize (RT2 M4)
    float cs = f16_at(tl + 2048ul*kv_nbits(KQ) + 768ul + crow*2ul);       // Ck[t]
    la, lb, ba, bb = AKS/BKS of dims 8*l8..+8   (the axes loads are now only used by the preamble; keep them)
    uint xw; uvec4 w = kvn_codes8(KQ, tl, crow, l8, xw);  uint q[8]; kvn_codes_q(KQ, l8, w, xw, q);
    uint ko = kvn_koff(KQ);
    Ki8[key][l8>>2][2*(l8&3)    ] = pack4(int(q[0])-int(ko), int(q[1])-int(ko), int(q[2])-int(ko), int(q[3])-int(ko));
    Ki8[key][l8>>2][2*(l8&3) + 1] = pack4(<q[4..7] - ko>);
    if (l8 == 0u) Ck[key] = cs;
} else {
    float v[8] = <existing loader family: pool k/v via kvn_unpack8, tail_row8, SRC32, kv_row8>;
    if (DOT4 != 0u && kv == 0u) {
        // SWA staging: per-(key,slice) i8, scale shared over the 32 dims of the slice
        float m8 = 0.0; for (j < 8) m8 = max(m8, abs(v[j]));
        m8 = max(m8, shflXor(m8,1)); m8 = max(m8, shflXor(m8,2));          // the 4 threads of one (key,slice)
        float s8 = m8 / 127.0, inv8 = s8 > 0.0 ? 1.0/s8 : 0.0;            // all-zero group: s8=0, codes 0
        int q8[8]; for (j < 8) q8[j] = clamp(int(round(v[j]*inv8)), -127, 127);
        Ki8[key][l8>>2][2*(l8&3)] = pack4(q8[0..3]); Ki8[key][l8>>2][2*(l8&3)+1] = pack4(q8[4..7]);
        if ((l8 & 3u) == 0u) Ks8[key][l8>>2] = s8;
    } else {
        // shipped stores, with the DOT4 write guards (RT2 m1)
        if (FP16 == 0u) { if (kv == 0u) { if (DOT4 == 0u) { Ks… } } else { Vs…  } }
        if (FP16 != 0u) { if (kv == 0u) { if (DOT4 == 0u) { Ks16… } } else { Vs16… } }
    }
}
```

Notes the implementation must not lose: `poolq` is hoisted and reused for the `cs`/axes load (it *is* today's
condition); `kvn_codes8` must be called with `KQ` (not `kv_fmt_b(kv)`, same value for `kv==0`); the Ck owner is the
`l8==0` thread; the V plane keeps the shipped dequant + PV staging; the tail/batch branches also feed the SWA quantizer
(source-agnostic — `SRC32` needs nothing new, RT2 §3.4).

### 2.4 Score loop (phase 1 of the FA2 block softmax), per key per lane

```glsl
float d;
if (DOT4 != 0u) {
    int ia = 0;
    [[unroll]] for (e < 8) ia += dotPacked4x8EXT(int(qa[e]), int(Ki8[key][sl][e]));   // 8 dot4 + 7 iadd
    // per-key class select (subgroup-uniform: every lane of a query sees the same kpos)
    bool pk = kvn_fmt(KQ) && kpos >= 128u && kpos < sealed;
    uint h = (kpos >> 7u) == (kb >> 7u) ? 0u : 1u;
    float a = pk ? Ck[key] * sqa[h]  : Ks8[key][sl] * sqp;
    float b = pk ? Ck[key] * Bet[h]  : 0.0;
    d = fma(a, float(ia), b);                       // 1 cvt + 2 mul/fma + 2 sel
} else { <shipped f32 / f16 dots> }
d += subgroupShuffleXor(d, 1u); d += subgroupShuffleXor(d, 2u);      // unchanged
```

Algebra (exact, per channel, KVarN): `q_c·Ck·(Ak_c·u + Bk_c) = Ck·(s_qa·qa_c·(u−KOFF) + KOFF·q_c Ak_c + q_c Bk_c)`
summed over the lane's 32 channels ⇒ `Ck·(s_qa·i32 + Bet[h])`; `s_qa` is shared across the 4 lanes, `Bet[h]` is
lane-local, so the existing XOR sum stays valid. The i32 accumulator cannot overflow (≤ 32 × 127² per slice).

Phase 2 (rescale/exp/PV) and the output store are **untouched**.

### 2.5 Quantized relative bias (`relb` + `rq` → i8, 4 dot4)

Table (precomputed per layer, §3): `relbq = [codes d*16 .. d*16+16) | scales at base + (extent+1)*16 + d*4)`, `d ≤ extent`.
Per (row,h) query, once per segment: `mr = max|rq|` over the 16 values, `srq = mr/127.0`, `invr = 1/srq`,
`rq8[4]` = `pack4(round(rq[j]*invr))` (4 VGPR). `rq` is dead afterwards.

Per (query,key) in the existing `if (live)` Tb block:

```glsl
uint dist = min(pos - kpos, p.extent);
float acc0 = 0.0;
if (dist < p.extent) {                                  // RT2 m3: `extent` never reads a table row
    uint64_t q0 = p.relb + uint64_t(dist) * 16ul;                                   // 16-B aligned
    float srel = F32(p.relb + (uint64_t(p.extent) + 1ul) * 16ul + uint64_t(dist) * 4ul).v[0];
    uvec4 r8 = U4(q0).v[0];
    int bi = dotPacked4x8EXT(int(rq8[0]), int(r8.x)) + dotPacked4x8EXT(int(rq8[1]), int(r8.y))
           + dotPacked4x8EXT(int(rq8[2]), int(r8.z)) + dotPacked4x8EXT(int(rq8[3]), int(r8.w));
    acc0 = (srq * srel) * float(bi);                     // 1 cvt + 2 mul (or 1 mul + fma)
}
bias = acc0 - snk;                                       // dist >= extent -> -snk (RT2 m3); kpos > pos -> 0.0
Tb[qi][key] = bias;
```

One quantized table per **layer**, so the 3 heads of a row (3 queries) and all 21 rows share the same `relb8`/`srel`
bytes; the dot is per head because `rq` is. Cost per (query,key): 4 dot4 + 3 iadd + 1 cvt + 2 mul + 2 loads vs 16 fma +
4 `vec4` loads today. `Tb[63][17]` stays (4284 B) — the score loop is unchanged.

---

## 3. New kernel `relbq.comp` (+ engine wiring)

`shaders/relbq.comp`: `local_size_x = 256`, push 24 B (`uint64_t relb, dst; uint extent, pad;`),
one thread per distance `d ∈ [0, extent]`, grid `((extent+1).div_ceil(256), 1, 1)`:

```
d <  extent: m = max|relb[d*16 .. +16]|; s = m/127.0; inv = s > 0.0 ? 1/s : 0.0;
             U4(dst + 16ul*d).v[0] = uvec4(pack4(round(x0*inv)..x3), … 4 dwords);
             F32(dst + (extent+1)*16ul + 4ul*d).v[0] = s;
d == extent: 16 zero bytes, scale 0.0 (never read by the shader; a poisoned arena must not leak NaNs).
```

`engine.rs`:
- `Bufs.relbq: Slice` sized `if attn_pf_dot4() != 0 { (hp.extent + 1) * 20 } else { 16 }` (20,500 B at extent 1024;
  codes at `+16d`, scales at `+(extent+1)*16 + 4d`; both regions aligned by construction). Follow `tab`'s precedent
  (`engine.rs:1894`, sized by `attn_pf_off()`).
- In the `if pf {` arm, **before** the `attn_pf` dispatch (no explicit barrier needed: `Rec::dispatch` → `sync`
  already emits the full post-dispatch barrier, `gpu.rs:896/859`):
  `if pf_dot4 { relbq dispatch on (extent+1).div_ceil(256) }` with the layer's
  `lw.get("attn_rel_bias.weight").addr`. One dispatch per layer per prefill tick (48/tick at 61 layers) — the
  `AUX_PROF` table must show it. (`pf_dot4`, not `attn_pf_dot4()`, so spec=2 verify neither dispatches nor reads relbq.)
- Push word 8 of `attn_pf` becomes `if pf_dot4 { b.relbq.addr } else { lw.get("attn_rel_bias.weight").addr }`.
- `fill_all` (`engine.rs:7866`) adds `bb.relbq`.
- No other dispatch, buffer or spec change; `reltab` still runs only for `!pf`; `qkvr` still owns `b.r`.

---

## 4. `engine/src/selftest.rs`

1. **Signature**: `fn pf_case(g, arena, f, pool_s, tail_s, bkv_s, src32: bool, dot4: bool, w32: bool) -> Result<usize>`
   and the 7-word spec at the single site (`selftest.rs:5394`):
   `let spec = [f.kf, f.vf, f.kbf, f.vbf, crate::engine::attn_pf_f16(), src32 as u32, dot4 as u32];`
   `let p = if dot4 && w32 && g.supports_w32() { g.pipe_w32("attn_pf", &spec)? } else { g.pipe("attn_pf", &spec)? };`
   DOT4 is a **parameter**, never the env (the env arm must be testable in both states).
2. **Seal extraction**: pull the KVarN seal + reference rebuild out of `attn_case` (`selftest.rs:3433-3460`) into
   `fn seal_fix(g, arena, f, pool_s, tail_s) -> Result<()>` and call it from **both** `attn_case` and `pf_case`
   (idempotent: the seal is a deterministic function of the tail). Reason: today `pf_case` inherits the pool a previous
   `attn_case` sealed — a DOT4 run ordered differently would compare against an **all-zero pool** and pass/fail for the
   wrong reason. Add `assert!(f.pool.len() == 0 || f.kf < 12 || pb[..].iter().any(|&b| b != 0), "unsealed pool")`.
3. **Fixtures**: `relb` sized `(extent+1)*64` with **nonzero** deterministic values (today 256 B while the shader reads
   up to `extent*64` = 1024 B — an OOB read that only survives because `rq` is zero); `rr` (the `b.r` table, today
   `vec![0f32; n*384]`) filled nonzero; `sink` nonzero. Run `relbq` through the GPU and compare it byte-wise with a CPU
   mirror before feeding `attn_pf` (tests the fill kernel too). **Not optional — same commit**: the legacy f32 CPU
   mirror omits the bias term (see item 5, "legacy mirror parity") — turning the three inputs
   nonzero without fixing that mirror breaks every legacy arm and makes the §4.6 vacuity gate unsound.
4. **Arms**: `for dot4 in [false, true] for src32 in [false, true] for w32 in [if dot4 { [false, true] } else { [false] }]`
   on the existing `(1,1)…(2,6)` pairs, plus the KVarN loop over `[12, 14, 15, 16, 18, **13, 17**]` (RT2 M1: N=3 and N=7
   are the only windowed `kvn_codes8` N values never run) and one mixed pair `(14, 1)` (KVarN K, q8_0 V) for the
   `poolq`-mixed-with-SWA + non-KVarN-V path.
5. **Integer mirror** (new, in `pf_case` under `dot4`): read the pool bytes (`pool_s.read::<u8>`), port `kvn_codes8` /
   `kvn_codes_q` + `kvn_row`'s axes (they already exist: `selftest.rs:3209` `kvarn_row`), and model *exactly*:
   `KOFF = 1<<(N-1)`; query quantizer (`ma = max|q·Ak|`, `sqa = ma/127`, `inv = 1/sqa`,
   `qa = clamp(round(q·Ak·inv))`, Rust `f32::round_ties_even`); `Sa`,`Sb`; `Ck`; the SWA quantizer from `f.kref`
   (`s8 = m/127`, `inv = 1/s8`, `clamp(round(v*inv))`); the bias (`round`, `srq*srel`); and the lane grouping
   `d = (d0+d1)+(d2+d3)` of the XOR sum. Gate `m`/`l` at 1e-3 rel, `acc` at 3e-3 rel (the shipped tolerance) — a
   *modeled* mirror, not an f32 re-derivation (an f32 mirror cannot represent the i8 error).

   **Legacy mirror parity (ships with §4.3).** The `dot4 == false` arm's CPU mirror must model the *shipped* score,
   which is `d*0.1 + Tb[qi][key]` (`attn_pf.comp:257`), not `d*0.1` alone. `pf_case`'s mirror (`selftest.rs:5423-5445`)
   today computes only the dot, and that is sound only because `rr`, `relb` and `sink` are all zero. With §4.3's
   nonzero fixtures, add, per (r, gidx, hj, key):
   `bias = dot(rr[r*384 + (g*3+hj)*16 .. +16], relb[min(pos - key, extent)*16 .. +16]) - sink[r*24 + g*3 + hj]`,
   `pos = f.base + r`; `dist = min(pos - key, extent) >= extent` → `bias = -sink[…]` (the shader guards `dist < extent`
   and never reads the `dist == extent` row). Use `bias` in both the max pass and the `exp(d*0.1 + bias - m)` weight
   pass, and the same expression in the i8 mirror (with the quantized `srq*srel` bias of §2.5). Without this the
   "f32 mirror passes under legacy" half of the §4.6 gate is testing a score that no arm computes.
6. **Vacuity guards** — the assertion that proves the 7th word reached the shader, without introspection:
   - `assert_eq!(spec.len(), 7)` at the site (`pipe` maps index → id, so a 6-word array silently keeps `DOT4=0`);
   - the **i8 mirror must match** and the **f32 mirror must not**: on every nonzero fixture, require
     `i8_bad == 0` **and** `f32_bad > 0` (a score set computed from dequantized f32 K instead of the i8 codes has to
     differ). If the shader ran the legacy arm, the i8 mirror fails and the f32 mirror passes — the two gates are
     complementary, which is the non-vacuity proof RT2 M1 asked for. Caveat after §4.3: with nonzero bias inputs the
     f32 mirror also differs through the *quantized* bias, so `f32_bad > 0` alone no longer isolates the QK i8 term —
     the **i8 mirror matching** is the discriminating check (it models both quantizers), and the `dot4=true/false`
     `part`-byte difference below stays the primary spec-word proof;
   - the `dot4` arm must also differ from the `dot4=false` arm's `part` bytes on ≥ 1 case (a bit-identical pair means the
     spec word did not take effect), and the KVarN arms must show a nonzero integer-dot contribution.
7. Keep every existing `pf_case(…, false)` call updated; legacy runs must stay bit-identical.

---

## 5. Static verification (no GPU, before any measurement)

```
glslc -O --target-env=vulkan1.3 -Ishaders  shaders/attn_pf.comp  shaders/relbq.comp
spirv-val --target-env vulkan1.3 --scalar-block-layout <both .spv>
spirv-dis attn_pf.spv | grep -c OpSDot           # ~132 at DOT4=1: 16 (unrolled keys) x 8 in the QK loop + 4 in the bias
spirv-dis attn_pf.spv | grep -Ei 'ShuffleXor'    # 2 (QK) + 2 (segment preamble) + 2 (tile preamble) + 2 (staging) + relb
cargo build --release -p cherry-inkling2-vulkan   # 0 warnings
cargo test  --release -p bespoke-cherry-inkling2  # lib tests green
```

Expected `attn_pf` specializations: 4 `(FP16, DOT4)` combinations; with `DOT4=1` the SPIR-V must contain **no**
`OpFma`/`f16` QK dot (i8 path) and the `Ks`/`Ks16` stores must be absent for the K plane.

---

## 6. Owner gates (GPU) — in this order, all must pass before any default flip

1. `selftest --filter kv` on card: **0 mismatches** for every arm of §4.4, both wave twins. (`pf_case` is called from
   `kv_check`, reached by `--filter kv`; add a `--filter pf_dot4` alias that runs only `kv_check`'s attention sub-block
   if the full filter is too slow.)
2. **Non-vacuity**: `CHERRY_ATTN_PF_DOT4=0/1` produce different `part` bytes on the same fixture (a toggled run that is
   bit-identical means the spec word is not reaching the shader); the log must show a nonzero `relb`-driven bias and a
   nonzero `i32` dot on the KVarN arms.
3. `RADV_DEBUG=shaders,shaderstats` per specialization: `ScratchSize 0`, `LDS ≤ 22,000 B` (expect 15,372 / 19,988),
   `VGPR ≤ 128` hard, `MaxWaves` reported; record whether 3 WG/CU is actually reached (wave32: 24 waves = 3 × 256).
   If VGPR > 80, say "2 WG/CU" in the log — do not claim the LDS bracket converts.
4. `spec-check --widths 0,1,3,7`: 0/64 mismatching positions (neither the QK i8 quantizer nor the bias quantization
   may move a greedy stream).
5. **KL** vs the pre-change binary on the 4 prefill cases + `top-1`/NLL: report the numbers; accept only inside the
   harness's run-to-run noise band. Two non-bit-exact terms: the **quantized relative bias** (§2.5) and the **QK i8
   quantization** itself — the query is re-quantized to signed 8-bit (`s_qa = ma/127`) and every non-KVarN/SWA/tail/f32
   key row is re-quantized to i8 before the dot; only the integer accumulation is exact given the codes. So a KL move
   is not automatically a bias-coarseness signal: isolate them with `CHERRY_ATTN_PF_DOT4=1` plus a bias-f32 sub-variant
   (§7 fallback), and treat the bias quantizer as too coarse only if the f32-bias arm is flat.
6. **Paired fresh-process ABBA** (`A=0,B=1` in one binary, `AUX_NO_REPLAY=1` both arms, 3 reps): `bench-ram 32768`
   (decode must not regress) **and** the prefill probe (`probe --prompt 32000 --steps … --modes dense`, read
   "prefilled 32000 tokens in … s"), plus `bench-ram 131072` for the deep full-attention case.
   Keep the toggle at `0` unless prefill improves ≥ +2 % with the decode/`bench-ram` set flat.
7. `AUX_PROF=1`: confirm the `relbq` dispatch appears once per layer per prefill tick and its time is < 0.5 % of the tick.

---

## 7. Rollback / risk register

- **Precision risk (bias + QK i8)**: 8-bit `relb` × 8-bit `rq` costs ~1.6 % per term and the 16-term sum can cancel, so
  the KL gate is mandatory and the mirror models the quantization exactly (it is not an accuracy claim). The QK path is
  **also lossy, not just deterministic**: the query is re-quantized to signed 8-bit and every non-KVarN/SWA/tail/f32 key
  row is re-quantized to i8 before `dotPacked4x8EXT` (KVarN pool codes are already ≤8-bit, so there the added error is
  the query quantizer only). Expect a nonzero KL contribution from the QK term alone; do not attribute the whole move to
  the bias. Fallback if KL moves: keep the bias f32 under `DOT4=1`
  (one compile-time branch, the 16-fma path only — the QK dot4 gain is unaffected), then
  re-introduce quantization with a residual term only if a measured win justifies it. If the f32-bias arm still moves,
  the QK quantizer is the cause and the fallback is a wider query scale (e.g. 10-bit or per-slice `s_qa` is already
  per-slice — measure before widening anything).
- **Registers**: the `qa_a[2]` halves are the only new pressure. If VGPR blocks 3 WG/CU, drop `qa_a[1]` by asserting
  `base % KB == 0 || sealed`-style block purity — *not* applied in the first cut (it needs a host-side guarantee).
- **Trap the plan must not repeat**: a 6-word spec, a second shader name for the w32 twin, or an unsealed pool
  fixture each make the whole feature look green while running the old kernel. §1 and §4.2/§4.6 are the defences.
- Rollback = `CHERRY_ATTN_PF_DOT4=0`; no code removal is needed because the shipped path is the `DOT4=0` specialization
  and every declaration/write guard is paired.

## 8. Closing artifacts (after the gates)

`engine/LOG.md` L-0xx entry (toggles, replay bit 15, LDS/VGPR measurements, ABBA numbers, verdict) and
`bespoke-infer/kernel-kb/records/2026-12-01_roi17-qk-attn-pf-dot4_attempt01.md` (record header per `kernel-kb/README.md`,
plus `index.md` line). Apply rule 4: the toggle stays `0` until the owner's ABBA + KL pass.
