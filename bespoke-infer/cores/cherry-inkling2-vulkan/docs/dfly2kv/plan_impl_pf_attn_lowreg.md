# Wave B — attn_pf LOWREG (bit 23): implementation plan

**Target files**
- `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/attn_pf.comp` (309 lines)
- `bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/engine.rs` (dispatch L4395-4450, arms_for L5375-5444, selftest L5513-5635)
- `bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/selftest.rs` (`pf_case`, L5513-5635)
- `bespoke-infer/kernel-kb/` (new record + appended deadend)

**Source merge:** `spec_pf_attn_vgpr.md` §§0-10, with all blockers/majors from `rt1` (B1, B2, M1-M4) and `rt2` (H1-H3, replay resolution §4, test vacuity §5, KB §6) resolved per the checklist in rt2 §8. No repo code changed by this plan; it is the execution spec.

**Defaults:** `CHERRY_ATTN_PF_LOWREG` defaults **0** (HEAD path) until the §7 A/B passes; opt-in only.

---

## 0. Corrected hardware facts (rt2 H1-H3) — use these, not spec §3

- LDS is allocated in **1 KiB blocks** (RDNA2 ISA §3.6.6: 256 Dwords, 1024-B alignment), not 4 KiB. shaderstats **floors** reported LDS to 1 KiB. Acceptance: `reported + 1023 >= analytic_true`; occupancy uses `ceil(true/1024)*1024`, never the floored reported value.
- RDNA2 has **64 LDS banks × 4 B** (ISA §2.3.1), not 32. Recomputed RQ stride: stride 5 vec4 (20 dwords) → period 16 in `qi` → **16 distinct banks on the leading vec4** (no conflict on the read broadcast; the 2-way claim in spec §4 T1 was a gfx803 artifact). Keep stride 5; drop the mod-32 numbers.
- Occupancy: 65,536 B is the **Vulkan per-workgroup cap** (`maxComputeSharedMemorySize`), and the 16-wave32 figure is RADV/ACO's occupancy target, not an architectural maximum (physical CU file is 512 KiB). Present the 2-WG ceiling as *measured RADV behaviour on this toolchain*, not a hardware law. The 152-VGPR → 1-WG claim for KVarN 2-bit must be labelled `[MEASURED occupancy pending]` until a shaderstats/wave-count check at 152 VGPR + 34 KiB is run; the clamp (§3.4) stays as a conservative safety decision regardless.
- Add `bespoke-infer/kernel-kb/hardware/gfx1030/occupancy.md` (schema per KB README "Hardware file header") with ISA/ROCm/vulkaninfo sources; the spec must not be the sole source of hardware facts.

**Corrected analytic LDS (add `seg_end` +4 B and the dead 16-B placeholder to spec §1):**

| arm (f16 kvarn6) | true (spec) | +seg_end 4 | +placeholder 16 | allocated ceil/1KiB | 2× |
|---|---|---|---|---|---|
| HEAD | 16,604 | 16,608 | 16,624 | 17,408 | 34,816 ✅ |
| LOWREG=1 | 20,640 | 20,644 | 20,660 | 21,504 | 43,008 ✅ |
| LOWREG=2 | 24,892 (§1) / 24,924 (§0) → pick 24,892 convention | 24,896 | 24,912 | 25,600 | 51,200 ✅ |
| LOWREG=2 f32 block | 31,036 | 31,040 | 31,056 | 31,744 | 63,488 ✅ (2,048 margin) |
| LOWREG=1 f32 KVarN | 29,824 | 29,828 | 29,844 | 30,720 | 61,440 ✅ |
| LOWREG=2 f32 KVarN | 34,108 | 34,112 | 34,128 | 34,816 | 69,632 ❌ → clamp |

Reconcile the 24,892 vs 24,924 discrepancy (spec §0 vs §1) by adopting the §1 convention everywhere and documenting the 32-B difference.

---

## 1. Design (unchanged shape, corrected rationale)

- **T1:** per-query relb vector `rq[4]` (16 VGPRs) → LDS `LRL[0..320)` (64 queries × 4 vec4, 80-B stride). Written once per segment by `sl == 0` lane; read as broadcast. Removes 16 persistent VGPRs (measured −8 to −16 pre-sched).
- **T2:** block's relb rows → LDS `LRL[320..520)` (40 rows × 5 vec4 = 3,200 B), indexed by `dist − dlo`. Staged by 160 threads (`t < 160u`) as one vec4 load each (`rr = t>>2`, `e = t&3`). Window math: `dhi = min(pos_last − kb, extent−1)`, `dlo = min(max(0, pos_first − (kb+KB−1)), dhi)`, rows ≤ 36 (table sized 40). Relb global bytes: 33.83 GB → 1.21 GB (28.7×).
- **T3 two arms behind one spec word (constant_id 6):**
  - `LOWREG=1` (inline bias): drop `Tb`; compute `bias = acc0 − snk` in the score line, 4× replicated. +192 FMA/lane-block, static +13%. Used for f32 + KVarN (variant 2 would breach 32 KiB).
  - `LOWREG=2` (Tb kept, LDS operands): keep separate bias phase reading `LRL[qi*5+i]` and `LRL[320+(dist−dlo)*5+i]`. +0 arithmetic, 16 DS_READ.128 replace 16 LDG.128. Static +2.8%. Used for every FP16 build and f32 + block formats.

Bit-exact by construction: identical FMA order and operand values (§4 of spec, arithmetic identity).

---

## 2. Shader edits — `attn_pf.comp`

### 2.1 Declarations (L31 region, after SRC32 at L31)

Add constant id 6 and the shared array, plus `Tb` resize:

```glsl
layout(constant_id = 6) const uint LOWREG = 0u;   // 0 = HEAD, 1 = inline bias (Tb dropped), 2 = Tb kept, LDS operands
...
shared vec4 LRL[LOWREG != 0u ? 520u : 1u];        // [0,320)=RQV (64q×4vec4, 80B stride); [320,520)=RB (40 rows×5vec4)
shared float Tb[LOWREG != 1u ? 3u * RT : 1u][LOWREG != 1u ? KB + 1u : 1u];
```

`LOWREG=0` reproduces HEAD up to +16 B true LDS (the 1×1 `LRL` placeholder); reported LDS and instruction counts are identical (verified by ISA diff, §7.3).

### 2.2 rq store (replaces L118-119)

```glsl
vec4 rq[LOWREG == 0u ? 4u : 1u];
if (LOWREG == 0u) {
    for (uint e = 0u; e < 4u; ++e) rq[e] = live ? V4(p.r + uint64_t(r) * 384u * 4u).v[(g * 3u + hj) * 4u + e] : vec4(0.0);
} else if (sl == 0u && live) {
    for (uint e = 0u; e < 4u; ++e) LRL[qi * 5u + e] = V4(p.r + uint64_t(r) * 384u * 4u).v[(g * 3u + hj) * 4u + e];
}
```

Dead `rq[1]` in variants is harmless (m5); acceptable.

### 2.3 Barrier fix for variant 2 (rt1 B1/B2 — mandatory)

**The spec's original "no new barrier" claim is wrong for variant 2.** Variant 2 reads `LRL[320..]` in the bias phase (L216-237), which runs **before** the existing `barrier()` at L238, while staging happens at the top of the `kb` iteration after L127. Without a separating barrier, readers with `t >= 160u` (which skip staging) observe stale/uninitialized LDS — UB.

**Fix:** insert one `barrier();` immediately after the RB staging block, before the K/V staging loop. This is the only barrier change. Update risk item 3 to: "one extra barrier in LOWREG≠0, immediately after RB staging and before K/V staging; never add a barrier inside the `t < 160u` block."

Variant 1 (inline bias) reads `LRL[320..]` only in phase 1 (after L238), so it needs no extra barrier — but keep the single barrier for uniformity and simplicity; cost is one barrier per `kb` iteration, already present at L127/L238 epoch boundaries. Actually: the extra barrier is needed only when `LOWREG != 0` **and** variant-2 reads occur before L238. Keep it unconditional inside `if (LOWREG != 0u)` staging to be safe and simple; measure barrier cost in §7.

### 2.4 Per-block dlo/dhi + row staging (after L127 `barrier()`, before K/V staging)

```glsl
// declared with kb_lo/kb_hi, before the loop:
uint dlo = 0u, dhi = 0u;
...
for (uint kb = kb_lo; kb < kb_hi; kb += KB) {
    barrier();
    if (LOWREG != 0u) {
        uint klast = kb + KB - 1u;
        uint first = pos_first > klast ? pos_first - klast : 0u;   // unsigned guards, keep conditionals (m2)
        uint last  = pos_last  > kb    ? pos_last  - kb    : 0u;
        dhi = (p.extent > 0u) ? min(last, p.extent - 1u) : 0u;
        dlo = min(first, dhi);
        if (t < 160u) {                            // 40 rows x 4 vec4; NO barrier/subgroup op inside
            uint rr = t >> 2u, e = t & 3u;
            LRL[320u + rr * 5u + e] =
                (p.extent > 0u && first <= dhi && rr <= dhi - dlo)
                    ? V4(p.relb + uint64_t(dlo + rr) * 64u).v[e] : vec4(0.0);
        }
        barrier();                                  // B1 fix: separate staging writes from bias-phase reads
    }
    // ... K/V staging loop unchanged ...
```

`first`/`last` conditionals must stay (unsigned underflow otherwise). `t < 160u` block must contain no barrier or subgroup op (wave64 threads 128..191 straddle it).

### 2.5 Bias phase (L216-237) — variant 2 uses LDS operands, variant 1 compiles it out

Wrap in `if (LOWREG != 1u && live)` (variant 1 skips Tb entirely). Inside, for variant 2 read operands from LDS with the span guard:

```glsl
if (LOWREG != 1u && live) {
    for (uint e = 0u; e < KB / 4u; ++e) {
        uint key = sl * (KB / 4u) + e, kpos = kb + key;
        float bias = 0.0;
        if (kpos <= pos) {                          // guard required (rt1 M2)
            uint dist = min(pos - kpos, p.extent);
            float acc0 = 0.0;
            if (dist < p.extent) {
                if (LOWREG == 0u) {
                    for (uint i = 0u; i < 4u; ++i) {
                        vec4 bb = V4(p.relb + uint64_t(dist) * 64u).v[i];
                        acc0 += rq[i].x*bb.x; acc0 += rq[i].y*bb.y; acc0 += rq[i].z*bb.z; acc0 += rq[i].w*bb.w;
                    }
                } else if (dist - dlo < 40u) {
                    uint di = 320u + (dist - dlo) * 5u;
                    for (uint i = 0u; i < 4u; ++i) {
                        vec4 a = LRL[qi * 5u + i], b = LRL[di + i];
                        acc0 += a.x*b.x; acc0 += a.y*b.y; acc0 += a.z*b.z; acc0 += a.w*b.w;
                    }
                } else {
                    // span guard: 4-lane-replicated global fallback, never taken under the contract
                    for (uint i = 0u; i < 4u; ++i) {
                        vec4 a = LRL[qi * 5u + i], b = V4(p.relb + uint64_t(dist) * 64u).v[i];
                        acc0 += a.x*b.x; acc0 += a.y*b.y; acc0 += a.z*b.z; acc0 += a.w*b.w;
                    }
                }
            }
            bias = acc0 - snk;
        }
        Tb[qi][key] = bias;
    }
}
```

`rq[i]` (variant 0) stays a VGPR array; variants read `LRL[qi*5+i]`.

### 2.6 Score line (L257) — variant 1 inline bias

Inside the existing `if (live && kpos >= lo && kpos <= pos)` branch (rt1 M2 — must not paste at top of key loop):

```glsl
float s;
if (LOWREG != 1u) {
    s = d * p.scale + Tb[qi][key];
} else {
    float acc0 = 0.0;
    uint dist = min(pos - kpos, p.extent);   // only reached when kpos <= pos
    if (dist < p.extent) {
        if (dist - dlo < 40u) {
            uint di = 320u + (dist - dlo) * 5u;
            for (uint i = 0u; i < 4u; ++i) {
                vec4 a = LRL[qi * 5u + i], b = LRL[di + i];
                acc0 += a.x*b.x; acc0 += a.y*b.y; acc0 += a.z*b.z; acc0 += a.w*b.w;
            }
        } else {
            for (uint i = 0u; i < 4u; ++i) {
                vec4 a = LRL[qi * 5u + i], b = V4(p.relb + uint64_t(dist) * 64u).v[i];
                acc0 += a.x*b.x; acc0 += a.y*b.y; acc0 += a.z*b.z; acc0 += a.w*b.w;
            }
        }
    }
    s = d * p.scale + (acc0 - snk);
}
sc[key] = s;
```

Else branch keeps `sc[key] = -1e30`.

### 2.7 Invariants (do not touch)

- Grid `(n.div_ceil(21), 8, gz)`, push 160 B, `ksplit`, empty-chunk writes, `sidx` staging, `[[unroll]]` on both key loops (removing it turns `sc[KB]` into a stack array / scratch).
- `Tb` stride stays 5 vec4 (80 B); do not "tidy" to 4 vec4 (bank conflict).
- `pos_last − pos_first ≤ RT−1` invariant: add a comment + `debugAssert`-equivalent note; if violated, the span guard turns a wrong answer into a slowdown, never wrong logits.

---

## 3. Engine wiring — `engine.rs`

### 3.1 Env flag (beside `attn_pf_f16`, ~L792)

```rust
pub fn attn_pf_lowreg() -> u32 {
    static V: std::sync::LazyLock<u32> = std::sync::LazyLock::new(|| {
        match std::env::var("CHERRY_ATTN_PF_LOWREG") {
            Ok(v) => match v.trim().parse::<u32>() {
                Ok(x @ (0 | 1 | 2)) => x,
                _ => panic!("CHERRY_ATTN_PF_LOWREG must be 0, 1 or 2 (got {v})"),
            },
            Err(_) => 0,   // default 0 until GPU-gated
        }
    });
    *V
}
const ARM_ATTN_PF_LOWREG: u32 = 1 << 23;
```

Strict 0/1/2, default 0. Bit 23 is free (highest allocated today is 18; bit 15 also free).

### 3.2 One predicate for the arm bit and the dispatch (file invariant, L365-370)

```rust
/// attn_pf's LOWREG request for this visit; shared by arms_for and the dispatch so a CB can never be
/// recorded under one predicate and replayed under the other.
fn pf_lowreg(k: &K) -> u32 {
    if pf_visit(k) && k.spec != 2 { attn_pf_lowreg() } else { 0 }   // spec == 2 verify: HEAD pipeline
}
```

Centralize the `spec != 2` guard here and at `src32` (L4059) with a comment + `debug_assert` at both sites that `spec == 2 ⇒ lowreg 0, src32 0` (rt2 §3). Audit site list: `pf_lowreg`, `src32` (L4059), `segment_cb` replay bucket `pf` (L5479, which omits the guard intentionally — verify is still a prefill-shaped visit; document).

### 3.3 `arms_for` (after the `ARM_PF_NO_KVQ` block, L5424-5428)

```rust
if pf_lowreg(k) != 0 { a |= ARM_ATTN_PF_LOWREG; }
```

### 3.4 Dispatch (L4399-4404) — 7-word pspec + clamp + resolved helper

```rust
fn resolve_pf_lowreg(req: u32, f16: u32, sp: &[u32; 4]) -> u32 {
    let mut lr = req;
    // variant 2 + f32 staging + KVarN = 34,112 B allocated LDS; 2 WGs would need 69,632 B
    if lr == 2 && f16 == 0 && (sp[0] >= 12 || sp[1] >= 12) { lr = 1; }
    lr
}
```

```rust
let lr = resolve_pf_lowreg(pf_lowreg(k), attn_pf_f16(), sp);
debug_assert_eq!(lr, resolve_pf_lowreg(pf_lowreg(k), attn_pf_f16(), sp));
let pspec = [sp[0], sp[1], sp[2], sp[3], attn_pf_f16(), src32 as u32, lr];
```

`pipe`/`pipe_w32` selection untouched (wave32 twin chosen on `attn_pf_f16() != 0`; both arms wave32-safe).

### 3.5 Replay semantics (rt2 §4 — resolved: no extra bit needed)

Bit 23 encodes only the **env request** (0 vs nonzero). The resolved `lr` is a pure function of process-static inputs `(request, attn_pf_f16(), sp(v.kind))`. `sp` differs between Full and SWA visits, and one CB records all visits (`record_into` L5713/5734/5749/5757), so a single per-CB arms word could not encode the per-visit resolved `lr` anyway. RADV caches CBs in-process only; no cross-process replay. CB replay safety comes from `arms` + `spec` + `pfz` in the key, not from the bit selecting a pipeline.

Rewrite spec §6.2/§6.6 accordingly: "bit 23 = env request; resolved lr = f(request, f16, sp); stable in-process." Keep `AUX_NO_REPLAY=1` (§9.0) for in-process sweeps (KB 2026-11-27 decode-CB-cache finding).

Add `debug_assert_eq!(pf_lowreg(&k), 0)` in the `spec == 2` branch.

### 3.6 Selftest `pf_case` (L5562) — 7th word

```rust
let p = g.pipe("attn_pf", &[f.kf, f.vf, f.kbf, f.vbf, crate::engine::attn_pf_f16(), src32 as u32, lr])?;
```

Run fixture three times (`lr = 0, 1, 2`; skip `lr = 2` for f32+KVarN cases), asserting raw `part` words byte-identical across arms (via `to_bits()`, §4).

---

## 4. Selftest fixture — non-vacuous (rt1 M1, rt2 §5)

Current `pf_case` zeros `rr`, `sink`, `relb` and checks only tolerances — the bit-identity gate is vacuous (bias identically 0). Required changes:

1. **Nonzero inputs.** `rr`: `n*384` f32 via `lcg(&mut seed)`; `sink`: `n*24` f32 via `lcg`; `relb`: `(EXT+1)*64` f32 (1,088 B for EXT=16) via `lcg(&mut seed)` scaled ~2.0. Use the ready-made generator at `selftest.rs` L8408 (`attn3_qb_check`). Note `V4` is a **float** buffer (`common.glsl` L17) — `relb` must be f32, not u16.
2. **CPU mirror (L5585-5614)** must compute the bias:
   - `dist = min(np-1-key, EXT)` (EXT=16).
   - `acc0 = Σ_{i=0..3} Σ_{c=x,y,z,w} rq[h*4+i][c] * relb[dist][i*4+c]` in shader i/x,y,z,w order.
   - `s = d*0.1 + (acc0 - snk[r*24 + h])`; use `s` for `m` and `ex`, not `d*0.1`.
3. **Pipe:** 7th spec word `lr` (§3.6). Re-zero `part` before every dispatch (L5535 currently runs once).
4. **Bit identity:** convert with `f32::to_bits()` and `assert_eq!` on `Vec<u32>` for **all** `n*8*392` words (m, l, acc, empty chunks), printing first differing offset. `Vec<f32>::assert_eq!` is not bit identity (`-0.0 == 0.0`, NaN ≠ NaN).
5. **Coverage:** current n=3/EXT=16 yields only `dist ∈ {0,1,2,16}`. Add a case with `n ≥ 8` (or a second fixture) so `dhi-dlo ≥ 8` and the staging window is genuinely exercised.
6. **Mutation control:** in a throwaway build, shift `dlo` by +1 (or drop the `< 40u` guard) and require the new `assert_eq!` to fail. Delete the throwaway build afterward. Without this the gate is plausibly vacuous.
7. **LOWREG=0 parity:** spec §5.1/§9.1 "byte-for-byte HEAD" from equal instruction counts is insufficient (counts don't prove identity; true LDS +16 B). Add an ISA diff (`RADV_DEBUG=shaders`) or SPIR-V/ISA hash comparison against a HEAD build, plus cross-arm output bit-compare.

---

## 5. Defaults / rollout

1. Land with `CHERRY_ATTN_PF_LOWREG` unset (0) → HEAD code path, zero risk.
2. Enable 2 (or 1 where clamped) in selftest and `bespoke-infer/configs/shell-cherry-inkling2.toml` only after §7 passes.
3. After a second paired bench at 32768 tokens with ≥3%, make `2` the code default (keep `=0` as opt-out, matching `CHERRY_ATTN_PF_F16`).
4. Keep the bit forever in the CB replay key even though LOWREG changes no grid/push/dispatch set — the pipeline handle baked into a CB is chosen by the 7-word `pspec`, and future regrids must not leak across a toggle.

---

## 6. kernel-kb bookkeeping (ground rule 0)

- `deadends.md` L91 (2026-12-01, attn_pf DOT4, "Pre-Sched 172 / 240 VGPRs") has **no corresponding record file** in `records/` and no `index.md` row. Do not rewrite L91 (README L19: append, never rewrite). Add `records/2026-12-01_attn-pf-lowreg_attempt01.md` with the full header (task, platform `gfx1030`, stage, state, action, compiled, correct, tolerance, latency, speedup, verifier, verdict) and the §1 measured table; then append an erratum deadend line citing the exact repro (Mesa 26.0.8, `MESA_SHADER_CACHE_DISABLE=1`, `RADV_DEBUG=shaderstats`, 160-B push, 7 specialization words) and the measured 123/127/134 counts.
- Add the decided ms delta and the falsified traffic model row (§7.2 of spec) as a deadend line for whichever of (a)/(b)/(c) is falsified.
- Add `kernel-kb/hardware/gfx1030/occupancy.md` (H1).
- Risk register item 3 updated: "one extra barrier in LOWREG≠0, immediately after RB staging and before K/V staging; never add a barrier inside the `t < 160u` block."

---

## 7. Verification commands (exact)

### 7.1 Shader statistics (primary gate) — per spec shape, both arms

Preconditions: `systemctl --user stop inkling2-bespoke.service` (VRAM), `--device 03:00.0`, `MESA_SHADER_CACHE_DISABLE=1` for every stats run (warm cache silently skips shaderstats), `AUX_NO_REPLAY=1` for any in-process sweep.

Fast loop (no model, seconds):
```sh
glslc -O --target-env=vulkan1.3 -Iengine/shaders -o /tmp/pf.spv engine/shaders/attn_pf.comp
# then create a compute pipeline with 160-B push range, requiredSubgroupSize = 64 (or 32),
# specialization words 0..6; read RADV_DEBUG=shaderstats MESA_SHADER_CACHE_DISABLE=1
```
Reference harness: check in `/tmp/pfspec/pipeline.c` or mark the repro external (spec §9.1's "/tmp/pfspec/pipeline.c" is not in the repo).

Matrix (one row per recipe slot + SWA slot):
```
# production (kvarn_hi, FP16=1, wave32)        # balanced block recipe (FP16=0, wave64)
16 16 7 7 1 0 {0,1,2}                         2 2 7 7 0 1 {0,1,2}
14 14 7 7 1 0 {0,1,2}                         1 1 1 1 0 0 {0,1,2}
12 12 7 7 1 0 {0,1,2}                         5 4 5 4 0 1 {0,1,2}
 7  7 7 7 1 0 {0,1,2}                         2 3 7 7 0 1 {0,1,2}
```

Authoritative variant (shipped binary, after wiring):
```sh
MESA_SHADER_CACHE_DISABLE=1 RADV_DEBUG=shaderstats CHERRY_ATTN_PF_LOWREG=2 \
  $BIN --model /mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf --device 03:00.0 \
  selftest --filter attn_pf 2>&1 | grep -A22 'Compute Shader'
```

**Accept for every row:** Pre-Sched VGPRs ≤ 128 (target 106-118), VGPRs ≤ 128, Spilled VGPRs = 0, Scratch size = 0, `ceil(true/1024)*1024 ≤ 32768` for 1 WG (and 2× ≤ 65,536), LOWREG=0 rows bit-identical to HEAD's numbers (123/128/22,528; 127/128/16,384; 121/128/13,312) by ISA diff, not just instruction counts.

### 7.2 Numeric parity

```sh
$BIN --device 03:00.0 selftest --filter attn_pf
```
run once per arm (`CHERRY_ATTN_PF_LOWREG=0|1|2`), plus the KVarN fixture (`--filter kvarn`) exercising the 29,824 / 34,108 shapes. Cross-arm `assert_eq!` on `to_bits()` over all words.

Verify path untouched (spec != 2):
```sh
CHERRY_ATTN_PF_LOWREG=2 CHERRY_KV="$KV" CHERRY_MMQ=1 CHERRY_ATTN_PF_F16=1 \
  $BIN --model ... --device 03:00.0 --qsa ... --ram-kv \
  spec-check --draft /mnt/dura/models/inkling2/dflash2-Inkling-2-Mini-Q8_0.gguf --draft-max 7 \
  --prompt 300 --gen 128
```
Run with and without the flag; require identical output (0 / 64 mismatches, identical accepted-token counts) — L-020a4b frozen-verify contract.

4096/32768 logit gate: dump logits after a 4096-token prefill with flag 0 and 2; `cmp` must match byte-for-byte (arm is mathematically identity).

### 7.3 Performance gate

Paired A/B, separate processes (not in-process): `bench-ram`/prefill at 4096 and 32768 tokens, 5 reps each, medians. Both arms same `CHERRY_KV` recipe and `CHERRY_ATTN_PF_F16`. Accept default flip at ≥3% prefill wall improvement at 4096 tok with no regression at 32768; keep arm selectable (`=0` opts out) either way. Attribute with spec §7.2: LOWREG=2 vs 1 tells bytes vs instructions; if 0→1 and 0→2 both land in −3…−11 ms (model c), file in kernel-kb as measured neutral, like `CHERRY_DSPARK_F16S` and `CHERRY_MIX32`.

### 7.4 Build commands

```sh
cd bespoke-infer/cores/cherry-inkling2-vulkan
cargo build --release
spirv-val /tmp/pf.spv   # if available
```
`glslc -O` (not `-O0`/`-Os`) per build.rs verbatim. Full selftest:
```sh
$BIN --device 03:00.0 selftest --filter attn_pf
```

---

## 8. Risk register / invariants (corrected)

1. Staging window is the only semantic change; relies on `pos_last − pos_first ≤ RT−1` and `dlo/dhi` covering every `dist`. The `dist − dlo < 40u` guard with global fallback makes a broken assumption a slowdown, never wrong logits.
2. LDS bank behaviour: 80-B row stride → keep stride 5; do not "tidy" to 4-vec4 stride.
3. Barrier count changes by **+1 for variant 2** (rt1 B1). Additional barriers beyond that were the reason KB 16→32 lost.
4. `[[unroll]]` on both key loops stays.
5. Do not touch `ksplit`, `which`, empty-chunk writes, or `sidx` staging.
6. Variant 2 + f32 + KVarN is forbidden (34,112 B allocated LDS); clamp in §3.4 is part of the contract.
7. Occupancy ceiling: 2 WGs is the measured RADV maximum at 256 threads on this toolchain (VGPR × 2 = 65,536 exactly, 16 wave32 slots exactly). Any future lever must come out of remaining LDS (≤32 KiB) and VGPR (≤128) budgets, not a third workgroup. Label the KVarN 2-bit 1-WG claim `[MEASURED occupancy pending]`.
8. Replay: bit 23 = env request only; resolved `lr` = `f(request, f16, sp)`, stable in-process; no cross-process replay exists. Keep `AUX_NO_REPLAY=1` for in-process sweeps.

---

## 9. Recommended implementation order (rt2 §8)

1. B1/B2 barrier correctness decision (done: +1 barrier).
2. M1/M2 test harness relb + guard placement.
3. M3/M4 replay/verify documentation.
4. H1/H2/H3 hardware corrections + occupancy.md.
5. Code wiring (§3) + selftest (§4).
6. KB bookkeeping (§6).
7. Run §7 verification; file decided ms delta + falsified traffic model.
