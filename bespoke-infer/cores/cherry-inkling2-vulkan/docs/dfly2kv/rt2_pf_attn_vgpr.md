# Spec Red-Team Pass 2 — attn_pf LOWREG (bit 23): hardware / RADV, ABI, replay, deadends, test vacuity

**Scope:** `scratch/spec_pf_attn_vgpr.md` (592 lines) audited against `engine/shaders/attn_pf.comp` (309
lines), `engine/shaders/kv.glsl`, `engine/shaders/common.glsl`, `engine/src/engine.rs`, `engine/src/gpu.rs`,
`engine/src/selftest.rs`, `bespoke-infer/kernel-kb/{README.md,deadends.md,index.md,hardware/gfx1030/}`, plus AMD
RDNA2 ISA and ROCm architecture tables. Read-only on the repo; only this scratch file was written.

**Builds on Pass 1, does not repeat it.** Pass 1's B1 (variant-2 RB staging/bias-phase race), B2
(contradictory barrier-discipline text), M1 (zeroed/undersized `relb`), M2 (missing `live && kpos <= pos`
guard), M3 (one-bit replay coarseness) and M4 (`spec != 2` guard duplication) are still **open**. Everything
below is additional, except §4 where Pass 1 M3 is *resolved* with the exact fix requested.

## Verdict

**NO-GO as written.** Pass 1's two blockers alone prevent implementation. Pass 2 adds three facts that
invalidate the spec's hardware rationale, one internal numeric contradiction, and three test/KB defects that
would let a broken arm ship green. **CONDITIONAL-GO** is available once the ordered checklist in §8 is
applied to the spec and the §9 gates pass — the design itself (T1/T2, ≤128 pre-sched VGPR, both arms behind
one specialization word) is sound.

---

## 1. Hardware / RADV / gfx1030 occupancy math — the model in §3 is wrong

The *gate* (`pre-sched ≤ 128`, `LDS true ≤ 32 KiB`, 0 spills) is empirically defensible; the *justification*
in §1/§3/§4 is not. All four errors below must be corrected before the spec is used as a design record.

### H1 (MAJOR) — VGPR/wave-slot numbers are per-SIMD, not per-CU

Spec §3 says "VGPR: 65,536 per CU", "wave slots: 16 wave32 (4 per SIMD32) … 16 wave32 slots is the
architectural maximum", and §1 says ACO "clamps to 512 waves-copies / 4 = 128 VGPRs".

Authoritative facts:
- AMD *RDNA2 ISA* §2.3.1: LDS is **128 kB per WGP** (two CUs), 64 banks × 512 entries × 4 B; §10.3:
  CU mode splits it into two 64 KiB halves, each serving two SIMD32s; WGP mode gives all four SIMD32s one
  128 KiB space.
- ROCm *GPU hardware specifications* (gfx1030, RX 6900 XT): **512 KiB VGPR file per CU**, i.e.
  131,072 32-bit registers, 32,768 per SIMD32 (4 SIMDs/CU). AMD's RDNA occupancy slide (4×wave32 @ 256
  VGPR; 16×wave32 @ 64 VGPR) confirms **16 wave32 slots per SIMD32**, 64 per CU.
- `VkPhysicalDeviceLimits::maxComputeSharedMemorySize == 65,536` on RDNA2 (the operative per-workgroup
  cap); that is where "64 KiB" is true — it is a Vulkan limit, not the physical per-CU amount.

Consequences:
1. "16 wave32 slots is the architectural maximum" is false. It is RADV/ACO's *occupancy target*, not the
   device maximum. Do not present the 2-WG ceiling as an architectural law; present it as measured RADV
   behaviour on this toolchain.
2. The 152-VGPR → 1-WG/CU claim (§1 KVarN 2-bit row) is an **inference from the wrong model**, not a
   reported measurement. Under WGP mode 2×34 KiB and 2×256 threads would fit. The clamp (§6.4) stays as a
   conservative safety decision, but must be labelled `[MEASURED occupancy pending]`, with an explicit
   shaderstats/wave-count check at 152 VGPR + 34 KiB before claiming it is required.
3. `kernel-kb/hardware/gfx1030/` has **no occupancy file**. Add one (schema: README §"Hardware file
   header") with the ISA/ROCm/vulkaninfo sources above; the spec cannot be the sole source of hardware facts.

### H2 (MAJOR) — "shaderstats floors LDS to a 4 KiB multiple" is false; it floors to 1 KiB

Spec §1 L55 and §9.0 L502-503 claim 4 KiB flooring and accept `reported + 4095 ≥ true`. The spec's own
table disproves both: every reported value is `floor(true/1024)*1024` (e.g. 22,716 → 22,528 = 22 KiB,
25,788 → 25,600 = 25 KiB, 31,036 → 30,720 = 30 KiB). AMD RDNA2 ISA §3.6.6: LDS is allocated in contiguous
blocks of **256 Dwords = 1,024 B on 1,024-B alignment**. Correct:

| arm | analytic in spec | + `seg_end` 4 B | allocated (`ceil`/1 KiB) | 2 × allocated |
|---|---|---|---|---|
| HEAD f16 kvarn6 | 16,604 | 16,624 (+16 B `LRL[1]` = 16,640) | 17,408 | 34,816 ✅ |
| LOWREG=1 f16 kvarn6 | 20,640 | 20,644 | 21,504 | 43,008 ✅ |
| LOWREG=2 f16 kvarn6 | 24,892 (§1) / **24,924 (§0)** | 24,896 / 24,928 | 25,600 | 51,200 ✅ |
| LOWREG=2 f32 block | 31,036 | 31,040 | 31,744 | 63,488 ✅ (2,048 B margin) |
| LOWREG=1 f32 KVarN | 29,824 | 29,828 | 30,720 | 61,440 ✅ |
| LOWREG=2 f32 KVarN | 34,108 | 34,112 | 34,816 | 69,632 ❌ → clamp |

- The analytic column omits `seg_end` (4 B, live) and the dead placeholder arrays (16 B when specialised
  out); add the 4 B to every row. Conclusions do not change.
- §0 (24,924) and §1 (24,892) differ by 32 B for the *same* shape. Pick one formula and use it everywhere
  (24,892 + 4 + dead-array treatment is the §1 convention).
- Acceptance must become `reported + 1023 ≥ true` for the *reported* field, and occupancy must use
  `ceil(true/1024)*1024`, never the reported (floored) value. With the corrected numbers the clamp is still
  forced **if** RADV is in CU mode; see H1.

### H3 (MINOR) — bank-conflict analysis uses the gfx803 bank count

Spec §4 T1 uses `bank = (… ) mod 32`, citing a 2-way conflict for stride-5 vec4 and an 8-way conflict for
stride-4 vec4. That is the **gfx803** fact (`kernel-kb/hardware/gfx803/lds-banks.md`: 32 banks × 4 B).
RDNA2 ISA §2.3.1: **64 banks × 4 B**. Recomputed: stride 5 vec4 = 20 dwords → `20·qi mod 64` has period
16 in `qi`, so the 16 queries of a wave hit 16 distinct banks on the leading vec4; stride 4 vec4 = 16
dwords → period 4 → 4-way, not 8-way. Keep stride 5 (the padding is still the safer layout) but remove the
wrong numbers; do not claim a measured conflict count without a counter.

---

## 2. Spec-constant id 6 ABI and push layout — verified, no defect

- `kv.glsl` owns ids 0..3 (`KQ/VQ/KVB/VVB`); `attn_pf.comp` uses id 4 (`FP16`) and id 5 (`SRC32`). Id 6 is
  free. `layout(constant_id = 6) const uint LOWREG = 0u;` is legal with `glslc -O --target-env=vulkan1.3`.
- `Gpu::pipe` / `pipe_w32` (`gpu.rs` L436-439, L478-481) map spec-vector index *directly* to
  `constant_id`; therefore `pspec = [sp0..3, f16, src32, lr]` puts `lr` on id 6. Both pipeline paths in
  `engine.rs` L4400-4405 must take the 7-word vector; `selftest.rs` L5562 currently passes **6** words and
  must take the 7th.
- Push layout: 12 × `uint64_t` (96 B) + 5 + 6 uints (44 B) + `float scale` (4 B) + 2 × `uint64_t` (16 B)
  = **160 B**, matching `engine.rs` L4434 and `selftest.rs` L5569 asserts. LOWREG adds no push field.
- Bit 23 is free: highest allocated ARM bit today is 18 (`ARM_MMQ_IQ4NL`, L845); bit 15 is the only other
  free bit. No masking of `arms` to a narrower width exists.
- Minor: §9.1's reference harness uses a "256-B push range" and `/tmp/pfspec/pipeline.c` (not in the repo).
  Use the engine's 160-B layout and check in the harness or mark the repro external; §9.2's fixture lines
  "L5745-5860" point at `kvarn_rt`, not `pf_case` (actual L5513-5635).

---

## 3. `spec != 2` parity — guards correct, but a third duplicated predicate and no selftest coverage

- `pf_lowreg(k) = if pf_visit(k) && k.spec != 2 { env } else { 0 }` (§6.2), `src32` (`engine.rs` L3961),
  and `arms_for` (L5426) all carry the `spec != 2` guard. Verify visits therefore get `lr = 0`, `src32 = 0`,
  `ARM_ATTN_PF_LOWREG` off, and the HEAD pipeline.
- The predicate is now duplicated in **three** places: `pf_lowreg`, `src32` (L3961), and the inlined
  replay-bucket `pf` at `segment_cb` L5479 (which omits `spec != 2` intentionally — verify is still a
  prefill-shaped visit). Pass 1 M4 covered two; add L5479 to the audit and put a comment at each site that
  `spec == 2 ⇒ lowreg 0, src32 0`, plus `debug_assert`s.
- `pf_case` has no `spec` field, so the cross-arm fixture does **not** exercise verify. §9.2's external
  `spec-check` is the only gate; keep it mandatory, and assert in the harness that the pipeline spec word 6
  is 0 for spec==2 (e.g. expose a test-only `pf_lowreg_for(k)` rather than inspecting private fields).

---

## 4. Replay / frozen constants / bit-23 wiring — Pass 1 M3 resolved; no extra bit needed

Pass 1 is right that one bit cannot encode three resolved variants, but the conclusion is stronger: **it
cannot and need not.** `sp = c.kvf.spec(v.kind)` (`engine.rs` L4125) differs between a Full visit and an
SWA visit, and one CB records *all* visits (`record_into` L5713/5734/5749/5757). Therefore a single
per-CB arms word could not encode the per-visit resolved `lr` at all. What is actually true:

- `arms` bit 23 encodes the **env request** (0 vs nonzero). `arms_for` (L5375-5444) computes it before
  the lookup; `segment_cb`'s key (L5505-5507) includes `arms`, so an env flip forces a fresh CB.
- The pipeline handle is selected by the **full 7-word `pspec`** at record time, and the resolved `lr` is a
  pure function of process-static inputs `(env request, attn_pf_f16(), sp(v.kind))`. RADV caches CBs
  in-process only; no cross-process replay exists. Push constants are baked into the CB and unchanged.
  So there is no stale-pipeline hazard — but the spec's sentence "the pipeline handle baked into a CB is
  chosen by this word" (§6.6 L434-436) is false and must be rewritten.

**Exact fix (no new bit):**

```rust
// next to pf_lowreg, engine.rs
fn resolve_pf_lowreg(req: u32, f16: u32, sp: &[u32; 4]) -> u32 {
    let mut lr = req;
    // variant 2 + f32 staging + KVarN = 34,112 B allocated LDS (2 WGs would need 69,632 B)
    if lr == 2 && f16 == 0 && (sp[0] >= 12 || sp[1] >= 12) { lr = 1; }
    lr
}
```

- §6.4 dispatch: `let lr = resolve_pf_lowreg(pf_lowreg(k), attn_pf_f16(), sp);` then the 7-word `pspec`.
- §6.3 `arms_for`: unchanged `if pf_lowreg(k) != 0 { a |= ARM_ATTN_PF_LOWREG; }`, with a comment
  "request bit only; resolved variant is per-visit and derived from static card config".
- Add `debug_assert_eq!(lr, resolve_pf_lowreg(pf_lowreg(k), attn_pf_f16(), sp))` in the dispatch and a
  `debug_assert_eq!(pf_lowreg(&k), 0)` in the `spec == 2` branch.
- Rewrite §6.2/§6.6: bit 23 = env request; resolved `lr` = `f(request, f16, sp)`; stable in-process;
  CB replay safety comes from `arms` + `spec` + `pfz` in the key, not from the bit selecting a pipeline.
- Keep `AUX_NO_REPLAY=1` (§9.0) for in-process sweeps (KB 2026-11-27 decode-CB-cache finding).

---

## 5. Test vacuity — Pass 1 M1 is necessary but not sufficient

`pf_case` (`selftest.rs` L5513-5635) currently zeros **three** inputs and checks only tolerances:

| line | buffer | current | effect |
|---|---|---|---|
| L5528-5529 | `rr` (per-query bias vector `rq`) | `vec![0f32; n*384]` | bias term is 0 regardless of relb |
| L5530-5531 | `sink` | `vec![0f32; n*24]` | `bias = acc0 - snk` cannot detect wrong `snk` wiring |
| L5532-5533 | `relb` | `arena.alloc(g, 16*16)` **bytes**, `[0u16; 128]` | 4 rows of a 16-row table, all zero, and `u16` while the shader reads `V4` (f32 vec4) |

Filling only `relb` (Pass 1 M1) still leaves a zero bias: `rq = 0`. All three must become deterministic
non-zero f32 data. Also note `V4` is a **float** buffer reference (`common.glsl` L17) — `relb` must be
f32, not u16. A ready-made generator exists at `selftest.rs` L8408 in `attn3_qb_check`:
`let relb: Vec<f32> = (0..(EXT+1)*64).map(|_| lcg(&mut seed)).collect();`

**Exact non-vacuous gate:**

1. `relb`: `(EXT+1)*64` f32 (1,088 B for EXT=16), filled with `lcg(&mut seed)` scaled ~2.0;
   `rr`: `n*384` f32 filled with `lcg(&mut seed)`; `sink`: `n*24` f32 filled with `lcg(&mut seed)`.
2. CPU mirror (L5585-5614): `dist = min(np-1-key, EXT)`;
   `acc0 = Σ_{i=0..3} Σ_{c=x,w} rq[h*4+i][c] * relb[dist][i*4+c]` in the shader's i/x,y,z,w order;
   `s = d*0.1 + (acc0 - snk[r*24 + h])`; use `s` for `m` and for `ex`, not `d*0.1`.
3. Pipe: 7th spec word `lr` (L5562). Run `lr ∈ {0,1,2}`, skipping `lr=2` for `f32+KVarN` exactly as
   §6.4 clamps; **re-zero `part` before every dispatch** (L5535 runs once today).
4. Bit identity: `Vec<f32>::assert_eq!` is **not** bit identity (`-0.0 == 0.0`, NaN never equals NaN).
   Convert with `f32::to_bits()` and assert on `Vec<u32>` for **all** `n*8*392` words (m, l, acc, empty
   chunks), printing the first differing offset.
5. Coverage: current n=3 / EXT=16 yields only `dist ∈ {0,1,2,16}`; add a case with `n ≥ 8` (or a second
   fixture) so `dhi-dlo ≥ 8` and the staging window is genuinely exercised across multiple 64-B rows.
6. Mutation control: in a throwaway build, shift `dlo` by +1 (or drop the `< 40u` guard) and require the
   new `assert_eq!` to fail. Without this, the gate is still plausibly vacuous. Delete the throwaway build.
7. LOWREG=0 parity: §5.1/§9.1 claim "byte-for-byte HEAD" from equal static instruction counts and
   reported LDS — counts do not prove identity (and true LDS is +16 B from `LRL[1]`, Pass 1 m3). Add an ISA
   diff (`RADV_DEBUG=shaders`) or a SPIR-V/ISA hash comparison against a HEAD build, plus the existing
   selftest output bit-compare across the two binaries.

---

## 6. kernel-kb / deadends conflicts

- `deadends.md` L91 (2026-12-01, attn_pf DOT4, "Pre-Sched 172 / 240 VGPRs") has **no corresponding
  record file** in `records/` and no `index.md` row (`README.md` requires one record per attempt, failures
  included). The spec §0's explanation ("older ACO / DOT4 branch baseline") is therefore unsupported, not
  confirmed. The 23-shape re-measurement (123/127/134) is new evidence in this spec; record it.
- Do **not** rewrite L91 (`README.md` L19: append, never rewrite earlier records). Add
  `records/2026-12-01_attn-pf-lowreg_attempt01.md` with the full header (task, platform `gfx1030`, stage,
  state, action, compiled, correct, tolerance, latency, speedup, verifier, verdict) and the §1 table; then
  append an erratum deadend line citing the exact repro (Mesa 26.0.8, `MESA_SHADER_CACHE_DISABLE=1`,
  `RADV_DEBUG=shaderstats`, 160-B push, 7 specialization words) and the measured 123/127/134 counts.
- §8's DOT4 rejection is consistent with L91; keep it. §9.4's requirement to add a deadend row for the
  falsified traffic model (a)/(b)/(c) is good, but add the ISA/LDS-occupancy facts from H1/H2 to the KB too.
- Risk register item 3 ("barrier count must not change") directly contradicts Pass 1 B1's required extra
  barrier. Update it to "one extra barrier in LOWREG≠0, immediately after RB staging and before K/V
  staging; never add a barrier inside the `t < 160u` block".

---

## 7. Cross-checks that hold (no action)

- `dlo/dhi` window math and ≤36-row table (with 40-row guard) — valid under the consecutive-position
  invariant; `< 40u` fallback covers underflow. (Pass 1's guard-placement caveat still applies.)
- Arithmetic identity of the 16-FMA bias accumulation and unchanged `d*scale + bias` shape — valid once
  Pass 1 M2 guards are in the spec blocks.
- 160-B push layout, `constant_id` 6, bit 23 free, 7-word spec vector — see §2.
- No grid / `ksplit` / empty-chunk / `sidx` changes — consistent with L-022/L-034.
- Spec §9.0 preconditions (VRAM service, cache disable, `AUX_NO_REPLAY`) are correct.

---

## 8. Exact checklist — required before implementation

**Spec text (H1/H2/H3, Pass 1 B1/B2/M2/M4):**
1. Replace §3's hardware model with measured RADV behaviour + `kernel-kb/hardware/gfx1030/occupancy.md`
   (ISA §2.3.1/§3.6.6/§10.3, ROCm gfx1030 row, `vulkaninfo` limit). Remove "16 wave32 slots is the
   architectural maximum"; mark the 152-VGPR 1-WG claim as needing an occupancy measurement.
2. Correct "4 KiB flooring" → 1 KiB; `reported + 1023 ≥ true`; occupancy via `ceil(true/1024)*1024`;
   reconcile 24,892 vs 24,924; add `seg_end` +4 B to all analytic rows.
3. Recompute/remove the mod-32 bank-conflict claims using 64 banks.
4. Add the barrier after RB staging and before K/V staging for variant 2; align §4/§5.3 wording; update
   risk item 3. Put the variant-1 bias block inside `if (live && kpos >= lo && kpos <= pos)`.
5. Rewrite §6.2/§6.6 replay semantics per §4; add `resolve_pf_lowreg` and the debug asserts; add the
   third `spec != 2` audit site (`segment_cb` L5479).

**Code wiring:**
6. `engine.rs`: `attn_pf_lowreg()` beside `attn_pf_f16()` (L792), `ARM_ATTN_PF_LOWREG = 1<<23`
   (L845), `pf_lowreg` (L5428), `arms_for` bit (L5428), 7-word `pspec` + `resolve_pf_lowreg` (L4400),
   `debug_assert`s. `selftest.rs` L5562: 7th word.

**Test:**
7. `pf_case`: nonzero `rr`, `sink`, f32 `relb` of `(EXT+1)*64` words, bias in the CPU mirror, `lr` sweep,
   re-zero `part` per arm, `to_bits()` cross-arm `assert_eq!` over all words, n≥8 coverage case, and a
   mutation-control run proving the gate fails on a broken `dlo`.
8. LOWREG=0 vs HEAD ISA diff (not just instruction counts). Keep §9.2 `spec-check` with and without the
   flag and the 4096/32768 logit byte-compare.

**KB:**
9. New record + appended erratum deadend line for the unreproducible 172/240 figure; record the decided
   ms delta and the falsified traffic model; do not edit L91.

---

## 9. Verification commands (after fixes)

```
# static: shader compiles with id 6 and 7 spec words; no spills, correct LDS floor
glslc -O --target-env=vulkan1.3 -Iengine/shaders -o /tmp/pf.spv engine/shaders/attn_pf.comp
MESA_SHADER_CACHE_DISABLE=1 RADV_DEBUG=shaderstats <pipeline harness with spec 0..6>

# numeric + bit identity (all three arms, plus f32+KVarN clamp skip)
$BIN --device 03:00.0 selftest --filter attn_pf

# frozen verify path
CHERRY_ATTN_PF_LOWREG=2 CHERRY_KV="$KV" CHERRY_MMQ=1 CHERRY_ATTN_PF_F16=1 \
  $BIN --model ... --device 03:00.0 --qsa ... --ram-kv \
  spec-check --draft ... --draft-max 7 --prompt 300 --gen 128

# paired A/B, separate processes, AUX_NO_REPLAY=1 for any in-process stats sweep
```
