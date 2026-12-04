# Red-Team Pass 2 — dense Q8_0 prefill REGX (`spec_pf_dense_q8_regx.md`)

**Scope:** hardware/occupancy math (gfx1030, RADV, wave32), real VRAM for the transposed XQ2 plane, push/spec ABI, replay/state, kernel-kb/deadends conflicts, honest ms savings, selftest non-vacuity.
**Builds on:** `rt1_pf_dense_q8_regx.md` (B1–B6, M1–M6, N1–N4). I re-verified each Pass-1 item against the source and note where Pass 1 was right, wrong, or incomplete. No repo file was modified.
**Evidence:** `gemm_mmq_v5.comp`, `x_quant.comp`, `common.glsl`, `engine/src/{engine,gpu,selftest,model}.rs`, `engine/LOG.md`, `kernel-kb/{deadends,index}.md`, `hardware/gfx1030/{vram_and_desktop_budget,subgroups}.md`, `docs/research/2026-11-29-{gemm-mmq-v5-isa-analysis,gfx1030-90pct-prefill-playbook}.md`, `bespoke-infer/cores/cherry-inkling2-vulkan/research/2026-11-29-gfx1030-roofline-audit.md`, and a direct parse of the shipped GGUF (`/mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf`).

---

## 0. Bottom line (details in §1–§8)

The idea survives: the LDS footprint drop is real, the transposed plane is a legal layout, and the model really is dominated by fmt-2 dense projections (82 % of the five dense GEMM walls' measured time, 86 % of their FLOPs). But **the spec as written would (a) cover only 4 of the 5 target GEMMs and silently drop the second-largest one, (b) size the arena and the three region strides inconsistently and read past the plane for every bucket whose token count is not a multiple of 128, (c) not actually reach 4 WGs/CU, and (d) overstate the win by ~2–3×.** Fixes are well-defined; details and an exact pre-coding checklist are in §9.

**Verdict: CONDITIONAL-GO** (spec v2 required; do not code from v1; drop `DUAL` from this change).

---

## 1. gfx1030 occupancy & wave32 allocation math

### 1.1 What is confirmed

| claim (spec §2) | evidence | verdict |
|---|---|---|
| 1024 VGPR / SIMD32, wave32 granule 16, `waves = min(1024/align16(N), 16)` | LLVM `getVGPRAllocGranule` / `getTotalNumVGPRs`; **measured** RADV `shaderstats` "Subgroups per SIMD 8" at 128 VGPR (`engine.rs:742-744`, `LOG.md:3194`) | correct |
| 160 VGPR → 6 waves (`1024/160 = 6.4`) | `playbook:229-236` occupancy table (`128→8, 160→6, 256→4`) | correct |
| 64 KiB LDS / CU; 27,648 B → 2 WGs/CU; 9,216 B → 7 | `LOG.md:2256`: GU shared **20,992 B → "3 WGs/CU = 62,976 B"** (only closes at 64 KiB/CU); `LOG.md:2179`: 24 KiB → 2 WGs/CU | correct |
| 256-thread WG = 8 × wave32 = 2 waves/SIMD; WGs/CU = waves/2 | arithmetic | correct |

**One source conflict to settle first:** `playbook:490` says "Per-CU LDS is **128** KiB but not addressable by one WG". That contradicts `playbook:236` ("64 KiB LDS/WG cap … 2 WGs/CU ⇒ 32 KiB/WG") and both measured LOG lines above. If 128 KiB/CU were true the baseline would already be 4 WGs/CU (128 K/27.6 K) and **REGX would buy zero occupancy** — the entire lever. Treat 64 KiB/CU as correct (three independent in-repo calibrations agree), but put one `llvm-calc-occupancy -mcpu=gfx1030` run on the dumped control kernel in the pre-implementation gate, and fix the playbook line. This is cheap and it is the single assumption the whole spec rests on.

### 1.2 What the spec gets wrong

**RT2-B1 — "REGX alone at ≤128 VGPR → 4 WGs/CU (2×)" is not the expected outcome.** The dense control is exactly 128 VGPR (allocation granule boundary). REGX changes the live set by roughly:

- +4 (uvec4 `xc4`) + 4 (`xn4`) + 4 (`xsc`) = **+12**
- +2–4 (`tg`, 64-bit `xr2`/record address)
- −4 (`g_xa[TN/64]` becomes dead), −1 (`g_xok` becomes dead) ≈ **−5**

Net **+9 to +13** → 137–141 → `align16` → **144 VGPR → 7 waves/SIMD → 3 WGs/CU**, not 4. The plan must be written against **3 WGs/CU** and treat 4 as a bonus that requires an explicit VGPR-reduction pass (e.g. 32-bit record offsets relative to a per-jg base, fold `tg*(K>>5)` into the base).

**RT2-B2 — SGPRs also gate the wave count and are at 108.** `shaderstats` "Subgroups per SIMD" is not guaranteed to include the SGPR cap (`radv` computes it separately). The new `xq2` push field is one more 64-bit live value. Do not promise 8 waves; gate on the **reported** subgroups/SIMD ≥ 6 and accept 3 WGs/CU.

**RT2-M1 — LDS cannot be assumed to drop.** Spec §5.1 says the `Xi`/`Xs` declarations "become dead when `REGX_ON` … compile-time `if` guards remove them from the SPIR-V, so RADV reports LDS = 9,216 B". Unused module-scope `shared` arrays are *not* reliably eliminated by `glslc -O`; this is the one assumption that decides the whole win. Force it structurally, exactly like the existing code already forces the dummy tables (`WT`, `SM`, `FP4_*` are sized `FMT == … ? N : 1`):

```glsl
const uint XB = REGX_ON ? 1u : BUF;
shared int   Xi[XB][REGX_ON ? 1u : K4][REGX_ON ? 1u : TN];
shared float Xs[XB][REGX_ON ? 1u : NK * TN];
```

Specialization constants are constant expressions in GLSL, so these sizes are legal. Then the LDS assertion is a *static* SPIR-V check (sum of `Workgroup` `OpVariable` array sizes), which is deterministic and CI-able — better than the spec's "assert in the selftest" (Pass 1 N3: the host cannot query LDS).

**RT2-M2 — wave64 is outside the analysis.** The shader is one source; `mmq_pipe` picks wave64 when `CHERRY_MMQ_W64=1` (`engine.rs:2409-2414`). The whole table is wave32-specific (granule 16, 8 waves). Either add `mmq_w32() && supports_w32()` to the REGX static gate, or duplicate the gate table for wave64. Cheapest: gate REGX to the wave32 pipeline.

**RT2-M3 — the one-kk-ahead prefetch is too shallow for global loads.** Today's X operands come from LDS (~20–30 cycle latency) and are written a full step earlier. REGX makes them `flat_load_dwordx4` from L1/L2 (~100–300 cycles) with only one 16-B fragment prefetched. Per `kk` the dot chain is 4 dots (RM=4) ≈ 4–8 issue slots. With 8 waves/SIMD the latency is only partly hidden. Mitigations to build into the design *now* (pick one, measure both):
1. preload the whole 32-K record's 8 `uvec4` at the top of each `(jg,q)` (32 regs) — pushes VGPR to ~160 (still 3 WGs/CU, hard-stop ≤160);
2. 3–4 deep rotation (12–16 regs).
Do not ship the 1-deep variant as the only option; it is the most likely way this lever loses.

**RT2-M4 — the "instruction saving" is smaller than §3 implies.** ISA analysis (`bespoke-infer/cores/cherry-inkling2-vulkan/research/2026-11-29-gemm-mmq-v5-isa-analysis.md:26,162,116`): ACO emits `ds_read_b64` (zero `b128`), 72 LDS reads + 15 global loads per 32-K step. Per 64-K step, the X read is **64 `ds_read_b64`**, which REGX replaces with **32 `flat_load_dwordx4` + 4 `dx` vector loads** — i.e. −32 loads, not −50 instructions overall (~−28 net after the added address math and the ~7 saved LDS stores). Against 1,683 static instructions that is **−2.5 %**, not the "+5–7 pp dot fraction" the research claims (the dot *count* is unchanged; 512/1,683 ≈ 30 % dot fraction, not the research's 55 %, which is the v4 RM=8/TK=32 shape).

---

## 2. XQ2 plane: exact bytes and the real VRAM budget

### 2.1 Exact record and region arithmetic

Record = 128 B `XD[8][4]` + 16 B `DX[4]` = **144 B per (4-token group, 32-K block)**, i.e. **36 B per token per 32-K block** (canonical Q8_1 is 40 B). At D=2304 (`K/32 = 72`), NMAX=2048 (`engine.rs:962`):

| plane | records | bytes | MiB |
|---|---:|---:|---:|
| one D-wide region (2048 tok, 72 blocks) | 512 × 72 = 36,864 | 36,864 × 144 = **5,308,416** | 5.06 |
| 3 D-wide regions (q/gate/rel/sink, k, v) | 110,592 | **15,925,248** | 15.19 |
| o region (2048 tok, K=3072 ⇒ 96 blocks) | 512 × 96 = 49,152 | 7,077,888 | 6.75 |
| **total with o** | 159,744 | **23,003,136** | **21.94** |
| total without o | 110,592 | 15,925,248 | 15.19 |

Arena overhead: `Arena::alloc` rounds to `ALIGN = 256` (`gpu.rs:116`), and every buffer is its own chunk (`chunk_bytes = 0`, `engine.rs:1992`). Add **≥64 B trailing slack** per the gfx1030 dead-end (`deadends.md` 2026-11-24: reads 4–12 B past a page-multiple allocation hang RMW; the same class applies to the unguarded tail reads below).

**RT2-B3 — the spec's numbers are wrong twice, and Pass 1's are wrong the other way.**
- Spec "`NMAX*(D/32)*144` = 21.2 MB at D=2304" uses 8192 tokens and forgets the `/4` token grouping. Correct one-region size is 5.06 MiB; the 3-region total is **15.19 MiB**, not 63.6 MB (Pass 1 B4 tripled the wrong figure).
- Spec §4 then says the three regions use `stride2 = n*(D/32)*144` while the arena is `NMAX*(D/32)*144` → for n=NMAX the producer writes regions 1 and 2 at +21.2 MB and +42.4 MB inside a 21.2 MB buffer: **a straight OOB write into neighbouring VRAM.** Either both use 36 B/token (15.19 MiB) or both use the same formula; the current mix is a buffer overrun.

**RT2-B4 — o needs a fourth region and is not covered by `x_quant_pf` at all.** At prefill, `o` never receives a hoisted region: `mmv_l_q4` forwards prefill to `gemm` (`engine.rs:2533`), which reaches `gemm_inner` with `xq_pre = None` and re-quantizes inside the group (`engine.rs:2877-2879`), with `t.k() = 3072` (`attn_output.weight` dims `(3072, 2304)`). ROI #17b's merge-emitted `xq_o` is decode-only (`!k.pf() && n ∈ 1..=8`, `engine.rs:4710-4713`). Consequences:
- `o` is **Q8_0 in 19 of 24 layers (89.6 % of visits, 78 ms of the 344 ms five-wall sum)** — see §6.
- The XQ2 plane for o is 96 blocks wide, not 72, and must be a distinct region (the in-group producer at `bufs.xq.addr` would clobber the q/gate region layout).
- The spec's `!xq_fuse_on()` guard is the *wrong* producer guard (ROI #12 rmsnorm is irrelevant to o); the o plane must come from the in-group x_quant (or from the recommended transpose kernel, §3.3).

**RT2-B5 — every bucket whose token count is not a multiple of 128 reads past the plane.** The consumer computes `tg = jg*16 + ty` up to 31 and loads unconditionally; only the *store* is masked by `g_n_tok`. So for a 32/64-token bucket (or the selftest's `nb = 80`) the shader reads records for tokens `nb..TN-1` that the producer never wrote. Two separate problems:
1. **Mapping:** if `xq2` is sized by `n/4` groups, those loads are OOB (GPUVM-fault class, `deadends.md` 2026-11-24). Fix: size the arena and every region stride by **NMAX** (4 regions as in §2.1) — then tokens `nb..127` land inside the arena (and inside the *next* region's unwritten tail for regions 0–2, which is harmless).
2. **Values:** unwritten bytes are int8 (any byte is a valid `v_dot4` operand → finite) and `dx` re-interpreted as f32 (can be NaN), but only for invalid tokens, and per-token accumulators are never reduced across tokens and never stored (`gemm_mmq_v5.comp:623-637`). So this is a *mapping* hazard, not a numerics hazard — state the invariant explicitly in the spec instead of relying on `MIN_TERM=false` (Pass 1 M1 is a non-issue for dense fmt 2; the real issue is B5).

### 2.2 Budget verdict

`hardware/gfx1030/vram_and_desktop_budget.md`: 16,368 MiB total, desktop 350–380 MiB, `non_engine = max(base_used + 256 MiB, 768 MiB)`, post-load **free ≈ 580–640 MiB**, pool 1,260 pages at k6v6 (3.33 MB/page). 15.19 MiB = 2.6 % of free; 21.94 MiB = 3.8 %. Allocated inside `Bufs` (before `ours0 = w + scratch + bar`, `engine.rs:2170`) it costs **5 pages (3 regions) or 7 pages (with o)** of KV capacity — 0.4–0.6 % of context — and free VRAM is *unchanged* because the pool shrinks by the same amount. Allocated after `ours0`, it silently violates the 768 MiB reserve invariant by up to 22 MB. Put it in `Bufs` (or at least before `ours0`) and state the page cost.

---

## 3. Push / spec-constant ABI

### 3.1 Confirmed collisions (Pass 1 B1, B3)

- `constant_id = 11` is **SOA** (`gemm_mmq_v5.comp:21`), already pushed by the MoE dispatches (`engine.rs:3083-3091`, 12 words). REGX at 11 would repurpose SOA. **Use 12 = REGX, 13 = DUAL**, keep 11 = SOA, and keep the 11-word dense v5 spec slice extended to 14 (`[fmt,0,16,rn,tk,ks,wskip,0,ko,xq,4, 0, regx, dual]`).
- The dense v5 push is **100 B** with the shader block at 112 B (`engine.rs:2944`: `push.0.len() == 100, "gemm2 push layout (112 B shader block, 3 trailing soa_* zero-padded)"`). `Push::p` 8-aligns (`gpu.rs:748`), so appending `xq2` after `acc` lands at **104 and overwrites `soa_b/soa_c`**. Correct suffix: `… .u(acc).soa(t.soa).p(xq2)` → **120 B** at offset 112.

### 3.2 Where Pass 1's fix can be simplified, and one new hazard

- **`push_bytes` is 256, unconditionally** (`gpu.rs:433,475`), and `Rec::dispatch` zero-pads to 256 (`gpu.rs:897-908`). Therefore: (i) pushing 120 B to `gemm2`/`gemm_mmq` (whose blocks are 112 B) is legal and ignored — one push path for all three pipes, no branching; (ii) for `x_quant`, **append `xq2` at the end** (offset 40 → 48 B) so the six selftest call sites and every decode caller keep their 40-B push and REGX=0 never reads the field. Pass 1 M2 ("every variant must carry `xq2`") is unnecessary; drop it. Update the 100-B assert to 120.
- `x_quant.comp` has **no specialization constants today** (verified). Id 4 is legal (ids need not be contiguous) but `gpu::pipe` builds `constant_id = i` for `i in 0..spec.len()` (`gpu.rs:436-439`), so `pipe("x_quant", &[1])` sets id **0**, not 4. Use `constant_id = 0` (then `&[1]` / `&[]` work) or pass `&[0,0,0,0,1]`. Pass 1 B5 is confirmed.
- **RT2-B6 — `xq2 = 0` under `REGX=1` is a GPUVM fault, not a wrong answer.** With the field zero-padded, the shader computes `p.xq2 + …` = a low address and executes `flat_load_dwordx4` there. The host must `ensure!(xq2 != 0)` whenever the REGX spec word is 1 (both `gemm_inner` and the selftest). The spec has no such guard and the selftest's v5 push is 100 B, so a half-done selftest wiring faults the ring instead of failing a compare — the worst possible failure mode on this card (see `deadends.md` 2026-11-27: ring wedge + reboot).

### 3.3 Recommended simplification: a separate `xq2_transpose.comp` instead of a gated `x_quant` variant

The spec's producer plan (a `REGX=1` variant of `x_quant` writing 4-B words at `16*kk + 4*(row&3)`) has four costs that all disappear if the plane is built by one small kernel that reads the already-written canonical `xq` and writes full 16-B quads:

| | gated `x_quant` (spec) | `xq2_transpose` (option B) |
|---|---|---|
| `x_quant` ABI/spec/push change | yes (B5, M2, 6 selftest sites) | **none** |
| producer store pattern | 4-B scattered, 4 different WGs write the same 32-B sector (≈4× sector amplification) | one thread per `(tg,kb,kk)` writes a 16-B `uvec4`; 2 threads fill a 32-B sector in the same wave |
| coverage of `o` (K=3072, in-group producer) | needs a second code path anyway | **same code path** |
| cost | +15.9 MB stores/region-set | +17.7 MB L2-hot reads + 15.9 MB coalesced writes, one dispatch per region (~3–8 µs each) |

Extra runtime either way: **0.1–0.3 ms per 2048-token pass** (0.05–0.15 % of the 293 ms GEMM sum), not the 0.03 ms implied by "the payload is already in registers". With the spec's variant and its 4× sector amplification the penalty is 0.3–0.5 ms per 4096-token forward — still small, but it should be in the A/B, not assumed away.

If the owner keeps the gated-producer design, then the *only* correct dispatch is one REGX=1 dispatch that writes both planes (Pass 1 B6), gated on the **arm bit** (§4), and the store must be `rec + 16*kk + 4*j` (Pass 1 B2), with `dx` written bit-identically (`F32`, not a converted value).

---

## 4. Replay bits, arm gating, `spec == 2` parity

- **Bits 24/25 are free.** Highest used bit is **22** (`ARM_PF_CONV_FUSED`, `engine.rs:853`), not 21 — the spec's "bits 19–23 stay free" is wrong (19/20/21/22 are taken) but harmless since it only adds 24/25. Update the comment or the next implementer will collide.
- **RT2-B7 — gate both producer and consumer on `K.arms & ARM_DENSE_Q8_REGX`, never on `dense_q8_regx()` alone.** The spec's §6.2 dispatch predicate (`fmt == 2 && … && dense_q8_regx() && ks == 1`) is *not* the arm predicate (`pf() && spec != 2`). Two failures follow:
  1. `spec == 2` verify is `pf()` whenever `multi` is set (`K::pf()` = `n >= 16 || multi`, `engine.rs:2394`), so it runs `x_quant_pf`. A producer gated on the env toggle would emit the REGX variant on the spec=2 CB while the key (arms = 0) stays byte-identical → the recorded dispatch set changes under an unchanged replay key, which is exactly the invariant L-052/LOG:3189 claims to uphold and the reason `spec == 2` is supposed to stay bit-identical.
  2. `AUX_PF_FAM=dense` forces dense GEMMs on `n ∈ 2..8` without `pf()`; the producer/consumer would disagree.
  With `arms & bit`, `spec == 2` and decode CBs are unchanged by construction (the bit is 0), and a mixed producer/consumer CB is impossible.
- **RT2-M7 — the xq2 arena and region bases are frozen into recorded CBs.** That is fine only if the address is boot-fixed (`deadends.md` 2026-12-01: "recorded decode CBs replay with FROZEN pushes … every per-visit value must ride the tick block or a per-replay-key pipe spec constant"). State the invariant: `bufs.xq2` is allocated once at boot, never resized, and the region stride is derived from the *bucket* `n` that is already in the key. Region bases computed from the live `n` at record time replay with the same bucket, so they are consistent — but a lazy/reallocating arena would dangle.
- **`k.pf() && k.spec != 2` is the right prefill arm family** (matches Batch 3A, `engine.rs:5514-5520`); `spec == 1` (capture) is covered and is bit-exact by construction.
- **k/v are split-K.** `split_k(1024, 2304) = 2` (`engine.rs:1525-1533`), so the spec's `ks == 1` gate excludes k and v (and `rel`, `ks = 4`). That is *not* a safety requirement: the record index already uses the **global** `kb = (k0>>5)+q`, so split-K reads the right blocks. Drop `ks == 1` (or keep it for the first landing and say explicitly that k/v are then untouched, i.e. 19 % of the wall is out of scope by choice).

---

## 5. kernel-kb / deadends conflicts

| dead-ends row | what it says | what the spec must do |
|---|---|---|
| 2026-12-01 IQ3 RAW128 (two rows) | "never append spec word 11 with value 1"; "keep `gemm_mmq.comp` … the 11-word spec" | v5's word 11 is SOA; REGX goes to 12. Do not touch `gemm_mmq.comp`'s spec. Cite the row in §5 so the implementer does not "clean up" both shaders. |
| 2026-12-01 ROI #15 persistent MoE dual accumulators | bitwise exact but **240–248 VGPR → 1 WG/CU → +422 ms** | the closest in-repo evidence for the `DUAL` lever. The spec's "+16 VGPR" ignores the second W-prefetch bundle (`wcB/wnB`, +16) needed to overlap A's flush with B's dots → +32–40 → **160–168 VGPR, i.e. at or past the 161 cliff** → occupancy gain cancelled. Drop DUAL from this change (see §8, item 7). |
| 2026-11-24 gfx1030 staged mat-vec | no trailing slack on page-multiple allocations ⇒ reads past the end fault | add ≥64 B slack to `xq2` (and the selftest's plane) — the consumer's tail reads are unguarded (§2.1 B5). |
| 2026-12-01 QSA block cache | per-visit pushes must not ride recorded CBs | `xq2` is a boot-fixed arena address; state the never-resize invariant (§4). |
| 2026-11-30 projection uber | RADV FMA contraction differs unless the format branch is hoisted / is a specialization constant | REGX is a spec constant (OK), but the bit-identity gate must run on the compiled artifact, not on "the source arithmetic is identical". |
| 2026-12-01 ROI #12 producer fusion | "fuse in the following rmsnorm_n instead" | consistent with `!xq_fuse_on()`; but that gate is irrelevant to `o` (see B4). |

No row forbids REGX itself; the conflicts are all about *where* the constant/push goes and about DUAL's register cost.

---

## 6. Realistic ms savings

### 6.1 Baseline is stale

The research's 344.25 ms five-wall sum predates L-054 (`LOG.md:3210-3212`): Q5_K dot4 shipped **−51.3 ms** over 4096 tokens (`gemm_gate_up` 121.4→93.4, `q` 109.0→91.5, `k` 42.3→37.1). Current dense-GEMM baseline is therefore **≈293 ms**, and all percentages below are against that, not 344.

### 6.2 How much of the wall is actually fmt 2

Parsed from the shipped GGUF (744 tensors): the five dense projections are `attn_gate` (3072×2304), `attn_q` (3072×2304), `attn_output` (**2304×3072** — the roofline table has this shape transposed), `attn_k` (1024×2304), `attn_v` (1024×2304). Q8_0 coverage, visit-weighted over `slot_layer` (layers 6–17 run 3×):

| proj | Q8_0 layers | visit share | ms (roofline) × share |
|---|---|---|---:|
| gate | 0–17 | 42/48 = 87.5 % | 81.3 |
| q | 3–14 | 30/48 = 62.5 % | 56.7 |
| o | 0–18 | 43/48 = 89.6 % | 78.2 |
| k | 0–17 | 42/48 = 87.5 % | 32.3 |
| v | 0–19 | 44/48 = 91.7 % | 33.4 |
| **total fmt 2** | | **86 % of FLOPs** | **281.9 of 344.3 (82 %)** |

So the lever is **not vacuous** (the research's framing was right), but:
- excluding **o** (the spec's `xq_pre`-only plumbing does exactly that) removes **78 ms → 28 % of the addressable wall**;
- the in-repo 1:1 instruction→wall calibration (`LOG`/`index.md` 2026-11-30 attn_pf: −143 instructions ≈ −9.5 % → 152.6→138.3 ms) applied to REGX's **−2.5 % instructions** gives **≈−6 ms** of the ~240 ms addressed wall. Everything else must come from occupancy.

### 6.3 Honest range

| scenario | addressed wall | instruction part | occupancy part | net |
|---|---:|---:|---:|---:|
| 3 WGs/CU, o covered, 1-deep prefetch | ~240 ms | −6 ms | −8…−20 ms | **−14…−26 ms (5–9 %)** |
| 3 WGs/CU, o covered, whole-record prefetch, no new stalls | ~240 ms | −6 ms | −20…−35 ms | **−26…−41 ms (9–14 %)** |
| o excluded | ~173 ms | −4 ms | −6…−15 ms | **−10…−19 ms (3–6 %)** |
| 4 WGs/CU proven at ≤128 VGPR | ~240 ms | −6 ms | −25…−45 ms | −31…−51 ms (upper tail) |
| global-load latency exposed (M3) | — | +? | cancels | **0…−5 ms → abandon** |
| producer (transpose kernel) | — | — | — | +0.1–0.3 ms/pass |

The research's −45…−75 ms (13–22 %) is the *upper tail*, not the expectation: it assumed 3–4 WGs/CU from a 152–168 VGPR budget (the spec's own +12 lands at 144, i.e. 3), and credited 5–7 pp of dot fraction to an LDS-read cut that is −2.5 % of the instruction stream. State **−20 ± 10 ms on the five dense GEMM walls; abandon below −10 ms median**, and report the five walls separately (q/gate/o ≈ 184 ms of the 240; k/v ≈ 56 ms and are split-K anyway).

### 6.4 Chunk-size caveat (missing from the spec)

The occupancy gain scales with grid size. At the **serve prefill cap of 512 rows** (L-022) q/gate have 192 WGs and k/v 64 WGs over 80 CUs — at 2 WGs/CU (160 slots) q/gate are 1.2 waves and k/v 0.4, so doubling residency buys almost nothing. The 344/293 ms walls were measured with 2048-row passes. The A/B must **pin the chunk** (and state it); expect roughly half the win at `--chunk 512` and the full win at 2048. Also pin `CHERRY_MMQ=1` (v5 only runs then) and `AUX_NO_REPLAY=1` (`deadends.md` 2026-11-27).

---

## 7. Selftest: what is non-vacuous and what is not

**Good:** the poison step (§7.5) is the only real proof and it is well designed — a canonical-fallback shader, a wrong `j`/`tg` mapping, or a wrong `16*kk` stride all fail it. Keep it, and keep the *outside-the-group unchanged* half: that is what catches a shader that silently keeps reading LDS.

**RT2-B8 — the selftest as written reads past its own plane.** `nb = 80` (`selftest.rs:44`) → 20 groups allocated, but the consumer addresses `tg ≤ 31` (§2.1 B5): the last record is ~168 KB past a `nb*(k/32)*144` allocation. Allocate `ceil(nb/128)*128/4` groups (or NMAX) and zero-fill. Same fix as the engine arena.

**RT2-M5 — the CPU layout model must be an independent oracle.** If it is a transcription of the producer's formula, a shared `8*kk`-style bug passes `memcmp` and only the poison test saves you. Write it from §4's prose (`XD[kk][j] = q((4*tg+j)*40 + 2 + 4*kk)`, `DX[j] = dx(4*tg+j)`, `addr = ((tg*(K/32))+kb)*144`), covering `kk=0..7, j=0..3`, **all** blocks (96 for K=3072), `tg = 0..nb/4-1`, and both `nb ∈ {80, 128}`.

**RT2-M6 — `dual_seen` is a vacuous guard.** DUAL is defined to be bit-exact, so its "twin" can only catch a refactor regression, not prove the optimization ran — a no-op DUAL (or a silently ignored spec word 13) passes every check. Drop DUAL from the selftest matrix or use it only as a regression compare, and gate DUAL's *presence* on `shaderstats` (VGPR/occupancy), which the selftest cannot see. `regx_seen` has the same shape but is rescued by the poison step; say so explicitly instead of claiming the collapse guard "stops a no-op specialization from passing".

**Missing cases to add:**
1. **K=3072** (`attn_output.weight`), since the record stride is `K/32`; the current matrix picks `candidates[0]` (K=2304) per format.
2. **Canonical plane unchanged**: `memcmp` the `xq` bytes before/after the REGX producer (proves the producer did not perturb the shipped path).
3. **Shared region**: one norm for all three readers (`shared` path in `x_quant_pf`, `[base;3]`) — the poison step must still isolate one 4-token group.
4. **Bucket tail**: `nb = 80` (already the fixture) *and* `nb = 32` (a bucket where 96 of 128 token slots are unwritten) to prove no fault and no cross-token contamination.
5. **xq2 = 0 guard**: a negative test that the host `ensure!` fires (otherwise the fault is discovered on the card).

---

## 8. New findings not in Pass 1 (ordered by cost of getting them wrong)

1. **B4 — o is outside the spec's producer model** (K=3072, in-group x_quant, merge-xq is decode-only) and is 78 ms of the 344 ms wall. Either cover it (4th region + plumbing, or the transpose kernel) or remove it from the claimed scope and halve the expected win.
2. **B5 — region sizing vs bucket tail**: size by NMAX/TN, not by `n/4`; otherwise every non-128-multiple bucket performs unguarded tail loads outside the plane.
3. **B3 — arena/stride inconsistency** is a producer OOB *write*, the worst bug class on this card.
4. **B1 — the 2× occupancy claim is wrong** (144 VGPR ⇒ 3 WGs/CU); plan and estimate against 3.
5. **M1 — LDS elimination must be forced by array sizing**, not assumed from dead code.
6. **M3 — prefetch depth**: one `uvec4` ahead cannot hide L1/L2 latency; add the whole-record variant.
7. **DUAL should be dropped**: ROI #15's measured 240–248 VGPR is the in-repo prior for dual-accumulator forks; the spec's +32–40 estimate puts it at/over the 161 cliff, cancelling the only gain. If it is pursued at all, do it as a *separate* change after REGX lands, with a hard ≤160 / ≥3 WG gate.
8. **`xq2 = 0` fault hazard** in any half-wired path (selftest, `AUX_PF_FAM`, MoE specs that reuse the same shader).
9. **The 144-B record is not 32-B aligned** (144 = 4.5 sectors) and the producer's 4-B word stores are sector-partial and interleaved across 4 WGs. If the producer cost shows up in the A/B, the cheap fix is a 160-B record (same bytes/token as canonical xq, 25.0 MiB for 4 regions) plus the transpose kernel.
10. **`g_xa`/`g_xok` become dead** under REGX: 5 registers recovered. Take them explicitly (delete the per-pass address prefetch under `REGX_ON`) or the VGPR target moves the wrong way.

---

## 9. Verdict and pre-implementation checklist

**Verdict: CONDITIONAL-GO.** The lever is real (86 % of the five dense GEMM FLOPs are fmt 2) and the dataflow is sound, but the spec is not implementable as written: it would drop `o`, overrun the producer plane, miss the occupancy target, and overstate the win. Write spec v2 with the items below, then implement; expect ≈−20 ms (−14…−31 ms) on the dense GEMM walls, i.e. a 5–9 % GEMM win and a smaller end-to-end prefill win.

### 9.1 Must fix in spec v2 (blockers)

1. **Spec constants:** `REGX = 12`, `DUAL = 13`, SOA stays 11; dense v5 spec slice = 14 words; selftest passes word 12 = 1 (not 11). (`B1`)
2. **Push ABI:** `uint64_t xq2` after `soa_c`; host suffix `.soa(t.soa).p(xq2)`; assert 100 → **120 B**; selftest v5 push gets `.soa(None).p(xq2)`; `ensure!(xq2 != 0)` whenever REGX = 1. (`B3`, `B6`)
3. **x_quant ABI:** either drop the producer change in favour of `xq2_transpose.comp` (recommended), or `constant_id = 0` with `pipe("x_quant", &[1])`, one dispatch writing both planes (not two), and `xq2` appended **last** (48 B) so decode/selftest 40-B pushes stay valid. (`B5`, B6/M2)
4. **Arena and strides:** four NMAX-sized planes — 3 × 5,308,416 B + 7,077,888 B (o, 96 blocks) = **23,003,136 B** (21.94 MiB) + ≥64 B slack; one stride formula (36 B/token/block); allocated inside `Bufs` (before `ours0`); zero-filled. (`B3`, `B4`, `B5`)
5. **Cover or explicitly exclude `o`:** 4th plane + `gemm_prexq(..., xq2)` plumbing from `x_quant_pf` and the inline producer for `gemm`'s prefill path (`engine.rs:2877`), or state "o out of scope" and halve the expected win. Also remove `!xq_fuse_on()` as the o guard (it is the wrong producer) and keep it only for the rmsnorm-fused hoist. (`B4`)
6. **Arm gating:** producer *and* consumer keyed on `K.arms & ARM_DENSE_Q8_REGX`; drop the standalone `dense_q8_regx()` dispatch predicate; spec=2/decode CBs unchanged by construction. Update the "bits 19–23 free" comment (22 is used). (`B7`)
7. **Occupancy target = 3 WGs/CU** (144 VGPR); 4 is a bonus requiring the explicit VGPR reductions (`g_xa`/`g_xok` removal, record-relative 32-bit addressing). Delete "REGX alone … 2×" and the 4-WG promise. (`B1`, `M2`)
8. **Force the LDS drop** by sizing `Xi/Xs` with `REGX_ON` (`M1`); make the LDS assertion a static SPIR-V array-size check.
9. **Prefetch:** replace the 1-deep rotation with the whole-record preload (32 regs) or ≥3-deep, and keep the 1-deep variant as an A/B arm only. (`M3`)
10. **Drop DUAL** from this change (or split it out with a hard ≤160 VGPR / ≥3 WG gate and ROI #15 as the prior). (`§5`)
11. **Selftest:** size the plane for `ceil(nb/128)*128/4` groups; independent CPU oracle over all blocks and K ∈ {2304, 3072}; add the canonical-unchanged, shared-region, `nb = 32` tail, and `xq2 = 0` guard tests; keep the poison proof and stop calling `dual_seen` non-vacuous. (`B8`, `M5`, `M6`)
12. **Savings statement:** ≈−20 ms (−14…−31) on the current ~293 ms five-wall baseline; add the producer cost (0.1–0.3 ms/pass) and the chunk-size caveat (2048-row passes vs the 512-row serve cap). (`§6`)

### 9.2 Cheap de-risking before writing any of it (do these first)

1. **Settle 64 KiB/CU LDS** with `llvm-calc-occupancy -mcpu=gfx1030` on the dumped control kernel (or fix `playbook:490`). Everything depends on it. (`§1.1`)
2. **Occupancy probe, ~1 h, throwaway:** keep the current shader, size `Xi/Xs` to 1 element (results garbage), compile, and record `shaderstats` + wall on the 2048-row fixture. If 3–4 WGs/CU does not move the wall by ≥5 %, stop — REGX cannot pay for the plane. If it does, the plane's expected win is bounded by that probe minus the instruction delta.
3. **Verify the dot/instruction fraction** on the REGX=1 dump (`spirv-dis` / `RADV_DEBUG=shaders`): expect 2,304 `OpSDot` and ≈30 % dot fraction; if the dot count changes, stop.

### 9.3 Card gates (unchanged in spirit, exact thresholds)

- `shaderstats`: control VGPR 128 / LDS 27,648 / 0 spills/scratch / 8 subgroups; REGX LDS ≤ 9,248 B, VGPR ≤ 160 (hard), 0 spills/scratch, subgroups ≥ 6 (record the exact number); DUAL not run.
- `selftest --filter gemm_mmq` 0 FAIL with the poison and layout checks; canonical xq bytes unchanged.
- `spec-check --widths 0,1,3,7` 0 mismatches; `spec == 2` forward bit-identical to the pre-change binary.
- Fresh-process ABBA at 4096 tokens, `--chunk 2048` **and** `--chunk 512`, five pairs, `AUX_NO_REPLAY=1`, five GEMM walls reported separately; adopt only on a median win ≥ 10 ms with no k/v regression, and write the numbers into `LOG.md` + a kernel-kb record (`records/2026-12-0X_dense-q8-regx_attempt01.md`, `index.md`) per ground rule 0.
