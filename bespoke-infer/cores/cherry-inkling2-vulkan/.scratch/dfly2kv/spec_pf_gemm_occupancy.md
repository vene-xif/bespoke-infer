# Spec: zero-extra-VRAM, hardware-viable GEMM occupancy / staging breakthroughs (gfx1030)

Date 2026-12-01. Read-only research: no repo file edited, no GPU binary run, no service touched.

Scope: `cherry-inkling2-vulkan` prefill MMQ paths — `gemm_mmq.comp` (IQ3_XXS `RAW=1` gate_up),
`gemm_mmq_v5.comp` (NVFP4 `down`, dense Q8_0/Q6_K/Q4_K), `dq.glsl`. Baseline walls are owner-supplied
`AUX_PROF` numbers from `prefill_audit_gemm.md:5-8` (n=2048): gate_up 446.99 ms, down 175.50 ms,
dense 195.41 ms.

Evidence labels: **[M]** = source/ISA/shaderstats fact already in the repo; **[I]** = arithmetic
projection from [M], not measured; **[G]** = gate that must be run before adoption. Nothing here
claims a wall speedup without a quiet-card A/B (`AUX_NO_REPLAY=1`).

---

## 0. Hard limits and occupancy arithmetic

- gfx1030 CU has **64 KiB LDS**, one WG cannot exceed 64 KiB; 256-thread WG under wave32 = 8
  wave32 waves split over 4 SIMDs = **2 waves/SIMD per WG** (`bespoke-infer/cores/cherry-inkling2-vulkan/research/2026-11-29-gfx1030-90pct-prefill-playbook.md:227-237,488-494`).
- At 128 VGPR/thread a WG already consumes 8 of the 8 wave32 slots/SIMD by registers. **LDS is
  the binding constraint** on the two worst kernels (`prefill_audit_gemm.md:24-27,165-172`).
- LDS allocation is rounded to 256 B **[I — verify once with shaderstats + resident-wave count]**;
  all proposed sizes below are either 256-B multiples or round to a size whose `3 × size ≤ 65,536`.

| LDS/WG | WGs/CU | wave32 waves/SIMD | vs shipped 2 WG/CU |
|---:|---:|---:|---:|
| ≤ 32,768 B | 2 | 4 | baseline |
| ≤ 21,845 B (strict `65536/3`), ≤ 21,333 B (owner's conservative cap) | 3 | 6 | **+50 % TLP** |
| ≤ 16,384 B | 4 | 8 | +100 % TLP |

Wave32 is the shipped mode (`CHERRY_MMQ_W64` opt-out, `engine.rs:591-594`); do not mix these numbers
with wave64 (4 waves/WG, 1 wave/SIMD per WG).

---

## 1. Baseline facts to beat

| path | source | measured LDS | VGPR | WG/CU | hot-loop issue |
|---|---|---:|---:|---:|---|
| gate_up IQ3 `RAW=1,RN=4,TK=32,TM=128,TN=64,BUF=2` | `gemm_mmq.comp:47-78,218-315,451-489` | 28,672 B [M shaderstats] | 128 | 2 | 728.4 instr/step, 256 dot4, 121 VALU stage, 52.6 VALU raw, 104 dot/flush [M ISA §5] |
| down NVFP4 `RN=4,TK=32,RAW=0` | `gemm_mmq_v5.comp:31-43,264-278` | 15,360 B | 128 | 4 | 719 instr/step, 256 dot4, 192 FP flush [M] |
| dense v5 `RM=4,RN=8,TK=64` Q8_0/Q6_K | `gemm_mmq_v5.comp:31-36,228-263` | 26,112 / 28,672 B | 128 | 2 | 0.455 / 0.594 instr/MAC [M] |

Source-declared LDS for gate_up sums to 29,696 B while shaderstats reports 28,672 B (a 1,024-B
compiler saving, likely `Ws` dedup). **All savings below are subtracted from the shaderstats number**,
so the targets are conservative.

Rejected input premises, with math:

- **Unioning `RW` with `Wi`/`Xi`**: rejected. `RW` holds the *next* superblock's raw bytes while
  `Wi`/`Xi` of the current 32-K tile are still being read by `dots()`. Lifetimes overlap for the
  whole K loop; an overlay would need a new algorithm (expert-stationary with no live Wi between
  superblocks), not a declaration trick. No zero-risk LDS win here.
- **Single-buffering only `Wi`**: saves 4,096 B → 24,576 B, still > 21,333. Insufficient alone.
- **128-K `RW` chunk alone**: saves 6,144 B → 22,528 B, still > 21,333. Needs two more cuts (§2.2).
- **`sign_mask()` in 2 VALU ops**: a 2-op *mask-generation* identity exists (§3.1), but it is
  once-per-WG init work, not the 121 VALU/step problem. It cannot remove `apply_sign_mask4`.

---

## 2. gate_up IQ3 `RAW=1`: LDS ≤ 21,333 B while keeping cooperative staging

### 2.1 Plan A (recommended): 64-K (two-grid-group) raw records

An IQ3_XXS superblock is 98 B = `d` 2 B + `qs` 64 B (8 groups × 8 B) + `aux` 32 B (8 groups × 4 B)
(`dq.glsl:163-173`, `gemm_mmq.comp:68-78`). The shipped `RW` stages the whole 98 B per row padded to
`RWW=25` words (100 B): `128 × 25 × 4 = 12,800 B`.

Stage **two grid groups (64 K values) per raw record** instead:

```text
64-K record = 2 grid groups (ib64 = 0,1; ib = kb & 7, ib64 = ib & 1). Both source layouts store
  [qs 64 B (8 x 8 B)][aux 32 B (8 x 4 B)], so group ib is at qs+8*ib and aux+4*ib; the two groups of a
  record are NOT one contiguous 26/24-B source slice. raw_load() repacks them:
  canonical: d 2 B + qs[2*q .. 2*q+1] 16 B + aux[2*q .. 2*q+1] 8 B = 26 B
  SOA:       d 2 B (plane S) + 2 B pad + plane-A qs 16 B (offset q*16) + aux 8 B (offset 64+8*q) = 28 B
RWW64 = 7 words (28 B, odd for bank decorrelation)   // was 25 words
RW64  = TM x RWW64 x 4 = 128 x 7 x 4 = 3,584 B       // was 12,800 B; saves 9,216 B
LDS   = 28,672 - 9,216 = 19,456 B = 76 x 256 B (already 256-B aligned)
      -> 3 WGs/CU: 3 x 19,456 = 58,368 B <= 65,536 B, headroom 7,168 B [M arithmetic]
```

The 28-B SOA record (2-B pad after `d`) makes its local offsets identical to a `mis=2` canonical
record (`q0=4`), so one `stage()` decode path serves both. The 2-B pad is LDS-only; global bytes stay
26 B/record (104 B per 256-K superblock, +6 % vs 98 B).

- `RPS = ceil(TM × RWW / 256)`: 13 → 4 words/thread/load. Raw loads happen 4× per 256-K
  superblock instead of 1×: `4 × 4 = 16` word slots vs 13 → ~1.23× raw-loader issue
  (52.6 → ~60-65 VALU/step). No new global bytes: `4 × 26 = 104 B` vs 98 B per row (+6 %).
- Boundary commits 1 → 4 per 256-K (4× the shipped rate): with 64-value records the commit occurs
  every 2 TK=32 blocks (`(k0 & 63u) == 32u`), not every 8 (`(k0 & 255u) == 224u`). The double-
  buffered loop spends 3 barriers on a commit step and 1 otherwise, so mean barriers/step rises
  `1.25 → (4×1 + 4×3)/8 = 2.00` (**+0.75/step**, not the stated +0.5; commit rate is 4×). This is the
  price of the extra 50 % residency; it must be measured against the 6 wave32 waves/SIMD hiding
  **[G: A/B]**.

Concrete shader edits (all compile-time behind a new spec constant, e.g. `RAWCS=1`, constant_id 11
in `gemm_mmq.comp`; do not change the shipped ABI):

1. `const uint RWW = RAWCS != 0u ? 7u : 25u;` and `const uint SBB = 98u` unchanged. For SOA records
   use a record-local `APW64 = 6u` (6 plane dwords = 24 B); the shipped `APW=24u` copies the whole
   96-B plane and must not be used for records.
2. Change the API to **`raw_load(uint k0)`** (not `sb`): `sb = k0 >> 8u`, `q = (k0 >> 6u) & 3u`.
   `sb` alone cannot derive `q` (`gemm_mmq.comp:121-152`). For each row:
   * canonical: `row = g_wbase + (g_m0+r)*p.row_bytes`, `d_addr = row + sb*98u` — the superblock
     base; `d` is at byte 0 of the 98-B superblock, **not** at a per-quarter `+ q*26u + 2u`.
     `mis = (row + sb*98u) & 3u = 2u*(sb & 1u)` (row is 4-B aligned), `RMIS[r] = mis`. Copy
     `b16(row + sb*98u)` (i.e. `b16(d_addr)`, d) → record bytes `mis..mis+1`;
     4×`b32h(row + sb*98 + 2 + 16*q + 4*i)` (qs groups 2q,2q+1) → `mis+2..mis+17`;
     2×`b32h(row + sb*98 + 66 + 8*q + 4*i)` (aux) → `mis+18..mis+25`. Bytes before `mis` and
     word 6's high 2 B are don't-care (they are never read by `rb16/rb32`).
   * SOA: `d = b16(g_wbase + (g_m0+r)*(p.K>>8)*2 + sb*2)` → record bytes 0..1, bytes 2..3 zero;
     `asb = g_wbase + p.soa_a + ((g_m0+r)*(p.K>>8) + sb)*96`; copy 4×`U32(asb + 16*q + 4*i)` (qs)
     and 2×`U32(asb + 64 + 8*q + 4*i)` (aux) → record words 1..6 (bytes 4..27). `RMIS[r] = 0`.
   Evidence for the two-chunk source layout: `gemm_mmq.comp:283-303`, `mmv6_moe_dedup_body.glsl:225-235`.
   A contiguous `q*26` canonical slice or `q*24` SOA slice would read the wrong groups.
3. `stage()` IQ3 branch: `o = RMIS[r]`, **`q0 = SOA != 0u ? 4u : o + 2u`**,
   `ib64 = ib & 1u`, `aux = rb32(r, q0 + 16u + 4u*ib64)`,
   `qq = rb16(r, q0 + 8u*ib64 + 2u*l)`. The 2-group record places aux 16 B after qs, **not 64 B**
   as in the full 98-B path (`gemm_mmq.comp:290,301`); `q0+64+4*ib64` would be out of the 28-B
   record. All offsets are even and in 0..25/27, so `rb16/rb32` stay legal. The red-team's
   `q0 + 64 + 4*ib_local` is the full-superblock offset and does not apply to a 2-group record.
4. `d`, `aux`, `WT`, `SM` values are copied bit-for-bit; the only mapping change is record-local
   `ib64` and the `mis`-derived `q0`. Keep the per-32 scale `wsc = d*(0.5+float(aux>>28))*0.5`,
   sign selector `si = (aux >> (7*l)) & 127`, K order and flush points unchanged.
5. Loop: initial `raw_load(k0)` at `k0 = 0` and commit before the first stage. The `kb`-based
   spelling was the typo: the shipped sb-argument form is `raw_load(k0>>8u)`; the new API above
   takes `k0` directly and derives `sb = k0 >> 8u` inside `raw_load`, so pass `k0`, not `kb`.
   Prefetch record-sized:
   `if ((k0 & 63u) == 0u && k0 + 64u < end) raw_load(k0 + 64u)` (the shipped `k0+256u` would leave
   three records un-prefetched). Commit at `(k0 & 63u) == 32u && k0 + TK < end` in **both** BUF
   paths (BUF==1 used `(k0&255)==224`); after `raw_commit()` + barrier, `stage(k0+TK, nb)` reads
   the new record's `RMIS[r]` and `ib64` mapping. Keep `BUF=2` (Wi/Ws/Xi/Xs double-buffered) — the
   stage/dot overlap is why gate_up beats A256.
6. All barriers stay in wave-uniform control flow; keep the `wave_tok0` broadcast guard
   (`gemm_mmq.comp:418-420`) exactly as is (playbook §8.7, LOG L-020).

Correctness invariant **[G]**: `selftest --filter gemm_mmq` must be bit-identical for canonical rows
with `mis=0` and `mis=2` (sb parity), all four quarter indices `q=0..3`, and SOA fmt 9 — not just
within rel-L2.

### 2.2 Plan B (fallback if Plan A's extra barriers hurt): 128-K records + two small cuts

Two-grid-group records need no table changes. If the commit rate is the problem, use **four groups
per record (128 K)**: `d 2 + qs 32 + aux 16 = 50 B`, `RWW=13` (52 B), `RW=6,656 B`
(saves 6,144 B) → 22,528 B. Two further exact cuts:

- **Compress the sign tables**: `SM[256]` u32 (1,024 B) → packed sign words `SG[32]` u32 (128 B,
  four 8-bit `T_KSIGNS` words per u32) + `SM4[16]` u32 (64 B, one mask per 4-bit sign nibble):
  saves 832 B. Stage reads `signs = (SG[si>>2] >> (8*(si&3))) & 255`, then
  `SM4[signs & 15]` / `SM4[signs >> 4]`. Bit-identical **only if `si` stays the 7-bit sign-byte
  index 0..127** (`gemm_mmq.comp:304-307`); do not switch to a nibble index. Risk: 32-word `SG`
  has more LDS bank conflicts than 256-word `SM`; **[G]** check `lgkmcnt` and A/B. If conflicts
  appear, keep full `SM` and take the WT cut below instead.
- **Delete `RMIS[128]`** (512 B): compute the misalignment in `stage()` from the low address bits,
  `mis = (uint(g_wbase) + r * p.row_bytes + 2u * (sb & 1u)) & 3u` (`sb = k0 >> 8`, the 256-value
  superblock index; 98 mod 4 = 2, row_bytes 4-aligned; only low 32 bits matter for `& 3`). This
  formula is superblock-parity based and is correct **for the full 98-B superblock d**; do not
  substitute the record index alone. If this cut is combined with a repacked 64/128-K record, the
  `d` address is still the superblock base — **drop `+ q*26 + 2`**: `mis = (g_wbase + r*row_bytes +
  sb*98u) & 3u = 2u*(sb & 1u)` for every `q` (all four records). For `SOA=1`,
  `mis = 0`. This replaces one LDS read with ~2 VALU per half and removes the prefetch of `rmis`
  in `raw_load()`. Plan A keeps `RMIS[r]`; this cut belongs to Plan B only.

Result: `28,672 - 6,144 - 832 - 512 = 21,184 B`; rounds to 21,504 B, `3 × 21,504 = 64,512 ≤ 65,536`
→ 3 WGs/CU. Alternative if `SG` conflicts: `WT[384]` (1,536 B) → `WT4[64]` packed bytes
(256 B, extract with `>> (8*(idx&3))`), saving 768 B → 21,248 B, but +4 VALU/step; less attractive.

### 2.3 Plan C (last resort): single-buffered Wi + Xi + no RMIS

`Wi 8,192→4,096`, `Xi 4,096→2,048`, `Ws 1,024→512`, `Xs 512→256` = −6,912 B; plus RMIS −512 B
gives **21,248 B** (3 WG/CU). But stage(k0+TK) can no longer overlap `dots(k0)`; 121 VALU and
~12 LDS reads become exposed every step. Only try if both RAW plans lose on card. Do **not**
single-buffer only `Wi` (24,576 B, misses the target).

### 2.4 Why 121 VALU in `stage()` cannot be cut by a cheap bit trick

Decomposition **[M ISA §5.3]**: 121 VALU + 33 SALU + 3 VMEM + 12 LDS reads + 5 LDS writes per step.
Of the 121, only 12 are the four `apply_sign_mask4` calls (`xor`, `and`, `add` each); the rest is
address math, f16 unpack, scale multiply, and X staging.

- `rpre[RPS]` with `RPS=4` (`gemm_mmq.comp:117-118`; 64-K records: `ceil(128*7/256)=4`) is a
  per-thread **private** array (16 B/thread), not LDS. It does not change the 19,456-B figure but
  does raise VGPR/private pressure; keep it in the shaderstats spill/register gate (§6, gate 2).
- `apply_sign_mask4` cannot become 1 VALU. The exact two's-complement identity is
  `-g ≡ (g ^ 0xFF) + 1 (mod 256)` per byte, requiring xor + increment-mask + add. A pre-signed
  table would need `256 grid bytes × 16 sign nibbles × 4 B = 16 KiB`, which raises gate_up LDS
  from 28.7 KiB to ~43 KiB → 1 WG/CU; this is an explicit recorded dead end
  (`prefill_audit_gemm.md:479-480`, `deadends.md` 2026-11-28).
- Mask *generation* can be 2 VALU: `e = (s4 * 0x00204081u) & 0x01010101u` places each sign bit
  in the LSB of its byte; `m = e * 255u` is a third op. That only replaces ~8 once-per-WG init
  VALU × 16 entries; it does not touch the 121/step. `v_bfe` (GLSL `bitfieldExtract`) and
  `v_perm_b32` cannot replicate a 4-bit nibble into four 0xFF bytes in fewer ops than the multiply
  identity, and `v_perm` cannot synthesize arbitrary arithmetic.
- Keeping the LUT is cheaper than computing masks: one LDS read + 3 VALU per packed grid word vs
  2-3 VALU to build the mask **plus** the same 3 VALU to apply it.
- Removing `RMIS` (Plan B) removes one LDS read but adds ~2 VALU; net VALU is flat/slightly worse.
  **Honest conclusion [I]: no micro-arch edit takes 121 → <110 VALU.** The real levers are fewer
  `stage()` calls (expert-stationary reuse, TN128 — already refuted at +481 ms) or a byte-oracle
  driven i8 pre-unpack (`prefill_audit_gemm.md:291-309`). Do not promise a VALU breakthrough here;
  the occupancy win is the deliverable.
- The IQ3 flush (32 `cvt` + 32 `mul` + 31 `fma` + ~9 loop ALU = 104) is likewise fixed: one f32
  crossing per 32-weight block is required by the block scale `wsc`. Folding `ws*xs` into one
  multiply or using `fma(float(iacc)*ws, xs, acc)` is still 2 FP/output; no saving.

---

## 3. down NVFP4: why the flush is 192 FP, and what actually can change it

### 3.1 Exact model

Per TK=32 step, each thread owns `RM × RN = 8 × 4 = 32` outputs per 16-value half. NVFP4 has four
ue4m3 scales per 64 weights, i.e. **two scales per 32-K block**, so the integer chain must be
flushed twice (`gemm_mmq_v5.comp:264-278,402-431`; `dq.glsl:40-46,89-95`):

```text
per half:  32 v_cvt_f32_i32 + 32 v_mul_f32 (ws[i]*xs[j]) + 32 v_fma_f32 = 96 FP
per step:  2 × 96 = 192 FP beside 4 × 8 × 32 / 4 = 256 dot4  [M ISA §5.2]
```

General invariant: dots per half `= RM·RN·16/4 = 4·(RM·RN)`, outputs per half `= RM·RN`.
Therefore the flush is exactly **3 FP per output = 0.75 FP per dot**, independent of RM, RN, TK and
K-accumulation depth **[I]**. RN=8 (64×128) keeps `RM·RN=32` and cannot improve the ratio;
it also pads 48 % of token slots and was refuted at +481 ms on gate_up. Do not retry it as a flush fix.

The 32 `mul_f32` are an outer product `ws[i] (8 rows) × xs[j] (4 tokens)`: both factors vary,
so no hoisting. The 32 `cvt` are required by `v_dot4_i32_i8`'s i32 destination. Dual-issue cannot
remove instructions on gfx1030 (playbook §8.3: one VALU issue/clock/SIMD, no VOPD).

### 3.2 Scale-ratio / int32 pre-scaling — exactness analysis

ue4m3 scale is dyadic: `s = (8+m) · 2^(e-10)`, `m ∈ 0..7`. To accumulate both halves in one i32
chain you need `s1/s0` to be an integer after mapping into i8:

- Exact if `m1 == m0` and `|w| · 2^(e1-e0) ≤ 127`; with `|w| ≤ 12` this allows `e1-e0 ≤ 3`.
  Probability of equal mantissas ≈ 1/8 for random scales **[I]**; worst case needs a second flush
  anyway, so a shader branch would not remove the general 192-FP path.
- If mantissas differ, the ratio contains `(8+m1)/(8+m0)`, which is not representable by an i8
  multiplier on FP4 codes `{0,±1,±2,±3,±4,±6,±8,±12}` (×15 = 180 > 127). Integer pre-scaling is
  therefore **not generally exact**. Reject as a bit-exact micro-optimization.

### 3.3 Only viable flush halving (numeric change, not default)

A load-time repack to **one ue4m3 scale per 32 values** (drop two of the four scale bytes in the
existing 36 B/64-weight layout, keep unused bytes as spare) gives one flush per 32 K:
`96 FP per 256 dots` instead of 192, i.e. −96 of 719 instructions/step ≈ −13 % **[I]**.
It needs a new per-32 scale chosen over both halves and requantization of the weaker half's FP4
codes; that is **not bit-identical** and can change logits (FP4 magnitudes are a coarse grid).
Prerequisites, none of which are met today: a byte oracle against `dq.glsl` NVFP4 decode, short KL
(dKL ≤ 5e-4) and deep/top-1 gates. Do not bundle it with the occupancy work; it is a separate
quantization change with its own KL verdict.

**Recommendation:** no hardware-viable *exact* shader micro-fix for 192 FP exists. down already has
4 WG/CU and 8 waves/SIMD; keep it as-is. Spend the NVFP4 budget on the same stage-frequency levers
as gate_up (expert-stationary reuse) and on the uniform-scale experiment only behind a KL gate.

---

## 4. Dense Q8_0/Q6_K/Q4_K: LDS ≤ 21,333 B

### 4.1 Exact layout and the `TK` lever

v5 dense spec `[fmt,0,16,8,TK=64,...,RM=4]` → `TM=64, TN=128, NK=2, K4=16, BUF=2`
(`gemm_mmq_v5.comp:22-36,228-350`):

| array | TK=64 | formula |
|---|---:|---|
| `Wi` | 8,192 B | `2 × 16 × 64 × 4` |
| `Xi` | 16,384 B | `2 × 16 × 128 × 4` |
| `Ws` | 1,024 / 2,048 B | Q8_0 / Q6_K (`2 × NK × TM × 4`, 2 halves for Q6_K) |
| `Xs` | 2,048 B | `2 × NK × TN × 4` |
| Q4_K extras | 3,072 B | `Wm` 1,024 + `Xsum` 2,048 |

Measured: Q8_0 26,112 B, Q6_K 28,672 B. Set **TK=32** (`NK=1`, `K4=8`):

```text
Q8_0: 26,112 - (Wi 4,096 + Xi 8,192 + Ws 512 + Xs 1,024) = 12,288 B -> 4 WG/CU
Q6_K: 28,672 - (Wi 4,096 + Xi 8,192 + Ws 1,024 + Xs 1,024) = 14,336 B -> 4 WG/CU
Q4_K: 30,720 - 15,360 = 15,360 B -> 4 WG/CU
```

This is **bit-exact**: the K loop simply visits two 32-value blocks sequentially in the same order;
scale flush points, dot order and Q6_K half scales are unchanged (`gemm_mmq_v5.comp:402-431`,
`483-488`). Cost: 2× K iterations/barriers, but 8 waves/SIMD instead of 4 **[G: A/B at n=512/1024/2048]**.
`WSKIP` skips only `dots()`, never `stage()` (`gemm_mmq.comp:216-217`, `gemm_mmq_v5.comp:229`), so
empty-token waves pay doubled staging/barrier work at TK=32; include that in the A/B cost model
(not a correctness issue). The rewrite must preserve `stage32()`'s `kb = k0 >> 5` and per-format
`g4/hi/n/quarter` derivation (`gemm_mmq_v5.comp:228-278`): at TK=32, `stage(k0,b)` calls
`stage32(k0,b,0)` once (`gemm_mmq_v5.comp:348-350`); `blk32` remains the `NK=TK/32` index into
`Wi[b][8*blk32+...]` / `Ws[b][...]`. Do **not** collapse `kb` to `k0>>5` globally or drop `blk32`.

Host change is at `engine.rs:2656` in the current checkout (the earlier `2570-2572` reference is
stale): replace the automatic `tk = 64` with a strict opt-in arm and guard TK=32 **before**
selection, since `NK=TK/32` and `K4=TK/2` would otherwise index out of range:

```rust
let force32 = std::env::var("CHERRY_DENSE_TK32").map_or(false, |v| v == "1"); // exact "1" only
let tk = if force32 {
    if t.k() % 32 == 0 && (t.k() / ks) % 32 == 0 { 32 } else { 64 } // divisibility guard, no tail
} else if t.k() % 64 == 0 && (t.k() / ks) % 64 == 0 { 64 } else { 32 };
```

Dense `K = 2304 / 3072` and their split-K slices pass, but other callers may not; keep 64 as the
control and default TK=32 off until the quiet-card A/B passes **[G]**. Assert the computed LDS
≤ 16,384 B in the same build (Q8_0 12,288 / Q6_K 14,336 / Q4_K 15,360 B), per the 2026-11-25
`kernel-kb/deadends.md` tile-size incident (RADV permits OOB LDS and emits NaN rows).

### 4.2 Fallback if TK=32 loses: single-buffer `Xi` only

`Xi 16,384 → 8,192` gives Q8_0 19,456 B / Q6_K 20,480 B → 3 WGs/CU. `Wi` stays double-buffered,
so weight staging still overlaps dots; XQ loads are contiguous dwords (`stage_x_q`,
`gemm_mmq_v5.comp:152-189`) and are cheap to expose. This keeps the K-step count and barrier count
unchanged, at the price of serializing the activation stage. Do not single-buffer both operands:
it would lose the same overlap Plan C rejects for IQ3.

### 4.3 Rejected dense levers

- `RM=2` / `A256` row-tile changes: refuted (+54 ms gate_up) and risk row-tile/cap mismatch NaNs
  (`deadends.md` 2026-11-25, `spec_pf_roi15_16.md:5`). Not an occupancy substitute.
- `ivec4` LDS → `ds_read_b128`: zero b128 in final ISA today; gemm2 already proved the declaration
  alone fails (ISA §6, dead end 2026-11-28). Do not count it as an LDS saving.
- GLSL `f16vec4` staging: 0 packed ops and +5.7 % wall (dead end 2026-11-28); `v_dot2_f32_f16` via
  `VALVE` is not advertised on this device (ROI #18 finding). Excluded.

---

## 5. Ranked recommendation and projected effect

| rank | change | LDS B (from/to) | WG/CU | waves/SIMD | instruction delta/step | wall effect [I] |
|---:|---|---:|---:|---:|---|---|
| 1 | Dense `TK=64→32` | 26,112/28,672 → 12,288/14,336 | 2→4 | 4→8 | 0 (2× steps) | dense 195 → 150-175 ms |
| 2 | IQ3 64-K raw records | 28,672 → 19,456 | 2→3 | 4→6 | raw +~20-23 %, barriers +0.75/step (1.25→2.00) | gate_up 447 → 350-390 ms |
| 3 | Fallback IQ3 128-K + SG/SM4 + no RMIS | 28,672 → 21,184 | 2→3 | 4→6 | ~+5 VALU, +0.25 barrier/step (1.25→1.50) | same bracket as #2 |
| 4 | Fallback single-buffer Wi+Xi | 28,672 → 21,248 | 2→3 | 4→6 | +121 exposed VALU/step | likely neutral/worse; A/B only |
| 5 | NVFP4 uniform 32-value scale | unchanged | 4 | 8 | −96 FP (192→96) | down 175 → 150-165 ms **only if KL passes** |

The gate_up bracket is bounded by the hard ISA model: even removing every non-dot instruction gives
~290 ms (`prefill_audit_gemm.md:19-23`). A 3-WG/CU architectural change cannot beat that floor;
it can only close part of the 447 → 290 ms gap **[I]**. Do not advertise +50 % wall from +50 %
occupancy — at 0.711 instr/MAC the kernel is issue-bound and the gain is latency hiding, not issue
throughput.

---

## 6. Implementation map and mandatory gates

**Spec constants / toggles (opt-in, default off until A/B):**

- `gemm_mmq.comp`: `RAWCS` at constant_id 11 (0 = shipped 98-B RW; 1 = 64-K records; 2 = 128-K
  records + SG/SM4/no-RMIS; 3 = single-buffer Wi/Xi). The shader currently defines constant_ids
  0..10 (`gemm_mmq.comp:36-46`), so 11 is free. Host: `gemm_moe()`'s `gemm_mmq` spec array
  (`engine.rs:2845` in the current checkout; earlier `2761` is stale) currently has **11 entries**
  (constant_id 0..10, `SOA` at 10) and gains a **12th entry (constant_id 11)** — not an "11th
  entry"; gated by `CHERRY_MMQ_RAWCS` (strict `=1`/`=2`/`=3` parsing). `gemm_mmq_v5.comp` already
  uses constant_id 11 for `SOA` in a different shader; no conflict.
- `gemm_mmq_v5.comp`: dense `TK` already a spec (constant_id 4) at `engine.rs:2656`; gate the
  new 32 arm with exact `CHERRY_DENSE_TK32=1` and the `K % 32 == 0 && (K/ks) % 32 == 0` guard.
  No ABI change.
- No new buffers, no replay-key bit (env-static; bits 0..10 assigned at `engine.rs:655-670`, bits
  11..15 free — a future per-visit toggle must take bit 11, never reuse 10), no decode kernel
  change, zero extra VRAM.

**Gates, in order:**

1. `glslc -O --target-env=vulkan1.3` + `spirv-val` for every spec combo; no dynamically indexed
   private arrays (scratch), no 8-bit workgroup storage, no `f16` packed ops.
2. `RADV_DEBUG=shaders,shaderstats`: LDS ≤ 19,456 (Plan A) / ≤ 21,184 (Plan B) / ≤ 14,336 (dense
   Q6), 0 spills, VGPR ≤ 128, dot4 count unchanged (256/step for RN=4, 512 for dense), no scalar
   dot fallback. `rpre[RPS=4]` is 16 B/thread **private**, not LDS; check it in the same
   spill/register report. Verify actual 3/4 WG/CU residency, not just the LDS number (Plan A:
   3 × 19,456 = 58,368 ≤ 65,536 B).
3. `selftest --filter gemm_mmq`: 0 FAIL, 0 nonfinite. RAW record/table change must be bit-identical
   for `mis ∈ {0,2}`, all `q=0..3`, and SOA fmt 9; dense TK=32 must be bit-identical with `stage32`
   `kb`/`blk32` math intact. NVFP4 scale change (if attempted) needs its own byte oracle against
   `dq.glsl` plus short/deep KL and top-1.
4. Quiet-card A/B with separate processes or `AUX_NO_REPLAY=1`: interleaved medians at n=512/1024/
   2048, gate_up/down/dense `AUX_PROF` labels **and** end-to-end wall; in-process arm sweeps are
   invalid (dead end 2026-11-27, replay cache freezes arm 0).
5. Only after 1-4 pass: adopt as default, write `kernel-kb/records/...attempt01.md` with measured
   LDS/VGPR/ISA/latency and a `deadends.md` line for every losing arm.

---

## 7. Do-not-retry (already paid for)

- No RW/Wi/Xi LDS union: live ranges overlap by construction (§2).
- No 16 KiB pre-signed IQ LUT: 43 KiB LDS → 1 WG/CU; recorded dead end.
- No `RM=16,RN=4`, no TN128 default, no split-K, no chunk 4096 (dead ends 2026-11-28/29/30).
- No exact 1-VALU `apply_sign_mask4`, no "GLSL f16 will fuse to `v_dot2_f32_f16`" assumption.
- No timing-only tile adoption: RADV silently permits OOB LDS and produces NaN rows (2026-11-25).
- No `CHERRY_GEMM2_F16` default flip, no per-token `Xabs` prescale, no `WTf` constant table
  (`deadends.md` 2026-11-28; KL 14.5).
