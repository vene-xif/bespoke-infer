# Batch 3A — fast-track GEMM occupancy + Q5_K dot4 (CHERRY / gfx1030)

Unified implementation plan. Sources: `spec_pf_gemm_occupancy.md` (IQ3 raw records, occupancy
arithmetic), `spec_pf_dense_gemm.md` (dense TK/RN levers), `spec_pf_q5k_v5.md` (Q5_K dot4 arm),
plus red-team notes `rt1_pf_gemm_occ.md`, `audit_q5k_mmq.md`, `rt1_pf_dense_gemm.md` and
`rt2_pf_gemm_tier3.md`. Facts from those specs are **[M]**; arithmetic projections are **[I]**;
gates written below are **[G]**. Nothing here has been compiled or run on card.

Red-team revisions folded into this pass (read-only scratch update; no repo file touched):

1. **W1 is 128-K Plan B (`CHERRY_IQ3_RAW128`), not 64-K Plan A.** rt2 MAJ-3 inverts the spec's
   ranking: Plan B is strictly superior on commits (2 vs 4 per 256-K), prefetch (4-tile record vs
   1-tile record), VMEM loads (30 vs 52 with aligned dwords) and barriers (1.50 vs 2.00/step), at
   only +1,728 B LDS and still 3 WGs/CU. Plan A is rejected and never implemented; it gets a
   dead-end line rather than shipping.
2. **Dense grid fix** (rt1 MAJOR 1): `engine.rs:2688` (the red-team note says 2689; off by one in
   this checkout) computes `gy` with a hardcoded `128`. It must follow `rn`: `n.div_ceil(rn*16)`
   (`rn*16 = TN`, TY = 256/TX = 16). Changing only the v5 spec word would dispatch RN=4 tiles over
   a 128-token grid and drop half the tokens / read out of range.
3. **Selftest non-vacuity** (rt2 MAJ-4 in that file's numbering; the requested "MAJOR #6" item):
   `selftest.rs:147` hardcodes `tk_v5 = 64` for every dense case, so TK=32 is never dispatched.
   Selftest must dispatch **both TK=64 and TK=32 and RN=4** and gate `diffs == 0`, not just rel-L2.
   (rt2's literal MAJ-6 is the persist dispatch tail; that arm is not in Batch 3A.)

Line numbers re-verified against the current checkout: `engine.rs:2652-2657,2687-2688,2845`,
`selftest.rs:147,198-200,219`, `gemm_mmq.comp:63-78,117-160,274-308,434-448`.

Target tree: `bespoke-infer/cores/cherry-inkling2-vulkan/`. Base: the Tier 1 working tree **after** its commit
(Tier 1 owns replay bits 0–10: `engine.rs:735-750,5124-5182`). This batch is additive on top of it; do not
edit or re-resolve any Tier 1 hunk.

## 0. Deliverable and commit boundary

One clean commit adds **four independent opt-in arms**, all **default 0**, plus selftest fixtures, KB records
and LOG entries. No default flips, no numeric changes, no VRAM changes, no decode-kernel changes. Adoption of
any arm is a *later* commit gated by §7. If any gate fails, that arm stays default 0 and gets a `deadends.md`
line; the other three still land. The rejected 64-K Plan A also gets a `deadends.md` line in this commit.

Ground rule 0: open the three kernel-kb records (§8) **before** the first shader edit.

## 1. Toggle contract (single source of truth)

Add one boot-time helper in `engine.rs` next to `mmq_active()` and use it for all four names:

```rust
fn cfg01(name: &str) -> bool {                 // unset or "0"/"1" (trimmed); anything else panics
    std::env::var(name).map_or(false, |v| match v.trim() {
        "0" => false, "1" => true,
        other => panic!("{name} must be 0 or 1 (got {other})"),
    })
}
```

Cache per call site with `LazyLock<bool>` (same idiom as `mmq_active()`), so dispatch and `arms_for()` can
never disagree mid-process.

| env (strict) | default | exact scope | shader effect | replay bit |
|---|---|---|---|---|
| `CHERRY_IQ3_RAW128=1` | 0 | MoE IQ3_XXS gate_up **only**: `gemm_moe` v4 `gemm_mmq` call (`engine.rs:2845`), fmt 9, `RAW=1`, `RN=4`, `BUF=2`, canonical or SOA | `gemm_mmq.comp` constant_id 11 `RAWCS=2` → 128-K (4-grid-group) records, packed `SG[32]`/`SM4[16]`, no `RMIS` | 11 |
| `CHERRY_DENSE_TK32=1` | 0 | dense v5 only (`gemm_inner`, `engine.rs:2652-2657`) | `gemm_mmq_v5.comp` constant_id 4 `TK=32` (`NK=1`, `K4=8`) | 12 |
| `CHERRY_DENSE_RN4=1` | 0 | dense v5 only (`engine.rs:2657` + grid `:2687-2688`) | constant_id 3 `RN=4` (`TN=64`), `gy = n.div_ceil(rn*16)` | 13 |
| `CHERRY_MMQ_Q5K=1` | 0 | dense fmt 4 only, canonical, `mmq_active() && mmq_v5() && mmq_xq()` | routes fmt 4 from `gemm2` to existing `gemm_mmq_v5` spec; no new constant | 14 |

- The research spec's tentative name `CHERRY_MMQ_RAWCS` is **superseded** by `CHERRY_IQ3_RAW128`; no alias,
  and no `CHERRY_IQ3_RAW64` alias (Plan A is rejected).
- `RAWCS` is a shader *specialization constant* at id 11 of `gemm_mmq.comp`; `SOA` at id 11 of
  `gemm_mmq_v5.comp` is a different shader/pipeline. Replay bits 11–14 below are unrelated to those ids.
  Keep the spec's `RAWCS` enum: 0 = shipped 98-B record, 1 = 64-K Plan A (not implemented), 2 = 128-K Plan B,
  3 = single-buffer Wi/Xi (not implemented).
- `CHERRY_DENSE_TK32=0` keeps the shipped auto rule verbatim (`64` if `K%64==0 && K/ks%64==0`, else `32`).
  The toggle only forces 32; it never forces 64.

## 2. Replay-CB arm bits — no collisions

Occupied by Tier 1: bit 0 `router_fused` (also bit 8 for `spec==2 && runs1`), 1/2/4 ctrl, 4 `router_gemv1`,
5 `attn_fuse`, 6 `conv_kv_rope`, 7 `conv_rungrid`, 8 `qkvr_4row`, 9 `pf_no_kvq`, 10 `qsak_lds`.
`arms_for()` returns `u16`; bits 11–15 are free. Allocate:

```rust
const ARM_IQ3_RAW128: u16 = 1 << 11;
const ARM_DENSE_TK32: u16 = 1 << 12;
const ARM_DENSE_RN4: u16  = 1 << 13;
const ARM_MMQ_Q5K: u16    = 1 << 14;
// in arms_for(), after the Tier 1 clauses, before Ok(a):
if k.pf() && iq3_raw128() { a |= ARM_IQ3_RAW128; }
if k.pf() && dense_tk32() { a |= ARM_DENSE_TK32; }
if k.pf() && dense_rn4()  { a |= ARM_DENSE_RN4; }
if k.pf() && mmq_q5k()    { a |= ARM_MMQ_Q5K; }
```

Predicates are **conservative by design**: any prefill visit while a toggle is on gets the bit, even if that
particular tensor shape does not use the arm. A CB recorded under one pipe must never replay under another.
Toggles are process-static, so the bits are constant within a process; they still belong in the key because
the cache can outlive the arm selection. Key fields remain the existing `K`/bucket fields; **no key-field
changes**. Do not reuse bit 10 or any Tier 1 bit.

Cross-batch reservation: `spec_pf_roi15_16.md` proposes bits 14/15 for ROI #15/#16. This batch claims 14;
when that later batch lands, ROI #15 must take bit 15 and ROI #16 must use a distinct key field (or widen the
key to `u32`) — do not silently share bit 14. Bit 15 stays free here.

Replay regression gate **[G]**: with `CHERRY_CB_TRACE`, flip each of bits 11–14 independently (temporarily
force the bit in a scratch build) and confirm the previous CB is invalidated, not replayed.

## 3. W1 — `CHERRY_IQ3_RAW128` (28,672 → 21,184 B, 2 → 3 WGs/CU)

### 3.0 Why Plan B replaced Plan A [M/I]

Per 256-K superblock, per row (rt2 MAJ-3; `b32h()` is two 16-bit VMEM loads, `dq.glsl:38`):

| | shipped | Plan A 64-K (rejected) | Plan B 128-K (this arm) |
|---|---:|---:|---:|
| record payload / `RWW` | 98 B / 25 words | 26 B (+2 SOA pad) / 7 | **50 B / 13 words** |
| `RW` LDS | 12,800 B | 3,584 B | **6,656 B** |
| commits / 256-K | 1 | 4 | **2** |
| record tiles in flight | 7 | 1 | **4** (3 tiles of slack at commit) |
| VMEM loads, prescribed `b32h` | 25 | 52 | **50** |
| VMEM loads, aligned dwords + funnel shift | — | 36 | **30** (red-team budget; exact 26–27 by `sb` parity) |
| mean barriers/step | 1.25 | 2.00 | **1.50** |
| `RPS` private words/thread | 13 | 4 | **7** |

Plan B dominates Plan A on every measurable axis; its only cost is +1,728 B LDS, still inside 3 WGs/CU.
"4-tile prefetch" is the red-team shorthand for a 128-K = 4×TK record: load at `(k0&127)==0`, commit on the
4th tile (`(k0&127)==96`), so 96 K values (3 tiles) are actually in flight versus 1 tile for Plan A. Do not
implement Plan A; record rt2 MAJ-3's rejection in `deadends.md`.

### 3.1 Shader (`engine/shaders/gemm_mmq.comp`)

```glsl
layout(constant_id = 11) const uint RAWCS = 0u;  // 2 = 128-K four-grid-group records, IQ3 only
const bool RAW128 = RAWCS == 2u && FMT == FMT_IQ3_XXS && RAW != 0u && RN == 4u;
const uint SBB = 98u;
const uint RWW = RAW128 ? 13u : ((SBB + 2u + 3u) / 4u) | 1u;  // 52 B vs 100 B per row
const uint APW128 = 12u;  // SOA: 8 qs + 4 aux plane dwords; APW=24 copies the whole 96-B plane
shared uint RW[RAW != 0u ? TM * RWW : 1u];
shared uint RMIS[RAW128 ? 1u : TM];              // deleted for RAW128; measured LDS must show -512 B
shared uint SM [RAW128 ? 1u : 256u];             // replaced by SG/SM4 for RAW128
shared uint SG [RAW128 ? 32u : 1u];              // 4 T_KSIGNS bytes per word
shared uint SM4[RAW128 ? 16u : 1u];              // one pre-expanded mask per 4-bit sign nibble
// WT[384] unchanged (T_IQ3XXS 256 + T_KSIGNS 128); rb8/rb16/rb32 unchanged.
```

`RPS = RAW != 0 ? ceil(TM*RWW/256) : 1` becomes `ceil(128*13/256) = 7` words/thread (28 B private,
**−24 B/thread** vs the shipped 52 B — a saving, rt2 MIN-7). `rpre[7]` stays private, never LDS; check it
in the spill report.

1. `raw_load(uint k0)`: derive `sb = k0 >> 8u` and **`q = (k0 >> 7u) & 1u`** inside (which 128-K half of
   the 256-value superblock); `ib4 = kb & 3u` is derived in `stage()`. Update all three call sites.
   For each row `r`, `idx = g_t + 256u*s2` maps to `r = idx/RWW`, `j = idx - r*RWW`, guarded by
   `idx < TM*RWW && g_m0+r < p.M` as shipped.
   - **Canonical 128-K byte math (exact):** `a = g_wbase + (g_m0+r)*p.row_bytes + sb*98u` is the
     superblock base; `mis = a & 3u = 2u*(sb&1u)` (row_bytes is 4-aligned; `98 % 4 == 2`), independent of
     `q`; `a0 = a - mis`. The record's 13 words cover bytes 0..51:
     - `d`: source bytes `a+0..a+1` → record bytes **`mis..mis+1`** (no `+q*26+2`).
     - `qs`: 4 groups `4q+ib4`, source `a+2+32q+8*ib4` (16 B per group base, 8 B per group) → 32 contiguous
       bytes at `a+2+32q` → record bytes **`mis+2..mis+33`**.
     - `aux`: 4 groups `4q+ib4`, source `a+66+16q+4*ib4` → 16 contiguous bytes at `a+66+16q` → record
       bytes **`mis+34..mis+49`**. Max touched byte `mis+49 ≤ 51` = word 12 of 13; bytes before `mis` and
       above `mis+49` are don't-care.
    Prescribed loader: `b16(a)` for `d`, 8×`b32h(a+2+32q+8*ib4)` for qs, 4×`b32h(a+66+16q+4*ib4)` for
    aux = 25 VMEM loads/record × 2 records = 50/row/sb. **Use the aligned-dword repair** (exact counts):
    load `U32(a0)` (word 0, containing `d` at byte `mis`), the qs island's aligned dwords
    (`mis=2`: 8 from `a0+32q+4`; `mis=0`: 9 from `a0+32q`, word 0 shared when `q=0`), and 4 aux dwords from
    `a0+64+16q+(mis==2 ? 4 : 0)`; funnel-shift by `8*mis` into record words 1..12. That is 13 loads for
    `q=0` and 13 (`mis=2`) or 14 (`mis=0`) for `q=1` → **26–27/row/sb**; the red-team's 30 budget allows
    extra boundary dwords. Keep the `b32h` path only as the byte-level correctness oracle.
   - **SOA 128-K byte math (exact):** `d = b16(g_wbase + (g_m0+r)*(p.K>>8)*2 + sb*2)` → record bytes
     0..1; bytes 2..3 zero. `asb = g_wbase + p.soa_a + ((g_m0+r)*(p.K>>8) + sb)*96`; 8×`U32(asb + 32q +
     4*i)` (i=0..7) → record bytes 4..35 (qs 32 B); 4×`U32(asb + 64 + 16q + 4*i)` (i=0..3) → record
     bytes 36..51 (aux 16 B). `mis = 0`, `q0 = 4`, `APW128 = 12` (record word `j = 1..12` reads plane
     dword `j-1`; `APW=24` must never be used for a record). Note the 128-K strides are `32q` / `64+16q`,
     **not** the 64-K `16q` / `64+8q`. 13 loads/record = 26/row/sb.
   - `RAWCS == 0` keeps today's full 98-B / 100-B record byte-for-byte.
2. **Packed sign tables (bit-identical).** Init: 32 threads load `SG[t] = U32(p.tabs).v[T_KSIGNS+t]`
   (the same 32-bit word the shipped code uses at `gemm_mmq.comp:438`), and 16 threads set
   `SM4[t] = sign_mask4(t)` — the exact `sign_mask4` identity at `:104-107`, now indexed by a 4-bit
   nibble. `stage()` keeps the 7-bit `si = (aux >> (7*l)) & 127u` and reads
   `signs = (SG[si>>2] >> (8u*(si&3u))) & 255u`, then `SM4[signs & 15u]` and `SM4[signs >> 4u]`.
   Since `signs` is one byte, `signs>>4 == (signs>>4)&15`, so the 2 masks equal the shipped
   `SM[2*si]` / `SM[2*si+1]` exactly. **[G]** rt2 flags a possible bank-conflict regression from the small
   `SG[32]` table: measure `lgkmcnt`; if conflicts appear, keep full `SM` and instead pack `WT[384]`→`WT4[64]` (1,536→256 B,
   −768 B, LDS 21,248 B, +4 VALU/step).
3. `stage()` IQ3 branch: derive `sb = kb >> 3u`, `mis = SOA != 0u ? 0u : 2u*(sb&1u)` (no `RMIS` read),
   `q0 = SOA != 0u ? 4u : mis + 2u`, `ib4 = kb & 3u`. Then
   `aux = rb32(r, q0 + 32u + 4u*ib4)`, `qq = rb16(r, q0 + 8u*ib4 + 2u*l)`.
   Check max offsets: `rb32` at `q0+32+12 = mis+46`, reading bytes `mis+46..mis+47 ≤ 51` (word 12);
   `rb16` at `mis+2+24+6 = mis+32 ≤ 34` (word 8). All offsets even, so `rb16/rb32` stay legal.
   `q0+64+4*ib4` is the full-superblock offset and would read outside the 52-B record — never use it here.
   `d`, `wsc = d*(0.5+float(aux>>28))*0.5`, `si`, `WT`/mask application, per-32-K order and flush points
   are bit-for-bit unchanged.
4. Loop (both `BUF==1` and `BUF==2`): initial `raw_load(k0)` at `k0=kb`, `raw_commit()` before the first
   `stage`. Prefetch `if ((k0 & 127u)==0u && k0+128u<end) raw_load(k0+128u)`; commit at
   `(k0 & 127u)==96u && k0+TK<end`. After `raw_commit()`+barrier, `stage(k0+TK, nb)` derives the new
   `mis`/`q0` from its own `kb`. Keep `BUF=2`; all barriers stay wave-uniform; keep the `wave_tok0`
   broadcast guard (`gemm_mmq.comp:418-420`). 2 commits/sb vs 4 for Plan A; mean barriers 1.50/step vs
   2.00; ~+5 VALU/step (rt2 MAJ-3).

**LDS ledger [I]:** baseline shaderstats 28,672 B (declared sum 29,696 B incl. a 1,024-B compiler elision).
`RW` 12,800 → 6,656 (−6,144), `SM` 1,024 → 192 (−832), `RMIS` 512 → 0 (−512):
**28,672 − 7,488 = 21,184 B**, 149 B under the owner's 21,333-B conservative cap, 661 B under the strict
`65536/3 = 21,845` cap; `3×21,184 = 63,552 ≤ 65,536` (headroom 1,984 B). If RADV rounds LDS up to a
256-B granule: `ceil(21,184/256)=83 → 21,248 B`, `3×21,248 = 63,744 ≤ 65,536`, still ≤21,333 (85 B margin).
At 3 WGs/CU the VGPR ceiling is `floor(131072/(3*256)/8)*8 = 168`; the shipped 128 VGPR fits. Do not
promise +50 % wall from +50 % TLP: gate_up remains issue-bound (hard floor ≈290 ms).

### 3.2 Host

`iq3_raw128()` = `cfg01("CHERRY_IQ3_RAW128")`. Append a **12th** spec entry (constant_id 11) only at
`engine.rs:2845`: `[fmt,1,16,tn/16,32,1,wskip(),mmq_raw,ko,xq as u32,t.soa_flag(),2u]`. Leave
`engine.rs:2660` (dense v4, `RAW=0`) and the v5 MoE specs at `:2839/:2842` unchanged. `Gpu::pipe` keys on
the whole spec vector (`gpu.rs:424-442`), so 11- and 12-entry specs are distinct pipelines; no ABI or buffer
change. Guard `RAW128` in-shader on `RAW!=0 && RN==4` so every other v4 caller, including selftest, is
unaffected by the default constant. Never append the 12th entry with value 1 (that would select the
unimplemented Plan A layout).

## 4. W2 — `CHERRY_DENSE_TK32` + `CHERRY_DENSE_RN4` (dense v5 2 → 4 / 3 WGs/CU)

### 4.1 Host (`engine.rs:2652-2657,2687-2688`)

```rust
let want32 = dense_tk32();                       // CHERRY_DENSE_TK32, strict, default 0
let div32  = t.k() % 32 == 0 && (t.k() / ks) % 32 == 0;
let tk: u32 = if want32 && div32 { 32 }
              else if t.k() % 64 == 0 && (t.k() / ks) % 64 == 0 { 64 } else { 32 };
// want32 && !div32: one-time warning, no panic, no tail handling; TK stays 64/32 by the rule above.
let rn: u32 = if dense_rn4() { 4 } else { 8 };   // CHERRY_DENSE_RN4, strict, default 0
let tn: u32 = rn * 16;                           // TY = 256/TX = 16: RN=8 -> 128, RN=4 -> 64
self.mmq_pipe("gemm_mmq_v5", &[t.fmt, 0, 16, rn, tk, ks as u32, wskip(), 0, ko, xq as u32, 4])?;
...
let (gx, gy) = if mmq {
    (t.rows().div_ceil(if v5 { 64 } else { 128 }), self.n.div_ceil(if v5 { tn } else { 128 }))
} else { /* gemm2 branch unchanged: 128 or swizzled 128 */ };
```

**rt1 MAJOR 1 is mandatory here:** `engine.rs:2688` currently hardcodes `self.n.div_ceil(128)`. Both the
spec word (`:2657`, `8 -> rn`) **and** this grid expression must change together. A grid left at 128 with
RN=4 gives TN=64 tiles over 128-token rows → half the tokens are never dispatched / out-of-range reads.
The `mmq == false` (gemm2) branch and `gx` (`v5 ? 64 : 128`) stay unchanged.

No new spec constant, no new buffer. `RM=4` in both arms; **do not create `CHERRY_DENSE_A256`** (the MoE
A256 env stays untouched) and do not touch `mmq_a256()`/`moe_gu_a256()` (`engine.rs:680-690`).

### 4.2 Shader (`gemm_mmq_v5.comp`)

No syntax change needed to support either knob: `stage(k0,b)` already loops `q < NK` with
`stage32(k0+32*q,b,q)` (`:348-350`) and `dots()` already guards `if (RN > 4u) dots_jg(b,1u,q)` (`:483-488`),
epilogue `jg < RN/4` (`:584`). Preserve `kb = k0>>5` and per-format `g4/hi/n/quarter/blk32` derivation
(`:228-278`); never collapse `kb` to `k0>>5` globally or drop `blk32`. `WSKIP` keeps skipping only
`dots()`, never `stage()` — empty-token waves pay 2× staging at TK=32 (cost model, not correctness).

Bit-exactness **[I]**: TK=32 visits the same two 32-value blocks in the same order with the same flush
points; RN=4 keeps the same per-token dot order. Selftest must confirm `to_bits()` equality (§7.3).

### 4.3 Occupancy arithmetic (projections; shaderstats decides)

| arm | Q8_0 fmt2 | Q6_K fmt5 | Q4_K fmt3 | Q5_K fmt4 (W3) | WGs/CU |
|---|---:|---:|---:|---:|---:|
| shipped TK64/RN8 | 26,112 [M] | 28,672 [M] | 30,720 [M] | ≤30,744 declared | 2 |
| TK32/RN8 | 12,288 | 14,336 | 15,360 | 15,360 | **4** |
| TK64/RN4 | ≤18,456 | ≤19,480 | ≤20,504 | ≤20,504 | **3** |
| TK32/RN4 | ≤9,232 | ≤9,752 | ≤10,256 | ≤10,256 | **4** |

Budgets in the last two rows are declared-array arithmetic (incl. ~16–24 B singleton tables), not
measurements. Note `spec_pf_dense_gemm.md:103`'s "~21,472" for Q4_K/RN4 undercounts by ~1,024 B
(`Xi/Xs/Xsum` halving saves 10,240 B, not 9,264); budget ≤20,504 and gate on measured shaderstats.
The 3-WG/CU strict cap is 21,845 B (`65536/3`); the owner's conservative cap is 21,333 B. If measured
LDS lands in (21,333, 21,845], record it as 3 WGs/CU **only under the strict cap** and keep RN4 off for
that format unless ABBA shows a win. Dense TK=32 is not prefill-only (`gemm_inner` also serves
`AUX_PF_FAM=dense`, n=2..8) and is unkeyed: `AUX_NO_REPLAY=1` is mandatory in every sweep (§7).

## 5. W3 — `CHERRY_MMQ_Q5K` (fmt 4 off `gemm2`, onto v5 dot4)

### 5.1 Routing (`engine.rs`)

Do **not** add `4` to `mmq_fmt()` (`engine.rs:606-608` stays `matches!(fmt, 2|3|5|9|11)`): that would
route Q5_K into v4 `gemm_mmq`, which has no Q5_K arm. In `gemm_inner` (`:2639-2641`), extend the
predicate, not the format set:

```rust
let q5k = t.fmt == 4 && t.soa.is_none() && mmq_active() && mmq_v5() && mmq_xq() && mmq_q5k();
let mmq = mmq_on(t.fmt) || q5k;
let xq  = mmq && mmq_xq();
let v5  = mmq && mmq_v5();
```

`CHERRY_NO_MMQ_V5=1` or `CHERRY_MMQ_NO_XQ=1` disables the arm; XQ=0 stays out of scope. The v5 spec
word at `:2657` is unchanged: `[4, 0, 16, rn, tk, ks, wskip, 0, ko, 1, 4]`, grid `gx=rows/64`,
`gy=n/(rn*16)` (so W2's knobs compose with Q5_K). MoE, SoA and IQ3 paths untouched.

### 5.2 Shader (`gemm_mmq_v5.comp`)

Block = 176 B / 256 weights (8 groups `c=0..7`): `d` at +0, `dmin` +2, 6-bit `sc/mn` at +4..+15,
high-bit plane +16..+47 (bit `c` of byte `l`), low nibbles +48..+175 (byte `32*j + l`, nibble `hi`),
with `c=kb&7`, `j=c>>1`, `hi=c&1`.

1. Shared arrays (`:31-36`): `const bool MIN_TERM = FMT == FMT_Q4_K || FMT == FMT_Q5_K;` and widen only
   `Wm`/`Xsum` guards from `FMT == FMT_Q4_K` to `MIN_TERM`. **Do not set `HALF_SCALE`** for Q5_K (one
   scale per 32 values); `Ws[b][blk32][r]` is correct.
2. `stage32()` (`:290-301`): add `else if (FMT == FMT_Q5_K)` in the canonical `RAW==0` path:
   `c=kb&7; j=c>>1; hi=c&1; blk=row+uint64(kb>>3)*176u; d=f16_at(blk); dmin=f16_at(blk+2);
   scale_min_k4(c, blk+4u, sc, mn); wsc=d*sc; wmn=-dmin*mn;`
   `ql=blk+48u+32u*j+16u*hh; qh=blk+16u+16u*hh;` for `k4=0..3`:
   `wp[k4] = int(((U32(ql+4*k4).v[0] >> (4*hi)) & 0x0F0F0F0Fu)
                 | (((U32(qh+4*k4).v[0] >> c) & 0x01010101u) << 4u));`
   Common stores: `Wi[b][8*blk32+4*hh+k4][r]=wp[k4]`, `Ws[b][blk32][r]=wsc`,
   `if (MIN_TERM && hh==0u) Wm[b][blk32*TM+r]=wmn`. `hh == hi` for the lane owning `(kb,hh)`.
3. X staging (`:172,186,222`): widen the three `FMT == FMT_Q4_K` guards to `MIN_TERM`; XQ=1 stores
   `Xsum[b][tok] = F32(xb+36)` (f32 `sum(x)` of the 40-B Q8_1 block).
4. Dots (`:397-401,474-479`): widen the two guards to `MIN_TERM`; Q5_K takes the non-`HALF_SCALE`
   8-dword loop, then `g_acc += float(iacc)*(ws*xs)` and `g_acc += wm*xsum` **in that order** (no
   pre-subtraction, no reassociation).

Decode identity **[I]**: `q ∈ [0,31]` (bit 5 never set) and Q8_1 `x ∈ [-127,127]`, so each of 8 packed
products is ≤3,937 and `|dot| ≤ 31,496`; a K=3072 row (`96 groups × 8 dots`) stays `<1.3e7`, far inside
i32. No `+0x80` bias, no mixed signedness, min term stays f32. Staged integers are exactly the
`dq.glsl:106-120/381-396` decode terms; only f32 accumulation order can differ.

## 6. Orthogonality / composition

- W1 touches only v4 MoE IQ3 gate_up; W2/W3 touch only dense v5; W3 only changes *routing* for fmt 4.
  All four bits in §2 are distinct; all four toggles are independent and default 0.
- Composition is intentional and must be selftest-covered: `TK32 × RN4` = 4 dense spec combos, each with
  fmt 2/3/5 and (when `CHERRY_MMQ_Q5K=1`) fmt 4; `RAW128` composes with neither (its spec constant is
  guarded by `RAW!=0 && RN==4` and host-appended only at the MoE gate_up site). `RAW128` and `TK32/RN4`
  must still be A/B'd together in the `all` arm to catch key/dispatch interactions.
- No new buffers, no VRAM growth, no shared replay bit, no decode path change. Rejected levers stay rejected:
  Plan A 64-K records (rt2 MAJ-3), RW/Wi/Xi LDS union, 16 KiB pre-signed IQ LUT, single-buffer-only Wi,
  RM=16 / TN128 dense, declaration-only `ds_read_b128`, packed-f16 staging, uniform NVFP4 scale without KL,
  1-VALU sign-mask tricks, timing-only tile adoption (see §3/§7 of the three specs).

## 7. Verification ladder (run in this order; every gate is mandatory)

Static gates, before any card run:

1. `glslc -O --target-env=vulkan1.3 -Ishaders shaders/gemm_mmq.comp` and `shaders/gemm_mmq_v5.comp`,
   each + `spirv-val --target-env vulkan1.3 --scalar-block-layout`; `cargo build --release
   -p cherry-inkling2-vulkan` 0 warnings. Reject scratch stores, dynamically indexed private arrays,
   8-bit workgroup storage, packed-f16 ops. `spirv-dis`: one `OpSDot` per Q5_K body, no scalar dot fallback.
2. `RADV_DEBUG=shaders,shaderstats` per specialization; record LDS/VGPR/ScratchSize/spills and compute
   residency `min(floor(65536/LDS), floor(65536/(VGPR*256)))`. Accept only:
   RAW128 LDS ≤21,184 B (**21,248 B if 256-B rounding is reported**, owner cap 21,333 B, strict cap
   21,845 B), VGPR ≤168 at 3 WGs/CU; TK32/RN8 ≤16,384 B; TK64/RN4 ≤21,333 B; TK32/RN4 ≤16,384 B;
   Q5_K ≤32,768 B at TK64/RN8; dense arms VGPR ≤128 to keep 4 WGs/CU (4×256×128 = 131,072 exactly,
   rt2 MIN-5). All arms: ScratchSize 0, no spills; dot4/step unchanged (IQ3 gate_up 256; dense 512 at
   RN8, 256 at RN4; normalise per 32 K at TK=32, rt2 MIN-6). Check `rpre[7]` (RAW128) in the register
   report and `lgkmcnt` for `SG[32]` bank conflicts. Verify **actual** 3/4 WGs/CU residency, not just the
   declared number — RADV permits OOB LDS and emits NaNs (2026-11-25 `deadends.md`).

Correctness gates:

3. `selftest` (empty filter) 0 FAIL, 0 nonfinite. Fix and extend `selftest.rs` **before** trusting any
   bit-exactness claim:
   - **Non-vacuous TK/RN matrix (rt2 MAJ-4, rt1 MINOR 10):** delete the single `tk_v5` constant at
     `selftest.rs:147`. Dense v5 cases must run a 2×2 matrix `TK ∈ {64,32} × RN ∈ {8,4}` (fmt 2/3/5,
     plus fmt 4 when `CHERRY_MMQ_Q5K=1`); A256 keeps TK=64, MoE keeps TK=32. Put `tk`/`rn` in the case
     tuple, use them in `spec[4]`/`spec[3]`, and `ensure!(tk32_seen && rn4_seen, ...)` so the matrix
     cannot silently collapse to one case again. Update the comment at `:143-146` (it currently claims
     all dense v5 runs TK=64). The log at `:219` must print the per-pipe `tk`/`rn` actually dispatched,
     not the old `tk_v5`.
   - Mirror the grid fix: `selftest.rs:198-200` uses `gy = nb.div_ceil(128)`; change to
     `gy = nb.div_ceil(if v5 { rn*16 } else { 128 })`, `gx` stays `rows.div_ceil(if v5 {64} else {128})`.
     Without this, the new RN=4 arm drops tokens exactly as `engine.rs:2688` would.
   - **Bit gates, not rel-L2 only:** `:210/:217/:229` compute `diffs` only at the A256 site and do not
     gate it (`ok = bad==0 && rel<=1e-2`). Add `to_bits()` equality `diffs == 0` to the `ok` predicate
     for every dense v5 case vs the TK64/RN8 control, and for RAW128 vs the shipped IQ3 twin.
     A misdecoded sign nibble can hide under 1–2.5 % rel-L2.
   - RAW128 canonical twin: 12-entry spec `[9,1,16,4,32,1,1,1,0,0,0,2]` (index 10 = SOA=0, index 11 =
     RAWCS=2); all other gemm_mmq specs stay 10/11 entries with RAWCS defaulting to 0. Require `to_bits()`
     equality with the shipped twin for both sb parities (`mis∈{0,2}`), both `q∈{0,1}` (the two 128-K
     halves), `ib4=0..3` and both `h` halves. `soa_check` arm `"mmq4 RAW1 RAW128"` with base
     `[9,0,16,4,32,1,1,1,0,0,0,2]`, set `spec_soa[10]=1` (do **not** push a 13th entry — existing code
     appends SOA at index 10); require 0 bit-differences canonical vs SoA. Assert `spec.len()==12` for
     these arms: `pipe()` maps `spec[i] → constant_id i` (`gpu.rs:436-439`), so a missing entry silently
     runs `RAWCS=0` while the log claims RAW128. The existing selftest's one-item-per-expert layout is
     sufficient for record content but proves nothing about `ecnt>1`; do not claim otherwise.
   - Dense matrix row `(4u32,false,0u32,8u32,4u32)` for `gemm_mmq_check`; skip the v4 `gemm_mmq` pipes for
     fmt 4 (v4 has no Q5_K arm); keep `y_v5` vs `y_ref` and `y_v5w` vs `y_v5` at `rel L2 ≤ 1e-2` in
     addition to the new bit gate.
   - New filter `q5k_dot4`: CPU mirror `q5k_dot4_ref` over `+48` nibbles + `+16` bit-plane + Q4_K-style
     6-bit `sc/mn` + Q8_1 `dx/sum`, fixtures `(k,m) = (2304,3072),(2304,2304),(3072,1024),(2304,512)`,
     dispatch TK64 and TK32 twins, gate `relL2 < 1e-6`, 0 nonfinite, rows 0..31 and m-32..m; verify the
     CPU decode against `gguf_dequant::dequant(GgmlType::Q5_K, ...)` at 1e-6. Register in `run()`.
4. `spec-check --widths 0,1,3,7` at short and 32k: 0 mismatches under all four toggles (and with Q5_K on).
   Decode is untouched; any mismatch means a wrong routing/key, not a tolerated numeric difference.

Quiet-card timing gates (single owner, `flock /tmp/cherry-inkling2-gpu.lock`, service stopped/restarted by
the gate script; fresh process per arm + `AUX_NO_REPLAY=1` in **both** arms — in-process sweeps are invalid):

5. Set `GATE=/home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/pf_bench_gate.sh`,
   `BIN=target/release/cherry-inkling2-vulkan`, and
   `OFF='AUX_NO_REPLAY=1 CHERRY_IQ3_RAW128=0 CHERRY_DENSE_TK32=0 CHERRY_DENSE_RN4=0 CHERRY_MMQ_Q5K=0'`.
   Run these five ABBAs **sequentially** (each takes the GPU lock):
   ```bash
   bash "$GATE" ab "$BIN" base "$OFF" raw128 "$OFF CHERRY_IQ3_RAW128=1"
   bash "$GATE" ab "$BIN" base "$OFF" tk32  "$OFF CHERRY_DENSE_TK32=1"
   bash "$GATE" ab "$BIN" base "$OFF" rn4   "$OFF CHERRY_DENSE_RN4=1"
   bash "$GATE" ab "$BIN" base "$OFF" q5k   "$OFF CHERRY_MMQ_Q5K=1"
   bash "$GATE" ab "$BIN" base "$OFF" all   "$OFF CHERRY_IQ3_RAW128=1 CHERRY_DENSE_TK32=1 CHERRY_DENSE_RN4=1 CHERRY_MMQ_Q5K=1"
   ```
   Each ABBA is A,B,B,A at 4096 tokens, `--chunk 2048 --last-only`, and prints wall ms, tok/s,
   4 logit sha256, 2 KL(A‖B), plus one `AUX_PROF=1` B-arm label table.
   For n=512/1024, use a scratch copy of `GATE` with `--chunk 2048` changed to `--chunk N` (do not edit
   the repo or the original gate script) and repeat the relevant ABBAs.
6. Q5_K numeric gate: `bash "$GATE" kl "$BIN" 'AUX_NO_REPLAY=1 CHERRY_MMQ_Q5K=1'` vs the f32 reference
   (`engine/SPEC.md:224`): mean KL ≤ 2× reference self-noise, top-1 ≥ 96 %, NLL delta ≤ 0.02, 0 non-finite.
7. Adoption criteria:
   - RAW128 / TK32 / RN4 are bit-exact **[I]** → require identical logit sha256 across A1/A2/B1/B2;
     any difference rejects regardless of speed. Require B faster than A on both repeats at n=2048,
     target-bucket `AUX_PROF` ms down (gate_up for RAW128, dense gate/q/o/k/v for W2), and no other label
     regression outside 2× the A1-vs-A2 spread. Check n=512/1024 for regressions.
   - Q5_K is a numeric path change → use the KL gate (6) and wall win; no sha requirement.
   - `all` arm must not regress any single-arm win; if it does, keep each toggle independently off by
     default and record the interaction in `deadends.md`. Report per-dispatch `AUX_PROF` tail spread
     (p99/median) alongside the mean so a wave-tail regression is not hidden (rt2 MAJ-6's lesson for the
     persist arm applies to any low-wave-count arm, including RAW128 at 6 waves/SIMD).
   - Only after all gates pass may a **follow-up** commit flip defaults. Nothing flips in this commit.

## 8. Records and sign-off (ground rule 0 / 4)

Open before editing, fill every header field (`task/platform/stage/state/action/compiled/correct/
tolerance/latency_ms/speedup_vs_baseline/verifier/verdict`):

- `kernel-kb/records/2026-12-01_iq3-raw128-planB_attempt01.md`
- `kernel-kb/records/2026-12-01_dense-tk32-rn4_attempt01.md`
- `kernel-kb/records/2026-12-01_mmq-q5k-attempt01.md`

Each gets one `kernel-kb/index.md` line; losing arms get `deadends.md` lines
(`<date> | gfx1030 | <op> | <failed> | <why> | <do not retry if>`). Add a dead-end line for Plan A 64-K
records here too: rejected by rt2 MAJ-3 before implementation — 4 commits vs 2, 1 tile of prefetch vs 3–4,
52 vs 30 VMEM loads/row/sb, 2.00 vs 1.50 barriers/step, strictly dominated by Plan B at +1,728 B LDS.
Add measured LDS/VGPR/ISA/wall deltas and the exact verifier commands to `engine/LOG.md`. No speedup claim
without a measured baseline; use `unknown` until the ABBA runs. Final sign-off: static → selftest →
spec-check → quiet-card ABBA → KB/LOG/ledger → optional default flip in a separate commit.

## 9. Rollback

Each arm is one env bit and one shader specialization path. To disable: set the toggle to 0 (replay bit
clears with it) and keep the code — no partial removal. If a shader path is rejected entirely, remove its
branch and spec entry together so no dead specialization remains; append the dead-end line in the same
commit. All four defaults remain 0 until §7 sign-off.
