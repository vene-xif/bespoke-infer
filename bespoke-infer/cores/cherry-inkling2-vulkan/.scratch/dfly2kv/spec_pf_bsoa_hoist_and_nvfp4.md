# SPEC — two zero-quality-loss Vulkan wins: BSOA address hoist + tile64 NVFP4 down

Core: `bespoke-infer/cores/cherry-inkling2-vulkan`. Read-only spec (2026-12-02); no repo edits or GPU runs performed here. Prefill figures supplied by caller: untiled BSOA 481 ms vs tile64 BSOA 501 ms (~+20 ms). All file/line references are the current tree (`git` HEAD `929a0a1`).

## 0. Ground rules

- Both changes must be bit-identical on every oracle (selftest `bsoa`, `soa`, `gemm_mmq`, `moe_dedup`, `--spec-check`, KL/top-1); speed is accepted only after correctness.
- Both are in-place byte permutations: `expert_bytes` and total VRAM stay exactly canonical. No twin tensor, no padding, no replay-key reuse.
- Keep env toggles strict 0/1, default 0, and fail boot closed when any reader lacks the layout.

---

## 1. Hoist tile64 BSOA address math out of `bsoa_load` (gu prefill)

### 1.1 Current math (`engine/shaders/gemm_mmq_gu_q8.comp:395-422`)

`bsoa_load(k0, out qd, aux, dd)` is called once per K step inside the K loop (`main` L687-701; call at L695 with `k0 + 2*TK`), plus prologue calls L674/L682. K/TK = 2304/32 = 72 steps per workgroup, 256 threads/WG, all calls redo:

| line | expression | class |
|---|---|---|
| 396 | `uint t = gl_LocalInvocationID.x` | duplicate of global `g_t` (set L598) |
| 397 | `r = t & (TM - 1u)`, `h = t / TM` (TM=128) | thread-invariant over K; `h` also recomputed in `bsoa_decode_w` L427 |
| 398 | `kb = k0 >> 5u`, `ib = kb & 7u`, `sb = kb >> 3u` | per-K; `bi = sb*8 + ib` (L402) is **exactly `kb`** — multiply+add redundant |
| 399 | `wrow = row_addr(r)` (L111: `g_m0 + (r < 64 ? r : p.M + r - 64)`) | loop-invariant: `g_m0` (L597) and `p.M` fixed per WG |
| 400 | `dmp = p.K >> 8u` | loop-invariant push load |
| 401 | `tile = wrow >> 6u`, `rt = wrow & 63u` | loop-invariant |
| 402 | `bi = sb*8 + ib` | == `kb` |
| 405 | `didx = (tile*dmp + sb)*64 + rt` | invariant part `(tile*dmp)*64 + rt`; only `sb*64` varies |
| 406 | `qidx = ((tile*dmp*8 + bi)*2 + h)*64 + rt` | = `tile*dmp*1024 + h*64 + rt + bi*128` |
| 407 | `aidx = (tile*dmp*8 + bi)*64 + rt` | = `tile*dmp*512 + rt + bi*64` |
| 408-421 | `uint64_t(idx)` widening, `g_wbase + p.soa_a/b + ...` 64-bit adds, 3 loads | per-K; `p.soa_a/b`, `g_wbase` invariant |

This is ~10-12 integer ops + one compare/select + two push loads + three 64-bit address chains per thread per step, all loop-invariant except `sb`/`bi`. The untiled layout had no `tile`/`rt`/`dmp` multiply chain, so this is the concrete ALU candidate for the +20 ms. (If the A/B recovers only part of it, the remainder is memory-side: tile64 changes the d/q/aux access footprint; do not claim the whole delta from ALU alone.)

### 1.2 Change (one shader, no host/push change)

1. Add globals next to `g_wbase` at `gemm_mmq_gu_q8.comp:100-103`:
   `uint g_r, g_h; uint64_t g_dbase, g_qbase, g_abase;`
2. In `main()`'s `SOA == 2u` arm (L667-686), before the first `bsoa_load` at L674, compute once per thread (all are uniform-per-lane, not subgroup-uniform, so keep them per-thread):
   ```glsl
   g_r = g_t & (TM - 1u);
   g_h = g_t / TM;
   uint wrow = row_addr(g_r);
   uint dmp = p.K >> 8u;
   uint tile = wrow >> 6u, rt = wrow & 63u;
   uint qw = FMT == FMT_IQ2_XXS ? 2u : 4u;
   uint aw = FMT == FMT_IQ2_XS ? 1u : FMT == FMT_IQ2_S ? 2u : 4u;
   g_dbase = g_wbase + uint64_t((tile * dmp * 64u + rt) * 2u);
   g_qbase = g_wbase + uint64_t(p.soa_a) + uint64_t((tile * dmp * 1024u + g_h * 64u + rt) * qw);
   g_abase = g_wbase + uint64_t(p.soa_b) + uint64_t((tile * dmp * 512u + rt) * aw);
   ```
3. Reduce `bsoa_load` L395-421 to the per-K term only:
   ```glsl
   uint kb = k0 >> 5u, sb = kb >> 3u;   // delete L396-397, L399-402
   dd  = uint(U16(g_dbase + uint64_t(sb * 128u)).v[0]);          // d: 64 u16 per sb = 128 B
   qd  = ... U16/U32(g_qbase + uint64_t(kb * 128u * qw)) ...;    // q: 128 elements per bi
   aux = ... U8/U16/U32(g_abase + uint64_t(kb * 64u * aw)) ...;  // aux: 64 elements per bi
   ```
   Keep the four format-specific widths and load helpers exactly as L409-420 (`qw`: 2 for fmt 6, else 4; `aw`: 4 fmt 6/9, 1 fmt 7, 2 fmt 8).
4. Optional, same rationale: `bsoa_decode_w` L426-427 uses `g_r`/`g_h` instead of recomputing `t`, `r`, `h`. No ABI, barrier, or LDS change; `BUF`, `TK`, and the one-barrier-per-TK structure at L667-701 stay untouched.
5. Correctness: bases are rebuilt for every WG (per `g_m0`/`g_t`), and the SITU up-half rows use `row_addr(r) = g_m0 + p.M + r - 64`, so `tile` may be the up-half tile; the formulas must use the computed `tile`, never `m0 >> 6`.

### 1.3 Selftest `controls` print — verified, no fix needed

`engine/src/selftest.rs` (not a `tests/` directory):

- L1118-1121: `(d1,_z1,f1) = count(&a,&n1,1)` etc.; `ok_c = d1 > 0 && d2 > 0 && dm > 0 && f1 && f2 && fm` — true when all three negative controls differ with finite nonzero output.
- L1122: `fails += !ok_c as usize`.
- L1123-1124: eprintln `... controls situ{situ}: ...` ends `if ok_c { "ok" } else { "FAIL" }`.
- L968: `bsoa: { if fails == 0 { "PASS" } else { "FAIL" } }`; L2386: `ensure!(fails == 0, "{fails} kernel checks failed")`.

All four polarities are correct in the current tree (verified raw; introduced in `929a0a1`). **Do not touch.** If a working copy shows `if !ok_c { "ok" } else { "FAIL" }` or `fails += ok_c as usize` — that is the inverted summary referred to — restore the exact expressions above. The historical rt3 NO-GO was a *non-vacuous mutation* bug (one byte swapped instead of `qw` bytes), already fixed at L1001-1019; do not reintroduce it.

### 1.4 Verification (part 1)

- `glslc -O --target-env=vulkan1.3 -Iengine/shaders` + `spirv-val` for all 99 shaders; shaderstats: no new VGPR/spill regression on fmt 6/7/8/9 BSOA (existing ≤128 VGPR, 0 spills).
- `selftest --filter bsoa`: 0 FAIL, `bsoa: PASS`, 0 bit-diffs / 0 byte-diffs, controls `ok` with `d1,d2,dm > 0`.
- ABBA 4096-token prefill, quiet card, fixed power limit: accept only if prefill ≥ ~481 ms side wins by >10 ms with no other tag >1 ms; if flat, keep the simpler tree and close this item as measurement-limited.

---

## 2. Tile64 NVFP4 down BSOA (`fmt 11`) — 0 extra VRAM, zero decode regression

### 2.1 Layout (supersedes `spec_pf_moe_iq2_nvfp4_bsoa.md` §2/§8.1, which are **row-major**, not tile64)

`K=1152`, `rows=M=2304`, `nb = K/32 = 36`, `tiles = rows/64 = 36`; `wrow = g_m0 + r`, `tile = wrow >> 6`, `rt = wrow & 63`; `bi = kb = k0 >> 5` (32-weight group index, 0..35), `h ∈ {0,1}`, `s = 2*(bi&1) + h`.

```
values @ soa_a = 0        uvec2 [tile][bi][h][64]   qidx = ((tile*36u + bi)*2u + h)*64u + rt   (8 B each)
scales @ soa_b = 1_327_104  u16 [tile][bi][64]       sidx = (tile*36u + bi)*64u + rt           (2 B each)
total = rows*36*18 = 1_492_992 B = canonical 36*(1152/64)*2304  (no padding)
```

Repack (per expert, `b64 = 0..17`, `p = src[(row*(K/64) + b64)*36]`; `j = 2*(bi&1)+h`, `qidx = 2*bi+h = 4*b64+j`):
```rust
dst[a + (((tile*nb + (2*bi + h))*64 + rt) * 8) .. +8].copy_from_slice(&p[4+8*j .. 12+8*j]);
dst[b + (((tile*nb + bi)*64 + rt) * 2) .. +2].copy_from_slice(&p[0..2]);
dst[b + (((tile*nb + bi)*64 + rt) * 2 + 2) .. +2].copy_from_slice(&p[2..4]);
```
Same byte multiset, so `to_bits` parity is achievable in all readers.

### 2.2 Exact touchpoints

**`engine/src/model.rs`** (current plan/repack only covers fmt 6/7/8/9; `soa_layout_block` L301-318 rejects `1152 % 256 == 128`, `ggml_block_bytes` L186-194 has no fmt 11):
- L186-194 / L203-237: do **not** widen the row-major `ggml_block_bytes`/`soa_layout`/`soa_plan` (would wrongly enable row-major SoA for down). Add a separate `soa_plan_b_dn` (fmt 11, `k%64==0`, `rows%64==0`, `total == 36*(k/64)*rows`, `Soa { a:0, b: rows*(k/32)*16, c: SOA_BLOCK }`).
- L333-339 `repack_expert_bsoa`: add `11 => repack_expert_bsoa_nvfp4(...)` with §2.1 loops.
- L408-420 `soa_repack_b`: dispatch the fmt-11 plan/repacker without changing the gate_up path.
- L487-502 `layout_of`: currently early-returns for anything but `.ffn_gate_up_exps.weight` and only checks the two gate_up toggles; extend to `.ffn_down_exps.weight` with a strict `CHERRY_DN_BSOA` (0/1 default 0, refuse `AUX_EMU=1`, mirrored from `gate_up_bsoa_on` L422-446), fmt 11, fail-closed on non-repackable shape.
- L540-544 `upload_card`: `soa_repack_b` call must select the down repacker for `SOA_BLOCK` + fmt 11; plan sizing L518-527 already uses `eb*nexp` and stays at canonical size.
- Tests L587-740: add plan/repack-permutation/`soa.c == SOA_BLOCK` checks for `[1152,2304,1]` and tile64 byte assertions for fmt 11 (extend `bsoa_planes_are_tile64_for_all_formats` L658-715 with a down-specific case; do not fold fmt 11 into the gate_up loop, whose block sizes differ).

**`engine/shaders/gemm_mmq_v5.comp`** (prefill; `SOA` is spec word 11, push already carries `soa_a/b/c` at L75):
- L281-295 `stage32` NVFP4 branch: add `SOA == 2u && FMT == FMT_NVFP4` case before the canonical `blk_row` path. Keep the exact decode tree L288-294 (`UE4M3[...]`, `fp4_packed4`, `Wi[b][8*blk32 + 4*h + 0..3]`, `Ws[b][2*blk32+h]`) and the `r < TM && g_m0 + r < p.M` guard (L284). Replace only the *addresses*:
  ```glsl
  uint r = t >> 1u, h = t & 1u, kb = k0 >> 5u;
  uint wrow = g_m0 + r, tile = wrow >> 6u, rt = wrow & 63u, nb = p.K >> 5u;
  uint qidx = ((tile*nb + kb)*2u + h)*64u + rt;
  uint sidx = (tile*nb + kb)*64u + rt;
  uvec2 xv = U64v(g_wbase + uint64_t(p.soa_a) + uint64_t(qidx)*8ul).v[0];
  uint  sc = uint(U16(g_wbase + uint64_t(p.soa_b) + uint64_t(sidx)*2ul).v[0]);
  ```
  (`2*kb+h` is the canonical `s = 2*(kb&1)+h` at the repacked address; TK=64 keeps `Ws` slots `2*blk32+h` distinct.)
- L398-400 `stage()` / L640-649 RAW=0 loop: unchanged structure; prefetch/1-barrier-per-TK stays.
- Hoist `tile/rt` per thread here too (same class as part 1): they depend only on `g_m0` and `t`, so compute once in `main` (L579-581) into globals before the loop.

**`engine/src/engine.rs`** (host):
- L2046-2075 boot: add a `if down_bsoa_on()` block mirroring the gate_up gate — wave64, `mmq_active()`, `mmq_xq()`, `mmq_v5()` (L774), TK 64-aligned, `!moe_tn128()` (L1043), no `AUX_DN` override (L1059), `AUX_EMU != 1`, fmt-11 down tensors present.
- L3232-3244 `gemm_moe`: force `tk_dn = 64` for fmt 11 SOA_BLOCK (current `dn_tk64` L3236-3239 is gated on `ARM_PF_MOE_DOWN_OPT`); relax `ensure!(soa.is_none() || raw || a256, ...)` at L3244 for the new global-read BSOA tile; spec word 11 is already `t.soa_flag()` (L3261) and push already ends `.soa(soa)` (L3288).
- L923 replay: add `const ARM_DN_BSOA: u32 = 1 << 30;` (bits 11/15/22/30/31 free; 27 is `ARM_GU_BSOA`) and wire into the replay/arms path; keep default off.
- L4959 `let (g_gu, g_dn) = (grouped && !soa_gu, grouped)`: only if choosing the fallback (`g_dn = grouped && !soa_dn`, route n=2..8 to `mmv6_moe_dedup`, n>8 to `mmv6`, L5211-5226). **Preferred for zero decode regression:** keep `g_dn = grouped` and implement the mmv7 reader below; the fallback must be ABBA'd for batched decode before it can count as "no regression".

**Decode readers (all must be BSOA-aware; no canonical-byte emulation):**
- `engine/shaders/mmv6.comp` L342-407 `group_dot_bsoa`: add `if (FMT == 11u)` before the unconditional `d = h16(wbase + didx*2)` at L353 (NVFP4 has **no d plane**) and return with the FP tree copied verbatim from `group_dot` L254-267 (`sc = u16a(blk+s0)` L257, `q = u32h(blk+4+(s0+h)*8+4i)` L261, `TF(16+nibble)` L262-263 and `r += sl*TF(32+((sc>>(8*h))&255))` L266); replace only the addresses with `sidx`/`qidx` from §2.1 (`nb = p.K >> 5u`, `tile = row >> 6`, `rt = row & 63`). L480-508 already routes `SOA == 2` through `group_dot_bsoa(wbase, ridx, g)` with the RPW32/LPR2 reduction tree — keep it.
- `engine/shaders/mmv6_moe_dedup_body.glsl` L198-220 (fmt 11): replace `blk = row + (g>>1)*36`, `sc = u16a(blk+s0)`, `qv[i] = u32h(blk+4+(s0+h)*8+4i)` with `sidx`/`qidx` §2.1 reads from `g_wa/g_wb`; keep `TF(16+nibble)` / `TF(32+sc)` and `rp[pi] += sl*wght` untouched. `mmv6_moe_dedup.comp` L270-271: for `SOA == 2` set `g_wa = wbase + p.soa_a`, `g_wb = wbase + p.soa_b`, `g_wd = wbase`, and pass the logical `ridx` as the row (per §8.1 of the old spec).
- `engine/shaders/mmv7.comp` (+ `dq16.glsl`) — the grouped `n≥2` blocker:
  - L22-28 push: append `uint soa_a, soa_b` (or `.soa()` via `Push`, 3 u32) after `items`; push grows 120 → 132 B (<256). L9-16: add `constant_id = 6` `SOA` (default 0).
  - L38-54 `group_w`: add a `uint wrow` argument and, for `SOA == 2u && FMT == 11u`, call a new `dq16_nvfp4_bsoa(g_wa, g_wb, wrow, g, h, w)`; keep canonical `dq16` for all other formats. **Do not change `dq16()`'s signature** — `gemm2.comp:238` is a second caller.
  - L152-154/171: pass logical `row` alongside `wr`; base = `wbase + p.soa_a/b`.
  - New helper (in `dq16.glsl` or `mmv7.comp`): `nb = p.K >> 5u`, `tile = wrow >> 6u`, `rt = wrow & 63u`, `qidx = ((tile*nb + g)*2u + h)*64u + rt`, `sidx = (tile*nb + g)*64u + rt`, `uvec2 v = U64v(g_wa + qidx*8ul).v[0]`, `sc = uint(DqU16(g_wb + sidx*2ul).v[0])`, then the existing L84-94 `uintBitsToFloat(WT[16u + nibble]) * uintBitsToFloat(WT[32u + ((sc >> (8u*h)) & 255u)])` tree, byte-identical.
  - `engine/src/gpu.rs` L684-686 `mmv7_spec`: append `soa_kind` as word 5 (canonical pipelines keep 5-word vector/default 0, so specs never alias); `engine/src/tune.rs` L31 and `engine/src/engine.rs` L3136 append the flag; `engine.rs:3137-3158` push appends `.soa(t.soa)` (zeros for canonical).
- `engine/src/selftest.rs`: extend the `soa` fixture (L763-943) with fmt 11 canonical-vs-BSOA bit parity for v5 (TK32/64), mmv6 LPR2/RPW32, `mmv6_moe_dedup`, and mmv7 grouped n=2/4/8; extend `bsoa_check_fmt` L973-1225 analogously if the down tensor is included in the `--filter bsoa` arm. Verify negative controls stay non-vacuous (L1001-1020, L1116-1124).

### 2.3 Verification (part 2)

1. Static: 99/99 `glslc`/`spirv-val`; shaderstats down BSOA TK=64 ≤128 VGPR, 0 spills, LDS 31,744 B (2 WGs/CU) — same as canonical fmt 11; dedup 64 VGPR.
2. Host unit: plan totals/offsets exactly `Soa{0, 1_327_104, 2}` / `1_492_992` for `[1152,2304,128]`, and repack is a byte permutation.
3. `selftest --filter soa|bsoa|moe_dedup` and full: 0 FAIL, 0 `to_bits` diffs for all four readers, controls `ok`; `--spec-check --widths 0,1,3,7`: 0 mismatches.
4. Decode ABBA at n=1/2/4/8: require ≤0.01 ms/step (measured expectation from §8 of the source spec) and identical hash; if mmv7 BSOA is dropped for the fallback, this is the gate that decides it.
5. Prefill ABBA 4096 tokens: expectation −13 ms/pass (2.6598 → 2.5107 ms per 2048 chunk in the isolated probe, compute-bound at 39.6 → 41.9 TOPS). Below −10 ms, keep `CHERRY_DN_BSOA=0`.
6. Rollback: toggle 0 restores canonical bytes and all five-word/five-reader specs; replay bit 30 prevents command-buffer cross-replay.

### 2.4 Key risks

- Any reader left canonical will silently misread plane bytes; the boot gate is the only defense (same discipline as `CHERRY_GU_BSOA`, `engine.rs:2043-2075`).
- §8.1's `g*M + row` indexing must NOT be copied verbatim: it is row-major, not tile64, and would break the 64-row prefill coalescing that this win is for.
- `mmv7` has no SoA words today; a half-implemented push/spec change aliases pipelines and corrupts grouped decode. Ship all host+shader pieces together or leave the toggle off.
