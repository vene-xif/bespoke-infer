# Spec: attn_pf.comp FP16=6 (i8 QK + f16 PV) — zero-KL wins

Scope: `engine/shaders/attn_pf.comp`, arm `CHERRY_ATTN_PF_F16=6`. Read-only audit; no GPU run.
Baseline: 208 ms / 96 calls = 2.17 ms/call, ~11.7 % of the 1.78 s prefill. 10 ms attn_pf = 0.56 % prefill.
Occupancy facts from the L-042 gate: 112/128 VGPR, 0 spills, LDS 11,264 / 14,336 B, >=2 WG/CU.
Inner loop = `for (kb = kb_lo; kb < kb_hi; kb += KB)` L158 with KB=16, 3 barriers/block (L159, L179 KVarN-only, L291).
Per (query, block) instruction mix (derived from the source, 252 of 256 threads live):
bias ~416 ops (L271-289 + L323), PV ~290 (L340-348), QK ~208 (L302-330), corr ~66 (L331-336).

## 1. Bias: stage relb per block in LDS, then inline (drop Tb)  [est. 12-22 ms, ~6-10 %]

**Evidence.** `p.relb` is live on the target (model.rs:97 `n_rel == 16 && extent == 1024`), so L271-289 is hot,
not dead. It costs, per query per block, 16 keys x (4 x 64-bit address + 4 V4 global loads + 16 FMA + min/cmp)
= ~26 ops/key. The relb table is 1025 x 64 B (65 KiB, L1-resident) so this is issue/addr-math bound, not DRAM.
Within one 12-lane group (`t = 12m..12m+11`: `qi = 3m..3m+2` => same `ri`, `hj = 0,1,2`, same `pos`/`lo`/`live`;
L109-110) the 3 heads read the *identical* 4 V4 for a given key => 3x redundant.

**Change.**
1. Per block, cooperatively load the needed distance window once into a new `shared vec4 Rb[40]`
   (= 40 x 64 B = 2560 B): `dmin = max(0, (pos_first - kb - (KB-1)))`, `dmax = min(p.extent, pos_last - kb)`,
   index `i = clamp(dist - dmin, 0, 39)`, sentinel row = 0.0 for `dist >= p.extent` (keeps L276's guard exact).
   Cost ~160 V4 global loads per WG per block (0.6/thread), replacing 63 x 64 = 4032.
2. Bias dot inside phase 1 reads `Rb` via LDS instead of `p.relb`: same 16 FMAs in the same `i -> x,y,z,w`
   order (L278-282), so `acc0` is bit-identical. LDS same-address across the 12-lane group is a broadcast
   (1 transaction), so no shuffle is needed.
3. 1b (optional, same patch): delete `Tb` (L61, 4284 B) and the L288 store; compute `bias` inline in phase 1
   where `s = d * p.scale + Tb[qi][key]` (L323) currently reads. `fma(d, p.scale, acc0 - snk)` is bit-identical
   to today's `d*scale + round(acc0 - snk)`. Saves 16 st + 16 ld per query/block and 4.3 KiB LDS (caveat: the
   L291 barrier still guards K/V, so it stays).
**Risk.** None to numerics; the only exposed surface is `tres`/`extent` edge cases (`dist` clamp, `snk`, the
`dist < p.extent` guard) — replicate, do not simplify. Gate: partial buffers bit-identical vs arm 6 at 512/4k
prefill, shaderstats VGPR <= 128, LDS <= 14.3 KiB, 2 WG/CU retained.

## 2. Skip the online-softmax rescale when the block does not raise the running max  [est. 6-9 ms, ~3-4 %]

**Evidence.** L331-336 unconditional: `corr = exp2((m - m_blk) * LOG2E); l *= corr; acc[e] *= corr` = 1 exp2 +
33 VGPR muls per query per block. After the first few blocks of a segment `m_blk == m` (no new max) in the
large majority of blocks, so this is `exp2(0) = 1.0` and 33 multiplies by exactly 1.0.

**Change.** `if (any_valid) { if (m_blk > m) { ... unchanged corr/l/acc block ...; m = m_blk; } ... }`.
`x * 1.0f` is exactly `x` in IEEE (incl. -0.0 and subnormals), so the skipped path is bit-identical.
**Risk.** None; no arithmetic change on the taken path. Gate as in 1.

## 3. Barrier count: 3 per 16 keys -> 2 (Tb-free variant of 1b)  [est. 3-6 ms, ~2-3 %]

**Evidence.** L159 guards WAR on `Ki8/KSi8/Vs16/Tb` against the previous block's phase 2; L291 publishes the
new staging. With 1b applied, `Tb` no longer exists, and `Ki8/KSi8/Vs16` can be 2-deep (small: Ki8 2304 B +
KSi8 256 B + Vs16 4608 B = 7168 B per bank) so the producer writes bank `kb/KB & 1` and consumers read bank
`(kb/KB - 1) & 1`: the L159 barrier disappears (WAR is broken by depth-2) and only L291 remains, ~2 barriers/
block (L179 stays KVarN-only, once per 128 keys). LDS grows to ~18 KiB, still < 32 KiB => 2 WG/CU retained.
**Risk.** Indexing bug => stale-key reads; gate by bit-identical partials over SWA + full-attention, split and
unsplit, and by shaderstats LDS/VGPR. Do this only after 1b lands (it depends on `Tb` being gone).

## Rejected / not worth it (audit findings)
- **Causal empty-tile skip (kb_hi).** Already implicit: `kb_hi = khi = pos_last + 1` (L157). Rows of a segment are
  contiguous so `pos_last - pos_first <= RT-1 = 20`; max waste is 20 keys/segment (1-2 blocks). For long
  prefill (<0.2 %); only short segments (<=64 keys) see ~12 %. No code change justified.
- **KB=32.** Halves barrier/staging/corr cost per key but adds `sc[32]` (+16 VGPR on top of 112 -> ~128+),
  Ki8/Vs16/Tb double => LDS ~18-22 KiB with 1b. VGPR is the binding limit (112 of 128; 2 WG/CU needs <=128): likely drops to 1 WG/CU, a net loss. Keep KB=16 unless shaderstats shows VGPR <= 112 after 1-3.
- **Fold `q8s` into `p.scale`** (L313/L323): 16 muls/block/query (~2 %) but the reassociation changes f32
  rounding -> not zero-KL. Skip.
- **Per-lane skip of the QK dot when `kb > pos`**: forbidden — the XOR-1/XOR-2 shuffles (L314-315) must stay
  subgroup-uniform; a subgroup spans ~3 rows, so a subgroup-level skip saves at most 1-2 blocks. Skip.
- **Dead `Ks16` / `Ks` on arm 6**: already eliminated by spec-constant DCE (LDS 11,264 B measured, not 30 KiB).
  No action.

## Order / gates
Apply 2 (trivial, independent) and 1 together; 3 only after 1b. Each: bit-identical partial buffers
(`attn_merge` byte compare) at 512 / 4096 prefill, `selftest --filter kv` 0 FAIL, short/deep KL <= 1.15x,
cold-cache shaderstats (VGPR <= 128, 0 spills, LDS <= 14,336 B, >=2 WG/CU), then paired ABBA on attn_pf
(accept >= 2 ms with no other tag > 1 ms).
