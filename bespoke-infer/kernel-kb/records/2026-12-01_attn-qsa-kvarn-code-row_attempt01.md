---
task: attn_qsa / attn_qsa_u KVarN tile decode (QSA gather attention over sel[] blocks + exact window,
Inkling 2 Mini, gfx1030) - replace the per-dim-group 4-B code loads of a whole 128-dim key row (one
thread per key, 16 groups) with one N x 16-B whole-row code image read per key; bit-identical
variant of the L-039c / L-020a2 loader split
platform: gfx1030
stage: refine
state: memory-bound (PCIe read transactions on the pinned host pool: 4-B code loads at a 16*N B key
stride fetch a 32-B sector each, re-fetched after the phase-1 wave working set leaves L1)
action: kv.glsl - add kvn_codes_row (the row's N*16 code bytes as N aligned uvec4s, exactly the row)
and kvn_codes_q_row (the 8 codes of group l extracted from that image with kvn_codes8's per-format
plane layouts); split kvn_unpack8's dequant arithmetic out as kvn_apply8 (kvn_unpack8 = kvn_codes_q +
kvn_apply8, unchanged for attn3 / attn_pf). attn_qsa.comp and attn_qsa_u.comp phase 1 load the image
once per key and feed kvn_apply8 from it; the 16-group loop is marked [[unroll]]. Phase 3 (16 lanes
per key) is left alone - it already reads each row's bytes once.
compiled: yes (glslc -O --target-env=vulkan1.3 + spirv-val --scalar-block-layout, both shaders; all
85 shaders via build.rs; cargo build --release 0 warnings)
correct: unknown on GPU - bit-identical BY CONSTRUCTION: the code values are exact N-bit integers and
kvn_codes_q_row reproduces kvn_codes8 + kvn_codes_q per format (CPU model: N = 2..8, 500 random rows,
16 groups, 0 mismatches), and the dequant is the same kvn_apply8 expression tree with the same dot
order; GPU gate pending (selftest --filter kv, QSA KL arms, spec-check W=0,1,3)
tolerance: n/a (bit-parity by construction; no tolerance introduced)
latency_ms: unknown - zero-GPU task (no measurement allowed); expected: code traffic per step
3.45 MB exact vs ~9.3 MB at the audit's 2.7x (deployed recipe, K=1024 + QW=1024), and 3 sectors per
6-bit row instead of ~6 32-B sector re-fetches
speedup_vs_baseline: unknown (pending GPU A/B, attn_qsa ms/step at 32k/131k --ram-kv K=1024)
verifier: glslc/spirv-val + cargo build -p cherry-inkling2-vulkan (0 warnings) + cargo test -p
bespoke-cherry-inkling2 (14 passed) + CPU model of both code paths; GPU: selftest --filter kv,
sparse-probe dense,qsa KL, spec-check ref/long
---

**Evidence.** glslc/spirv-val green for attn_qsa.comp and attn_qsa_u.comp, build.rs compiles all 85
`.comp` shaders, release build 0 warnings, engine tests 14/14. The optimized attn_qsa.spv contains no
`Private`-storage variable (all function arrays stay in registers), so the select-indexed image does
not spill. CPU model of the two paths: for N = 2..8, 500 random rows each, every group's 8 codes are
identical (and equal to the packed ground truth).

**Why it works or failed.** Mechanism (from the --ram-kv decode audit §3/§6.4): phase 1 owns one key
per thread for all 16 dim groups, so `kvn_codes8` issued a 4-B load per (l, plane) with the wave's
addresses 16*N B apart (96 B at 6 bits). Each load fetches a 32-B sector and the wave's live set -
64 keys x (N*16 code + 768 axis) B = ~48 KB - evicts L1 between groups, so sectors come back: 256 B
read per 96 B row, the measured ~2.7x. Reading the row once as N 16-B vectors makes the per-key code
bytes exactly N*16 with one fetch per sector, and the extraction costs only integer shifts (no
dynamic-indexed private array, so no scratch spill - the gfx803 lesson). Per-step code volume on the
deployed recipe (3 slots at 6 bits, 4 at 5, 1 at 4; 5,136 keys) is 3.45 MB exact vs ~9.3 MB at 2.7x.
The remaining phase-1 traffic is the tile axes (768 B per key per slot, dim-specific Ak/Bk that
L-039c could not hoist without the FP-reordering L-020a2 algebraic form); that is the next lever and
needs a KL gate, unlike this one.

**When to apply.** Any KVarN decode loop that gives ONE thread a whole row (all dim groups) of a
scattered tile - gather attention, sparse/block gathers, per-key audit paths. Read the row's N*16
bytes as N aligned uvec4s and extract from registers; keep the per-format plane layouts identical so
parity is by construction. Also applies to a 16-lane-per-key loop only if lanes re-read the same
row's bytes (they do not in phase 3 here).

**When not to apply.** Dense streaming loops over consecutive keys (attn3, attn_pf): consecutive
rows are contiguous, so the per-group loads hit L1/L2 anyway and the image's extra live registers buy
nothing. Do not use for a loop where l is already the lane index (one 8-dim slice per lane): a
whole-row image per lane would multiply the reads by 16.
