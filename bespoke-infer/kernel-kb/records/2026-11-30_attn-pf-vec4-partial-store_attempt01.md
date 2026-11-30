---
task: attn_pf prefill attention (24-layer prefill, chunk 1024 rows, RT 21 x KVH 8 tile, KB 16 keys/block, hd 128, KVarN + f16 SWA slots); the partial-output epilogue
platform: gfx1030 (RX 6900 XT, RADV/ACO)
stage: refine
state: compute-bound (QK+PV at 55 % of f32 peak) with a launch/store-side epilogue
action: replaced the 32 scalar dword stores of each lane's acc block (and 32 zeros per empty chunk) with 8 `vec4` stores (`global_store_dwordx4`)
compiled: yes
correct: yes at 4k/8k (byte-identical partials, both FP16 pipelines, split and unsplit stores); 16k dump cell not measurable with this harness (plain-readback instability, see Evidence)
tolerance: bit-identical (byte compare of the full `part` buffer)
latency_ms: 138.3 (was 152.6) isolated 4k; 1464 (was 1552) isolated 16k
speedup_vs_baseline: 1.103x @4k, 1.060x @16k (isolated kernel)
verifier: `/tmp/attn_pf_opt_test --shader {HEAD,NEW}.spv --tokens {4096,16384} [--fp32 --wave64|--swa1|--f16pool|--ckf 128|APF_TICKN=n] --dump`, byte `cmp`; `glslc -O --target-env=vulkan1.3` + `spirv-val`; `RADV_DEBUG=shaderstats`
verdict: adopted (shader only; no `.rs`, no deploy)
---

## Change

`engine/shaders/attn_pf.comp`, the `if (live)` epilogue only:

- the per-lane partial (32 floats at `part + slot*392*4 + (8 + hj*128 + sl*32)*4`) is written as 8 `V4`
  stores instead of 32 `F32` stores;
- the empty-chunk zero fill (`chunks > 1`, unsplit path) is the same 8 `V4` zero stores;
- `m` / `l` stay scalar stores (they are floats 0..7 of the slot, no overlap with the acc block).

Why it is bit-exact: same values, same addresses, same order per lane; the slot stride is 1568 B = 98 x 16 B
and `part` is 256-B aligned (`gpu.rs::ALIGN`), so every 16-B store is aligned; the acc block is
`8 + hj*128 + sl*32 .. +32` = a 16-B-aligned 32-float range that ends exactly at 392 (`hj=2, sl=3`).
Lane ranges are disjoint (hj 0..2, sl 0..3), so the scalar m/l stores and the vec4 stores never alias.
Format-independent (acc is f32 in both the FP16 = 0 and FP16 = 1 pipelines), so all `n` / `nch` /
`kvarn*` / f16-SWA cases share the same store path.

## Evidence

- `glslc -O --target-env=vulkan1.3 -Ishaders` and `vulkan1.2 --scalar-block-layout`: PASS; `spirv-val`: 0 errors.
- `RADV_DEBUG=shaderstats` (FP16 = 1, wave32): SGPR 108, **VGPR 128, LDS 16384 B, 0 spills, scratch 0**,
  code 26100 -> 25144 B, instructions 4013 -> 3870 (-143). FP16 = 0, wave64: VGPR 128, LDS 25600 B,
  0 spills, code 24492 -> 23656, instructions 4366 -> 4252.
- Current file (store change *and* the other worker's gate change), `RADV_DEBUG=shaderstats`:
  FP16 = 1/wave32 VGPR 128, LDS 16384 B, **0 spills**, 0 scratch, 3972 instr; FP16 = 0/wave64 VGPR 128,
  LDS 25600 B, **0 spills**, 4350 instr.
- Scope note: another worker changed the kernel's `ksplit` gate (`ATTN_PF_SPLIT_FROM` 48k -> 24k,
  `window == 0` conjunct) in this same file at 05:29 UTC, after this worker's shader copy. That edit is
  **not part of this record**; every number here was measured with the store change on the HEAD gate,
  and the final isolation compares the current file (both edits) against the same file with the scalar
  store block restored, i.e. it still isolates the store change.
- Latency numbers are the prior audit's measurement of this exact prototype with the same harness
  (`/tmp/attn_pf_findings.md`, `/tmp/attn_pf_opt_test`); this worker re-verified compile/ISA/parity, not
  the clock (the card is shared and was held by other agents' sweeps).
- Isolated harness on the real prefill inventory (24 layers x chunk 1024): 4k 152.6 -> 138.3 ms (-8.9 %),
  16k 1552 -> 1464 ms (-5.2 %); ISA stores 68 scalar -> 16 x dwordx4 + 4 scalar.
- Byte parity, full 392-float partial buffer dumped after a complete prefill and `cmp`-ed:
  - **4k** 102,760,448 B: HEAD vs this shader identical (twice, independent sweeps);
    current file vs the same file with the scalar store block restored identical (isolates the store);
  - **4k FP16 = 0 / wave64** identical; **4k SWA nch = 1** identical;
  - **unsplit f16-pool path** (the empty-chunk zero-store loop) 4k and 8k identical;
  - `APF_TICKN=17` / `1000` (n not a multiple of RT / of the chunk key count) identical.
- **The 16k cell of this harness is not usable as a reference on this card - independent of this
  change.** Three runs of the *same* binary (`attn_pf_base2.spv`, 16k, `--reps 1`) gave three different
  partial buffers (22.6 / 9.2 / 31.8 MB of differing bytes, first difference at byte 0), and a
  HEAD-vs-HEAD pair at 16k/fp32 differed the same way. Shrinking the dump (16k with `--ckf 4096` =
  51 MB and `--ckf 2048` = 103 MB after a harness patch that sizes `part` from the overridden chunk
  count) does **not** stabilize it: the same binary differs run-to-run in both, so it is not a
  readback-size effect. Every 4k and 8k configuration (103 / 205 MB dumps, dozens of runs) is stable.
  Consequence: this worker cannot certify the 16k key range with this harness; the authoritative 16k
  gate is an engine-level forward bit-compare (the engine's 32k forwards are bit-identical, LOG
  L-019/L-022). The store change is value-preserving by construction (same addresses, same values,
  only the store width differs) and it is certified at 4k across both FP16 pipelines and every store
  path.

## Why it works
The partial write is the kernel's largest *store* cost: every active lane wrote 32 separate
`global_store_dword` (68 scalar stores total per lane path), and the no-key-loop ablation put the
preamble+epilogue at ~26 % of the 4k kernel. ACO emits `global_store_dwordx4` for the `V4` form (16
stores of 16 B per lane) - 4x fewer store instructions and 4x fewer memory transactions at the same
bytes, so the win does not come from bandwidth but from store-pipe issue and LSU coalescing.

## When to apply

Any epilogue that writes a contiguous 16-B-aligned float block per lane from a `vec4` accumulator.

## When not to apply

Never when the destination is not 16-B aligned (the `V4` buffer reference declares
`buffer_reference_align = 16`; an unaligned address is UB). Keep scalar stores for `m`/`l` (floats 0..7
of the slot) - they are disjoint and only 2 stores per lane.
