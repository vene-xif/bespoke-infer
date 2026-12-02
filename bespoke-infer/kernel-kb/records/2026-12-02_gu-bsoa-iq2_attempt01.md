---
task: cherry-inkling2-vulkan, IQ2 (fmt 6/7/8) ffn_gate_up_exps gate/up, K=2304 rows=2304 sb=9, in-place block-major BSOA on the same CHERRY_GU_BSOA switch / replay bit 27 as fmt 9; pf2 RAW=0 SOA=2 plus mmv6 SOA=2 decode
platform: gfx1030
stage: refine
state: unknown (no GPU dispatch this session; probe timings quoted from the design spec are unverified in-engine)
action: extend soa_layout_block / IQ2 byte permutation and the pf2 + mmv6 BSOA readers from fmt 9 to fmt 6/7/8 without adding a second tensor, a new replay bit or a tune-version bump
compiled: yes
correct: unknown (99/99 shader compile + spirv-val, release build and 47/47 host tests green; GPU selftest/spec-check pending)
tolerance: bitwise (Q8_1 bytes and f32 to_bits); negative controls require >=1 differing bit with finite nonzero output
latency_ms: unknown (design-spec probe: -14.2 / -37.1 / -38.2 % per 2048-token chunk for fmt 6/7/8; ~-97 ms / 4096-token pass, NOT measured here)
speedup_vs_baseline: unknown
verifier: glslc -O --target-env=vulkan1.3 -Iengine/shaders + spirv-val --target-env vulkan1.3 --scalar-block-layout on 99/99 .comp; cargo build --release --bin cherry-inkling2-vulkan; cargo test --release -p bespoke-cherry-inkling2 (47/47)
verdict: inconclusive (static landing; owner GPU shaderstats / selftest --filter bsoa / decode / spec-check / ABBA gates pending)
---

## Evidence

- Expert planes at rows=2304, sb=9: fmt 6 `d=41,472`, q 663,552 (u16 x 2/half), extra 663,552 (u32) = 1,368,576 B; fmt 7 q 1,327,104 (u32 x 2/half), extra 165,888 (u8) = 1,534,464 B; fmt 8 q 1,327,104, extra 331,776 (u16) = 1,700,352 B. All equal `block_bytes * sb * rows`; `total == canonical` returns `None` for any padded shape. VRAM delta 0 B; no twin tensor (the rejected 3,225 MiB dual-copy remains reverted).
- IQ2 `d` is `[sb][row]` (block-major) in the Rust permutation and in BOTH shaders; fmt 9 keeps `[row][sb]`. Host unit tests now pin this difference explicitly, alongside plan sizes and byte-multiset preservation.
- `gemm_mmq_gu_q8.comp`: `bsoa_load` picks the q/extra field widths by `FMT`, `bsoa_decode_w` keeps separate IQ2_XXS / IQ2_XS / IQ2_S FP trees (format-specific sign indices; `Ws[b][h]` only when `HALF_SCALE`), with the fmt-9 branch untouched. `mmv6.comp::group_dot_bsoa` uses the canonical FP reduction trees for fmt 6/7/8 and still takes `ridx`, not the local row, for SITU paired rows.
- SITU WAVES>=2 clamp now covers fmt 6/7/8/9 in both `mmv6_choice_s` and the post-`mmv6_min_wgs` guard. Catch-up from "cached -soa choice replayed against BSOA bytes" is still prevented by replay bit 27 + the `-bsoa` tune key; `CANDIDATES_VERSION` stays 27 so unrelated shapes are not globally re-tuned (the v28 W=0-only logit split, L-065).
- Selftest filter name: `bsoa` (`selftest --filter bsoa`; also part of the full sweep). One fixture per present fmt 6/7/8/9 gate_up tensor, canonical / row-major SoA / BSOA over SITU 0/1 x TLDS 0/1 x WAVES 1/2/4/8, wrong-reader negative controls, and a swapped-q-halves mutation. The mutation scans all rows for a non-zero differing h=0/h=1 pair and swaps every such row: the older fmt-9 row-0 mutation could land on a SiTU-clamped (zeroed) row and report `dm == 0`.

## Why it works

The permutation only moves bytes: every code, sign and scale reaches the same dequant expression as the canonical reader. IQ2 gains more than fmt 9 because its canonical `RAW=1` tile stages 66/74/82-B superblocks and fmt 7/8 blow up to 208 VGPR / 1 WG/CU; the BSOA field loads are one coalesced word per half and drop LDS to 14,336 / 15,360 B, yielding 128 VGPR / 2 WG/CU in the probe. Decode is a separate FP tree because fmt 6 has one aux word for four groups, fmt 7 carries a 7-bit sign index in each q word, and fmt 8 splits q/sign bytes and qh/sc bytes across two planes; reusing fmt 9's combined 16-bit q read would silently misdecode all three.

## When to apply

fmt 6/7/8/9 gate_up on gfx1030 with MMQ+XQ+GU-fuse+SITU-Q8 on, wave64, `AUX_GU=(64,16,32)`, `ff % 64 == 0`, `AUX_EMU` unset, `-soa`/`-bsoa` tune keys segregated, and `CANDIDATES_VERSION=27`. Keep `CHERRY_GU_BSOA=0` until the GPU gates pass. Production decode reads the one in-place tensor through `mmv6` `SOA=2`; `mmv6_moe_dedup` and grouped/mmv7 gate_up stay refused.

## When not to apply

Other formats or tensors, padded layouts, AUX_EMU=1, MMQ/XQ/GU-fuse/SITU-Q8 off, dedup-GU/TN128/A256 on, wave32, or a model with no fmt 6/7/8/9 gate_up plus down fmt 10/11: boot refuses with an explicit message. Do not add a BSOA reader to `gemm_mmq.comp` (dead end: 128-K raw records / spec word 11) or to `mmv6_moe_dedup`. Do not bump the tune version globally: it re-tunes every shape and breaks the n=1 <-> spec=2 contract (L-065).
