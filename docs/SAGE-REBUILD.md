# Sage A1.5 core rebuild — assessment and proposed architecture

Draft, 2026-11-20. Branch `sage/core` (worktree `/home/vene/Projects/Bespoke-sage`), based on the cherry agent's
`cherry-sage-prefill` (cc81752) merged with main. The cherry agent's uncommitted shader edits are saved in
`/home/vene/Projects/sage-notes/` (not applied).

## 1. Where the current core stands

Measured (cherry agent's LOG L-001..L-022, RX 6900 XT, Sage A1.5 EXL3 4.0bpw, ~10 GiB of experts in VRAM):

| | Sage core | llama.cpp, same card, same model size (L-020) |
|---|---|---|
| Decode | ~55 tok/s (~18 ms/token) | 54.6-60.8 tok/s |
| Prefill 7k | 1,170 tok/s | — |
| Prefill 21.5k / 43k | 366 / 158 tok/s | pp ~540-637 |
| Speculation | MTP head runs (38 % top-1 agreement), not served (L-006: verify cost a decode step) | — |

## 2. What is wrong with it (code read, 2026-11-20)

Structure
- The engine is not in the core: `crates/vulkan/src/sage.rs` (2,159 lines) holds weights, state, decode, prefill,
  MTP and a multi-GPU pipeline in one struct; `cores/cherry-sage-vulkan/engine` is a 130-line wrapper. VENE's core owns
  its engine (engine/src: flashnext.rs, prefill.rs, gguf.rs, gg_cpu.rs, dma_pump.rs, kernels/).
- Dead or half-finished paths kept in the hot code: sparse decode attention (`SAGE_SPARSE`, "mean-V tail still faulty"),
  multi-device stages, the `p_gemv_rows` MoE path, `BESPOKE_MTP_FLIP`, granular timing instrumentation, ~20 env knobs
  read with `std::env::var` inside per-token / per-layer code.

Decode (the per-token path)
- One command buffer re-recorded on the host every token (~880 dispatches), a full compute barrier after every
  dispatch (nothing overlaps), submit + fence wait per token.
- The full 248k-entry logits row (1 MB) is read back every token and sampled on the host. VENE reads 32 device-side
  candidates per row.
- No speculation in the served path. The `spec` CLI experiment verifies through the prefill path (one submit per
  layer, host-side expert grouping) and re-prefills on a rejection — which is why L-006 found verify ≈ a decode step.

Prefill
- One submit per layer per micro-batch (41): router logits read back, rows grouped by expert on the host, maps written,
  resubmitted. Host round trips sit on the critical path of every layer.
- Attention is one workgroup per query row re-reading every key from global memory: O(n²) traffic, hence the
  collapse from 1,170 tok/s at 7k to 158 at 43k. The row-tiled variant exists but is opt-in.
- No use of RDNA2's fast paths (packed f16 FMA `v_pk_fma_f16`, int8 dot4 `v_dot4_i32_i8`); RDNA2 has no matrix cores.

Experts
- Static placement at load (hottest by a counts file into VRAM, the rest in GTT, read zero-copy at ~12 GB/s). No
  adaptive cache, no staging of misses, no transfer-queue (DMA) use.

What is fine and worth keeping: the Vulkan runtime basics (buffer device addresses in push constants, bump arenas
in VRAM / GTT / readback memory); the EXL3 trellis decode GEMV (a port of exllamav3's kernel); q8 KV; GTT snapshots of
the GDN state; the descriptor-template routing idea (the router writes the step's expert descriptors on the GPU).

## 3. Proposed architecture (VENE's shape, Vulkan, dense attention)

```
cores/cherry-sage-vulkan/
  engine/src/  lib.rs        Model: load, step, verify, draft, prefill, snapshot / restore (sdk/serve Backend)
               engine.rs     weights, sequence state, decode + verify graphs (T rows, T ≤ 8)
               prefill.rs    micro-batched prefill, device-side routing / grouping, tiled attention
               experts.rs    expert store + VRAM residency cache (admission, staging, GTT fallback)
               mtp.rs        MTP draft head on device (in the verify graph's neighbourhood)
               graph.rs      reusable recorded command buffers (the Vulkan analogue of CUDA graphs)
  engine/shaders/            the core's shaders (moved out of crates/vulkan)
  engine/SPEC.md, LOG.md
crates/vulkan               generic runtime only (Vk, Arena, Pipe, Rec)
```

Principles copied from VENE: per-position parameters in a small device buffer (so command buffers are recorded once
per shape and replayed); barriers only between dependent dispatches; device-side top-32 candidates per row; device
routing; exact speculative sampling through `sdk/serve`'s loop (`verify_cands`, `draft`, `spec_k`); every
optimization a toggle with a measured effect; KL against the CPU reference and byte-identical fingerprints as gates.

## 4. Proposed order

0. Baseline: decode ms/token and prefill tok/s at 8k / 32k / 64k, KL vs the reference; served through the shell.
1. Restructure: engine into the core crate, dead paths out, env reads hoisted — byte-identical logits vs sage.rs.
2. Decode graph: recorded-once command buffers, barrier pruning, device candidates — byte-identical.
3. Speculation: multi-row verify graph with device routing (not the prefill path) + MTP draft on device, served.
   VENE gets ~2.2-2.5 tokens per window from its MTP head; Sage's head measured 38 % top-1 (to be re-measured
   with sampled drafts, as VENE's calibration found sampled drafts accept more).
4. Prefill: device-side routing and grouping (one submit per micro-batch), tiled attention with packed f16 / int8
   dot4, then the GDN chunked scan.
5. Expert residency: adaptive VRAM cache with staging over the transfer queue.

## 5. Open questions for the owner

See the conversation; answers get recorded here.
