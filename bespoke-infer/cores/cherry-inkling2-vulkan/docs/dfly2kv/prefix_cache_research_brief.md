# Research & Architecture Audit: Optimal Hybrid Prompt Caching for `cherry-inkling2-vulkan`

## Goal
Research how **llama.cpp**, **vLLM**, and **SGLang** handle prompt caching, prefix reuse, and rollback/interrupts for **hybrid models** (Full Attention + Sliding Window Attention + short Conv / recurrent state), compare them against our current `cherry-inkling2-vulkan` implementation, analyze **how QSA (`--qsa`) affects this**, and recommend the **most memory- and latency-efficient** design for our RX 6900 XT (16 GiB VRAM, 15.6 GiB GTT, 31 GiB host RAM).

## Context
- Repo: `/home/vene/Projects/Bespoke/bespoke-infer/cores/cherry-inkling2-vulkan/`
- Key files to inspect:
  - `engine/src/engine.rs` (`RING`, `NMAX`, `state_bytes()`, `copy_state()`, `record_state()`, `tail_cap`, `qsa_save`/`qsa_restore`)
  - `engine/src/kv.rs` (`Kv`, `Seq`, `Ckpt`, `checkpoint()`, `rollback()`, `fork()`, `detach_slot()`, `prune_ckpt_for_state()`, `QsaSnap`, `alloc_qsa_snap()`)
  - `engine/src/qsa.rs` (`QsaSnap` layout, bytes per token/block, `QSA_BLK`, `QSA_TAIL`, GTT vs pageable host RAM)
  - `src/serve.rs` (`admit()`, checkpoint triggers at `prev_turn_start`/`turn_start`/`prompt.len()`, `evict_one()`)
- Recent bug observed in production: lowering `--state-slots` from 32 to 12 (to prevent GTT exhaustion, since each state slot is 412 MiB in Vulkan GTT) caused `kv.checkpoint()` (`if self.states.free() <= resident + 1 { return Ok(false); }`) to starve after 4 tiny initial requests, leaving zero checkpoints from 21k to 114k tokens and causing a 107s full re-prefill on a Hermes mid-turn interrupt.

## Deliverables
Write a concise, evidence-backed technical report to:
`/home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/prefix_cache_research_report.md`

Cover:
1. **Industry SOTA Comparison (use `web_search` to verify current 2025/2026 details)**:
   - **llama.cpp** (`llama-server` `--ctx-checkpoints`, `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY`, SWA/hybrid rollback, `--cache-ram` eviction)
   - **vLLM** (Hybrid KV Cache Manager, SWA block recycling vs prefix caching, Mamba/recurrent align blocks, eviction/pinning)
   - **SGLang** (Unified Radix Cache for FULL + SWA + MAMBA/recurrent, FlashStates atomic unit eviction, session-aware retention)
2. **Exact Audit of `cherry-inkling2-vulkan` State & QSA**:
   - Exact byte breakdown of our 412 MiB state slot (`40 * RING(2080)` SWA vs `min(pos, 1024)` live SWA, `48 * 3 * CONV_C * 4` conv, `tail2304`, `sealed`).
   - Why checkpoints currently live in Vulkan GTT (`self.states`) instead of pageable host RAM + a small reusable DMA staging buffer.
   - Whether SWA `RING=2080` + `tail2304` already retain recent history in-place for short rollbacks (e.g., mid-turn interrupts of <1056 tokens), where ONLY the 1.3 MiB conv state is overwritten! Verify carefully whether `tail` / `sealed` / `SWA` rings are safe to rewind in-place or not.
   - **QSA Impact (`--qsa`)**: Exact size of `QsaSnap` at 20k / 100k / 200k tokens, whether `QsaSnap` is in GTT or normal RAM, what constraints QSA imposes on rollback/forking (e.g., `QSA_BLK=4`, `QSA_TAIL=16`, disarm/re-arm fallback), and whether QSA changes the optimal caching strategy.
3. **Recommended Most-Efficient Design** (ordered by ROI / complexity):
   - Tier 1 (Immediate): Fix checkpoint starvation + slot reuse + tiny-prompt filtering.
   - Tier 2 (High-ROI memory reduction): Window-trimmed SWA (`min(pos, 1024)`) and/or moving checkpoint storage out of GTT into normal pageable host RAM (with a single reusable staging buffer), plus whether `tail2304` can be trimmed/reconstructed.
   - Tier 3 (Optimal / SOTA): Any SGLang/vLLM/llama.cpp ideas worth adopting (e.g., lightweight conv-only checkpoints for short rollbacks, FlashStates-style cost-benefit eviction, paged SWA blocks).

Do NOT edit any repository source files or run GPU commands. Read-only code inspection + web search + writing the report file only.
