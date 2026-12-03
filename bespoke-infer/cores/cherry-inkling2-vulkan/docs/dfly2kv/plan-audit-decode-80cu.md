# Read-Only Blueprint (Zero GPU): Saturate All 80 CUs on Dense Decode (`q`/`k`/`v`/`o`) + MoE Bandwidth

## Strict Isolation Rules
- **DO NOT touch the GPU**, run `cargo`, run `git`, or edit ANY files inside `/home/vene/Projects/Bespoke-inkling/` (`omp-beam-worker` owns the GPU for `L-023`).
- Read `scratch/research-decode-bandwidth-ceiling.md`, `engine/src/engine.rs` (dense `mmv_pipe` / `q`, `k`, `v`, `o` dispatch & tuning), `engine/shaders/mmv6.comp`, and `engine/shaders/mmv7.comp` **read-only**.
- Write ONLY one new ready-to-execute blueprint:
  `/home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/plan-decode-80cu-and-moe-bw.md`

## What to Design
1. **Dense Decode 80-CU Saturation (`q` 48 WGs, `o` 72 WGs → ≥ 160 WGs):**
   - Check why `q` launches only 48 WGs and `o` only 72 WGs on RX 6900 XT (80 CUs!): is it `WAVES`/`RPW` in the tune cache, or lack of `split-K` on `mmv6` for `M = 2304..3072`?
   - Check whether **launching Q+K+V as one fused/batched dispatch** (or lowering `RPW` / adding `split-K=2` on `mmv6` for `q`/`k`/`v`/`o` when `WGs < 160`) fills all 80 CUs cleanly with **bit-identical** output!
2. **MoE `gate_up`/`down` Bandwidth (`n=1` and `n=4` verify):**
   - Check `mmv6.comp` (MoE `n=1`) and `mmv7.comp` (MoE `n=4` verify) for the exact ~1–1.5 ms coalescing/occupancy bottleneck identified in `research-decode-bandwidth-ceiling.md`, and specify the exact shader/tuning change.

Return a concise 5-line summary of the concrete changes and projected ms/step + ms/round savings.
