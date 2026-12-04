# Read-Only Audit (Zero GPU): Why `lm_head` (`head`) Takes `2.65 ms` Instead of `0.7 ms` on RX 6900 XT

## Strict Isolation Rules
- **DO NOT touch the GPU**, run `cargo`, run `git`, or edit ANY files inside `/home/vene/Projects/Bespoke-inkling/` (`omp-cc-worker` owns the GPU for `L-022`).
- Read `engine/src/engine.rs` (search for `"head"`, `output.weight`, `lm_head`, `mmv_pipe`, `mmv6`, `mmv7`), `engine/src/dspark.rs` (group 6 `output.weight` dispatch), `engine/shaders/mmv6.comp`, `engine/shaders/mmv7.comp`, `engine/shaders/mmv.comp`, and `engine/shaders/mmv3.comp` **read-only**.
- Also check the actual GGUF tensor type and byte size of `output.weight` in `/mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf` (read-only header parse in Python, 1 second!).
- Write ONLY one new ready-to-execute blueprint:
  `/home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/plan-fast-lm-head.md`

## What to Pinpoint
1. Exact GGUF tensor type (`Q5_K`? `Q6_K`? `Q8_0`?), exact dimensions (`200058 × 2304`), exact size in MB, and theoretical RX 6900 XT DRAM floor (`MB / 507 GB/s`).
2. Which exact shader + specialization constants (`WAVES`, `RPW`, `TLDS`, `G36`, etc.) `engine.rs` and `dspark.rs` currently dispatch for `output.weight` at `n=1` (plain decode & DSpark draft) and `n=4` (`spec=2` verify)!
   - Remember `mmv6` / `mmv7` grid Y-wrapping (`gl_WorkGroupID.y`) when `M = 200,058 > 32768 * ...` — check if `output.weight` falls back to slow `mmv.comp` / `mmv3.comp` or uses bad `WAVES`/`RPW` tuning!
3. Design the exact minimal fix to bring `head` from **`2.65 ms → ≤ 0.85 ms`** (≥80% of 507 GB/s roofline) for BOTH main decode/verify AND DSpark's 3 draft `lm_head` steps!

Return a concise 5-line summary with exact tensor type, size, roofline floor, current shader, and fix.
