# Read-Only Blueprint & Roofline Brainstorm (Zero GPU): Stage 25 (Draft/Host Sync + DSpark + Live 32k Gap + Roofline Ideas)

## Strict Isolation Rules
- **DO NOT touch the GPU**, run `cargo`, run `git`, or edit ANY files inside `/home/vene/Projects/Bespoke-inkling/` (`omp-cc-worker` owns the GPU for `L-022`).
- Read `engine/src/engine.rs` (`spec_draft`, `spec_round`, `d.dids.read`), `engine/src/dspark.rs` (groups 0–7, `dspark_attn`), `src/serve.rs` (`spec_round`, `CHERRY_SERVE_TIME`), and `engine/shaders/mmv6.comp` / `mmv7.comp` **read-only**.
- Write ONLY one new scratch blueprint:
  `/home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/plan-stage25-draft-roundtrip-and-roofline.md`

## Deliverables
1. **Exact `L-025` Blueprint:**
   - **Live-only ~25 ms/round gap at 32k:** Audit `src/serve.rs` `spec_round` / main loop to identify EVERY host/sync/checkpoint/sampling/KV-management operation that runs in `serve` at 32k that does NOT run in offline `spec-check` (explaining why offline 32k is `46.8 ms/round` while live 32k was `~70 ms/round`!).
   - **Draft→host→verify `~9–10 ms/round` tax:** Audit `engine.rs:3747–3779` (`d.dids.read` PCIe round-trip + `dspark.rs` groups 6–7 costing `+4.5 ms` for 3 draft `lm_head` steps!) and design the exact minimal fix (device-side BAR verify tick / eliminating extra fence waits + `dspark_attn` LDS `48 KB → 24 KB` for 2 WGs/CU).
2. **Roofline Brainstorm (RX 6900 XT, `5.5B` active params, `IQ3_XXS`):**
   - Look at `mmv6.comp` / `mmv7.comp` / `gemm2.comp` `dq16.glsl` (`IQ3_XXS` decode): are there any remaining concrete RDNA2 (`gfx1030`) tricks (e.g., `IQ3_XXS` LUT / `v_perm_b32`, `mmv7_moe` `n=4` verify bandwidth, `gemm2` `RAW=1` staging) that can push us even closer to the 507 GB/s decode / 46 TFLOPS FP16 prefill rooflines? Keep it ruthlessly grounded (no fluff, only concrete hardware wins!).

Return a concise summary of the top 3 actionable findings.
