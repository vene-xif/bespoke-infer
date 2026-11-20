# bespoke-ling-cpu LOG

## L-001 · Core skeleton and GGUF metadata / tensor map verification

- **Date:** 2026-11-20
- **Change:** Created `bespoke-infer/cores/cherry-ling-cpu` (`engine` library + thin CLI binary) and shell config
  `bespoke-infer/configs/shell-cherry-ling.toml` per `docs/LING-CORE-PLAN.md`. Wired `bailingmoe3` metadata parsing,
  layer-kind classification (18 KDA + 6 MLA layers, layer 0 dense + layers 1..23 MoE), KDA + MLA state buffers, and
  `sdk/serve::Backend` trait plumbing.
- **Status:** Skeleton compiles; forward pass (`step` / `prefill`) and KLD reader are the next steps in
  `docs/LING-CORE-PLAN.md` (Steps 1–2).
