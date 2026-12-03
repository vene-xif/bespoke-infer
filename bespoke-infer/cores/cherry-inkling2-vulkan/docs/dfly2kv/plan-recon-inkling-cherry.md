# Recon Plan: Understanding Bespoke & Creating an Inkling Mini Core for CHERRY

Do NOT modify any files in the repository. This is a read-only architectural and environment reconnaissance task.

## Objective
Investigate `/home/vene/Projects/Bespoke-inkling` and the local CHERRY environment to understand everything required to create a new **Inkling Mini** (`inkling2` / Inkling Mini) core for the **CHERRY** machine within `bespoke-infer`, keeping in mind that CHERRY is actively being used as a desktop (movie playback running on the GPU, causing VRAM usage and run-to-run variance).

## Specific Questions & Files to Investigate

1. **Project Design & Core Rules**:
   - Read `CLAUDE.md`, `bespoke-infer/CLAUDE.md` (if present), `docs/DESIGN.md`, `docs/WORKPLAN.md`, `docs/HANDOFF.md`, and any docs mentioning `inkling`, `cherry`, or core creation.
   - Check `git status`, `git branch`, and recent `git log -n 15 --oneline` in `/home/vene/Projects/Bespoke-inkling`.

2. **What is "Inkling Mini" (`inkling2_mini`) and How Does Existing Inkling Work?**:
   - Read `/home/vene/.local/bin/inkling2_mini` to see what model weights/GGUF/safetensors file it points to on CHERRY, what architecture it is, what quantization/context/flags it uses, and where the model files live on disk.
   - Inspect `bespoke-infer/cores/aux-inkling2-vulkan/` (all files: `Cargo.toml`, `CLAUDE.md` / `README.md`, `src/`, `engine/`). What model architecture, quantization, and backend does `aux-inkling2-vulkan` target? Why was it built for `aux` (`aux1`, dual RX 580s) and how is it structured?

3. **What is the CHERRY Machine & Existing CHERRY Cores?**:
   - Read `machines/` (especially `machines/cherry*` or any machine definitions).
   - Inspect `bespoke-infer/cores/cherry-sage-vulkan/` and `bespoke-infer/cores/cherry-ling-cpu/` to see how CHERRY cores are structured, what GPU/CPU hardware CHERRY has (e.g. RX 6900 XT / RDNA2 / `gfx1030`, CPU, RAM), what Vulkan or ROCm/CPU capabilities they use, and how their `engine` + wrapper crates are organized.
   - Check `bespoke-infer/kernel-kb/` (its `README.md`, index, platform hardware facts for CHERRY/RDNA2/Vulkan, and dead ends).

4. **Oracles, Baselines, and Desktop Constraint Implications**:
   - Check how oracle evaluation, correctness verification, and benchmarking work in `bespoke-infer` (`bespoke-infer/crates/oracle`, `bespoke-infer/crates/cli`, or core binaries).
   - Check current GPU VRAM usage and hardware state on CHERRY (e.g. via `rocm-smi` or `/sys/class/drm/card*/device/mem_info_vram_*`) to see how much VRAM is currently free while the desktop/movie is active, and how much VRAM the Inkling Mini model weights + KV cache require.

## Required Output Report
Return a detailed, structured technical briefing covering:
1. **The Bespoke Architecture & Core Pattern**: What a "core" is in `bespoke-infer` (`cores/<machine>-<model>-<backend>` + `engine`), how the oracle/ledger/kernel-kb rules work, and what the workflow is for bringing up a new core.
2. **What "Inkling Mini" Is**: Exact model path on CHERRY, architecture, parameter count / quant format, and how `aux-inkling2-vulkan` currently implements it.
3. **CHERRY Hardware & Existing CHERRY Cores**: Hardware specs of CHERRY, current free/used VRAM during desktop movie playback, lessons from `cherry-sage-vulkan` and `kernel-kb`.
4. **What Creating a `cherry-inkling2-vulkan` (or `cherry-inkling-mini-*`) Core Entails**: How `aux-inkling2-vulkan` and `cherry-sage-vulkan` relate to it, what needs to change for CHERRY (RDNA2 wave32/subgroup size, memory budget under active desktop usage, measurement variance handling, oracle generation/verification).
