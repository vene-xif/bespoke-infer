# Vulkan engine on AMD (cherry RX 6900 XT, aux1 2× RX 580)

Old Vulkan engine (`crates/vulkan`), model Sage A1.5 (`qwen3_5_moe_text`). LOG ids = `crates/vulkan/LOG.md`.
New-shape cores for these machines are deferred (owner, 2026-11-14).

## Runtime and correctness
- Arenas addressed by buffer device address (ReBAR VRAM, GTT, readback); EXL3 reconstruct shader bit-exact on RDNA2
  (L-001); first decode engine KL vs CPU reference ~1e-5 (L-002).
- **Pitfall:** f16 activations in the decode GEMV cost fidelity over long contexts (decode KL 2.1e-3 vs prefill
  3.5e-4 at 2k; L-007). Keep a toggle for f32 activations.

## Speed (cherry, decode ~124 t/s on 12 × 192-token prompts)
- Expert placement by routing frequency (L-003); gemv v3, GDN state in registers, attention per kv head, epilogue
  fusion (L-004); gemv K = 4 fast path; **rotations through LDS beat subgroup shuffles on RDNA2** (L-005; the opposite
  of CUDA prefill, kernels.md); router in one subgroup, f16 dense weights with fused norm (L-006: 119 → 124 t/s).
- Batched prefill with host routing per layer boundary, embedding gathered on the GPU from a GTT copy (L-007).

## One source, two builds
- RDNA2 (wave32, f16 math) and GCN / Polaris (wave64, f32 math) from the same shaders (L-008).

## aux1 two-card pipeline
- **Pitfall:** amdgpu silently moves late allocations to GTT when VRAM is overcommitted (the head ran at ~11 GB/s).
  Load routed experts last and check VK_EXT_memory_budget (L-009: 14.8 → 25.7 t/s).
- Polaris is compute-bound (no dot4, no packed f16, quarter-rate 32-bit multiplies). JunkInfer's 65–70 t/s comes from
  stripe-major mat-vec layouts, tensor parallelism over both cards, and MTP drafting (CARRYOVER J1 / J10 / J9): the aux1
  plan.
