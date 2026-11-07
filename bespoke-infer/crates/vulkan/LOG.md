# LOG: vulkan (runtime + shaders for cherry / aux1)

> Progress artifact (DESIGN §5.4a). Append-only.

## Summary of closed paths

None.

---

## L-001 · Vulkan runtime + EXL3 reconstruct shader, bit-exact on RDNA2

- **Date:** 2026-11-07
- **Change:** `bespoke-vulkan`: ash 0.38 runtime (device by name, host-visible storage buffers, compute pipelines from
  SPIR-V with N buffers + push constants, synchronous dispatch). `shaders/exl3_reconstruct.comp`: same math as the
  CUDA reference kernel, f16 arithmetic native (`float16_t` fma / add) so rounding matches `__hfma` / `__hadd`.
- **Setup:** cherry, RX 6900 XT (RADV NAVI21, Mesa, Vulkan 1.4.335), 5 Flash-Next tensors (K = 7 dense, K = 3.5
  experts) fetched by range.
- **Result:** 0 mismatching f16 values out of 34.4 M (all 5 tensors).
- **Verdict:** ADOPTED (reference shader; speed irrelevant here)
- **Commit:** (this commit)

## L-002 · Sage decode engine on the 6900 XT: first end-to-end run

- **Date:** 2026-11-07
- **Change:** `rt.rs`: arenas addressed by buffer device address (Device = ReBAR-mapped VRAM, Host = GTT, Readback =
  host-cached), push-constant-only pipelines with required subgroup size 32, a recorder with a compute barrier
  after every dispatch. `sage.rs`: `qwen3_5_moe_text` decode, one command buffer per token. Shaders: batched EXL3
  (rot_in / gemv (port of CUDA batch_gemv4, shuffles, dot4 mul1 decode, f16x2 FMA) / rot_out), rmsnorm, dense f32
  gemv, conv4, GDN step, attention prep / partial / merge, router + on-GPU descriptor build, swiglu, MoE combine.
  Experts: first N per layer in VRAM (uniform, budget 12 GiB → 202/256), the rest in GTT, read zero-copy.
- **Setup:** cherry, RX 6900 XT, `Sage-A1.5-exl3-4.0bpw`, the two xcheck cases (prose 23+46, code 26+48 tokens);
  reference = our CPU forward (model L-002). `tools/xcheck/kl_dirs.py` (full-vocab KL).
- **Result:** KL vs CPU reference mean 1e-5 (prose) / <1e-5 (code), max 2e-4; top-1 100%. Decode median 21.3 /
  19.9 ms/token (46.9 / 50.2 t/s); 884 dispatches per token; experts 8080 VRAM / 2160 host. Load 115 s.
- **Verdict:** ADOPTED (baseline for speed work)
- **Reopen if:** —
- **Commit:** (this)

## L-003 · Profile; expert placement by routing frequency

- **Date:** 2026-11-07
- **Change:** GPU timestamps per dispatch (`BESPOKE_PROF=1`, per-batch labels for the EXL3 gemv). Expert placement
  from a routing-count file (hottest (layer, expert) pairs across all layers go to VRAM). The engine records its
  own routing (`route-counts.json`, VRAM hit rate). `bespoke vk-gen`: greedy generation from a prompt file.
- **Profile (L-002 placement, code case):** GPU 21.3 ms/token: MoE gate/up gemv 5.8, MoE down 3.5, GDN in 2.6,
  head 1.4, GDN out 1.0, attn qkv 0.7, attn o 0.3; gdn step 2.1; the rest < 1 each. Bandwidth: head 268 GB/s,
  GDN in 147 GB/s (of 512). With 6 GiB of experts in VRAM instead of 12, MoE time 9.3 → 22.7 ms: misses (read over
  PCIe 3.0 from GTT) cost ≈ 0.34 ms per 1% of selections — the MoE time is PCIe.
- **Placement results:**
  - JunkInfer's aux1 routing traces (26k tokens): no effect (hit rate unchanged). Their counts correlate 0.23 with
    Sage's own routing: other model or expert order. REJECTED as a source.
  - Own counts from `oracle-sets/sage-calib-prompts.json` (12 prompts × 192 greedy tokens, uniform placement run):
    hit rate 0.784 → 0.973, decode 46.3 → 63.8 t/s (median over all generated tokens, same prompts — in-sample).
- **Verdict:** ADOPTED (frequency placement); counts at `bespoke-data/calib/sage-route-counts-calib12x192.json`.
- **Reopen if:** held-out prompts show a much lower hit rate (then: dynamic cache, CUDA ExpertCache design).
- **Commit:** (this)
