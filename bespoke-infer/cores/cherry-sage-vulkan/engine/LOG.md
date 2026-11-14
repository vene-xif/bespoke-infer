# LOG — bespoke-sage-vk (Sage A1.5 engine, CHERRY)

> Append-only progress artifact (DESIGN §5.4a). One entry per finished step.

## L-001 · S1 scaffolding: the core exists, decodes at the old engine's speed

- **Date:** 2026-11-14
- **Change:** `cores/cherry-sage-vulkan` (binary: `serve`, `gen`, `forward`) plus this engine crate, which wraps the
  pre-core `SagePipeline` from `crates/vulkan` for now. Workspace members updated. Shell config
  `configs/shell-cherry-sage.toml` and launcher `tools/sage-shell.sh`.
- **Setup:** CHERRY, RX 6900 XT, `Sage-A1.5-exl3-4.0bpw`, `--expert-gib 10`.
- **Result:**
  - Load 87.9 s (6760 experts in VRAM, 3480 in host memory, VRAM budget 12.00 / 15.34 GiB).
  - Greedy `gen`, 24 tokens, ctx 4096: **21.98 ms/token** (includes the cold first step after reset).
  - `forward` on seven corpus cases (1,981 positions), 45–48 t/s: 0 non-finite.
  - KL vs the CPU reference forward of the same checkpoint (`bespoke ref-forward`, 4 threads, 1.54 s per position):
    all 0.004431, top-1 0.9854, EAR 0.98579. Per case 0.0003–0.0034, except `structured_257` at 0.0193.
  - **Wrapper identity:** `bespoke vk-forward` (pre-core engine) vs this core on the same seven cases: KL **0.000000**
    everywhere, top-1 1.0000, EAR 1.00000. The core is bit-faithful to the engine it wraps.
  - So `structured_257`'s 0.0193 is CPU-vs-GPU numerics, not a wrapper defect. The pre-core engine reads 684
    dispatches per token and 19.9–20.3 ms/token median (50 t/s); the core's per-case mean is 21.4 ms because it
    includes the cold first step.
- **Verdict:** ADOPTED (scaffolding, S1 gate passed).
- **Why:** the flow is in place before any new kernel work; the KL set is now an oracle that can catch a regression.
- **Reopen if:** a later change moves the KL or breaks the old/new identity.
- **Note:** the reference forward is 70× slower than the GPU (1.54 s/position), so the oracle set stays small.

## L-002 · S4: KV cache as K f16 / V int8-p32, 262k fits

- **Date:** 2026-11-14
- **Why:** the owner's context target is 262,144. The cache was f32: 10.0 GiB at 262k, which does not fit beside the
  experts on a 16 GiB card.
- **Change:** `attn_prep` / `p_attn_prep` write K as f16 (2 dims per uint) and V as int8 (4 dims per uint, one f32
  scale per 32 dims); `attn_partial` / `p_attn` read the same. Prep-shader push constants raised to 112 / 120 bytes.
- **Rejected first cut:** int8 for both K and V, one scale per 32 dims. KL against the f32 arm **0.0130** (macro),
  `structured_257` 0.0827. K drives the softmax through an exponential, so its error does not average out; V's does.
- **Result (K f16 / V int8):** KL against the f32 arm **0.005603** (1,981 positions), top-1 0.9803, EAR 0.98437.
  Per case 0.0003–0.0034, `structured_257` 0.0266. Zero non-finite, 46–48 t/s on the forward path, unchanged.
- **Size:** 4.0 GiB at 262,144 (K 2.68 + V 1.34 + scales 0.017) against 10.0 GiB f32, and 1.0 GiB at 65,536.
- **Verdict:** ADOPTED.
- **Reopen if:** a 262k run needs the last 2 GiB of expert capacity back, or a finer V scale (per 16) buys real KL.
- **Cost:** at 262k the cache leaves about 8 GiB for experts instead of 10, so residency falls from ~6,760 to ~5,400
  experts of 10,240.

## L-003 · Benchmark at depth: routing-counts placement is worth 28 %

- **Date:** 2026-11-14
- **Setup:** CHERRY, `Sage-A1.5-exl3-4.0bpw`, ctx 262,144, `--expert-gib 9`, prompt = the model card (7,183 tokens),
  128 tokens generated, 3 repetitions, median of the per-rep means.
- **Result:** `--expert-counts sage-route-counts-junkinfer-26k.json` **18.88 ms/token = 53.0 t/s** (6,084 experts
  resident); no counts **24.20 ms/token = 41.3 t/s** (6,080 resident). Placement alone, at equal residency: −22 % per
  token.
- **Why:** the profile puts the hot experts in VRAM, so fewer verify/decode steps wait on PCIe.
- **Caveat:** a short prompt measured 11.76 ms/token (85 t/s) earlier — that is a 64-token sample with almost no KV.
  At 7k depth the honest number is 53 t/s.
- **Verdict:** ADOPTED for the serving config.
- **Next:** 80 t/s needs less traffic per token, not better placement. Speculation (S3) is the lever.
