# DFly2-KV Multi-Worker Bug & Investigation Tally

> Living tracker for all confirmed bugs, contract deviations, and falsified hypotheses from the parallel worker swarm (`hy4flash`, `deepseek`, `glm`, `mimo`, `longcat`, `muse`, `beam`). Every confirmed bug will go through **Design → Red-Team → Implement → Red-Team Diff → GPU Gate** before shipping.

---

## 1. Confirmed Bugs & Defects (Actionable)

| ID | Severity | Location | Finding / Mechanism | Trigger & Impact | Status |
|---|---|---|---|---|---|
| **B1** | **HIGH (OOB + Stale `sel[]`)** | [`dfly2kv_attn.comp:139,183-195`](file:///home/vene/Projects/Bespoke/bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/dfly2kv_attn.comp#L139-L195), [`qsa.rs:37,242`](file:///home/vene/Projects/Bespoke/bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/qsa.rs#L37), [`engine.rs:7765`](file:///home/vene/Projects/Bespoke/bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/engine.rs#L7765) | **`sel[frow]` OOB + stale `sel[]` read when target skips `qsa_sel`.** Two triggers: (a) **Prefill OOB** (`glm`): `sel` has `QSA_ROWS = 32` rows, but after prefill `sp.frow = last_rows - 1` can be up to `2047` (and prefill skips `sel[]`), reading into `uhead`/`qargs` as block IDs, inflating `nsel = KBLK`, and overflowing `dfly2kv_nch_qsa` (dropping `[kme, p0)` on round 0); (b) **VRAM-pool short-dense staleness** (`longcat`): `kme == 0` guard only covers `--ram-kv` (`lim = QW = 1024`), whereas VRAM pools skip `qsa_sel` up to `lim = 4*kblk = 2048` while `kme != 0`, reading stale `sel[]` and overflowing `dfly2kv_nch_qsa`. | (a) Every prompt `> 1024` tokens with last prefill microbatch `> 32` rows: corrupts round-0 `L23` context. (b) Any VRAM-pool run (no `--ram-kv`) at `1024 < p0 <= 2048`: corrupts `L23` context across rounds. | **FIXED & GPU-VERIFIED** (`chat_2500` 0 mism, 64/64 tests) |
| **B2** | **CLOSED (Benign FP Tie)** | `kvarn_hi` target KV (`deep.tokens`, `p0=10000`, `W=7`) | **Verified NOT state corruption** (`muse` `task-11198`). `kvarn_seal` is `128×128` immutable `f16` over `committed` rows only (`seal_plan`, `spec_rows_cap`, `spec_settle` prevent straddle/ghost leaks). The gen-18 flip (`27.239` vs `27.199`, gap `0.039`) is benign `~0.032` KVarN dequant FP reduction-order noise between `Q=1` and `Q=8`, followed by greedy trajectory divergence (`max \|dlogit\| = 4.14`). | No code fix needed. | **CLOSED** |
| **B3** | **MEDIUM (Contract Deviation)** | [`dfly2kv_attn.comp:180-250`](file:///home/vene/Projects/Bespoke/bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/dfly2kv_attn.comp#L180-L250), [`qsa.rs:371`](file:///home/vene/Projects/Bespoke/bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/qsa.rs#L371) | **Global `L23` layer is QSA-sparse (`≤ 3072` keys) on CHERRY, whereas training & production (`dfly2_ops.cu:537-538`) are dense over full `[0, p0)`.** Implemented opt-in `CHERRY_DFLY2KV_DENSE_GLOBAL` (`0` default) + unified `dfly2kv_nctx_bound` + `h`-axis merge `(24,8,1)` + free-band dense fallback. | GPU Gate 3 (`deep.tokens` `p0=10000`): `DENSE_GLOBAL=1` ran cleanly (`0` mism, `54.8%` W=1 / `11.1%` W=7); confirms QSA sparsity does not explain the `deep.tokens` acceptance gap, so default stays `0` (zero extra VRAM/PCIe). | **FIXED & GPU-VERIFIED** (`CHERRY_DFLY2KV_DENSE_GLOBAL`, default `0`) |
| **B4** | **MEDIUM (Latent Bug)** | [`dfly2kv_corr.comp:216-292`](file:///home/vene/Projects/Bespoke/bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/dfly2kv_corr.comp#L216-L292), [`dspark.rs:1503-1515`](file:///home/vene/Projects/Bespoke/bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/dspark.rs#L1503-L1515) | **Stage C has no FWHT `ROT` handling for L22 SWA rings.** Added spec constant 8 (`ROT`) + `QH[128]` + 64-lane FWHT (`DSPLIT=1` when `rot_swa & 4`; zero overhead when `ROT == 0`). | GPU Gate 4 (`chat_reason`, `CHERRY_KV_ROT=1`, `rot_swa=7`): **0 mismatches**, `73.7%` W=1 / `22.0%` W=7. | **FIXED & GPU-VERIFIED** |
| **B5** | **LOW (Oracle Bug)** | [`dfly2kv_ref.py:324,358`](file:///home/vene/Projects/Bespoke/bespoke-infer/cores/cherry-inkling2-vulkan/engine/tools/dfly2kv_ref.py#L324) | **Offline oracle Stage-B local window off-by-one.** Fixed `WIN` → `WIN - 1` at lines 324 & 358. | Offline parity tool (`dfly2kv_ref.py --synthetic --quick` OK). | **FIXED & VERIFIED** |
| **B6** | **LOW (Dead Code / Hygiene)** | [`dfly2kv.glsl:60`](file:///home/vene/Projects/Bespoke/bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/dfly2kv.glsl#L60), [`engine.rs:8120`](file:///home/vene/Projects/Bespoke/bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/engine.rs#L8120) | **Deleted unused `df_wget`/`df_dot`/`df_rms`/`df_silu`/`df_clip_factor` + fixed stale `LAYER_IDX` comment.** | Zero warnings on `cargo build --release`. | **FIXED & VERIFIED** |

---

## 2. Falsified Hypotheses (Ruled Out for the Core `p0 ≤ 444` Acceptance Gap)

| Hypothesis | Verdict | Evidence |
|---|---|---|
| Target `kvarn_hi` / WHT / QSA / `effort=0.9` causes the `p0=210` gap | **FALSIFIED** (`hy4flash` GPU `task-11100`) | On `chat_reason` (`p0=210`, `< 1024`, 100% dense): pure dense `F16` KV gets **68.4% W=1 / 19.0% W=7** (`effort=0.0`: **73.0% / 25.5%**) vs `kvarn_hi` **69.7% / 23.3%**, while `DFlash-2` gets **87.0% / 47.1%** (`effort=0.0`: **85.5% / 51.5%**). |
| 71-tensor GGUF weight conversion / transpose / scale / bias mismatch | **FALSIFIED** (`deepseek` `task-11108`, `muse` `task-11142`) | All 71 tensors verified vs `model.safetensors`: all `F32` exact, all `Q8_0` rel-L2 `≤ 6.8e-3`; `rel_logits_proj [16,1024]`, `q_scale`/`r_scale`, `intra_rel_bias [24,31]`, `block_{rel,gate}_bias [24,16]` orientations all exact. |
| Production (`honeycomb` `dfly2.py`/`dfly2_ops.cu`) formula / wiring divergence | **FALSIFIED** (`deepseek` `task-11177`, `glm` `task-11139`, `beam` `task-11153`) | Line-by-line diff against `/tmp/honeycomb/packages/inkling-v100/inkling_v100/{dfly2.py,model.py,attention.py,ops/sconv.py,csrc/dfly2_ops.cu}` confirmed exact match on: `prev_hidden` (`p0-1` post `output_res_query` + `output_norm`), physical coda layers `L20/L23/L22` (visited once, post-conv, K L2-clipped to `16√2`, V unit-RMS), double-norm `embed_normalized`, Stage B/C math, slot 0 seeding, slot 1 anchor, `h_corr`, `output_norm`, and rewind committed state. |
| `HANDOFF.md` `τ` definition mismatch | **FALSIFIED** (`muse` `task-11142`) | Same anchor-inclusive `τ` (`γ=7`, `max τ=8.0`). |

---

## 3. Root-Cause Resolution & Active Work

**Resolved by `hy4flash` (`task-11173`, GPU `dfly2kv-dump` vs PyTorch BF16 `reference_model.py` + decoded token traces)**:
1. **Long-context (`p0 > 1024`) break is Stage B `L1` (global `L23`) — B1 + B3 confirmed live**:
   - At `deep.tokens` (`p0 = 10000`), **Stage A (`rel_l2 = 1.28e-3`)** and **Stage B L0 (`8.17e-3`, SWA ring wrap)** match PyTorch BF16 cleanly, whereas **Stage B L1 (`Full(3)` / `L23`) blows up to `rel_l2 = 0.1589`**, cascading into **Stage C (`0.180 → 0.905`)** and diverging token IDs from slot 3 onward.
   - Fixing **B1 (`sel[frow]` OOB/staleness)** and **B3 (dense global `L23` read path)** directly addresses this break.
2. **Short-context (`p0 ≤ 1024`) engine parity is 100% verified**:
   - At `chat_reason` (`p0 = 210`), GPU `DFly2-KV` matches PyTorch BF16 `reference_model.py` (`model.safetensors`) **7/7 exact token IDs** (`Stage A 1.32e-3`, `Stage B 7.4–8.5e-3`, `Stage C 1.2–1.8e-2`).
   - Decoded traces show coherent English continuations (`"The user asks to explain why…"` vs `IQ3_XXS` target `"We user wants…"`; round 9 hit a **7/7 exact match**). No hidden engine/shader bug remains at `p0 ≤ 1024`; the remaining `p0 = 210` gap vs `DFlash-2` is `IQ3_XXS` target drift from the BF16 teacher (`DFlash-2` reads 4 target hidden taps directly, whereas `DFly2-KV` reuses target KV).

**In-flight worker pipeline**:
- `beam` (`task-11218`): Red-teaming `deepseek`'s **B1/B4/B5/B6** design spec ([dfly2kv_b1_b4_design.md](file:///home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/dfly2kv_b1_b4_design.md)).
- `glm` (`task-11197`): Writing **B3** dense global `L23` design spec (`scratch/dfly2kv_b3_dense_l23_design.md`).
- `mimo` (`task-11140`): Completing target-to-drafter KV/residual audit.
