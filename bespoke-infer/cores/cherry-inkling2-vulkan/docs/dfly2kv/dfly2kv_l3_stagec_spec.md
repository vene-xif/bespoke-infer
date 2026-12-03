# DFly2-KV Performance & Deployment Plan (`gfx1030` / RX 6900 XT)

> [!IMPORTANT]
> **Goal**: Make **`DFly2-KV`** decisively beat **`DFlash-2`** on CHERRY (`AMD Radeon RX 6900 XT`, `16,368 MiB` VRAM, `512 GB/s` GDDR6, `128 MiB` Infinity Cache L3) in both **solo tok/s** and **4-slot concurrency**, with **zero target quality regression** (`short.ref.f32` KL `<= 0.003506`, `spec-check --widths 0,1,3,7` = `0` mismatches, zero prefill regression), and deploy it live on `:8088`.

---

## Phase 1: Baseline Parity & Bit-Identical RDNA2 Kernels *(In Progress)*

### 1.1 Root-Cause & Fix the Acceptance Gap *(Active: `hy4flash`)*
- **Anomaly**: `HANDOFF.md` verified `DFly2-KV` (`step 956`) at **`τ = 3.65` overall** (`3.47` short, `4.49` long; ~75–85% W=1), whereas our initial CHERRY run got only **`48.8%` W=1 / `13.6%` W=7 (`τ = 1.95`)** even in `Q8_0`.
- **Action**: Complete 1-step end-to-end Stage A + B + C parity check against upstream PyTorch [reference_model.py](file:///mnt/dura/models/inkling2/dfly2-src/reference_model.py) (`model.safetensors`) on exact GPU target `(anchor_tok, prev_h, K_ctx, V_ctx)`. Pinpoint and fix any Stage A (`embed_normalized`, `token_embd_norm.weight`, `prev_h` tap/norm, MTP fusion) or Stage B (L0–L2) divergence until `τ` matches reference.

### 1.2 Bit-Identical RDNA2 Kernel & CB Optimizations *(Implemented by `deepseek`, pending GPU gate)*
- Dynamic `nch` + `(nch+1, 8, 8/RWG)` row-split (`RWG=1` SWA, `RWG=4` QSA) + hoisted `f16` ring loads in `dfly2kv_attn.comp` / `dfly2kv_merge.comp`.
- Fast `dfly2kv_corr.comp` MODE 2 (`DSPLIT=4` = 96 WGs across 80 CUs, hoisted ring geometry, direct `f16` V loads, `PR[u]/z` precompute, `RR[16]` LDS, 4-key prefetch).
- **W-respecting Stage-C CB caching** (`dkey = (w, 1)`): stops running all 7 slots when `W < 7`.
- **Restore `dot4` `x_quant`** on `Q8_0` Stage-C correction fans (`dfly_cproj` ungrouped; Stage-B FFN ungrouped whenever weights are `dot4`-eligible).
- Fix `Draft::sampled_pairs` off-by-one for `Dfly2Kv` (`T != 1` sampling).
- **GPU Gate**: Run `spec-check --widths 0,1,2,3,4,7` at `p0 ∈ {0, 1, 255, 256, 300, 1024, 1025, 2048, 8192}`, plus GPU timestamp profile (`long.tokens` & `deep.tokens`) vs `DFlash-2`.

---

## Phase 2: Surgical Mixed-Precision & L3-Resident Stage C

### Why Only Stage C Needs to Fit in the `128 MiB` Infinity Cache (L3)
- **Stage B** (`~261M` params) runs **once** per draft round → does not benefit from L3 residency.
- **Stage C** (`AttentiveCorrection`, **`59.1M` params** + draft `output.weight`) loops **7 times serially** (`slot = 1..7`).
- Currently, sharing target `output.weight` (`[200,058 × 2,304]` `Q6_K` ≈ `378 MiB`) thrashes L3 and streams from GDDR6 all 7 times (`5.66 ms`).
- Because **target verify still uses the untouched full-vocab `Q6_K` `output.weight`**, any quantization or vocab shortlist applied **strictly to the drafter's `output.weight`** is **100% lossless on final model output** — it only trades draft acceptance `τ` vs draft latency `ms`.
- Dropping `DFlash-2`'s KV cache freed **`577 MiB` of VRAM**, leaving ample headroom for a `42–121 MiB` draft-only LM head.

---

### 2.1 Surgical Mixed-Precision Quantization (`Q4_K` Primary vs `IQ4_NL`)

#### Why `Q4_K` Is Likely Strictly Faster Than `IQ4_NL` on `gfx1030`
- On our RDNA2 Vulkan engine, **`mmv7` has a fast `dot4` (`v_dot4_i32_i8`) kernel for `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`**, whereas **`IQ4_NL` has NO `dot4` kernel** (falls back to slower 16-entry LUT unpacking in FP math).
- Both `Q4_K` and `IQ4_NL` are **`~4.5 bpw`** (same VRAM and L3 footprint). With imatrix calibration on a 320M drafter, `Q4_K` should match `IQ4_NL`'s acceptance while unlocking `dot4` on **both Stage-B FFN and Stage-C correction fans** — **to be verified empirically**.

#### Concrete Tensor-by-Tensor Mixed-Precision Recipe (`71` Tensors, `320.37M` Params)

| Group | Tensors | Params | Target Quant | Est. Size | Rationale |
|---|---|---:|---|---:|---|
| **Stage A Root** | `mtp_fusion.eh_proj` | `10.6M` | **`Q8_0`** | `11.3 MiB` | Runs 1× (`~0.02 ms`); feeds all 7 slots — zero speed cost, max root fidelity. |
| **Stage A Norms/Embed** | `mask_embedding`, `enorm`, `hnorm`, `gate` | `9.2K` | **`F16`/`F32`** | `<0.1 MiB` | Tiny; keep full precision. |
| **Stage B Control/Pos** | `wr_du` (×3), `attn_sink_proj` (×3), norms, scales, `rel_logits_proj`, `intra_rel_bias` | `2.9M` | **`Q8_0`/`F16`** | `~3.2 MiB` | Controls sheared relative position & sink logits; tiny & high-sensitivity. |
| **Stage B Main Attn** | `wq_du`, `gate_attn`, `wo_ud`, `wk_dv`, `wv_dv` (×3) | `78.0M` | **imatrix `Q4_K`** *(test vs `IQ4_NL`)* | `~44 MiB` | `dot4`-accelerated; strong accuracy at 4.5 bpw. |
| **Stage B FFN** | `gate_proj`, `up_proj`, `down_proj` (×3) | `169.8M` | **imatrix `Q4_K`** *(test `IQ3_XXS`/`Q3_K` on `gate/up`)* | `~95 MiB` | 53% of model params; most quant-tolerant; `Q4_K` unlocks `dot4` on 8-row FFN. |
| **Stage C Control/Pos** | `r_in`, `block_gate`, norms, scales, `rel_logits_proj`, `block_{sink,rel_bias,gate_bias}` | `1.9M` | **`Q8_0`/`F16`** | `~2.1 MiB` | Tiny & sensitive; negligible L3 footprint. |
| **Stage C Bulk (L3-Hot)** | `q_in`, `o_proj`, `k_blk_proj`, `v_blk_proj`, `corr.{gate,up,down}_proj` | `57.2M` | **imatrix `Q4_K`** *(test `IQ3_XXS`/`IQ4_XS` on `q_in`/`gate`/`up`)* | **`~32 MiB`** | Loops 7×; `Q4_K` unlocks `dot4` and fits easily in L3 (`~24–32 MiB`). |

#### How to Achieve This Cleanly
1. **Collect on-policy imatrix**: Run a small calibration script over ~200–500 on-policy Inkling-2-Mini trajectories (chat, code, reasoning, long-context) to record per-input-channel activation `∑ x²` for all linear layers in `DFly2-KV`.
2. **Extend `convert_dfly2kv.py` with `--recipe surgical-q4k` (and `--imatrix <path>`)**:
   - Pattern-match tensor names (`eh_proj`, `wr_du`, `r_in`, `attn_sink_proj`, `block_gate` → `Q8_0`; norms/scales/biases → `F16`/`F32`; bulk linears → imatrix `Q4_K`, with optional override for `gate_proj`/`up_proj`/`q_in`).
3. **Empirical A/B Matrix** (measure `τ`, draft `ms/round`, and wall-clock `tok/s`):
   - `Q8_0` (accuracy ceiling)
   - Surgical imatrix `Q4_K` (primary candidate)
   - Surgical imatrix `IQ4_NL` (verify whether `Q4_K` `dot4` beats `IQ4_NL` in wall-clock `tok/s`)
   - Mixed `Q4_K` + `IQ3_XXS`/`Q3_K` on wide FFN/Stage-C `gate/up/q_in` (test if shrinking Stage C from `~32 MiB` → `~24 MiB` helps L3 hit rate)

---

### 2.2 Draft-Only L3-Resident `output.weight` (LM Head)

#### Primary Path: Vocab-Shortlisted `Q4_K` Draft LM Head (`42–85 MiB`, L3-Hot + `dot4`)
- **Working-Set Fit**:
  - `32K` shortlist (`Q4_K`): `~42 MiB` + `~34 MiB` Stage C + `4 MiB` L22 SWA KV = **`~80 MiB` `< 128 MiB` L3** (`48 MiB` headroom).
  - `64K` shortlist (`Q4_K`): `~85 MiB` + `~34 MiB` Stage C + `4 MiB` L22 SWA KV = **`~123 MiB` `< 128 MiB` L3** (tight fit).
- **How to Build**:
  1. Rank all `200,058` tokens by empirical frequency on Inkling-2-Mini on-policy generations (chat + code + English) blended with BPE merge rank.
  2. Export `draft_lm_head.weight` (`[K, 2304]` in imatrix `Q4_K`) + `draft_lm_head.vocab_map` (`u32[K]` → full vocab ID) for `K ∈ {16384, 32768, 49152, 65536}`.
  3. Wire into engine (`--draft-lm-head <gguf>` or embedded in DFly2-KV GGUF): Stage C GEMV scores `K` rows (`dot4`!), `dfly2kv_topk` runs over `K` logits (cutting `topk × 7` from `1.11 ms` → `~0.2 ms`), and maps `idx → vocab_map[idx]`.
  4. **Lossless `T > 0` sampling**: Proposal `q(x) = 0` outside the shortlist; standard speculative rejection sampling remains mathematically exact because out-of-shortlist target tokens are sampled via `max(0, p(x) - q(x))` on rejection.

#### Backup / Alternative Option: WHT (Hadamard)-Rotated 2-Bit Full-Vocab LM Head (`~121 MiB`, Zero Vocab Cut)
- **When to try**: If vocab shortlisting loses too much `τ` on multilingual / rare-identifier / code workloads, or if we want full `200,058`-token coverage inside the `128 MiB` Infinity Cache.
- **How it works (QuIP# / SpinQuant style)**:
  1. Offline: multiply `output.weight` rows by a block-256 Walsh-Hadamard Transform (`W' = W · H₂₅₆`) to crush channel outliers, then quantize `W'` to `~2.1 bpw` (`IQ2_XXS` / `Q2_K` ≈ **`121 MiB`**).
  2. Runtime (Stage C): apply the matching in-place block-256 WHT to `h_corr` (`2304` dims = 9 blocks of 256 ≈ **`~1 µs`**, effectively free!) right before the draft LM-head GEMV.
  3. **Expected result**: Near-free 2-bit accuracy boost with 100% vocab coverage; slot 1 loads `121 MiB` from GDDR6 (`~0.24 ms`), slots 2–7 mostly hit L3.

---

### 2.3 Stage-C Confidence Early-Exit & Adaptive `W`
- **Adaptive `W`**: Already supported via `CHERRY_ADAPTIVE_W` + `deepseek`'s per-`w` CB caching.
- **Confidence Early-Exit**: If Stage-C slot `s` produces `p_top1(s) < thresh` (e.g., `0.25–0.40`), skip remaining slots `s+1..W`. Note: once Track 2.2 drops each Stage-C slot to `~0.2–0.3 ms`, always running full `W=7` becomes nearly free and maximizes `τ` (`4.49` on long context), so evaluate early-exit empirically after Track 2.2.

---

### 2.4 RDNA2 Infinity Cache (L3) Eviction Analysis *(Closed — Do NOT Pin)*
- **Hardware**: `gfx1030` has no user-space L3 way-locking in Vulkan.
- **Math**: Reloading `80–123 MiB` of Stage C + hot LM head once on slot 1 after verify costs only **`0.15–0.23 ms`**. Starving the `~19 ms` batched `Q=8` target verify of `80–123 MiB` of L3 would add **`1–3 ms`** to verify (5–20× worse).
- **Decision**: Let target verify use the full `128 MiB` L3 freely; pay `0.15 ms` once on Stage-C slot 1 so slots `2..7` stay L3-hot.

---

## Phase 3: 4-Slot Concurrency (`CHERRY_SPEC_B4` on `DFly2-KV`)
Once solo `DFly2-KV` decisively beats `DFlash-2` and is live on `:8088`:
- Revisit `CHERRY_SPEC_B4=1` (currently off by default) on top of `DFly2-KV`:
  - **0 B per-slot draft KV/conv** (scales cleanly to `--slots 4` with `-577 MiB` saved vs `DFlash-2`).
  - **0 rollback state** on heterogeneous per-slot accept counts.
  - **4× batched `output.weight` amortization**: reading draft `output.weight` once per Stage-C slot serves all 4 concurrent users simultaneously, completely eliminating the single-stream LM-head bandwidth tax.
- Also test reinvesting part of the freed `577 MiB` VRAM into a larger QSA cache (`CHERRY_QSA_CACHE_MIB=512`) to speed up long-context target verify.

---

## Concrete Execution Order & Ship Gates

1. **[Done]** Phase 1 RDNA2 kernels + `token_embd_norm` + `nsel=0` + `F1–F3` + `CHERRY_ADAPTIVE_W`.
2. **[Done]** Phase 2A (`surgical-Q4_K` `179 MiB`) & Phase 2B (`draft-lm-head-32k-Q5_K-freq.gguf` `49.6 MiB`, `643.6 → 58.7 µs/call` = `11×`, `99.5–100%` coverage, `+19.0%` mean tok/s, `0` mismatches).
3. **[In Progress — `deepseek`]** Zero-regression gates (`short.ref.f32` KL `<= 0.003506`, 4096-tok prefill `<= 1.65 s`, `59/59` tests) + clean commit & push to `origin/main` (keeping `DFlash-2` live on `:8088`).
4. **[In Progress — `hy4flash`] Forensic Root-Cause of Objective `DFly2-KV` `τ` Gap (`~2.0` vs `HANDOFF.md` `3.47–4.49`)**:
   - **4A (Target KV / 48-Visit Schedule Audit)**: Verify whether `DFLY2KV_SWA_RINGS = [17, 19]` & `DFLY2KV_FULL_SLOT = 3` are truly epilogue visits `44, 47, 46` (`L20, L23, L22`) vs mid-loop visits `20, 23, 22` — AND verify exact target KV representation (post-conv, `k_scale`, `l2_clip`, `unit_rms_norm`, `WHT`), `prev_h` (`taps[3]`), and all distance/bias signs against PyTorch `reference_model.py`.
   - **4B (Step-0 vs Step-1..10 Acceptance Breakdown)**: Measure per-step acceptance at `step 0` vs `step 1..10` (and compare GPU target `K_ctx`/`V_ctx` against PyTorch teacher if needed) so we know with 100% certainty whether acceptance collapses after `step 0` or on `step 0` itself.
   - **4C (Fix & Re-Gate)**: If 4A/4B exposes a concrete visit/KV/step bug, fix, red-team, and re-benchmark `DFly2-KV + 32K Q5_K-freq` vs `DFlash-2`.
5. **[Next — Phase 3 `CHERRY_SPEC_B4=1` 4-Slot Speculative Speedup]** (detailed in [spec_b4_fix_plan.md](file:///home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/spec_b4_fix_plan.md)):
   - Apply **R1** (`src/serve.rs:1195` `sp.keep = accepted + 1`), **B2** (`flush_batched_rewinds` before plain `spec=1` ticks), and **R3** (exact per-slot `frow` + multi-microbatch residency guard).
   - Adversarial red-team of the `CHERRY_SPEC_B4` diff before GPU testing.
   - Run **Gate C** (4 concurrent 128-tok requests at `T=0.7` and `T=0.0`): require `4/4` HTTP 200, `4/4` coherent (0 repetition), `0` GPU faults, median `> 149.82 tok/s` aggregate on `DFlash-2` (and benchmark `DFly2-KV` B4 too).
6. **[Deploy]** Commit, push, and deploy verified binary/config live on `:8088` once Gate C passes (swapping drafter to `DFly2-KV` if/when 4A–4C restores its `τ = 3.5–4.5` and beats `DFlash-2`).

---

## Live Production Start Command & Helper Script (CHERRY `:8088`)

- **Helper script**: [`~/.local/bin/cherry-inkling-start`](file:///home/vene/.local/bin/cherry-inkling-start) (`cherry-inkling-start` / `status` / `stop`).
- **Config TOML**: [`/mnt/dura/inkling/shell-cherry-inkling2.toml`](file:///mnt/dura/inkling/shell-cherry-inkling2.toml) (currently stable & optimal on **`DFlash-2 IQ4_NL-dyn-lite`**, `--slots 4`, `kvarn_hi`, `--qsa v3t`, `--ram-kv`, `CHERRY_ADAPTIVE_W=0.60`, `--draft-max 7`; will be swapped to `DFly2-KV` only if/when `DFly2-KV` beats it).
- **Exact systemd start command** (note: `bespoke-shell` takes the TOML as a **positional argument**, NO `--config`):
  ```bash
  systemd-run --user --unit=inkling2-bespoke.service \
    -p Restart=on-failure -p RestartSec=3 \
    /mnt/dura/inkling/bin/bespoke-shell /mnt/dura/inkling/shell-cherry-inkling2.toml
  ```
- **Health check**: `curl -s http://127.0.0.1:8088/health` → `{"status":"ok"}`.
