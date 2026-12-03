# 4-Slot Concurrency & `DFly2-KV` Throughput Roadmap — CHERRY (`gfx1030`)

Synthesized from read-only audits:
- [audit_4slot_serve_and_spec.md](file:///home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/audit_4slot_serve_and_spec.md) (`omp-hy4flash-worker`)
- [audit_4slot_kernels_roofline.md](file:///home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/audit_4slot_kernels_roofline.md) (`omp-deepseek-worker`)
- Drafter candidate: `shisuiki/Inkling-2-Mini-DFly2` (`DFly2-KV`, 3 layers, `320.37M` params, `0 B` draft KV/conv, `τ = 3.645` overall / `4.549` at 12–30k, `γ = 7`).

---

## 1. Hardware Roofline & Realistic Throughput Targets (`--slots 4`)

| Mode (`--slots 4`, RX 6900 XT `512 GB/s`) | Step Time | Aggregate `tok/s` | Per-Slot `tok/s` | Notes |
|---|---:|---:|---:|---|
| **Current out-of-the-box** (plain `n = 4`, spec auto-disabled) | `~25.0 ms` | **`~160 tok/s`** | `~40 tok/s` | 53% of `n = 4` roofline; fits VRAM (`15,334 / 16,368 MiB`) |
| **Optimized plain `n = 4`** (no speculation) | `~18–21 ms` | **`~190–220 tok/s`** | `~48–55 tok/s` | Hard GDDR6 roofline: `13.5 ms` (`296–299 tok/s`) |
| **4-slot + Batched DFlash-2** (`W = 7`, `n = 32`, `τ ≈ 2.5–3.0`) | `~45–48 ms` | **`~210–265 tok/s`** | `~53–66 tok/s` | Degrades at long context (local SWA-1024 draft rings only) |
| **4-slot + Batched `DFly2-KV`** (`W = 7`, `n = 32`, `τ = 3.65`) | `~44–48 ms` | **`~305–330 tok/s`** | **`~76–83 tok/s`** | Hard roofline: `~350 tok/s` (`~88 tok/s`/slot) |
| **4-slot + Batched `DFly2-KV`** (`W = 7`, `n = 32`, `τ = 4.55` @ 12–30k) | `~44–48 ms` | **`~380–415 tok/s`** | **`~95–104 tok/s`** | Hard roofline: `~436 tok/s` (`~109 tok/s`/slot) |

**Key physics**:
- `E[U(4)] = 29.12 / 128` unique experts (`6.65 GB` weights/step).
- `E[U(32)] = 111.8 / 128` unique experts (`20.1 GB` weights/step) — only **3.0×** the `n = 4` weight traffic for **8×** the candidate tokens.
- Break-even acceptance for `W = 7` (`n = 32`): **`τ > 3.02`** (at roofline) / **`τ > 2.03`** (current kernels). `W = 1` (`n = 8`) is a wash (`+7%` max).

---

## 2. VRAM Budget (`--slots 4`, `--ram-kv`, `--qsa`, `--ctx 262144`)

- Exact per-slot VRAM: **`557.2 MiB`** (SWA rings `325` + KVarN tail `84` + QSA `kc/kt/kps` `131.1` + conv `3.7` + draft conv history `13.4`).
- Slots `2 → 4`: `+1,114.4 MiB` → **`15,334 / 16,368 MiB`** (`~1,034 MiB` free; fits as-is).
- Switching DFlash-2 → **`DFly2-KV`** reclaims **`~270–310 MiB`** at 4 slots (`~130–170 MiB` smaller weights + `0 B` draft KV rings `-88 MiB` + `0 B` draft conv history `-54 MiB`).

---

## 3. 3-Phase Implementation Plan

### Phase 1 — Plain `n = 4` Wins (`160 → ~200 tok/s`, Low Risk)
1. Enable `--slots 4` in `shell-cherry-inkling2.toml` and warm CB cache for `n = 2, 3, 4`.
2. Enable **`mix32`** (`36 → 288` WGs) and **`mix_conv_fuse`** for `n = 4` singleton runs (relax `runs1` guard).
3. Optimize `n = 4` dense GEMV (`q` at `141 GB/s`) + router (`77.5 GB/s`), fix `ctrl_ks8` off-by-one at `n = 16`, and resolve `CHERRY_GATE_UP_SOA` doc/code default mismatch.

### Phase 2 — `DFly2-KV` Solo Integration (`98 → ~140–160 tok/s` Solo, `-270+ MiB` VRAM)
1. Download `shisuiki/Inkling-2-Mini-DFly2` (`model.safetensors`, `config.json`, `reference_model.py`, `HANDOFF.md`) and quantize to `IQ4_NL` / `Q8_0` GGUF (`~180–220 MiB`).
2. Implement 3-layer `I2MDFly2DraftModel` + sequential SWA-1024 `AttentiveCorrection` reading target `L20 (SWA)`, `L22 (SWA)`, and `L23 (Global, QSA-selected)` KV directly (`0 B` draft KV/conv).
3. Gate on `spec-check --widths 0,1,3,7` (`0/128` mismatches) and live acceptance length `τ` at short & 12–30k context.

### Phase 3 — 4-Slot Batched `DFly2-KV` Verify (`n = 32` → `~305–415 tok/s` Aggregate)
1. **Scheduler (`serve.rs`)**: remove `active.len() == 1` speculation gate; add batched per-slot draft + verify (`n = B * (1 + W)`) and per-slot accept/sampling.
2. **QSA multi-slot verify**: widen QSA `sel`/request rings from `8 → 32` rows with per-run union metadata (removing `same_seq` requirement so `--ram-kv` stays armed at `n = 32`).
3. **Eliminate `n = 9..32` kernel cliffs**:
   - Allow `spec == 2` at `n >= 16` to use our shipped prefill `gemm_mmq_gu_q8` (`BSOA`), `TK=64` `gemm_down`, `ctrl_gf_post`, `conv_slide`, and `ctrl_norm_prologue`.
   - Plug the `n = 9..15` dead zone (`dot4` cap 8, QSA cap 8, `mmv6_moe_dedup` `2..=8`) for partial verify batches (`B = 2, 3`).
