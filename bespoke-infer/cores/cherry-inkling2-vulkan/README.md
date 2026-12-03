# `cherry-inkling2-vulkan`

Custom Rust + Vulkan compute inference core for **Inkling 2 Mini** (MoE `UD-IQ3_XXS`, vision + tool calling + thinking) targeting **CHERRY** (`AMD Radeon RX 6900 XT`, `gfx1030`, 16 GiB VRAM, Mesa RADV).

> **Maintenance note:** Update the **Best Known Default Config** section below whenever the production default changes (alongside `bespoke-infer/configs/shell-cherry-inkling2.toml` and `/mnt/dura/inkling/shell-cherry-inkling2.toml`).

## Best Known Default Config

- **Target weights**: `/mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf`
- **QSA indexer**: `/mnt/dura/models/inkling2/qsa-indexer/inkling2-qsa-indexer-v3t.bin` (`--ram-kv` pins full-layer KV pool in host RAM, freeing ~3.6 GiB VRAM)
- **KV recipe (`kvarn_hi`)**:
  `full=kvarn6:kvarn6,kvarn6:kvarn6,kvarn6:kvarn6,kvarn5:kvarn5,kvarn5:kvarn5,kvarn5:kvarn4,kvarn5:kvarn4,kvarn4:kvarn4;swa=f16:f16`
- **Speculative drafter**: **DFlash-2 `IQ4_NL-dyn-lite`** (`/mnt/dura/models/inkling2/dflash2-Inkling-2-Mini-IQ4_NL-dyn-lite.gguf`, **346 MiB**, −156 MiB vs `Q8_0`: 5-layer block-diffusion drafter quantized to `IQ4_NL` with on-policy + VENE `v3+ultrachat` imatrix, keeping the 6 high-outlier tensors `fc.weight`, `selector.hidden.weight`, `blk.0.attn_{q,k,v}.weight`, and `blk.4.ffn_down.weight` in `Q8_0`; fixed 21.9 MiB SWA rings, no 131k ctx ceiling).
- **Draft width & adaptive gate**: `--draft-max 7` + `CHERRY_ADAPTIVE_W=0.45` (100% lossless; prunes low-confidence tail tokens using DFlash-2's calibrated T=1 cumulative confidence + exact `m`-row target verify). `CHERRY_DFLASH2_TOPK` defaults to 32 (full candidate set).
- **Prefill & Decode kernel defaults**: `CHERRY_MMQ=1` (`v_dot4_i32_i8` `gemm_mmq` + `gemm_mmq_v5` with hoisted `Q8_1` `x_quant`, `wave32`, dense `TK=64`, `IQ3` 256-entry sign-mask LUT, packed `NVFP4` LUT) + `CHERRY_ATTN_PF_F16=1` (FlashAttention-2 2-phase block-softmax, trimmed 13.3 KiB LDS, `wave32`); decode `v20` `mmv6` (`UNR=1`/`XLDS=0`/`-situ` tuning), `conv_kv_fused`, `mix_a_conv` (−93 epochs), `attn3`+`kv_commit` grouped indirects (−48 epochs), bit-exact P5 `NVFP4` MoE dedup (`router_dedup`+`mmv6_moe_dedup`), and wave-rich `ctrl_down_ks8`+`ctrl_post_w4`.
- **Measured throughput (RX 6900 XT, `gfx1030`)**:
  - **Prefill (`chunk=1024`)**: **`1,600 tok/s`** @ 4,096 tok (`2.56s`, **+79%** vs `4.58s` `gemm2`, `KL = 2.91e-4`, `top1_match=1`) and **`1,481 tok/s`** @ 16,384 tok (`11.06s`, **+66%** vs `18.35s`, `KL = 2.56e-4`).
  - **Decode & Verify (`depth=0`, `spec-check` 0 mismatches)**: **`11.8 ms/step` (`84.8 tok/s`, +25.3%)** solo `n=1` (all 4 big decode GEMVs at `94.4%–99.7%` of `502 GB/s` DRAM ceiling), **`34.4 ms`** `n=4` verify (+18.6%), **`36.4 ms`** `n=8` verify (+20.4%).
  - **Live DFlash-2 `T=1.0` (`IQ4_NL-dyn-lite @ 0.45`, pre-Wave-7 baseline)**: 101.8 mean / 99.9 geo-mean tok/s on 12×512 (exact parity with `Q8_0`, −156 MiB VRAM, ~12.85 GiB / 16.37 GiB VRAM).

### Direct Core Command

```bash
CHERRY_KV="full=kvarn6:kvarn6,kvarn6:kvarn6,kvarn6:kvarn6,kvarn5:kvarn5,kvarn5:kvarn5,kvarn5:kvarn4,kvarn5:kvarn4,kvarn4:kvarn4;swa=f16:f16" \
CHERRY_ADAPTIVE_W="0.45" \
CHERRY_MMQ="1" \
CHERRY_ATTN_PF_F16="1" \
CHERRY_RESERVE_MIB="384" \
/mnt/dura/inkling/bin/cherry-inkling2-vulkan \
  --model /mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf \
  --device 03:00.0 \
  --qsa /mnt/dura/models/inkling2/qsa-indexer/inkling2-qsa-indexer-v3t.bin \
  --ram-kv \
  serve \
  --addr 127.0.0.1:8098 \
  --name inkling-2-mini \
  --hf /mnt/dura/models/inkling2/hf \
  --slots 2 \
  --ctx 262144 \
  --kv "$CHERRY_KV" \
  --state-slots 32 \
  --host-pages 4096 \
  --draft /mnt/dura/models/inkling2/dflash2-Inkling-2-Mini-IQ4_NL-dyn-lite.gguf \
  --draft-max 7
```

## Key Knobs

| Knob | Default | Notes |
|---|---|---|
| `--ctx` | `262144` | **Single source of truth** for context length: automatically derives QSA cache size, `--ram-kv` page count, and drafter floor. `--qsa` enforces `ctx <= 262144` (omit `--qsa` for >256k experiments). |
| `CHERRY_KV` / `--kv` | `kvarn_hi` | KVarN v2 mixed-precision full-layer KV + `f16` SWA rings (`0.00118` deep32k KL vs f16). |
| `CHERRY_ADAPTIVE_W` | `0.45` | DFlash-2 / DFly2-KV adaptive `W ∈ [1..draft_max]`: `0`/`off`/`false` = fixed width, `1`/`true` = threshold `0.45`, `util` = placeholder per-width ms curve, `util:c0,c1,...,c7` = calibrated curve (expected tokens / step cost), any other float in `(0,1]` = explicit threshold. Both selector drafters bypass the fixed-width device handoff when adaptive is on (the draft's per-slot T=1 confidences are only available after it runs); their per-`w` draft CBs are reused. |
| `CHERRY_DFLASH2_TOPK` | `32` | Number of DFlash-2 selector candidates walked per slot (clamped `1..=32`); confidences stay at fixed `out_q[224..230]` so adaptive W is independent of topk. |
| `CHERRY_DFLY2KV_DENSE_GLOBAL` | `0` (off) | DFly2-KV full-slot (L23) dense context read: `0`/unset keeps the sparse `sel[]` + window read and the previous `part` size (zero extra VRAM); `1` = dense `[0, p0)` below the 32768-token cap; `N` = below N tokens (clamped to 32768, ~12.3 MiB `part`). Independent of it, a round whose target pass wrote no `sel[]` row (prefill / short-dense) reads densely while `p0 <= qw + 4*k_full + 31`, which costs no extra chunks and keeps the remote keys instead of a window-only draft (B1/B3). |
| `CHERRY_RESERVE_MIB` | `384` | VRAM pool-sizing headroom required when combining QSA + drafter + `--ram-kv`. |
| `CHERRY_GATE_UP_SOA` | `1` | Load-time SoA repack of `ffn_gate_up_exps` (IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS) into 32 B-aligned expert-local planes (`d` / qs+aux / qh,sc): one Aligned-8 `uvec2` per 8-lane row group instead of the 2-byte-granular rebuilds, zero extra VRAM, bit-identical. `0` uploads the canonical GGUF bytes for the engine A/B (`selftest --filter soa`, `bench-mmv`). |
| `CHERRY_GU_BSOA` | `0` | fmt 6/7/8/9 (`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`) `ffn_gate_up_exps` only: in-place byte permutation to **tile64** BSOA planes (`d` `[tile][sb][64]`, qs `[tile][bi][half][64]` with u16 q for fmt 6, extra `[tile][bi][64]` with u8/u16/u32 by format). One tensor, **zero extra VRAM**; exact byte counts 1,368,576 / 1,534,464 / 1,700,352 / 2,032,128 B per expert. Prefill uses `gemm_mmq_gu_q8` `RAW=0`/`SOA=2`; decode / spec=2 verify use `mmv6` `SOA=2` with the fixed RPW=32/LPR=2, WAVES=4, SGN=1, TLDS=1, XLDS=2, UNR=0 reader (local xor4/xor2/xor1 tree, bit-identical to canonical; no min-wgs/WAVES clamp). Strict `0`/`1`, panics on any other value or with `AUX_EMU=1`; replay bit 27 and the `-bsoa` tune key keep CBs/choices isolated, and a stale 3416 choice is ignored. `CANDIDATES_VERSION` stays 27. Opt-in until the in-engine shaderstats, `selftest --filter bsoa`, decode/spec-check and ABBA gates pass. |
| `--draft` | `dflash2-...-IQ4_NL-dyn-lite.gguf` | 346 MiB Dynamic `IQ4_NL` + imatrix (default, parity with `Q8_0` at `T=1.0`, −156 MiB VRAM). Alternatives: `dflash2-...-Q8_0.gguf` (502 MiB) or legacy `dspark-Inkling-2-Mini-intuit-Q8_0.gguf` (`--draft-max 3`, `CHERRY_ADAPTIVE_W=0`, 131k ctx cap). Disable with `--no-draft` or `CHERRY_NO_SPEC=1`. |
| `--draft-lm-head` | unset | Optional Q4_K/Q5_K/Q6_K hot-vocabulary shortlist head for a DFly2-KV drafter (Phase 2B; also `CHERRY_DRAFT_LM_HEAD`, the flag wins). Stage C scores the 32K shortlist (58.7 us/call) instead of the full `output.weight` (643.6 us/call) and `draft_lm_head_map` maps shortlist rows back to real token ids; +50 MiB VRAM (229 vs 179 MiB drafter). With `--raw-copy` the head is a verbatim row copy of `output.weight` (no requantization). Ignored for DFlash-2. |
| `--slots` / `--state-slots` / `--host-pages` | `2` / `32` / `4096` | Concurrent active sequences and lazy host-RAM KV parking pool (~12.6 GiB max RAM). |
| `CHERRY_PF_CTRL_FUSE_IO` | `1` | Plain-prefill-only fused gain+forget+gate epilogue (`gemm2_gf_post`, replay bit 15): one RM=4 / RN=8 / TK=16 dispatch writes the exact L-004 gate result to `dst`, followed by the unchanged `rmsnorm_n` when a post norm exists. Strict `0`/`1`, default `1`; GPU-verified 100% bitwise identical (KL 0.000000) and paired ABBA 4096-token prefill 1.66 s -> 1.65 s. Allowed under `AUX_PROF=1` for exact `ctrl_gf_post` timing; decode and `spec=2` are unchanged. The old Fusion B (32x32 single-pass ctrl_down) was reverted; its KS=16 successor is `CHERRY_PF_CTRL_NORM_PROLOGUE`. |
| `CHERRY_PF_CONV_SLIDE` | `0` | Mode-0 prefill conv sliding window (`conv.comp` `SLIDE=32`, replay bit 22): one invocation handles 32 consecutive tokens, loads `w[c][0..3]` once and calls `xin()` once per token, re-priming the 3-token history at every seq/r0 boundary. Active only on plain prefill with `n >= 64`; decode, `spec=2`, emulation and `spec=2` verify stay untouched, FMA order unchanged. Strict `0`/`1`, default `0` until the paired ABBA/KL gate lands; allowed under `AUX_PROF=1` for exact `conv` timing. |
| `CHERRY_PF_CTRL_NORM_PROLOGUE` | `1` | Plain-prefill-only zero-roundtrip ctrl_down via `gemm2.comp` `NORM` (constant_id 13, replay bit 30): `ctrl` modes 3/4 write only `inv_rms[r][half]` into the first `n*2` floats of `c.cg`; the unchanged 64x128 / TK=16 / KS=16 GEMM scales raw `cur`/`msg` loads from LDS instead of reading the normalized concat. Owner-verified 100% bitwise identical (KL 0.000000) and paired ABBA: ctrl_down 55.1 -> 47.1 ms, ctrl 18.8 -> 13.6 ms, 1.63 s / 2513 tok/s. Strict `0`/`1`, default `1` (`=0` restores the shipped path), allowed under `AUX_PROF=1`. Decode, `spec=2`, emulation and `AUX_SKIP=ctrl` are untouched. |
| `CHERRY_SPEC_B4` | `0` | Phase 3 opt-in for batched DFly2-KV speculation: attaches up to 4 slots (only `DraftKind::Dfly2Kv`, 0 B draft KV/conv), drafts each slot with its own BAR ctl, and verifies all slots in ONE spec=2 batch (n = Σ(1+W_i) <= 32). It also arms the prefill-family GEMMs/ctrl arms for n>=16 verify rows, which changes the last-bit reduction order — solo decode bit-identity no longer applies. Strict `0`/`1`; `0` keeps the shipped bit-lossless 8-row rounds and the 8-row QSA path byte-identical. GPU Gate C (2026-12-03, 4 slots x 128 tok, DFly2-KV Q4_K + 32K Q5_K head, `--draft-max 7`, adaptive W 0.60): **85.5 / 87.2 tok/s (T=0.7 / 0.0) vs 132.2 / 134.8 plain `n=4`** at 57-60 % acceptance - correct (4/4 coherent, 0 GPU faults) but **-35 % aggregate**, so the default stays `0`; see LOG L-091. No DFlash-2 ring duplication is added. |

## Build, Verify & Deploy

```bash
# Build release binary
cargo build --release --manifest-path bespoke-infer/cores/cherry-inkling2-vulkan/Cargo.toml

# Verification (stop inkling2-bespoke.service first so VRAM is free!)
BIN=/mnt/off/bespoke/target/bespoke-inkling/release/cherry-inkling2-vulkan
$BIN --device 03:00.0 selftest --filter dflash2
CHERRY_KV="$KV" CHERRY_ADAPTIVE_W=0.45 CHERRY_RESERVE_MIB=384 \
  $BIN --model /mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf \
  --device 03:00.0 --qsa /mnt/dura/models/inkling2/qsa-indexer/inkling2-qsa-indexer-v3t.bin --ram-kv \
  spec-check --draft /mnt/dura/models/inkling2/dflash2-Inkling-2-Mini-Q8_0.gguf --draft-max 7 --prompt 300 --gen 128

# Live deploy (bespoke-shell serves Web UI + OpenAI API on :8088, core on :8098)
systemctl --user stop inkling2-bespoke.service
cp -f /mnt/off/bespoke/target/bespoke-inkling/release/cherry-inkling2-vulkan /mnt/dura/inkling/bin/cherry-inkling2-vulkan
cp -f bespoke-infer/configs/shell-cherry-inkling2.toml /mnt/dura/inkling/shell-cherry-inkling2.toml
systemd-run --user --unit=inkling2-bespoke --description="Inkling 2 Mini bespoke-shell" --collect /home/vene/.local/bin/inkling2_bespoke fg
curl -s http://127.0.0.1:8088/health
```

**Rollback:** Known-good fallback lives in `/mnt/dura/inkling/lkg-L013/` (git tag `lkg-L013`). Never overwrite it.

## Future Ideas / Research Backlog

- **Shifter Quantization (SQ4/SQ8, [arXiv:2611.33080](https://arxiv.org/abs/2611.33080)) for compute-bound dense GEMMs**: RX 6900 XT (`gfx1030`) has no FP16 matrix cores (and RADV ACO does not emit `v_dot2_f32_f16`), but it does have native `v_dot4_i32_i8` (`dotPacked4x8EXT`, 2× FP32 rate) and `v_dot8_i32_i4` (4× FP32 rate). Re-quantizing dense attention projections (`Q/K/V/O`), `lm_head`, and/or the vision encoder to `SQ4`/`SQ8` with integer dot-product GEMM shaders could speed up long-context prefill and image encoding without touching the bandwidth-bound MoE `IQ3_XXS` experts.

