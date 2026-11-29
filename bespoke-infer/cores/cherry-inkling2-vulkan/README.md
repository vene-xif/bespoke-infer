# `cherry-inkling2-vulkan`

Custom Rust + Vulkan compute inference core for **Inkling 2 Mini** (MoE `UD-IQ3_XXS`, vision + tool calling + thinking) targeting **CHERRY** (`AMD Radeon RX 6900 XT`, `gfx1030`, 16 GiB VRAM, Mesa RADV).

> **Maintenance note:** Update the **Best Known Default Config** section below whenever the production default changes (alongside `bespoke-infer/configs/shell-cherry-inkling2.toml` and `/mnt/dura/inkling/shell-cherry-inkling2.toml`).

## Best Known Default Config

- **Target weights**: `/mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf`
- **QSA indexer**: `/mnt/dura/models/inkling2/qsa-indexer/inkling2-qsa-indexer-v3t.bin` (`--ram-kv` pins full-layer KV pool in host RAM, freeing ~3.6 GiB VRAM)
- **KV recipe (`kvarn_hi`)**:
  `full=kvarn6:kvarn6,kvarn6:kvarn6,kvarn6:kvarn6,kvarn5:kvarn5,kvarn5:kvarn5,kvarn5:kvarn4,kvarn5:kvarn4,kvarn4:kvarn4;swa=f16:f16`
- **Speculative drafter**: **DFlash-2** (`/mnt/dura/models/inkling2/dflash2-Inkling-2-Mini-Q8_0.gguf`, 5-layer Q8_0 block-diffusion drafter, fixed 21.9 MiB SWA rings, no 131k ctx ceiling)
- **Draft width & adaptive gate**: `--draft-max 7` + `CHERRY_ADAPTIVE_W=0.45` (100% lossless; prunes low-confidence tail tokens using DFlash-2's calibrated T=1 cumulative confidence + exact `m`-row target verify)
- **Measured throughput (RX 6900 XT, `T=0`, 256 tok/prompt, 0 mismatches)**: **114.8 tok/s median / 111.7 tok/s geo-mean** (`code 103.9`, `math 125.6`, `json 130.6`, `chat 91.2`; vs `87.3` median for Intuit DSpark `W=3`), **~12.96 GiB / 16.37 GiB VRAM**.

### Direct Core Command

```bash
CHERRY_KV="full=kvarn6:kvarn6,kvarn6:kvarn6,kvarn6:kvarn6,kvarn5:kvarn5,kvarn5:kvarn5,kvarn5:kvarn4,kvarn5:kvarn4,kvarn4:kvarn4;swa=f16:f16" \
CHERRY_ADAPTIVE_W="0.45" \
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
  --draft /mnt/dura/models/inkling2/dflash2-Inkling-2-Mini-Q8_0.gguf \
  --draft-max 7
```

## Key Knobs

| Knob | Default | Notes |
|---|---|---|
| `--ctx` | `262144` | **Single source of truth** for context length: automatically derives QSA cache size, `--ram-kv` page count, and drafter floor. `--qsa` enforces `ctx <= 262144` (omit `--qsa` for >256k experiments). |
| `CHERRY_KV` / `--kv` | `kvarn_hi` | KVarN v2 mixed-precision full-layer KV + `f16` SWA rings (`0.00118` deep32k KL vs f16). |
| `CHERRY_ADAPTIVE_W` | `0.45` | Cumulative confidence threshold for DFlash-2 adaptive `W ∈ [1..draft_max]`. Tuned across code/math/JSON/chat on RX 6900 XT. Set `0` for fixed `--draft-max`. |
| `CHERRY_RESERVE_MIB` | `384` | VRAM pool-sizing headroom required when combining QSA + drafter + `--ram-kv`. |
| `--draft` | `dflash2-...-Q8_0.gguf` | Alternative: `dspark-Inkling-2-Mini-intuit-Q8_0.gguf` (`--draft-max 3`, `CHERRY_ADAPTIVE_W=0`, 131k drafter ctx cap). Disable speculation with `--no-draft` or `CHERRY_NO_SPEC=1`. |
| `--slots` / `--state-slots` / `--host-pages` | `2` / `32` / `4096` | Concurrent active sequences and lazy host-RAM KV parking pool (~12.6 GiB max RAM). |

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
