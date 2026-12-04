# quantkit — Bespoke's quantization kit

Reusable tooling for the quantization track (QUANT-DESIGN R9). Plan and context:
`docs/quant-study/10-sage-experiment-plan.md`; design and decision log: `docs/QUANT-DESIGN.md`.

## Setup (VENE)

- Python env: `/mnt/barbara/bespoke/venv-quant` (system torch 2.12 + CUDA via `--system-site-packages`;
  `transformers` 5.x with `qwen3_5_moe`, `safetensors`, `datasets`, `accelerate` installed in the venv).
- Run from a copy of this directory on VENE: `rsync -a --delete --exclude __pycache__ bespoke-infer/tools/quantkit
  vene@192.168.1.2:/mnt/chonker/bespoke-data/quant/kit/`, then `cd /mnt/chonker/bespoke-data/quant/kit &&
  /mnt/barbara/bespoke/venv-quant/bin/python -m quantkit …`.
- Set `HF_HOME=/mnt/chonker/bespoke-data/hf-home` (keeps caches off the root drive).
- GPU commands run under `flock /mnt/barbara/bespoke/gpu.lock …`.
- Data root: `/mnt/chonker/bespoke-data/quant/sage/` (`eval/`, `calib/`, `ref/`, `stats/`, `streams/`, `runs/`).
  Datasets: `/mnt/chonker/bespoke-data/datasets/` (WikiText-103, UltraChat-200k shards, Hermes function calling).
  Model: `/mnt/barbara/bespoke/models/Sage-A1.5-bf16`.

## Modules

| File | What |
|---|---|
| `sage.py` | Checkpoint reader; `load_layer(ck, i, device, weight_fn)` builds one Sage decoder layer from HF's own modules with our `GroupedMoE` (per-expert weights, optional recorder hook); `Head` (embeddings on CPU, final norm + lm_head on GPU). |
| `harness.py` | `Harness.run_layers` / `forward_ids`: layer-streamed forward of many sequences (hidden states in pinned host RAM, one layer on the GPU). |
| `validate.py` | E0.2 checks against HF transformers (per layer, and the full model). |
| `data.py` | Eval / calibration token sets: code (cargo-registry Rust + Python stdlib, crates split even/odd between eval and calib), prose (WikiText-103 test / train), chat (UltraChat test_sft / train_sft via the chat template), tool (Hermes function calling, 1/4 eval, rest + single-turn calib). |
| `evalkl.py` | Reference cache (final normed hidden states) and exact full-vocabulary KL; paired bootstrap comparison. |
| `formats.py` | Fake-quant formats: scalar tables (`int4`, `nl4` = IQ4_NL table, `int3`, `nl3` = Lloyd-Max, `int2`) with per-block fp16 scales and scale search; `+had` = exact randomized-Hadamard emulation (shared sign vector per layer and input kind); spec strings like `nl4-g32+had@1`. |

## Ling-3.2-air (`ling32.py`, plan bespoke-infer/cores/vene-ling32-cuda/plans/ling32-core.md)

- Env: `/mnt/barbara/bespoke/venv-ling` (torch 2.14 cu130, fla 0.5.2 for KDA, transformers 4.56.2,
  huggingface-hub < 1.0; pandas / pyarrow for `dataset`). Model: `/mnt/chonker/models/Ling-3.2-air` (FP8).
- `models.open_checkpoint` picks `ling32.Checkpoint` by `model_type` (`bailing_moe_v3*`); `ref` / `eval` / `validate`
  work unchanged. inclusionAI's modeling code is imported from the checkpoint dir as package `ling32_remote`.
- FP8 128 × 128 blocks are dequantized in F32 and rounded once to BF16 (`get`); `get_f32` gives the exact product.
- Validation (2026-11-23, `validate layers --n 1 --length 512 --layers 0,3,5`): dense KDA layer 0, MoE KDA layer 3 and
  gated-MLA layer 5 are **bit-identical** to inclusionAI's `BailingMoeV3DecoderLayer` (its own MoE block).
- Eval set: `/mnt/chonker/bespoke-data/quant/ling32/eval/eval-4x4096.{npy,json}` (code / prose / chat / tool × 4).
- KDA gate: `--kda-gate softplus` (default) or `lowerbound` (config / inclusionAI code); see plan D7 before changing.
- `gguf --model M --out DIR [--plan-only]` writes the Q4_K_M GGUF (`ling32_gguf.py`); `eval --gguf FILE
  [--gguf-only REGEX]` scores the stored file (or only the matching tensors from it) against an FP8 reference;
  `check_c.py` proves `kquants.py` byte-identical to ggml's C (`oracle/coracle.c`).

## Commands

```
python -m quantkit validate layers --model M --layers 0,3,20 [--text F]   # our layer vs HF layer (bit-identical)
python -m quantkit validate full --model M [--hf-experts eager]           # harness vs HF full model
python -m quantkit dataset eval|calib --model M --out PATH [--per-class 16 --length 2048]
python -m quantkit ref --model M --ids PATH.npy --out REF.pt              # BF16 final hidden states
python -m quantkit eval --model M --ids PATH.npy --ref REF.pt --format SPEC --out RUNDIR
```

## Validation status (2026-11-20)

- Per layer (GDN layers 0 and 20, attention layer 3): bit-identical to HF's `Qwen3_5MoeDecoderLayer` once gate and up
  are one fused matmul as in HF.
- Full model, 2 × 512 tokens: KL 0.0, top-1 100 % vs HF's full model with `experts_implementation="eager"`.
  With HF's default `grouped_mm` experts kernel the same comparison gives KL 0.0066, top-1 96.4 %: a pure kernel
  difference in BF16 — a first noise-floor data point (routing flips amplify tiny numeric differences).
- Speed: BF16 forward of the 64 × 2,048-token eval set in 55 s (10 s weight loading from page cache, 40 s compute).
