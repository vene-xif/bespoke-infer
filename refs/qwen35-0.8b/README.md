# Qwen3.5-0.8B reference set

Ground truth for the skeleton core (DESIGN 1b.3, docs/recipe/PLAYBOOK.md step 1). In git: the prompts
(`prompts.json`), the long-prompt source snapshot (`long-source.md`, a copy of docs/DESIGN.md at 2026-11-08) and the
generator (`gen_refs.py`). Not in git (~11 GB): the generated set at cherry `/mnt/off/bespoke/refs/qwen35-0.8b/`
(to be mirrored to VENE `/mnt/barbara/bespoke/refs/qwen35-0.8b/`); its `versions.json` holds torch / transformers
versions and checkpoint + prompt hashes.

Reproduce:

    uv venv -p 3.12 /mnt/off/bespoke/refgen-venv
    VIRTUAL_ENV=/mnt/off/bespoke/refgen-venv uv pip install --index-url https://download.pytorch.org/whl/cpu torch
    VIRTUAL_ENV=/mnt/off/bespoke/refgen-venv uv pip install transformers safetensors numpy
    /mnt/off/bespoke/refgen-venv/bin/python gen_refs.py --model /mnt/off/kvpage/models/Qwen3.5-0.8B \
        --out /mnt/off/bespoke/refs/qwen35-0.8b

Reference: HF transformers (5.22.2, torch 2.15.0+cpu), CPU, bf16 checkpoint upcast to f32, f32 compute (the PyTorch
fallbacks for gated-delta-rule and causal-conv1d; no fla / causal_conv1d kernels). Check a candidate with
`bespoke eval kl --reference OUT/reference --candidate DIR --inputs OUT/all-cases.json --vocab OUT/vocab.json`;
greedy continuations (64 tokens) are in `OUT/continuations.json`.
