#!/usr/bin/env python3
"""Generate the Qwen3.5-0.8B reference set (docs/recipe/PLAYBOOK.md step 1).

Reference = official HF transformers implementation on CPU, weights upcast bf16 -> f32, f32 compute.
Writes, in the layout `bespoke eval kl` reads (crates/oracle/src/refset.rs):
  OUT/all-cases.json            token ids per case
  OUT/vocab.json                valid token ids
  OUT/reference/manifest.json   + one row-major little-endian f32 [positions, vocab] file per case
  OUT/continuations.json        greedy continuations (continuation_tokens per case)
  OUT/versions.json             torch / transformers / checkpoint hashes

Usage: refgen-venv/bin/python gen_refs.py --model /mnt/off/kvpage/models/Qwen3.5-0.8B --out /mnt/off/bespoke/refs/qwen35-0.8b
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def tokenize_case(tok, case):
    if case["kind"] == "raw":
        if "long_source" in case:
            text = open(os.path.join(HERE, case["long_source"]), encoding="utf-8").read()
            return tok(text, add_special_tokens=False)["input_ids"][: case["max_tokens"]]
        return tok(case["text"], add_special_tokens=False)["input_ids"]
    rendered = tok.apply_chat_template(
        case["messages"],
        tools=case.get("tools"),
        add_generation_prompt=True,
        enable_thinking=case.get("enable_thinking", False),
        tokenize=False,
    )
    case["rendered"] = rendered
    return tok(rendered, add_special_tokens=False)["input_ids"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)

    spec = json.load(open(os.path.join(HERE, "prompts.json"), encoding="utf-8"))
    cases = [c for c in spec["cases"] if not args.only or c["id"] in args.only]
    os.makedirs(os.path.join(args.out, "reference"), exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model.eval()
    lm_head = model.get_output_embeddings()
    vocab_size = lm_head.weight.shape[0]
    print(f"model {type(model).__name__}, vocab rows {vocab_size}, tokenizer {len(tok)}", file=sys.stderr)

    inputs, manifest, conts = [], [], []
    for case in cases:
        ids = tokenize_case(tok, case)
        t0 = time.time()
        with torch.no_grad():
            x = torch.tensor([ids])
            hidden = model.model(input_ids=x).last_hidden_state[0]  # final norm applied
            path = os.path.join(args.out, "reference", f"{case['id']}.f32")
            nonfinite = 0
            with open(path, "wb") as f:
                for s in range(0, len(ids), 256):
                    logits = lm_head(hidden[s : s + 256]).float().numpy()
                    nonfinite += int((~np.isfinite(logits)).sum())
                    f.write(np.ascontiguousarray(logits, dtype="<f4").tobytes())
            gen = model.generate(x, max_new_tokens=spec["continuation_tokens"], do_sample=False)[0, len(ids):].tolist()
        dt = time.time() - t0
        print(f"{case['id']}: {len(ids)} tokens, {dt:.1f} s, continuation {tok.decode(gen)[:60]!r}", file=sys.stderr)
        inputs.append({"id": case["id"], "token_ids": ids})
        manifest.append({
            "id": case["id"],
            "logits_file": f"{case['id']}.f32",
            "shape": [len(ids), vocab_size],
            "nonfinite_count": nonfinite,
            "positions": list(range(len(ids))),
            "input_token_ids_sha256": hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest(),
        })
        conts.append({"id": case["id"], "greedy_token_ids": gen, "greedy_text": tok.decode(gen),
                      "rendered_prompt": case.get("rendered")})

    json.dump({"cases": inputs}, open(os.path.join(args.out, "all-cases.json"), "w"))
    json.dump({"valid_token_ids": list(range(len(tok)))}, open(os.path.join(args.out, "vocab.json"), "w"))
    json.dump({"model": args.model, "engine": "transformers", "dtype": "float32 (bf16 checkpoint upcast)",
               "cases": manifest}, open(os.path.join(args.out, "reference", "manifest.json"), "w"), indent=1)
    json.dump({"cases": conts}, open(os.path.join(args.out, "continuations.json"), "w"), indent=1, ensure_ascii=False)
    ckpt = {f: sha256_file(os.path.join(args.model, f)) for f in sorted(os.listdir(args.model))
            if f.endswith((".safetensors", ".json", ".jinja", ".txt"))}
    json.dump({"torch": torch.__version__, "transformers": transformers.__version__, "numpy": np.__version__,
               "python": sys.version, "threads": args.threads, "checkpoint_sha256": ckpt,
               "prompts_sha256": sha256_file(os.path.join(HERE, "prompts.json")),
               "long_source_sha256": sha256_file(os.path.join(HERE, "long-source.md"))},
              open(os.path.join(args.out, "versions.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
