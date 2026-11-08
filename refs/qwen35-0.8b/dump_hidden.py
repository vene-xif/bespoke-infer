#!/usr/bin/env python3
"""Debug aid for bring-up: per-layer hidden states (f32) of one reference case, for checking GPU blocks layer by layer.
Writes OUT/hidden/<case>.f32 as [n_layers + 1, positions, hidden] (index 0 = embeddings, i = after layer i; the last
entry is before the final norm) plus <case>.json with the shape.
Usage: refgen-venv/bin/python dump_hidden.py --model M --out OUT --case prose_en"""
import argparse, json, os
import numpy as np, torch
from transformers import AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--out", required=True); ap.add_argument("--case", required=True)
a = ap.parse_args()
ids = next(c for c in json.load(open(os.path.join(a.out, "all-cases.json")))["cases"] if c["id"] == a.case)["token_ids"]
m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).eval()
with torch.no_grad():
    hs = m.model(input_ids=torch.tensor([ids]), output_hidden_states=True).hidden_states
arr = np.stack([h[0].numpy() for h in hs]).astype("<f4")
os.makedirs(os.path.join(a.out, "hidden"), exist_ok=True)
arr.tofile(os.path.join(a.out, "hidden", f"{a.case}.f32"))
json.dump({"shape": list(arr.shape)}, open(os.path.join(a.out, "hidden", f"{a.case}.json"), "w"))
print(a.case, arr.shape)
