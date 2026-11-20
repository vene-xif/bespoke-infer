"""Eval and calibration token sets (plan E0.3 / E0.5).

Four text classes — code, prose, chat, tool — each packed into fixed-length sequences of token ids. Eval and
calibration draw from disjoint sources (different splits / files / crates), so a quantizer calibrated on one is never
scored on its own data. Output: <out>.npy (int32 [n_seq, seq_len]) + <out>.json (manifest: class and source per row).
"""
from __future__ import annotations

import glob
import json
import random
from pathlib import Path

import numpy as np

DS = "/mnt/chonker/bespoke-data/datasets"
CARGO = str(Path.home() / ".cargo/registry/src")
PYLIB = "/usr/lib/python3.12"


def _crates(split: str) -> list[str]:
    dirs = sorted(glob.glob(f"{CARGO}/*/*/"))
    return [d for i, d in enumerate(dirs) if (i % 2 == 0) == (split == "eval")]


def code_docs(split: str, rng: random.Random):
    files = []
    for d in _crates(split):
        files += sorted(glob.glob(f"{d}**/*.rs", recursive=True))
    py = sorted(glob.glob(f"{PYLIB}/*.py"))
    files += [f for i, f in enumerate(py) if (i % 2 == 0) == (split == "eval")]
    rng.shuffle(files)
    for f in files:
        try:
            t = open(f, encoding="utf-8").read()
        except (UnicodeDecodeError, OSError):
            continue
        if len(t) > 400:
            yield f"// {Path(f).name}\n{t}", f


def prose_docs(split: str, rng: random.Random):
    import pandas as pd
    if split == "eval":
        files = [f"{DS}/Salesforce__wikitext/wikitext-103-raw-v1/test-00000-of-00001.parquet"]
    else:
        files = [f"{DS}/Salesforce__wikitext/wikitext-103-raw-v1/train-00000-of-00002.parquet"]
    lines = []
    for f in files:
        lines += pd.read_parquet(f)["text"].tolist()
    # WikiText stores one paragraph per row with " = Title = " heading rows; regroup into articles.
    arts, cur = [], []
    for ln in lines:
        if ln.startswith(" = ") and not ln.startswith(" = = ") and cur:
            arts.append("".join(cur))
            cur = []
        cur.append(ln)
    if cur:
        arts.append("".join(cur))
    rng.shuffle(arts)
    for i, a in enumerate(arts):
        if len(a) > 1000:
            yield a, f"wikitext-103:{split}:{i}"


def chat_docs(split: str, rng: random.Random, tok):
    import pandas as pd
    f = (f"{DS}/HuggingFaceH4__ultrachat_200k/data/test_sft-00000-of-00001-f7dfac4afe5b93f4.parquet" if split == "eval"
         else f"{DS}/HuggingFaceH4__ultrachat_200k/data/train_sft-00000-of-00003-a3ecf92756993583.parquet")
    df = pd.read_parquet(f)
    idx = list(range(len(df)))
    rng.shuffle(idx)
    for i in idx:
        msgs = [{"role": m["role"], "content": m["content"]} for m in df.iloc[i]["messages"]]
        yield tok.apply_chat_template(msgs, tokenize=False), f"ultrachat:{split}:{df.iloc[i]['prompt_id']}"


def tool_docs(split: str, rng: random.Random, tok):
    f = f"{DS}/NousResearch__hermes-function-calling-v1/func-calling.json"
    rows = json.load(open(f))
    rows = [r for i, r in enumerate(rows) if (i % 4 == 0) == (split == "eval")]
    if split != "eval":
        rows += json.load(open(f"{DS}/NousResearch__hermes-function-calling-v1/func-calling-singleturn.json"))
    rng.shuffle(rows)
    role = {"system": "system", "human": "user", "gpt": "assistant", "tool": "tool"}
    for r in rows:
        msgs = [{"role": role[m["from"]], "content": m["value"]} for m in r["conversations"] if m["from"] in role]
        try:
            text = tok.apply_chat_template(msgs, tokenize=False)
        except Exception:
            continue
        yield text, f"hermes-fc:{split}:{r.get('id', '?')}"


def pack(docs, tok, n_seq: int, seq_len: int):
    """Concatenate documents (EOS-separated) and cut into n_seq rows of seq_len tokens."""
    eos = tok.eos_token_id
    buf, rows, sources, cur_src = [], [], [], []
    for text, src in docs:
        ids = tok(text, add_special_tokens=False).input_ids + [eos]
        buf += ids
        cur_src.append(src)
        while len(buf) >= seq_len:
            rows.append(buf[:seq_len])
            sources.append(cur_src[:])
            buf = buf[seq_len:]
            cur_src = cur_src[-1:]
            if len(rows) == n_seq:
                return rows, sources
    raise SystemExit(f"ran out of text: {len(rows)} of {n_seq} rows")


def build(model: str, split: str, per_class: int, seq_len: int, out: str, seed: int = 1234):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model)
    gens = {
        "code": lambda r: code_docs(split, r),
        "prose": lambda r: prose_docs(split, r),
        "chat": lambda r: chat_docs(split, r, tok),
        "tool": lambda r: tool_docs(split, r, tok),
    }
    all_rows, manifest = [], []
    for cls, g in gens.items():
        rows, srcs = pack(g(random.Random(seed)), tok, per_class, seq_len)
        all_rows += rows
        manifest += [{"class": cls, "sources": s[:4] + (["…"] if len(s) > 4 else [])} for s in srcs]
        print(f"{cls}: {len(rows)} × {seq_len}")
    arr = np.asarray(all_rows, dtype=np.int32)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.save(out + ".npy", arr)
    json.dump({"split": split, "seq_len": seq_len, "per_class": per_class, "seed": seed, "rows": manifest},
              open(out + ".json", "w"), indent=1)
    print(f"wrote {out}.npy {arr.shape}")
