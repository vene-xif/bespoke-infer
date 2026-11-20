#!/usr/bin/env python3
"""depth_inputs.py OUT.json — WORKPLAN S1 inputs: one cold prompt per depth, distinct prefixes (a header line naming the
point), so no point reuses another's prompt-cache checkpoint. 32k / 64k = W5 code-1 at 32k / 64k; 128k / 200k =
sim/deep200k.txt cut to 8,192 (S5 step maps; from the text's middle) / 131,072 / 204,800 tokens minus the chat template's ~16 (128k from the text's end, 200k from its
start); 256k = all of deep200k.txt (237k tokens) continued with turnbench's corpus (repo source) to 261,120 tokens
(255 x 1,024: a 262,144-position context keeps room for the 512 decoded tokens). Needs `tokenizers` (VENE: /mnt/barbara/bespoke/venv-tools/bin/python).
"""
import json, os, sys
import tokenizers

TOK = "/mnt/barbara/bespoke/models/Qwen3.8-Flash-Next-exl3-3.18bpw_h6_ng8/tokenizer.json"
DEEP = "/mnt/barbara/bespoke/sim/deep200k.txt"
W5 = "/mnt/chonker/projects/backends-ab/w5-prompts-rafid-clean.json"
TEMPLATE = 16  # tokens the chat template adds around one user message (checked against prompt_n)

t = tokenizers.Tokenizer.from_file(TOK)
code1 = next(c for c in json.load(open(W5))["cases"] if c["name"] == "code-1")["depths"]
out = {}
for name, d in (("32k", "32k"), ("64k", "64k")):
    msgs = [dict(m) for m in code1[d]["messages"]]
    msgs[0]["content"] = f"[depth point {name}]\n" + msgs[0]["content"]
    out[name] = msgs
ids = t.encode(open(DEEP).read(), add_special_tokens=False).ids
sys.path.insert(0, "/mnt/chonker/bespoke-data/scratch/xolotl/tools")
from turnbench import corpus  # noqa: E402
ids256 = ids + t.encode("\n" + corpus(), add_special_tokens=False).ids
for name, n, at in (("8k", 8192, "mid"), ("128k", 131072, "end"), ("200k", 204800, "start"), ("256k", 261120, "start")):
    head = f"[depth point {name}]\nRead this code carefully:\n"
    k = n - TEMPLATE - len(t.encode(head, add_special_tokens=False).ids)
    m = len(ids) // 2
    src = ids256 if name == "256k" else ids
    assert len(src) >= k, (name, len(src), k)
    body = t.decode({"start": src[:k], "end": src[-k:], "mid": src[m:m + k]}[at])
    out[name] = [{"role": "user", "content": head + body}]
for k, v in out.items():
    print(k, sum(len(t.encode(m["content"], add_special_tokens=False).ids) for m in v), "content tokens")
json.dump(out, open(sys.argv[1] + ".tmp", "w"))
os.replace(sys.argv[1] + ".tmp", sys.argv[1])
