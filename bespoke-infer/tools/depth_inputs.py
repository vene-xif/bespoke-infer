#!/usr/bin/env python3
"""depth_inputs.py OUT.json — WORKPLAN S1 inputs: one cold prompt per depth, distinct prefixes (a header line naming the
point), so no point reuses another's prompt-cache checkpoint. 32k / 64k = W5 code-1 at 32k / 64k; 128k / 200k =
sim/deep200k.txt cut to 131,072 / 204,800 tokens minus the chat template's ~16 (128k from the text's end, 200k from its
start). Needs `tokenizers` (VENE: /mnt/barbara/bespoke/venv-tools/bin/python).
"""
import json, sys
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
for name, n, from_end in (("128k", 131072, True), ("200k", 204800, False)):
    head = f"[depth point {name}]\nRead this code carefully:\n"
    k = n - TEMPLATE - len(t.encode(head, add_special_tokens=False).ids)
    body = t.decode(ids[-k:] if from_end else ids[:k])
    out[name] = [{"role": "user", "content": head + body}]
for k, v in out.items():
    print(k, sum(len(t.encode(m["content"], add_special_tokens=False).ids) for m in v), "content tokens")
json.dump(out, open(sys.argv[1], "w"))
