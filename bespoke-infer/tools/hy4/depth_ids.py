#!/usr/bin/env python3
"""depth_ids.py OUTDIR — Hy4-Flash prompt token ids for the depth points (bespoke-infer/cores/vene-hy4-cuda/plans/hy4-core.md P0.2): 8k / 32k / 128k /
256k tokens of code (sim/deep200k.txt, continued with the repo's Rust sources for 256k), each wrapped in the chat
template as one user turn ending with the assistant's generation prompt (thinking on). Writes OUTDIR/{8k,32k,128k,256k}.ids
(whitespace-separated ids). 256k = 261,120 tokens so 512 decoded tokens fit a 262,144 context. Needs `tokenizers`."""
import glob, os, sys
import tokenizers

OUT = sys.argv[1]
TOK = "/mnt/barbara/bespoke/models/Hy4-Flash-Maya-M/tokenizer.json"
DEEP = "/mnt/barbara/bespoke/sim/deep200k.txt"
REPO = "/mnt/chonker/projects/bespoke"
t = tokenizers.Tokenizer.from_file(TOK)
T = ":opensource"
S, M, E = f"<｜hy_start{T}｜>", f"<｜hy_middle{T}｜>", f"<｜hy_end{T}｜>"
head = S + "system" + M + f"<｜reasoning_mode{T}｜>reasoning_effort:high" + E + S + "user" + M
tail = "\n\nSummarize what this code does and point out one bug." + E + S + "assistant" + M + f"<think{T}>"
hid = t.encode(head, add_special_tokens=False).ids
tid = t.encode(tail, add_special_tokens=False).ids
body = t.encode(open(DEEP).read(), add_special_tokens=False).ids
extra = "\n".join(open(p).read() for p in sorted(glob.glob(f"{REPO}/bespoke-infer/**/*.rs", recursive=True)))
body2 = body + t.encode("\n" + extra, add_special_tokens=False).ids
os.makedirs(OUT, exist_ok=True)
for name, n in (("8k", 8192), ("32k", 32768), ("128k", 131072), ("256k", 261120)):
    k = n - len(hid) - len(tid)
    src = body2 if k > len(body) else body
    assert len(src) >= k, (name, len(src), k)
    ids = hid + src[:k] + tid
    open(f"{OUT}/{name}.ids", "w").write(" ".join(map(str, ids)))
    print(name, len(ids))
