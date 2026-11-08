#!/usr/bin/env python3
"""Drive `bespoke strata-engine` the way Strata's server does (WORKPLAN 1.5 check): handshake, greedy and sampled
GEN lines (with logprobs), a longer generation, a STOP mid-generation, QUIT.

Usage: strata_proto_test.py MODEL_DIR NGRAM_DIR [CTX]   (needs the `tokenizers` Python package; stop any other
bespoke GPU process first)
"""
import subprocess
import sys
import threading
import time

import tokenizers

model, ngram = sys.argv[1], sys.argv[2]
ctx = sys.argv[3] if len(sys.argv) > 3 else "65536"
here = __file__.rsplit("/", 1)[0]
tk = tokenizers.Tokenizer.from_file(model + "/tokenizer.json")
p = subprocess.Popen([here + "/strata-engine.sh", "--serve", "--model", model, "--ngram", ngram, "--max-context", ctx],
                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open("/tmp/strata-engine-test.log", "w")
                     if False else subprocess.DEVNULL, text=True, bufsize=1)
t0 = time.time()
while True:
    line = p.stdout.readline().strip()
    print("<", line[:150])
    if line.startswith("READY") or not line:
        break
print(f"ready after {time.time() - t0:.0f}s")


def send(s):
    p.stdin.write(s + "\n")
    p.stdin.flush()


def gen(text, head, stop_after=None):
    ids = tk.encode(text).ids
    send(f"{head} {','.join(map(str, ids))}")
    toks, lps = [], 0
    while True:
        line = p.stdout.readline().strip()
        if line.startswith("T "):
            toks.append(int(line[2:]))
            if stop_after is not None and len(toks) == stop_after:
                send("STOP")
            continue
        if line.startswith("LP "):
            lps += 1
            continue
        print("<", line[:160])
        if line.startswith("DONE") or line.startswith("ERR") or not line:
            break
    print(f"  {len(toks)} tokens, {lps} LP lines: {tk.decode(toks)[:160]!r}")
    return toks


chat = ("<|im_start|>user\nWhat is the capital of France? Answer in one word.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n")
count = ("<|im_start|>user\nCount from 1 to 80 separated by spaces.<|im_end|>\n"
         "<|im_start|>assistant\n<think>\n\n</think>\n\n")
gen(chat, "GEN 16")
gen(chat, "GEN 16 temperature=0.6 top_p=0.95 top_k=20 seed=5 logprobs=2")
gen(count, "GEN 300")
gen(count, "GEN 300", stop_after=10)
send("VRAM 1024")
print("<", p.stdout.readline().strip())
send("QUIT")
p.wait(timeout=60)
print("exit", p.returncode)
