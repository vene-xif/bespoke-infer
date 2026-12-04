#!/usr/bin/env python3
"""calib_inputs.py OUT.json [N] [SEED] — draft-policy calibration prompts (bespoke-infer/cores/vene-flashnext-cuda/plans/draft-policy-calibration.md §1 noise
factors): N (default 8) prompts per (depth, content) cell, depths 8k / 32k / 128k / 256k, content code / prose.

code: a slice of repository source (ngstat train-py / train-rs, draft-head w1-corpus) and a code-writing task, so the
decoded text is code. prose: a slice of chat transcripts (ngstat train-wild0 / train-hermes0) and an essay-type task, so
the decoded text is prose. Slices start at seeded random line boundaries; each prompt has a distinct header line (no
prompt shares a prefix with another). Prompt sizes count the chat template (~16 tokens) and leave room for 1,024 decoded
tokens at 256k (context 262,144). Output: {"cells": {"8k-code": [messages, ...], ...}}.
Needs `tokenizers` (VENE: /mnt/barbara/bespoke/venv-tools/bin/python).
"""
import json, random, sys
import tokenizers

TOK = "/mnt/barbara/bespoke/models/Qwen3.8-Flash-Next-exl3-3.18bpw_h6_ng8/tokenizer.json"
POOLS = {
    "code": ["/mnt/barbara/bespoke/ngstat/train-py.txt", "/mnt/barbara/bespoke/ngstat/train-rs.txt",
             "/mnt/barbara/bespoke/draft-head/w1-corpus.txt"],
    "prose": ["/mnt/barbara/bespoke/ngstat/train-wild0.txt", "/mnt/barbara/bespoke/ngstat/train-hermes0.txt"],
}
DEPTHS = {"8k": 8192, "32k": 32768, "128k": 131072, "256k": 261120}
TEMPLATE = 16
TASKS = {
    "code": [
        "Write a new module in the same language that adds a command-line interface around the code above. Output only the complete code.",
        "Write thorough unit tests for the last few functions above. Output only code.",
        "Rewrite the last function above for clarity and speed, keeping its behaviour. Output only the full new version.",
        "Implement a small caching layer for the code above, as complete code with comments.",
        "Port the last 60 lines above to Python, or to Rust if they are Python. Output only code.",
        "Add structured logging and error handling to the last function above. Output the complete revised code.",
        "Write a benchmark harness for the code above. Output only code.",
        "Extend the code above with a configuration loader (file and environment variables). Output only code.",
    ],
    "prose": [
        "Write a long, detailed essay on the main themes of the conversations above.",
        "Summarize the conversations above as a narrative report for a general reader, in full paragraphs.",
        "Write a reflective blog post inspired by the last conversation above.",
        "Explain in plain prose what the people in these conversations were trying to achieve and how well the answers served them.",
        "Write a short story that weaves together three topics from the conversations above.",
        "Write a critical review of the assistant's answers above, with examples, in essay form.",
        "Write a long letter to a friend describing what you learned from the conversations above.",
        "Write a detailed lecture introduction on the subject that comes up most often above.",
    ],
}


def main():
    out, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8
    t = tokenizers.Tokenizer.from_file(TOK)
    # SEED: another seed gives held-out prompts (other slices, the tasks rotated) for confirmation runs
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 20261119
    rng = random.Random(seed)
    rot = 0 if seed == 20261119 else seed % 8
    texts = {c: [open(p, errors="replace").read() for p in ps] for c, ps in POOLS.items()}
    cells = {}
    for d, total in DEPTHS.items():
        for c in ("code", "prose"):
            lst = []
            for i in range(n):
                head = f"[calib {d} {c} {i}{'' if rot == 0 and seed == 20261119 else f' s{seed}'}] Below is " + ("source code from a repository." if c == "code" else
                                                           "a collection of conversations between users and an assistant.") + "\n\n"
                task = "\n\n" + TASKS[c][(i + rot) % len(TASKS[c])]
                need = total - TEMPLATE - len(t.encode(head + task, add_special_tokens=False).ids)
                src = texts[c][i % len(texts[c])]
                # characters per token is ~3-4: take 6 per token, start at a line boundary, cut to the token budget
                span = need * 6
                if span >= len(src):
                    src = src * (span // len(src) + 2)
                at = rng.randrange(0, len(src) - span)
                at = src.find("\n", at) + 1
                ids = t.encode(src[at:at + span], add_special_tokens=False).ids[:need]
                body = t.decode(ids)
                lst.append([{"role": "user", "content": head + body + task}])
            cells[f"{d}-{c}"] = lst
            print(d, c, [len(t.encode(m[0]["content"], add_special_tokens=False).ids) for m in lst], flush=True)
    json.dump({"cells": cells}, open(out, "w"))


if __name__ == "__main__":
    main()
