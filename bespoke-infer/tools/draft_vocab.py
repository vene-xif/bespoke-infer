#!/usr/bin/env python3
"""draft_vocab.py — build a smaller MTP draft-head vocabulary (WORKPLAN D.S.W6, FR-Spec / VocabTrim recipe).

Counts token frequencies over a corpus and keeps the N most frequent ids (optionally only ids already in a base
subset, e.g. Strata's 106k `draft_vocab.bin`), always including the special tokens the draft head must be able to
emit. Writes int32 little-endian ids, sorted ascending — the format `vene-flashnext-cuda make-draft-head --vocab`
reads.

Corpus sources (any mix, repeatable):
  --ids FILE.json   inputs files with cases[*].token_ids (the reference corpus, deep cases, ...)
  --text FILE       raw text, tokenized with --tokenizer (tokenizer.json of the model)
  --gen FILE.jsonl  generations (one JSON object per line with "token_ids" or "text"): the target model's own output
                    is the better statistic (FR-Spec), when available

Usage: draft_vocab.py --n 32768 --base draft_vocab.bin --tokenizer MODEL/tokenizer.json --ids a.json --text b.txt
       --out draft-32k.bin [--keep 248044,248046]
"""
import argparse
import collections
import json
import struct
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", help="int32 id list to restrict to (e.g. Strata's draft_vocab.bin)")
    ap.add_argument("--tokenizer", help="tokenizer.json (needed for --text / text in --gen)")
    ap.add_argument("--ids", action="append", default=[])
    ap.add_argument("--text", action="append", default=[])
    ap.add_argument("--gen", action="append", default=[])
    ap.add_argument("--keep", default="", help="comma-separated ids always kept (EOS / im_end / special tokens)")
    a = ap.parse_args()

    tok = None
    if a.text or a.gen:
        from tokenizers import Tokenizer  # the model's own tokenizer, no chat template
        tok = Tokenizer.from_file(a.tokenizer)

    cnt = collections.Counter()
    for f in a.ids:
        d = json.load(open(f))
        cases = d["cases"] if isinstance(d, dict) and "cases" in d else d
        it = cases.values() if isinstance(cases, dict) else cases
        for c in it:
            cnt.update(c.get("token_ids", []))
    for f in a.text:
        cnt.update(tok.encode(open(f, encoding="utf-8", errors="replace").read()).ids)
    for f in a.gen:
        for line in open(f):
            o = json.loads(line)
            cnt.update(o["token_ids"] if "token_ids" in o else tok.encode(o["text"]).ids)

    base = None
    if a.base:
        raw = open(a.base, "rb").read()
        base = set(struct.unpack(f"<{len(raw) // 4}i", raw))
    keep = [int(x) for x in a.keep.split(",") if x]
    ranked = [t for t, _ in cnt.most_common() if base is None or t in base]
    chosen = list(dict.fromkeys(keep + ranked))[: a.n]
    if len(chosen) < a.n and base is not None:
        # Fill with base ids never seen in the corpus (ascending id), so the head keeps exactly N rows.
        rest = sorted(base - set(chosen))
        chosen += rest[: a.n - len(chosen)]
    chosen = sorted(set(chosen))
    total = sum(cnt.values())
    covered = sum(cnt[t] for t in chosen)
    open(a.out, "wb").write(struct.pack(f"<{len(chosen)}i", *chosen))
    print(f"{len(chosen)} ids -> {a.out}; corpus {total} tokens, {len(cnt)} distinct; coverage {covered / max(total, 1):.4f}",
          file=sys.stderr)


if __name__ == "__main__":
    main()
