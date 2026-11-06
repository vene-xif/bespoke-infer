#!/usr/bin/env python3
"""Fetch individual rows of the Flash-Next BF16 n-gram table by HTTP range requests, for testing before the full
table is downloaded. Rows come from `bespoke ngram-rows` (one id per line). Merges into
<table_dir>/sparse-rows.{json,bin}, which bespoke's NgramTable reads in preference to the main file.

usage: fetch_ngram_rows.py TABLE_DIR ROWS_FILE [REVISION]
"""
import json
import struct
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = "Qwen/Qwen3.8-Flash-Next"
PREFIX = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_"
ROW_BYTES = 320


def get(url, start=None, end=None):
    for t in range(6):
        try:
            req = urllib.request.Request(url)
            if start is not None:
                req.add_header("Range", f"bytes={start}-{end}")
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception:
            if t == 5:
                raise


def main():
    out = Path(sys.argv[1])
    rows = sorted({int(x) for x in Path(sys.argv[2]).read_text().split()})
    rev = sys.argv[3] if len(sys.argv) > 3 else "de4b8e4d43b917e7706784d8bb445c9af86a3540"
    base = f"https://huggingface.co/{REPO}/resolve/{rev}"
    index = json.loads(get(f"{base}/model.safetensors.index.json"))["weight_map"]
    parts = sorted((n for n in index if n.startswith(PREFIX)), key=lambda n: int(n[len(PREFIX):].split(".")[0]))
    headers = {}

    def part_info(p):
        n = parts[p]
        shard = index[n]
        if shard not in headers:
            (hlen,) = struct.unpack("<Q", get(f"{base}/{shard}", 0, 7))
            headers[shard] = (hlen, json.loads(get(f"{base}/{shard}", 8, 8 + hlen - 1)))
        hlen, h = headers[shard]
        return shard, 8 + hlen + h[n]["data_offsets"][0], h[n]["shape"][0]

    infos = [part_info(p) for p in range(len(parts))]
    starts, acc = [], 0
    for _, _, n_rows in infos:
        starts.append(acc)
        acc += n_rows

    def fetch(r):
        p = max(i for i, s in enumerate(starts) if s <= r)
        shard, off, n_rows = infos[p]
        local = r - starts[p]
        assert local < n_rows
        a = off + local * ROW_BYTES
        data = get(f"{base}/{shard}", a, a + ROW_BYTES - 1)
        assert len(data) == ROW_BYTES
        return r, data

    have = {}
    jf, bf = out / "sparse-rows.json", out / "sparse-rows.bin"
    if jf.exists():
        old = json.loads(jf.read_text())
        blob = bf.read_bytes()
        have = {r: blob[i * ROW_BYTES:(i + 1) * ROW_BYTES] for i, r in enumerate(old)}
    todo = [r for r in rows if r not in have]
    with ThreadPoolExecutor(16) as ex:
        for i, (r, data) in enumerate(ex.map(fetch, todo)):
            have[r] = data
            if i % 200 == 0:
                print(f"{i}/{len(todo)}", file=sys.stderr, flush=True)
    ids = sorted(have)
    bf.write_bytes(b"".join(have[r] for r in ids))
    jf.write_text(json.dumps(ids))
    print(f"sparse rows: {len(ids)} ({len(todo)} new)", file=sys.stderr)


if __name__ == "__main__":
    main()
