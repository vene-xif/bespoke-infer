#!/usr/bin/env python3
"""Fetch the BF16 n-gram (PLE) table of Qwen3.8-Flash-Next into one raw row-major file, by HTTP range requests on
only the table's tensors (the checkpoint itself is 360 GB). Resumable: finished parts are recorded in the manifest.

Output: <out>/ngram-bf16.bin  (rows x 160 BF16, shard_0 rows first, then shard_1, ...)
        <out>/ngram-bf16.json (source revision, per-part offsets and sha256, the hash buffers)

usage: fetch_ngram_table.py OUT_DIR [REVISION]
"""
import hashlib
import json
import struct
import sys
import time
import urllib.request
from pathlib import Path

REPO = "Qwen/Qwen3.8-Flash-Next"
PREFIX = "model.language_model.layers.1.ple.ple_embedding."


def get(url, start=None, end=None, tries=6):
    for t in range(tries):
        try:
            req = urllib.request.Request(url)
            if start is not None:
                req.add_header("Range", f"bytes={start}-{end}")
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception as e:  # network hiccups: back off and retry
            if t == tries - 1:
                raise
            print(f"retry {t + 1}: {e}", file=sys.stderr)
            time.sleep(10 * (t + 1))


def main():
    out = Path(sys.argv[1])
    rev = sys.argv[2] if len(sys.argv) > 2 else "de4b8e4d43b917e7706784d8bb445c9af86a3540"
    base = f"https://huggingface.co/{REPO}/resolve/{rev}"
    out.mkdir(parents=True, exist_ok=True)
    man_path = out / "ngram-bf16.json"
    man = json.loads(man_path.read_text()) if man_path.exists() else {"repo": REPO, "revision": rev, "parts": {}}
    index = json.loads(get(f"{base}/model.safetensors.index.json"))["weight_map"]
    parts = sorted((n for n in index if n.startswith(PREFIX + "ngram_embedding.shard_")),
                   key=lambda n: int(n.split("shard_")[1].split(".")[0]))
    assert len(parts) == 128, len(parts)
    headers = {}

    def header(shard):
        if shard not in headers:
            (hlen,) = struct.unpack("<Q", get(f"{base}/{shard}", 0, 7))
            headers[shard] = (hlen, json.loads(get(f"{base}/{shard}", 8, 8 + hlen - 1)))
        return headers[shard]

    # Small buffers (head vocab sizes, offsets, multipliers) for checking our hashing.
    if "buffers" not in man:
        man["buffers"] = {}
        for n in index:
            if n.startswith(PREFIX) and "ngram_embedding.shard_" not in n:
                hlen, h = header(index[n])
                a, b = h[n]["data_offsets"]
                data = get(f"{base}/{index[n]}", 8 + hlen + a, 8 + hlen + b - 1)
                man["buffers"][n[len(PREFIX):]] = {"dtype": h[n]["dtype"], "shape": h[n]["shape"], "hex": data.hex()}
        man_path.write_text(json.dumps(man, indent=1))

    binf = out / "ngram-bf16.bin"
    offset = 0
    with open(binf, "r+b" if binf.exists() else "w+b") as f:
        for n in parts:
            shard = index[n]
            hlen, h = header(shard)
            meta = h[n]
            assert meta["dtype"] == "BF16" and meta["shape"][1] == 160, meta
            a, b = meta["data_offsets"]
            size = b - a
            if n in man["parts"]:
                assert man["parts"][n]["offset"] == offset
                offset += size
                continue
            sha = hashlib.sha256()
            f.seek(offset)
            chunk = 64 << 20
            for s in range(a, b, chunk):
                e = min(b, s + chunk)
                data = get(f"{base}/{shard}", 8 + hlen + s, 8 + hlen + e - 1)
                assert len(data) == e - s
                sha.update(data)
                f.write(data)
            f.flush()
            man["parts"][n] = {"source": shard, "rows": meta["shape"][0], "offset": offset, "bytes": size,
                               "sha256": sha.hexdigest()}
            man_path.write_text(json.dumps(man, indent=1))
            offset += size
            print(f"{n}: {size} bytes at {offset - size}", file=sys.stderr, flush=True)
    man["total_rows"] = sum(p["rows"] for p in man["parts"].values())
    man["total_bytes"] = offset
    man_path.write_text(json.dumps(man, indent=1))
    print("ALL_DONE", man["total_rows"], offset, file=sys.stderr)


if __name__ == "__main__":
    main()
