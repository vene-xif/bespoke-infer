#!/usr/bin/env python3
"""Fetch selected tensors from a Hugging Face safetensors checkpoint with HTTP range requests, into one small
safetensors file. Used to test decoders on a few tensors without downloading whole shards.

usage: fetch_tensors.py REPO REVISION OUT_DIR PREFIX [PREFIX ...]
Every tensor whose name starts with one of the prefixes (followed by '.') is fetched.
"""
import json
import struct
import sys
import urllib.request
from pathlib import Path


def get(url, start=None, end=None):
    req = urllib.request.Request(url)
    if start is not None:
        req.add_header("Range", f"bytes={start}-{end}")
    with urllib.request.urlopen(req) as r:
        return r.read()


def main():
    repo, rev, out, *prefixes = sys.argv[1:]
    base = f"https://huggingface.co/{repo}/resolve/{rev}"
    index = json.loads(get(f"{base}/model.safetensors.index.json"))["weight_map"]
    want = sorted(n for n in index if any(n == p or n.startswith(p + ".") for p in prefixes))
    assert want, "no tensors match"
    by_shard = {}
    for n in want:
        by_shard.setdefault(index[n], []).append(n)
    tensors = {}
    for shard, names in by_shard.items():
        url = f"{base}/{shard}"
        (hlen,) = struct.unpack("<Q", get(url, 0, 7))
        header = json.loads(get(url, 8, 8 + hlen - 1))
        for n in names:
            meta = header[n]
            a, b = meta["data_offsets"]
            data = get(url, 8 + hlen + a, 8 + hlen + b - 1) if b > a else b""
            assert len(data) == b - a, n
            tensors[n] = (meta["dtype"], meta["shape"], data)
            print(f"{n} {meta['dtype']} {meta['shape']} {len(data)} bytes", file=sys.stderr)
    # Write a safetensors file. Tensors must be contiguous (no gaps), so keep alignment by ordering them from the
    # widest element size down: every tensor then starts at a multiple of its own element size.
    width = {"F64": 8, "I64": 8, "U64": 8, "F32": 4, "I32": 4, "U32": 4, "F16": 2, "BF16": 2, "I16": 2, "U16": 2}
    header, blob, off = {}, bytearray(), 0
    for n, (dt, shape, data) in sorted(tensors.items(), key=lambda kv: (-width.get(kv[1][0], 1), kv[0])):
        header[n] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + len(data)]}
        blob += data
        off += len(data)
    hj = json.dumps(header, separators=(",", ":")).encode()
    hj += b" " * ((-len(hj)) % 8)
    Path(out).mkdir(parents=True, exist_ok=True)
    with open(Path(out) / "part.safetensors", "wb") as f:
        f.write(struct.pack("<Q", len(hj)) + hj + blob)


if __name__ == "__main__":
    main()
