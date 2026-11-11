#!/bin/bash
# Fetch the pinned Flash-Next quant (turboderp, branch BRANCH, default 3.18bpw_h6_ng8), resumable, verifying sizes.
# Skips ngram_embedding.safetensors: the engine uses the official BF16 n-gram table (fetch_ngram_table.py).
# usage: fetch_quant.sh [DEST_ROOT]   (env BRANCH=3.68bpw_h6_ng8 for the previous quant)
BRANCH=${BRANCH:-3.18bpw_h6_ng8}
D=${1:-/mnt/barbara/bespoke/models}/Qwen3.8-Flash-Next-exl3-$BRANCH
U=https://huggingface.co/turboderp/Qwen3.8-Flash-Next-exl3/resolve/$BRANCH
mkdir -p $D
curl -sf "https://huggingface.co/api/models/turboderp/Qwen3.8-Flash-Next-exl3/tree/$BRANCH?recursive=1" |
  python3 -c "import json,sys; [print(x['path'], x.get('size', 0)) for x in json.load(sys.stdin) if x['type'] == 'file' and x['path'] != 'ngram_embedding.safetensors']" |
while read f size; do
  mkdir -p "$D/$(dirname "$f")"
  if [ -f "$D/$f" ] && [ "$(stat -c %s "$D/$f")" = "$size" ]; then echo "have $f"; continue; fi
  for try in 1 2 3 4 5 6; do curl -sfL -C - -o "$D/$f" "$U/$f" && break; echo "retry $try $f"; sleep 15; done
  echo "got $f $(stat -c %s "$D/$f") want $size"
done
echo ALL_DONE
