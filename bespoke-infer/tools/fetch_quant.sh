#!/bin/bash
# Fetch the pinned Flash-Next quant (turboderp 3.68bpw_h6_ng8), resumable, verifying sizes.
D=/mnt/chonker/bespoke-data/models/Qwen3.8-Flash-Next-exl3-3.68bpw_h6_ng8
U=https://huggingface.co/turboderp/Qwen3.8-Flash-Next-exl3/resolve/3.68bpw_h6_ng8
mkdir -p $D
while read f size; do
  mkdir -p "$D/$(dirname "$f")"
  if [ -f "$D/$f" ] && [ "$(stat -c %s "$D/$f")" = "$size" ]; then echo "have $f"; continue; fi
  for try in 1 2 3 4 5 6; do curl -sfL -C - -o "$D/$f" "$U/$f" && break; echo "retry $try $f"; sleep 15; done
  echo "got $f $(stat -c %s "$D/$f") want $size"
done < /mnt/chonker/bespoke-data/quant_files.txt
echo ALL_DONE
