#!/usr/bin/env bash
# K3 gate: bench-depth 0,8192,32768,131072,250000 for a list of KV recipes (single GPU, sequential).
# usage: k3_gate.sh "NAME|KV_SPEC|ROT|TAIL" ...
set -u
BIN=${BIN:-/mnt/off/bespoke/target/bespoke-inkling/release/cherry-inkling2-vulkan}
for spec in "$@"; do
  IFS='|' read -r name kv rot tail <<<"$spec"
  echo "== K3 $name ($kv rot=$rot tail=$tail)"
  CHERRY_KV="$kv" CHERRY_KV_ROT="$rot" CHERRY_KV_TAIL="$tail" CHERRY_RESERVE_MIB=768 \
  CHERRY_TUNE_DIR="$HOME/.cache/cherry-inkling2" \
  "$BIN" bench-depth --depths 0,8192,32768,131072,250000 --seqs 1 --steps 16 2>&1 | grep -E "KV pages|depth|step|ms" | sed "s/^/[$name] /"
done
