#!/usr/bin/env bash
# K2 gate: DSpark spec-check (losslessness + acceptance) for a list of KV recipes, short + long.
# usage: k2_gate.sh "NAME|KV_SPEC|ROT|TAIL" ...
set -u
BIN=${BIN:-/mnt/off/bespoke/target/bespoke-inkling/release/cherry-inkling2-vulkan}
REF=/mnt/dura/models/inkling2/ref
for spec in "$@"; do
  IFS='|' read -r name kv rot tail <<<"$spec"
  for tok in short long; do
    if [ $tok = short ]; then P="--prompt 100"; else P=""; fi
    echo "== K2 $name $tok ($kv rot=$rot tail=$tail)"
    CHERRY_KV="$kv" CHERRY_KV_ROT="$rot" CHERRY_KV_TAIL="$tail" CHERRY_RESERVE_MIB=768 \
    CHERRY_TUNE_DIR="$HOME/.cache/cherry-inkling2" \
    "$BIN" spec-check "$REF/$tok.tokens" --widths 0,3 $P 2>&1 | grep -E "W=|mismatch|Error" | sed "s/^/[$name:$tok] /"
  done
done
