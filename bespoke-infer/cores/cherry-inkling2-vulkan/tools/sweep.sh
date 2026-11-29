#!/usr/bin/env bash
# Sequential autoquant run driver: reads "<name> <kv> <rot> <tail> <tokens> <chunk>" lines on stdin,
# runs kv_autoquant.py per line (single GPU, strictly sequential), prints progress per run.
set -u
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"   # bespoke-infer
AQ="$ROOT/cores/cherry-inkling2-vulkan/tools/kv_autoquant.py"
PY=/mnt/off/bespoke/refgen-venv/bin/python
REF=/mnt/off/bespoke/g2/aq.ref.long.ch64.f32
REC="$ROOT/cores/cherry-inkling2-vulkan/tools/autoquant_results.json"
i=0
while read -r name kv rot tail tokens chunk gauge; do
  [ -z "${name:-}" ] && continue
  case "$name" in \#*) continue ;; esac
  i=$((i+1)); echo "[$i] $name kv=$kv rot=$rot tail=$tail $(basename "$tokens") c$chunk"
  if [ "$tokens" = "long" ]; then T=/mnt/dura/models/inkling2/ref/long.tokens; R="--ref $REF"
  elif [ "$tokens" = "short" ]; then T=/mnt/dura/models/inkling2/ref/short.tokens; R="--ref /mnt/off/bespoke/g2/aq.ref.short.ch64.f32"
  elif [ "$tokens" = "heldout" ]; then T=/mnt/off/bespoke/g2/heldout.tokens; R="--ref /mnt/off/bespoke/g2/aq.ref.heldout.ch64.f32"
  else T=$tokens; R="--ref $REF"; fi
  EXTRA=""
  [ "$rot" = "-" ] && { rot=0; EXTRA="--no-score --keep"; }
  [ "$rot" = "a" ] && rot=-1
  GA=""; [ -n "$gauge" ] && GA="--gauge $gauge"
  "$PY" "$AQ" run --name "$name" --kv "$kv" --rot "$rot" --tail "$tail" --tokens "$T" --chunk "$chunk" $R $EXTRA $GA --record "$REC" || echo "FAIL $name"
done
