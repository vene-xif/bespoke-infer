#!/usr/bin/env bash
# L-009 step 9.2 screen: KL of method x frac x depth vs dense, one process per (method,frac).
# usage: sparse_screen.sh <tokens> <prompt> <tag> [fracs] [methods] [bg]
# Each arm runs dense (fixes the teacher-forced stream + reference logits) then sparse in one process
# and prints one JSON line with KL/top1 and the two ms/step rates.
set -uo pipefail
BIN=/mnt/off/bespoke/target/bespoke-inkling/release/cherry-inkling2-vulkan
TOK=$1; P=$2; TAG=$3
FRACS=${4:-"0.25 0.5"}
METHODS=${5:-"a a2 b8 c"}
BG=${6:-0}
STEPS=${STEPS:-16}
G=/mnt/off/bespoke/g2
E=(env -i HOME=/home/vene PATH=/usr/bin:/bin CHERRY_KV=balanced CHERRY_KV_TAIL=0 CHERRY_RESERVE_MIB=768 CHERRY_TUNE_DIR=/home/vene/.cache/cherry-inkling2)
for m in $METHODS; do
  for f in $FRACS; do
    "${E[@]}" CHERRY_SPARSE=1 CHERRY_SPARSE_METHOD=$m CHERRY_SPARSE_FRAC=$f CHERRY_SPARSE_BG=$BG \
      $BIN sparse-probe "$TOK" --prompt $P --steps $STEPS --modes dense,sparse $G/$TAG.$m$f >$G/$TAG.$m$f.err 2>&1 \
      || { echo "FAIL $m $f $TAG: $(grep -m1 -E 'panicked|Error' $G/$TAG.$m$f.err)"; continue; }
    kl=$(python3 "$(dirname "$0")/sparse_eval.py" kl --ref $G/$TAG.$m$f.dense.logits.f32 --cand $G/$TAG.$m$f.sparse.logits.f32 --json)
    ms=$(grep -o "[0-9.]* ms/step" $G/$TAG.$m$f.err)
    echo "{\"tag\":\"$TAG\",\"m\":\"$m\",\"f\":$f,\"bg\":$BG,\"kl\":$kl,\"ms\":[$(echo "$ms" | sed 's/ ms\/step//' | paste -sd,)]}"
    rm -f $G/$TAG.$m$f.*.logits.f32
  done
done
