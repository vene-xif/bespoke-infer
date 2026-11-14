#!/bin/bash
# Run the CPU reference forward on VENE for the given cases and score it against the published references.
# usage: run_ref_forward.sh CASES OUT_NAME
set -euo pipefail
CASES=$1; NAME=$2
D=/mnt/chonker/bespoke-data
B=/mnt/chonker/projects/bespoke/target/release/bespoke
OUT=$D/runs/$NAME
mkdir -p $OUT
$B ref-forward --model ${MODEL:-/mnt/barbara/bespoke/models/Qwen3.8-Flash-Next-exl3-3.18bpw_h6_ng8} --ngram $D/models/flash-next-ngram-pk12 \
  --inputs $D/refs/flash-next/corpus/all-cases.json --cases $CASES --out $OUT/logits 2>&1 | tee $OUT/forward.log | grep -E "done|rror|panic"
$B eval kl --reference $D/refs/flash-next/reference --candidate $OUT/logits --inputs $D/refs/flash-next/corpus/all-cases.json \
  --vocab $D/refs/flash-next/vocab.json --cases $CASES --output $OUT/kl.json 2>&1 | tee $OUT/kl.log
echo RUN_DONE
