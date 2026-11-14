#!/bin/bash
# GPU engine over cases, scored against the BF16 references and against a CPU-reference run.
# usage: run_gpu_forward.sh CASES OUT_NAME [CPU_REF_RUN]
set -euo pipefail
CASES=$1; NAME=$2; CPU=${3:-}
D=/mnt/chonker/bespoke-data
B=/mnt/chonker/projects/bespoke/target/release/bespoke
G=/mnt/chonker/projects/bespoke/target/release/vene-flashnext-cuda
OUT=$D/runs/$NAME
mkdir -p $OUT
$G gpu-forward --model ${MODEL:-/mnt/barbara/bespoke/models/Qwen3.8-Flash-Next-exl3-3.18bpw_h6_ng8} --ngram $D/models/flash-next-ngram-pk12 \
  --inputs $D/refs/flash-next/corpus/all-cases.json --cases $CASES --out $OUT/logits ${EXTRA:-} 2>&1 | tee $OUT/forward.log
echo "== vs BF16 references"
$B eval kl --reference $D/refs/flash-next/reference --candidate $OUT/logits --inputs $D/refs/flash-next/corpus/all-cases.json \
  --vocab $D/refs/flash-next/vocab.json --cases $CASES --output $OUT/kl.json 2>&1 | tee $OUT/kl.log
if [ -n "$CPU" ]; then
  echo "== vs CPU reference ($CPU)"
  $B eval kl --reference $D/runs/$CPU/logits --candidate $OUT/logits --inputs $D/refs/flash-next/corpus/all-cases.json \
    --vocab $D/refs/flash-next/vocab.json --cases $CASES --output $OUT/kl-vs-cpu.json 2>&1 | tee $OUT/kl-vs-cpu.log
fi
echo RUN_DONE
