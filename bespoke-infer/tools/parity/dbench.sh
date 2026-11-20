#!/bin/bash
# dbench.sh TAG "arm:ENV=V,ENV=V" ... — deterministic decode microbench: gpu-spec-eval greedy at 8k (deep32k case, 8,192-token
# prompt, 384 tokens, MTP on, no CPU tier), each arm REPS times (default 2), interleaved; prints plain / speculative t/s.
TAG=$1; shift; W=/mnt/barbara/bespoke/wt-plan; M=/mnt/barbara/bespoke/models; S=/mnt/barbara/bespoke/sim
for rep in $(seq ${REPS:-2}); do for arm in "$@"; do
  name=${arm%%:*}; envs=${arm#*:}; [ "$envs" = "$arm" ] && envs=""
  r=$(flock /mnt/barbara/bespoke/gpu.lock env BESPOKE_MTP=1 BESPOKE_GGUF=$M/Qwen3.8-Flash-Next-UD-IQ3_XXS-gguf/UD-IQ3_XXS BESPOKE_MTP_DHEAD=/mnt/barbara/bespoke/draft-head/strata-106k-q4.bdh ${envs//,/ } \
      $W/target/release/vene-flashnext-cuda gpu-spec-eval --model $M/Qwen3.8-Flash-Next-exl3-3.18bpw_h6_ng8 --ngram $M/flash-next-ngram-pk12 \
      --inputs $S/deep-cases.json --case deep32k --prompt ${PROMPT:-8192} --n ${N:-384} 2>&1 | grep -E "^deep32k|rror" | head -2)
  echo "$TAG $name rep$rep: $r"
done; done
echo DBDONE
