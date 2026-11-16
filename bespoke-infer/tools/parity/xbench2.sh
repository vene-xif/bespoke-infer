#!/bin/bash
M=/mnt/barbara/bespoke/models

SH=$M/Qwen3.8-Flash-Next-UD-IQ3_XXS-gguf/strata-set/Qwen3.8-Flash-Next-UD-IQ3_XXS-00002-of-00004.gguf
for L in 10 30; do for T in 1 2 3 4; do
  echo "== strata layer $L T $T"
  /mnt/chonker/projects/strata/build/native_expert_bench $SH $L 24 $T 0 0 300 2>&1 | tail -6
done; done
echo XB2DONE
