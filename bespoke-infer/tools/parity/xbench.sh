#!/bin/bash
# Expert kernels head to head: ours (gpu-gemv-bench BESPOKE_GQ_BENCH_T) vs Strata (native_expert_bench), same layers / G / T.
W=/mnt/barbara/bespoke/wt-plan; M=/mnt/barbara/bespoke/models
cd $W && source ~/.cargo/env && cargo build --release -p vene-flashnext-cuda 2>&1 | grep -E "^error" -A7
( cd /mnt/chonker/projects/strata && ninja -C build native_expert_bench 2>&1 | tail -2 )
SH=$M/Qwen3.8-Flash-Next-UD-IQ3_XXS-gguf/strata-set/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf
for L in 10 30; do for T in 1 2 3 4; do
  echo "== layer $L T $T"
  env BESPOKE_GGUF=$M/Qwen3.8-Flash-Next-UD-IQ3_XXS-gguf/UD-IQ3_XXS BESPOKE_GQ_BENCH_T=$T $W/target/release/vene-flashnext-cuda gpu-gemv-bench \
     --model $M/Qwen3.8-Flash-Next-exl3-3.18bpw_h6_ng8 --ngram $M/flash-next-ngram-pk12 --layer $L --experts 24 --reps 300 2>&1 | grep -E "^layer|rror"
  /mnt/chonker/projects/strata/build/native_expert_bench $SH $L 24 $T 0 0 300 2>&1 | tail -4
done; done
echo XBDONE
