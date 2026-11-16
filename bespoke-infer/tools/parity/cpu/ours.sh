#!/bin/sh
# ours.sh [rows...]: our CPU expert phases, one thread on core 2 (cpu_gguf_bench via BESPOKE_CPU_PHASES)
B=$(ls -t /mnt/barbara/bespoke/wt-plan/target/release/cpu_gguf_bench /mnt/barbara/bespoke/wt-plan/bespoke-infer/target/release/cpu_gguf_bench 2>/dev/null | head -1)
for r in ${@:-1 2 3}; do
  BESPOKE_CPU_PHASES=1 BESPOKE_CPU_PIN=2 $B 512 1 $r 1 4 2>&1 | tail -2 | tr "\n" " "; echo
done
