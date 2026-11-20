#!/bin/bash
# hot.sh bin... : cache-resident gate/up kernel times (µs per expert-equivalent, 640 rows), Strata first, one core
cd /mnt/barbara/bespoke/sim/cpubench
echo "strata1 $(HOT=1 STRATA_IQ_MT_MIN=1 taskset -c 2 ./split 64 | grep -o "[0-9.]* us scaled" | cut -d" " -f1 | tr "\n" " ")"
echo "strata  $(HOT=1 taskset -c 2 ./split 64 | grep -o "[0-9.]* us scaled" | cut -d" " -f1 | tr "\n" " ")"
for b in "$@"; do
  envs=${b#*:}; [ "$envs" = "$b" ] && envs=; b=${b%%:*}
  echo "$b ${envs} $(env ${envs//,/ } BESPOKE_GQ_HOT=1 taskset -c 2 bin/$b 4 1 1,2,3 1 1 | grep -o "[0-9.]* µs scaled" | cut -d" " -f1 | tr "\n" " ")"
done
