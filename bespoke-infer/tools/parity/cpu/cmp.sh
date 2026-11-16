#!/bin/bash
# cmp.sh REPS "label:ENV=V,ENV=V" ... : interleaved one-core expert phase timings; "strata" / "strata1" are Strata
# (default rule / multi-token kernel for one token too). Prints gate/up and down µs per arm per rep for rows 1-3.
cd /mnt/barbara/bespoke/sim/cpubench
REPS=$1; shift
for rep in $(seq $REPS); do
  for arm in "$@"; do
    lab=${arm%%:*}; envs=${arm#*:}; [ "$envs" = "$arm" ] && envs=
    case $lab in
      strata) taskset -c 2 ./split 480 | sed "s/^/$rep /";;
      strata1) STRATA_IQ_MT_MIN=1 taskset -c 2 ./split 480 | sed "s/^/$rep strata1 /";;
      *) for r in 1 2 3; do
           out=$(env ${envs//,/ } BESPOKE_CPU_PHASES=1 BESPOKE_CPU_PIN=2 ./bin/$lab 512 1 $r 1 4 2>&1 | grep forward | tail -1)
           echo "$rep $lab rows $r: $out"
         done;;
    esac
  done
done
