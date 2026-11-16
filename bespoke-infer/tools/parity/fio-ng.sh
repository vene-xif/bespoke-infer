#!/bin/bash
# Random-read ceiling of the n-gram table's drive (Kingston NV2 under LVM), on the table file itself, read-only.
F=/mnt/barbara/bespoke/models/flash-next-ngram-pk12/ngram-pk12.bin
for cfg in "4k io_uring direct qd256 j1" "4k io_uring direct qd64 j4" "512 io_uring direct qd256 j1" "512 io_uring direct qd64 j4" "4k psync buffered qd1 j256"; do
  set -- $cfg; bs=$1; eng=$2; mode=$3; qd=${4#qd}; j=${5#j}
  d=1; [ $mode = buffered ] && d=0
  python3 /mnt/barbara/bespoke/sim/ngcold.py
  r=$(fio --name=ng --filename=$F --readonly --rw=randread --bs=$bs --ioengine=$eng --direct=$d --iodepth=$qd --numjobs=$j \
      --group_reporting --time_based --runtime=8 --norandommap 2>&1 | grep -E "IOPS=" | head -1)
  echo "$cfg: $r"
done
echo FIODONE
