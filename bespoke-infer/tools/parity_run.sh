#!/bin/bash
# parity_run.sh TAG [strata|bespoke ...] — parity_bench.sh against Strata (the owner's base-model config,
# backends-ab/gsq-base-bench.json, port 8647, as run_gsq_regime.sh starts it) and/or our shell (port 8095, the default
# config or BESPOKE_SHELL_CONFIG), one engine at a time. STRATA_CFG picks another Strata config (D.4 at 256k / int8 KV:
# /mnt/barbara/bespoke/parity/wrap/strata-plain.json). Results: /mnt/barbara/bespoke/parity/<engine>-<TAG>/. WORKPLAN N.1.
set -u
TAG=$1; shift
R=/mnt/chonker/projects/bespoke; P=/mnt/barbara/bespoke/parity; AB=/mnt/chonker/projects/backends-ab
STRATA=/mnt/chonker/projects/strata
export XDG_RUNTIME_DIR=/run/user/1000 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus
mkdir -p $P
gpu_free() { for i in $(seq 120); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 1000 ] && return 0; sleep 2; done; echo "GPU not free"; return 1; }
for eng in "$@"; do
  if [ "$(pgrep -c -x vene-flashnext-)" != 0 ] || systemctl --user is-active --quiet strata; then echo "another engine is running"; exit 1; fi
  gpu_free || exit 1
  case $eng in
    strata)
      systemd-run --user --unit=ab-parity --collect /bin/sh -c "cd $STRATA && exec $STRATA/.venv/bin/python serve/server.py --engine strata --config ${STRATA_CFG:-$AB/gsq-base-bench.json} --port 8647" >/dev/null
      for i in $(seq 180); do curl -fsS -m 4 localhost:8647/v1/models >/dev/null 2>&1 && break; sleep 5; done
      echo "[$(date +%T)] strata up, VRAM free $(nvidia-smi --query-gpu=memory.free --format=csv,noheader)"
      bash $R/bespoke-infer/tools/parity_bench.sh http://127.0.0.1:8647 $P/strata-$TAG
      systemctl --user stop ab-parity ;;
    bespoke)
      $R/bespoke-infer/tools/vene-shell.sh start | tail -1
      echo "[$(date +%T)] bespoke up ($(pgrep -a vene-flashnext- | grep -o 'exl3-[^ ]*')), VRAM free $(nvidia-smi --query-gpu=memory.free --format=csv,noheader)"
      bash $R/bespoke-infer/tools/parity_bench.sh http://127.0.0.1:8095 $P/bespoke-$TAG
      $R/bespoke-infer/tools/vene-shell.sh stop ;;
  esac
done
gpu_free
echo "[$(date +%T)] all done"
