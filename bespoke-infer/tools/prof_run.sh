#!/bin/bash
# prof_run.sh TAG [strata|bespoke ...] — WORKPLAN N.2: run tools/prof_points.py against each engine under nsys
# (Strata: wrapper config /mnt/barbara/bespoke/parity/wrap/strata-nsys.json; ours: configs/shell-vene-nsys.toml).
# Reports: /mnt/barbara/bespoke/prof/<engine>-<TAG>/<point>.nsys-rep. One engine at a time.
# Env: POINTS (default all five), STRATA_CFG (Strata run config), BESPOKE_CFG (shell config), e.g. the node-level
# variants wrap/strata-nsys-node.json / configs/shell-vene-nsys-node.toml, or wrap/strata-vprof.json (Strata's own
# verify / MTP profilers, no nsys: its report lands in that config's log).
set -u
TAG=$1; shift
R=/mnt/chonker/projects/bespoke; P=/mnt/barbara/bespoke/prof; W=/mnt/barbara/bespoke/parity/wrap
export XDG_RUNTIME_DIR=/run/user/1000 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus
gpu_free() { for i in $(seq 120); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 1000 ] && return 0; sleep 2; done; return 1; }
for eng in "$@"; do
  if [ "$(pgrep -c -x vene-flashnext-)" != 0 ] || systemctl --user is-active --quiet strata; then echo "another engine is running"; exit 1; fi
  gpu_free || { echo "GPU not free"; exit 1; }
  case $eng in
    strata)
      # nsys's agent in Strata's process dies after one start/stop: one engine launch per point.
      for pt in ${POINTS:-pf8k dec8k turn512 pf32k dec32k}; do
      gpu_free || { echo "GPU not free"; exit 1; }
      systemd-run --user --unit=ab-prof --collect /bin/sh -c "cd /mnt/chonker/projects/strata && exec /mnt/chonker/projects/strata/.venv/bin/python serve/server.py --engine strata --config ${STRATA_CFG:-$W/strata-nsys.json} --port 8647" >/dev/null
      for i in $(seq 240); do curl -fsS -m 4 localhost:8647/v1/models >/dev/null 2>&1 && break; sleep 5; done
      echo "[$(date +%T)] strata up"
      python3 $R/bespoke-infer/tools/prof_points.py http://127.0.0.1:8647 strata $P/strata-$TAG $pt
      cp $P/strata-$TAG/points.json $P/strata-$TAG/points-$pt.json 2>/dev/null
      systemctl --user stop ab-prof; sleep 5
      done ;;
    bespoke)
      BESPOKE_SHELL_CONFIG=${BESPOKE_CFG:-$R/bespoke-infer/configs/shell-vene-nsys.toml} $R/bespoke-infer/tools/vene-shell.sh start | tail -1
      echo "[$(date +%T)] bespoke up"
      python3 $R/bespoke-infer/tools/prof_points.py http://127.0.0.1:8095 bespoke $P/bespoke-$TAG $(echo ${POINTS:-pf8k dec8k turn512 pf32k dec32k} | tr " " ",")
      $R/bespoke-infer/tools/vene-shell.sh stop ;;
  esac
  gpu_free
done
echo "[$(date +%T)] all done"
