#!/bin/bash
# vene-shell.sh start|stop|status — bespoke-shell on VENE with the Flash Next core (configs/shell-vene.toml), port 8095.
# start also loads the core (POST /admin/cores/.../load) and waits until it is ready. Replaces scratch/veneserve2.sh.
# Extra environment for the core goes in the config's [core.env] (or export BESPOKE_* before start: inherited).
# BESPOKE_SHELL_CONFIG picks another config (default configs/shell-vene.toml; e.g. shell-vene-368.toml).
R=/mnt/chonker/projects/bespoke; L=/mnt/barbara/bespoke/shell-logs; PID=$L/shell.pid
CFG=${BESPOKE_SHELL_CONFIG:-$R/bespoke-infer/configs/shell-vene.toml}
mkdir -p $L
# stop waits until the shell is down and the core's process has left the GPU (an exited core can hold its VRAM for
# tens of seconds while the driver tears the context down; starting another engine then gets a smaller cache).
stop() {
  if [ -f $PID ]; then kill "$(cat $PID)" 2>/dev/null; rm -f $PID; for i in $(seq 60); do curl -s -m 1 localhost:8095/health >/dev/null || break; sleep 1; done; fi
  for i in $(seq 120); do [ -z "$(pgrep -x vene-flashnext-)$(pgrep -x vene-hy4-cuda)$(pgrep -x vene-ling32-cud)" ] && break; sleep 1; done
}
case "$1" in
  stop) stop ;;
  status) curl -s localhost:8095/admin/cores; echo ;;
  start)
    stop
    cd $R && source ~/.cargo/env && cargo build --release -p vene-flashnext-cuda -p vene-hy4-cuda -p vene-ling32-cuda -p bespoke-shell 2>&1 | grep -E "^error" -A5
    nohup $R/target/release/bespoke-shell $CFG > $L/shell.log 2>&1 &
    echo $! > $PID
    for i in $(seq 60); do curl -s -m 1 localhost:8095/health >/dev/null && break; sleep 1; done
    CORE=$(grep -m1 '^name = ' $CFG | sed 's/name = "\(.*\)"/\1/')
    curl -s -m 1900 -X POST localhost:8095/admin/cores/${CORE:-qwen3.8-flash-next}/load; echo ;;
  *) echo "usage: $0 start|stop|status" ;;
esac
