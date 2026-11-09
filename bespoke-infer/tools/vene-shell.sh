#!/bin/bash
# vene-shell.sh start|stop|status — bespoke-shell on VENE with the Flash Next core (configs/shell-vene.toml), port 8095.
# start also loads the core (POST /admin/cores/.../load) and waits until it is ready. Replaces scratch/veneserve2.sh.
# Extra environment for the core goes in the config's [core.env] (or export BESPOKE_* before start: inherited).
R=/mnt/chonker/projects/bespoke; L=/mnt/barbara/bespoke/shell-logs; PID=$L/shell.pid
mkdir -p $L
stop() { if [ -f $PID ]; then kill "$(cat $PID)" 2>/dev/null; rm -f $PID; for i in $(seq 60); do curl -s -m 1 localhost:8095/health >/dev/null || break; sleep 1; done; fi; }
case "$1" in
  stop) stop ;;
  status) curl -s localhost:8095/admin/cores; echo ;;
  start)
    stop
    cd $R && source ~/.cargo/env && cargo build --release -p vene-flashnext-cuda -p bespoke-shell 2>&1 | grep -E "^error" -A5
    nohup $R/target/release/bespoke-shell $R/bespoke-infer/configs/shell-vene.toml > $L/shell.log 2>&1 &
    echo $! > $PID
    for i in $(seq 60); do curl -s -m 1 localhost:8095/health >/dev/null && break; sleep 1; done
    curl -s -m 1900 -X POST localhost:8095/admin/cores/qwen3.8-flash-next/load; echo ;;
  *) echo "usage: $0 start|stop|status" ;;
esac
