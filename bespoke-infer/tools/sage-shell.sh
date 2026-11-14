#!/bin/bash
# sage-shell.sh start|stop|status — bespoke-shell on CHERRY with the Sage A1.5 core (configs/shell-cherry-sage.toml), port 8091.
# Extra environment for the core goes in the config's [core.env] (or export BESPOKE_* before start: inherited).
# BESPOKE_SHELL_CONFIG picks another config.
# CHERRY has 31 GB of RAM and the owner runs other servers here: never start a second engine, and stop before starting.
R=$(cd "$(dirname "$0")/../.." && pwd)
L=/mnt/off/30-work/2026-11_bespoke-data/shell-logs; PID=$L/shell.pid
CFG=${BESPOKE_SHELL_CONFIG:-$R/bespoke-infer/configs/shell-cherry-sage.toml}
CORE=sage-a1.5
mkdir -p "$L"
stop() {
  if [ -f $PID ]; then kill "$(cat $PID)" 2>/dev/null; rm -f $PID; for i in $(seq 60); do curl -s -m 1 localhost:8091/health >/dev/null || break; sleep 1; done; fi
  # An exited core keeps its VRAM for tens of seconds while the driver tears the context down.
  for i in $(seq 120); do [ -z "$(pgrep -x cherry-sage-vulk)" ] && break; sleep 1; done
}
case "$1" in
  stop) stop ;;
  status) curl -s localhost:8091/admin/cores; echo ;;
  start)
    if [ -n "$(pgrep -x cherry-sage-vulk)" ]; then echo "a Sage core is already running: stop it first"; exit 1; fi
    stop
    cd "$R" && cargo build --release -p cherry-sage-vulkan -p bespoke-shell 2>&1 | grep -E "^error" -A5
    nohup "$R/target/release/bespoke-shell" "$CFG" > "$L/shell.log" 2>&1 &
    echo $! > $PID
    for i in $(seq 60); do curl -s -m 1 localhost:8091/health >/dev/null && break; sleep 1; done
    curl -s -m 900 -X POST "localhost:8091/admin/cores/$CORE/load"; echo ;;
  *) echo "usage: $0 start|stop|status" ;;
esac
