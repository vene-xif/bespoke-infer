#!/bin/sh
# Build on this machine, copy the core to aux1 and (re)install its systemd unit. Usage: deploy/install.sh [--enable]
set -e
cd "$(dirname "$0")/../../../.."
cargo build --release -p aux-inkling2-vulkan -p bespoke-shell
BIN="$(cargo metadata --format-version 1 --no-deps | python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')/release/aux-inkling2-vulkan"
ssh aux 'mkdir -p ~/inkling/bin'
scp -q "$BIN" aux:inkling/bin/aux-inkling2-vulkan.new
scp -q "$(dirname "$BIN")/bespoke-shell" aux:inkling/bin/bespoke-shell.new
scp -q bespoke-infer/configs/shell-aux-inkling2.toml aux:inkling/shell-aux-inkling2.toml
scp -q bespoke-infer/cores/aux-inkling2-vulkan/deploy/aux-inkling2.service aux:/tmp/aux-inkling2.service
ssh aux 'sudo -n systemctl stop aux-inkling2.service 2>/dev/null; mv -f ~/inkling/bin/aux-inkling2-vulkan.new ~/inkling/bin/aux-inkling2-vulkan && mv -f ~/inkling/bin/bespoke-shell.new ~/inkling/bin/bespoke-shell && mkdir -p ~/inkling/shell-logs && sudo -n install -m 644 /tmp/aux-inkling2.service /etc/systemd/system/aux-inkling2.service && sudo -n systemctl daemon-reload'
if [ "$1" = "--enable" ]; then ssh aux 'sudo -n systemctl enable --now aux-inkling2.service'; else ssh aux 'sudo -n systemctl start aux-inkling2.service'; fi
echo "installed; health: curl http://192.168.1.4:8080/health"
