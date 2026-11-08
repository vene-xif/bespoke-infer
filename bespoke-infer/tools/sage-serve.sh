#!/bin/sh
# Serve Sage A1.5 on cherry's RX 6900 XT through Bespoke's Vulkan engine (OpenAI API at http://HOST:PORT/v1).
# Usage: bespoke-infer/tools/sage-serve.sh [PORT (default 8091)]
# Loading takes ~5 minutes (the model is read from /mnt/off) before "listening on" appears.
set -e
DIR=$(cd "$(dirname "$0")/../.." && pwd)
PORT=${1:-8091}
DATA=/mnt/off/30-work/2026-11_bespoke-data
BIN=$DIR/target/release/bespoke
if ! "$BIN" --help 2>/dev/null | grep -q vk-serve; then
  echo "building bespoke with the Vulkan engine ..."
  (cd "$DIR" && cargo build --release -p bespoke --features vulkan)
fi
echo "loading Sage A1.5 (~5 min) ..."
exec "$BIN" vk-serve --model "$DATA/models/Sage-A1.5-exl3-4.0bpw" --addr "0.0.0.0:$PORT" \
  --expert-counts "$DATA/calib/sage-route-counts-calib12x192.json"
