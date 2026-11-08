#!/bin/sh
# Serve Sage A1.5 on cherry's RX 6900 XT through Bespoke's Vulkan engine (OpenAI API at http://HOST:PORT/v1).
#
# Settings (environment variables; defaults in brackets):
#   SAGE_PORT          [8091]     listening port (also accepted as the first argument)
#   SAGE_CTX           [262144]   context length in tokens; its fp16 KV cache lives in VRAM (~20 KB/token: 5 GB at 262k)
#   SAGE_EXPERT_VRAM   [7.5]      GiB of VRAM for cached experts; KV + experts + dense weights must fit in ~15.4 GiB.
#                                 With SAGE_CTX=16384 you can raise this to 12.25 (faster decode, short context).
#   SAGE_MAX_TOKENS    [4096]     default max tokens per reply (clients can override per request)
#   SAGE_THINKING      [true]     default for thinking (clients can override with reasoning_effort / chat_template_kwargs)
#   SAGE_NAME          [sage-a1.5] model name reported by /v1/models
#
# Example: SAGE_CTX=65536 SAGE_EXPERT_VRAM=10.5 bespoke-infer/tools/sage-serve.sh
# Loading takes ~5 minutes (the model is read from /mnt/off) before "listening on" appears.
set -e
DIR=$(cd "$(dirname "$0")/../.." && pwd)
PORT=${1:-${SAGE_PORT:-8091}}
DATA=/mnt/off/30-work/2026-11_bespoke-data
BIN=$DIR/target/release/bespoke
if ! "$BIN" --help 2>/dev/null | grep -q vk-serve; then
  echo "building bespoke with the Vulkan engine ..."
  (cd "$DIR" && cargo build --release -p bespoke --features vulkan)
fi
echo "loading Sage A1.5: ctx ${SAGE_CTX:-262144}, expert VRAM ${SAGE_EXPERT_VRAM:-7.5} GiB (~5 min) ..."
exec "$BIN" vk-serve --model "$DATA/models/Sage-A1.5-exl3-4.0bpw" --addr "0.0.0.0:$PORT" \
  --expert-counts "$DATA/calib/sage-route-counts-calib12x192.json" \
  --ctx "${SAGE_CTX:-262144}" --expert-vram-gb "${SAGE_EXPERT_VRAM:-7.5}" \
  --max-tokens "${SAGE_MAX_TOKENS:-4096}" --thinking "${SAGE_THINKING:-true}" --name "${SAGE_NAME:-sage-a1.5}"
