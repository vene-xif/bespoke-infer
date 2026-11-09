#!/bin/sh
# Start a Bespoke OpenAI-compatible server for any model and engine (API at http://HOST:PORT/v1).
#
# Usage: bespoke-serve.sh [CONFIG_FILE]
#   CONFIG_FILE: a plain `KEY=value` file (see bespoke-infer/configs/*.conf). Variables already set in the environment
#   win over the file, so `BESPOKE_CTX=65536 bespoke-serve.sh cherry-sage.conf` overrides one setting for one run.
#
# Settings (generic, for every model):
#   BESPOKE_ENGINE          vulkan | cuda                         which engine build to run           [vulkan]
#   BESPOKE_MODEL           path to the model directory                                                (required)
#   BESPOKE_NAME            model name reported to clients                                [directory name]
#   BESPOKE_HOST            listen address                                                   [0.0.0.0]
#   BESPOKE_PORT            listen port                                                         [8091]
#   BESPOKE_CTX             context length in tokens                                           [65536]
#   BESPOKE_MAX_TOKENS      default reply limit when a request sets none (clamped to the context)  [65536]
#   BESPOKE_THINKING        thinking on by default (clients can override per request)            [true]
#   BESPOKE_EXPERT_VRAM_GB  vulkan: GiB of VRAM for cached MoE experts (KV for BESPOKE_CTX also lives in VRAM)  [12.25]
#   BESPOKE_EXPERT_COUNTS   vulkan: optional expert-usage file that seeds which experts start in VRAM
#   BESPOKE_NGRAM           cuda: path to the n-gram (PLE) table                          (required for cuda)
# Engine tuning knobs (BESPOKE_MTP, BESPOKE_CPU_TIER, …) are read by the engine itself from the environment.
set -e
DIR=$(cd "$(dirname "$0")/../.." && pwd)
CONFIG=${1:-$BESPOKE_CONFIG}
if [ -n "$CONFIG" ]; then
  [ -f "$CONFIG" ] || CONFIG="$DIR/bespoke-infer/configs/$CONFIG"
  [ -f "$CONFIG" ] || { echo "config not found: $1" >&2; exit 1; }
  # Only keys not already set in the environment are taken from the file.
  while IFS= read -r line || [ -n "$line" ]; do
    case "$line" in ''|\#*) continue ;; esac
    key=${line%%=*}; val=${line#*=}
    eval "[ -n \"\${$key+x}\" ] || export $key=\"\$val\""
  done < "$CONFIG"
fi
: "${BESPOKE_MODEL:?BESPOKE_MODEL is required (set it or pass a config file)}"
ENGINE=${BESPOKE_ENGINE:-vulkan}
NAME=${BESPOKE_NAME:-$(basename "$BESPOKE_MODEL")}
ADDR=${BESPOKE_HOST:-0.0.0.0}:${BESPOKE_PORT:-8091}
CTX=${BESPOKE_CTX:-65536}
MAXT=${BESPOKE_MAX_TOKENS:-65536}
THINK=${BESPOKE_THINKING:-true}
# cuda = the VENE core binary (cores/vene-flashnext-cuda); on VENE prefer tools/vene-shell.sh (shell + core).
case "$ENGINE" in
  vulkan) BIN=$DIR/target/release/bespoke; SUB=vk-serve; BUILD="-p bespoke --features vulkan" ;;
  cuda) BIN=$DIR/target/release/vene-flashnext-cuda; SUB=serve; BUILD="-p vene-flashnext-cuda" ;;
  *) echo "BESPOKE_ENGINE must be vulkan or cuda" >&2; exit 1 ;;
esac
if ! "$BIN" --help 2>/dev/null | grep -q " $SUB "; then
  echo "building $(basename "$BIN") ..."
  (cd "$DIR" && cargo build --release $BUILD)
fi
echo "starting $NAME: engine $ENGINE, ctx $CTX, max reply $MAXT, on $ADDR (loading can take minutes) ..."
if [ "$ENGINE" = vulkan ]; then
  set -- --expert-vram-gb "${BESPOKE_EXPERT_VRAM_GB:-12.25}"
  [ -n "$BESPOKE_EXPERT_COUNTS" ] && set -- "$@" --expert-counts "$BESPOKE_EXPERT_COUNTS"
else
  : "${BESPOKE_NGRAM:?BESPOKE_NGRAM is required for the cuda engine}"
  set -- --ngram "$BESPOKE_NGRAM"
fi
exec "$BIN" "$SUB" --model "$BESPOKE_MODEL" --name "$NAME" --addr "$ADDR" --ctx "$CTX" \
  --max-tokens "$MAXT" --thinking "$THINK" "$@"
