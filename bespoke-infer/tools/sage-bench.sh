#!/bin/bash
# sage-bench.sh [extra gen args] — the Sage A1.5 decode benchmark on CHERRY.
# Reports median ms/token and t/s over 3 repetitions of 128 tokens from the model card prompt (7,183 tokens of context),
# with routing-counts expert placement. This is the number quoted in the engine LOG.
# Usage: bespoke-infer/tools/sage-bench.sh                      # serving config (262k, 9 GiB experts)
#        CTX=65536 EXPERT_GIB=12 bespoke-infer/tools/sage-bench.sh
set -euo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd)
DATA=${BESPOKE_DATA:-/mnt/off/30-work/2026-11_bespoke-data}
M=${BESPOKE_MODEL:-$DATA/models/Sage-A1.5-exl3-4.0bpw}
CTX=${CTX:-262144}
EXPERT_GIB=${EXPERT_GIB:-9}
COUNTS=${COUNTS:-$DATA/calib/sage-route-counts-junkinfer-26k.json}
PROMPT=${PROMPT:-$M/SOURCE_MODEL_CARD.md}
REPS=${REPS:-3}
TOKENS=${TOKENS:-128}

if [ -n "$(pgrep -x cherry-sage-vulk)" ]; then
  echo "a Sage core is already running: stop it first (tools/sage-shell.sh stop)" >&2
  exit 1
fi

cd "$R"
cargo build --release -p cherry-sage-vulkan 2>&1 | grep -E "^(error|warning: unused)" -A5 || true
echo "[bench] ctx $CTX, expert_gib $EXPERT_GIB, placement $(basename "${COUNTS:-none}"), prompt $PROMPT"
exec ./target/release/cherry-sage-vulkan gen \
  --model "$M" --prompt-file "$PROMPT" --max-tokens "$TOKENS" --reps "$REPS" \
  --ctx "$CTX" --expert-gib "$EXPERT_GIB" ${COUNTS:+--expert-counts "$COUNTS"} "$@"
