#!/usr/bin/env bash
# End-to-end smoke of the Sage core: start `serve`, wait for health, check /capabilities, run one chat completion,
# then stop. Exits non-zero on the first failure, with the server log on stdout.
#
#   tools/sage-smoke.sh [port]
#
# Environment: SAGE_MODEL (model dir), SAGE_COUNTS (routing counts), SAGE_CTX (default 1024), SAGE_EXPERT_GIB (9).
set -euo pipefail

PORT="${1:-8092}"
MODEL="${SAGE_MODEL:-/mnt/off/30-work/2026-11_bespoke-data/models/Sage-A1.5-exl3-4.0bpw}"
COUNTS="${SAGE_COUNTS:-/mnt/off/30-work/2026-11_bespoke-data/calib/sage-route-counts-junkinfer-26k.json}"
CTX="${SAGE_CTX:-1024}"
GIB="${SAGE_EXPERT_GIB:-9}"
BIN="${SAGE_BIN:-$(cd "$(dirname "$0")/../.." && pwd)/target/release/cherry-sage-vulkan}"
LOG="/tmp/sage-smoke-server.log"

fail() { echo "FAIL: $*" >&2; echo "--- server log ---" >&2; tail -40 "$LOG" >&2 || true; kill "$PID" 2>/dev/null || true; exit 1; }

"$BIN" serve --model "$MODEL" --addr "127.0.0.1:$PORT" --name sage-smoke --ctx "$CTX" \
    --expert-gib "$GIB" --expert-counts "$COUNTS" >"$LOG" 2>&1 &
PID=$!
trap 'kill "$PID" 2>/dev/null || true' EXIT

echo "waiting for the core on 127.0.0.1:$PORT (model load takes ~90 s)"
for _ in $(seq 1 180); do
    if ! kill -0 "$PID" 2>/dev/null; then fail "server exited during load"; fi
    if curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then break; fi
    sleep 2
done
curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null || fail "no /health after 360 s"
echo "health: ok"

CAP=$(curl -fsS "http://127.0.0.1:$PORT/capabilities") || fail "/capabilities"
echo "capabilities: $CAP"
CAPC=$(printf '%s' "$CAP" | tr -d ' ')
case "$CAPC" in *'"tokenize":true'*) ;; *) fail "capabilities missing tokenize:true" ;; esac
case "$CAPC" in *'"logprobs":true'*) ;; *) fail "capabilities missing logprobs:true" ;; esac

BODY=$(curl -fsS -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H 'content-type: application/json' \
    -d '{"model":"sage-smoke","messages":[{"role":"user","content":"Reply with one word: the capital of France is"}],"max_tokens":16,"temperature":0}') \
    || fail "chat completion"
echo "completion: $BODY"
case "$BODY" in *'"content"'*) ;; *) fail "completion has no content" ;; esac
case "$BODY" in *'"error"'*) fail "completion returned an error" ;; esac

echo "PASS: serve end-to-end"
