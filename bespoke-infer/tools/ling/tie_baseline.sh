#!/bin/bash
# LING-CORE-PLAN step 0: re-measure TinyInfer's engine (TIE) on CHERRY, today's machine state.
# Same binaries / flags as TinyInfer's own benchmarks (docs/engineering-log.md, tools/serve_ab2.sh, ling3_cpu_tie).
# usage: tie_baseline.sh [OUT_DIR]   (default /mnt/off/30-work/2026-11_bespoke-data/ling/baseline/<timestamp>)
# Never run alongside another model process (va-llm-ling.service must be stopped).
set -u
TI=/mnt/off/30-work/2026-11_tinyinfer
B=$TI/engine/build-cpu/bin
M=/mnt/dura/models/Ling-3.0-tiny-i-quality.gguf
OUT=${1:-/mnt/off/30-work/2026-11_bespoke-data/ling/baseline/$(date +%Y%m%d-%H%M)}
mkdir -p "$OUT"; cd "$OUT" || exit 1
PORT=8291
# TIE production defaults (ling3_cpu_tie section 1)
export TI_DECODE=1 TI_PREFILL=1 TI_HEAD2=q3_K TI_HEAD2_C=1024 TI_ROUTER_BF16=1 TI_ATT_ALL_THREADS=1 TI_FTZ=1 TI_SPARSE=0

{ date -Is; uname -r; git -C $TI/engine rev-parse --short HEAD; free -m; uptime
  cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor; cat /sys/kernel/mm/transparent_hugepage/enabled
  env | grep '^TI_' | sort; } > machine.txt 2>&1

bench() { $B/llama-bench -m $M --repack 0 -r 1 "$@" 2>/dev/null | grep -E '^\| bailing' ; }

# 1. llama-bench decode (tg256 at depth 0 / 8k / 32k) and prefill (pp512 d0, pp2048 @ 8k / 30k), 2 rounds
for rep in 1 2; do
  bench -t 6 -p 0 -n 256 -ub 2048 -b 2048 -d 0,8192,32768 | sed "s/^/rep=$rep /" >> bench_tg.txt
  bench -t 6 -n 0 -p 512 -ub 512 -b 512 -d 0 | sed "s/^/rep=$rep /" >> bench_pp.txt
  bench -t 6 -n 0 -p 2048 -ub 2048 -b 2048 -d 8192,30000 | sed "s/^/rep=$rep /" >> bench_pp.txt
done

# 2. server (production flags: -t 4 -tb 6, ub/b 2048, c 131072, np 1), 1-stream decode x2, prefill ~9.5k / ~27.6k
$B/llama-server -m $M -t 4 -tb 6 -c 131072 -np 1 -b 2048 -ub 2048 --host 127.0.0.1 --port $PORT --jinja \
  --chat-template-kwargs '{"enable_thinking": false}' > server.log 2>&1 < /dev/null &
SP=$!
until curl -sf http://127.0.0.1:$PORT/health > /dev/null; do sleep 2; kill -0 $SP 2>/dev/null || { echo "server died" >> serve.txt; break; }; done
if kill -0 $SP 2>/dev/null; then
  for rep in 1 2; do
    python3 $TI/tinyinfer/tools/serve_bench.py http://127.0.0.1:$PORT decode 1 1024 >> serve.txt 2>&1
    python3 $TI/tinyinfer/tools/serve_bench.py http://127.0.0.1:$PORT prefill $TI/data/corpus_full.txt 24000 >> serve.txt 2>&1
    python3 $TI/tinyinfer/tools/serve_bench.py http://127.0.0.1:$PORT prefill $TI/data/corpus_full.txt 72000 >> serve.txt 2>&1
  done
  kill $SP; wait $SP
fi

# 3. KL vs BF16 (4k file, 3 chunks; the engine's decode path), as TinyInfer's klfinal.sh
$B/llama-ti-kld -m $M --no-repack --kl-divergence-base $TI/data/bf16_c4096_3ch.kld --chunks 3 -t 6 -b 2048 -ub 512 \
  2>&1 | grep -E 'ti-kld' > kld.txt
echo BASELINE_DONE >> machine.txt
