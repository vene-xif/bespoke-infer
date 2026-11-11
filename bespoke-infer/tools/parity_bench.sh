#!/bin/bash
# parity_bench.sh URL OUT_DIR — W1–W5 against any OpenAI-compatible server (Bespoke shell, Strata), the sequence of the
# owner's backends-ab/run_gsq_regime.sh (Strata baseline): W1 p1 (warm) + p2, W2 p1 + p2, W3 4k / 8k, W4 ×2, W5 32k / 64k; then
# depth_sweep.py (8k–64k single prompts and append turns).
# Summarize with parity_summary.py OUT_DIR [OUT_DIR ...]. WORKPLAN N.1.
set -u
URL=$1; OUT=$2
AB=/mnt/chonker/projects/backends-ab
PY=/mnt/chonker/projects/strata/.venv/bin/python
T=/mnt/chonker/bespoke-data/scratch/xolotl/tools
mkdir -p "$OUT"; cd "$AB"
export PYTHONPATH=$T${PYTHONPATH:+:$PYTHONPATH}
log() { echo "[$(date +%T)] $*" | tee -a "$OUT/run.log"; }
log "W1 p1"; python3 bench_ab.py "$URL" /dev/null --limit 5000 --bias --warm > "$OUT/w1-p1.jsonl" 2> "$OUT/w1-p1.stderr"
log "W1 p2"; python3 bench_ab.py "$URL" /dev/null --limit 5000 --bias --cases 2300000,2350000,2400000,2450000 > "$OUT/w1-p2.jsonl" 2> "$OUT/w1-p2.stderr"
log "W2 p1"; python3 bench_ab.py "$URL" /dev/null --limit 512 --cases 500000,540000,580000,620000,660000,700000,740000,780000,820000,860000,900000,940000 > "$OUT/w2-p1.jsonl" 2> "$OUT/w2-p1.stderr"
log "W2 p2"; python3 bench_ab.py "$URL" /dev/null --limit 512 --cases 1000000,1040000,1080000,1120000,1160000,1200000,1240000,1280000,1320000,1360000,1400000,1440000 > "$OUT/w2-p2.jsonl" 2> "$OUT/w2-p2.stderr"
log "W3 4k"; python3 $T/turnbench.py "$URL" --base 4000 --deltas 64,182,512,1024,2048 --json "$OUT/w3-base4k.json" > "$OUT/w3-base4k.stdout" 2>&1
log "W3 8k"; python3 $T/turnbench.py "$URL" --base 8000 --deltas 64,182,512,1024,2048 --json "$OUT/w3-base8k.json" > "$OUT/w3-base8k.stdout" 2>&1
log "W4 p1"; python3 bench_real.py "$URL" "$OUT/w4.json" 1 > "$OUT/w4-p1.stdout" 2>&1
log "W4 p2"; python3 bench_real.py "$URL" "$OUT/w4.json" 2 > "$OUT/w4-p2.stdout" 2>&1
log "W5 32k"; $PY w5_rafid.py run --url "$URL" --manifest w5-prompts-rafid-clean.json --depth 32k --out "$OUT/w5-32k.json" --warm > "$OUT/w5-32k.stdout" 2>&1
log "W5 64k"; $PY w5_rafid.py run --url "$URL" --manifest w5-prompts-rafid-clean.json --depth 64k --out "$OUT/w5-64k.json" --warm > "$OUT/w5-64k.stdout" 2>&1
log "depth sweep"; python3 /mnt/chonker/projects/bespoke/bespoke-infer/tools/depth_sweep.py run --url "$URL" --manifest /mnt/chonker/bespoke-data/scratch/inputs/depth-sweep.json --out "$OUT/depth.jsonl" > "$OUT/depth.out" 2>&1
log "done"
