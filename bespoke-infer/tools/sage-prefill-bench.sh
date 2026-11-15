#!/usr/bin/env bash
# sage-prefill-bench.sh BIN [N] [CTX] [EXPERT_GIB] — repeatable prefill benchmark.
#
# Runs the fixed 7,183-token model-card prompt N times through `gen`, extracts the prefill line, and prints per-run
# seconds plus median/mean/min/max/stdev and tok/s. One engine at a time; the caller is responsible for an idle GPU.
#
# The point of the repetition is noise: a single prefill run on this card varies by a few percent between processes,
# so a change that claims 5 % must be separated from that spread. Exit status is non-zero if fewer than N runs parsed.
set -u
BIN=${1:?usage: sage-prefill-bench.sh BIN [N] [CTX] [EXPERT_GIB]}
N=${2:-5}
CTX=${3:-8192}
GIB=${4:-11}
R=${R:-/mnt/off/30-work/2026-11_bespoke-data}
M="$R/models/Sage-A1.5-exl3-4.0bpw"
C="--expert-counts $R/calib/sage-route-counts-junkinfer-26k.json"
PROMPT="$M/SOURCE_MODEL_CARD.md"
TOKS=$(grep -o 'prefill [0-9]* tokens' <("$BIN" gen --model "$M" --prompt-file "$PROMPT" --max-tokens 1 --reps 1 --ctx "$CTX" --expert-gib "$GIB" $C 2>&1) | head -1 | grep -o '[0-9]*')
[ -n "${TOKS:-}" ] || { echo "FAIL: could not determine prompt length"; exit 1; }

samples=()
for i in $(seq 1 "$N"); do
    out=$("$BIN" gen --model "$M" --prompt-file "$PROMPT" --max-tokens 4 --reps 1 --ctx "$CTX" --expert-gib "$GIB" $C 2>&1)
    s=$(printf '%s\n' "$out" | grep -oE "prefill [0-9]+ tokens in [0-9.]+ s" | grep -oE "[0-9.]+ s$" | tr -d ' s')
    if [ -z "${s:-}" ]; then
        echo "run $i: no prefill line"
        printf '%s\n' "$out" | tail -3
        continue
    fi
    samples+=("$s")
    printf 'run %d: %s s  (%.1f tok/s)\n' "$i" "$s" "$(awk -v t="$TOKS" -v s="$s" 'BEGIN{print t/s}')"
done

n=${#samples[@]}
[ "$n" -ge "$N" ] || { echo "FAIL: parsed $n of $N runs"; exit 1; }
# Sorted in the shell: mawk has no asort(), and this box's awk is mawk.
sorted=$(printf '%s\n' "${samples[@]}" | sort -n)
printf '%s\n' "$sorted" | awk -v toks="$TOKS" -v ctx="$CTX" -v gib="$GIB" '
{ v[NR]=$1; s+=$1 }
END {
    n=NR; mean=s/n
    for (i=1;i<=n;i++) d+=(v[i]-mean)^2
    sd=sqrt(d/n)
    med=(n%2)? v[(n+1)/2] : (v[n/2]+v[n/2+1])/2
    printf "PREFILL ctx=%s gib=%s tokens=%s runs=%d\n", ctx, gib, toks, n
    printf "  median %.3f s  (%.1f tok/s)\n", med, toks/med
    printf "  mean   %.3f s  stdev %.3f s  (%.2f %% of mean)\n", mean, sd, 100*sd/mean
    printf "  min    %.3f s  max %.3f s  spread %.2f %%\n", v[1], v[n], 100*(v[n]-v[1])/v[1]
}'
