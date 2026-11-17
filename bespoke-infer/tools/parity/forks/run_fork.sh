#!/bin/bash
# run_fork.sh FORK ARM TAG [POINTS] — the depth points (depth_points.py, same prompts / seed / sampling as depth.sh) on a
# Strata fork, for side-by-side comparison with Strata and Bespoke. FORK: unbiased (robertkarl/UnbiasedStrata) or adamant
# (nixcat-dev/adamant); ARM: matched (Strata's served flags, our UD-IQ3_XXS, Strata's drafter) or default (the fork's own
# defaults). Run under the GPU lock, one engine at a time. Output: /mnt/barbara/bespoke/sim/depth/$TAG/.
set -u
FORK=$1; ARM=$2; TAG=$3; POINTS=${4:-8k,32k}; SEED=${SEED:-11}
F=/mnt/barbara/bespoke/forks; M=/mnt/barbara/bespoke/models/Qwen3.8-Flash-Next-UD-IQ3_XXS-gguf/strata-set
SD=/mnt/chonker/projects/Strata-data; T=/mnt/barbara/bespoke/wt-plan/bespoke-infer/tools
O=/mnt/barbara/bespoke/sim/depth/$TAG; mkdir -p $O; rm -f $O/points.json
if [ -n "$(pgrep -x vene-flashnext-)" ] || [ -n "$(pgrep -x bespoke-shell)" ] || [ -n "$(pgrep -x strata)" ] || [ -n "$(pgrep -x basalt)" ]; then
  echo "another engine is running"; exit 1; fi
export LD_LIBRARY_PATH=/usr/local/cuda-13.2/lib64
STRATA_ARGS="--pack $SD/packs/ud-iq3xxs --native $M/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf \
 --ple-gguf $M/Qwen3.8-Flash-Next-UD-IQ3_XXS-00004-of-00004.gguf --expert-profile /mnt/chonker/projects/strata/data/expert-profile.bin \
 --expert-cache auto --prefill auto --spec 4 --mtp $SD/mtp/rt --max-context 262144 --kv int8 --kv-resident 32768 --vision \
 --pcie-frac 0.35 --spec-min-p 0.70 --adapt-every 1 --adapt-swaps 160 --adapt-decay 0.97 --vram-reserve-mib 1216"
case $FORK in
  unbiased)
    PORT=8649
    EARGS=$STRATA_ARGS
    [ "$ARM" = default ] && EARGS="--pack $SD/packs/ud-iq3xxs --native $M/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf \
      --ple-gguf $M/Qwen3.8-Flash-Next-UD-IQ3_XXS-00004-of-00004.gguf --expert-profile /mnt/chonker/projects/strata/data/expert-profile.bin \
      --expert-cache auto --prefill auto --spec 4 --mtp $SD/mtp/rt --max-context 262144 --kv int8 --kv-resident 32768"
    ( cd $F/UnbiasedStrata && exec build/bin/unbiased-strata --engine build/bin/strata -m $M/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf \
        --host 127.0.0.1 --port $PORT --alias m -- $EARGS ) > $O/engine.log 2>&1 &
    SP=$! ;;
  adamant)
    PORT=8650
    PACK=${PACK:-/mnt/chonker/bespoke-forks/Qwen3.8-FN-UD-IQ3_XXS-strata-mtp.basalt}
    if [ "$ARM" = matched ]; then
      ENG='"spec": 4, "kv-resident": 32768, "max-context": 262144, "expert-cache": "auto", "prefill": "auto", "adapt-every": 1, "adapt-swaps": 160, "adapt-decay": 0.97, "vram-reserve-mib": 1216'
    else
      ENG='"max-context": 262144, "kv-resident": 32768'
    fi
    cat > $O/basalt_config.json <<JSON
{ "version": 2, "models": [{ "alias": "m", "model": "$PACK", "kv": "int8" }], "engine": { $ENG }, "server": { "port": $PORT } }
JSON
    ( cd $F/adamant && exec bin/basalt serve --config $O/basalt_config.json ) > $O/engine.log 2>&1 &
    SP=$! ;;
esac
URL=http://127.0.0.1:$PORT
# ready = the model answers (adamant's server is up before its engine: wait for its model to be "loaded")
for i in $(seq 360); do
  R=$(curl -fsS -m 4 $URL/v1/models 2>/dev/null) || { sleep 5; continue; }
  [ "$FORK" != adamant ] && break
  echo "$R" | grep -q '"loaded"' && ! echo "$R" | grep -q '"loading"' && break
  sleep 5
done
PROF_SEED=$SEED python3 $T/depth_points.py $URL $O $POINTS > $O/points.log 2>&1
kill $SP; for i in $(seq 60); do [ -z "$(pgrep -x strata)$(pgrep -x basalt)$(pgrep -x unbiased-strata)" ] && break; sleep 2; done
python3 - $O <<'PY'
import json, sys
o = sys.argv[1]
try: p = json.load(open(o + "/points.json"))
except Exception as e: print("no points:", e); sys.exit()
for k, v in p.items():
    if k.startswith("dec"):
        n, a, d = v["predicted_n"], v.get("draft_n_accepted") or 0, v.get("draft_n") or 0
        print(f"{k}: {v['predicted_ms']/n:.2f} ms/token, {n/max(n-a,1):.2f} tokens/round, drafts {d} accepted {a}")
    else:
        print(f"{k}: {1e3*v['prompt_n']/v['prompt_ms']:.0f} tok/s ({v['prompt_n']} tokens)")
PY
