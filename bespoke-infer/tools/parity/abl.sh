#!/bin/bash
# abl.sh TAG "arm:ENV=V,ENV=V" ... — served dec8k / dec32k (prof_points, fresh prompt cache), seeds $SEEDS (default 11 22),
# arms interleaved per seed; prints ms/token and tokens/round. Each run takes the GPU lock. An arm's TGT=<dir> runs the
# binaries of another build (e.g. a second worktree's target/release) for A/Bs across commits.
TAG=$1; shift; W=/mnt/barbara/bespoke/wt-plan; S=/mnt/barbara/bespoke/sim/abl/$TAG; mkdir -p $S
POINTS=${POINTS:-dec8k,dec32k}
for seed in ${SEEDS:-11 22}; do for arm in "$@"; do
  name=${arm%%:*}; envs=${arm#*:}; [ "$envs" = "$arm" ] && envs=""
  O=$S/$name-s$seed; rm -rf $O; mkdir -p $O/pc
  T=$W/target/release; case ",$envs," in *,TGT=*) T=$(echo ",$envs," | sed 's/.*,TGT=\([^,]*\),.*/\1/'); envs=$(echo ",$envs," | sed 's/,TGT=[^,]*//; s/^,//; s/,$//');; esac
  [ -n "$COLD" ] && python3 /mnt/barbara/bespoke/sim/ngcold.py
  flock /mnt/barbara/bespoke/gpu.lock bash -c "
  if [ -n \"\$(pgrep -x vene-flashnext-)\" ]; then echo another engine; exit 1; fi
  sed -e \"s#\\\"../../target/release/#\\\"$T/#\" -e \"s#^BESPOKE_PCACHE_DIR = .*#BESPOKE_PCACHE_DIR = \\\"$O/pc\\\"#\" -e \"s#^log_dir = .*#log_dir = \\\"$O\\\"#\" $W/bespoke-infer/configs/shell-vene-gguf.toml > $O/shell.toml
  python3 /mnt/barbara/bespoke/sim/ablcfg.py $O/shell.toml \"$envs\"
  env $(echo ${envs//,/ } | tr + ,) $T/bespoke-shell $O/shell.toml > $O/shell.log 2>&1 & SP=\$!
  for i in \$(seq 60); do curl -s -m 1 localhost:8095/health >/dev/null && break; sleep 1; done
  curl -s -m 1900 -X POST localhost:8095/admin/cores/qwen3.8-flash-next/load >/dev/null
  PROF_SEED=$seed PROF_NO_NSYS=1 python3 $W/bespoke-infer/tools/prof_points.py http://127.0.0.1:8095 x $O $POINTS > $O/points.log 2>&1
  kill \$SP; for i in \$(seq 120); do [ -z \"\$(pgrep -x vene-flashnext-)\" ] && break; sleep 1; done; rm -rf $O/pc; sleep 3"
  python3 -c "
import json; p=json.load(open(\"$O/points.json\")); out=[]
for k,v in p.items():
    if k.startswith(\"dec\"): n=v[\"predicted_n\"]; a=v[\"draft_n_accepted\"]; out.append(\"%s %.2f ms/t %.2f t/r %.1f ms/r\"%(k,v[\"predicted_ms\"]/n,n/(n-a),v[\"predicted_ms\"]/(n-a)))
    else: out.append(\"%s %.0f tok/s\"%(k,1e3*v[\"prompt_n\"]/v[\"prompt_ms\"]))
print(\"$name s$seed:\", \", \".join(out), flush=True)" 2>/dev/null || echo "$name s$seed: FAILED"
done; done
echo ABLDONE
