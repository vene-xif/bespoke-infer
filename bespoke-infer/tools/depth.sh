#!/bin/bash
# depth.sh — WORKPLAN S2/S3: the depth points (depth_points.py) on one engine, with a 1 Hz nvidia-smi log beside them.
#   ENGINE=bespoke|strata  SEED= (default 11)  MODE=greedy (temperature 0, S4)  POINTS= (default 32k,64k,128k,200k)
#   TAG= (output dir name)  W= repo checkout / worktree whose binaries and configs run (default the canonical one)
#   CFG= Strata wrapper config (default parity/wrap/strata-ud3xxs.json) or the Bespoke shell config (default the GGUF bundle)
#   SENV="A=1 B=2": extra environment for the Strata service (e.g. its STRATA_VERIFY_PROFILE / STRATA_DECODE_TIMING
#   instrumentation; its stderr lands in the engine log)
#   ENGINE_BIN= an engine binary instead of the tree's own (A/Bs between builds)
#   CLIENT= the client script instead of depth_points.py (same arguments; e.g. tools/calib_run.py, POINTS = its cells)
#   NSYS=node|graph + CAPTURE=pf128k,dec128k,...: the engine runs under `nsys launch` (cuda-graph-trace NSYS) and those
#   points are captured (S5 step maps; Strata allows one capture per launch), exported to sqlite next to points.json
# Run under the GPU lock: flock /mnt/barbara/bespoke/gpu.lock bespoke-infer/tools/depth.sh. One engine at a time.
# Output: /mnt/barbara/bespoke/sim/depth/$TAG/{points.json, points.log, smi.csv, engine.log, summary.txt}.
set -u
ENGINE=${ENGINE:-bespoke}; SEED=${SEED:-11}; MODE=${MODE:-sampled}; POINTS=${POINTS:-32k,64k,128k,200k}
W=${W:-/mnt/chonker/projects/bespoke}; T=$W/bespoke-infer/tools
TAG=${TAG:-$ENGINE-$MODE-s$SEED}; O=/mnt/barbara/bespoke/sim/depth/$TAG; mkdir -p $O; rm -f $O/points.json
export XDG_RUNTIME_DIR=/run/user/1000 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus
if [ -n "$(pgrep -x vene-flashnext-)" ] || [ -n "$(pgrep -x bespoke-shell)" ] || systemctl --user is-active --quiet strata \
   || systemctl --user is-active --quiet ab-prof; then echo "another engine is running"; exit 1; fi
[ -f /mnt/barbara/bespoke/sim/depth-inputs.json ] || /mnt/barbara/bespoke/venv-tools/bin/python $T/depth_inputs.py /mnt/barbara/bespoke/sim/depth-inputs.json
nvidia-smi --query-gpu=timestamp,memory.used,clocks.sm,power.draw,clocks_throttle_reasons.active --format=csv,noheader -l 1 > $O/smi.csv &
SMI=$!
NS="/usr/local/bin/nsys launch --session-new=$ENGINE --trace=cuda,nvtx,osrt --cuda-graph-trace=${NSYS:-node} --wait=all"
if [ -n "${NSYS:-}" ]; then export PROF_SESSION=$ENGINE PROF_CAPTURE=${CAPTURE:-}; fi
if [ "$ENGINE" = strata ]; then
  SC=${CFG:-/mnt/barbara/bespoke/parity/wrap/strata-ud3xxs.json}
  if [ -n "${NSYS:-}" ]; then
    printf '#!/bin/sh\nexec %s /mnt/chonker/projects/strata/engine/strata "$@"\n' "$NS" > $O/strata-nsys.sh; chmod +x $O/strata-nsys.sh
    python3 -c "import json,sys; c=json.load(open(sys.argv[1])); c['exe']=sys.argv[2]; json.dump(c,open(sys.argv[3],'w'),indent=1)" $SC $O/strata-nsys.sh $O/strata.json
    SC=$O/strata.json
  fi
  SE=""; for kv in ${SENV:-}; do SE="$SE --setenv=$kv"; done
  systemd-run --user --unit=ab-prof --collect $SE /bin/sh -c "cd /mnt/chonker/projects/strata && exec .venv/bin/python serve/server.py --engine strata --config $SC --port 8647" >/dev/null
  URL=http://127.0.0.1:8647
  for i in $(seq 240); do curl -fsS -m 4 $URL/v1/models >/dev/null 2>&1 && break; sleep 5; done
else
  # Cold prefills: an empty prompt-cache spill directory per run (the bundle's pcache-q8 persists checkpoints on disk,
  # so a repeated prompt would resume from one).
  rm -rf $O/pc; mkdir -p $O/pc
  sed -e "s#\"../../target/release/#\"$W/target/release/#" -e "s#^BESPOKE_PCACHE_DIR = .*#BESPOKE_PCACHE_DIR = \"$O/pc\"#" \
      ${CFG:-$W/bespoke-infer/configs/shell-vene-gguf.toml} > $O/shell.toml
  if [ -n "${NSYS:-}" ]; then
    NSA=$(echo "$NS" | sed 's/ /", "/g')
    sed -i "s#\"$W/target/release/vene-flashnext-cuda\"#\"$NSA\", \"$W/target/release/vene-flashnext-cuda\"#" $O/shell.toml
  fi
  # ENGINE_BIN=path: that engine binary instead of the tree's (A/Bs between builds)
  [ -n "${ENGINE_BIN:-}" ] && sed -i "s#\"$W/target/release/vene-flashnext-cuda\"#\"$ENGINE_BIN\"#" $O/shell.toml
  $W/target/release/bespoke-shell $O/shell.toml > $O/shell.log 2>&1 &
  SP=$!
  URL=http://127.0.0.1:8095
  for i in $(seq 60); do curl -s -m 1 $URL/health >/dev/null && break; sleep 1; done
  curl -s -m 1900 -X POST $URL/admin/cores/qwen3.8-flash-next/load; echo
fi
PROF_SEED=$SEED MODE=$MODE python3 ${CLIENT:-$T/depth_points.py} $URL $O $POINTS > $O/points.log 2>&1
if [ "$ENGINE" = strata ]; then
  journalctl --user -u ab-prof --no-pager -o cat > $O/engine.log 2>/dev/null; systemctl --user stop ab-prof
else
  cp /mnt/barbara/bespoke/shell-logs/core-qwen3.8-flash-next.log $O/engine.log 2>/dev/null; kill $SP; rm -rf $O/pc
fi
for i in $(seq 120); do [ -z "$(pgrep -x vene-flashnext-)" ] && [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 1000 ] && break; sleep 2; done
kill $SMI
for f in $O/*.nsys-rep; do [ -f "$f" ] && nsys export -t sqlite -f true -o ${f%.nsys-rep}.sqlite $f > /dev/null 2>&1; done
python3 - "$O" > $O/summary.txt <<'PY'
import json, sys, datetime
o = sys.argv[1]; p = json.load(open(f"{o}/points.json"))
smi = []
for line in open(f"{o}/smi.csv"):
    f = [x.strip() for x in line.split(",")]
    try: smi.append((datetime.datetime.strptime(f[0], "%Y/%m/%d %H:%M:%S.%f").timestamp(), int(f[1].split()[0])))
    except Exception: pass
for k, v in p.items():
    if "error" in v: print(f"{k}: ERROR {v['error']}"); continue
    peak = max([m for t, m in smi if v["start"] - 1 <= t <= v["end"] + 1] or [0])
    if k.startswith("dec"):
        n, ms, a, d = v["predicted_n"], v["predicted_ms"], v.get("draft_n_accepted") or 0, v.get("draft_n") or 0
        r = n - a
        print(f"{k}: {ms / n:.2f} ms/token, {r} rounds, {n / max(r, 1):.2f} tokens/round, {d / max(r, 1):.2f} drafts/round, accept {a / max(d, 1):.2f}, peak {peak} MiB")
    else:
        print(f"{k}: {v['prompt_n']} tokens {v['prompt_ms']:.0f} ms, {1e3 * v['prompt_n'] / v['prompt_ms']:.0f} tok/s, peak {peak} MiB")
PY
cat $O/summary.txt
