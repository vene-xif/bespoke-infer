#!/bin/bash
# pfs.sh: served prefill points (pf8k, turn512, pf32k) with the GGUF bundle config; EXTRA="K=V ..." into [core.env]
R=/mnt/chonker/projects/bespoke; O=/mnt/barbara/bespoke/sim/gs/${TAG:-pfs}; mkdir -p $O
if [ -n "$(pgrep -x vene-flashnext-)" ] || systemctl --user is-active --quiet strata; then echo "another engine is running"; exit 1; fi
sed -e "s#\"../../target/release/#\"$R/target/release/#" $R/bespoke-infer/configs/shell-vene-gguf.toml > $O/shell.toml
for kv in $EXTRA; do sed -i "s#^\[core.env\]#[core.env]\n${kv%%=*} = \"${kv#*=}\"#" $O/shell.toml; done
BESPOKE_SHELL_CONFIG=$O/shell.toml $R/bespoke-infer/tools/vene-shell.sh start > $O/start.log 2>&1
PROF_SEED=1234 PROF_NO_NSYS=1 python3 $R/bespoke-infer/tools/prof_points.py http://127.0.0.1:8095 x $O ${POINTS:-pf8k,turn512,pf32k} > $O/points.log 2>&1 || tail -3 $O/points.log
cp /mnt/barbara/bespoke/shell-logs/core-qwen3.8-flash-next.log $O/core.log
$R/bespoke-infer/tools/vene-shell.sh stop > /dev/null 2>&1
python3 -c "
import json; p=json.load(open('$O/points.json'))
for k,v in p.items(): print(k, v['prompt_n'], 'tokens %.0f ms, %.0f tok/s' % (v['prompt_ms'], 1e3*v['prompt_n']/v['prompt_ms']))"
