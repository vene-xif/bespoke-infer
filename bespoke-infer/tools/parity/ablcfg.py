# ablcfg.py TOML "K=V,K=V" — set each K in the shell config [core.env] (replace the line if present, else add it):
# keys the bundle config sets itself are NOT overridden by the inherited environment. "+" in a value means ",".
import sys, re
p, envs = sys.argv[1], sys.argv[2]
s = open(p).read()
for kv in [x for x in envs.split(",") if "=" in x]:
    k, v = kv.split("=", 1); v = v.replace("+", ",")
    line = f"{k} = \"{v}\""
    if re.search(rf"^{k} = .*$", s, re.M): s = re.sub(rf"^{k} = .*$", line, s, flags=re.M)
    else: s = s.replace("[core.env]\n", "[core.env]\n" + line + "\n", 1)
open(p, "w").write(s)
