# Re-query JunkInfer with n_predict=1 at every prefix so each scored position gets its top-20.
import json, urllib.request, sys
d = sys.argv[1]; inp = json.load(open(f"{d}/inputs.json")); junk = json.load(open(f"{d}/junk.json"))
for c in inp["cases"]:
    tops = []
    for p in c["positions"]:
        body = {"prompt": c["token_ids"][:p + 1], "n_predict": 1, "temperature": 0, "top_k": 1, "n_probs": 20, "cache_prompt": True}
        req = urllib.request.Request("http://192.168.1.4:8080/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
        r = json.load(urllib.request.urlopen(req, timeout=600))
        cp = r["completion_probabilities"][0]
        tops.append([(t["id"], t["logprob"]) for t in cp["top_logprobs"]])
    junk[c["id"]]["top"] = tops
    print(c["id"], sum(len(t) == 20 for t in tops), "/", len(tops))
json.dump(junk, open(f"{d}/junk.json", "w"))
