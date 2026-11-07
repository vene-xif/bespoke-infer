# Greedy completion from JunkInfer's Sage with top-20 probs; writes inputs.json + junk.json.
import json, urllib.request, sys
import subprocess, tempfile
M = "/mnt/off/30-work/2026-11_bespoke-data/models/Sage-A1.5-exl3-4.0bpw"
def enc(text):
    with tempfile.NamedTemporaryFile("w", delete=False) as f: f.write(text)
    return json.loads(subprocess.check_output(["/home/vene/Projects/Bespoke/target/release/bespoke","tokenize","--model",M,"--text",f.name]))
prompts = {
  "prose": "<|im_start|>user\nWrite two sentences about the history of the printing press.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
  "code": "<|im_start|>user\nWrite a Python function that returns the n-th Fibonacci number iteratively.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
}
cases, junk = [], {}
for cid, text in prompts.items():
    ids = enc(text)
    body = {"prompt": ids, "n_predict": 48, "temperature": 0, "top_k": 1, "n_probs": 20, "cache_prompt": False, "post_sampling_probs": False}
    req = urllib.request.Request("http://192.168.1.4:8080/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=600))
    gen = [p["id"] for p in r["completion_probabilities"]]
    tops = [[(t["id"], t["logprob"]) for t in p["top_logprobs"]] for p in r["completion_probabilities"]]
    full = ids + gen
    pos = list(range(len(ids) - 1, len(full) - 1))  # logits at pos predict token pos+1
    cases.append({"id": cid, "token_ids": full, "positions": pos})
    junk[cid] = {"positions": pos, "gen": gen, "top": tops, "text": r["content"]}
    print(cid, len(ids), len(gen), repr(r["content"][:120]), r.get("timings", {}).get("predicted_per_second"))
json.dump({"cases": cases}, open(sys.argv[1] + "/inputs.json", "w"))
json.dump(junk, open(sys.argv[1] + "/junk.json", "w"))
