#!/usr/bin/env python3
"""ngram_hot.py OUT_IDS N TEXT... — rank n-gram table rows by how often the given training texts use them (via
`vene-flashnext-cuda ngram-ids`) and write the top N row ids, hottest first, as u32 LE (input to `ngram_pack --hot`).
Keep benchmark / eval text out of the training texts (cuda L-161). Env: BIN, MODEL, NGRAM."""
import os, subprocess, sys, tempfile
import numpy as np

out, n, texts = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
acc_u = acc_c = None
with tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(out))) as tmp:
    for t in texts:
        f = os.path.join(tmp, "ids")
        subprocess.run([os.environ["BIN"], "ngram-ids", "--model", os.environ["MODEL"], "--ngram", os.environ["NGRAM"],
                        "--text", t, "--out", f], check=True)
        u, c = np.unique(np.fromfile(f, dtype=np.uint64), return_counts=True)
        if acc_u is None:
            acc_u, acc_c = u, c
        else:
            au, ac = np.concatenate([acc_u, u]), np.concatenate([acc_c, c])
            o = np.argsort(au, kind="stable"); au, ac = au[o], ac[o]
            acc_u, idx = np.unique(au, return_index=True); acc_c = np.add.reduceat(ac, idx)
        print(t, "distinct %.1fM" % (len(acc_u) / 1e6), flush=True)
order = np.argsort(-acc_c.astype(np.int64), kind="stable")[:n]
acc_u[order].astype(np.uint32).tofile(out)
print("top %d rows: counts %d .. %d" % (len(order), acc_c[order[0]], acc_c[order[-1]]))
