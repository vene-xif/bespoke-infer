#!/usr/bin/env python3
"""L-008 per-slot KV AutoQuant search driver (engine LOG L-008).

Runs the release cherry-inkling2-vulkan `forward` with an explicit KV spec
(CHERRY_KV / CHERRY_KV_TAIL / CHERRY_KV_ROT pinned per call, CHERRY_TUNE_DIR and
CHERRY_RESERVE_MIB fixed), scores the candidate logits against a kept bf16-KV
reference dump (paired per-position KL, dNLL, top-1 agreement, ppl), deletes the
candidate .f32 dump immediately after scoring, and appends one JSON record per run.

Env for every run (pinned, no inheritance):
  CHERRY_KV, CHERRY_KV_TAIL, CHERRY_KV_ROT, CHERRY_RESERVE_MIB=768,
  CHERRY_TUNE_DIR=~/.cache/cherry-inkling2, AUX_KV/AUX_KV_ROT unset.

usage:
  kv_autoquant.py run --name TAG --kv SPEC [--rot N] [--tail N]
                      --tokens FILE [--chunk 512] [--ref REF.f32]
                      [--no-score] [--keep] [--record FILE] [--bin PATH]

  kv_autoquant.py bytes SPEC          -> bytes/token of the paged full slots

records: one JSON object per line in --record (default tools/autoquant_results.json).
All temporary dumps live in /mnt/off/bespoke/g2/ only (plan L-008 disk rule).
"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path

import numpy as np

BIN = "/mnt/off/bespoke/target/bespoke-inkling/release/cherry-inkling2-vulkan"
G2 = "/mnt/off/bespoke/g2"
V = 200_058  # vocab_used
TUNE_DIR = os.path.expanduser("~/.cache/cherry-inkling2")

# format table (engine/src/kv.rs): id -> (name, data bytes / 128-value cell, scale bytes / cell)
FMT = {
    "bf16":   (0, 256, 0),
    "q8_0":   (1, 128, 8),
    "q6_0":   (2, 96, 8),
    "q5_0":   (3, 80, 8),
    "q4_0":   (4, 64, 8),
    "q4_1":   (5, 64, 16),
    "iq4_nl": (6, 64, 8),
    # KVarN pool tiles (engine pool_plane_bytes = 16*(2048*bits+1024) per 256-token plane):
    # per token per side = 8 heads * (16*bits + 8) bytes. Only valid in the 8 full slots.
    "kvarn6": (16, 96, 8),
    "kvarn5": (15, 80, 8),
    "kvarn4": (14, 64, 8),
    "kvarn3": (13, 48, 8),
    "kvarn2": (12, 32, 8),
}
FMT_ID = {v[0]: (k, v[1], v[2]) for k, v in FMT.items()}
# per token per slot side: 8 kv heads * (data + scale) bytes
def side_bytes(fmt):
    _, db, sb = FMT[fmt]
    return 8 * (db + sb)

SHORTS = {
    "bf16": ("bf16", "bf16"), "k8v8": ("q8_0", "q8_0"), "k6v6": ("q6_0", "q6_0"),
    "k8v6": ("q8_0", "q6_0"), "k6v8": ("q6_0", "q8_0"), "k5v5": ("q5_0", "q5_0"),
    "k4v4": ("q4_0", "q4_0"), "k4_1v4_1": ("q4_1", "q4_1"), "kiq4viq4": ("iq4_nl", "iq4_nl"),
    "k8v4": ("q8_0", "q4_0"), "k6v4": ("q6_0", "q4_0"),
}

def parse_pair(tok):
    if ":" in tok:
        a, b = tok.split(":", 1)
    else:
        a = b = tok
    a = a.strip(); b = b.strip()
    for x in (a, b):
        if x not in FMT:
            raise SystemExit(f"kv spec: unknown format {x!r} (kvarn excluded per L-007)")
    return a, b

def parse_spec(spec):
    """-> dict(kfull[8], vfull[8], kswa, vswa, tail). Shorthands and full=/swa=/tail= forms."""
    s = spec.strip().lower()
    if s in SHORTS:
        k, v = SHORTS[s]
        d = dict(kfull=[k] * 8, vfull=[v] * 8, kswa=k, vswa=v, tail=0)
        return d
    d = dict(kfull=["q6_0"] * 8, vfull=["q6_0"] * 8, kswa="q6_0", vswa="q6_0", tail=0)
    if s.startswith("bf16"):  # uniform pair form handled below via '='; plain pair:
        pass
    if "=" not in s:
        k, v = parse_pair(s)
        return dict(kfull=[k] * 8, vfull=[v] * 8, kswa=k, vswa=v, tail=0)
    for part in s.split(";"):
        part = part.strip()
        if not part:
            continue
        key, val = part.split("=", 1)
        key = key.strip()
        if key == "full":
            pairs = [parse_pair(p) for p in val.split(",")]
            if len(pairs) == 1:
                d["kfull"] = [pairs[0][0]] * 8; d["vfull"] = [pairs[0][1]] * 8
            elif len(pairs) == 8:
                d["kfull"] = [p[0] for p in pairs]; d["vfull"] = [p[1] for p in pairs]
            else:
                raise SystemExit("full= needs 1 or 8 pairs")
        elif key in ("swa", "bat"):
            d["kswa"], d["vswa"] = parse_pair(val)
        elif key == "tail":
            d["tail"] = int(val)
        else:
            raise SystemExit(f"kv spec key {key!r}")
    return d

def bytes_per_token(spec):
    """paged full-slot KV bytes per token (SWA rings are fixed-size capacity, not per-token)."""
    d = parse_spec(spec)
    return sum(side_bytes(k) + side_bytes(v) for k, v in zip(d["kfull"], d["vfull"]))

def ring_bytes(spec, cap=1056):
    """SWA ring bytes (40 slots x K+V plane of `cap` cells); constant w.r.t. context."""
    d = parse_spec(spec)
    return 40 * cap * 8 * (sum(FMT[d["kswa"]][1:]) + sum(FMT[d["vswa"]][1:]))

def page_bytes(spec):
    """one pool page (256 tokens, all 8 slot pairs, 16 B-aligned per slot) in bytes."""
    d = parse_spec(spec)
    acc = 0
    for k, v in zip(d["kfull"], d["vfull"]):
        acc += 256 * 8 * sum(FMT[k][1:]) + 256 * 8 * sum(FMT[v][1:])
        acc = (acc + 15) // 16 * 16
    return acc

# ---------------- scoring ----------------
def lsm(x):
    m = x.max(axis=1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=1, keepdims=True))

def score(ref_path, cand_path, tokens_path, block=64):
    npos = Path(ref_path).stat().st_size // (V * 4)
    ncand = Path(cand_path).stat().st_size // (V * 4)
    n = min(npos, ncand)
    ref = np.memmap(ref_path, dtype=np.float32, mode="r").reshape(-1, V)
    cand = np.memmap(cand_path, dtype=np.float32, mode="r").reshape(-1, V)
    toks = np.fromfile(tokens_path, dtype=np.uint32) if tokens_path else None
    kls, tops, nr, nc, bad = [], [], [], [], 0
    for i in range(0, n, block):
        r = ref[i:i + block].astype(np.float64)
        c = cand[i:i + block].astype(np.float64)
        bad += int((~np.isfinite(c)).any(axis=1).sum())
        lr = lsm(r); lc = lsm(np.where(np.isfinite(c), c, -1e30))
        kls.append(np.maximum((np.exp(lr) * (lr - lc)).sum(axis=1), 0.0))
        ra, ca = r.argmax(1), np.nan_to_num(c, nan=-1e30).argmax(1)
        tops.append(ra == ca)
        if toks is not None:
            for j in range(r.shape[0]):
                p = i + j
                if p + 1 < min(n, toks.size):
                    nr.append(-lr[j, toks[p + 1]]); nc.append(-lc[j, toks[p + 1]])
    kl = np.concatenate(kls); top = np.concatenate(tops)
    out = dict(positions=int(n), nonfinite=int(bad),
               kl=float(kl.mean()), kl_med=float(np.median(kl)),
               kl_p90=float(np.quantile(kl, 0.90)), kl_p99=float(np.quantile(kl, 0.99)),
               kl_max=float(kl.max()), top1=float(top.mean()))
    if nr:
        out["nll_ref"] = float(np.mean(nr)); out["nll_cand"] = float(np.mean(nc))
        out["nll_delta"] = out["nll_cand"] - out["nll_ref"]
        out["ppl_ref"] = float(np.exp(out["nll_ref"])); out["ppl_cand"] = float(np.exp(out["nll_cand"]))
    return out

# ---------------- run ----------------
def env_for(kv, rot, tail, gauge=None):
    e = dict(os.environ)
    for k in ("CHERRY_KV", "CHERRY_KV_TAIL", "CHERRY_KV_ROT", "AUX_KV", "AUX_KV_ROT", "AUX_KV_TAIL", "CHERRY_KV_GAUGE"):
        e.pop(k, None)
    if gauge is not None:
        e["CHERRY_KV_GAUGE"] = str(gauge)
    e["CHERRY_KV"] = kv
    e["CHERRY_KV_TAIL"] = str(tail)
    if rot is None:  # engine auto mask per slot format pair (no global override)
        e.pop("CHERRY_KV_ROT", None)
    else:
        e["CHERRY_KV_ROT"] = str(rot)
    e["CHERRY_TUNE_DIR"] = TUNE_DIR
    e["CHERRY_RESERVE_MIB"] = "768"
    return e

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "bytes"])
    ap.add_argument("--name"); ap.add_argument("--kv"); ap.add_argument("--rot", type=int, default=None)
    ap.add_argument("--tail", type=int, default=0)
    ap.add_argument("--gauge", type=int, default=None, help="CHERRY_KV_GAUGE (KVarN seal gauge renorm)")
    ap.add_argument("--tokens"); ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--ref"); ap.add_argument("--no-score", action="store_true")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--record", default=str(Path(__file__).parent / "autoquant_results.json"))
    ap.add_argument("--bin", default=BIN)
    a = ap.parse_args()

    if a.cmd == "bytes":
        print(json.dumps(dict(bytes_per_token=bytes_per_token(a.kv), page_bytes=page_bytes(a.kv),
                              swa_ring_bytes=ring_bytes(a.kv))))
        return

    out = f"{G2}/aq.{a.name}.f32"
    kv = a.kv if a.tail == 0 or "tail=" in a.kv else f"{a.kv};tail={a.tail}" if a.kv != "bf16" else a.kv
    rot = None if a.rot is None else (None if a.rot == -1 else a.rot)
    t0 = time.time()
    exp_size = int(Path(a.tokens).stat().st_size // 4) * V * 4
    for attempt in range(3):
        r = subprocess.run([a.bin, "forward", a.tokens, out, "--chunk", str(a.chunk)],
                           env=env_for(kv, rot, a.tail, a.gauge), capture_output=True, text=True)
        if r.returncode != 0:
            sys.stderr.write(r.stderr)
            if attempt == 2:
                raise SystemExit(f"forward failed rc={r.returncode}")
            time.sleep(5)  # transient GPU memory release lag (seen when engines run back to back)
            continue
        break
    # the dump must be fully visible before scoring (observed truncated-while-scoring races on g2)
    for _ in range(20):
        sz = Path(out).stat().st_size
        if sz == exp_size:
            break
        time.sleep(1)
    else:
        raise SystemExit(f"dump {out} size {sz} != expected {exp_size}")
    pages = ""
    for line in r.stderr.splitlines():
        if " KV pages (" in line and ": " in line:
            pages = line.split(": ", 1)[1].strip()
            break
    rec = dict(name=a.name, kv=kv, rot=("auto" if rot is None else rot), tail=a.tail,
               gauge=a.gauge, chunk=a.chunk,
               tokens=os.path.basename(a.tokens),
               ntok=int(Path(a.tokens).stat().st_size // 4),
               fwd_s=round(time.time() - t0, 1), pool=pages,
               bpt=bytes_per_token(kv), page_bytes=page_bytes(kv))
    if not a.no_score:
        if not a.ref:
            raise SystemExit("--ref required unless --no-score")
        rec.update(score(a.ref, out, a.tokens))
    if not a.keep:
        os.remove(out)
    else:
        rec["kept"] = out
    with open(a.record, "a") as f:
        f.write(json.dumps(rec) + "\n")
    slim = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in rec.items()}
    print(json.dumps(slim))

if __name__ == "__main__":
    main()
