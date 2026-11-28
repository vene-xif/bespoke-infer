#!/usr/bin/env python3
"""L-008/L-020b per-slot KV AutoQuant search driver (engine LOG L-008/L-020a2).

Runs cherry-inkling2-vulkan `forward` with an explicit KV spec (CHERRY_KV /
CHERRY_KV_TAIL / CHERRY_KV_ROT / CHERRY_KV_SEAL_LAG pinned per call), scores the
candidate logits against a kept bf16-KV reference dump (paired per-position KL,
dNLL, top-1 agreement, ppl), deletes the candidate .f32 dump after scoring and
appends one JSON record per run. `bench` runs `bench-depth` with the same pinned
env and records median ms/step at 32k/131k plus the boot page count.

Env for every run:
  CHERRY_KV, CHERRY_KV_TAIL, CHERRY_KV_ROT, CHERRY_KV_SEAL_LAG (only when set),
  CHERRY_RESERVE_MIB=768, CHERRY_TUNE_DIR=~/.cache/cherry-inkling2;
  AUX_KV/AUX_KV_ROT/AUX_KV_TAIL/CHERRY_KV_GAUGE cleared unless requested.

usage:
  kv_autoquant.py run --name TAG --kv SPEC [--rot N] [--tail N] [--stride N]
                      [--seal-lag N] --tokens FILE [--chunk 512] [--ref REF.f32]
                      [--no-score] [--keep] [--record FILE] [--tmp-dir DIR] [--bin PATH]

  kv_autoquant.py bench --name TAG --kv SPEC [--seal-lag N] [--depths 32768,131072]
                        [--steps 12] [--seqs 1] [--record FILE] [--bin PATH]

  kv_autoquant.py bytes SPEC -> bytes/token, page bytes, ring/tail bytes, usable pages

records: one JSON object per line in --record (default tools/autoquant_results.json).
Temporary logits dumps go to /mnt/dura/tmp-aq by default (--tmp-dir overrides);
never /tmp or /mnt/off by default.
"""
import argparse, json, os, re, subprocess, sys, time
from pathlib import Path

import numpy as np

BIN = "/mnt/off/bespoke/target/bespoke-inkling/release/cherry-inkling2-vulkan"
TMP_DIR = "/mnt/dura/tmp-aq"
V = 200_058  # vocab_used
TUNE_DIR = os.path.expanduser("~/.cache/cherry-inkling2")

# VRAM model (engine/src/engine.rs::Card::new, L-020a2 paired sweep, no drafter,
# CHERRY_RESERVE_MIB=768 at calibration time): total 16368 MiB, reserve kept off-engine, ~11500 MiB
# of weights + non-KV scratch/bar. Calibrated to within 1 % of all seven measured
# L-020a2 page counts (balanced 1310, q6_0 1147, q8_0 892, kvarn4 1748, kvarn5
# 1430, kvarn6 1210, kvarn8 925). New runs default to 1024 MiB (L-020a3); pass
# an explicit reserve_mib to usable_pages to model that, or --reserve-mib on the CLI.
VRAM_TOTAL_MIB = 16_368
RESERVE_MIB = 768
ENGINE_FIXED_MIB = 11_500
RING_CAP = 1056  # engine/src/engine.rs: RING (40 SWA slots per sequence)

# Format table (engine/src/engine.rs fmt_db/fmt_sb/fmt_name and KVarN
# pool_plane_bytes): id -> (name, data bytes / 128-value cell, scale bytes/cell).
# A KVarN plane is 16*(2048*bits + 1024) bytes per 256-token page, i.e. 8 heads
# * (data + scale) * 256; ids 12..18 are kvarn2..8, pool-only (full slots).
FMT = {
    "bf16":   (0, 256, 0),
    "q8_0":   (1, 128, 8),
    "q6_0":   (2, 96, 8),
    "q5_0":   (3, 80, 8),
    "q4_0":   (4, 64, 8),
    "q4_1":   (5, 64, 16),
    "iq4_nl": (6, 64, 8),
    "kvarn2": (12, 32, 8),
    "kvarn3": (13, 48, 8),
    "kvarn4": (14, 64, 8),
    "kvarn5": (15, 80, 8),
    "kvarn6": (16, 96, 8),
    "kvarn7": (17, 112, 8),
    "kvarn8": (18, 128, 8),
}
FMT_ID = {v[0]: (k, v[1], v[2]) for k, v in FMT.items()}
KVARN_ID_MIN = 12


def cell_bytes(fmt):
    """Bytes per (head, token) cell: block planes pad the scale region, KVarN don't."""
    fid, db, sb = FMT[fmt]
    return db + (sb if fid >= KVARN_ID_MIN else 2 * sb)


def side_bytes(fmt):
    """Per token per full slot side: 8 kv heads * cell bytes."""
    return 8 * cell_bytes(fmt)


def page_bytes(spec):
    """One pool page (256 tokens, all 8 slot pairs, 16 B-aligned per slot)."""
    d = parse_spec(spec)
    acc = 0
    for k, v in zip(d["kfull"], d["vfull"]):
        acc += 256 * 8 * (cell_bytes(k) + cell_bytes(v))
        acc = (acc + 15) // 16 * 16
    return acc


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
            raise SystemExit(f"kv spec: unknown format {x!r} (want bf16/q*/iq4_nl/kvarn2..8)")
    return a, b


def parse_spec(spec):
    """-> dict(kfull[8], vfull[8], kswa, vswa, tail).

    KVarN ids >= 12 are pool-only: the engine rejects them in ring/batch slots,
    so `swa=kvarn*` is rejected here with an explicit message. A KVarN full slot
    defaults to tail=1040, exactly like engine KvCfg::from_env.
    """
    s = spec.strip().lower()
    if s in SHORTS:
        k, v = SHORTS[s]
        d = dict(kfull=[k] * 8, vfull=[v] * 8, kswa=k, vswa=v, tail=0)
    elif "=" not in s:
        k, v = parse_pair(s)
        d = dict(kfull=[k] * 8, vfull=[v] * 8, kswa=k, vswa=v, tail=0)
    else:
        d = dict(kfull=["q6_0"] * 8, vfull=["q6_0"] * 8, kswa="q6_0", vswa="q6_0", tail=0)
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
    for fmt in (d["kswa"], d["vswa"]):
        if FMT[fmt][0] >= KVARN_ID_MIN:
            raise SystemExit(
                f"kv spec: KVarN format {fmt!r} is pool-only; swa= must use a block format")
    for k, v in zip(d["kfull"], d["vfull"]):
        if (FMT[k][0] >= KVARN_ID_MIN) != (FMT[v][0] >= KVARN_ID_MIN):
            raise SystemExit(f"kv spec: KVarN needs both K and V in a full slot (got {k}:{v})")
    if d["tail"] == 0 and any(FMT[f][0] >= KVARN_ID_MIN for f in d["kfull"] + d["vfull"]):
        d["tail"] = 1040
    return d


def bytes_per_token(spec):
    """Paged full-slot KV bytes per token (SWA rings are fixed-size capacity)."""
    d = parse_spec(spec)
    return sum(side_bytes(k) + side_bytes(v) for k, v in zip(d["kfull"], d["vfull"]))


def ring_bytes(spec, cap=RING_CAP):
    """SWA ring VRAM for one sequence (KvCfg::pair_bytes: cells + padded scale)."""
    d = parse_spec(spec)
    per_head = lambda f: FMT[f][1] + 2 * FMT[f][2]  # fmt_cell(f) + fmt_sb(f)
    return 40 * cap * 8 * (per_head(d["kswa"]) + per_head(d["vswa"]))




def tail_cap(tail):
    """KvCfg::tail_cap: (tail + 144) rounded up to a multiple of 128."""
    if not tail:
        return 0
    return (int(tail) + 144 + 127) // 128 * 128


def kvarn_tail_bytes(spec, seqs=1):
    """Exact engine tail-ring allocation: seqs * ntslots * 2 * tail_cap * 2048 B.

    With no KVarN slot the engine still allocates a 16 B dummy. Mixed recipes
    count only full slots where K or V is KVarN (KvCfg::ntslots/tslot).
    """
    d = parse_spec(spec)
    nslots = sum(1 for k, v in zip(d["kfull"], d["vfull"])
                 if FMT[k][0] >= KVARN_ID_MIN or FMT[v][0] >= KVARN_ID_MIN)
    if nslots == 0:
        return 16
    return max(16, seqs * nslots * 2 * tail_cap(d["tail"]) * 2048)


def usable_pages(spec, kv_budget_mib=VRAM_TOTAL_MIB, seqs=1, reserve_mib=RESERVE_MIB):
    """Estimated pool pages available to full-attention pages.

    `kv_budget_mib` is the GPU's total VRAM (the engine's `total`). Reserve,
    fixed engine allocations, SWA rings and KVarN tail VRAM are subtracted
    before dividing by one page. Calibrated against L-020a2 (no drafter).
    """
    avail_mib = kv_budget_mib - reserve_mib - ENGINE_FIXED_MIB
    avail_mib -= ring_bytes(spec) * seqs / 2**20
    avail_mib -= kvarn_tail_bytes(spec, seqs=seqs) / 2**20
    return max(0, int(avail_mib * 2**20) // page_bytes(spec))


def expected_positions(ntok, stride=1):
    """main.rs `if pi % stride != 0 { continue }`: dumps 0, stride, 2*stride, ..."""
    stride = max(1, int(stride))
    return (int(ntok) + stride - 1) // stride


def tail_objective(rec, lam=0.15):
    """Tail-aware score: kl + lam * kl_p99 (falls back to kl in older records)."""
    kl = float(rec["kl"])
    return kl + lam * float(rec.get("kl_p99", kl))


def passes_guardrails(rec, min_top1=0.98, max_kl=0.5):
    """Correctness gate: finite logits, top-1 agreement and worst-case KL."""
    return (int(rec.get("nonfinite", 0) or 0) == 0
            and float(rec.get("top1", 1.0)) >= min_top1
            and float(rec.get("kl_max", rec.get("kl", 0.0))) <= max_kl)


def parse_bench_depth_output(stdout, stderr):
    """Pure parser for `cherry-inkling2-vulkan bench-depth` stdout/stderr."""
    txt = (stdout or "") + "\n" + (stderr or "")
    depths = {}
    for m in re.finditer(
            r"depth\s+(\d+):\s*\d+\s+seq:\s*([0-9]+(?:\.[0-9]+)?)\s+ms per step", txt):
        depths[int(m.group(1))] = float(m.group(2))
    pm = re.search(r"(\d+)\s+KV pages", txt)
    return dict(depths=depths, ms_32k=depths.get(32768), ms_131k=depths.get(131072),
                kv_pages=int(pm.group(1)) if pm else None)


# ---------------- scoring ----------------
def lsm(x):
    m = x.max(axis=1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=1, keepdims=True))


def score(ref_path, cand_path, tokens_path, stride=1, block=64):
    """Paired KL / top-1 / NLL against a bf16 reference dump.

    Position p in a strided dump is token position p * stride; the next-token
    lookup therefore uses token index p * stride + 1.
    """
    stride = max(1, int(stride))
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
                tok_idx = p * stride + 1
                if tok_idx < toks.size:
                    nr.append(-lr[j, toks[tok_idx]]); nc.append(-lc[j, toks[tok_idx]])
    kl = np.concatenate(kls); top = np.concatenate(tops)
    out = dict(positions=int(n), nonfinite=int(bad), stride=stride,
               kl=float(kl.mean()), kl_med=float(np.median(kl)),
               kl_p90=float(np.quantile(kl, 0.90)), kl_p99=float(np.quantile(kl, 0.99)),
               kl_max=float(kl.max()), top1=float(top.mean()))
    if nr:
        out["nll_ref"] = float(np.mean(nr)); out["nll_cand"] = float(np.mean(nc))
        out["nll_delta"] = out["nll_cand"] - out["nll_ref"]
        out["ppl_ref"] = float(np.exp(out["nll_ref"])); out["ppl_cand"] = float(np.exp(out["nll_cand"]))
    return out


# ---------------- run / bench ----------------
def env_for(kv, rot, tail, gauge=None, seal_lag=None, reserve_mib=RESERVE_MIB):
    """Pinned CHERRY_KV env; CHERRY_KV_SEAL_LAG is set only when explicitly asked."""
    e = dict(os.environ)
    for k in ("CHERRY_KV", "CHERRY_KV_TAIL", "CHERRY_KV_ROT", "AUX_KV", "AUX_KV_ROT",
              "AUX_KV_TAIL", "CHERRY_KV_GAUGE", "CHERRY_KV_SEAL_LAG"):
        e.pop(k, None)
    if gauge is not None:
        e["CHERRY_KV_GAUGE"] = str(gauge)
    e["CHERRY_KV"] = kv
    e["CHERRY_KV_TAIL"] = str(tail)
    if rot is None:  # engine auto mask per slot format pair (no global override)
        e.pop("CHERRY_KV_ROT", None)
    else:
        e["CHERRY_KV_ROT"] = str(rot)
    if seal_lag is not None:
        e["CHERRY_KV_SEAL_LAG"] = str(seal_lag)
    e["CHERRY_TUNE_DIR"] = TUNE_DIR
    e["CHERRY_RESERVE_MIB"] = str(reserve_mib)
    return e


def kv_with_tail(kv, tail):
    """Append `;tail=N` unless the spec already pins tail or is plain bf16."""
    return kv if tail == 0 or "tail=" in kv or kv == "bf16" else f"{kv};tail={tail}"


def _append_record(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "bytes", "bench"])
    ap.add_argument("spec", nargs="?", help="KV spec for the bytes subcommand")
    ap.add_argument("--name"); ap.add_argument("--kv"); ap.add_argument("--rot", type=int, default=None)
    ap.add_argument("--tail", type=int, default=0)
    ap.add_argument("--gauge", type=int, default=None, help="CHERRY_KV_GAUGE (KVarN seal gauge renorm)")
    ap.add_argument("--seal-lag", type=int, default=None, help="CHERRY_KV_SEAL_LAG (unset when omitted)")
    ap.add_argument("--tokens"); ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--reserve-mib", type=int, default=1024, help="CHERRY_RESERVE_MIB (default 1024 for L-020b)")
    ap.add_argument("--ref"); ap.add_argument("--no-score", action="store_true")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--stride", type=int, default=1, help="keep every Nth logit position")
    ap.add_argument("--tmp-dir", default=TMP_DIR, help="dump directory (default /mnt/dura/tmp-aq)")
    ap.add_argument("--record", default=str(Path(__file__).parent / "autoquant_results.json"))
    ap.add_argument("--bin", default=BIN)
    ap.add_argument("--depths", default="32768,131072")
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--seqs", type=int, default=1)
    a = ap.parse_args()

    if a.cmd == "bytes":
        spec = a.spec or a.kv
        if not spec:
            raise SystemExit("bytes needs a KV spec (positional or --kv)")
        print(json.dumps(dict(bytes_per_token=bytes_per_token(spec), page_bytes=page_bytes(spec),
                              swa_ring_bytes=ring_bytes(spec), kvarn_tail_bytes=kvarn_tail_bytes(spec),
                              usable_pages=usable_pages(spec, reserve_mib=a.reserve_mib))))
        return

    if not a.name or not a.kv:
        raise SystemExit("--name and --kv are required for run/bench")
    kv = kv_with_tail(a.kv, a.tail)
    rot = None if a.rot is None or a.rot == -1 else a.rot
    env = env_for(kv, rot, a.tail, a.gauge, a.seal_lag, a.reserve_mib)

    if a.cmd == "bench":
        cmd = [a.bin, "bench-depth", "--depths", a.depths,
               "--steps", str(a.steps), "--seqs", str(a.seqs)]
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if r.returncode != 0:
            sys.stderr.write(r.stderr)
            raise SystemExit(f"bench-depth failed rc={r.returncode}")
        bd = parse_bench_depth_output(r.stdout, r.stderr)
        rec = dict(name=a.name, kind="bench", kv=kv, rot=("auto" if rot is None else rot),
                   tail=a.tail, gauge=a.gauge, seal_lag=a.seal_lag, depths=a.depths,
                   seqs=a.seqs, steps=a.steps, ms_32k=bd["ms_32k"], ms_131k=bd["ms_131k"],
                   kv_pages=bd["kv_pages"], usable_pages=usable_pages(kv, seqs=a.seqs, reserve_mib=a.reserve_mib))
        _append_record(a.record, rec)
        print(json.dumps(rec))
        return

    if not a.tokens:
        raise SystemExit("--tokens is required for run")
    tmp = Path(a.tmp_dir)
    tmp.mkdir(parents=True, exist_ok=True)
    out = str(tmp / f"aq.{a.name}.f32")
    stride = max(1, a.stride)
    t0 = time.time()
    ntok = int(Path(a.tokens).stat().st_size // 4)
    n_out = expected_positions(ntok, stride)
    exp_size = n_out * V * 4
    cmd = [a.bin, "forward", a.tokens, out, "--chunk", str(a.chunk)]
    if stride > 1:
        cmd += ["--stride", str(stride)]
    for attempt in range(3):
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if r.returncode != 0:
            sys.stderr.write(r.stderr)
            if attempt == 2:
                raise SystemExit(f"forward failed rc={r.returncode}")
            time.sleep(5)  # transient GPU memory release lag between engines
            continue
        break
    # the dump must be fully visible before scoring (truncated-while-scoring races)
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
               gauge=a.gauge, seal_lag=a.seal_lag, chunk=a.chunk, stride=stride,
               tokens=os.path.basename(a.tokens), ntok=ntok, positions=n_out,
               fwd_s=round(time.time() - t0, 1), pool=pages,
               bpt=bytes_per_token(kv), page_bytes=page_bytes(kv),
               usable_pages=usable_pages(kv, reserve_mib=a.reserve_mib))
    if not a.no_score:
        if not a.ref:
            raise SystemExit("--ref required unless --no-score")
        rec.update(score(a.ref, out, a.tokens, stride=stride))
    if not a.keep:
        os.remove(out)
    else:
        rec["kept"] = out
    _append_record(a.record, rec)
    slim = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in rec.items()}
    print(json.dumps(slim))


if __name__ == "__main__":
    main()
