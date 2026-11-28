#!/usr/bin/env python3
"""L-020b resumable AutoQuant sweep orchestrator.

Wraps kv_autoquant.py (device runs) and kv_knapsack.py (offline solver) in four
phases: uniform -> sens -> solve -> finalists. Every device command is recorded
in one JSONL file; a restart skips any (name, tokens) pair already present
there. No GPU work happens with --dry-run.

  l020b_sweep.py [--phase uniform|sens|solve|finalists|all] [--dry-run]
                 [--record FILE] [--tokens-short FILE] [--tokens-deep FILE]
                 [--ref-short FILE] [--ref-deep FILE] [--seal-lag N]
                 [--chunk N] [--chunk-deep N] [--stride-deep N] [--reserve-mib MIB]

The short token set is the calibration domain; the deep set is a held-out
check at --stride-deep (8 by default). With --chunk-deep 512, each deep run emits
64 logits/chunk (NOUT), ~4x faster than chunk 64; refs must match stride/chunk.
Engine runs reserve 1024 MiB by default and KVarN seal lag defaults to 256
(pass --seal-lag 0 to restore the L-020a3 behavior).

Records written by this driver are plain kv_autoquant.py records plus two
internal kinds: {"kind": "shortlist", ...} (solve -> finalists handoff) and
copies with {"alias_of": ...} for sensitivity axes whose KV spec is identical
(KVarN pool slots commit K and V as a pair; bf16 SWA is the zero-KL baseline).
Both kinds are ignored by kv_knapsack.py's KL/speed readers.
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
AQ = HERE / "kv_autoquant.py"
KS = HERE / "kv_knapsack.py"

BIN = "/mnt/off/bespoke/target/bespoke-inkling/release/cherry-inkling2-vulkan"
TMP_DIR = "/mnt/dura/tmp-aq"
RECORD = HERE / "autoquant_results.json"
TOK_SHORT = "/mnt/dura/models/inkling2/ref/short.tokens"
TOK_DEEP = "/mnt/dura/models/inkling2/ref/deep32768.tokens"
REF_SHORT = "/mnt/dura/models/inkling2/ref/short.ref.f32"
REF_DEEP = "/mnt/off/bespoke/g2/aq.ref.deep32768.ch64.f32"

# Quality-first ladder used by the L-020b solver (kv_knapsack.CANDIDATE_FMTS
# minus the dominated q4_1 / iq4_nl rungs). bf16 is added as the zero-KL anchor.
FORMATS = ["kvarn8", "q8_0", "kvarn6", "q6_0", "kvarn5", "q5_0", "kvarn4", "q4_0"]
ANCHOR = "bf16"
# SWA ring candidates (kv_knapsack.SWA_FMTS): bf16 is the zero-KL baseline.
SWA_FORMATS = ["bf16", "q8_0"]
# engine/src/engine.rs: NOUT caps a batch's output rows at 64.
NOUT = 64
# Winning rotations from the L-008 sweep / L-020a KVarN auto-mask: -1 = let the
# engine pick the per-slot mask (never a global CHERRY_KV_ROT override on axes).
ROT = {"bf16": 0, "q8_0": 0, "kvarn8": -1, "kvarn6": -1,
       "kvarn5": -1, "kvarn4": -1, "q6_0": 1, "q5_0": 1, "q4_0": 1}


def rot_of(fmt):
    return ROT.get(fmt, -1)


def rot_tag(fmt):
    r = rot_of(fmt)
    return "r0" if r in (0, -1) else f"r{r}"


def uniform_name(fmt, swa):
    return f"u.{fmt}.{rot_tag(fmt)}" if swa == "q8_0" else f"u.{fmt}.swabf16"


def uniform_spec(fmt, swa):
    return f"full={fmt}:{fmt};swa={swa}:{swa}"


def axis_pairs(slot, side, fmt):
    """One-slot-side spec. KVarN is pool-only and commits both sides, so its
    K and V axes are the same spec (one run, one aliased record)."""
    pairs = ["bf16:bf16"] * 8
    if fmt.startswith("kvarn"):
        pairs[slot] = f"{fmt}:{fmt}"
    elif side == "k":
        pairs[slot] = f"{fmt}:bf16"
    else:
        pairs[slot] = f"bf16:{fmt}"
    return "full=" + ",".join(pairs) + ";swa=bf16:bf16"


def swa_spec(fmt, side):
    return ("full=bf16:bf16;swa=" +
            (f"{fmt}:bf16" if side == "k" else f"bf16:{fmt}"))


# ---------------- records / resumability ----------------
def read_records(path):
    p = Path(path)
    if not p.exists():
        return []
    out = []
    with p.open() as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"WARN: {path}:{ln}: ignoring malformed record ({e})", file=sys.stderr)
    return out


def token_key(rec):
    if rec.get("kind") == "bench" or rec.get("tokens") == "bench":
        return "bench"
    return Path(rec["tokens"]).name if rec.get("tokens") else ""


def complete_keys(records):
    """(name, tokens) pairs with a usable result; partial records do not block."""
    keys = set()
    for r in records:
        name, tok = r.get("name", ""), token_key(r)
        if not name or not tok:
            continue
        if tok == "bench":
            # a 32k-only bench (recipe cannot host 131k in VRAM) counts as done
            if r.get("ms_131k") is None and not (r.get("depths") == "32768"
                                                 and r.get("ms_32k") is not None):
                continue
        elif "kl" not in r:
            continue
        keys.add((name, tok))
    return keys


def append_record(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


# ---------------- command construction ----------------
def bench_depths(a, kv):
    """A recipe whose VRAM pool cannot even host depth 131072 (needs 513 pages)
    is benched at 32k only; kv_knapsack falls back to speed_estimate() for its
    131k Pareto coordinate."""
    sys.path.insert(0, str(HERE))
    import kv_knapsack as ks
    return "32768" if ks.usable_pages(kv, reserve_mib=a.reserve_mib) < 513 else a.depths


def build_cmd(a, cmd, name, kv, tokens=None, ref=None, rot=None, stride=1, chunk=None,
              depths=None):
    c = [a.python, str(AQ), cmd, "--name", name, "--kv", kv,
         "--record", str(a.record), "--bin", a.bin, "--tmp-dir", a.tmp_dir,
         "--reserve-mib", str(a.reserve_mib)]
    if a.seal_lag is not None:
        c += ["--seal-lag", str(a.seal_lag)]
    if cmd == "run":
        c += ["--tokens", str(tokens), "--chunk", str(a.chunk if chunk is None else chunk),
              "--ref", str(ref), "--rot", str(-1 if rot is None else rot)]
        if stride > 1:
            c += ["--stride", str(stride)]
    else:
        c += ["--depths", depths or a.depths, "--steps", str(a.steps)]
    return c


def job(name, kv, tokens=None, ref=None, rot=-1, stride=1, bench=False, aliases=(),
        chunk=None):
    return dict(name=name, kv=kv, tokens=tokens, ref=ref, rot=rot, stride=stride,
                bench=bench, aliases=list(aliases), chunk=chunk)


def run_job(a, j, done):
    """Execute one kv_autoquant.py call unless already in the record, then
    materialize any alias records (same spec, different sensitivity label)."""
    tok = "bench" if j["bench"] else Path(j["tokens"]).name
    key = (j["name"], tok)
    if key in done:
        print(f"  skip {j['name']} ({tok})")
        return True
    c = build_cmd(a, "bench" if j["bench"] else "run", j["name"], j["kv"],
                  j["tokens"], j["ref"], j["rot"], j["stride"], j["chunk"],
                  depths=(bench_depths(a, j["kv"]) if j["bench"] else None))
    if a.dry_run:
        print("  [dry] " + shlex.join(c))
        for alias in j["aliases"]:
            print(f"  [dry] alias {alias} <- {j['name']} (identical KV spec)")
        return True
    print("  run " + shlex.join(c), flush=True)
    before = Path(a.record).stat().st_size if Path(a.record).exists() else 0
    r = subprocess.run(c)
    if r.returncode != 0:
        print(f"FAIL {j['name']}: kv_autoquant rc={r.returncode}", file=sys.stderr)
        return False
    if j["aliases"]:
        with open(a.record, "rb") as f:
            f.seek(before)
            new_lines = [json.loads(x) for x in f.read().decode().splitlines() if x.strip()]
        if not new_lines:
            print(f"WARN: no record appended for {j['name']}; aliases skipped", file=sys.stderr)
        for alias in j["aliases"]:
            rec = dict(new_lines[-1])
            rec["name"] = alias
            rec["alias_of"] = j["name"]
            append_record(a.record, rec)
            done.add((alias, tok))
    done.add(key)
    return True


def run_jobs(a, jobs, done, label):
    print(f"\n=== {label}: {len(jobs)} device jobs ===")
    ok = True
    for i, j in enumerate(jobs, 1):
        print(f"[{i}/{len(jobs)}]", end=" ", flush=True)
        ok &= run_job(a, j, done)
    return ok


# ---------------- phase generators ----------------
def uniform_jobs(a):
    jobs = []
    for fmt in [ANCHOR] + FORMATS:
        for swa in SWA_FORMATS:
            name, spec = uniform_name(fmt, swa), uniform_spec(fmt, swa)
            jobs.append(job(name, spec, a.tokens_short, a.ref_short, rot_of(fmt)))
            jobs.append(job(name, spec, bench=True))
    return jobs


def sens_jobs(a):
    jobs = []
    for fmt in FORMATS:
        for slot in range(8):
            for side in "kv":
                alias = []
                if fmt.startswith("kvarn") and side == "k":
                    # pool slot: K/V committed as a pair; V label is an alias
                    alias = [f"sens2.s{slot}v.{fmt}"]
                elif fmt.startswith("kvarn"):
                    continue
                jobs.append(job(f"sens2.s{slot}{side}.{fmt}",
                                axis_pairs(slot, side, fmt),
                                a.tokens_short, a.ref_short, -1, aliases=alias))
    for fmt in SWA_FORMATS:
        for side in "kv":
            if fmt == "bf16" and side == "v":
                continue  # bf16 is the zero-KL baseline: one run, one alias
            alias = [f"sens2.swav.bf16"] if fmt == "bf16" else []
            jobs.append(job(f"sens2.swa{side}.{fmt}", swa_spec(fmt, side),
                            a.tokens_short, a.ref_short, -1, aliases=alias))
    return jobs


# ---------------- solver / shortlist ----------------
def knapsack_cmd(a, *extra):
    return [a.python, str(KS), "--records", str(a.record),
            "--objective", "tail", "--lam", str(a.lam),
            "--budget-pages", str(a.budget_pages), *extra]


def compute_front(a):
    """Offline solve; identical inputs/options to kv_knapsack.py main()."""
    if not Path(a.record).exists():
        print(f"solve: {a.record} not present yet; skipping")
        return []
    sys.path.insert(0, str(HERE))
    import kv_knapsack as ks
    axes, uni = ks.load(str(a.record))
    al = ks.alphas(axes, uni, objective="tail", lam=a.lam)
    if not al:
        print("solve: no uniform/sensitivity records with KL yet; skipping")
        return []
    fmts = ks.present_formats(axes, "tail", a.lam)
    block_fmts = [f for f in fmts if f in ks.BLOCK_FMTS]
    speeds = ks.load_bench_speeds(str(a.record))
    block = ks.dp_candidates(axes, al, a.budget_pages, block_fmts,
                             ks.SWA_FMTS, "tail", a.lam)
    mixed = ks.dp_candidates(axes, al, a.budget_pages, fmts,
                             ks.SWA_FMTS, "tail", a.lam)
    for c in block + mixed:
        ms = speeds.get(c["kv"], speeds.get(c["name"]))
        if ms is not None:
            c["speed_131k_ms"] = float(ms)
    # block-only and KVarN-enabled DP can emit the same spec twice; do not
    # spend finalist GPU time on duplicate recipes.
    front, seen = [], set()
    for c in ks.pareto_3d(ks.pareto_2d(block + mixed)):
        if c["kv"] in seen:
            continue
        seen.add(c["kv"])
        front.append(c)
    front.sort(key=lambda c: c["objective"])
    return front


def solve_phase(a):
    print("\n=== solve: tail-aware knapsack ===")
    report = knapsack_cmd(a, "--bench-records", str(a.record))
    if a.dry_run:
        print("  [dry] " + shlex.join(report))
    else:
        print("  " + shlex.join(report), flush=True)
        subprocess.run(report, check=True)

    front = compute_front(a)
    if not front:
        return []
    print(f"\ntop {min(a.top, len(front))} candidates (min tail objective):")
    for c in front[:a.top]:
        print(f"  {c['objective']:.5f}  {c['usable_pages']:4d} pages  "
              f"{c['speed_131k_ms']:.2f} ms@131k  {c['kv']}")
    for c in front[:a.top]:
        nc = knapsack_cmd(a, "--neighbors", c["kv"], "--format", "json")
        # --neighbors/--summary only need --records; the objective flags are harmless.
        if a.dry_run:
            print("  [dry] neighbors: " + shlex.join(nc))
        else:
            out = subprocess.run(nc, check=True, capture_output=True, text=True)
            print(f"  neighbors of {c['kv'][:56]}...: {out.stdout.strip()}")
    specs = [c["kv"] for c in front[:a.top]]
    if not a.dry_run:
        append_record(a.record, dict(kind="shortlist", phase="solve",
                                     specs=specs,
                                     objectives=[c["objective"] for c in front[:a.top]]))
        print(f"solve: shortlist ({len(specs)} specs) appended to {a.record}")
    return specs


def load_shortlist(a, records):
    for r in reversed(records):
        if r.get("kind") == "shortlist" and r.get("specs"):
            return list(r["specs"])
    return []


def finalists_jobs(a, specs):
    short_dom = Path(a.tokens_short).stem
    deep_dom = Path(a.tokens_deep).stem
    jobs = []
    for i, spec in enumerate(specs):
        label = f"L020b.f{i}"
        jobs.append(job(f"{label}.{short_dom}", spec, a.tokens_short,
                        a.ref_short, -1))
        jobs.append(job(f"{label}.{deep_dom}", spec, a.tokens_deep,
                        a.ref_deep, -1, stride=a.stride_deep, chunk=a.chunk_deep))
        jobs.append(job(f"{label}.bench", spec, bench=True))
    return jobs


def guardrail_table(a, specs, records):
    sys.path.insert(0, str(HERE))
    import kv_knapsack as ks
    by_name = {r.get("name"): r for r in records}
    rows = []
    for i, spec in enumerate(specs):
        label = f"L020b.f{i}"
        s = by_name.get(f"{label}.{Path(a.tokens_short).stem}", {})
        d = by_name.get(f"{label}.{Path(a.tokens_deep).stem}", {})
        b = by_name.get(f"{label}.bench", {})
        if not s and not d:
            continue
        ok = (ks.passes_guardrails(s) if s else False) and \
             (ks.passes_guardrails(d) if d else False)
        rows.append(dict(recipe=label,
                         short=f"{ks.tail_objective(s):.4f}" if s else "-",
                         deep=f"{ks.tail_objective(d):.4f}" if d else "-",
                         top1=f"{s.get('top1', 0):.3f}/{d.get('top1', 0):.3f}",
                         klmax=f"{s.get('kl_max', 0):.4f}/{d.get('kl_max', 0):.4f}",
                         ms32k=b.get("ms_32k", "-"), ms131k=b.get("ms_131k", "-"),
                         pages=b.get("usable_pages", "-"),
                         gate="PASS" if ok else "FAIL"))
    hdr = (("recipe", "recipe"), ("short", "short"), ("deep", "deep"),
           ("top1 s/d", "top1"), ("klmax s/d", "klmax"), ("ms32k", "ms32k"),
           ("ms131k", "ms131k"), ("pages", "pages"), ("gate", "gate"))
    w = [max(len(h), *(len(str(r[k])) for r in rows)) if rows else len(h) for h, k in hdr]
    print("\n| " + " | ".join(h.ljust(x) for (h, k), x in zip(hdr, w)) + " |")
    print("| " + " | ".join("-" * x for x in w) + " |")
    for r in rows:
        print("| " + " | ".join(str(r[k]).ljust(x) for (h, k), x in zip(hdr, w)) + " |")


def finalists_phase(a, specs):
    print("\n=== finalists ===")
    if not specs:
        recs = read_records(a.record)
        specs = load_shortlist(a, recs)
    if not specs:
        if not a.dry_run:
            raise SystemExit(f"no shortlist in {a.record}; run --phase solve first")
        specs = [uniform_spec(f, "q8_0") for f in FORMATS[:a.top]]
        print("  no shortlist in record; using dry-run placeholder specs")
    jobs = finalists_jobs(a, specs)
    done = complete_keys(read_records(a.record))
    run_jobs(a, jobs, done, "finalists")
    summary = knapsack_cmd(a, "--summary")
    if a.dry_run:
        print("  [dry] " + shlex.join(summary))
    else:
        print("  " + shlex.join(summary), flush=True)
        subprocess.run(summary, check=True)
    if a.dry_run:
        print("  [dry] guardrail table (short/deep tail objective, top1, kl_max, speed)")
    else:
        guardrail_table(a, specs, read_records(a.record))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", choices=["uniform", "sens", "solve", "finalists", "all"],
                    default="all")
    ap.add_argument("--dry-run", action="store_true", help="print commands only; no GPU")
    ap.add_argument("--record", default=str(RECORD))
    ap.add_argument("--tokens-short", default=TOK_SHORT)
    ap.add_argument("--tokens-deep", default=TOK_DEEP)
    ap.add_argument("--ref-short", default=REF_SHORT)
    ap.add_argument("--ref-deep", default=REF_DEEP)
    ap.add_argument("--seal-lag", type=int, default=256,
                    help="CHERRY_KV_SEAL_LAG for KVarN runs (0 restores L-020a3)")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--bin", default=BIN)
    ap.add_argument("--tmp-dir", default=TMP_DIR)
    ap.add_argument("--chunk", type=int, default=64, help="NOUT caps full dumps at 64")
    ap.add_argument("--chunk-deep", type=int, default=512,
                    help="512 at stride-deep 8 = 64 outputs/chunk = NOUT")
    ap.add_argument("--stride-deep", type=int, default=8)
    ap.add_argument("--reserve-mib", type=int, default=1024, help="CHERRY_RESERVE_MIB")
    ap.add_argument("--depths", default="32768,131072")
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--budget-pages", type=int, default=1300)
    ap.add_argument("--lam", type=float, default=0.15)
    ap.add_argument("--top", type=int, default=4, help="finalist recipes from the frontier")
    a = ap.parse_args()

    stride_deep = max(1, a.stride_deep)
    if a.chunk > NOUT:
        raise SystemExit(f"--chunk {a.chunk} exceeds NOUT={NOUT} logit rows per batch")
    if a.chunk_deep % stride_deep or a.chunk_deep // stride_deep > NOUT:
        raise SystemExit(f"--chunk-deep {a.chunk_deep} / --stride-deep {a.stride_deep} "
                         f"must divide evenly and emit <= NOUT={NOUT} rows")
    if not a.dry_run:
        Path(a.record).parent.mkdir(parents=True, exist_ok=True)
    done = complete_keys(read_records(a.record))
    print(f"phase={a.phase} dry_run={a.dry_run} record={a.record} "
          f"already_complete={len(done)} seal_lag={a.seal_lag} chunk={a.chunk} "
          f"chunk_deep={a.chunk_deep} reserve_mib={a.reserve_mib}")

    specs = []
    if a.phase in ("uniform", "all"):
        if not run_jobs(a, uniform_jobs(a), done, "uniform"):
            raise SystemExit("uniform phase failed; rerun to resume")
    if a.phase in ("sens", "all"):
        if not run_jobs(a, sens_jobs(a), done, "sens"):
            raise SystemExit("sens phase failed; rerun to resume")
    if a.phase in ("solve", "all"):
        specs = solve_phase(a)
    if a.phase in ("finalists", "all"):
        finalists_phase(a, specs)


if __name__ == "__main__":
    main()
