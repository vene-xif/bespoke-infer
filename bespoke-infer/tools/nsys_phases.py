#!/usr/bin/env python3
"""nsys_phases.py REPORT.nsys-rep|.sqlite [--top N] [--buckets] — one capture's GPU time, WORKPLAN N.2.

Prints: capture wall time; GPU busy (union of kernels, graph launches, copies) and idle; copies by direction (count,
bytes, ms, GB/s); graph launches (count, mean / median ms); top kernels by total time (node-traced captures: kernels
inside graphs); and, with --buckets, kernel time per phase bucket (BUCKETS: regexes over both engines' kernel names,
first match wins; unmatched kernels go to "other" and are listed so the map can be extended)."""
import os, re, sqlite3, statistics, subprocess, sys

BUCKETS = [
    # Bespoke (flashnext.cu / prefill.cu) and Strata (src/kernels/cuda) kernel names → phase. Our batch_gemv9/10/11
    # launches mix dense and expert linears (one descriptor batch), so they get their own bucket; the phase split comes
    # from BESPOKE_PROF=ev (ours) and STRATA_VERIFY_PROFILE (Strata).
    ("expert staging (SM copy)", r"moe_stage"),
    ("EXL3 gemv dense+experts", r"batch_gemv(9|10|11)\b|batch_gemv"),
    ("experts", r"moe_|expert|batch_gemv11.*|gemm2_grouped|grouped|gu_kernel|gu_pair|down_kernel|down_pair|down_silu|"
                r"swiglu_entries|combine|cpu_order|hit_select|ident_hits|add_hits|copy_rows_from_mapped|fetch_blobs|"
                r"native_mmvq_multi|native_mmvq_wave|native_iq4_xs|native_q2_0|b6_mmvq|dequant_gu|nib_"),
    ("attention", r"qsa|attn|attend|kv_|norm_rope|rope|indexer|scores|topk(?!_merge)|select_kernel|flash"),
    ("gdn", r"gdn|conv|ssm|rec_|delta"),
    ("hyper-conn", r"hc_|gr_|_gr|tap_gr|hyper|fused_gr|rms_rep|add_streams|broadcast_streams|bcast"),
    ("dense gemv/gemm", r"gemv|gemm|mmvq|mmvf|dense|s2_|s_gemv|matvec|exl3"),
    ("router", r"route|router|plan|resident"),
    ("head/sample", r"sampler|argmax|logits|row_top_prob|lm_head|head"),
    ("mtp", r"mtp"),
    ("quant/convert", r"quant|q8_1|q8_0|to_f16|to_bf16|dequant|hadamard|fwht|rot"),
    ("sync/doorbell", r"doorbell|wait_|wait|handoff|flag|stamp|noop|ring_kernel|publish"),
    ("norm/elementwise", r"norm|silu|swiglu|add|scale|copy|gather|scatter|embed|sigmoid|softplus|gate|mean|pack"),
]


def sqlite_of(p):
    if p.endswith(".sqlite"):
        return p
    q = p[:-len(".nsys-rep")] + ".sqlite"
    if not os.path.exists(q):
        subprocess.run(["nsys", "export", "--type", "sqlite", "--force-overwrite", "true", "-o", q, p], check=True,
                       stdout=subprocess.DEVNULL)
    return q


def has(db, t):
    return db.execute("select count(*) from sqlite_master where name=?", (t,)).fetchone()[0] > 0


def union(iv):
    iv.sort(); tot = 0; cs = ce = None
    for s, e in iv:
        if cs is None or s > ce:
            if cs is not None:
                tot += ce - cs
            cs, ce = s, e
        else:
            ce = max(ce, e)
    return tot + ((ce - cs) if cs is not None else 0)


def main():
    a = sys.argv[1:]
    top = int(a[a.index("--top") + 1]) if "--top" in a else 25
    db = sqlite3.connect(sqlite_of(a[0]))
    names = dict(db.execute("select id, value from StringIds"))
    iv, kern = [], []
    if has(db, "CUPTI_ACTIVITY_KIND_KERNEL"):
        for s, e, n in db.execute("select start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL"):
            iv.append((s, e)); kern.append((names.get(n, str(n)), e - s))
    graphs = []
    if has(db, "CUPTI_ACTIVITY_KIND_GRAPH_TRACE"):
        for s, e in db.execute("select start, end from CUPTI_ACTIVITY_KIND_GRAPH_TRACE"):
            iv.append((s, e)); graphs.append(e - s)
    cps = {}
    if has(db, "CUPTI_ACTIVITY_KIND_MEMCPY"):
        kinds = {1: "HtoD", 2: "DtoH", 8: "DtoD", 10: "PtoP"}
        for s, e, k, b in db.execute("select start, end, copyKind, bytes from CUPTI_ACTIVITY_KIND_MEMCPY"):
            iv.append((s, e)); c = cps.setdefault(kinds.get(k, str(k)), [0, 0, 0]); c[0] += 1; c[1] += b; c[2] += e - s
    if not iv:
        print("no GPU activity"); return
    t0 = min(s for s, _ in iv); t1 = max(e for _, e in iv)
    wall = (t1 - t0) / 1e6; busy = union([x for x in iv]) / 1e6
    print(f"span {wall:.1f} ms, GPU busy {busy:.1f} ms ({100 * busy / wall:.0f} %), idle {wall - busy:.1f} ms")
    for k, (n, b, t) in sorted(cps.items()):
        print(f"  copies {k}: {n} × , {b / 1e6:.1f} MB, {t / 1e6:.1f} ms, {b / max(t, 1):.2f} GB/s")
    if graphs:
        print(f"  graph launches: {len(graphs)}, mean {statistics.mean(graphs) / 1e6:.3f} ms, median {statistics.median(graphs) / 1e6:.3f} ms,"
              f" total {sum(graphs) / 1e6:.1f} ms")
    if kern:
        tot = {}
        for n, d in kern:
            c = tot.setdefault(n, [0, 0]); c[0] += 1; c[1] += d
        ksum = sum(d for _, d in kern)
        print(f"  kernels: {len(kern)} launches, {ksum / 1e6:.1f} ms total")
        for n, (c, d) in sorted(tot.items(), key=lambda x: -x[1][1])[:top]:
            print(f"    {d / 1e6:9.2f} ms {100 * d / ksum:5.1f} % {c:7d} × {n[:90]}")
        if "--buckets" in a:
            bk, unk = {}, {}
            for n, (c, d) in tot.items():
                b = next((b for b, r in BUCKETS if re.search(r, n, re.I)), "other")
                bk[b] = bk.get(b, 0) + d
                if b == "other":
                    unk[n] = d
            print("  buckets:")
            for b, d in sorted(bk.items(), key=lambda x: -x[1]):
                print(f"    {b:18s} {d / 1e6:9.2f} ms {100 * d / ksum:5.1f} %")
            if unk:
                print("  unmatched: " + ", ".join(f"{n[:40]} {d / 1e6:.1f}" for n, d in sorted(unk.items(), key=lambda x: -x[1])[:15]))


if __name__ == "__main__":
    main()
