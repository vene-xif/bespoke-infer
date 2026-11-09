#!/usr/bin/env python3
"""Expert-placement simulator (WORKPLAN step 1): replays a routing trace (BESPOKE_ROUTE_TRACE) through a model of the
VENE engine's expert tiers and predicts decode time per step, so tier sizes come from calculation instead of runs.

Tiers modelled:
  VRAM cache   EXL3 experts in slots; the engine's policy (decayed frequency, decay 0.98 per update since cuda LOG L-058, admits <= 64 x T
               misses per step that beat the weakest resident not used this step, history kept for evicted experts;
               a prefill pass >= 1024 tokens evicts the 448 lowest-score residents). Optional static pinned set.
  RAM EXL3     experts that can be staged over PCIe (and admitted into VRAM).
  RAM Q4L      experts the CPU can compute (cpu LOG L-001: 89 / 104 / 119 / 146 / 174 us for 1..5 rows on 6 cores).
A miss goes to PCIe staging or to the CPU: forced by which copies exist, otherwise by the split policy (`pcie`,
`cpu`, `frac:F` = Strata's --pcie-frac F, `balance` = the per-layer split that minimises the layer's time).

Cost model per step (calibrated with `calib`): step = a0 + a1 (T - 1) + admit + sum over layers of
  max(g * n_gpu, t_x * n_pcie + g, cpu_h + sum cpu(rows), (B_exl3 n_pcie + B_q4l n_cpu) / ddr)  [n_cpu > 0 terms]
where n_gpu = resident + staged experts of the layer (distinct over the step's T rows), t_x = PCIe time per staged
expert, g = GPU time per computed expert, admit = t_x per admission that isn't already staged in VRAM.

Trace format (cuda Engine::trace): u8 kind, u8 tag, u16 n, then n u16 (kinds 0, 1) or u32 (kind 2).
  0: one decoded / verified row (layer-major top-10 of the 48 main layers); 1: a round's first draft (MTP layer
  top-10); 2: one prefill pass of one layer (per-expert row counts). A run of kind-0 rows right after a kind-1 record
  is one verify step (T rows); other kind-0 rows are single-row steps.

Usage:
  placement_sim.py stats TRACE                                   rounds, rows, T histogram, Belady floor
  placement_sim.py calib RUN_PREFIX... [--out params.json]       fit the cost model to gpu-spec-eval runs
                                                                 (RUN.bin trace + RUN.log output, "<case>-m<MiB>")
  placement_sim.py sweep TRACE --params params.json [--slots 7448,5000] [--pin 0,2000] [--q4l 0,8000]
                         [--exl3 all|N] [--split pcie,balance,frac:0.35] [--counts TRACE] [--tokens-per-round X]
"""
import argparse
import heapq
import itertools
import json
import math
import re
import struct
import sys
from collections import Counter

NL, NE, K = 48, 512, 10
MTP = NL                 # the MTP layer's cache index
B_EXL3 = 2.36 * 2**20    # bytes of one EXL3 expert (3.68 bpw mix; slot size)
B_Q4L = 2.76e6           # bytes of one Q4L expert (cpu LOG L-001)
RAM_EXL3 = 2.05e6        # mean EXL3 expert in the pinned store (~51 GB for 49 x 512 experts)
CPU_US = [0, 89, 104, 119, 146, 174]   # 6-thread Q4L expert time by rows (1..5; extrapolated beyond)


def cpu_us(rows, table=None):
    t = table or CPU_US
    if rows < len(t):
        return t[rows]
    return t[-1] + (rows - len(t) + 1) * 28


# ---------------------------------------------------------------- trace

def load_trace(path, max_t=8):
    """Events: ('pf', rows) per prefill pass, ('step', T, {layer: set(experts)}), ('draft', [experts])."""
    data = open(path, "rb").read()
    o = 0
    recs = []
    while o + 4 <= len(data):
        kind, tag, n = data[o], data[o + 1], struct.unpack_from("<H", data, o + 2)[0]
        o += 4
        if kind == 2:
            vals = struct.unpack_from(f"<{n}I", data, o)
            o += 4 * n
        else:
            vals = struct.unpack_from(f"<{n}H", data, o)
            o += 2 * n
        recs.append((kind, tag, vals))
    events = []
    pf_layers = None      # layers seen in the current prefill pass
    pf_rows = 0
    rows = []
    after_draft = False

    def flush():
        nonlocal rows, after_draft
        i = 0
        if after_draft and rows:
            t = min(len(rows), max_t)
            events.append(("step", t, rows_to_sets(rows[:t])))
            i = t
        for r in rows[i:]:
            events.append(("step", 1, rows_to_sets([r])))
        rows, after_draft = [], False

    for kind, tag, vals in recs:
        if kind == 2:
            flush()
            if pf_layers is None or tag in pf_layers:
                if pf_layers is not None:
                    events.append(("pf", pf_rows))
                pf_layers, pf_rows = set(), sum(vals) // K
            pf_layers.add(tag)
            continue
        if pf_layers is not None:
            events.append(("pf", pf_rows))
            pf_layers = None
        if kind == 1:
            flush()
            events.append(("draft", list(vals)))
            after_draft = True
        else:
            rows.append(vals)
    flush()
    if pf_layers is not None:
        events.append(("pf", pf_rows))
    return events


def rows_to_sets(rows):
    sets = {}
    for l in range(NL):
        s = Counter()
        for r in rows:
            for e in r[l * K:(l + 1) * K]:
                s[e] += 1
        sets[l] = s          # expert -> rows using it
    return sets


# ---------------------------------------------------------------- cache policy (engine replica)

class Cache:
    """Slots with identity, as the engine: a free-slot stack (base slots popped from 0 up), elastic slots
    (`elastic` of them, lent after every prefill and taken back with their residents before the next one; pushed on
    top of the stack so they fill first), prefill borrowing (free base slots first, then the lowest scores)."""

    def __init__(self, slots, pinned=(), admit=64, decay=0.98, borrow=448, admissible=None, elastic=0):
        self.pinned = set(pinned)
        self.n_base = max(0, slots - len(self.pinned))
        self.n_elastic = elastic
        self.elastic_on = False
        self.free = list(range(self.n_base - 1, -1, -1))
        self.admit, self.decay, self.borrow_n = admit, decay, borrow
        self.period = max(64, int(250 * math.log(10) / -math.log(decay)))   # renormalise before 1/d^n overflows
        self.res = {}          # key -> score (reference units)
        self.slot = {}         # key -> slot
        self.hist = {}
        self.heap = []
        self.clock = 0
        self.base = 0
        self.admissible = admissible   # None = every expert has an EXL3 copy
        self.hits = self.misses = 0

    def resident(self, key):
        return key in self.pinned or key in self.res

    def _renorm(self):
        f = self.decay ** (self.clock - self.base)
        for d in (self.res, self.hist):
            for k in d:
                d[k] *= f
        self.base = self.clock
        self.heap = [(s, k) for k, s in self.res.items()]
        heapq.heapify(self.heap)

    def _evict(self, k):
        self.hist[k] = self.res.pop(k)
        return self.slot.pop(k)

    def _lowest(self, exclude, base_only=False):
        stash, out = [], None
        while self.heap:
            s, k = heapq.heappop(self.heap)
            if self.res.get(k) != s:
                continue
            if k in exclude or (base_only and self.slot[k] >= self.n_base):
                stash.append((s, k))
                continue
            out = (s, k)
            break
        for x in stash:
            heapq.heappush(self.heap, x)
        return out

    def update(self, keys, t=1, allow=None):
        """keys: distinct (layer, expert) used by one step. Returns the admitted keys."""
        self.clock += 1
        if self.clock - self.base > self.period:
            self._renorm()
        gain = (1.0 / self.decay) ** (self.clock - self.base)
        cand = []
        for k in keys:
            if k in self.pinned:
                self.hits += 1
            elif k in self.res:
                self.hits += 1
                s = self.res[k] + gain
                self.res[k] = s
                heapq.heappush(self.heap, (s, k))
            else:
                self.misses += 1
                ns = self.hist.get(k, 0.0) + gain
                self.hist[k] = ns
                if (self.admissible is None or k in self.admissible) and (allow is None or k in allow):
                    cand.append((ns, k))
        cand.sort(reverse=True)
        admitted = []
        for ns, k in cand[:self.admit * t]:
            if self.free:
                sl = self.free.pop()
            else:
                v = self._lowest(keys)
                if v is None:
                    break
                if v[0] >= ns:
                    heapq.heappush(self.heap, v)
                    break
                sl = self._evict(v[1])
            self.hist.pop(k, None)
            self.res[k] = ns
            self.slot[k] = sl
            heapq.heappush(self.heap, (ns, k))
            admitted.append(k)
        return admitted

    def prefill(self, rows):
        # elastic_shrink: elastic residents are evicted, the pool freed
        if self.elastic_on:
            for k in [k for k, sl in self.slot.items() if sl >= self.n_base]:
                self._evict(k)
            self.free = [sl for sl in self.free if sl < self.n_base]
            self.elastic_on = False
        # borrow for the expert pool (passes >= 1024 rows): free base slots first, then the lowest scores; returned empty
        if rows >= 1024 and self.borrow_n > 0:
            took = [sl for sl in self.free if sl < self.n_base][:self.borrow_n]
            tk = set(took)
            self.free = [sl for sl in self.free if sl not in tk]
            while len(took) < self.borrow_n:
                v = self._lowest((), base_only=True)
                if v is None:
                    break
                took.append(self._evict(v[1]))
            self.free.extend(took)
        # elastic_grow
        if self.n_elastic >= 16:
            self.free.extend(range(self.n_base, self.n_base + self.n_elastic))
            self.elastic_on = True


# ---------------------------------------------------------------- cost model

DEFAULT = {"a0": 9.0, "a1": 3.0, "g": 0.012, "t_x": 0.090, "cpu_h": 0.016, "ddr": 45e9}  # ms; ddr in B/s


def layer_ms(n_res, misses, can_cpu, can_pcie, split, p):
    """misses: list of rows-per-expert for this layer's misses (each also flagged by can_cpu / can_pcie)."""
    g, tx = p["g"], p["t_x"]
    forced_cpu = [r for r, c, x in zip(misses, can_cpu, can_pcie) if c and not x]
    forced_pcie = sum(1 for c, x in zip(can_cpu, can_pcie) if x and not c)
    free = sorted(r for r, c, x in zip(misses, can_cpu, can_pcie) if c and x)

    def cost(n_cpu_free):
        cpu = forced_cpu + free[:n_cpu_free]
        n_p = forced_pcie + len(free) - n_cpu_free
        gpu = max(g * (n_res + n_p), tx * n_p + g if n_p else 0.0)
        t = gpu
        if cpu:
            t = max(t, p["cpu_h"] + sum(cpu_us(r, p.get("cpu_us")) for r in cpu) * 1e-3,
                    (B_EXL3 * n_p + B_Q4L * len(cpu)) / p["ddr"] * 1e3)
        return t, n_p, len(cpu)

    if split == "pcie":
        return cost(0)
    if split == "cpu":
        return cost(len(free))
    if split.startswith("frac:"):
        f = float(split[5:])
        return cost(len(free) - round(f * len(free)))
    return min((cost(i) for i in range(len(free) + 1)), key=lambda c: c[0])


def simulate(events, slots, params, pinned=(), q4l=None, exl3=None, split="pcie", borrow=448, phases=False, record=False,
             elastic=0, decay=0.98, admit=64, admit_staged=False):
    """q4l / exl3: sets of (layer, expert) with that copy in RAM (None = all for exl3, none for q4l)."""
    q4l = q4l or set()
    cache = Cache(slots, pinned=pinned, borrow=borrow, admissible=exl3, elastic=elastic, decay=decay, admit=admit)
    out = []
    cur = None

    def new_phase():
        d = {"T": [], "NR": [], "NM": [], "H2D": [], "drafts": 0, "draft_miss": 0, "steps": 0, "rows": 0, "ms": 0.0, "hits": 0, "misses": 0, "pcie": 0, "cpu": 0, "admit_h2d": 0,
             "by_t": Counter(), "ms_by_t": Counter()}
        out.append(d)
        return d

    cur = new_phase()
    for ev in events:
        if ev[0] == "pf":
            cache.prefill(ev[1])
            if phases and cur["steps"]:
                cur = new_phase()
            continue
        if ev[0] == "draft":
            if phases and cur["steps"] and not cur["drafts"]:
                cur = new_phase()       # gpu-spec-eval: plain steps, then speculative rounds
            cur["drafts"] += 1
            dk = [(MTP, e) for e in ev[1]]
            cur["draft_miss"] += sum(1 for k in dk if not cache.resident(k))
            cache.update(dk, 1)
            continue
        _, t, sets = ev
        ms = params["a0"] + params["a1"] * (t - 1)
        staged = set()
        keys = []
        nr_row, nm_row = [], []
        for l in range(NL):
            n_res, misses, cc, cp, mk = 0, [], [], [], []
            for e, r in sets[l].items():
                k = (l, e)
                keys.append(k)
                if cache.resident(k):
                    n_res += 1
                else:
                    misses.append(r)
                    mk.append(k)
                    has_e = exl3 is None or k in exl3
                    cc.append(k in q4l)
                    cp.append(has_e)
            nr_row.append(n_res)
            nm_row.append(len(misses))
            lm, n_p, n_c = layer_ms(n_res, misses, cc, cp, split, params)
            ms += lm
            cur["hits"] += n_res
            cur["misses"] += len(misses)
            cur["pcie"] += n_p
            cur["cpu"] += n_c
            if n_c == 0:
                staged.update(mk)
            else:
                # which ones went to PCIe: the forced ones plus the most-rows ones (layer_ms gives the CPU the fewest)
                staged.update(k for k, x, c in zip(mk, cp, cc) if x and not c)
        adm = cache.update(keys, t, allow=staged if admit_staged else None)
        h2d = sum(1 for k in adm if k not in staged)
        ms += params["t_x"] * h2d
        cur["admit_h2d"] += h2d
        if record:
            cur["T"].append(t)
            cur["NR"].append(nr_row)
            cur["NM"].append(nm_row)
            cur["H2D"].append(h2d)
        cur["steps"] += 1
        cur["rows"] += t
        cur["ms"] += ms
        cur["by_t"][t] += 1
        cur["ms_by_t"][t] += ms
    return out


# ---------------------------------------------------------------- belady floor

def belady(events, slots):
    seq = []
    for ev in events:
        if ev[0] == "step":
            for l in range(NL):
                for e in ev[2][l]:
                    seq.append((l, e))
    n = len(seq)
    nxt, last = [n] * n, {}
    for i in range(n - 1, -1, -1):
        nxt[i] = last.get(seq[i], n)
        last[seq[i]] = i
    cur, heap, miss = {}, [], 0
    for i, k in enumerate(seq):
        if k not in cur:
            miss += 1
            if len(cur) >= slots:
                while True:
                    nu, v = heapq.heappop(heap)
                    if cur.get(v) == -nu:
                        del cur[v]
                        break
        cur[k] = nxt[i]
        heapq.heappush(heap, (-nxt[i], k))
    return miss, n


# ---------------------------------------------------------------- calibration

def parse_log(path):
    s = open(path).read()
    m = re.search(r"expert cache: (\d+) slots", s)
    slots = int(m.group(1))
    m = re.search(r"plain ([\d.]+) t/s, speculative ([\d.]+) t/s .*?; (\d+) rounds, (\d+) drafts, (\d+) accepted", s)
    plain, spec, rounds, drafts, acc = float(m.group(1)), float(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5))
    m = re.search(r"per round: verify ([\d.]+) ms", s)
    verify = float(m.group(1))
    m = re.search(r"drafting ([\d.]+) ms", s)
    drafting = float(m.group(1)) if m else None
    m = re.search(r"plain decode cache hit rate ([\d.]+)", s)
    hit = float(m.group(1)) if m else None
    return {"slots": slots, "plain_ms": 1e3 / plain, "verify_ms": verify, "drafting_ms": drafting, "rounds": rounds, "drafts": drafts,
            "accepted": acc, "spec_tps": spec, "plain_hit": hit}


def calib(prefixes, out, eval_params=None):
    from scipy.optimize import least_squares
    runs = []
    for pre in prefixes:
        lg = parse_log(pre + ".log")
        ev = load_trace(pre + ".bin")
        runs.append((pre, lg, ev))
        print(f"{pre}: slots {lg['slots']}, plain {lg['plain_ms']:.2f} ms/token, verify {lg['verify_ms']:.2f} ms/round, "
              f"{lg['rounds']} rounds, events {len(ev)}", file=sys.stderr)
    import numpy as np
    names = ["a0", "a1", "g", "t_x"]
    # The replay (cache contents, misses) doesn't depend on the cost parameters: replay once (PCIe-only engine), then
    # fit on per-step, per-layer resident / miss counts. gpu-spec-eval reports its second pass: the last plain phase
    # and the last speculative phase.
    data = []
    drafts = []           # (run, simulated draft-layer misses per round, measured drafting ms per round)
    for pre, lg, ev in runs:
        # Elastic slots after each prefill: the VRAM left beyond the margin's 512 MiB reserve (max 4,096); runs in a
        # directory named *noel* ran with BESPOKE_ELASTIC=0.
        m = re.search(r"-m(\d+)$", pre)
        el = 0 if ("noel" in pre or not m) else min(4096, int((int(m.group(1)) - 512) * 2**20 / B_EXL3))
        # The calibration runs were recorded with the engine's decay then (0.997; default 0.98 since cuda LOG L-058).
        dec = float(lg.get("decay") or 0.997)
        ph = [d for d in simulate(ev, lg["slots"], DEFAULT, phases=True, record=True, elastic=el, decay=dec) if d["steps"]]
        plain = [d for d in ph if not d["drafts"]][-1]
        spec = [d for d in ph if d["drafts"]][-1]
        for name, d, meas in (("plain", plain, lg["plain_ms"]), ("spec", spec, lg["verify_ms"])):
            arr = (np.array(d["T"]), np.array(d["NR"]), np.array(d["NM"]), np.array(d["H2D"]))
            hr = d["hits"] / max(1, d["hits"] + d["misses"])
            data.append((pre.split("/")[-1], name, arr, meas, hr, lg["plain_hit"]))
        if lg["drafting_ms"] is not None:
            drafts.append((pre.split("/")[-1], spec["draft_miss"] / max(1, spec["drafts"]), lg["drafting_ms"],
                           lg["drafts"] / lg["rounds"]))

    def step_ms(x, arr):
        p = dict(zip(names, x))
        T, NR, NM, H = arr
        lay = np.maximum(p["g"] * (NR + NM), np.where(NM > 0, p["t_x"] * NM + p["g"], 0.0)).sum(1)
        return (p["a0"] + p["a1"] * (T - 1) + lay + p["t_x"] * H).mean()

    def resid(x):
        return [(step_ms(x, arr) - meas) / meas for _, _, arr, meas, _, _ in data]

    if eval_params:      # held-out check: predict with given parameters, no fitting
        ep = json.load(open(eval_params))
        fit = type("F", (), {"x": [ep[n] for n in names]})
    else:
        x0 = [DEFAULT[n] for n in names]
        fit = least_squares(resid, x0, bounds=([0, 0, 0, 0], [50, 20, 1, 1]))
    p = dict(DEFAULT, **dict(zip(names, fit.x)))
    print("eval with" if eval_params else "fit:", {k: round(v, 4) if v < 1e6 else v for k, v in p.items()})
    errs = []
    for run, name, arr, meas, hr, ehit in data:
        pr = step_ms(fit.x, arr)
        errs.append(abs(pr - meas) / meas)
        T, NR, NM, H = arr
        extra = f" (engine plain hit {ehit} %)" if name == "plain" else ""
        print(f"  {run:24s} {name:5s} steps {len(T):4d} T {T.mean():.2f} sim hit {100 * hr:5.1f} %{extra:24s} "
              f"misses/step {NM.sum(1).mean():6.1f}  measured {meas:6.2f} ms  predicted {pr:6.2f} ms")
    print(f"relative error: mean {100 * sum(errs) / len(errs):.1f} %, max {100 * max(errs):.1f} %")
    # Drafting per round = d_call * (drafts per round) + d_x * (first draft's MTP-layer misses per round): the trace
    # holds only each round's first draft, whose misses stand in for the round's.
    if drafts:
        X = np.array([[k, m] for _, m, _, k in drafts])
        y = np.array([v for _, _, v, _ in drafts])
        if eval_params and "d_call" in ep:
            dc, dx = ep["d_call"], ep["d_x"]
        else:
            (dc, dx), *_ = np.linalg.lstsq(X, y, rcond=None)
        p["d_call"], p["d_x"] = float(dc), float(dx)
        de = [abs(dc * k + dx * m - v) / v for _, m, v, k in drafts]
        print(f"drafting: {dc:.2f} ms per draft call + {dx:.3f} ms per draft-layer miss; error mean "
              f"{100 * np.mean(de):.1f} %, max {100 * max(de):.1f} %")
        for r, m, v, k in drafts:
            print(f"  {r:24s} drafts/round {k:4.2f} misses/round {m:5.2f}  measured {v:5.2f}  predicted {dc * k + dx * m:5.2f} ms")
    if out:
        json.dump(p, open(out, "w"), indent=1)


# ---------------------------------------------------------------- sweep

def hot_order(events):
    c = Counter()
    for ev in events:
        if ev[0] == "step":
            for l in range(NL):
                for e, r in ev[2][l].items():
                    c[(l, e)] += r
    allk = [(l, e) for l in range(NL) for e in range(NE)]
    return sorted(allk, key=lambda k: -c[k])


def sweep(a):
    p = json.load(open(a.params)) if a.params else dict(DEFAULT)
    ev = load_trace(a.trace)
    order = hot_order(load_trace(a.counts) if a.counts else ev)
    steps = [e for e in ev if e[0] == "step"]
    print(f"trace {a.trace}: {len(steps)} steps, {sum(e[1] for e in steps)} rows, prefill passes "
          f"{sum(1 for e in ev if e[0] == 'pf')}; params {p}")
    hdr = f"{'el':>5} {'decay':>6} {'adm':>4} {'slots':>6} {'pin':>5} {'exl3':>6} {'q4l':>6} {'split':>10} {'RAM GB':>6} {'hit %':>6} {'miss/st':>7} " \
          f"{'pcie/st':>7} {'cpu/st':>6} {'h2d/st':>6} {'ms/step':>7} {'ms/row':>6} {'dmiss':>5} {'d ms':>6}"
    if a.tokens_per_round:
        hdr += f" {'t/s':>6}"
    print(hdr)
    for el, dec, adm, slots, pin, q, ex, split, ast in itertools.product(a.elastic, a.decay, a.admit, a.slots, a.pin,
                                                                        a.q4l, a.exl3, a.split, a.admit_staged):
        pre = f"{el:5d} {dec:6.4f} {adm:4d}{'s' if ast else ' '}"
        q4l = set(order[len(order) - q:]) if q else set()
        exl3 = None if ex == "all" else set(order[:int(ex)])
        if exl3 is not None:
            missing = [k for k in order if k not in exl3 and k not in q4l]
            if missing:
                print(pre + f"{slots:6d} {pin:5d} {ex:>6} {q:6d} {split:>10}  -- {len(missing)} experts have no copy")
                continue
        ram = ((NL * NE if exl3 is None else len(exl3)) * RAM_EXL3 + len(q4l) * B_Q4L) / 1e9
        d = simulate(ev, slots, p, pinned=order[:pin], q4l=q4l, exl3=exl3, split=split, elastic=el, decay=dec, admit=adm,
                     admit_staged=bool(ast))[0]
        n = max(1, d["steps"])
        line = pre + (f"{slots:6d} {pin:5d} {ex:>6} {q:6d} {split:>10} {ram:6.1f} {100 * d['hits'] / max(1, d['hits'] + d['misses']):6.1f} "
                f"{d['misses'] / n:7.1f} {d['pcie'] / n:7.1f} {d['cpu'] / n:6.1f} {d['admit_h2d'] / n:6.1f} {d['ms'] / n:7.2f} "
                f"{d['ms'] / max(1, d['rows']):6.2f}")
        dms = a.draft_ms
        if "d_call" in p and d["drafts"] and a.drafts_per_round:
            dms = p["d_call"] * a.drafts_per_round + p["d_x"] * d["draft_miss"] / d["drafts"] + a.host_ms
        line += f" {d['draft_miss'] / max(1, d['drafts']):5.2f} {dms:6.2f}"
        if a.tokens_per_round:
            line += f" {1e3 * a.tokens_per_round / (d['ms'] / n + dms):6.1f}"
        print(line, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stats")
    s.add_argument("trace")
    s.add_argument("--slots", type=int, default=7448)
    c = sub.add_parser("calib")
    c.add_argument("runs", nargs="+")
    c.add_argument("--out")
    c.add_argument("--eval", help="parameters JSON: predict the runs without fitting (held-out check)")
    w = sub.add_parser("sweep")
    w.add_argument("trace")
    w.add_argument("--params")
    w.add_argument("--counts", help="trace whose usage counts rank experts (default: the trace itself)")
    w.add_argument("--slots", type=lambda v: [int(x) for x in v.split(",")], default=[7448])
    w.add_argument("--pin", type=lambda v: [int(x) for x in v.split(",")], default=[0])
    w.add_argument("--q4l", type=lambda v: [int(x) for x in v.split(",")], default=[0])
    w.add_argument("--exl3", type=lambda v: v.split(","), default=["all"])
    w.add_argument("--split", type=lambda v: v.split(","), default=["pcie"])
    w.add_argument("--elastic", type=lambda v: [int(x) for x in v.split(",")], default=[0])
    w.add_argument("--decay", type=lambda v: [float(x) for x in v.split(",")], default=[0.98])
    w.add_argument("--admit", type=lambda v: [int(x) for x in v.split(",")], default=[64])
    w.add_argument("--admit-staged", type=lambda v: [int(x) for x in v.split(",")], default=[0],
                   help="1: only experts staged this step may be admitted (no H2D admissions of CPU-computed experts)")
    w.add_argument("--tokens-per-round", type=float)
    w.add_argument("--draft-ms", type=float, default=0.0, help="per-round drafting + host time added for t/s "
                   "(used when the parameters have no drafting model)")
    w.add_argument("--drafts-per-round", type=float, help="drafts per round (from the run's logs) for the drafting model")
    w.add_argument("--host-ms", type=float, default=1.0, help="per-round host time beside the modelled drafting "
                   "(rollback + host picks, ~1.0 ms in gpu-spec-eval)")
    a = ap.parse_args()
    if a.cmd == "stats":
        ev = load_trace(a.trace)
        st = [e for e in ev if e[0] == "step"]
        print(f"events {len(ev)}: steps {len(st)}, rows {sum(e[1] for e in st)}, drafts "
              f"{sum(1 for e in ev if e[0] == 'draft')}, prefill passes {[e[1] for e in ev if e[0] == 'pf']}")
        print("steps by T:", dict(sorted(Counter(e[1] for e in st).items())))
        m, n = belady(ev, a.slots)
        print(f"Belady floor at {a.slots} slots: {m} misses of {n} uses ({100 * (1 - m / n):.1f} % hits), "
              f"{m / max(1, len(st)):.1f} misses/step")
    elif a.cmd == "calib":
        calib(a.runs, a.out, a.eval)
    else:
        sweep(a)


if __name__ == "__main__":
    main()
