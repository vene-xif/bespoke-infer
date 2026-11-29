#!/usr/bin/env python3
"""Offline unit tests for the L-020b AutoQuant prep tools (no GPU, no cargo)."""
from pathlib import Path

import json, os, shlex, sys, tempfile, unittest
from types import SimpleNamespace
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import kv_autoquant as qa
import l020b_sweep as sweep
import kv_knapsack as kn


def log_softmax(x):
    x = np.asarray(x, dtype=np.float64)
    m = x.max()
    return x - m - np.log(np.exp(x - m).sum())


def rec(kl, p99, top1=0.99):
    return dict(kl=kl, kl_p99=p99, top1=top1, nonfinite=0, kl_max=p99 * 2)


def make_axes(formats, kls, p99s):
    axes = {}
    for ax in kn.AXES + [("swa", "k"), ("swa", "v")]:
        axes[ax] = {f: rec(kls[f], p99s[f]) for f in formats}
    return axes


def make_uni(formats, kls, p99s):
    uni = {}
    for f in formats:
        key = kn.U_REC.get(f, f"u.{f}.r1")
        uni[key] = rec(kls[f] * 1.2, p99s[f] * 1.2)
    return uni


class TestFormatsAndSpecs(unittest.TestCase):
    def test_kvarn8_id_bytes_and_page_layout(self):
        self.assertEqual(qa.FMT["kvarn8"], (18, 128, 8))
        self.assertEqual(qa.FMT_ID[18][0], "kvarn8")
        spec = "full=kvarn8;swa=q8_0"
        self.assertEqual(qa.page_bytes(spec), 16 * (2048 * 8 + 1024) * 2 * 8)
        self.assertEqual(qa.bytes_per_token(spec), 8 * 2 * 8 * (128 + 8))
        self.assertEqual(qa.parse_spec(spec)["tail"], 1040)

    def test_parse_spec_forms(self):
        d = qa.parse_spec("k8v6")
        self.assertEqual(d["kfull"][0], "q8_0")
        self.assertEqual(d["vfull"][7], "q6_0")
        d = qa.parse_spec("full=q8_0:q6_0,q4_0:q4_0,q8_0:q6_0,q8_0:q6_0,"
                          "q8_0:q6_0,q8_0:q6_0,q8_0:q6_0,q8_0:q6_0;swa=q8_0:q8_0;tail=256")
        self.assertEqual(d["tail"], 256)
        self.assertEqual(d["vfull"][1], "q4_0")
        self.assertEqual(len(d["kfull"]), 8)

    def test_swa_kvarn_rejected(self):
        for spec in ("full=kvarn4;swa=kvarn4:kvarn4", "full=kvarn4;swa=q8_0:kvarn8"):
            with self.assertRaises(SystemExit) as cm:
                qa.parse_spec(spec)
            self.assertIn("KVarN", str(cm.exception))
            self.assertIn("swa", str(cm.exception))

    def test_ring_bytes_exact(self):
        q8 = qa.ring_bytes("full=q8_0;swa=q8_0")
        bf = qa.ring_bytes("full=q8_0;swa=bf16")
        self.assertEqual(q8, 40 * 1056 * 8 * (144 + 144))
        self.assertEqual(bf, 40 * 1056 * 8 * (256 + 256))
        self.assertGreater(bf, q8)

    def test_tail_bytes_exact(self):
        self.assertEqual(qa.tail_cap(1040), 1280)
        self.assertEqual(qa.kvarn_tail_bytes("full=kvarn4;swa=q8_0"), 8 * 2 * 1280 * 2048)
        mixed = ("full=kvarn4:kvarn4,q6_0:q6_0,q6_0:q6_0,q6_0:q6_0,q6_0:q6_0,"
                 "q6_0:q6_0,q6_0:q6_0,q6_0:q6_0;swa=q8_0")
        self.assertEqual(qa.kvarn_tail_bytes(mixed), 1 * 2 * 1280 * 2048)
        self.assertEqual(qa.kvarn_tail_bytes("full=q6_0;swa=q8_0"), 16)

    def test_usable_pages_calibration_l020a2(self):
        specs = {
            "balanced": ("full=q6_0:q6_0,q6_0:q6_0,q6_0:q6_0,q5_0:q4_0,q5_0:q5_0,"
                         "q5_0:q4_0,q5_0:q4_0,q4_1:q4_0;swa=q8_0", 1310),
            "q6_0": ("full=q6_0;swa=q8_0", 1147),
            "q8_0": ("full=q8_0;swa=q8_0", 892),
            "kvarn4": ("full=kvarn4;swa=q8_0", 1748),
            "kvarn5": ("full=kvarn5;swa=q8_0", 1430),
            "kvarn6": ("full=kvarn6;swa=q8_0", 1210),
            "kvarn8": ("full=kvarn8;swa=q8_0", 925),
        }
        for name, (spec, measured) in specs.items():
            with self.subTest(name=name):
                pages = qa.usable_pages(spec)
                self.assertLessEqual(abs(pages - measured) / measured, 0.02)

    def test_usable_pages_swa_ring_cost(self):
        k8 = qa.usable_pages("full=q8_0;swa=q8_0")
        bf = qa.usable_pages("full=q8_0;swa=bf16")
        self.assertGreater(k8, bf)
        self.assertGreaterEqual(k8 - bf, 15)  # ~70 MiB of rings, not rounding

    def test_env_seal_lag_and_tail_objective(self):
        e = qa.env_for("full=kvarn4;swa=q8_0", None, 0, seal_lag=128)
        self.assertEqual(e["CHERRY_KV_SEAL_LAG"], "128")
        e.pop("CHERRY_KV_SEAL_LAG", None)
        os.environ["CHERRY_KV_SEAL_LAG"] = "999"
        try:
            self.assertNotIn("CHERRY_KV_SEAL_LAG", qa.env_for("q8_0", None, 0))
        finally:
            os.environ.pop("CHERRY_KV_SEAL_LAG", None)
        self.assertAlmostEqual(qa.tail_objective(rec(0.1, 0.2)), 0.13)
        self.assertTrue(qa.passes_guardrails(rec(0.1, 0.2)))
        self.assertFalse(qa.passes_guardrails(rec(0.1, 0.2, top1=0.5)))
        self.assertFalse(qa.passes_guardrails(dict(kl=0.1, kl_p99=0.2, kl_max=0.9, top1=1)))


class TestScore(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        # two logits rows: token 5 is argmax in row 0, token 7 in row 1
        self.ref = np.full((2, qa.V), -20.0, dtype=np.float32)
        self.cand = self.ref.copy()
        self.ref[0, 5] = 2.0; self.cand[0, 5] = 2.0
        self.ref[1, 7] = 3.0; self.cand[1, 7] = 1.0
        self.ref_path = self.dir / "ref.f32"; self.cand_path = self.dir / "cand.f32"
        self.ref.tofile(self.ref_path); self.cand.tofile(self.cand_path)
        toks = np.zeros(12, dtype=np.uint32)
        toks[1], toks[2], toks[9] = 5, 7, 11
        self.tokens_path = self.dir / "x.tokens"; toks.tofile(self.tokens_path)
        self.kls = []
        for r, c in zip(self.ref, self.cand):
            lr, lc = log_softmax(r), log_softmax(c)
            self.kls.append(float((np.exp(lr) * (lr - lc)).sum()))

    def tearDown(self):
        self.tmp.cleanup()

    def test_score_stride_1(self):
        out = qa.score(self.ref_path, self.cand_path, self.tokens_path)
        self.assertEqual(out["positions"], 2)
        self.assertEqual(out["nonfinite"], 0)
        self.assertEqual(out["top1"], 1.0)
        self.assertAlmostEqual(out["kl"], float(np.mean(self.kls)), places=6)
        self.assertAlmostEqual(out["kl_max"], max(self.kls), places=6)
        self.assertAlmostEqual(out["kl_p99"], float(np.quantile(self.kls, 0.99)), places=6)
        lr = [log_softmax(r) for r in self.ref]
        lc = [log_softmax(c) for c in self.cand]
        exp_ref = np.mean([-lr[0][5], -lr[1][7]])
        exp_cand = np.mean([-lc[0][5], -lc[1][7]])
        self.assertAlmostEqual(out["nll_ref"], exp_ref, places=5)
        self.assertAlmostEqual(out["nll_delta"], exp_cand - exp_ref, places=5)

    def test_score_stride_8_nll_positions(self):
        out = qa.score(self.ref_path, self.cand_path, self.tokens_path, stride=8)
        self.assertEqual(out["stride"], 8)
        self.assertAlmostEqual(out["kl"], float(np.mean(self.kls)), places=6)
        lr = [log_softmax(r) for r in self.ref]
        lc = [log_softmax(c) for c in self.cand]
        # dump position p maps to token p*8; next-token token index p*8+1 -> 1 and 9
        exp_ref = np.mean([-lr[0][5], -lr[1][11]])
        exp_cand = np.mean([-lc[0][5], -lc[1][11]])
        self.assertAlmostEqual(out["nll_ref"], exp_ref, places=5)
        self.assertAlmostEqual(out["nll_delta"], exp_cand - exp_ref, places=5)
        self.assertNotAlmostEqual(out["nll_ref"], qa.score(
            self.ref_path, self.cand_path, self.tokens_path)["nll_ref"], places=3)

    def test_expected_positions(self):
        self.assertEqual(qa.expected_positions(3462, 1), 3462)
        self.assertEqual(qa.expected_positions(3462, 8), 433)
        self.assertEqual(qa.expected_positions(17, 8), 3)


class TestBenchParser(unittest.TestCase):
    SAMPLE = """
adapter: weights 11500 MiB, scratch 120 MiB, bar 12 MiB
adapter: 1310 KV pages (4014 MiB, s0:q6/q6,...), VRAM 15740 / 16368 MiB
depth   32768: 1 seq: 14.2 ms per step (median of 12), 70.4 tok/s aggregate
depth  131072: 1 seq: 17.7 ms per step (median of 12), 56.5 tok/s aggregate
"""

    def test_parse_realistic_output(self):
        d = qa.parse_bench_depth_output("", self.SAMPLE)
        self.assertEqual(d["ms_32k"], 14.2)
        self.assertEqual(d["ms_131k"], 17.7)
        self.assertEqual(d["kv_pages"], 1310)
        self.assertEqual(d["depths"], {32768: 14.2, 131072: 17.7})

    def test_parse_missing_depth(self):
        d = qa.parse_bench_depth_output(self.SAMPLE.splitlines()[3], "")
        self.assertIsNone(d["ms_131k"])
        self.assertIsNone(d["kv_pages"])


class TestKnapsack(unittest.TestCase):
    def setUp(self):
        fmts = ["bf16", "q8_0", "q6_0", "kvarn4"]
        kls = {"bf16": 0.0, "q8_0": 0.004, "q6_0": 0.005, "kvarn4": 0.004}
        p99s = {"bf16": 0.0, "q8_0": 0.02, "q6_0": 0.08, "kvarn4": 0.02}
        self.axes = make_axes(fmts, kls, p99s)
        self.uni = make_uni(fmts, kls, p99s)
        self.al = kn.alphas(self.axes, self.uni, objective="tail", lam=0.15)

    def test_tail_aware_axis_value_and_alphas(self):
        self.assertAlmostEqual(kn._axis_value(rec(0.01, 0.2), "tail", 0.15), 0.04)
        self.assertAlmostEqual(kn._axis_value(rec(0.01, 0.2), "kl"), 0.01)
        self.assertAlmostEqual(kn._axis_value(0.01, "tail", 0.15), 0.01)
        self.assertEqual(set(self.al), {"q8_0", "q6_0", "kvarn4"})
        self.assertTrue(all(v > 0 for v in self.al.values()))

    def test_swa_bf16_vs_q8_0(self):
        cands = kn.dp_candidates(self.axes, self.al, fmts=["q8_0", "q6_0"],
                                 swa_fmts=["bf16", "q8_0"], objective="tail")
        by_swa = {}
        for c in cands:
            swa = kn.parse_spec(c["kv"])["kswa"]
            by_swa.setdefault(swa, []).append(c)
        self.assertIn("bf16", by_swa)
        self.assertIn("q8_0", by_swa)
        self.assertLess(max(c["usable_pages"] for c in by_swa["bf16"]),
                        max(c["usable_pages"] for c in by_swa["q8_0"]))

    def test_block_only_vs_mixed_pareto_union(self):
        block = kn.dp_candidates(self.axes, self.al, fmts=kn.BLOCK_FMTS, objective="tail")
        mixed = kn.dp_candidates(self.axes, self.al, fmts=kn.CANDIDATE_FMTS, objective="tail")
        self.assertTrue(any(c["kv"].startswith("full=kvarn4:") for c in mixed))
        bf, mf = kn.pareto_2d(block), kn.pareto_2d(mixed)
        union = kn.pareto_2d(block + mixed)
        self.assertGreater(max(c["usable_pages"] for c in mf),
                           max(c["usable_pages"] for c in bf))
        self.assertTrue(any(c["kv"].startswith("full=kvarn4:") for c in union))

    def test_pareto_3d_dominance(self):
        cands = [
            dict(name="A", objective=0.01, usable_pages=1000, speed_131k_ms=20.0),
            dict(name="B", objective=0.02, usable_pages=1200, speed_131k_ms=18.0),
            dict(name="C", objective=0.015, usable_pages=900, speed_131k_ms=19.0),
            dict(name="D", objective=0.01, usable_pages=900, speed_131k_ms=22.0),
        ]
        front = kn.pareto_3d(cands)
        self.assertEqual({c["name"] for c in front}, {"A", "B", "C"})
        self.assertTrue(kn.dominated(cands[3], cands[0]))
        self.assertFalse(kn.dominated(cands[0], cands[1]))

    def test_neighbors(self):
        anchor = kn.make_spec([("q8_0", "q6_0")] * 8, "q8_0")
        ns = kn.neighbors(anchor)
        self.assertGreaterEqual(len(ns), 20)
        self.assertIn(kn.make_spec([("q8_0", "q6_0")] * 8, "bf16"), ns)
        for spec in ns:
            d = kn.parse_spec(spec)  # rejects any mixed block/KVarN slot
            self.assertLess(qa.FMT[d["kswa"]][0], 12)
            self.assertLess(qa.FMT[d["vswa"]][0], 12)

    def test_summary_table(self):
        records = [
            dict(name="r1.short", tokens="short.tokens", **rec(0.01, 0.02)),
            dict(name="r1.code", tokens="code.tokens", **rec(0.02, 0.04)),
            dict(name="r2.short", tokens="short.tokens", **rec(0.03, 0.06, top1=0.5)),
        ]
        table = kn.summary_table(records, lam=0.15)
        self.assertIn("| recipe", table)
        self.assertIn("| code", table)
        self.assertIn("| short", table)
        self.assertIn("| r1", table)
        self.assertIn("PASS", table)
        self.assertIn("FAIL", table)
        self.assertIn("0.0130 (PASS)", table)  # r1 short: 0.01 + 0.15*0.02

    def test_bench_speed_override_and_fallback(self):
        spec = kn.make_spec([("kvarn4", "kvarn4")] * 8, "q8_0")
        self.assertEqual(kn.speed_estimate(spec), round(
            0.9 * kn.SPEED_131K_MS["kvarn4"] + 0.1 * kn.SPEED_131K_MS["q8_0"], 3))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "bench.jsonl"
            path.write_text(json.dumps(dict(name="b.k4", kv=spec, ms_32k=14.1,
                                            ms_131k=17.2, kv_pages=1748)) + "\n")
            speeds = kn.load_bench_speeds(path)
            self.assertEqual(speeds[spec], 17.2)
            self.assertEqual(speeds["b.k4"], 17.2)


class TestSweepCommandShape(unittest.TestCase):
    DEFAULTS = dict(python=sys.executable, record="/tmp/aq.jsonl", bin="bin",
                    tmp_dir="/tmp/aq", seal_lag=256, chunk=64, chunk_deep=512,
                    reserve_mib=1024, depths="32768,131072", steps=12,
                    tokens_short="/x/short.tokens", tokens_deep="/x/deep32768.tokens",
                    ref_short="/x/short.ref.f32", ref_deep="/x/aq.ref.deep32768.f32",
                    stride_deep=8)

    def args(self, **over):
        d = dict(self.DEFAULTS)
        d.update(over)
        return SimpleNamespace(**d)

    def cmd(self, a, j):
        return shlex.join(sweep.build_cmd(a, "run", j["name"], j["kv"], j["tokens"],
                                          j["ref"], j["rot"], j["stride"], j["chunk"]))

    def test_reserve_mib_override(self):
        self.assertEqual(qa.env_for("q8_0", None, 0, reserve_mib=1024)["CHERRY_RESERVE_MIB"], "1024")
        self.assertEqual(qa.env_for("q8_0", None, 0)["CHERRY_RESERVE_MIB"], "768")
        spec = "full=q8_0;swa=q8_0"
        self.assertLess(qa.usable_pages(spec, reserve_mib=1024), qa.usable_pages(spec))

    def test_deep_finalist_chunk_stride_seal_and_reserve(self):
        a = self.args()
        jobs = {j["name"]: j for j in sweep.finalists_jobs(a, ["full=kvarn4;swa=q8_0"])}
        short = self.cmd(a, jobs["L020b.f0.short"])
        deep = self.cmd(a, jobs["L020b.f0.deep32768"])
        self.assertIn("--chunk 64", short)
        self.assertNotIn("--stride", short)
        self.assertIn("--chunk 512", deep)
        self.assertIn("--stride 8", deep)
        self.assertIn("--seal-lag 256", deep)
        self.assertIn("--reserve-mib 1024", deep)
        self.assertEqual(jobs["L020b.f0.bench"]["bench"], True)

    def test_seal_lag_zero_override(self):
        a = self.args(seal_lag=0)
        self.assertIn("--seal-lag 0", shlex.join(sweep.build_cmd(a, "bench", "b", "kv")))


if __name__ == "__main__":
    unittest.main()
