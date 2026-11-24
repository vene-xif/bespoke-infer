"""Hy4 decode benchmark on long-lived servers, with a system monitor (2026-11-24, after H-024: fresh-process benches
swung 20-50 % between identical runs; one long-lived server answering identical requests is stable to ~2 % and is the
actual use case).

For each arm (a name and environment overrides), round-robin `--reps` times: start `vene-hy4-cuda serve` (production
settings below), wait until ready, send `--warm` warm-up requests, then `--n` identical greedy requests (same tokens,
same routes); record each request's decode ms/token; stop the server. A monitor thread samples every 5 s: kernel
reclaim / compaction / swap deltas (/proc/vmstat), load average, the busiest other processes, GPU clocks and throttle
reasons. Prints per arm: median / mean / p90 ms/token over all measured requests, plus the monitor's flags; writes
everything to `--out` (jsonl).

    python3 bench_server.py --arm base: --arm nodoze:HY4_DOZE=0 --reps 2 --n 10
"""
import argparse, json, os, signal, statistics, subprocess, threading, time, urllib.request

BIN = "/mnt/barbara/bespoke/target-dfly/release/vene-hy4-cuda"
MODEL = "/mnt/barbara/bespoke/models/Hy4-flash-Xylolabs-IQ4_XS"
PROFILE = "/mnt/barbara/bespoke/refs/hy4/prof-base4.u32"
PROD_ENV = {"HY4_DMA": "1", "HY4_PCIE_FRAC": "0.6", "HY4_CPU_CAP": "32", "HY4_CPU_THREADS": "5", "HY4_SCHED": "block",
            "HY4_PF_CHUNK": "16384"}
PROMPT = "Write a long story about a lighthouse keeper who finds a message in a bottle."
VMSTAT_KEYS = ("pgscan_kswapd", "pgscan_direct", "compact_stall", "compact_migrate_scanned", "pswpin", "pswpout", "pgmajfault")


def vmstat():
    d = {}
    for line in open("/proc/vmstat"):
        k, v = line.split()
        if k in VMSTAT_KEYS:
            d[k] = int(v)
    return d


def gpu():
    try:
        q = "clocks.sm,clocks.mem,power.draw,temperature.gpu,clocks_throttle_reasons.active,pcie.link.gen.current"
        return subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"], capture_output=True, text=True,
                              timeout=10).stdout.strip()
    except Exception as e:
        return f"err {e}"


def top_procs(exclude_pid):
    out = subprocess.run(["ps", "-eo", "pid,pcpu,comm", "--sort=-pcpu"], capture_output=True, text=True).stdout.splitlines()[1:8]
    return [l.split(None, 2) for l in out if l.split()[0] != str(exclude_pid)][:4]


class Monitor(threading.Thread):
    def __init__(self, pid_fn, log):
        super().__init__(daemon=True)
        self.pid_fn, self.log, self.stop = pid_fn, log, threading.Event()
        self.samples = []

    def run(self):
        prev = vmstat()
        while not self.stop.wait(5.0):
            cur = vmstat()
            s = {"t": time.time(), "vm": {k: cur[k] - prev[k] for k in cur}, "load": os.getloadavg()[0], "gpu": gpu(),
                 "top": top_procs(self.pid_fn())}
            prev = cur
            self.samples.append(s)
            self.log.write(json.dumps({"monitor": s}) + "\n")
            self.log.flush()


def request(port, ntok):
    body = {"model": "x", "messages": [{"role": "user", "content": PROMPT}], "max_tokens": ntok, "temperature": 0, "seed": 1,
            "chat_template_kwargs": {"reasoning_effort": "no_think"}}
    r = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    tm = json.load(urllib.request.urlopen(r, timeout=1800))["timings"]
    return tm["predicted_ms"] / max(tm["predicted_n"], 1), tm["predicted_n"]


def serve(env_over, port, logpath):
    env = dict(os.environ, **PROD_ENV, **env_over)
    cmd = [BIN, "serve", "--gguf", MODEL, "--profile", PROFILE, "--addr", f"127.0.0.1:{port}", "--name", "bench", "--max-ctx", "262144"]
    p = subprocess.Popen(["flock", "/mnt/barbara/bespoke/gpu.lock"] + cmd, env=env, stdout=open(logpath, "w"), stderr=subprocess.STDOUT,
                         start_new_session=True)
    t0 = time.time()
    while True:
        try:
            if b"ready" in urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5).read():
                return p, time.time() - t0
        except Exception:
            pass
        if p.poll() is not None:
            raise RuntimeError(f"server exited, see {logpath}")
        time.sleep(2)


def stop(p):
    try:
        os.killpg(p.pid, signal.SIGTERM)
        p.wait(timeout=60)
    except Exception:
        os.killpg(p.pid, signal.SIGKILL)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True, help="name:K=V,K=V (empty after ':' for the production settings)")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--tokens", type=int, default=200)
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--out", default="/mnt/barbara/bespoke/bench/hy4/bench_server.jsonl")
    a = ap.parse_args()
    arms = []
    for s in a.arm:
        name, _, kv = s.partition(":")
        arms.append((name, dict(x.split("=", 1) for x in kv.split(",") if x)))
    log = open(a.out, "a")
    res = {n: [] for n, _ in arms}
    cur_pid = [0]
    mon = Monitor(lambda: cur_pid[0], log)
    mon.start()
    for rep in range(a.reps):
        for name, env in arms:
            p, t_load = serve(env, a.port, f"{a.out}.{name}.{rep}.log")
            cur_pid[0] = p.pid
            try:
                for _ in range(a.warm):
                    request(a.port, a.tokens)
                for i in range(a.n):
                    ms, n = request(a.port, a.tokens)
                    res[name].append(ms)
                    log.write(json.dumps({"arm": name, "rep": rep, "req": i, "ms_per_token": ms, "tokens": n, "t": time.time()}) + "\n")
                    log.flush()
                    print(f"{name:12s} rep {rep} req {i:2d}  {ms:6.2f} ms/token", flush=True)
            finally:
                stop(p)
            time.sleep(5)
    mon.stop.set()
    flags = [s for s in mon.samples if s["vm"].get("pgscan_direct", 0) > 100000 or s["load"] > 8 or s["vm"].get("pswpin", 0) > 20000]
    print("\n== summary (ms/token)")
    for name, v in res.items():
        v = sorted(v)
        print(f"{name:12s} n {len(v):3d}  median {statistics.median(v):6.2f}  mean {statistics.mean(v):6.2f}  p90 {v[int(0.9 * (len(v) - 1))]:6.2f}"
              f"  min {v[0]:6.2f}  max {v[-1]:6.2f}")
    print(f"monitor: {len(mon.samples)} samples, {len(flags)} flagged (direct reclaim > 100k pages, load > 8 or swap-in > 20k pages per 5 s)")
    for s in flags[:10]:
        print("  ", time.strftime("%H:%M:%S", time.localtime(s["t"])), s["vm"], f"load {s['load']:.1f}", s["gpu"], s["top"][:2])


if __name__ == "__main__":
    main()
