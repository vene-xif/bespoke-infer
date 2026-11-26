#!/usr/bin/env python3
"""Emit the Step-3 one-slot-at-a-time sweep lines for sweep.sh from the winning rot per
format (Step 2) and the non-dominated candidate set C.

usage: gen_sens_sweep.py --cands q8_0:1,q6_0:1,... [--slots 8]
lines: sens.s<slot><side>.<fmt> full=<...>;swa=bf16:bf16 <rot> 0 long 64
"""
import argparse, sys
sys.path.insert(0, __import__("pathlib").Path(__file__).parent.as_posix())

BF = "bf16:bf16"

def full_spec(slot, k, v):
    pairs = [BF] * 8
    pairs[slot] = f"{k}:{v}"
    return "full=" + ",".join(pairs) + ";swa=bf16:bf16"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", required=True)  # fmt:rot,...
    a = ap.parse_args()
    cands = []
    for c in a.cands.split(","):
        f, r = c.rsplit(":", 1)
        cands.append((f, int(r)))
    for f, rot in cands:
        for slot in range(8):
            print(f"sens.s{slot}k.{f} {full_spec(slot, f, 'bf16')} {rot} 0 long 64")
            print(f"sens.s{slot}v.{f} {full_spec(slot, 'bf16', f)} {rot} 0 long 64")
    for f, rot in cands:
        print(f"sens.swak.{f} full={BF};swa={f}:bf16 {rot} 0 long 64")
        print(f"sens.swav.{f} full={BF};swa=bf16:{f} {rot} 0 long 64")

if __name__ == "__main__":
    main()
