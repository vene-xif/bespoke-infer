---
task: attn_pf.comp prefill attention (48 layers, 8 KV heads, 128 dims) on block-32 KV slots (q6_0/q5_0/q4_1, p0 recipe) at 48k-131k keys, plus serve.rs prefill chunk sizing
platform: gfx1030 (RX 6900 XT, RADV, 10 s amdgpu compute-ring TDR)
stage: refine
state: launch-bound (one unsplit key scan crosses the compute-ring job timeout; not a memory-bandwidth limit)
action: cap serve prefill chunks at 512 rows past a 32768-token KV frontier (1024 below it) and split attn_pf's full-attention key range over grid.z = attn_chunk(...).1 for block-32 formats past 49152 keys, keeping SWA visits unsplit and all gz values in the replay key
compiled: yes
correct: yes
tolerance: 32k forward logits bit-identical (max |dlogit| = 0.0 over 200,058 f32); selftest --filter kv 0 FAIL
latency_ms: live 106,861-token single-shot HTTP prefill 164,876 ms (648.1 tok/s) with HTTP 200; 31,707-token prefill 43,003 ms (737.3 tok/s); offline 32,800-token forward 54.11 s engine wall
speedup_vs_baseline: baseline (live 100k-131k HTTP) dies with a device loss at ~95-103 s, so no finite speedup; offline 32k unchanged (54.28 -> 54.11 s)
verifier: cargo build --release -p cherry-inkling2-vulkan -p bespoke-shell; selftest --filter kv; forward g2/deep32768.tokens --chunk 512 --last-only vs pre-change binary; single-shot POST http://127.0.0.1:8088/v1/chat/completions at 31.7k / 106.9k prompt tokens; journalctl -b -k TDR count; tools/e2e_stress.py --only 11
verdict: adopted
---

## Evidence

- Pre-change: with `pf_cap = NMAX` (1024 rows), offline `forward --chunk 1024` is clean at 32k (44.07 s)
  and 49k (72.82 s), then dies with `ring comp_1.2.0 timeout` / device lost at 56k and 65k; live HTTP at
  100k-131k wedges at ~95-103 s. `forward --chunk 512` had already completed 131k with 0 device losses.
- After: live 31,707-token prompt HTTP 200 in 43.8 s wall (engine 43,003 ms = 737.3 tok/s); live
  **106,861-token** single-shot prompt HTTP 200 in 165.5 s wall (engine 164,876 ms = 648.1 tok/s),
  coherent answer naming the needle from the prompt; 0 `amdgpu ... timeout` lines in journal and 0
  device-loss lines in the core log across both gates; `e2e_stress.py --only 11` 10 PASS / 0 FAIL.
- 32k parity: `forward --chunk 512 --last-only` before/after = 54.28 / 54.11 s engine wall,
  200,058 f32 logits **bit-identical**. `selftest --filter kv` exit 0, 0 FAIL (attn_pf KVarN
  fmt 12/14/15/16/18 all 0 mismatches). Full selftest has 0 FAIL lines but exits 1 at an unrelated
  final engine boot because the same process still holds ~4.3 GiB of earlier fixtures.
- `PART_BYTES` check: `nch_max = 64 MiB/(n*8*392*4)` = 10 at n=512 and 5 at n=1024; worst 512-row
  partial footprint 512*8*10*392*4 = 64,225,280 B < 67,108,864 B.

## Why it worked or failed

A single workgroup's serial key scan is the unit the ring timeout measures. Splitting the key range into
`ck`-sized windows across grid.z bounds each dispatch; `attn_merge` already folds per-chunk partials.
The threshold matters: an unconditional split changed 2k-token logits by up to 2.5 (partial merge order)
and a sliding-window split is outright wrong because rows in one prefill batch have different `lo`
values while z-windows start at the segment's `klo` — slot z then no longer corresponds to merge's
per-row chunk z. Gating at 48k keeps every <=32k kernel byte-identical and only changes the path that
otherwise dies. KVarN keeps its L-020a split; its tile-axis LDS staging stays `kvn_fmt`-gated.

## When to apply

Any attention kernel whose per-item scan grows with context depth and whose single dispatch can exceed
the GPU's job timeout: bound the scan with the existing chunk/partial machinery, and bound the partial
buffer with an explicit byte budget. Bound the switch by the *measured* onset of the timeout when the
unsplit path is still exact below it.

## When not to apply

Do not split a key range whose lower bound is per-row (sliding-window visits with `lo != klo`): the
partial-slot index would no longer match the merge's per-row chunk index. Do not turn on a split in a
numerical-parity path unless the change in accumulation order is accepted by the oracle. Do not raise
the serve prefill batch beyond the shape proven clean at the deepest supported context.
