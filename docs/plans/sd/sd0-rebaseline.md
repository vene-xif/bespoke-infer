# SD0 · Re-baseline with Strata on its bf16 PLE table, direct reads

**Why.** Every head-to-head so far ran Strata with `--ple-gguf` = shard 4 of the UD GGUF (`per_layer_token_embd.weight`,
IQ4_NL, 28.8 GB). generate.cpp:5055-5180 opens it through `ple_table.open(o.ple_gguf, …, pio)`; with `--ple-io` unset
the table stayed in the page cache of this 128 GB box. Our table is lossless and read from disk (owner rule).

**Done (2026-11-18).**
- `ple-bf16.gguf` (102,400,491,840 B; one tensor, `per_layer_token_embd.weight` type 30 = BF16, header parsed) copied from
  /mnt/chonker/projects/Strata-data/ple/ to /mnt/barbara/bespoke/models/strata-ple/ (the drive of our ngram-pg.bin).
- parity/wrap/strata-ud3xxs.json and strata-dtime-ud3xxs.json: `--ple-gguf` → that file, `--ple-io direct` added
  (Strata's PleReader, O_DIRECT; DETAILS.md "--ple-io direct"). Backups *.bak-1118. Shard 4 held only the PLE tensor, so
  nothing else Strata loads changes. The wrapper's env keeps `STRATA_ROUTE_TAIL_SKIP=0` (output-changing; SD1 notes it).

**Steps.**
1. Confirm the copy (size; `cmp` of 64 random 1 MiB ranges against the source), then one Strata start: its log must
   show "PLE on, table 320001536 rows of …/strata-ple/ple-bf16.gguf" and the direct-read probe line.
2. Gate h2h: `tools/depth.sh` interleaved, seeds 11 / 22 × 2, POINTS=8k,32k, both engines (as L-189 / L-190).
3. pf32k node trace of Strata (NSYS=node CAPTURE=pf32k) and its STRATA_DECODE_TIMING line at 32k (strata-dtime config):
   the per-layer and per-kernel numbers SD1-SD8 use, re-taken under equal PLE conditions.
4. LOG entry + WORKPLAN §P standing line with the new numbers; re-rank SD1-SD8 if they moved.

**Gate.** None (measurement). Done when the new baseline table is in LOG / WORKPLAN.
