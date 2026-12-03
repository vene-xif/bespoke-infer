# Audit: 4-slot concurrent serving (`--slots 4`) on cherry-inkling2-vulkan

**Date:** 2026-12-02 · **Mode:** strictly read-only source/arithmetic audit. No GPU, process, service, or repo file was touched. No build, benchmark, or live probe was run. The user-supplied boot figure **14,220 / 16,368 MiB at `--slots 2`** is treated as ground truth; all deltas below are derived from the checked-in source and the production bundle in `README.md` / `configs/shell-cherry-inkling2.toml`.

**Context read first:** `kernel-kb/README.md`, `index.md`, `hardware/gfx1030/vram_and_desktop_budget.md`, `deadends.md`; `docs/DESIGN.md` §4/§5.4a; `engine/SPEC.md` (v1.1); `engine/LOG.md` entries touching DSpark/DFlash-2, mmv7 spec exemption, KVarN verification, QSA union, replay-cache pitfalls.

## Executive summary

1. **Batching works, speculation does not.** `serve::worker` admits up to `nres` jobs, packs all decode rows plus one 256-row prefill chunk per waiting sequence into one microbatch, and executes it as a single GPU step. But the drafter is hard-gated to `active.len() == 1`: the second job detaches it, and attach only happens when solo. With `--slots 4`, all concurrent decoding is **plain** decode; DFlash-2's ~+20 % live token rate is lost for the whole multi-slot period.
2. **Prefill is interleaved, not head-of-line blocked**, with a 256-row cap while any slot is decoding. The price is that decode rows and the prefill chunk share one step (`n = 3 + 256`, not 3 separate steps).
3. **Per-slot VRAM increment is exactly 584,261,664 B = 557.195343 MiB.** `--slots 4` adds 1,114.39 MiB over `--slots 2`: **15,334.4 / 16,368 MiB**, leaving 1,033.6 MiB unallocated (649.6 MiB above the bundle's 384 MiB reserve floor). **It fits as-is**, assuming the 14,220 baseline is the comparable measured figure and no other process grows. Batched DFlash-2 would need per-slot drafter rings (+21.914 MiB per added slot) and optional per-slot draft scratch; still fits.
4. **B=4 raises CB-key churn and QSA pressure, but no fundamental replay blocker exists for plain decode.** The killer for batched speculation is QSA: the union path requires all rows from one sequence; a 4-slot verify batch has 32 rows and would overflow the 8-row `sel`/request rings or bypass union entirely. With `--ram-kv`, a batch that loses QSA arming is refused outright.

---

## 1. Scheduler and continuous batching

### 1.1 Admission and tick construction — `src/serve.rs:372-845`

- The worker holds `active: Vec<Active>`; admission loops until `active.len() == o.nres` (`serve.rs:397-427`). `o.nres` is `--slots` passed verbatim by `main.rs:702`. Extra HTTP jobs wait in a `VecDeque`; nothing is dropped except on context/admission failure.
- `Kv` tracks up to `max_seqs = 64` sequences including idle/parked ones (`main.rs:702`). Free slots / pages come from the LRU ladder `evict_one` (`serve.rs:1315-1373`): detach idle resident → park detached pages → park → drop.
- Every tick first collects **all pending decode rows** (`serve.rs:579-588`), one token per sequence. Then it walks active sequences in order and grants **one** prefill chunk each (`serve.rs:589-624`), with:
  - `pf_cap = if decoding > 0 { 256 } else { NMAX }` (`serve.rs:579-580`);
  - `max_chunks = 1` while decoding, 2 otherwise (`serve.rs:591`);
  - a total budget of `min(2*NMAX - decode_rows, pf_cap*2)` — 512 rows when decodes are waiting;
  - special cuts at turn-start checkpoints and a 512-row chunk past `DEEP_PF_FROM = 24576` keys (`serve.rs:41-49`, `603-614`).
- Microbatch packing (`serve.rs:656-709`): one microbatch to start; works are placed in the least-loaded batch that fits `NMAX = 2048` rows, with a strictly increasing batch index for successive chunks of a sequence. `run_many_cands` / `run_many` then submits batches **in order on the single queue** (`engine.rs:7451-7457`). There is no cross-device pipelining (`NMB = 1`).

**Answer:** four decoding slots are **not** serialized into four steps. At steady state they form one `n = 4` decode microbatch (`nb = 4`, `multi = false`, `nrun = 4`) and one GPU step. When a prompt arrives while three slots decode, the tick holds `3` decode rows plus up to `256` prefill rows in **one** batch (typically `n = 259`): continuous batching with bounded decode-latency inflation, not a `wait` policy and not separate prefill/decode steps. If no slot is decoding, a long prompt takes up to `2 × 2048 = 4096` rows per submission in two ordered microbatches. This is the `interleave` side of DESIGN §4.5c with a 256-row cap; the DESIGN's `wait` default was superseded by this implementation.

### 1.2 Consequences at B=4

- Decoding rows from different sequences are contiguous per sequence in the tick block; `write_tick` requires consecutive positions within each run (`engine.rs:4098-4129`), which the packing satisfies.
- `write_tick` dequantizes one embedding row per token on the CPU (`engine.rs:4172-4207`); at B=4 a plain decode tick does 4 `embed_row` calls instead of 1. Small, but on the host path.
- The QSA arming check is **per run, but all-or-nothing for the batch** (`engine.rs:6536-6550`): every run must start at its own `qsa_frontier[res]` and be un-disarmed. One resumed/forked/image slot whose stream is cold disables QSA for all four slots. Under `--ram-kv`, `segment_cb` then bails: `the KV pool is host-resident (L-017 Phase B): only QSA-masked passes may run` (`engine.rs:5985-5987`). With four independently arriving jobs this is much more likely than at `--slots 2`; there is no fallback to a dense host-pool read by design (KB deadend: host u64 page tables wedge the RADV ring).

---

## 2. Speculative decoding (DFlash-2, `--draft-max 7`) with B=4

### 2.1 Current behaviour: disabled as soon as a second job is active

| Location | Gate | Effect |
|---|---|---|
| `serve.rs:439-448` | `keep_on = active.len() == 1 && active[0].spec && cands_ok(...)`; otherwise `spec_off()` | Second admission detaches the drafter and clears every `Active.spec`. |
| `serve.rs:456-501` | attach requires `active.len() == 1 && ...` | No speculation with B>1, ever; only re-attaches after the worker is solo again. |
| `serve.rs:507-569`, `929-1046` | `spec_round` reads `active[0]`, one `res`, one `anchor`, one `w` | One speculative round per tick, one sequence only. |
| `serve.rs:720-738` | `spec_pass = if spec.is_some() && use_cands {1} else {0}`; `debug_assert!` that every row belongs to one `res` | A committed `spec=1` pass has drafter side effects for **one** resident slot. |
| `engine.rs:7638` | `Spec { res, dlen, w, frow, rewind, keep }` — a single struct | Engine tracks exactly one drafter owner (`dseq`/`ddlen` too). |

So with `--slots 4` under live load, every decode is the plain `n=4` path (`spec=0`, `run_many_cands`), and DFlash-2 contributes nothing. Solo jobs still get it (README: ~101.8 tok/s at T=1.0 vs ~84.8 tok/s plain `n=1`), so the aggregate loss depends on how often the server is solo; it is not a per-slot degradation but a **mode switch**.

### 2.2 What must change for batched DFlash-2 (`n = 4*(1+W)` verify)

The bottleneck is not one flag: the drafter has one set of control blocks, scratch planes, KV rings and handoff buffers, and QSA verify has one-sequence-only union. Required changes, in dependency order:

1. **Per-slot drafter state.** `Draft::new` allocates DFlash-2 rings once (`dspark.rs:501-523`: 5 layers × 2 planes × 2112 cells × 1088 B = 22,978,560 B), and `kvk/kvv` address one ring per layer (`dspark.rs:590-597`). Make rings `[nres][5][2][2112][1088]` (or explicit per-slot banks) and add a per-slot selector/attention snapshot + restore path mirroring `drafter_snap/drafter_restore` (`engine.rs:8045-8167`), which currently snapshots one committed prefix and one owner tag. `spec_attach` (`engine.rs:7638`) becomes a table keyed by `res`.
2. **Per-slot control/tick/scratch.** `spec_ctl` (`SPEC_*` 16 words, `dspark.rs:36-54`), `sel_ctl`, `d.dtick`, `d.cur`, `q/k/v/opre/gu/gup/act/hcorr/cand_dev/dids_dev/out_q/hsel/conv_delta` are all single 8-row buffers (`dspark.rs:449-500`). Batched drafting either (a) executes 4 independent draft CBs chained in one submission and uses per-slot BAR control arrays read at replay time, or (b) rewrites `record_dflash2` (`dspark.rs:866-967`) with a `res` grid axis and 4× scratch. Option (a) is cheaper to land but still serializes the draft compute; option (b) is the actual batched drafter. `write_draft_ctl` (`engine.rs:7954-7983`) must write `[res]` arrays; frozen-push replay means **all** varying values must live in BAR/tick, never in recorded pushes (KB deadend 2026-12-01 "QSA block cache engine wiring").
3. **Per-slot tap capture and conv rewind.** Target taps are `[4][NMAX][D]` shared (`dspark.rs:451`), copied from the one attached `res` before each speculative pass (`engine.rs:6190-6230`); `spec=1` committed passes must capture taps for 4 slots in one microbatch. `conv_rewind.comp` reads one `SPEC_SLOT` word and one `keep` (`dspark.rs:600-605`, `engine.rs:7908-7917`); `conv_hist` is already `[48][nres][11][CONV_C]` (`dspark.rs:454`), so the shader/ctl need per-slot flags, not new memory. `Spec.rewind/keep` become per-slot.
4. **Batched verify.** `spec_round` (`serve.rs:929-990`) must build rows grouped by `res` with consecutive positions (`1+W` per slot), `outs = 4*(1+W) <= NOUT=64` (W=7 → 32, fits). `spec=2` verify uses the exact row count, not a power-of-two bucket (`engine.rs:4141`, `5973`), so W=7 across 4 slots is a new `n=32` CB; warmup (`serve.rs:342-364`) only records `n=2..8`, so expect cold-record latency on first use. Verify must keep the per-row ungrouped expert kernel (KB deadend: grouped mmv7 on spec rows flips greedy tokens; `mmv7-moe-spec-verify-exemption`), and `spec_rows_cap` (`engine.rs:7736-7744`) must be evaluated **per slot** (take the minimum W across the 4 slots so no verify row crosses another slot's KVarN seal tile).
5. **Per-slot accept/final-token handoff.** `mb[0].hand` is one 16-word BAR block, and `spec_round_begin/end` write/check one sequence counter (`engine.rs:7823-7824`, `7873-7888`). Need `hand[4]` (or one row per slot) and per-slot acceptance/bonus draws: `set_draft_sampling` currently stores one temperature + 7 uniforms (`engine.rs:7493-7499`), but DFlash-2's sampler needs 4 distinct uniform streams. `d.dids`/`cand_rb`/`out_q_rb` need 4 row-blocks.
6. **QSA verify gather — the hard part.** `plan_batch` enables D-UNION only when `same_seq` is true (`engine.rs:6564-6586`). A 4-slot verify batch has `same_seq = false` and `n = 4*(1+W)` up to 32: union is off, while `sel[]`/request rings are sized for **8 rows** (`qsa.rs:221-229`, `engine.rs:6568-6573`) and `qsa_chain` is still on for deep slots. In release this overruns the 8-row selection rings; in debug the assertion fires. With `--ram-kv`, falling back to "QSA off" is not an option (`engine.rs:5985`). Required: per-run union metadata (4 × row-mask/4-bit membership), per-run `uhead`/`sel` rings, a gather grid indexed by `(run, entry)`, and `qsa_union_cap` sizing for 4×8 rows rather than 8 (`engine.rs:1188-1190`, `qsa.rs:45-51`). Do **not** reuse one slot's `sel[]` for another — KB deadend 2026-11-28: 8/12 greedy mismatches, max |dlogit| 9.30. Do **not** serially scan the 65,536-block bitmap — KB deadend: union 21.16 ms/round, 1.53× slower overall.
7. **Bookkeeping.** `serve::spec_round` emits accepted tokens into one `Active`; `spec_after_round` (`engine.rs:7679-7720`) advances one `sp.dlen`, one seal frontier and one QSA frontier. All become per-slot vectors; `spec_note_pass_batch` (`engine.rs:7668-7674`) must distribute rows by run, not add all rows to the sole owner. `finish_done` (`serve.rs:1056-1082`) spec-off/snapshots one job at a time; the single in-flight `pending_dsnap` slot must become a small per-slot queue if multiple jobs finish together.
8. **Sampling semantics.** `cands_ok` is per job (`serve.rs:851-862`): a logprobs/constrained request in the 4-slot batch forces `use_cands = false` for the whole tick; `spec=1` cannot run without candidates (`engine.rs:721-726` detaches). Batched speculation therefore needs either per-row full-logits + spec side passes or a policy that excludes such jobs from spec batches.

**Verdict:** speculation is *not* merely slower at B=4 — it is **off**. Enabling it is a substantial engine + shader change (per-slot drafter rings/ctl/taps/handoff, per-run QSA union, KVarN cap per slot), not a scheduler tweak. A pragmatic intermediate is "batch plain decode for 4 slots when ≥2 jobs active; spec only when solo" (current behavior), accepting the loss documented above.

---

## 3. Exact VRAM / host-RAM budget

### 3.1 Bundle parameters used (production config)

`--ctx 262144`, `--ram-kv`, `--qsa`, `--kv kvarn_hi` (8 KVarN full slots: kvarn6×3, kvarn5×3, kvarn4×2; `swa=f16:f16`), `--draft` DFlash-2 IQ4_NL-dyn-lite, `--draft-max 7`, `CHERRY_RESERVE_MIB=384` (`README.md:7-59`, `configs/shell-cherry-inkling2.toml`). `CHERRY_QSA_CACHE_MIB` default 256 (`qsa.rs:328-340`). `RING=2080`, `PAGE=256`, `MAXPAGES=2048`, `CONV_C=6656`, `NMAX=2048`, `NOUT=64` (`engine.rs:1149-1207`).

KVarN recipe ⇒ `tail = 2304`, `tail_cap = 128 + ceil((2304+144)/128)*128 = 2688`, `ntslots() = 8`, `pair_bytes(RING) = 2080*8*(256+256) = 8,519,680 B` (f16 SWA planes, no scale region).

### 3.2 Exact per-slot VRAM increments

Every allocation below is literally multiplied by `nres` in `Card::new` / `Draft::new` / `Qsa::new`:

| Buffer | Formula per added slot | Bytes | MiB |
|---|---|---:|---:|
| SWA rings (`engine.rs:2244`) | `40 * pair_bytes(RING)` = `40 * 8,519,680` | 340,787,200 | 325.000000 |
| KVarN bf16 tail (`engine.rs:2247-2248`) | `8 * 2 * 2688 * 2048` | 88,080,384 | 84.000000 |
| Target conv state (`engine.rs:2249`) | `48 * 3 * 6656 * 4` | 3,833,856 | 3.656250 |
| Page table (`engine.rs:2250`) | `MAXPAGES * 4` | 8,192 | 0.007812 |
| Sealed frontier (`engine.rs:2252`) | `8 * 4` | 32 | 0.000031 |
| QSA block keys `kc` (`qsa.rs:217`) | `8 * 65536 * 128 * 2` | 134,217,728 | 128.000000 |
| QSA hidden tail `kt` (`qsa.rs:218`) | `8 * 16 * 2304 * 4` | 1,179,648 | 1.125000 |
| QSA key partials `kps` (`qsa.rs:228`) | `8 * 64 * 8 * 128 * 4` | 2,097,152 | 2.000000 |
| DSpark conv-rollback history (`dspark.rs:454`) | `48 * 11 * 6656 * 4` | 14,057,472 | 13.406250 |
| **Total per slot** | | **584,261,664** | **557.195343** |

Not per-slot (fixed at boot): DFlash-2 rings `5*2*2112*1088 = 22,978,560 B = 21.914063 MiB` (`dspark.rs:517-523`); QSA block VRAM cache ~**256.06 MiB** (2,046 sets × 8 ways × 16 KiB payload; `qsa.rs:107-119`, `234-273`); QSA indexer weights 23,601,280 B, `qi` 4 MiB, `score` 16 MiB, `sel` 128 KiB, `uhead` 66,664 B; model weights, all NMAX-sized scratch (`part` 256 MiB, `xq2` 23,003,200 B, `logits_dev`/`logits` 2 × 49.1 MiB, etc.), BAR, readback and CB caches.

**Increment from 2 → 4 slots:** `2 × 557.195343 = 1,114.390686 MiB`.

| | MiB |
|---|---:|
| Measured at `--slots 2` (user) | 14,220.0 |
| + 2 resident slots | +1,114.4 |
| **Projected at `--slots 4`** | **15,334.4** |
| Device total | 16,368.0 |
| Free VRAM | **1,033.6** |
| Required non-engine reserve | 384 |
| Headroom above reserve | **649.6** |

**Does `--slots 4` fit now? Yes, with ~1.0 GiB to spare** (~650 MiB above the configured 384 MiB reserve). Caveats: (a) the 14,220 baseline must include the same desktop/driver state used at 4 slots; (b) `amdgpu` evicts to GTT silently on overcommit, so verify with the boot line + `mem_info_vram_used`, not sysfs alone (KB hardware file); (c) the arithmetic assumes the *current* code's QSA cache stays at 256 MiB and no shader-side per-slot additions are made.

**If batched DFlash-2 is implemented:** add 21.914 MiB per additional slot for replicated rings (2 extra slots → +43.83 MiB; 4 slots total → +65.74 MiB versus today's one global ring set), plus a few MiB of per-slot 8-row draft scratch / handoff / QSA union rings. Projected ~15,378–15,410 MiB: still fits. If the QSA cache is doubled to keep hit rate across 4× `slot_id` keys (line key is `res*8+layer`, `qsa.rs:77-83`), add ~256 MiB → ~15,634–15,666 MiB, still under 16,368 but only ~700 MiB above reserve.

### 3.3 Host RAM

- Page bytes for the production recipe: `kvarn6` plane `16*(2048*6+1024)=212,992`; `kvarn5` 180,224; `kvarn4` 147,456; 3+3+2 pairs with 16-B alignment → **2,949,120 B = 2.8125 MiB/page** (`engine.rs:1268-1274`, `1482-1490`).
- Under `--ram-kv`, `npages = max(fit, 1280, ctx_pages)` where `fit = (total - non_engine - ours)/page_bytes` (`engine.rs:2416-2427`). The 1280-page floor is 3,600 MiB pinned host for full 262,144-token context + 256-page headroom; the 4,096 host page slots are allocated lazily (`kv.rs:84-86`, `303-320`) with a maximum of **11,520 MiB** pinned for parked pages.
- Adding two resident slots reduces `fit` by `1,114.39 MiB / 2.8125 MiB ≈ 335 pages` (~942 MiB of pinned host pool if `fit` was above the floor). If `fit` at slots 2 was below ~1,615 pages, slots 4 lands on the 1280-page floor and the host pool stops shrinking further.
- Pageable state budget: `state_cap = max(4 GiB, state_slots * 200 MiB) = 6,400 MiB` with `--state-slots 32` (`kv.rs:290-300`). Untrimmed device footprint per slot is **432,701,472 B = 412.656 MiB** (`engine.rs:8172-8175`), but snapshots are window-trimmed to the live SWA window, 3.66 MiB conv, and live tail cells (`engine.rs:8237-8347`): at depth ≥1024 the SWA part is ~325 MiB of the 412 MiB. A QSA stream snapshot adds 128 MiB `kc` + 1.125 MiB `kt` per sequence (`engine.rs:6732-6745`). Four busy sequences therefore need four such host snapshots for fork/park, which is the real host-RAM scaling driver, not the shared KV pool.
- Staging: `state_stage()` is a **single grow-only readback buffer** shared by all state moves (`engine.rs:1950`, `8177-8191`); four simultaneous park/checkpoint operations serialize through it.

### 3.4 Exact trims if headroom is needed

| Trim | VRAM saved | Cost / constraint |
|---|---:|---|
| `CHERRY_QSA_CACHE_MIB=256 → 128` | ~128 MiB (geometry: sets 2046 → 1023) | Fewer cached host-pool K/V blocks; more PCIe gathers; must be A/B'd (KB rejects row-order-only fixes). |
| `--ctx 262144 → 131072` | 64 MiB **per slot** (kc = `ctx*512` B) → 128 MiB over two added slots | Halves advertised context; also halves pinned host pool (1,800 MiB) and QSA `kt`/snapshot needs. Not free if 256k is required. |
| `CHERRY_RESERVE_MIB=384 → 256` | 128 MiB of *accounting* headroom | With `--ram-kv` the pool is host-resident, so this mostly grows `fit`/host pages, not measured VRAM. Desktop reserve rule in SPEC D1 says 768 is the original floor; 384 is already an owner-approved QSA/drafter exception. Do not go below 256 without desktop testing. |
| `--no-draft` / `CHERRY_NO_SPEC=1` | ~346 MiB drafter weights + 21.9 MiB rings + 13.4 MiB/slot conv history + few MiB scratch | Disables the entire DFlash-2 win; last resort. |
| `CHERRY_QSA_CACHE_MIB=0` | ~256 MiB | Only with `--ram-kv` it removes the cache; host-pool decode bandwidth collapses at depth. Needs new measurement. |

The KV recipe is already the cheapest 8-slot layer plan; switching to `k8v8` would enlarge host pages (not VRAM, since the pool is in RAM) but the f16 tail/rings are unchanged. Do not try a dual-layout weight repack: KB records a 3.2 GiB/layer VRAM blow-up from that path.

---

## 4. Host/CPU and CB-replay bottlenecks at B=4

### 4.1 Command-buffer replay cache

`Card::cache` key (`engine.rs:6024-6026`) is `(m, nb, ob, multi, cands, spec, shallow, sparse, qsa, qsa_chain, dump; pfz, qsa_union, qsa_union8, dev, arms, runs1, rewind_armed, nrun_key; nchf_key, nchs_key)`.

- **Hit behaviour:** `nb = next_power_of_two(n)` for `spec != 2` (`engine.rs:5973`), so plain decode buckets are n=1,2,4,8 and n=3/5/6/7 share 4/8. Absolute position is not in the key; it rides the tick block (`write_tick`, `engine.rs:4095-4171`), so a replayed CB is valid at a different depth as long as `shallow` and the chunk-count bits match. Batch **composition** changes `maxkeys`, but only through those derived booleans/chunk counts — mostly a hit.
- **New keys at B=4:** four-slot decode is `(nb=4, multi=false, runs1=false, nrun=4)` versus solo `(1, true, true, 1)`. `nrun_key = 4` is added whenever `conv_rungrid()` (default ON, `engine.rs:114-130`) and `nrun <= 64`, even though the conv run-grid arm prefill-only; keys for `nrun=4` are new unless a 4-sequence tick has been warmed. `warmup` (`serve.rs:261-364`) uses at most two sequences and only n=1/2/4/8 decode buckets, so **B=4 multi-sequence CBs are recorded on first use** (one-time latency, plus shader/tune compilation if arms differ).
- **Variable n 1..32:** solo decode n=1; 4-slot decode n=4; solo verify n=2..8 (warmed); 4-slot verify n=8,12,16,20,24,28,32 (not warmed; `spec=2` uses exact `n`, so each width is a distinct key). Mixed prefill+decode ticks add more `(nb, ob, multi, pfz, nchf/nchs)` combinations — `n=259` with three decodes and one 256-row chunk is a new bucket. Under `--ram-kv`, `dev=false` for plain ticks but `dev=true` for handoff verify, doubling some keys.
- **Frozen pushes rule:** all per-tick values (row descriptors, page tables, positions, QSA epoch/clock, conv rewind slot/keep) are in the tick/BAR blocks; the recorded dispatches read them live. This is why replay works at all. Any new batched-spec parameter must follow that rule (KB deadend 2026-12-01: a push-constant QSA cache handle was silently frozen on replay).
- **A/B trap:** in-process env sweeps without `AUX_NO_REPLAY=1` replay the first arm's CB (KB deadend 2026-11-27). Any B=4 tuning must use fresh processes or `AUX_NO_REPLAY=1` / `AUX_PROF=1`.

### 4.2 QSA union cap and CPU/indexer overhead

- `qsa_union_cap(kblk=512, qw=1024) = ceil((8*512+64)/32) + ceil((1024+31)/512) = 130 + 3 = 133` gather chunks (`engine.rs:1188-1190`); the same stride pins `uhead` (`qsa.rs:45-51`) and the PART_BYTES guard (`engine.rs:6574-6576`). With 8 rows the union path reads each selected K/V once for all rows (`attn_qsa_u`); at B=4 plain decode `same_seq=false` so union is off and each slot pays its own gather. At B=4 *verify*, the 8-row cap is exceeded (32 rows) and the union predicate fails entirely — see §2.2 item 6.
- The QSA indexers are GPU work (`qsa_q` 512×2304 f16 GEMV per indexer, `qsa_score` per 4-token block, `qsa_sel` histogram, `qsa_cache_enq/fill`); KB deadends reject both a 32-lane/one-WG-per-indexer layout (13.36 ms/step) and a serial 65,536-block capacity scan (21.16 ms/round). Four slots multiply the per-row indexer cost; without a per-run union, gather traffic multiplies too.
- The QSA block VRAM cache is **shared** across all resident slots (`slot_id = res*8+layer`, `qsa.rs:77-83`). Four slot_id spaces contend for 2,046 sets; same `cache_mib` means roughly one quarter the per-slot coverage. `qepoch` is a `Vec<Cell>` indexed by res (`engine.rs:2481`); four epochs wrap independently, and a wrap zeros the whole cache tag pool (`engine.rs:4070-4090`), so more slots mean more global invalidations.
- Host-side per tick: 4 embedding rows dequantized (`engine.rs:4172-4207`), 4 candidate rows sampled (`serve.rs:822-839`), 4 tick-row descriptors written. Modest versus GPU time but not zero; the DFlash-2 handoff path deliberately sets `dev_emb=true` to avoid embedding readback (`engine.rs:7828`).

### 4.3 Host-RAM KV page fault / DMA contention

- With `--ram-kv`, the entire 3,600 MiB (1280-page) pool is pinned host memory (`engine.rs:2442-2453`); QSA gather dispatches read it over PCIe on every decode step. Four concurrent gathers from four different frontier positions defeat the L2 reuse that made the 8-row D-UNION worthwhile (KB: grid-order-only row reuse gained ~2 %, i.e. noise; sharing selections broke correctness).
- `reserve_or_park` (`serve.rs:1377-1388`) is called per work before the tick; with four active sequences and 1280 host pool pages, a long prompt can push the ladder into `park_detached`/`park`, issuing device→host page DMA plus QSA stream copy (`engine.rs:6732-6769`). Those copies use the one `state_stage` readback buffer (`engine.rs:8199`) and the same compute queue, so they contend with decode steps.
- End-of-turn drafter snapshots are limited to one in-flight `PendingSnap` (`serve.rs:66-92`, `380-383`); with four jobs finishing near each other, snapshots serialize and can delay the next attach. Snapshot staging is a grow-only host arena (`engine.rs:8101-8147`).
- Worst-case interaction: one slot's QSA stream disarmed (checkpoint rollback / image turn / dense fallback) makes the **whole** B=4 tick lose QSA, which under `--ram-kv` aborts the tick (`engine.rs:5985-5987`). This is the most likely B=4 host-pool failure mode and should be tested before any throughput work.

---

## 5. Recommended sequence

1. **Verify the baseline at B=4** without changing code: boot `--slots 4` with the exact bundle, capture the `[serve] N KV pages ...` line and `mem_info_vram_used`; run a 4-client tick with mixed depths. Expect the 15,334 MiB arithmetic and watch for the host-pool QSA refusal in §1.2. No GPU work was done in this audit.
2. **If plain B=4 throughput is acceptable**, leave speculation solo-only; the current gates are deliberate and the batched path is a large shader project. Record the decision as a LOG entry with measured 2-slot vs 4-slot wall tok/s.
3. **If batched DFlash-2 is required**, land the eight changes in §2.2 in this order: per-slot state/rings/ctl (memory) → per-run QSA union rings (correctness) → batched verify + per-slot accept/seal (oracle) → handoff/sampling → warmup CB keys → benchmarks. Gate each on `spec-check --widths 0,1,2,3,4,7` plus a new 4-slot `spec-mt`-style mixed-depth check; bit-losslessness is non-negotiable (DESIGN §4.3 / SPEC correctness).
4. **Memory trims** only if measured VRAM exceeds ~15,800 MiB: cached geometry first (`CHERRY_QSA_CACHE_MIB=128`), then `--ctx`, never the desktop reserve below 256 MiB without a desktop-usability check.

## Verification status

Static source audit plus exact byte arithmetic only. No GPU command, benchmark, service action, build, test, or repository edit was performed. All line numbers refer to the checked-in files at the time of the audit (`src/serve.rs`, `src/main.rs`, `engine/src/{engine,dspark,qsa,kv}.rs`, `README.md`, `engine/SPEC.md`, `engine/LOG.md`, and `kernel-kb/`). Claims about runtime tok/s, CB hit rates and QSA cache hit rates are identified as expectations from the cited code/KB measurements, not new measurements.
