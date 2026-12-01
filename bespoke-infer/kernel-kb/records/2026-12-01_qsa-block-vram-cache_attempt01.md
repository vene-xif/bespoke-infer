---
task: QSA attention gather L2 - GPU-resident block VRAM cache over the host KV pool (cherry-inkling2-vulkan,
  --qsa --ram-kv): 4-token block cells, K+V, per-line key (slot_id = res*8 + layer, block b); one 8-way
  set-associative pool, line = 8 kvh x 4 tok x 128 dim x (K|V) x f16 = 16 KiB + 16 B meta; formats served:
  block q8_0/q4_0/q5_0/q6_0 (dequant) and KVarN4..10 (code+axis dequant) -> uniform unpacked f16 payload;
  consumers attn_qsa.comp / attn_qsa_u.comp phase 1 (K) + phase 2 (V); CHERRY_QSA_CACHE_MIB default 256.
platform: gfx1030
stage: refine
state: unknown (no GPU run authorized - host PCIe re-read of the K=1024 window per step was the hypothesis,
  the A/B that measures the new bottleneck is the owner's first gate)
action: added qsa_cache_enq.comp + qsa_cache_fill.comp + qsa_cache.glsl and QCACHE hit branches in
  attn_qsa / attn_qsa_u; host: QCache buffers sized from the MiB budget, per-res epoch in RowDesc word 8,
  bump on every slot/page/frontier lifecycle change, two dispatched per visit (sel-walk -> per-set fill).
compiled: yes
correct: unknown (fixtures qsa-cache-miss / qsa-cache-collide written and compiling; GPU parity + counter
  expectations are the owner-run gate)
tolerance: rel 1e-3 (m, l) and 2e-3 (acc rel) vs the exact dequant reference - same floors as L-020a4 qsa_case
latency_ms: unknown (not measured - no GPU run authorized)
speedup_vs_baseline: unknown (capacity math only: 256 MiB -> 2046 sets x 8 ways = 16368 lines x 16.4 KiB
  line cost; one K=1024 layer-res reads 256 K-blocks + ~256 window blocks, so ~3.2x the K=1024 working set
  of one layer fits; the win to measure is the removed ~4 MB/visit host-pool read at --ram-kv decode)
verifier: engine selftest filters `qsa-cache-miss` and `qsa-cache-collide` (spec 7.2 matrix); A/B protocol:
  `AUX_NO_REPLAY=1 AUX_PROF=1 cherry-inkling2 serve --qsa --ram-kv --steps 64 --warm 8` at
  CHERRY_QSA_CACHE_MIB 0 / 128 / 256, >= 5 runs each, plus the off-mode byte-equivalence run (spec 7.2.1)
verdict: inconclusive
---

**Evidence.** `glslc -O --target-env=vulkan1.3 + spirv-val --scalar-block-layout` green for
`qsa_cache_enq.comp`, `qsa_cache_fill.comp`, `attn_qsa.comp`, `attn_qsa_u.comp` (all 4); `cargo build
--release -p cherry-inkling2-vulkan` 0 warnings; CPU unit tests pin the geometry (`qc_geometry`:
256 MiB -> 2046 sets, line 16400 B incl. meta) and the tag hash mirror (`qc_hash(0,0)=0`,
`qc_hash(57,40)=0xa65f5a55`, per-set spread of consecutive blocks 448..576/1024 over 4 sets). The two
fixtures emulate the exact GPU-side counter sequence on the CPU (ascending request order, stamp LRU,
9th-distinct-miss overflow drop) and assert it word-for-word against a 8-set x 8-way fixture cache.

**Why it works or failed (design mechanics, no GPU result yet).**
The cache serves the *unpacked f16* form, not the native cell: one layout for every quant format means the
attention hit branch is the tail-row reader (16 B per lane, no format decode on the hot side), and the
dequant cost moves to the fill, which runs once per eviction rather than once per step. The pool is static
between the enq and fill dispatches and the attn dispatch that follows, so a filled line is visible to the
same visit's attention through one `memoryBarrierBuffer` + release/acquire on the per-set chain head
(spec finding 7: the barrier publishes the payload stores *before* the release-mode head
`atomicExchange`, GU32 device scope, the in-tree `router_fused` precedent; fill is the single writer per
set per dispatch). Liveness is an epoch equality test against RowDesc word 8 of the tick block - never
push constants (recorded decode CBs replay frozen pushes, so any per-visit value pushed would be stale on
replay); bumps ride the shared `Rc<QsaEpoch>` cells through every lifecycle site (slot recycle, attach /
detach, park, truncate, state restore, rollback rewind, disarm, bench preseal). Guard asymmetry
(enq excludes tile-0 for KVarN via the spec constant, attn excludes `b < 32`) is safe because tags are
self-authoritative: never-requested blocks simply miss.

**When to apply.** Any host-pool (PCIe) backing store under a repeated strided read set: cache the
unpacked form (a hit must cost the *reader's* load, not a second decode), key by (owner, block) with an
epoch word that lives in a GPU-visible per-tick block, keep every per-visit parameter out of pushes that
get recorded/replayed, and make the miss path exactly the old path (fail-open) so correctness never rides
on the cache.

**When not to apply.** Working sets that fit in VRAM natively (a VRAM pool already pays this - the cache
boots only with `--ram-kv`); streams with a low block-reuse rate (fork-heavy or short decode: the
capacity is spent without hits, so measure `key hit %` from the probe's `qsa-cache:` line before sizing);
formats whose native form is *smaller to read than the f16 expansion is to refill* - the KVarN variants
were checked against this: caching native KVarN codes saves 2x bytes but re-pays the ~2.7x read
amplification (L-040) on every hit, which is exactly the cost just removed, so the f16 payload wins there
too (see deadends).
