---
task: NMAX 1024 -> 2048 (single prefill pass up to 2048 rows) on the cherry-inkling2-vulkan engine; determinism verification of multi-pass runs (deep.tokens 13203, long.tokens 3462, fixtures /tmp/t2176.tokens = 2176)
platform: gfx1030 (RX 6900 XT NAVI21, cherry)
stage: refine
state: sync-bound
action: raised RING 1056 -> 2080 (= NMAX + 32) in engine.rs (host-only; every shader already takes RING as a push constant) so a single pass can no longer wrap the sequence ring
compiled: yes
correct: yes
tolerance: 0 (byte comparison of sampled logits, --stride 32)
latency_ms: unknown (verification runs, not a perf attempt)
speedup_vs_baseline: unknown
verifier: forward fixture pairs `--chunk 2048 --stride 32` + cmp (commands in Evidence)
verdict: adopted
---

**Evidence** With RING=1056 and 2048-row passes: identical-config run pairs diverge byte-wise from the first position after the wrapped pass (rel L2 ~4.2 %, top-1 stable). Flip point measured at pass rows > 1024: chunk-1024 pairs deterministic (MMQ and non-MMQ), chunk-1088/1280/1536/2048 pairs nondeterministic; a single 2048-row pass in isolation deterministic (the flake shows in the *next* pass's reads). Block KV recipe, `CHERRY_KV_SEAL_LAG=0` and `CHERRY_NO_CONV_FUSE=1` runs all still nondeterministic; `AUX_SKIP=conv` deterministic (conv state reads the contaminated ring path - red herring, see below). Mechanism: `kv_commit` commits all n rows of a pass in ONE unordered dispatch; a pass longer than RING puts two rows on the same `pos % RING` cell -> last-writer-wins -> the next pass's ring-window reads get whatever the scheduler left. RING was sound under the old NMAX=1024 < 1056; the audit's "RING sized by the SWA window, no change" missed the intra-pass wrap. `k.n + 1024 <= RING` (the no-barrier commit gate) also becomes sound for every legal pass at 2080. Caveat: this card currently hosts other agents' wedging benchmarks; storm-window pairs are confounded (comp-ring TDRs blamed cherry while `/tmp/mmv7_iq4nl_test` / `/tmp/ctrl_p2_test` were hammering). The quiet-window controls (`LONG2048` pair on the RING=2080 build) are recorded in the follow-up line below.

**Why it worked or failed** Ring addressing is `pos % RING` in shader code fed by the pushed RING constant; nothing in the shaders hardcodes 1056, so the invariant "one pass never wraps the ring" is restored by a host constant. The conv-state commit itself is single-writer per span (`i == 0` rows, seq-indexed taps) - the `AUX_SKIP=conv` control isolated a symptom path, not the cause.

**When to apply** any future NMAX bump: require RING > NMAX (and `tail_cap >= tail + lag` independently); re-run the determinism pair recipe: `CHERRY_KV="full=kvarn6:kvarn6,kvarn6:kvarn6,kvarn6:kvarn6,kvarn5:kvarn5,kvarn5:kvarn5,kvarn5:kvarn4,kvarn5:kvarn4,kvarn4:kvarn4;swa=f16:f16" CHERRY_MMQ=1 CHERRY_ATTN_PF_F16=1 cherry-inkling2-vulkan forward <fixture> /tmp/x.bin --chunk 2048 --stride 32` twice + cmp, on a card with no other GPU users.

**When not to apply** never as a shader edit: shaders take RING by push; raising it costs ring VRAM (nres x 40 slots x pair_bytes(RING), ~+80 MiB at 2x capacity) which the page pool self-absorbs (page count shrinks at boot).
