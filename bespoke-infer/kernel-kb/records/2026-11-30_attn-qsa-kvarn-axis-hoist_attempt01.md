---
task: attn_qsa / attn_qsa_u KVarN tile decode (gather attention over sel[] blocks + exact window,
Inkling 2 Mini, gfx1030) - hoist the per-tile axes out of the 16-iteration dim loop (phase 1 Ck
gauge + cb, phase 3 Cv reload-on-tile-change); bit-identical variant of the L-018/L-020a2 hoist
platform: gfx1030
stage: refine
state: memory-bound (L2/PCIe: axis refetch per key overflows the 4 MiB L2 on the host-pool gather)
action: phase 1 - the tile axis base cb and the row's Ck gauge are per-KEY constants that
kvn_row8 refetched inside every iteration of the 16-iteration l loop (16x per key); load once per
key, keep the dim-specific Ak/Bk slices (kvn_kaxes8) per-l, dequant through kvn_unpack8 with
exactly kvn_row8's arguments. Phase 3 - the V thread owns dims 8l..8l+7 across the stride-16 key
walk, so hold the tile's Cv slice (half its axis block) in two vec4 registers and reload only when
VAD (tile address) changes (attn3's cvc/prev_vd pattern), instead of kvn_row8's per-key refetch.
compiled: yes (glslc -O --target-env=vulkan1.3 + spirv-val --scalar-block-layout, both shaders)
correct: unknown - bit-identical BY CONSTRUCTION (identical loaded values, identical per-key
arithmetic: v = Ck*(Ak*q+Bk) / v[e] = Cv[e]*(Av*q[e]+Bv), same dot order, same accumulation);
GPU gate pending: selftest --filter kv + spec-check ref/long W=0,1,3 + QSA KL arms must be
byte/KL-identical to the pre-hoist attn_qsa
tolerance: n/a (bit-parity by construction; no tolerance introduced)
latency_ms: unknown - zero-GPU task (no measurement allowed); expected win: axis refetch volume
~8 MiB -> <1 MiB per visit at K=1024 + QW=1024 (per-key axis reads -> per-tile), removing the
~4 MiB L2 overflow that re-reads the pinned host pool over PCIe
speedup_vs_baseline: unknown (pending GPU A/B, attn_qsa ms/step at 32k/131k --ram-kv K=1024)
verifier: glslc/spirv-val + cargo build -p cherry-inkling2-vulkan (0 warnings) + cargo test (all
green, zero-GPU portion); GPU: cherry-inkling2 selftest --filter kv, sparse-probe dense,qsa KL
---

**Evidence.** glslc/spirv-val green for attn_qsa.comp and attn_qsa_u.comp; cargo release build 0
warnings; cargo test all green (engine 14 tests). The hoist moves loads only: phase 1 calls
kvn_kaxes8 + kvn_codes8 + kvn_unpack8 directly with the same arguments kvn_row8 used (cs = Ck
hoisted out, av/bv unused on the chan path); phase 3 inlines kvn_row8's V path (Cv loaded on tile
change, per-row av/bv + codes per key, `vf[e] = Cf[e] * (av * float(q[e]) + bv)`) - identical
expression tree per key.

**Why it works.** attn_qsa's gather reads KV rows of up to nch-scattered 128-token tiles; the
portable kvn_row8 loader re-fetched the tile axis block for EVERY key: phase 1 768 B of Ak/Bk +
16 Ck loads per key, phase 3 32 B of Cv per key per dim-thread (~512 B per key over the 16 l
threads). At K=1024 + QW=1024 window x 8 kv heads that is ~8 MiB of axis fetches per decode visit
vs the ~0.5 MiB of actually-selected row data - on the host-resident pool (L-017b --ram-kv) the
4 MiB L2 cannot hold the refetched axes, so tile lines are re-read over PCIe. Hoisting keeps one
axis fetch per tile (phase 1: per key for Ak/Bk, dim-invariant parts once; phase 3: per tile -
the stride-16 window walk stays inside a tile for 8 consecutive keys). The strict bit-parity
constraint is why the algebraic L-020a2 form (QAK = Q*Ak pre-fold, Cv flush accumulators) was NOT
reused here: it reorders the per-key FP ops (attn3-only, KL-gated).

**When to apply.** Any gather-style (scattered-key) KVarN loop where per-thread dim ownership is
fixed across keys (phase-3 shape): register-hoist the per-(tile,l) axes with a tile-address change
detector; hoist per-row scalars (Ck) out of the dim loop. Bit-identical, no gate beyond parity.

**When not to apply.** Consecutive-tile streaming loops: the LDS QAK staging (attn3) folds the Q
multiply too and wins more, at the cost of FP-order freedom; do not mix the two forms in one
kernel without re-gating KL.
