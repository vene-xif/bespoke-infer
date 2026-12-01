---
task: ROI #14 — exact D-UNION attention for 2..8 verify rows (qsa_union8 + attn_qsa_u 8-bit row masks + V-load unroll), gfx1030 / gfx1030 do not run here
platform: gfx1030
stage: refine
state: unknown (no GPU measurement in this task)
action: add an 8-row bitmap shader, widen the union cap/uhead to 8 rows, decode an 8-bit row mask in attn_qsa_u, keep the proven per-row 2-barrier phase-3 reduction, and unroll V descriptor lookahead/stores
compiled: yes (glslc -O --target-env=vulkan1.3 + spirv-val --target-env vulkan1.3 --scalar-block-layout on qsa_union8, qsa_union, attn_qsa_u)
correct: unknown (host selftest cases written; no GPU selftest / spec-check run)
tolerance: selftest CPU oracle 1e-3 rel for m/l, 2e-3 rel for acc, 1e-6 union-vs-baseline; GPU gates pending
latency_ms: unknown
speedup_vs_baseline: unknown
verdict: inconclusive (static gates only, CHERRY_QSA_UNION8 default 0)
---

**Evidence.** `qsa_union8.comp` uses `bm[8][1024]` (32,768 B) + 76 B aux, supports `nblk <= 32768`
(131,072 tokens) and emits `(rowmask8 << 16) | block`; its tail clear now covers the whole
UC-aligned `8 + UC*snu` range. `attn_qsa_u.comp` declares QS/S/acc2/red/AM/VAD/VSC totalling
41,408 B by construction (≤ 65,536 B), keeps `acc2[NSUB][16][24]` and the per-row write → barrier →
read → barrier phase-3 sequence, and initializes `outacc[8][8]` for all `r < 8`. V descriptor
lookahead is restricted to modes 0/1/3 (KVarN mode 2 still reads descriptors in its own iteration).
Host: `qsa_union_cap` uses `qsa_kmax()` (ROI #9), `uhead_bytes` uses the 8-row budget (512 → 66,592 B,
2048 → 263,200 B), and `CHERRY_QSA_UNION8` (strict 0/1, default 0) selects the wide pipeline only
when the ACTIVE depth `maxkeys.0 <= 131072`, even with `--ctx 262144` (effective pushed `nblk`
`min(qs.nblk, 32768)`). The `qsa_union8` bit is in the CB replay key so a deeper replay re-records.
`cargo build --release -p cherry-inkling2-vulkan` 0 warnings; `cargo test -p bespoke-cherry-inkling2`
28/28. GPU selftest cases: union8 masks/guards for n=2..8, 8-bit mask bit 7, 32,768-block frontier,
dense→sparse UC tail, `nsel<kstride`, K=2048 ceiling (U=16384, nu=512), and exact n=2..8 parity.

**Why it worked or failed.** The red-team's barrier hoist was dropped: `acc2[16][24][4]` has no row
dimension and an 8× row dimension would need 49,152 B for acc2 alone (LDS overflow / wrong rows).
The 8-row win therefore comes from sharing K/V decode per union block, not from fewer barriers;
the 8-bit mask lets W=5..7 verify rows stop paying eight separate gathers. The 41,408 B LDS halves
the old 2 WGs/CU occupancy for this kernel — acceptable only if the paired W=5,7 A/B proves it.

**When to apply.** Deep verify widths W=5..7 at active depth ≤ 131,072 tokens with same-sequence
batches, after G1/G2/G3 pass and `CHERRY_QSA_UNION8=1` wins the paired A/B.

**When not to apply.** Active depth > 131,072 tokens (legacy 4-row union for n≤4, per-row gather
for n>4); different sequences; any spill/scratch or an unexplained waves/CU loss; without the
0/64 spec-check and repeat-run byte identity.

**Owner GPU feedback (same date).** ROI #15 passed on card; ROI #14 hit two failures. (1) All seven
`qsa_union8 n2..n8` scan cases failed with correct `U/nu`, args and `first [65536,65537,...]`:
the selftest indexed `uhead[8 + block]` although the emission order is sorted by block, so row r's
j-th block `16*r+j` has rank `4*r+j`, not `16*r+j`. Shader was correct; the check was fixed to
`u[8 + 4*r + j]`. (2) A GPUVM fault at 0x3000 and zero scores in `attn_qsa` / `qsa_union` came from
`attn_qsa_u` staging QS for all 8 rows unconditionally (`i < 768`), reading past `q` whenever
`nrow < 8` (the fixture allocates only `nrow` rows); the staging loop is now `i < 96u * nrow`.
Re-checked statically (spirv-val, build 0 warnings, 28/28); no new GPU run by this task, so the
correctness verdict stays unknown until the owner re-runs the selftest.
