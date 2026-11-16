# STATUS

> Live state of Bespoke development (DESIGN §9a). This file shows only the current state; history lives in git,
> `docs/WORKLOG.md` (step by step) and the module LOG.md files. Rewritten 2026-11-14 to match the code.

**Updated:** 2026-11-14 evening (D.4 done). **VENE GPU released (owner); working the WORKPLAN queue autonomously on VENE only — cherry
(Phase C / S) is deferred by the owner.**

**Pivot (owner, 2026-11-14 evening): GGUF weights in the VENE core (WORKPLAN Phase G) — now running** (cuda L-128):
Strata's GSQ-RCO IQ3_S decodes, verifies (speculative == plain, exact), prefills and serves through the shell. KL vs BF16
on 21 cases 0.184 (our EXL3 3.18 at the same size: 0.166). Speed not yet worked on: 34.8 t/s served at 8k, prefill
424 t/s at 4k (correctness-first kernels). Unsloth UD-IQ3_XXS (same size): KL 0.131 — best of the three at this size. Owner: bring it to Strata's speed (Phase G
speed work, in progress): served decode ~79 t/s multi-seed mean (cuda L-138), prefill pf8k ~2,050 / turn512 ~600 / pf32k ~2,050 tok/s (cuda L-139; Strata 2,593 / 660 / 2,758) vs Strata ~93 on the same unsloth quant; bundle configs/shell-vene-gguf.toml. EXL3 path unchanged.

## Where things stand

**VENE: Qwen3.8 Flash Next, CUDA core `vene-flashnext-cuda` behind the shell. MVP serving complete** (docs/MVP.md).
- Run: `bespoke-infer/tools/vene-shell.sh start` → `http://192.168.1.2:8095` (API + web UI). Config
  `bespoke-infer/configs/shell-vene.toml`: quant 3.18 bpw (`3.18bpw_h6_ng8`), n-gram table pk12, ctx 262,144 with
  native RoPE, q8 KV (Strata's kv_q8 format) with KV streaming (32k-cell VRAM window per attention layer, full KV in
  pinned RAM), MTP drafting k = 4 cut at p 0.70, int4 draft head, prompt cache 8 GiB RAM + disk spill.
- Strata (the owner's engine) runs its comparison configs at the same context (`--kv int8 --max-context 262144`, no
  rope scaling).

**cherry: Sage A1.5 on the old Vulkan engine** (`bespoke vk-serve` via `tools/bespoke-serve.sh cherry-sage.conf`,
outside the shell). Works (chat, thinking, tools, streaming); decode ~124 t/s bench / ~85–90 in serving at ~3k,
prefill 650–750 t/s. **MVP not complete:** KV cache is f32 (262k doesn't fit; ctx 65,536), not behind the shell (no web
UI), no multi-conversation cache, not verified with Pi. The 0.8B skeleton core runs behind the shell on cherry
(`configs/shell-cherry.toml`). Sage core in the new shape (WORKPLAN S.7) paused by the owner since 2026-11-08.

**aux1:** not started (the old Vulkan engine ran a two-card pipeline at ~26 t/s on 2026-11-07; JunkInfer's 65–70 t/s
is the bar).

## Latest numbers (VENE, 3.18 bpw unless noted, serving config above)

| What | Bespoke | Strata | Source |
|---|---|---|---|
| **D.4 full W1–W5 + depth sweep, 256k / 8-bit KV, both rounds averaged (ours / Strata)** | decode W1 75.8 / 96.5 t/s (0.79), W2 0.96, W4 1.06, W5 32k / 64k 0.92 / 0.96, depth single 8k–60k 0.82–0.90; prefill W1 / W2 1.55 / 1.46, W5 64k 0.84, single 16k–60k 0.76–0.87 | see ratio | WORKLOG "D.4" |
| Decode, sampled, seeded (PROF_SEED 1234), default `pmin` window, 8k / 32k | 12.1 / 12.9–13.0 ms per token | — | cuda LOG L-123 |
| Decode, greedy speculative 8k / 32k | 68.5 / 68.3 t/s (~40 ms per verify round) | — | sim/kd.sh |
| Prefill, fresh 8k / 16k / 32k / 61k, warm engines (D.4 depth sweep, cache_n 0) | 1,657 / 1,823 / 1,859 / 1,788 t/s | 1,896 / 2,311 / 1,711 / 1,984 t/s | WORKLOG "D.4" (L-122's Strata 1,104 / 1,175 were cold first requests) |
| Prefill, fresh 32k / 64k (old 512k / fp16 / YaRN config, 2026-11-13) | ahead at 32k; ~0.95 of Strata at 64k | ~1,650 / ~1,950 t/s | WORKLOG N.5d |
| Last full W1–W5 parity table (2026-11-12, 64k ctx) | decode 0.61–0.79 of Strata; prefill 0.59–1.35 by row | W1 98.7 / 1,261 | WORKLOG N.1 |

KL vs BF16, all 21 reference cases (32,359 positions), decode / prefill path:

| Quant | KL | top-1 | Decode vs 3.18 |
|---|---|---|---|
| 3.18 bpw (working quant) | 0.166 / 0.158 | 0.900 | — |
| 3.68 bpw | 0.088 / 0.086 | 0.920 | greedy spec t/s −6 % (8k) / −10 % (32k); sampled ms per token +11…+14 % (8k) / +13…+18 % (32k) (sim/q368d-1114.log) |
| 5.05 bpw | 0.052 / 0.051 | 0.943 | 0.65–0.75× t/s (VRAM / PCIe-bound; earlier test at the old 512k / fp16 / YaRN config) |

q8 KV costs no measurable KL vs fp16 (decode 0.1650 vs 0.1684; prefill 0.1706 vs 0.1651 on 9 cases).

## The decode gap

D.4 (2026-11-14, full workloads, 256k / 8-bit KV on both): decode is at 0.79 of Strata on W1, 0.82–0.90 on single deep
prompts, 0.92–1.06 on W2 / W4 / W5. Prefill: W1 / W2 aggregates +46–55 %, fresh deep prompts vs a warm Strata 0.79–1.09
(16k worst); L-122's +60–70 % was against a cold Strata.
Our second round ran 10 % slower than the first on every row. The n-gram page cache was ruled out (L-127); identical
seeded runs drift by up to ~30 % between runs for a reason not yet found (WORKPLAN D.8). Remaining decode work: D.5–D.7, W13 A3 / A4 / A5b,
W7 (gates running in sim/b10.sh).

Adopted / rejected 2026-11-14: n-gram table packed losslessly (pk12, 78 GB vs 102, identical outputs) adopted;
dense-weight packing exact but no decode gain → opt-in `BESPOKE_HC_PACK=1` (cuda LOG L-115).

## Running

Nothing on VENE (G.S3 work between runs). cherry: nothing of ours.

## Now (G.S4: parity then +10 % on decode and prefill, copying Strata's methods)

Matched vs Strata (same quant): decode ~82 t/s vs ~94 (~13 % behind); pf8k ~2,400 vs 2,520 tok/s; pf32k ~2,500 vs
2,817. Done since 2026-11-15: hg5 / hg7 dense GEMM (bit-identical), CPU tier on Strata's pool split + gathered decode,
500 MiB n-gram hot set. Focus now (owner 2026-11-16): the two decode mechanisms of Strata's we never ported — expert-cache
adaptation and the draft policy — to parity. Details: HANDOFF §6-7, cuda LOG L-160..L-165.

## Requests to the owner

- **Quant decision:** stay on 3.18 (speed) or make 3.68 the working quant (KL −47 %; decode: greedy −6…−10 % t/s,
  sampled +11…+18 % ms per token)?
- The canonical repo on VENE is a non-bare checkout; pushes fail whenever someone has uncommitted edits there
  (2026-11-13 and 2026-11-14). Proposed: make it bare, or keep a separate VENE working tree.
- `/mnt/chonker` (NTFS via ntfs-3g) took damage from a hard power-off on 2026-11-07; when convenient `chkdsk /f`
  from Windows. Bespoke's repo is intact.
- Cherry's speed bar (tuned mainline llama.cpp + hot experts + q8 KV on a Sage GGUF) isn't measured; if you have a
  llama.cpp build or a Sage GGUF on cherry, point me to them.
- FYI: the Strata app bridge is removed (2026-11-14); its config and the `bespoke-test` Control profile were moved
  out of your Strata repo / `~/.config/strata/profiles` to `/mnt/barbara/bespoke/scratch/strata-bridge-removed-1114/`.

## Decisions changed on evidence (for review)

- 2026-11-14 (owner): context 512k with YaRN ×2 → **256k native RoPE** (YaRN costs short-context KL, cuda L-105);
  KV fp16 → **q8** (DESIGN §1.2 updated).
- 2026-11-11 (owner): working quant 3.68 → **3.18** (size parity with Strata's IQ3_S).
- 2026-11-09: the Strata-style CPU expert tier is rejected on VENE (slower: DDR4 shared with PCIe staging; cuda L-059
  / L-060); kept opt-in.
