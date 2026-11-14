# STATUS

> Live state of Bespoke development (DESIGN §9a). This file shows only the current state; history lives in git,
> `docs/WORKLOG.md` (step by step) and the module LOG.md files. Rewritten 2026-11-14 to match the code.

**Updated:** 2026-11-14 late. **VENE GPU released (owner); working the WORKPLAN queue autonomously on VENE only — cherry
(Phase C / S) is deferred by the owner.**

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
| Decode, sampled through the shell, 8k / 32k (256k ctx, 8-bit KV, both engines, same requests, unseeded → texts differ) | 11.3–11.4 / 13.8–14.1 ms per token | 10.8–11.3 / 11.5–12.7 | cuda LOG L-122 |
| Decode, sampled, seeded (PROF_SEED 1234), default `pmin` window, 8k / 32k | 12.1 / 12.9–13.0 ms per token | (D.4: multi-seed run pending) | cuda LOG L-123 |
| Prefill, fresh 8k / 32k, same config | 1,880–2,010 / 1,845–1,910 t/s | 1,104 / 1,175 t/s | cuda LOG L-122 |
| Decode, greedy speculative 8k / 32k | 68.5 / 68.3 t/s (~40 ms per verify round) | — | sim/kd.sh |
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

At the new config (256k, 8-bit KV) decode looked at parity at 8k and 5–15 % behind at 32k (L-122), but those sampled
rows compare different texts per engine; the seeded A/B (L-123) showed text alone moves ms per token by ~7 %. D.4 will
average several seeds per engine. Prefill leads by 60–70 %. Cause: per-round fixed cost — ~2,340 kernels and ~550
device-to-device copies per verify round (8k profile prof/bespoke-1114dec), not memory bandwidth.
Planned removals, all exact (WORKPLAN D.S, engine reviews in `docs/engine-review/`): GDN rows gate (W0f), GDN verify
without state writes + one commit kernel (W11 G1; kernels + engine hooks in 9eb12c6, inert: the prefill.rs wiring is not
done and the CUDA half has not been compiled yet), MoE glue (W10), copy nodes (W12):
≈ −3.5…−5 ms per round expected. Decode at depth: our draft acceptance drops with depth, Strata's doesn't (W13:
drafter attention, correctness past 4k).

Adopted / rejected 2026-11-14: n-gram table packed losslessly (pk12, 78 GB vs 102, identical outputs) adopted;
dense-weight packing exact but no decode gain → opt-in `BESPOKE_HC_PACK=1` (cuda LOG L-115).

## Running

VENE: nothing (batch 6 finished, L-123). Landed today, all exact: GDN rows (L-116), merged MoE / GDN glue +
staging-slot relabelling (L-117), GDN verify without state writes + device embedding gather (L-118) — ~39.6 → ~36.3–37.0
ms per verify round on the greedy gate text. Window rule: `pmin` stays default (L-123).

## Next (WORKPLAN D.S order)

Install the pmin-default build → W13 A5 (expert-miss curve after deep prompts) → D.4 vs Strata with several seeds →
W13 A3 / A4 / A6 / A7, A1 on W5 documents → W3 calibrated a(p), W12 X1 leftovers, W7–W9 → Phase 3 / P (VENE).
Cherry waits (owner).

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
