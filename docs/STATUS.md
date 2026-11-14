# STATUS

> Live state of Bespoke development (DESIGN §9a). This file shows only the current state; history lives in git,
> `docs/WORKLOG.md` (step by step) and the module LOG.md files. Rewritten 2026-11-14 to match the code.

**Updated:** 2026-11-14 evening. **VENE GPU on hold (owner): no GPU runs until the owner releases it; book-keeping only.**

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
| Decode, sampled through the shell, 8k / 32k | 13.5–13.8 / 14.0–14.5 ms per token | 12.8 ms at 8k (old 512k / fp16 config) | WORKLOG Q.3 / Q.4, strata-study 01 |
| Decode, greedy speculative 8k / 32k | 68.5 / 68.3 t/s (~40 ms per verify round) | — | sim/kd.sh |
| Prefill, fresh 32k / 64k | ahead at 32k; ~0.95 of Strata at 64k | ~1,650 / ~1,950 t/s | WORKLOG N.5d |
| Last full W1–W5 parity table (2026-11-12, 64k ctx) | decode 0.61–0.79 of Strata; prefill 0.59–1.35 by row | W1 98.7 / 1,261 | WORKLOG N.1 |

KL vs BF16, all 21 reference cases (32,359 positions), decode / prefill path:

| Quant | KL | top-1 | Decode cost vs 3.18 |
|---|---|---|---|
| 3.18 bpw (working quant) | 0.166 / 0.158 | 0.900 | — |
| 3.68 bpw | 0.088 / 0.086 | 0.920 | −11…−15 % |
| 5.05 bpw | 0.052 / 0.051 | 0.943 | ~0.6–0.8× (VRAM / PCIe-bound, earlier test) |

q8 KV costs no measurable KL vs fp16 (decode 0.1650 vs 0.1684; prefill 0.1706 vs 0.1651 on 9 cases).

## The decode gap

Per output token at 8k ours is ~5–8 % behind Strata's last measurement (sampled; recompare at the new config pending).
Cause: per-round fixed cost of ~2,000 small serial kernels and copy nodes per verify round, not memory bandwidth.
Planned removals, all exact (WORKPLAN D.S, engine reviews in `docs/engine-review/`): GDN rows gate (W0f), GDN verify
without state writes + one commit kernel (W11 G1; code half done, opt-in, 9eb12c6), MoE glue (W10), copy nodes (W12):
≈ −3.5…−5 ms per round expected. Decode at depth: our draft acceptance drops with depth, Strata's doesn't (W13:
drafter attention, correctness past 4k).

Adopted / rejected 2026-11-14: n-gram table packed losslessly (pk12, 77 GB vs 102, identical outputs) adopted;
dense-weight packing exact but no decode gain → opt-in `BESPOKE_HC_PACK=1` (cuda LOG L-115).

## Running

Nothing (VENE GPU on hold). VENE: shell / core stopped, Strata inactive, llama-swap idle. cherry: nothing of ours.

## Next (when the GPU is released; WORKPLAN D.S order)

W0f GDN rows gate (`/mnt/barbara/bespoke/sim/gdnr.sh`) → W11 G1 finish + gate → W10 M1 → M4 → G2 → M3 → X1 → M2 → G3;
W13 (A2.1 NLL by position, A1.1 drafter acceptance at depth) → D.4 decode vs Strata at the new config. Cherry MVP and
the platform (shell cache tiers, bundles, settings editor) come after, unless the owner reorders.

## Requests to the owner

- **Quant decision:** stay on 3.18 (speed) or make 3.68 the working quant (KL −47 %, decode −11…−15 %)?
- **Release VENE's GPU** when you're ready.
- **Cherry MVP route:** finish it on the old Vulkan engine (Phase C: q8 KV, behind the shell, export / import cache)
  or as a new Sage core on the SDK (Phase S.7, paused by you)?
- Click through the Strata app once with "bespoke-flashnext" loaded (the bridge's server + Control path is verified;
  the GUI isn't). Note: the bridge runs without the shell's engine settings (KV streaming, draft head).
- The canonical repo on VENE is a non-bare checkout; pushes fail whenever someone has uncommitted edits there
  (2026-11-13 and 2026-11-14). Proposed: make it bare, or keep a separate VENE working tree.
- `/mnt/chonker` (NTFS via ntfs-3g) took damage from a hard power-off on 2026-11-07; when convenient `chkdsk /f`
  from Windows. Bespoke's repo is intact.
- Cherry's speed bar (tuned mainline llama.cpp + hot experts + q8 KV on a Sage GGUF) isn't measured; if you have a
  llama.cpp build or a Sage GGUF on cherry, point me to them.
- FYI, additive in your Strata repo: `strata-bespoke-flashnext.json`, Control profile `bespoke-test` (delete to undo).

## Decisions changed on evidence (for review)

- 2026-11-14 (owner): context 512k with YaRN ×2 → **256k native RoPE** (YaRN costs short-context KL, cuda L-105);
  KV fp16 → **q8**. DESIGN §1.2 / §9 still say 512k YaRN.
- 2026-11-11 (owner): working quant 3.68 → **3.18** (size parity with Strata's IQ3_S).
- 2026-11-09: the Strata-style CPU expert tier is rejected on VENE (slower: DDR4 shared with PCIe staging; cuda L-059
  / L-060); kept opt-in.
