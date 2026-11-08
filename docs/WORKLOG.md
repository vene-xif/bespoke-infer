# WORKLOG

Step-by-step record of work on `docs/WORKPLAN.md`, written for handoff: another agent must be able
to continue from here with no conversation context. One entry per finished step, newest last.

Entry template:

```
## <step id> · <title> · <date>
- Done: what changed (files, commits).
- Measured: numbers, with the exact commands / inputs to reproduce.
- Learned: findings, surprises, dead ends (and why).
- State left behind: running processes, files on VENE, config/env knobs.
- Next: the next step, and anything it must know.
```

---

## Brainstorm · quant, prefetch, drafter, MVP scope · 2026-11-07/08
- Done: research roundup (`docs/research/2026-11-07-quant-prefetch-kv-roundup.md`), pinned
  decisions (`docs/research/2026-11-08-plan-so-far.md`), MVP scope + Pi/Strata audit
  (`docs/MVP.md`), this plan (`docs/WORKPLAN.md`).
- Learned:
  - The n-gram table being bf16 is not the problem: Strata reads the same table format from the same
    ntfs-3g drive at full speed. Bespoke's per-row fetch pattern is.
  - The MTP drafter has its own 512 experts (EXL3 3.5-bit), attention / shared expert 7-bit,
    fc_* 5-bit; it's cache layer 48 sharing the LFU with the main model. Its draft probability is
    miscalibrated (owner's experience).
  - Draft overhead ~2.2 ms per draft vs ~1.1 ms GPU: a host sync per draft plus drafter cache
    bookkeeping on the critical path.
  - Sampling is host-side over full logits (~1 MB per verify row copied back).
  - Strata's app agent ("Harness") is built on Pi's `pi-ai`, using `openai-completions` to the
    local engine.
  - VENE: i5-12400F (6P/12T, AVX2 + AVX-VNNI), 128 GB DDR4-3200 dual channel, RTX 3090.
    `/mnt/barbara` is native btrfs on NVMe (2.9 TB free).
- State left behind: copies of the model and n-gram table at `/mnt/barbara/bespoke/models/`; BF16
  download running (`hf download Qwen/Qwen3.8-Flash-Next`, log
  `/mnt/barbara/bespoke/bf16-download.log`); the server may still be running on VENE from W1
  (`veneserve2.sh`); stop it before any other GPU engine run.
- Next: Phase 0.

## 0.1 · STATUS refresh · 2026-11-08
- Done: `docs/STATUS.md` points at WORKPLAN/WORKLOG/MVP/plan-so-far; removed stale requests (n-gram
  filesystem move, VENE-unresponsive, exllamav3 permission, now allowed); W2/W5 notes now say the
  n-gram read path is ours to fix (WORKPLAN 0.2 / 2.7).
- Next: 0.2 n-gram read-path test on the `/mnt/barbara` copy.
