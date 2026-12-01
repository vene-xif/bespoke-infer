---
task: group the 8/step residual copy into o's Rec epoch at batch-1 decode (ROI #10-A)
platform: gfx1030
stage: refine
state: unknown (rejected before measurement by dual red-team code proof)
action: intentionally NOT implemented; K::mmv_l_q4 skips x_quant and drops o off the Q6_K dot4 path under rec.grouped && xq_pre == 0
compiled: no
correct: yes (bit-exact by construction, but slower on the production fmt-4/5 path)
tolerance: n/a
latency_ms: unknown
speedup_vs_baseline: unknown
verifier: source audit of K::mmv_l_q4 / o dispatch against the ROI #10 spec (no GPU run)
verdict: rejected
---

**Evidence:** `rec.group_begin_t("o_copy")` would set `rec.grouped = true` on the `o` dispatch;
`K::mmv_l_q4` then takes its non-dot4 branch (`xq_pre == 0`), losing the packed Q6_K fast path that
the default bundle relies on. Deferred to ROI #17b, where `attn_merge` will emit `o`'s `xq_pre`.

**Why it failed:** grouping saves one barrier but changes the mat-vec implementation; the dot4 loss
dominates the barrier saving on this machine.

**When to apply:** only after the `xq_pre` producer lands and a paired A/B shows a win.

**When not to apply:** current HEAD with `mmv_l_q4` Q6_K decode, any grouped `o` epoch.
