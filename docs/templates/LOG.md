# LOG: <module name>

> Progress artifact (DESIGN §5.4a). **Append-only:** never delete, rewrite or renumber an entry. Correct a wrong
> entry with a new one that marks the old one `SUPERSEDED by <ID>`. Read this whole file before proposing any change
> to the module. A `REJECTED` path is reopened only when its *reopen if* condition is met.

## Summary of closed paths

<One line per REJECTED entry: ID, what, why. Kept in sync with the entries below.>

---

## L-001 · <short title>

- **Date:** YYYY-MM-DD
- **Change:** <what was tried, one paragraph>
- **Hypothesis:** <why it was expected to help, with the predicted effect>
- **Setup:** bundle <id>, commit <hash>, device conditions <clocks / power limit / other load>, workload <name>
- **Result:** <before → after, with units, run count and spread. Speed, VRAM and quality (KL vs reference / vs own
  dense run) as applicable>
- **Verdict:** ADOPTED | REJECTED | INCONCLUSIVE | SUPERSEDED by L-NNN
- **Why:** <the reasoning from the result to the verdict>
- **Reopen if:** <concrete condition that would justify a retry; required for REJECTED, e.g. "on a device with
  matrix cores" or "if KL budget rises above 0.002">
- **Commit:** <hash or n/a>
