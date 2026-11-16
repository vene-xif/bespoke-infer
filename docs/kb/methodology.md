# Measurement method (how not to fool yourself)

Every entry here came from a wrong conclusion that a better measurement later overturned.

## Sampled A/Bs: fix the text
- **Problem:** unseeded sampled requests generate different text per run, and ms per token moves with the text by
  ±10 % (L-122 / L-123; same case 34–51 ms per round run to run, L-058).
- **Fix:** a fixed seed (`PROF_SEED`, `sim/ks.sh` default 1234). Exact speculative sampling with a counter-based RNG
  gives identical text in every arm, whatever the window rule or kernel. Overturned: the "cost window rule −1.4 ms per
  token at 32k" (L-122 → L-123).
- **Cross-engine:** another engine can't reproduce our RNG, so compare engines on averages over many requests / seeds,
  never on one sampled text (L-123).

## Greedy gates: fingerprints
- `sim/kd.sh`: greedy speculative vs plain decode, token fingerprints, identical prefix, ms per round, arms
  interleaved ×2. An exact change must keep fingerprints; plain == speculative proves rollback correctness.
- KL is the gate only for changes that are allowed to change numerics (KL vs BF16 on 21 cases, 32,359 positions).

## Interleave, repeat, compare same-session numbers
- Absolute times drift between sessions (L-058 addendum). Compare interleaved arms only, ×2 at least.
- One run of 4 cases can't rank fidelity (L-014).

## Match the configuration you compare against
- Context, KV precision and RoPE scaling change the memory budget, and with it the expert cache (L-101: our 65k
  benches vs the owner's 512k Strata run). Before rejecting a method copied from Strata, prove ours matches its source
  and config (memory note "Strata method parity").
- Check what the other engine actually keeps in VRAM before reasoning about it (L-101 → L-102: Strata pages its KV).

## Separate cold start from steady state
- A freshly loaded core starts with an empty expert cache: the first ~48 rounds look like a "post-prompt" effect
  (L-124). Warm the core with one request before measuring transients.

## Profile before optimizing
- nsys per round (graph-level and node-level), ncu per kernel (stall reasons), ceilings harnesses for GEMVs (L-108).
  Estimate the saving first and skip changes below run noise (W11 G3, W12 X1 leftovers).

## Copy the whole mechanism (owner, 2026-11-16)
- A Strata knob transplanted alone (its miss split, its draft rule) can make us slower because it rests on other parts
  (cache adaptation, draft calibration). Before calling a Strata method slower, port what it depends on (L-165-L-167).

## Shared machine, shared GPU
- VENE is also the owner's desktop and runs several agent sessions: take `flock /mnt/barbara/bespoke/gpu.lock` for any
  GPU run (benches, engines, nsys, builds); expect ±5 % served noise; interleave, ≥ 2-3 reps.
- Kernel benches on a power-capped card: thermal warm-up, then round-robin medians (order bias, L-164).
