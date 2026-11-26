# gfx803 / RADV (ACO) — private arrays go to scratch

- A dynamically indexed GLSL `const` array (e.g. an IQ codebook `const uint GRID[2048] = uint[](...)`) is materialized in
  per-thread scratch memory: the decode ran ~450x slower (166 s vs 0.37 s for 8 tokens). Put tables in a buffer or LDS.
- A private array indexed by runtime trip counts (`for s < p.ns`) also lives in scratch: the depth-mix kernel went from
  73 µs to 24 µs per call after fixing the loops to constant bounds with a predicate (`for s < 6: if (s < ns)`).
- Rule: every private array must only be indexed by loop variables of fully unrollable loops.
