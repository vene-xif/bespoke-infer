# gfx803 — dispatch / barrier cost

- Decode of Inkling 2 (48 slot visits, ~1,400 dispatches per token, a full compute barrier after each): summed kernel
  time ~55 ms vs 73 ms wall per token, and command-buffer replay did not change the wall time (GPU-bound). The ~18 ms
  is idle time at barriers, ~13 µs per dispatch. Fewer dispatches (fusion) and fewer barriers (independent dispatches
  back to back) are worth ~1 ms per 100 dispatches removed.
