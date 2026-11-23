# gfx803 / RADV — LDS bank conflicts dominate strided shared reads

- LDS has 32 banks of 4 bytes; lanes reading different addresses in the same bank serialize (same address broadcasts).
  A wave's read is processed in halves, so up to 32 lanes compete per cycle.
- Seen in mmv6 (2026-11-23): the 8 lanes of a row each read the activations of their own 32-weight group, 128 bytes
  apart = the same bank, so every activation read was an 8-way conflict. The kernel plateaued at ~53 GB/s whatever
  the instruction count; padding the activation array by 2 floats per 32 (stride 34 words) took it to ~90 GB/s.
- Random 16-byte reads (a 256-entry sign-mask table, uvec4 per entry) conflict heavily: 0.6x vs computing the masks.
  Small random tables of 32-bit words (a 16-entry value table, a codebook read as 8 bytes) were cheap.
- Rule: for lanes that walk separate segments of a shared array, make the segment stride odd in 8-byte units (or
  pad by one read width); check before cutting ALU work — a knock-out that drops only the LDS reads tells.
