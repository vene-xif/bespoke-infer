# aux1 RX 580 pair — power-related compute hangs (card B)

- Both cards share one daisy-chained PCIe power cable (udev rule 31-amdgpu-powercap: 100 W cap, was 145 W default).
- Card B (05:00.0, x4) has the lower BIOS voltage curve: OD_SCLK 875 mV at 1162 MHz, 1025 mV at 1233-1360 MHz,
  MCLK 875 mV (card A: 925 / 975-1075 / 925 mV).
- 2026-11-23: with the heavier prefill kernels (gemm2, attn_pf), card B's compute ring hung (ring comp_1.x timeout,
  gpu_recovery=0 -> reboot) in about half of serve warmups at 100 W, always at the "prefill 256 x2" step; sensors at
  the hang: power at the cap (100-113 W), 57 C, then sclk collapsed with busy 100 %. Not a kernel bug: serialized
  step mode passed; performance level auto vs high made no difference; card B at 75 W: 12/12 clean, 85 W: 6/6 +
  a sustained prefill soak (5 x 4k + 13k tokens) clean. Card B now capped at 85 W (udev rule).
- Reproducer: `repro.sh <tag> <runs>` in ~/inkling (serve warmup with a 1 s sensor log, stops at the first hang).
- If hangs return: lower card B's cap first (75 W was clean), or raise its VDDC at the top states via
  pp_od_clk_voltage; the real fix is a separate PCIe power feed per card (PSU swap).
