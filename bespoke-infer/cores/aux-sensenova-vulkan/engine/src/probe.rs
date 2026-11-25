//! Device ceiling probes: streaming VRAM read bandwidth and fp32 FMA throughput on one Vulkan device.
//! Both use GPU timestamp queries (the same Rec profiling path as the inference kernels), not wall time.

use crate::gpu::{self, Arena, Gpu, Instance, Place, Push, Rec};
use anyhow::Result;

/// Streaming read bandwidth of a 256 MiB device-local buffer (membw.comp) for several load widths and workgroup
/// counts, mirroring inkling's selftest::membw, plus the best result over all configurations.
pub fn membw(device: &str) -> Result<()> {
    let inst = Instance::new()?;
    let g = Gpu::open(&inst, device, 0)?;
    let mut arena = Arena::new(Place::DeviceOnly, 0);
    let bytes = 256usize << 20;
    let src = arena.alloc(&g, bytes)?;
    let dst = arena.alloc(&g, 1 << 20)?;
    let mut best = (0.0f64, 0u32, 0u32);
    for mode in 0..4u32 {
        let p = g.pipe("membw", &[mode])?;
        for nwg in [576u32, 4096] {
            let push = Push::new().p(src.addr).p(dst.addr).u((bytes / 16) as u32);
            let mut rec = Rec::new(&g, false)?;
            rec.begin(&g, true)?;
            for _ in 0..10 {
                rec.dispatch(&g, &p, &push, (nwg, 1, 1));
            }
            rec.end(&g)?;
            let f = g.fence()?;
            gpu::submit(&g, g.cq, rec.cb, f)?;
            gpu::wait(&g, f, 0)?;
            let mut prof = std::collections::BTreeMap::new();
            rec.profile(&g, &mut prof)?;
            let (ns, c) = prof.values().next().copied().unwrap_or((0.0, 1));
            let gbs = bytes as f64 / (ns / c as f64);
            eprintln!("membw {}: {} loads, {nwg} workgroups: {:.1} GB/s", g.name, ["vec4", "dword", "u16", "u8"][mode as usize], gbs);
            if gbs > best.0 {
                best = (gbs, mode, nwg);
            }
        }
    }
    eprintln!(
        "membw {}: best {:.1} GB/s ({} loads, {} workgroups)",
        g.name,
        best.0,
        ["vec4", "dword", "u16", "u8"][best.1 as usize],
        best.2
    );
    Ok(())
}

/// fp32 multiply-add throughput. `fma` uses GLSL `fma()`, `mad` uses `acc = acc * x + y`, and `mac` uses the
/// GEMM shape `acc += x * y` (the only form that can map to v_mac_f32, whose addend is the destination).
/// Each invocation runs 8 independent chains of 4096 unrolled multiply-adds; five fresh GPU-timestamped
/// submissions per (variant, workgroup size, count) config, best of five per config. Reports 2 * FMAs / time
/// in GFLOP/s. `variant = None` runs all variants.
pub fn fma_peak(device: &str, variant: Option<&str>) -> Result<()> {
    let inst = Instance::new()?;
    let g = Gpu::open(&inst, device, 0)?;
    let mut arena = Arena::new(Place::DeviceOnly, 0);
    // 1024 workgroups * 256 threads * 4 bytes = 1 MiB of results; keep a little headroom.
    let dst = arena.alloc(&g, 2 << 20)?;
    let variants: &[(&str, &str)] = match variant {
        None => &[("fma", "fmapeak"), ("mad", "fmapeak_mad"), ("mac", "fmapeak_mac")],
        Some("fma") => &[("fma", "fmapeak")],
        Some("mad") => &[("mad", "fmapeak_mad")],
        Some("mac") => &[("mac", "fmapeak_mac")],
        _ => unreachable!("clap validates --variant"),
    };
    let mut best = (0.0f64, "");
    for &(label, shader) in variants {
        let mut variant_best = 0.0f64;
        for size in [64u32, 256] {
            let p = g.pipe(shader, &[size])?;
            for nwg in [64u32, 256, 1024] {
                let push = Push::new().p(dst.addr);
                let fmas = nwg as f64 * size as f64 * 8.0 * 4096.0;
                let mut configs = Vec::with_capacity(5);
                let mut rec = Rec::new(&g, false)?;
                for _ in 0..5 {
                    rec.begin(&g, true)?;
                    rec.dispatch(&g, &p, &push, (nwg, 1, 1));
                    rec.end(&g)?;
                    let f = g.fence()?;
                    gpu::submit(&g, g.cq, rec.cb, f)?;
                    gpu::wait(&g, f, 0)?;
                    let mut prof = std::collections::BTreeMap::new();
                    rec.profile(&g, &mut prof)?;
                    let (ns, c) = prof.values().next().copied().unwrap_or((0.0, 1));
                    let ns = ns / c as f64;
                    // FLOPs / ns = GFLOP/s (1e9 FLOP per GFLOP, 1e9 ns per second).
                    let gflops = if ns > 0.0 { 2.0 * fmas / ns } else { 0.0 };
                    configs.push(gflops);
                }
                let top = configs.iter().copied().fold(0.0f64, f64::max);
                eprintln!(
                    "fma_peak {label} {}: {size} threads/wg, {nwg} workgroups: best {:.1} GFLOP/s (5 runs: {})",
                    g.name,
                    top,
                    configs.iter().map(|v| format!("{v:.1}")).collect::<Vec<_>>().join(", ")
                );
                variant_best = variant_best.max(top);
            }
        }
        eprintln!("fma_peak {label} {}: best {:.1} GFLOP/s", g.name, variant_best);
        if variant_best > best.0 {
            best = (variant_best, label);
        }
    }
    eprintln!("fma_peak {}: best {:.1} GFLOP/s ({})", g.name, best.0, best.1);
    Ok(())
}
