//! Microbenchmarks for the hardware assumptions in `engine/PREFILL-PLAN.md`. Run:
//!   cargo run --release --example micro -- [iters] [groups]
//! Reports instruction issue rate per instruction class and its throughput, at wave32 and wave64.

use bespoke_vulkan::rt::{Arena, Place, Push, Rec};
use bespoke_vulkan::{spirv, Vk};

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let iters: i32 = args.next().and_then(|v| v.parse().ok()).unwrap_or(20_000);
    let groups: u32 = args.next().and_then(|v| v.parse().ok()).unwrap_or(1280);
    let vk = Vk::new("")?;
    let mut dev = Arena::new(Place::Device, 1 << 20);
    let out = dev.alloc(&vk, 8192)?;
    let threads = 256.0 * groups as f64;
    // 80 CU x 4 SIMD32 x ~2.45 GHz observed clock on this card
    let simd_clk = 320.0 * 2.45e9;
    println!("{}  subgroup={}  iters={}  groups={}", vk.name, vk.subgroup_size, iters, groups);
    println!(
        "{:<16} {:>4} {:>13} {:>10} {:>10} {:>7}",
        "kernel", "wave", "instr/clk/SIMD", "TFLOP/s", "instr/s", "ms"
    );
    for (name, spv, instrs, flops) in [
        ("f32_fma", spirv::ML_F32, 8.0, 16.0),
        ("pk_fma_f16", spirv::ML_PK, 8.0, 32.0),
        ("dot2_f32_f16", spirv::ML_DOT2, 16.0, 64.0),
    ] {
        for wave in [32u32, 64u32] {
            let p = match vk.pipe(name, spv, 20, wave) {
                Ok(p) => p,
                Err(e) => {
                    println!("{name:<16} {wave:>4}  unavailable: {e}");
                    continue;
                }
            };
            let mut rec = Rec::new(&vk)?;
            let push = || Push::new().ptr(out.addr).i(iters).f(1.0001).f(0.0001);
            rec.begin(&vk)?;
            rec.dispatch(&vk, &p, &push(), (groups, 1, 1));
            rec.run(&vk)?;
            let mut ts = vec![];
            for _ in 0..5 {
                rec.begin(&vk)?;
                rec.dispatch(&vk, &p, &push(), (groups, 1, 1));
                let t0 = std::time::Instant::now();
                rec.run(&vk)?;
                ts.push(t0.elapsed().as_secs_f64());
            }
            ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let t = ts[2];
            let actual_wave = out.read::<f32>(1024, 1).first().copied().unwrap_or(0.0) as u32;
            let instr = threads * iters as f64 * instrs;
            let flop = threads * iters as f64 * flops;
            println!(
                "{name:<16} {wave:>4} (actual {actual_wave:>2}) {:>13.3} {:>10.1} {:>10.2e} {:>7.2}",
                (instr / t / simd_clk) / 32.0,
                flop / t / 1e12,
                instr / t,
                t * 1e3
            );
        }
    }
    dev.free_all(&vk);
    Ok(())
}
