//! Microbenchmarks for the hardware assumptions in `engine/PREFILL-PLAN.md`.
//!   cargo run --release --example micro -- [iters] [groups]        arithmetic rate, wave32 vs wave64
//!   cargo run --release --example micro -- lds [iters] [groups]    LDS bank-conflict penalty by stride

use bespoke_vulkan::rt::{Arena, Place, Push, Rec};
use bespoke_vulkan::{spirv, Vk};

fn median(mut ts: Vec<f64>) -> f64 {
    ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    ts[ts.len() / 2]
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let lds = args.first().map(|a| a == "lds").unwrap_or(false);
    let rest: Vec<String> = if lds { args[1..].to_vec() } else { args.clone() };
    let iters: i32 = rest.first().and_then(|v| v.parse().ok()).unwrap_or(20_000);
    let groups: u32 = rest.get(1).and_then(|v| v.parse().ok()).unwrap_or(1280);
    let vk = Vk::new("")?;
    let mut dev = Arena::new(Place::Device, 1 << 20);
    let out = dev.alloc(&vk, 8192)?;
    let threads = 256.0 * groups as f64;
    // 80 CU x 4 SIMD32 x ~2.45 GHz observed clock
    let simd_clk = 320.0 * 2.45e9;
    println!("{}  subgroup={}  iters={}  groups={}", vk.name, vk.subgroup_size, iters, groups);

    if args.first().map(|a| a == "ldsb").unwrap_or(false) {
        let p = vk.pipe("ml_ldsb", spirv::ML_LDSB, 20, 32)?;
        let mut rec = Rec::new(&vk)?;
        let push = || Push::new().ptr(out.addr).i(iters).i(8).f(0.0);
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
        let t = median(ts);
        let lane_loads = threads * iters as f64 * 8.0;
        let wave_loads = lane_loads / 32.0;
        println!("LDS: {:.2e} lane-loads/s = {:.2e} wave-loads/s = {:.3} wave-loads per CU-cycle",
            lane_loads / t, wave_loads / t, wave_loads / t / (80.0 * 2.45e9));
        dev.free_all(&vk);
        return Ok(());
    }
    if args.first().map(|a| a == "bw").unwrap_or(false) {
        let mb: usize = 512 << 20;
        for (place, label) in [(Place::DeviceOnly, "VRAM"), (Place::Host, "GTT (PCIe)")] {
            let mut big = Arena::new(place, mb + (16 << 20));
            let buf = big.alloc(&vk, mb)?;
            let p = vk.pipe("ml_bw", spirv::ML_BW, 24, 32)?;
            let n = (mb / 4 - 8) as i32;
            let it = 4000i32;
            let mut rec = Rec::new(&vk)?;
            let push = || Push::new().ptr(buf.addr).ptr(out.addr).i(n).i(it);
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
            let t = median(ts);
            let bytes = threads * it as f64 * 16.0;
            println!("{label:<11} {:>8.1} GB/s  ({:.2} ms)", bytes / t / 1e9, t * 1e3);
            big.free_all(&vk);
        }
        dev.free_all(&vk);
        return Ok(());
    }
    if args.first().map(|a| a == "red").unwrap_or(false) {
        println!("{:<6} {:>10} {:>12}", "mode", "scores/s", "vs mode0");
        let mut base = 0.0;
        for (mode, label) in [(0, "1-per-reduce"), (1, "vec4-batched")] {
            let p = vk.pipe("ml_red", spirv::ML_RED, 20, 32)?;
            let mut rec = Rec::new(&vk)?;
            let push = || Push::new().ptr(out.addr).i(iters).i(mode).f(0.0);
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
            let t = median(ts);
            // mode 0 makes 8 scores per iteration, mode 1 makes 4
            let scores = threads * iters as f64 * if mode == 0 { 8.0 } else { 4.0 };
            let rate = scores / t;
            if mode == 0 { base = rate; }
            println!("{mode:<6} {:>10.2e} {:>12}", rate, format!("{:.2}x", rate / base));
        }
        dev.free_all(&vk);
        return Ok(());
    }
    if args.first().map(|a| a == "mix").unwrap_or(false) {
        // Load:FMA ratio experiment: same accumulator count, different shared-load pressure.
        println!("{:<6} {:>8} {:>8} {:>10} {:>9} {:>7}", "mode", "lds/fma", "lds", "fma", "GFMA/s", "ms");
        for (mode, loads, fmas, label) in [(0, 20.0, 32.0, "0.625"), (1, 16.0, 64.0, "0.250"), (2, 0.0, 32.0, "0")] {
            let p = vk.pipe("ml_mix", spirv::ML_MIX, 20, 32)?;
            let mut rec = Rec::new(&vk)?;
            let push = || Push::new().ptr(out.addr).i(iters).i(mode).f(0.0);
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
            let t = median(ts);
            let fma_total = threads * iters as f64 * fmas;
            let lds_total = threads * iters as f64 * loads;
            println!("{mode:<6} {label:>8} {:>8.2e} {:>10.2e} {:>9.1} {:>7.2}", lds_total / t, fma_total / t, fma_total / t / 1e9, t * 1e3);
        }
        dev.free_all(&vk);
        return Ok(());
    }
    if args.first().map(|a| a == "cap").unwrap_or(false) {
        match vk.pipe("ml_cap", spirv::ML_CAP, 20, 32) {
            Ok(p) => {
                let mut rec = Rec::new(&vk)?;
                rec.begin(&vk)?;
                rec.dispatch(&vk, &p, &Push::new().ptr(out.addr).i(0).i(0).f(0.0), (64, 1, 1));
                match rec.run(&vk) {
                    Ok(()) => println!("72 KiB shared per workgroup: launched OK"),
                    Err(e) => println!("72 KiB shared per workgroup: run failed: {e}"),
                }
            }
            Err(e) => println!("72 KiB shared per workgroup: pipeline creation failed: {e}"),
        }
        dev.free_all(&vk);
        return Ok(());
    }
    if lds {
        println!("{:<8} {:>10} {:>12} {:>10}", "stride", "conflict", "GLDS/s", "ns/load");
        for (stride, label) in [(1, "1-way"), (2, "2-way"), (4, "4-way"), (8, "8-way"), (32, "32-way")] {
            let p = vk.pipe("ml_lds", spirv::ML_LDS, 20, 32)?;
            let mut rec = Rec::new(&vk)?;
            let push = || Push::new().ptr(out.addr).i(iters).i(stride).f(0.0);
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
            let t = median(ts);
            let loads = threads * iters as f64 * 4.0;
            println!("{:<8} {:>10} {:>12.2e} {:>10.3}", stride, label, loads / t, t * 1e9 / (iters as f64 * 4.0));
        }
        dev.free_all(&vk);
        return Ok(());
    }

    println!(
        "{:<16} {:>4} {:>7} {:>13} {:>10} {:>7}",
        "kernel", "wave", "actual", "instr/clk/SIMD", "TFLOP/s", "ms"
    );
    for (name, spv, instrs, flops) in [
        ("f32_fma", spirv::ML_F32, 8.0, 16.0),
        ("pk_fma_f16", spirv::ML_PK, 8.0, 32.0),
        ("dot(f16vec2)", spirv::ML_DOT2, 16.0, 64.0),
    ] {
        for wave in [32u32, 64u32] {
            let p = vk.pipe(name, spv, 20, wave)?;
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
            let t = median(ts);
            let actual = out.read::<f32>(1024, 1).first().copied().unwrap_or(0.0) as u32;
            let instr = threads * iters as f64 * instrs;
            let flop = threads * iters as f64 * flops;
            println!(
                "{name:<16} {wave:>4} {actual:>7} {:>13.3} {:>10.1} {:>7.2}",
                instr / t / simd_clk / 32.0,
                flop / t / 1e12,
                t * 1e3
            );
        }
    }
    dev.free_all(&vk);
    Ok(())
}
