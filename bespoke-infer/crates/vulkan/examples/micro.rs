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

    if args.first().map(|a| a == "gdn").unwrap_or(false) {
        // sequential scan vs chunked prefix over the same math
        let (tf, ff) = (7183usize, 2048usize);
        let mut gbuf = Arena::new(Place::Device, 2 * tf * ff * 4 + (16 << 20));
        let av = gbuf.alloc(&vk, tf * ff * 4)?;
        let bv = gbuf.alloc(&vk, tf * ff * 4)?;
        av.write::<f32>(0, &vec![0.9995f32; tf * ff]);
        bv.write::<f32>(0, &vec![0.001f32; tf * ff]);
        let hv = gbuf.alloc(&vk, ff * 4)?;
        let co = gbuf.alloc(&vk, 64 * ff * 4)?;
        let ci = gbuf.alloc(&vk, 64 * ff * 4)?;
        let p = vk.pipe("ml_gdn", spirv::ML_GDN, 56, 32)?;
        let mut rec = Rec::new(&vk)?;
        for (label, c, passes) in [("sequential (C=1)", 1usize, vec![0usize]), ("chunked C=64", 64usize, vec![1, 2, 3])] {
            let mut ts = vec![];
            for _ in 0..3 {
                rec.begin(&vk)?;
                let t0 = std::time::Instant::now();
                for pass in &passes {
                    let push = Push::new().ptr(av.addr).ptr(bv.addr).ptr(hv.addr).ptr(co.addr).ptr(ci.addr)
                        .i(tf as i32).i(ff as i32).i(c as i32).i(*pass as i32);
                    rec.dispatch(&vk, &p, &push, (ff as u32, c as u32, 1));
                }
                rec.run(&vk)?;
                ts.push(t0.elapsed().as_secs_f64());
            }
            let t = median(ts);
            println!("{label:<18} {:>8.2} ms   ({:.1} us per layer over 30)", t * 1e3, t * 1e6 / 30.0);
        }
        gbuf.free_all(&vk);
        dev.free_all(&vk);
        return Ok(());
    }
    if args.first().map(|a| a == "real").unwrap_or(false) {
        let mut wbuf = Arena::new(Place::DeviceOnly, 72 << 20);
        let gw = wbuf.alloc(&vk, 64 << 20)?;
        println!("{:<6} {:>9} {:>10} {:>10} {:>9}", "mode", "lds/fma", "GFMA/s", "GB/s", "vs mode0");
        let mut base = 0.0;
        for (mode, loads, fmas, label) in [(0, 20.0, 32.0, "0.625"), (1, 16.0, 64.0, "0.250")] {
            let p = vk.pipe("ml_real", spirv::ML_REAL, 24, 32)?;
            let mut rec = Rec::new(&vk)?;
            let push = || Push::new().ptr(out.addr).ptr(gw.addr).i(iters).i(mode);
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
            let fma = threads * iters as f64 * fmas;
            let gbs = threads * iters as f64 * 32.0 / t / 1e9;
            if mode == 0 { base = fma / t; }
            println!("{mode:<6} {label:>9} {:>10.1} {:>10.1} {:>9}", fma / t / 1e9, gbs,
                     format!("{:.2}x", (fma / t) / base));
        }
        wbuf.free_all(&vk);
        dev.free_all(&vk);
        return Ok(());
    }
    if args.first().map(|a| a == "mfma").unwrap_or(false) {
        // KHR_cooperative_matrix: 16x16x16 f16 x f16 -> f32 per subgroup per step (RDNA2 v_mfma).
        let mut sbuf = Arena::new(Place::Device, 4096);
        let scratch = sbuf.alloc(&vk, 2048)?;
        let vals: Vec<f32> = (0..512u32).map(|i| 1.0f32 + ((i * 37 + 11) % 256) as f32 * 0.001).collect();
        scratch.write::<f32>(0, &vals);
        let p = vk.pipe("ml_mfma", spirv::ML_MFMA, 28, 32)?;
        let mut rec = Rec::new(&vk)?;
        let push = || Push::new().ptr(scratch.addr).ptr(out.addr).i(iters).f(0.0).f(0.0);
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
        let flops = groups as f64 * iters as f64 * 16.0 * 16.0 * 16.0 * 2.0;
        println!("mfma 16x16x16 f16->f32: {:>10.1} TFLOP/s  ({} groups x {} iters, {:>8.2} ms)", flops / t / 1e12, groups, iters, t * 1e3);
        sbuf.free_all(&vk);
        dev.free_all(&vk);
        return Ok(());
    }
    if args.first().map(|a| a == "kv").unwrap_or(false) {
        let t_n = 4096i32;
        let nkv = 2i32;
        let bytes = (t_n * nkv * 256 * 2) as usize;
        let mut kbuf = Arena::new(Place::DeviceOnly, bytes + (1 << 20));
        let kc = kbuf.alloc(&vk, bytes)?;
        println!("{:<6} {:>9} {:>12} {:>10} {:>8}", "rows", "K bytes", "ms", "GB/s", "scale");
        let mut base = 0.0;
        for rows in [1i32, 2, 4, 8] {
            let p = vk.pipe("ml_kvreuse", spirv::ML_KVREUSE, 32, 32)?;
            let mut rec = Rec::new(&vk)?;
            let push = || Push::new().ptr(kc.addr).ptr(out.addr).i(nkv).i(rows).i(t_n).i(0);
            let grid = ((t_n / rows) as u32, nkv as u32, 1);
            rec.begin(&vk)?;
            rec.dispatch(&vk, &p, &push(), grid);
            rec.run(&vk)?;
            let mut ts = vec![];
            for _ in 0..5 {
                rec.begin(&vk)?;
                rec.dispatch(&vk, &p, &push(), grid);
                let t0 = std::time::Instant::now();
                rec.run(&vk)?;
                ts.push(t0.elapsed().as_secs_f64());
            }
            let t = median(ts);
            // K bytes actually read: each workgroup walks up to its last row's position
            let groups_n = (t_n / rows) as f64;
            let keys: f64 = (0..(t_n / rows) as i64).map(|g| ((g + 1) * rows as i64).min(t_n as i64) as f64).sum();
            let gb = keys * nkv as f64 * 512.0 / 1e9;
            if rows == 1 { base = t; }
            println!("{rows:<6} {gb:>9.2} {:>12.2} {:>10.1} {:>8.2}x", t * 1e3, gb / t,
                     format!("{:.2}x", base / t));
        }
        kbuf.free_all(&vk);
        dev.free_all(&vk);
        return Ok(());
    }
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
        for (mode, loads, fmas, label) in [(0, 20.0, 32.0, "0.625"), (1, 16.0, 64.0, "0.250"), (2, 24.0, 128.0, "0.188"), (3, 0.0, 32.0, "0")] {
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
