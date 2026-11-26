//! Kernel self-tests against CPU references (oracle G1 at kernel level): every weight format through `mmv`,
//! dense and expert mode, on real tensors of the model.

use crate::gpu::{self, Arena, Gpu, Instance, Place, Push, Rec, Slice};
use ash::vk;
use crate::model::{fmt_of, Model};
use anyhow::{ensure, Result};
use bespoke_sdk_weights::gguf_dequant;

fn lcg(s: &mut u64) -> f32 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*s >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
}

pub fn run(model: &Model, device: &str, filter: &str) -> Result<()> {
    let inst = Instance::new()?;
    let g = Gpu::open(&inst, device, 0)?;
    eprintln!("selftest on {}", g.name);
    let cases: &[(&str, usize)] = &[
        ("output.weight", 201024),
        ("output.weight", 300),
        ("blk.0.attn_k.weight", 0),
        ("blk.0.attn_q.weight", 0),
        ("blk.19.attn_q.weight", 0),
        ("blk.0.attn_sink_proj.weight", 0),
        ("blk.0.ffn_gate_inp.weight", 0),
        ("blk.5.attn_k_conv_proj.weight", 0),
        ("blk.8.loop_q_ctrl_gain.weight", 0),
        ("blk.8.loop_q_ctrl_down.weight", 0),
        ("blk.0.ffn_gate_up_exps.weight", 0),
        ("blk.1.ffn_gate_up_exps.weight", 0),
        ("blk.4.ffn_gate_up_exps.weight", 0),
        ("blk.9.ffn_gate_up_exps.weight", 0),
        ("blk.0.ffn_down_exps.weight", 0),
        ("blk.20.ffn_down_exps.weight", 0),
    ];
    let mut arena = Arena::new(Place::Device, 512 << 20);
    let tw = crate::tables::words();
    let tabs = arena.alloc(&g, tw.len() * 4)?;
    tabs.write(0, &tw);
    let mut seed = 7u64;
    let mut fails = 0;
    for &(name, rows_limit) in cases {
      for kern in ["mmv", "mmv3", "mmv4", "mmv6", "mmv7", "mmv7moe"] {
        if !name.contains(filter) {
            continue;
        }
        let info = model.gguf.info(name)?.clone();
        let fmt = fmt_of(info.ty)?;
        let k = info.dims[0];
        let total_rows = info.dims[1];
        let expert = info.dims.len() == 3;
        // dense: rows_limit rows (0: up to 512); expert: expert 0..3, first 64 rows of each, via MOE mode
        let rows = if rows_limit > 0 { rows_limit.min(total_rows) } else { total_rows.min(512) };
        let rb = info.row_bytes();
        let all = model.gguf.bytes(name)?;
        let nexp = if expert { 4 } else { 1 };
        let eb = if expert { rb * total_rows } else { 0 };
        let wbytes = if expert { eb * nexp } else { rb * rows };
        let w = arena.alloc(&g, wbytes)?;
        w.write(0, &all[..wbytes]);
        let nb = if expert { 8 } else { 3 };
        let x: Vec<f32> = (0..nb * k).map(|_| lcg(&mut seed)).collect();
        let xs = arena.alloc(&g, x.len() * 4)?;
        xs.write(0, &x);
        let out_rows = if expert { rows.min(64) } else { rows };
        let ys = arena.alloc(&g, nb * total_rows.max(out_rows) * 4)?;
        let ids: Vec<u32> = (0..nb as u32).map(|i| i % nexp as u32).collect();
        let idb = arena.alloc(&g, 64)?;
        idb.write(0, &ids);
        let scale = arena.alloc(&g, 512)?;
        let sc: Vec<f32> = (0..128).map(|i| 1.0 + i as f32 * 0.01).collect();
        scale.write(0, &sc);
        let tick = arena.alloc(&g, 256)?;
        tick.write(0, &[nb as u32 / 8; 4]);
        let mut rec = Rec::new(&g, false)?;
        rec.begin(&g, false)?;
        let ldy = out_rows;
        if expert {
            let sp = gpu::mmv3_spec(rb, k, 1);
            let s4 = gpu::mmv4_spec(rb, k, 8);
            if kern == "mmv6" && !gpu::mmv6_fmt(fmt) || kern == "mmv7" || kern == "mmv7moe" && fmt < 6 {
                continue;
            }
            if kern == "mmv7moe" {
                // items grouped by expert: pairs with the same expert in one item (list sorted by expert)
                let mut order: Vec<u32> = (0..nb as u32).collect();
                order.sort_by_key(|&i| ids[i as usize]);
                let mut items: Vec<u32> = vec![0; 4];
                let mut i = 0;
                while i < order.len() {
                    let e = ids[order[i] as usize];
                    let mut j = i;
                    while j < order.len() && ids[order[j] as usize] == e {
                        j += 1;
                    }
                    items.extend([e, i as u32, (j - i) as u32]);
                    i = j;
                }
                let ni = (items.len() - 4) / 3;
                items[0] = ni as u32;
                let lb = arena.alloc(&g, 64 * 4)?;
                lb.write(0, &order);
                let ib = arena.alloc(&g, items.len() * 4)?;
                ib.write(0, &items);
                let p = g.pipe("mmv7", &[fmt, 8, (k / 32) as u32, 4, 256, 1])?;
                let push = Push::new()
                    .p(w.addr).p(xs.addr).p(ys.addr).p(tick.addr).p(idb.addr).p(scale.addr)
                    .u(rb as u32).u(k as u32).u(out_rows as u32).u(0).u(k as u32).u(ldy as u32).u(1).u(eb as u32).u(0).u(0).f(1.0).u(0).p(tabs.addr).p(lb.addr).p(ib.addr);
                rec.dispatch(&g, &p, &push, (out_rows.div_ceil(32) as u32, ni as u32, 1));
            } else {
            let (p, wgs) = match kern {
                "mmv6" => (g.pipe("mmv6", &gpu::mmv6_spec(fmt, true, k, 4))?, out_rows.div_ceil(32)),
                "mmv" => (g.pipe("mmv", &[fmt, 1, 1, 0])?, out_rows),
                "mmv3" => (g.pipe("mmv3", &[fmt, 1, 1, sp[0], sp[1], 1, sp[2]])?, out_rows.div_ceil(sp[0] as usize)),
                _ => (g.pipe("mmv4", &[fmt, 1, s4[0], s4[1], s4[2], 0])?, out_rows.div_ceil(8)),
            };
            let push = Push::new()
                .p(w.addr).p(xs.addr).p(ys.addr).p(tick.addr).p(idb.addr).p(scale.addr)
                .u(rb as u32).u(k as u32).u(out_rows as u32).u(nb as u32).u(k as u32).u(ldy as u32).u(1).u(eb as u32).u(0).u(0).f(1.0).u(0).p(tabs.addr);
            rec.dispatch(&g, &p, &push, (wgs as u32, 1, nb as u32));
            }
        } else {
            let sp = gpu::mmv3_spec(rb, k, 4);
            if kern == "mmv4" || kern == "mmv6" && !(gpu::mmv6_fmt(fmt) && k % 256 == 0) || kern == "mmv7" && !(gpu::mmv7_fmt(fmt) && k % 256 == 0) {
                continue; // mmv4: covered by the expert cases and the bench
            }
            if kern == "mmv7" {
                let p = g.pipe("mmv7", &gpu::mmv7_spec(fmt, 4, k, 4))?;
                let wgs = rows.div_ceil(32);
                let push = Push::new()
                    .p(w.addr).p(xs.addr).p(ys.addr).p(tick.addr).p(idb.addr).p(scale.addr)
                    .u(rb as u32).u(k as u32).u(rows as u32).u(nb as u32).u(k as u32).u(ldy as u32).u(1).u(0).u(0).u(0).f(1.0).u(0).p(tabs.addr);
                rec.dispatch(&g, &p, &push, (wgs.min(32768) as u32, wgs.div_ceil(32768) as u32, 1));
            } else if kern == "mmv6" {
                // batch-1 kernel: one dispatch per input row (b0)
                let p = g.pipe("mmv6", &gpu::mmv6_spec(fmt, false, k, 4))?;
                let wgs = rows.div_ceil(32);
                for b0 in 0..nb as u32 {
                    let push = Push::new()
                        .p(w.addr).p(xs.addr).p(ys.addr).p(tick.addr).p(idb.addr).p(scale.addr)
                        .u(rb as u32).u(k as u32).u(rows as u32).u(nb as u32).u(k as u32).u(ldy as u32).u(1).u(0).u(b0).u(0).f(1.0).u(0).p(tabs.addr);
                    rec.dispatch(&g, &p, &push, (wgs.min(32768) as u32, wgs.div_ceil(32768) as u32, 1));
                }
            } else {
            let p = if kern == "mmv" { g.pipe("mmv", &[fmt, 4, 0, 0])? } else { g.pipe("mmv3", &[fmt, 4, 0, sp[0], sp[1], 1, sp[2]])? };
            let wgs = if kern == "mmv" { rows } else { rows.div_ceil(sp[0] as usize) };
            let push = Push::new()
                .p(w.addr).p(xs.addr).p(ys.addr).p(tick.addr).p(idb.addr).p(scale.addr)
                .u(rb as u32).u(k as u32).u(rows as u32).u(nb as u32).u(k as u32).u(ldy as u32).u(1).u(0).u(0).u(0).f(1.0).u(0).p(tabs.addr);
            rec.dispatch(&g, &p, &push, (wgs.min(32768) as u32, wgs.div_ceil(32768) as u32, 1));
            }
        }
        rec.end(&g)?;
        let f = g.fence()?;
        gpu::submit(&g, g.cq, rec.cb, f)?;
        gpu::wait(&g, f, 0)?;
        let y: Vec<f32> = ys.read(0, nb * ldy);
        // CPU reference
        let mut row = vec![0f32; k];
        let mut maxrel = 0f64;
        let check_rows: Vec<usize> = if out_rows > 64 { (0..32).chain(out_rows - 32..out_rows).collect() } else { (0..out_rows).collect() };
        for b in 0..nb {
            let e = if expert { ids[b] as usize } else { 0 };
            for &r in &check_rows {
                let off = e * eb + r * rb;
                gguf_dequant::dequant(info.ty, &all[off..off + rb], &mut row)?;
                let xr = &x[b * k..(b + 1) * k];
                let mut s = 0f64;
                let mut mag = 0f64;
                for i in 0..k {
                    s += row[i] as f64 * xr[i] as f64;
                    mag += (row[i] as f64 * xr[i] as f64).abs();
                }
                if expert {
                    s *= sc[e] as f64;
                    mag *= sc[e] as f64;
                }
                let got = y[b * ldy + r] as f64;
                let rel = (got - s).abs() / (mag + 1e-6);
                maxrel = maxrel.max(rel);
            }
        }
        let ok = maxrel < 1e-5;
        if !ok {
            fails += 1;
        }
        eprintln!("{kern:5} {:6} {name:34} {:?} rows {rows:6} k {k:5} max rel err {maxrel:.2e} {}", if ok { "ok" } else { "FAIL" }, info.ty, if expert { "(experts)" } else { "" });
        unsafe { g.device.destroy_fence(f, None) };
      }
    }
    ensure!(fails == 0, "{fails} kernel checks failed");
    Ok(())
}

/// mmv7 determinism stress (dense, 2 rows, n from the tick as in the engine): `reps` identical dispatches per
/// (tensor, waves), each output copied aside, all compared bitwise with the first.
pub fn mmv7_stress(model: &Model, device: &str, reps: usize) -> Result<()> {
    let inst = Instance::new()?;
    let g = Gpu::open(&inst, device, 0)?;
    eprintln!("mmv7 stress on {}", g.name);
    let mut arena = Arena::new(Place::Device, 512 << 20);
    let tw = crate::tables::words();
    let tabs = arena.alloc(&g, tw.len() * 4)?;
    tabs.write(0, &tw);
    let mut seed = 11u64;
    for name in ["blk.0.ffn_gate_inp.weight", "blk.0.attn_sink_proj.weight", "blk.8.loop_q_ctrl_down.weight", "blk.5.attn_k_conv_proj.weight", "output.weight", "blk.0.attn_q.weight"] {
        let info = model.gguf.info(name)?.clone();
        let fmt = fmt_of(info.ty)?;
        let (k, rows, rb) = (info.dims[0], info.dims[1], info.row_bytes());
        if !(gpu::mmv7_fmt(fmt) && k % 256 == 0) {
            continue;
        }
        let all = model.gguf.bytes(name)?;
        let w = arena.alloc(&g, rb * rows)?;
        w.write(0, &all[..rb * rows]);
        let nb = 2usize;
        let x: Vec<f32> = (0..nb * k).map(|_| lcg(&mut seed)).collect();
        let xs = arena.alloc(&g, x.len() * 4)?;
        xs.write(0, &x);
        let ys = arena.alloc(&g, nb * rows * 4)?;
        let outs = arena.alloc(&g, reps * nb * rows * 4)?;
        let tick = arena.alloc(&g, 256)?;
        tick.write(0, &[nb as u32; 4]);
        for wv in [1u32, 2, 4, 8] {
            let mut rec = Rec::new(&g, false)?;
            rec.begin(&g, false)?;
            let p = g.pipe("mmv7", &gpu::mmv7_spec(fmt, nb as u32, k, wv))?;
            let wgs = rows.div_ceil(8 * wv as usize);
            let push = Push::new()
                .p(w.addr).p(xs.addr).p(ys.addr).p(tick.addr).p(tick.addr).p(tabs.addr)
                .u(rb as u32).u(k as u32).u(rows as u32).u(nb as u32).u(k as u32).u(rows as u32).u(1).u(0).u(0).u(0).f(1.0).u(1).p(tabs.addr);
            for i in 0..reps {
                rec.dispatch(&g, &p, &push, (wgs.min(32768) as u32, wgs.div_ceil(32768) as u32, 1));
                rec.copy(&g, &ys, &outs.sub(i * nb * rows * 4, nb * rows * 4), nb * rows * 4);
            }
            rec.end(&g)?;
            let f = g.fence()?;
            gpu::submit(&g, g.cq, rec.cb, f)?;
            gpu::wait(&g, f, 0)?;
            let all_out: Vec<f32> = outs.read(0, reps * nb * rows);
            let first = &all_out[..nb * rows];
            let mut bad = 0;
            let mut worst = 0f32;
            for i in 1..reps {
                let o = &all_out[i * nb * rows..(i + 1) * nb * rows];
                let d = first.iter().zip(o).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                if d > 0.0 || o.iter().zip(first).any(|(a, b)| a.to_bits() != b.to_bits()) {
                    bad += 1;
                    worst = worst.max(d);
                }
            }
            eprintln!("{name:28} {:?} waves {wv}: {bad}/{} runs differ from the first (max |diff| {worst:.3e})", info.ty, reps - 1);
            unsafe { g.device.destroy_fence(f, None) };
        }
    }
    Ok(())
}

/// Mat-vec bandwidth benchmark: GB/s of weight bytes for kernel variants on real tensors (decode, NB = 1).
pub fn bench(model: &Model, device: &str) -> Result<()> {
    let inst = Instance::new()?;
    let g = Gpu::open(&inst, device, 0)?;
    let mut arena = Arena::new(Place::DeviceOnly, 0);
    let mut host = Arena::new(Place::Device, 0);
    let tw = crate::tables::words();
    let tabs = host.alloc(&g, tw.len() * 4)?;
    tabs.write(0, &tw);
    let ones = host.alloc(&g, 4096 * 4)?;
    ones.write(0, &vec![1f32; 4096]);
    let ids = host.alloc(&g, 64 * 4)?;
    ids.write(0, &(0..64u32).map(|i| i * 13 % 128).collect::<Vec<_>>());
    let tick = host.alloc(&g, 256)?;
    tick.write(0, &[1u32; 4]);
    let x = arena.alloc(&g, 16 * 4608 * 4)?;
    let y = arena.alloc(&g, 16 * 201024 * 4)?;
    let pool = g.fence()?;
    let only = std::env::var("BENCH_ONLY").ok();
    for (name, moe) in [("blk.0.ffn_gate_inp.weight", false), ("blk.8.loop_q_ctrl_down.weight", false), ("blk.8.loop_q_ctrl_gain.weight", false), ("output.weight", false), ("blk.0.attn_q.weight", false), ("blk.0.attn_output.weight", false), ("blk.1.ffn_gate_up_exps.weight", true), ("blk.9.ffn_gate_up_exps.weight", true), ("blk.0.ffn_down_exps.weight", true)] {
        if only.as_ref().is_some_and(|o| !name.contains(o.as_str())) {
            continue;
        }
        let info = model.gguf.info(name)?.clone();
        let data = model.gguf.bytes(name)?;
        let w = host.alloc(&g, data.len())?;
        w.write(0, data);
        let fmt = fmt_of(info.ty)?;
        let rb = info.row_bytes();
        let k = info.dims[0];
        let m = info.dims[1];
        let eb = if moe { rb * m } else { 0 };
        let pairs = if moe { 8u32 } else { 1 };
        let bytes = rb * m * pairs as usize;
        let mut variants: Vec<(String, &'static str, Vec<u32>, usize)> = vec![("mmv".into(), "mmv", vec![fmt, 1, moe as u32, 0], m)];
        for r in [4u32, 8, 16, 32] {
            let rw = ((rb + 7) / 4) as u32;
            if r as usize * rw as usize > 8192 {
                continue;
            }
            if r != 8 && r != 16 {
                continue;
            }
            for bw in [0u32, 1, 2, 3] {
                let tag = ["", " raw", " notab", " constx"][bw as usize];
                variants.push((format!("mmv3 R{r}{tag}"), "mmv3", vec![fmt, 1, moe as u32, r, rw, 1, 0, bw], m.div_ceil(r as usize)));
                if bw == 0 {
                    let kx = if k * 4 <= 18 * 1024 { k as u32 } else { 0 };
                    variants.push((format!("mmv3 R{r} xlds"), "mmv3", vec![fmt, 1, moe as u32, r, rw, 1, kx, 0], m.div_ceil(r as usize)));
                }
            }
        }
        for r in [8u32, 16] {
            let sp = gpu::mmv4_spec(rb, k, r as usize);
            if (sp[0] * sp[1]) as usize * 4 <= 28 * 1024 && sp[2] <= 4 {
                variants.push((format!("mmv4 R{r}"), "mmv4", vec![fmt, moe as u32, sp[0], sp[1], sp[2], 0], m.div_ceil(r as usize)));
                for npw in [72u32, 144, 288] {
                    variants.push((format!("mmv4p R{r} W{npw}"), "mmv4p", vec![fmt, moe as u32, sp[0], sp[1], sp[2], 1], npw as usize));
                }
            }
        }
        if gpu::mmv6_fmt(fmt) && k % 256 == 0 || moe && gpu::mmv6_fmt(fmt) {
            for (wv, sg, ko) in [(4u32, 0u32, 0u32), (8, 0, 0), (8, 0, 1)] {
                let mut sp = gpu::mmv6_spec(fmt, moe, k, wv);
                sp[7] = sg;
                sp[9] = ko;
                variants.push((format!("mmv6 w{wv} s{sg} ko{ko}"), "mmv6", sp, m.div_ceil(8 * wv as usize)));
            }
        }
        if !moe && gpu::mmv7_fmt(fmt) && k % 256 == 0 {
            for wv in [1u32, 2, 4, 8] {
                variants.push((format!("mmv7 nb4 w{wv}"), "mmv7", gpu::mmv7_spec(fmt, 4, k, wv), m.div_ceil(8 * wv as usize)));
            }
            variants.push(("mmv nb4".into(), "mmv", vec![fmt, 4, 0, 0], m));
        }
        variants.retain(|v| v.1 != "mmv3" || !v.0.contains(' ') || v.0.ends_with("R8") || v.0.ends_with("R16"));
        for (label, kern, spec, wgs) in variants {
            let p = g.pipe(if kern == "mmv4p" { "mmv4" } else { kern }, &spec)?;
            let rows_n = if label.contains("nb4") { 4 } else { pairs };
            let push = Push::new()
                .p(w.addr).p(x.addr).p(y.addr).p(tick.addr).p(ids.addr).p(ones.addr)
                .u(rb as u32).u(k as u32).u(m as u32).u(rows_n).u(k as u32).u(m as u32).u(8).u(eb as u32).u(0).u(0).f(1.0).u(0).p(tabs.addr);
            let mut rec = Rec::new(&g, false)?;
            let reps = 20;
            rec.begin(&g, true)?;
            for _ in 0..reps {
                let grid = if kern == "mmv4p" { (wgs as u32, 1, 1) } else { (wgs.min(32768) as u32, wgs.div_ceil(32768) as u32, pairs) };
                rec.dispatch(&g, &p, &push, grid);
            }
            rec.end(&g)?;
            gpu::submit(&g, g.cq, rec.cb, pool)?;
            gpu::wait(&g, pool, 0)?;
            let mut prof = std::collections::BTreeMap::new();
            rec.profile(&g, &mut prof)?;
            let (ns, c) = prof.values().next().copied().unwrap_or((0.0, 1));
            let per = ns / c as f64;
            eprintln!("{name:32} {label:14} {:8.1} us  {:6.1} GB/s", per / 1e3, bytes as f64 / per);
        }
    }
    Ok(())
}

/// Grid barrier check (gridtest.comp): every element must equal `phases`; also the time per phase (barrier cost).
pub fn gridtest(device: &str, nwg: u32, phases: u32, n: usize) -> Result<()> {
    let inst = Instance::new()?;
    let g = Gpu::open(&inst, device, 0)?;
    let mut host = Arena::new(Place::Device, 0);
    let a = host.alloc(&g, n * 4)?;
    let b = host.alloc(&g, n * 4)?;
    let bar = host.alloc(&g, 64)?;
    a.write(0, &vec![0f32; n]);
    b.write(0, &vec![0f32; n]);
    bar.write(0, &[0u32; 16]);
    let p = g.pipe("gridtest", &[])?;
    // GRID_DISPATCH=1: one dispatch per phase with a barrier between (the engine's current pattern)
    let per = std::env::var("GRID_DISPATCH").is_ok();
    let mut rec = Rec::new(&g, false)?;
    rec.begin(&g, false)?;
    if per {
        for k in 0..phases {
            let push = Push::new().p(a.addr).p(b.addr).p(bar.addr).u(n as u32).u(1).u(nwg).u(k);
            rec.dispatch(&g, &p, &push, (nwg, 1, 1));
        }
    } else {
        let push = Push::new().p(a.addr).p(b.addr).p(bar.addr).u(n as u32).u(phases).u(nwg).u(0);
        rec.dispatch(&g, &p, &push, (nwg, 1, 1));
    }
    rec.end(&g)?;
    let f = g.fence()?;
    let t0 = std::time::Instant::now();
    gpu::submit(&g, g.cq, rec.cb, f)?;
    gpu::wait(&g, f, 0)?;
    let dt = t0.elapsed().as_secs_f64();
    let out: Vec<f32> = if phases % 2 == 0 { a.read(0, n) } else { b.read(0, n) };
    let bad = out.iter().filter(|&&v| v != phases as f32).count();
    eprintln!("gridtest on {}: {nwg} workgroups, {phases} phases in {:.1} ms ({:.2} us per phase), mismatches {bad} / {n}", g.name, dt * 1e3, dt * 1e6 / phases as f64);
    ensure!(bad == 0, "grid barrier failed");
    Ok(())
}

/// Cross-card sync through host memory imported by both devices (xsync.comp): ping-pong round trips for several
/// payload sizes, bulk host read / write bandwidth per card, and the host-mediated fallback (fence -> submit).
pub fn xsync(card_a: &str, card_b: &str) -> Result<()> {
    let inst = Instance::new()?;
    let gs = [Gpu::open(&inst, card_a, 0)?, Gpu::open(&inst, card_b, 1)?];
    // host-mediated hop first, before any host import (imported host memory adds ~14 us per MB to every submit)
    {
        let p0: Vec<_> = gs.iter().map(|g| g.pipe("xsync", &[])).collect::<Result<_>>()?;
        let mut ars = vec![];
        let mut cbs = vec![];
        let fs: Vec<vk::Fence> = gs.iter().map(|g| g.fence()).collect::<Result<_>>()?;
        for c in 0..2 {
            let g = &gs[c];
            let mut a = Arena::new(Place::Device, 0);
            let o = a.alloc(g, 256)?;
            let mut rec = Rec::new(g, false)?;
            rec.begin(g, false)?;
            let push = Push::new().p(0).p(o.addr).p(o.addr).p(o.addr).u(3).u(0).u(0).u(0);
            rec.dispatch(g, &p0[c], &push, (1, 1, 1));
            rec.end(g)?;
            cbs.push(rec);
            ars.push(a);
        }
        for (label, both) in [("A <-> B", true), ("A only (submit -> fence)", false)] {
            let n = 1000;
            let t0 = std::time::Instant::now();
            for _ in 0..n {
                for c in 0..(if both { 2 } else { 1 }) {
                    gpu::submit(&gs[c], gs[c].cq, cbs[c].cb, fs[c])?;
                    gpu::wait(&gs[c], fs[c], 1_000_000)?;
                }
            }
            let per = t0.elapsed().as_secs_f64() * 1e6 / n as f64 / if both { 2.0 } else { 1.0 };
            eprintln!("  host-mediated, no imports, {label}: {per:.1} us per hop");
        }
    }
    let region = 16usize << 20;
    let hm = gpu::HostMem::new(4096 + 2 * region)?;
    unsafe { std::ptr::write_bytes(hm.ptr, 0, hm.bytes) };
    let sl: Vec<Slice> = gs.iter().map(|g| g.import_host(hm.ptr, hm.bytes)).collect::<Result<_>>()?;
    let mut outs = vec![];
    let mut arenas = vec![];
    for g in &gs {
        let mut a = Arena::new(Place::Device, 0);
        outs.push(a.alloc(g, 256)?);
        arenas.push(a);
    }
    let shader: &'static str = if std::env::var("XSYNC_NT").is_ok() { "xsync_nt" } else { "xsync" };
    let pipes: Vec<_> = gs.iter().map(|g| g.pipe(shader, &[])).collect::<Result<_>>()?;
    let fences: Vec<vk::Fence> = gs.iter().map(|g| g.fence()).collect::<Result<_>>()?;
    let area = |c: usize, ci: usize| sl[c].addr + 4096 + (ci * region) as u64;
    // run both cards concurrently: per card (role, iters, nwords, workgroups); returns wall time
    let run = |cfg: [(u32, u32, u32, u32); 2]| -> Result<f64> {
        unsafe { std::ptr::write_bytes(hm.ptr, 0, 4096) };
        let mut recs = vec![];
        for c in 0..2 {
            let g = &gs[c];
            outs[c].write(0, &[0u32; 64]);
            let (role, iters, nwords, wgs) = cfg[c];
            if wgs == 0 {
                recs.push(None);
                continue;
            }
            let mut rec = Rec::new(g, false)?;
            rec.begin(g, false)?;
            let push = Push::new().p(sl[c].addr).p(area(c, c)).p(area(c, 1 - c)).p(outs[c].addr).u(role).u(iters).u(nwords).u(2_000_000);
            rec.dispatch(g, &pipes[c], &push, (wgs, 1, 1));
            rec.end(g)?;
            recs.push(Some(rec));
        }
        let t0 = std::time::Instant::now();
        for c in 0..2 {
            if let Some(r) = &recs[c] {
                gpu::submit(&gs[c], gs[c].cq, r.cb, fences[c])?;
            }
        }
        for c in 0..2 {
            if recs[c].is_some() {
                gpu::wait(&gs[c], fences[c], 1_000_000)?;
            }
        }
        let dt = t0.elapsed().as_secs_f64();
        for c in 0..2 {
            if let Some(r) = &recs[c] {
                unsafe { gs[c].device.free_command_buffers(gs[c].pool, &[r.cb]) };
            }
        }
        Ok(dt)
    };
    eprintln!("xsync: A = {}, B = {}", gs[0].name, gs[1].name);
    if shader == "xsync_nt" {
        // host <-> GPU: (4) GPU polls a flag the host sets after 20 ms; (5) GPU sets a flag, the host polls it and acks
        let words = hm.ptr as *mut u32;
        for c in 0..2 {
            for role in [4u32, 5] {
                unsafe { std::ptr::write_bytes(hm.ptr, 0, 4096) };
                let g = &gs[c];
                outs[c].write(0, &[0u32; 4]);
                let mut rec = Rec::new(g, false)?;
                rec.begin(g, false)?;
                let push = Push::new().p(sl[c].addr).p(area(c, c)).p(area(c, 1 - c)).p(outs[c].addr).u(role).u(0).u(0).u(200_000_000);
                rec.dispatch(g, &pipes[c], &push, (1, 1, 1));
                rec.end(g)?;
                gpu::submit(g, g.cq, rec.cb, fences[c])?;
                let t0 = std::time::Instant::now();
                let mut seen = None;
                if role == 4 {
                    std::thread::sleep(std::time::Duration::from_millis(20));
                    unsafe { std::ptr::write_volatile(words.add(128), 1) };
                } else {
                    while t0.elapsed().as_secs_f64() < 2.0 {
                        if unsafe { std::ptr::read_volatile(words.add(64)) } != 0 {
                            seen = Some(t0.elapsed().as_secs_f64() * 1e6);
                            unsafe { std::ptr::write_volatile(words.add(128), 1) };
                            break;
                        }
                    }
                    if seen.is_none() {
                        unsafe { std::ptr::write_volatile(words.add(128), 1) };
                    }
                }
                gpu::wait(g, fences[c], 1_000_000)?;
                let polls: u32 = outs[c].read::<u32>(0, 1)[0];
                eprintln!("  card {}: role {role}: GPU polls {polls} ({}), host saw GPU flag: {:?} us, total {:.1} ms",
                    c, if polls >= 200_000_000 { "timed out" } else { "saw host flag" }, seen, t0.elapsed().as_secs_f64() * 1e3);
                unsafe { g.device.free_command_buffers(g.pool, &[rec.cb]) };
            }
        }
    }
    for (nwords, iters) in [(0u32, 4000u32), (2304, 2000), (8 * 2304, 1000), (64 * 2304, 200)] {
        run([(0, 20, nwords, 1), (1, 20, nwords, 1)])?; // warm-up
        let dt = run([(0, iters, nwords, 1), (1, iters, nwords, 1)])?;
        let o: Vec<Vec<u32>> = outs.iter().map(|o| o.read(0, 2)).collect();
        eprintln!(
            "  ping-pong {:7} B payload: {:8.2} us per round trip ({:.2} us one way); timed out at iteration A {} B {} (0 = none), bad words A {} B {}",
            nwords * 4, dt * 1e6 / iters as f64, dt * 1e6 / iters as f64 / 2.0, o[0][0], o[1][0], o[0][1], o[1][1]
        );
    }
    let words = (region / 4) as u32;
    for (c, name) in [(0usize, "A"), (1, "B")] {
        for (role, what) in [(2u32, "reads host"), (3, "writes host")] {
            let mut cfg = [(0u32, 0u32, 0u32, 0u32); 2];
            cfg[c] = (role, 8, words, 144);
            let dt = run(cfg)?;
            eprintln!("  card {name} {what}: {:.2} GB/s (16 MiB x 8)", 8.0 * region as f64 / dt / 1e9);
        }
    }
    // host-mediated hop: empty dispatch on one card, wait for its fence (spin), then the other card
    let mut cbs = vec![];
    for c in 0..2 {
        let g = &gs[c];
        let mut rec = Rec::new(g, false)?;
        rec.begin(g, false)?;
        let push = Push::new().p(sl[c].addr).p(area(c, c)).p(area(c, 1 - c)).p(outs[c].addr).u(3).u(0).u(0).u(0);
        rec.dispatch(g, &pipes[c], &push, (1, 1, 1));
        rec.end(g)?;
        cbs.push(rec);
    }
    let n = 500;
    let t0 = std::time::Instant::now();
    for _ in 0..n {
        for c in 0..2 {
            gpu::submit(&gs[c], gs[c].cq, cbs[c].cb, fences[c])?;
            gpu::wait(&gs[c], fences[c], 1_000_000)?;
        }
    }
    let dt = t0.elapsed().as_secs_f64();
    eprintln!("  host-mediated: {:.1} us per A->B->A round trip ({:.1} us per hop)", dt * 1e6 / n as f64, dt * 1e6 / n as f64 / 2.0);
    Ok(())
}

/// Streaming read bandwidth of a 256 MiB VRAM buffer (membw.comp) for several workgroup counts.
pub fn membw(device: &str) -> Result<()> {
    let inst = Instance::new()?;
    let g = Gpu::open(&inst, device, 0)?;
    let mut a = Arena::new(Place::DeviceOnly, 0);
    let bytes = 256usize << 20;
    let src = a.alloc(&g, bytes)?;
    let dst = a.alloc(&g, 1 << 20)?;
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
        eprintln!("membw {}: {} loads, {nwg} workgroups: {:.1} GB/s", g.name, ["vec4", "dword", "u16", "u8"][mode as usize], bytes as f64 / (ns / c as f64));
    }
    }
    Ok(())
}
