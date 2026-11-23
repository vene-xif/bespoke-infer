//! Kernel self-tests against CPU references (oracle G1 at kernel level): every weight format through `mmv`,
//! dense and expert mode, on real tensors of the model.

use crate::gpu::{self, Arena, Gpu, Instance, Place, Push, Rec};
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
            let p = g.pipe("mmv", &[fmt, 1, 1, 0])?;
            let push = Push::new()
                .p(w.addr).p(xs.addr).p(ys.addr).p(tick.addr).p(idb.addr).p(scale.addr)
                .u(rb as u32).u(k as u32).u(out_rows as u32).u(nb as u32).u(k as u32).u(ldy as u32).u(1).u(eb as u32).u(0).u(0).f(1.0).u(0).p(tabs.addr);
            rec.dispatch(&g, &p, &push, (out_rows as u32, 1, nb as u32));
        } else {
            let p = g.pipe("mmv", &[fmt, 4, 0, 0])?;
            let push = Push::new()
                .p(w.addr).p(xs.addr).p(ys.addr).p(tick.addr).p(idb.addr).p(scale.addr)
                .u(rb as u32).u(k as u32).u(rows as u32).u(nb as u32).u(k as u32).u(ldy as u32).u(1).u(0).u(0).u(0).f(1.0).u(0).p(tabs.addr);
            rec.dispatch(&g, &p, &push, (rows.min(32768) as u32, rows.div_ceil(32768) as u32, 1));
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
        eprintln!("{:6} {name:34} {:?} rows {rows:6} k {k:5} max rel err {maxrel:.2e} {}", if ok { "ok" } else { "FAIL" }, info.ty, if expert { "(experts)" } else { "" });
        unsafe { g.device.destroy_fence(f, None) };
    }
    ensure!(fails == 0, "{fails} kernel checks failed");
    Ok(())
}
