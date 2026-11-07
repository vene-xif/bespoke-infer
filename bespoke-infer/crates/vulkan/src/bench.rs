//! EXL3 gemv micro-benchmark: real tensors from a checkpoint, batched as the engine batches them, every gemv shader
//! variant timed (median of repeated submissions of `iters` back-to-back batches) and checked against variant 0.

use crate::rt::{Arena, Place, Push, Rec};
use crate::{spirv, Vk};
use anyhow::{Context, Result};
use bespoke_exl3::{Bits, Codebook};
use bespoke_model::Checkpoint;

pub struct Variant {
    pub name: &'static str,
    pub spirv: &'static [u8],
    /// Workgroup size in subgroups of 32 (k-tiles in flight per workgroup).
    pub warps: usize,
}

pub fn variants() -> Vec<Variant> {
    vec![
        Variant { name: "v1", spirv: spirv::EXL3_GEMV, warps: 4 },
        Variant { name: "v2", spirv: spirv::EXL3_GEMV2, warps: 4 },
        Variant { name: "v3", spirv: spirv::EXL3_GEMV3, warps: 4 },
        Variant { name: "v4", spirv: spirv::EXL3_GEMV4, warps: 4 },
        Variant { name: "v5", spirv: spirv::EXL3_GEMV5, warps: 4 },
        Variant { name: "v6", spirv: spirv::EXL3_GEMV6, warps: 4 },
        Variant { name: "v7", spirv: spirv::EXL3_GEMV7, warps: 4 },
        Variant { name: "stream", spirv: spirv::EXL3_GEMV_STREAM, warps: 4 },
    ]
}

/// Cost of one tiny dispatch + barrier (the engine records ~880 per token).
pub fn overhead(gpu: &str) -> Result<()> {
    let vk = Vk::new(gpu)?;
    let mut dev = Arena::new(Place::Device, 16 << 20);
    let add = vk.pipe("add", spirv::ADD, 24, 32)?;
    let h = dev.alloc(&vk, 1 << 16)?;
    let mut rec = Rec::new(&vk)?;
    for n in [1usize, 100, 1000] {
        let mut ts = vec![];
        for _ in 0..5 {
            rec.begin(&vk)?;
            for _ in 0..n {
                rec.dispatch(&vk, &add, &Push::new().ptr(h.addr).ptr(h.addr + 32768).i(2048), (8, 1, 1));
            }
            let t0 = std::time::Instant::now();
            rec.run(&vk)?;
            ts.push(t0.elapsed().as_secs_f64());
        }
        ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!("{n:5} dispatches: {:8.1} us total, {:5.2} us each", ts[2] * 1e6, ts[2] * 1e6 / n as f64);
    }
    dev.free_all(&vk);
    Ok(())
}

/// One batch: tensor prefixes (all with the same input), e.g. ["...in_proj_qkv", "...in_proj_z"].
pub fn run(ck: &Checkpoint, gpu: &str, batches: &[Vec<String>], iters: usize, which: &[String]) -> Result<()> {
    let vk = Vk::new(gpu)?;
    let mut dev = Arena::new(Place::Device, 1 << 30);
    let rot_in = vk.pipe("rot_in", spirv::EXL3_ROT_IN, 64, 32)?;
    let rot_out = vk.pipe("rot_out", spirv::EXL3_ROT_OUT, 48, 32)?;
    let vs: Vec<Variant> = variants().into_iter().filter(|v| which.is_empty() || which.iter().any(|w| w == v.name)).collect();
    let pipes: Vec<_> = vs.iter().map(|v| vk.pipe(v.name, v.spirv, 48, 32)).collect::<Result<_>>()?;
    let scratch_place = if std::env::var("BENCH_SCRATCH").is_ok_and(|v| v == "deviceonly") { Place::DeviceOnly } else { Place::Device };
    let mut scratch = Arena::new(scratch_place, 256 << 20);
    let xr = scratch.alloc(&vk, 4 << 20)?;
    let part = scratch.alloc(&vk, 64 << 20)?;
    for b in batches {
        let mut descs = vec![];
        let (mut k_max, mut n_max, mut bytes) = (0, 0, 0usize);
        for (j, pfx) in b.iter().enumerate() {
            let lin = ck.exl3(pfx).with_context(|| pfx.clone())?;
            let t = dev.alloc(&vk, lin.trellis.len() * 2)?;
            t.write(0, &lin.trellis[..]);
            let su = dev.alloc(&vk, lin.suh.len() * 2)?;
            su.write(0, &lin.suh[..]);
            let sv = dev.alloc(&vk, lin.svh.len() * 2)?;
            sv.write(0, &lin.svh[..]);
            let (ka, half_k) = match lin.bits {
                Bits::Int(k) => (k as i32, 0),
                Bits::Half(ka) => (ka as i32, 1),
            };
            let cb = match lin.codebook {
                Codebook::Plain => 0,
                Codebook::Mcg => 1,
                Codebook::Mul1 => 2,
            };
            let mut d = vec![];
            d.extend_from_slice(&t.addr.to_le_bytes());
            d.extend_from_slice(&su.addr.to_le_bytes());
            d.extend_from_slice(&sv.addr.to_le_bytes());
            for v in [lin.in_features as i32, lin.out_features as i32, lin.bits.words() as i32, ka, half_k, cb, 0, j as i32, 0, 0] {
                d.extend_from_slice(&v.to_le_bytes());
            }
            descs.extend(d);
            k_max = k_max.max(lin.in_features);
            n_max = n_max.max(lin.out_features);
            bytes += lin.trellis.len() * 2;
        }
        let nd = b.len();
        let dd = dev.alloc(&vk, descs.len())?;
        dd.write_bytes(0, &descs);
        let x = dev.alloc(&vk, k_max * 4)?;
        let xs: Vec<f32> = (0..k_max).map(|i| ((i * 7919) % 1000) as f32 / 500.0 - 1.0).collect();
        x.write(0, &xs);
        let y = dev.alloc(&vk, nd * n_max * 4)?;
        let tiles_n = n_max / 16;
        let tiles_k = k_max / 16;
        let mut ref_y: Option<Vec<f32>> = None;
        for (v, p) in vs.iter().zip(&pipes) {
            let groups = tiles_n * nd;
            let target = 512 * 4 / v.warps.max(1);
            let splits = (target / groups.max(1)).clamp(1, (tiles_k / v.warps).max(1)).min(16);
            let mut rec = Rec::new(&vk)?;
            let mut times = vec![];
            for rep in 0..10 {
                rec.begin(&vk)?;
                for _ in 0..if rep == 0 { 1 } else { iters } {
                    rec.dispatch(&vk, &rot_in, &Push::new().ptr(dd.addr).ptr(x.addr).ptr(xr.addr).ptr(0).ptr(0).i(0).i(k_max as i32).i(0).f(0.0), ((k_max / 128) as u32, nd as u32, 1));
                    rec.dispatch(
                        &vk,
                        p,
                        &Push::new().ptr(dd.addr).ptr(xr.addr).ptr(part.addr).i(k_max as i32).i(n_max as i32).i(splits as i32).u(0xD12D).u(0x83DC),
                        (tiles_n as u32, nd as u32, splits as u32),
                    );
                    rec.dispatch(
                        &vk,
                        &rot_out,
                        &Push::new().ptr(dd.addr).ptr(part.addr).ptr(y.addr).i(n_max as i32).i(splits as i32).i(n_max as i32).i(0),
                        ((n_max / 128) as u32, nd as u32, 1),
                    );
                }
                let t0 = std::time::Instant::now();
                rec.run(&vk)?;
                if rep > 0 {
                    times.push(t0.elapsed().as_secs_f64() / iters as f64);
                }
            }
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let t = times[times.len() / 2];
            let out: Vec<f32> = y.read(0, nd * n_max);
            let err = match &ref_y {
                None => {
                    ref_y = Some(out);
                    0.0
                }
                Some(r) => {
                    let (mut num, mut den) = (0f64, 0f64);
                    for (a, b) in r.iter().zip(&out) {
                        num += ((a - b) as f64).powi(2);
                        den += (*a as f64).powi(2);
                    }
                    (num / den.max(1e-30)).sqrt()
                }
            };
            // GPU time of the gemv alone (timestamps), when BESPOKE_PROF=1.
            let g = rec.prof_ns.get(v.name).map(|(ns, n)| ns / *n as f64 / 1e3);
            println!(
                "{:14} x{nd:<2} [{k_max}x{n_max}] {:3}: total {:7.1} us | gemv {} | {:6.1} GB/s  splits {splits}  err {err:.1e}",
                b[0].rsplit('.').next().unwrap_or(""),
                v.name,
                t * 1e6,
                g.map(|u| format!("{u:7.1} us {:6.1} GB/s", bytes as f64 / u / 1e3)).unwrap_or("-".into()),
                bytes as f64 / t / 1e9
            );
        }
    }
    dev.free_all(&vk);
    scratch.free_all(&vk);
    Ok(())
}
