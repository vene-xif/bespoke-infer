//! Selftest G1: batch-1 decode mat-vec against a CPU dequant reference, on one real tensor per distinct
//! (type, rows, cols) shape in the model, timed with GPU timestamps on the same command buffer.
//!
//! `selftest-mmv --device <pci> --model <gguf>`

use crate::gpu::{self, Arena, Gpu, Instance, Place, Rec};
use crate::matvec::{self, MatVec, TensorRef};
use crate::weights::Weights;
use anyhow::{bail, ensure, Result};
use bespoke_sdk_weights::gguf::GgmlType;
use bespoke_sdk_weights::gguf_dequant;
use std::collections::BTreeMap;
use std::path::Path;

const REPS: u32 = 20;
const BW_CEILING: f64 = 229.6; // GB/s, measured median on AUX1 card A (ceilings.md)
const TOL: f64 = 1e-4;

fn lcg(s: &mut u64) -> f32 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*s >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
}

/// Mat-vec executions per decode token (budget.md §1): loop blocks 4..27 are visited twice.
pub(crate) fn executions(name: &str) -> usize {
    if name == "output.weight" {
        return 1;
    }
    let Some(block) = name.strip_prefix("blk.").and_then(|s| s.split('.').next()) else { return 0 };
    match block.parse::<usize>() {
        Ok(n) if n <= 3 || (52..=55).contains(&n) => 1,
        Ok(n) if (4..=27).contains(&n) => 2,
        _ => 0,
    }
}

struct Case {
    ty: GgmlType,
    rows: usize,
    cols: usize,
    /// representative tensor name (alphabetically first in its shape group)
    name: String,
    /// total mat-vec executions per token over every tensor of this shape
    execs: usize,
}

pub fn run(device: &str, model: &Path) -> Result<()> {
    let inst = Instance::new()?;
    let g = Gpu::open(&inst, device, 0)?;
    eprintln!("selftest-mmv on {}", g.name);
    let w = Weights::load(&g, model)?;
    let mv = MatVec::new(&g)?;

    // One case per distinct (type, rows, cols) among the tensors actually resident on the GPU.
    let mut groups: BTreeMap<(u32, usize, usize), Vec<String>> = BTreeMap::new();
    for (name, t) in &w.table {
        let f = match t.ty {
            GgmlType::Q8_0 | GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K | GgmlType::IQ4_XS => matvec::fmt(t.ty),
            _ => continue,
        };
        let rows = *t.dims.last().expect("tensor has no dims");
        let cols = t.dims[0];
        groups.entry((f, rows, cols)).or_default().push(name.clone());
    }
    let mut cases = Vec::with_capacity(groups.len());
    for ((_f, rows, cols), mut names) in groups {
        names.sort();
        ensure!(!names.is_empty(), "empty shape group");
        let ty = w.get(&names[0]).ty;
        let mut execs = 0;
        for n in &names {
            let c = executions(n);
            ensure!(c != 0, "no execution count for {n}");
            execs += c;
        }
        cases.push(Case { ty, rows, cols, name: names[0].clone(), execs });
    }
    ensure!(!cases.is_empty(), "no supported tensors in the model");

    let mut seed = 1u64;
    let mut rec = Rec::new(&g, false)?; // reused: the timestamp query pool is created once
    let mut fails = 0;
    let mut sum_bytes: u128 = 0;
    let mut sum_ns = 0f64;
    let mut sum_execs = 0usize;
    println!("type    rows×cols     tensor                              err        us     GB/s    %bw  execs/token  result");
    for c in &cases {
        let t = w.get(&c.name);
        let rb = t.bytes / c.rows;
        let wt = TensorRef { addr: t.addr, rows: c.rows, cols: c.cols, row_bytes: rb, ty: c.ty };
        let x: Vec<f32> = (0..c.cols).map(|_| lcg(&mut seed)).collect();

        let mut arena = Arena::new(Place::Device, 0);
        let xs = arena.alloc(&g, x.len() * 4)?;
        xs.write(0, &x);
        let ys = arena.alloc(&g, c.rows * 4)?;

        // 20 back-to-back dispatches in one command buffer: the profiler records a timestamp around each.
        rec.begin(&g, true)?;
        for _ in 0..REPS {
            mv.record(&mut rec, &wt, xs.addr, ys.addr)?;
        }
        rec.end(&g)?;
        let fence = g.fence()?;
        gpu::submit(&g, g.cq, rec.cb, fence)?;
        gpu::wait(&g, fence, 0)?;
        let mut prof = BTreeMap::new();
        rec.profile(&g, &mut prof)?;
        let total_ns: f64 = prof.values().map(|v| v.0).sum();
        let total_count: usize = prof.values().map(|v| v.1).sum();
        ensure!(total_count == REPS as usize, "expected {REPS} timed dispatches, got {total_count}");
        let ns = total_ns / total_count as f64;

        // CPU reference: dequantize one row at a time (the head tensor is 572 MB of GGUF bytes), dot in f64.
        let y: Vec<f32> = ys.read(0, c.rows);
        let data = w.gguf.bytes(&c.name)?;
        let mut row = vec![0f32; c.cols];
        let mut max_ref = 0f64;
        let mut max_err = 0f64;
        for r in 0..c.rows {
            gguf_dequant::dequant(c.ty, &data[r * rb..(r + 1) * rb], &mut row)?;
            let mut s = 0f64;
            for j in 0..c.cols {
                s += row[j] as f64 * x[j] as f64;
            }
            max_ref = max_ref.max(s.abs());
            max_err = max_err.max((y[r] as f64 - s).abs());
        }
        let err = max_err / max_ref;
        let ok = err < TOL;
        if !ok {
            fails += 1;
        }
        let gbps = t.bytes as f64 / ns; // bytes / ns = GB/s (10^9 bytes per GB)
        println!(
            "{:<6} {:>5}×{:<6} {:<34} {:.2e} {:8.2} {:8.2} {:6.2}% {:>11}  {}",
            format!("{:?}", c.ty),
            c.rows,
            c.cols,
            c.name,
            err,
            ns / 1000.0,
            gbps,
            100.0 * gbps / BW_CEILING,
            c.execs,
            if ok { "PASS" } else { "FAIL" }
        );
        sum_bytes += t.bytes as u128 * c.execs as u128;
        sum_ns += ns * c.execs as f64;
        sum_execs += c.execs;
        unsafe {
            g.device.destroy_fence(fence, None);
        }
        arena.free_all(&g);
    }

    let wgbps = sum_bytes as f64 / sum_ns;
    println!(
        "decode-weighted: {} bytes / {:.2} us over {} mat-vecs/token = {:.2} GB/s = {:.2}% of {:.1} GB/s",
        sum_bytes,
        sum_ns / 1000.0,
        sum_execs,
        wgbps,
        100.0 * wgbps / BW_CEILING,
        BW_CEILING
    );
    if fails != 0 {
        bail!("selftest-mmv: {fails} of {} shapes failed the {TOL:.0e} tolerance", cases.len());
    }
    Ok(())
}
