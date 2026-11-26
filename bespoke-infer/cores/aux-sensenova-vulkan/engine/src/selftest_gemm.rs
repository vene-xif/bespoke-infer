//! Selftest GEMM: prefill GEMM against a CPU dequant + f64 dot reference, on one real tensor per distinct
//! (type, rows, cols) shape in the model. T ∈ {1, 7, 64, --t}; timing at --t (default 512) uses GPU timestamps.
//!
//! `selftest-gemm --device <pci> --model <gguf> [--t 512]`

use crate::gpu::{self, Arena, Gpu, Instance, Place, Rec};
use crate::gemm::Gemm;
use crate::matvec::TensorRef;
use crate::weights::Weights;
use anyhow::{bail, ensure, Result};
use bespoke_sdk_weights::gguf::GgmlType;
use bespoke_sdk_weights::gguf_dequant;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

const REPS: u32 = 5;
const CEILING_GFLOPS: f64 = 5390.0; // measured v_mac_f32 ceiling, engine/ceilings.md
const TOL: f64 = 1e-4;

fn lcg(s: &mut u64) -> f32 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*s >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
}

/// Max |y_gpu - y_cpu| and max |y_cpu| over all rows and tokens. Threads split rows; each thread owns
/// its own dequant scratch and maxima, so the reduction is deterministic.
fn reference(
    ty: GgmlType,
    data: &[u8],
    rb: usize,
    cols: usize,
    rows: usize,
    tokens: usize,
    x: &[f32],
    y: &[f32],
) -> Result<(f64, f64)> {
    let nthreads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(12);
    let chunk = rows.div_ceil(nthreads).max(1);
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for base in (0..rows).step_by(chunk) {
            let end = (base + chunk).min(rows);
            handles.push(s.spawn(move || {
                let mut row = vec![0f32; cols];
                let (mut max_ref, mut max_err) = (0f64, 0f64);
                for r in base..end {
                    gguf_dequant::dequant(ty, &data[r * rb..(r + 1) * rb], &mut row)?;
                    for tok in 0..tokens {
                        let mut sum = 0f64;
                        let xb = tok * cols;
                        for j in 0..cols {
                            sum += row[j] as f64 * x[xb + j] as f64;
                        }
                        let got = y[tok * rows + r] as f64;
                        if !sum.is_finite() || !got.is_finite() {
                            max_err = f64::INFINITY;
                        } else {
                            max_ref = max_ref.max(sum.abs());
                            max_err = max_err.max((got - sum).abs());
                        }
                    }
                }
                Ok::<_, anyhow::Error>((max_ref, max_err))
            }));
        }
        let mut max_ref = 0f64;
        let mut max_err = 0f64;
        for h in handles {
            let (mr, me) = h.join().expect("reference thread panicked")?;
            max_ref = max_ref.max(mr);
            max_err = max_err.max(me);
        }
        Ok((max_ref, max_err))
    })
}

pub fn run(device: &str, model: &Path, t_timing: usize) -> Result<()> {
    ensure!(t_timing > 0, "--t must be positive");
    let inst = Instance::new()?;
    let g = Gpu::open(&inst, device, 0)?;
    eprintln!("selftest-gemm on {}, T={t_timing}", g.name);
    let w = Weights::load(&g, model)?;
    let gm = Gemm::new(&g)?;

    let mut groups: BTreeSet<(u32, usize, usize)> = BTreeSet::new();
    for (_, t) in &w.table {
        if matches!(t.ty, GgmlType::Q8_0 | GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K | GgmlType::IQ4_XS) {
            groups.insert((crate::matvec::fmt(t.ty), *t.dims.last().expect("tensor has no dims"), t.dims[0]));
        }
    }
    ensure!(!groups.is_empty(), "no supported tensors in the model");
    let mut cases = Vec::with_capacity(groups.len());
    for (f, rows, cols) in groups {
        let mut names: Vec<String> = w.table
            .iter()
            .filter(|(_, t)| matches!(t.ty, GgmlType::Q8_0 | GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K | GgmlType::IQ4_XS)
                && crate::matvec::fmt(t.ty) == f && t.dims.last() == Some(&rows) && t.dims[0] == cols)
            .map(|(n, _)| n.clone())
            .collect();
        names.sort();
        let mut execs = 0;
        for n in &names {
            let c = crate::selftest::executions(n);
            ensure!(c != 0, "no execution count for {n}");
            execs += c;
        }
        cases.push((w.get(&names[0]).ty, rows, cols, names[0].clone(), execs));
    }

    let mut ts = vec![1usize, 7, 64];
    if !ts.contains(&t_timing) {
        ts.push(t_timing);
    }
    ts.sort_unstable();
    let max_t = *ts.last().unwrap();

    let mut seed = 1u64;
    let mut rec = Rec::new(&g, false)?;
    let mut fails = 0;
    let mut sum_flops = 0f64;
    let mut sum_ns = 0f64;
    let mut sum_execs = 0usize;
    println!("type    rows×cols     tensor                              err        ms     GFLOP/s  %5.39   result");
    for (ty, rows, cols, name, execs) in &cases {
        let t = w.get(name);
        let rb = t.bytes / rows;
        let wt = TensorRef { addr: t.addr, rows: *rows, cols: *cols, row_bytes: rb, ty: *ty };
        let x: Vec<f32> = (0..max_t * cols).map(|_| lcg(&mut seed)).collect();

        let mut arena = Arena::new(Place::Device, 0);
        let xs = arena.alloc(&g, x.len() * 4)?;
        xs.write(0, &x);
        let ys = arena.alloc(&g, rows * max_t * 4)?;

        let mut errs = Vec::with_capacity(ts.len());
        let mut ns_timed = 0f64;
        for &tokens in &ts {
            let timed = tokens == t_timing;
            rec.begin(&g, timed)?;
            for _ in 0..REPS {
                gm.record(&mut rec, &wt, xs.addr, ys.addr, tokens)?;
            }
            rec.end(&g)?;
            let fence = g.fence()?;
            gpu::submit(&g, g.cq, rec.cb, fence)?;
            gpu::wait(&g, fence, 0)?;
            if timed {
                let mut prof = BTreeMap::new();
                rec.profile(&g, &mut prof)?;
                let total_ns: f64 = prof.values().map(|v| v.0).sum();
                let total_count: usize = prof.values().map(|v| v.1).sum();
                ensure!(total_count == REPS as usize, "expected {REPS} timed dispatches, got {total_count}");
                ns_timed = total_ns / total_count as f64;
            }
            let y = ys.read(0, rows * tokens);
            let data = w.gguf.bytes(name)?;
            let (max_ref, max_err) = reference(*ty, data, rb, *cols, *rows, tokens, &x, &y)?;
            let err = if max_ref > 0.0 { max_err / max_ref } else { max_err };
            errs.push(err);
            unsafe { g.device.destroy_fence(fence, None) };
        }
        let err = errs.iter().copied().fold(0f64, f64::max);
        let ok = err < TOL;
        if !ok {
            fails += 1;
        }
        let gflops = 2.0 * *rows as f64 * *cols as f64 * t_timing as f64 / ns_timed;
        let pct = 100.0 * gflops / CEILING_GFLOPS;
        println!(
            "{:<6} {:>5}×{:<6} {:<34} {:.2e} {:8.2} {:9.1} {:6.2}%  {}",
            format!("{:?}", ty), rows, cols, name, err, ns_timed / 1e6, gflops, pct,
            if ok { "PASS" } else { "FAIL" }
        );
        println!(
            "       T errors: {}",
            ts.iter().zip(errs.iter()).map(|(t, e)| format!("{t}={e:.2e}")).collect::<Vec<_>>().join("  ")
        );
        sum_flops += 2.0 * *rows as f64 * *cols as f64 * t_timing as f64 * *execs as f64;
        sum_ns += ns_timed * *execs as f64;
        sum_execs += *execs;
        arena.free_all(&g);
    }

    let wgflops = sum_flops / sum_ns;
    println!(
        "decode-weighted: {:.1} GFLOP / {:.2} ms over {} GEMMs/token = {:.1} GFLOP/s = {:.2}% of {:.0} GFLOP/s",
        sum_flops / 1e9,
        sum_ns / 1e6,
        sum_execs,
        wgflops,
        100.0 * wgflops / CEILING_GFLOPS,
        CEILING_GFLOPS
    );
    if fails != 0 {
        bail!("selftest-gemm: {fails} of {} shapes failed the {TOL:.0e} tolerance", cases.len());
    }
    Ok(())
}
