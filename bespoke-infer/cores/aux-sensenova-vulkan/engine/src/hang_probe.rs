//! Fast reproducer for the >8192-token compute-ring hang. No prefix computation: KV and GDN state are filled
//! with random valid data, then one token is submitted at each requested position with a short fence timeout.
//! A hang is logged and the process exits immediately (no Vulkan destructor wait on a wedged ring).

use crate::gpu::{self, Gpu, Instance, Push, Rec};
use crate::matvec::MatVec;
use crate::model::Model;
use crate::pools::Pools;
use crate::weights::Weights;
use anyhow::{bail, ensure, Context, Result};
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
fn log_line(file: &mut Option<File>, text: &str) -> Result<()> {
    eprintln!("{text}");
    if let Some(f) = file.as_mut() {
        static LINES: AtomicUsize = AtomicUsize::new(0);
        writeln!(f, "{text}")?;
        f.flush()?;
        if LINES.fetch_add(1, Ordering::Relaxed) % 16 == 15 {
            f.sync_data()?;
        }
    }
    Ok(())
}

pub fn run(
    device: &str,
    model_path: &Path,
    pos_from: usize,
    pos_to: usize,
    step: usize,
    log: Option<&Path>,
    timeout_ms: u64,
    warm: usize,
    warm_dispatch: usize,
    exec_from: usize,
    exec_to: usize,
    head: bool,
    tokens: Option<&Path>,
    step_from: usize,
    ctx_tokens: Option<usize>,
    exec_boundary: bool,
) -> Result<()> {
    ensure!(step > 0 && pos_from <= pos_to, "bad position range {pos_from}..={pos_to} step {step}");
    ensure!(exec_from <= exec_to && exec_to <= 56, "bad execution range {exec_from}..{exec_to}");

    let real_tokens = match tokens {
        Some(path) => {
            let bytes = std::fs::read(path)?;
            ensure!(bytes.len() % 4 == 0, "tokens file must contain u32 LE values");
            Some(bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect::<Vec<u32>>())
        }
        None => None,
    };
    let t0 = Instant::now();
    let inst = Instance::new()?;
    let g = Gpu::open(&inst, device, 0)?;
    let w = Weights::load(&g, model_path)?;
    let pools = Pools::alloc(&g, &w, ctx_tokens.unwrap_or(pos_to + 1) as u32, 1)?;
    let mv = MatVec::new(&g)?;
    let m = Model::new(&g, &w, &pools, &mv)?;

    let mut file = match log {
        Some(path) => Some(OpenOptions::new().create(true).append(true).open(path).with_context(|| format!("hang-probe log {}", path.display()))?),
        None => None,
    };
    log_line(&mut file, &format!("# hang-probe {} on {} pos {}..={} step {} exec {}..{} head={} timeout_ms={} warm={}",
        model_path.display(), g.name, pos_from, pos_to, step, exec_from, exec_to, head, timeout_ms, warm))?;
    let (wlo, whi) = w.table.values().fold((u64::MAX, 0u64), |(lo, hi), t| {
        (lo.min(t.addr), hi.max(t.addr + t.bytes as u64))
    });
    log_line(&mut file, &format!("MAP weights addr=0x{wlo:016x} end=0x{whi:016x}"))?;
    pools.print_map();
    m.print_map();
    log_line(&mut file, "random-fill start")?;
    pools.random_fill(&g)?;
    log_line(&mut file, &format!("random-fill done {:.1}s", t0.elapsed().as_secs_f64()))?;
    let warm_pipe = if warm_dispatch > 0 { Some(g.pipe("membw", &[0])?) } else { None };
    let warm_push = Push::new().p(pools.scratch.proj.addr).p(pools.scratch.logits.addr).u(1);
    for i in 0..warm {
        let mut r = Rec::new(&g, false)?;
        r.begin(&g, false)?;
        if let Some(p) = &warm_pipe {
            for _ in 0..warm_dispatch {
                r.dispatch(&g, p, &warm_push, (1, 1, 1));
            }
        }
        r.end(&g)?;
        let fence = g.fence()?;
        gpu::submit(&g, g.cq, r.cb, fence)?;
        gpu::wait(&g, fence, 0)?;
        unsafe { g.device.destroy_fence(fence, None) };
        if (i + 1) % 1024 == 0 {
            log_line(&mut file, &format!("warm {} submits ({} dispatches each)", i + 1, warm_dispatch))?;
        }
    }

    let mut ok = 0usize;
    for pos in (pos_from..=pos_to).step_by(step) {
        let token = match &real_tokens {
            Some(ts) => {
                ensure!(pos < ts.len(), "tokens file has {} values, pos {pos} out of range", ts.len());
                ts[pos] as usize
            }
            None => ((pos as u64 * 2_654_435_761 + 12_345) % 248_320) as usize,
        };
        let token_t = Instant::now();
        let stepping = pos >= step_from;
        let bounded = exec_boundary;
        let mut rec = Rec::new(&g, false)?;
        rec.phase_trace = true;
        rec.begin(&g, false)?;
        let step_fence = if stepping {
            let f = g.fence()?;
            rec.step = Some((g.cq, f));
            rec.on_step = Some(Box::new(|name| {
                eprintln!("[step] {name}");
                Ok(())
            }));
            Some(f)
        } else {
            None
        };
        if bounded {
            m.forward_token_range_bounded(&mut rec, token, pos, exec_from, exec_to, head, |r: &mut Rec, exec: usize| -> Result<()> {
                eprintln!("[exec] pos={pos} exec={exec} dispatches={}", r.dispatches);
                r.end(&g)?;
                let f = g.fence()?;
                gpu::submit(&g, g.cq, r.cb, f)?;
                if !gpu::wait_timed(&g, f, 0, timeout_ms * 1_000_000)? {
                    bail!("HANG at exec boundary pos={pos} exec={exec}");
                }
                unsafe { g.device.destroy_fence(f, None) };
                r.begin(&g, false)?;
                Ok(())
            })?;
        } else if exec_from == 0 && exec_to == 56 && head {
            // Exercise the production path (now with execution-edge submissions) in the full-token sweep.
            m.forward_token(&mut rec, token, pos)?;
        } else {
            m.forward_token_range(&mut rec, token, pos, exec_from, exec_to, head)?;
        }
        rec.end(&g)?;
        let phases = rec
            .phase_marks
            .iter()
            .enumerate()
            .map(|(i, &(p, first, last))| {
                let name = if p == 56 { "head".to_owned() } else { format!("exec{p}") };
                let end = rec.phase_marks.get(i + 1).map_or(rec.dispatches, |q| q.1);
                format!("{name}:{first}..{end}({last})")
            })
            .collect::<Vec<_>>()
            .join(" ");
        log_line(
            &mut file,
            &format!("pos={pos} token={token} dispatches={} last={:?} phases=[{phases}]", rec.dispatches, rec.last),
        )?;

        if stepping || bounded || rec.submitted_in_place {
            log_line(&mut file, &format!("OK pos={pos} ms={:.2} (in-place submits)", token_t.elapsed().as_secs_f64() * 1e3))?;
            if let Some(f) = step_fence {
                unsafe { g.device.destroy_fence(f, None) };
            }
            ok += 1;
            continue;
        }
        let fence = g.fence()?;
        gpu::submit(&g, g.cq, rec.cb, fence)?;
        let submit_t = Instant::now();
        match gpu::wait_timed(&g, fence, 0, timeout_ms * 1_000_000)? {
            true => {
                log_line(&mut file, &format!("OK pos={pos} ms={:.2}", submit_t.elapsed().as_secs_f64() * 1e3))?;
                ok += 1;
            }
            false => {
                log_line(
                    &mut file,
                    &format!("HANG pos={pos} token={token} dispatches={} last={:?} phases=[{phases}] elapsed={:.1}s",
                        rec.dispatches, rec.last, t0.elapsed().as_secs_f64()),
                )?;
                // Do not wait for Vulkan destructors on a wedged ring: exit now, leaving the journal on disk.
                std::process::exit(2);
            }
        }
        unsafe { g.device.destroy_fence(fence, None) };
    }
    log_line(&mut file, &format!("DONE ok={ok} {:.1}s", t0.elapsed().as_secs_f64()))?;
    println!("hang-probe DONE ok={ok}");
    Ok(())
}
