//! Synthetic AVX2 EXL3 expert benchmark (WORKPLAN N.3b): Flash Next expert shapes (gate/up 2560 → 640, down
//! 640 → 2560), K = 3 (words 48) or 3.5 (56), random trellis, many distinct experts so the weights stream from RAM as
//! in serving. usage: cpu_exl3_bench [experts=64] [words=48] [rows=1,2,3] [threads=6] [iters=4] [mode=f32|q8|gemv] [batch=1: experts per q8 call]
use bespoke_cpu::exl3::{Exl3Expert, Exl3Lin};
use bespoke_cpu::SpinPool;
use half::f16;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let arg = |i: usize, d: &str| a.get(i).cloned().unwrap_or_else(|| d.to_string());
    let n_exp: usize = arg(1, "64").parse().unwrap();
    let words: usize = arg(2, "48").parse().unwrap();
    let rows_list: Vec<usize> = arg(3, "1,2,3").split(',').map(|x| x.parse().unwrap()).collect();
    let threads: usize = arg(4, "6").parse().unwrap();
    let iters: usize = arg(5, "4").parse().unwrap();
    let q8 = arg(6, "f32") == "q8";
    let _ = arg(6, "f32");
    assert!(!q8 || bespoke_cpu::has_vnni(), "q8 needs AVX-VNNI");
    assert!(bespoke_cpu::has_avx2(), "needs AVX2");
    let (h, f) = (2560usize, 640usize);
    let tiles = |k: usize, n: usize| (k / 16) * (n / 16) * words;
    let mut s = 0x9e37_79b9u32;
    let mut rnd = |n: usize| -> Vec<u16> {
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                s as u16
            })
            .collect()
    };
    let ones_h: Vec<f16> = (0..h).map(|_| f16::from_f32(1.0)).collect();
    let ones_f: Vec<f16> = (0..f).map(|_| f16::from_f32(1.0)).collect();
    // BESPOKE_BENCH_HUGE=1: the expert data on 2 MB pages (MADV_HUGEPAGE; THP is madvise-only here, so the default
    // is 4 KB pages, like the engine's cuMemHostAlloc store).
    let huge = std::env::var("BESPOKE_BENCH_HUGE").is_ok();
    let mut alloc = |n: usize| -> Vec<u16> {
        let v = rnd(n);
        if !huge {
            return v;
        }
        unsafe {
            let bytes = n * 2;
            let bytes = (bytes + (2 << 20) - 1) & !((2 << 20) - 1);
            let p = libc::mmap(std::ptr::null_mut(), bytes + (2 << 20), libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0);
            assert!(p != libc::MAP_FAILED);
            let p = ((p as usize + (2 << 20) - 1) & !((2 << 20) - 1)) as *mut libc::c_void;
            libc::madvise(p, bytes, libc::MADV_HUGEPAGE);
            std::ptr::copy_nonoverlapping(v.as_ptr(), p as *mut u16, n);
            Vec::from_raw_parts(p as *mut u16, n, n) // leaked on purpose (never freed by the bench)
        }
    };
    let data: Vec<[Vec<u16>; 3]> = (0..n_exp).map(|_| [alloc(tiles(h, f)), alloc(tiles(h, f)), alloc(tiles(f, h))]).collect();
    let data = std::mem::ManuallyDrop::new(data);
    let experts: Vec<Exl3Expert> = data
        .iter()
        .map(|d| Exl3Expert {
            gate: Exl3Lin { trellis: d[0].as_ptr(), k: h, n: f, words, suh: ones_h.as_ptr(), svh: ones_f.as_ptr() },
            up: Exl3Lin { trellis: d[1].as_ptr(), k: h, n: f, words, suh: ones_h.as_ptr(), svh: ones_f.as_ptr() },
            down: Exl3Lin { trellis: d[2].as_ptr(), k: f, n: h, words, suh: ones_f.as_ptr(), svh: ones_h.as_ptr() },
        })
        .collect();
    let bytes = (2 * tiles(h, f) + tiles(f, h)) * 2;
    eprintln!("{n_exp} experts of {:.2} MiB (words {words}), {threads} threads", bytes as f64 / 1048576.0);
    let pool = SpinPool::new(threads);
    if arg(6, "f32") == "gemv" {
        // One projection's GEMV only (gate, 1 row, this thread, hot): the kernels without prep / rotations / pool.
        use bespoke_cpu::exl3::*;
        let lin = experts[0].gate;
        let x: Vec<f32> = (0..h).map(|i| ((i * 7919 % 1000) as f32 - 500.0) / 500.0).collect();
        let mut y = vec![0f32; f];
        let reps = 200;
        let xv = prepare_x(&lin, &x, 1);
        let t0 = std::time::Instant::now();
        for _ in 0..reps { gemv_inner(&lin, &xv, 1, &mut y, 0, f / 16); }
        println!("f32 gemv: {:.1} µs", t0.elapsed().as_secs_f64() * 1e6 / reps as f64);
        let xq = prepare_xq(&lin, &x, 1);
        let t0 = std::time::Instant::now();
        for _ in 0..reps { gemv_inner_q8(&lin, &xq, 1, &mut y, 0, f / 16); }
        println!("q8 step gemv: {:.1} µs", t0.elapsed().as_secs_f64() * 1e6 / reps as f64);
        let xr = prepare_xq128(&lin, &x, 1);
        let t0 = std::time::Instant::now();
        for _ in 0..reps { gemv_inner_q8r(&lin, &xr, 1, &mut y, 0, f / 16); }
        println!("q8 row gemv: {:.1} µs", t0.elapsed().as_secs_f64() * 1e6 / reps as f64);
        let t0 = std::time::Instant::now();
        for _ in 0..reps { let _ = prepare_xq128(&lin, &x, 1); }
        println!("prepare_xq128: {:.1} µs", t0.elapsed().as_secs_f64() * 1e6 / reps as f64);
        let t0 = std::time::Instant::now();
        for _ in 0..reps { finish(&lin, &mut y, 1); }
        println!("finish (n = {f}): {:.1} µs", t0.elapsed().as_secs_f64() * 1e6 / reps as f64);
        return;
    }
    for &rows in &rows_list {
        let x: Vec<f32> = (0..rows * h).map(|i| ((i * 7919 % 1000) as f32 - 500.0) / 500.0).collect();
        let mut out = vec![0f32; rows * h];
        let batch: usize = arg(7, "1").parse().unwrap();
        let mut outb = vec![0f32; batch * rows * h];
        let run = |e: &Exl3Expert, out: &mut Vec<f32>| if q8 { e.forward_q8(&pool, &x, rows, out) } else { e.forward(&pool, &x, rows, out) };
        for e in &experts[..n_exp.min(4)] {
            run(e, &mut out);
        }
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            if batch > 1 {
                for grp in experts.chunks(batch) {
                    let refs: Vec<&Exl3Expert> = grp.iter().collect();
                    bespoke_cpu::exl3::forward_q8_batch(&pool, &refs, &x, rows, &mut outb[..grp.len() * rows * h]);
                }
            } else {
                for e in &experts {
                    run(e, &mut out);
                }
            }
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / (iters * n_exp) as f64;
        println!("rows {rows}: {us:.1} µs per expert, {:.1} GB/s", bytes as f64 / us / 1e3);
    }
}
