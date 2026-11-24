//! GGUF CPU expert benchmark (cuda L-163): µs per Flash Next expert as the GGUF CPU tier runs it — IQ3_XXS gate / up
//! (2560 → 640), IQ4_NL down (640 → 2560) — over many distinct experts streamed from RAM, `per_post` experts per
//! `forward` call (the engine posts ~1.8 per layer), rows routed per expert as given.
//! usage: cpu_gguf_bench [experts=512] [per_post=2] [rows=1,2,3] [threads=5] [iters=8]
//! (BESPOKE_CPU_PIN / BESPOKE_CPU_TASKS / BESPOKE_IQ_GATHER as in the engine)
//! BENCH_HY4=1: Hy4-Flash's expert shape instead — IQ3_XXS gate / up and down, 1536 → 1536 → 1536 (2.7 MB).
use bespoke_cpu::gguf::{forward, GgExp, Job, T_IQ3_XXS, T_IQ4_NL, T_IQ4_XS};
use bespoke_cpu::SpinPool;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let arg = |i: usize, d: &str| a.get(i).cloned().unwrap_or_else(|| d.to_string());
    let n_exp: usize = arg(1, "512").parse().unwrap();
    let per: usize = arg(2, "2").parse().unwrap();
    let rows_list: Vec<usize> = arg(3, "1,2,3").split(',').map(|x| x.parse().unwrap()).collect();
    let threads: usize = arg(4, "5").parse().unwrap();
    let iters: usize = arg(5, "8").parse().unwrap();
    assert!(bespoke_cpu::has_vnni(), "needs AVX-VNNI");
    let hy4 = std::env::var("BENCH_HY4").as_deref() == Ok("1");
    let (h, inter) = if hy4 { (1536usize, 1536usize) } else { (2560usize, 640usize) };
    // BENCH_TY=iq4_xs (with BENCH_HY4): IQ4_XS gate / up and down (136-byte super-blocks)
    let iq4 = std::env::var("BENCH_TY").as_deref() == Ok("iq4_xs");
    let (ty_gu, sbb) = if iq4 { (T_IQ4_XS, 136usize) } else { (T_IQ3_XXS, 98usize) };
    let ty_dn = if hy4 { ty_gu } else { T_IQ4_NL };
    let gu_rb = h / 256 * sbb;
    let dn_rb = if hy4 { inter / 256 * sbb } else { inter / 32 * 18 };
    let gate_bytes = inter * gu_rb;
    let ebytes = 2 * gate_bytes + h * dn_rb;
    // random codes; every block's f16 scale set to 0.01 (0x211f) so the sums stay finite
    // BESPOKE_BENCH_THP=1: the experts in 2 MiB transparent huge pages (mmap + MADV_HUGEPAGE), else a Vec (4 KiB pages)
    let mut owned = vec![];
    let buf: &mut [u8] = if std::env::var("BESPOKE_BENCH_THP").as_deref() == Ok("1") {
        let len = (n_exp * ebytes).div_ceil(2 << 20) * (2 << 20);
        unsafe {
            let p = libc::mmap(std::ptr::null_mut(), len + (2 << 20), libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0);
            assert!(p != libc::MAP_FAILED);
            let a = ((p as usize + (2 << 20) - 1) & !((2 << 20) - 1)) as *mut libc::c_void;
            assert_eq!(libc::madvise(a, len, libc::MADV_HUGEPAGE), 0);
            std::slice::from_raw_parts_mut(a as *mut u8, n_exp * ebytes)
        }
    } else {
        owned.resize(n_exp * ebytes, 0u8);
        &mut owned[..]
    };
    let mut s = 0x2545_f491_4f6c_dd1du64;
    for b in buf.iter_mut() {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        *b = s as u8;
    }
    for e in 0..n_exp {
        let base = e * ebytes;
        for r in 0..2 * inter {
            for sb in 0..h / 256 {
                let o = base + r * gu_rb + sb * sbb;
                buf[o] = 0x1f; buf[o + 1] = 0x21;
            }
        }
        for r in 0..h {
            if hy4 {
                for sb in 0..inter / 256 {
                    let o = base + 2 * gate_bytes + r * dn_rb + sb * sbb;
                    buf[o] = 0x1f; buf[o + 1] = 0x21;
                }
                continue;
            }
            for blk in 0..inter / 32 {
                let o = base + 2 * gate_bytes + r * dn_rb + blk * 18;
                buf[o] = 0x1f; buf[o + 1] = 0x21;
            }
        }
    }
    if std::env::var("BESPOKE_GQ_HOT").is_ok() {
        // hot mode: gate / up rows 0..64 of expert 0 (125 KB, L2-resident), kernel only
        let e = GgExp { base: buf.as_ptr(), ty_gu: T_IQ3_XXS, ty_dn: T_IQ4_NL, gu_rb, dn_rb, gate_bytes };
        for &rows in &rows_list {
            let x: Vec<f32> = (0..rows * h).map(|i| ((i * 7919 % 1000) as f32 / 500.0) - 1.0).collect();
            bespoke_cpu::gguf::bench_gu_rows(&e, &x, h, 64, 200);
            let ns = bespoke_cpu::gguf::bench_gu_rows(&e, &x, h, 64, 2000);
            println!("hot rows {rows}: {:.2} µs per 64 gate+up rows ({:.1} µs scaled to 640)", ns / 1e3, ns / 1e3 * 10.0);
        }
        return;
    }
    let pool = SpinPool::new(threads);
    for &rows in &rows_list {
        let x: Vec<f32> = (0..rows * h).map(|i| ((i * 7919 % 1000) as f32 / 500.0) - 1.0).collect();
        let mut out = vec![0f32; 8 * h * per];
        let mut ns = 0f64;
        let mut cnt = 0usize;
        for it in 0..iters {
            for p0 in (0..n_exp).step_by(per) {
                let jobs: Vec<Job> = (p0..(p0 + per).min(n_exp)).enumerate().map(|(k, e)| Job {
                    e: GgExp { base: unsafe { buf.as_ptr().add(e * ebytes) }, ty_gu, ty_dn, gu_rb, dn_rb, gate_bytes },
                    rows: (0..rows).collect(),
                    qs: (0..rows).map(|r| k * rows + r).collect(),
                }).collect();
                let t0 = std::time::Instant::now();
                forward(&pool, &jobs, &x, h, inter, out.as_mut_ptr());
                if it > 0 {
                    ns += t0.elapsed().as_nanos() as f64;
                    cnt += jobs.len();
                }
            }
        }
        println!("rows {rows}: {:.1} µs per expert ({} experts per post, {threads} threads, checksum {:.3})", ns / cnt as f64 / 1e3, per,
                 out.iter().take(h).map(|v| *v as f64).sum::<f64>());
    }
}
