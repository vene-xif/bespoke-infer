//! CPU expert tier benchmark (WORKPLAN 3.2): µs per Flash Next expert (gate/up 640×2560, down 2560×640) in the Q4L
//! format, streamed from RAM (many distinct experts, more than the L3), at T = 1, 3, 5 rows, for 1..N threads.
//!
//! Usage: cpu_expert_bench [N_EXPERTS (default 256)] [THREADS list, default 1,2,4,6,8,12]

use bespoke_cpu::*;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let n_exp: usize = args.get(1).and_then(|v| v.parse().ok()).unwrap_or(256);
    let threads: Vec<usize> = args.get(2).map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or(vec![1, 2, 4, 6, 8, 12]);
    let (h, inter) = (2560usize, 640usize);
    println!("avx2 {} vnni {}", has_avx2(), has_vnni());
    // Distinct random experts (weights ~N(0,1)-ish; content doesn't matter for speed).
    let mut seed = 7u64;
    let mut rnd = |n: usize| -> Vec<f32> {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((seed >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * 2.0
            })
            .collect()
    };
    let proto = Expert {
        gate: Q4Mat::quantize(&rnd(inter * h), inter, h, IQ4NL),
        up: Q4Mat::quantize(&rnd(inter * h), inter, h, IQ4NL),
        down: Q4Mat::quantize(&rnd(h * inter), h, inter, IQ4NL),
    };
    // Copies with perturbed codes so each lives in its own memory.
    let experts: Vec<Expert> = (0..n_exp)
        .map(|i| {
            let mut e = Expert { gate: proto.gate.clone(), up: proto.up.clone(), down: proto.down.clone() };
            e.gate.codes.iter_mut().step_by(4096).for_each(|c| *c = c.wrapping_add(i as u8));
            e
        })
        .collect();
    let eb = experts[0].bytes();
    println!("expert {:.2} MB ({:.2} bits/weight), {} experts = {:.0} MB", eb as f64 / 1e6, eb as f64 * 8.0 / (3.0 * (h * inter) as f64), n_exp, (eb * n_exp) as f64 / 1e6);
    for &nt in &threads {
        let pool = SpinPool::new(nt);
        for t in [1usize, 3, 5] {
            let x = rnd(t * h);
            // warm-up pass, then timed passes over all experts (each read once per pass: DRAM-bound).
            for e in experts.iter().take(8) {
                std::hint::black_box(e.forward(&pool, &x, t));
            }
            let reps = 3;
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                for e in &experts {
                    std::hint::black_box(e.forward(&pool, &x, t));
                }
            }
            let per = t0.elapsed().as_secs_f64() / (reps * n_exp) as f64;
            println!("threads {nt:2} T={t}: {:7.1} µs/expert  {:5.1} GB/s", per * 1e6, eb as f64 / per / 1e9);
        }
    }
}
