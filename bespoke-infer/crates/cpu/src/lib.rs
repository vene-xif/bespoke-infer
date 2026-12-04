//! CPU expert tier prototype (WORKPLAN 3.2): MoE experts computed on the CPU while the GPU works, as a second path for
//! cache misses beside PCIe.
//!
//! Format `Q4L` (4-bit lookup): each weight row is split into blocks of 32; a block is an f16 scale and 16 bytes of
//! 4-bit codes; a code indexes a 16-entry int8 codebook (per matrix; the IQ4_NL grid by default, a learned one later).
//! Activations are quantized per 32-block to int8 with an f32 scale. A block's dot product is one `pshufb` lookup per
//! 16 codes plus VNNI `vpdpbusd` (AVX-VNNI) or `pmaddubsw` + `pmaddwd` (AVX2) — the llama.cpp IQ4_NL scheme.
//!
//! The kernels read each weight row once for all T activation rows (verify batches), and a persistent spin pool
//! splits output rows across cores (thread spawns cost tens of µs, far above an expert's budget).

pub mod exl3;
pub mod gguf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;

/// BESPOKE_AB=P (measurement): an in-run A/B. The server flips this arm (0 / 1) every P verify windows and reports its
/// decode timing per arm, so both arms share one engine run (VENE drifts ~10 % within hours: separate runs cannot
/// resolve 1-3 % effects). Code under test reads `ab_arm()`.
pub static AB_ARM: AtomicU8 = AtomicU8::new(0);
pub fn ab_arm() -> u8 {
    AB_ARM.load(Ordering::Relaxed)
}

/// BESPOKE_AB_FEATURE=a,b,…: host-side variants under test, on in arm 1. Verify graphs are captured per arm, so a
/// choice made at capture (a kernel, a launch shape) switches with the arm too. With BESPOKE_AB_ARMS, an arm's
/// FEATURES=a+b entry lists its own (any arm).
pub fn ab_feature(name: &str) -> bool {
    static F: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    if let Some(arms) = ab_arms() {
        return arms.get(ab_arm() as usize).is_some_and(|a| a.features.iter().any(|x| x == name));
    }
    ab_arm() == 1
        && F.get_or_init(|| {
            let f: Vec<String> = std::env::var("BESPOKE_AB_FEATURE").map(|v| v.split(',').map(|x| x.trim().to_string()).collect()).unwrap_or_default();
            eprintln!("[ab] arm-1 features: {f:?}");
            f
        })
            .iter()
            .any(|x| x == name)
}

/// One arm of an N-arm in-run A/B (bespoke-infer/cores/vene-flashnext-cuda/plans/draft-policy-calibration.md §2.4 / §2.6).
pub struct AbArm {
    pub name: String,
    /// VAR=value overrides read through `ab_var` while this arm runs
    pub vars: Vec<(String, String)>,
    pub features: Vec<String>,
}

/// BESPOKE_AB_ARMS="name0:;name1:VAR=v,VAR2=w;name2:FEATURES=a+b,VAR=v" — N arms (≤ 8) switched per block of windows by
/// the server (BESPOKE_AB = block length). Arm 0 must carry no overrides: it is the production path (the guard of
/// §2.6: an arm switch must not change arm 0's path). Values containing ',' are written with '+'. None: not set.
pub fn ab_arms() -> Option<&'static Vec<AbArm>> {
    static A: std::sync::OnceLock<Option<Vec<AbArm>>> = std::sync::OnceLock::new();
    A.get_or_init(|| {
        let spec = std::env::var("BESPOKE_AB_ARMS").ok()?;
        let arms: Vec<AbArm> = spec
            .split(';')
            .map(str::trim)
            .filter(|x| !x.is_empty())
            .take(8)
            .map(|arm| {
                let (name, rest) = arm.split_once(':').unwrap_or((arm, ""));
                let mut vars = vec![];
                let mut features = vec![];
                for kv in rest.split(',').map(str::trim).filter(|x| !x.is_empty()) {
                    let (k, v) = kv.split_once('=').unwrap_or((kv, "1"));
                    if k == "FEATURES" {
                        features.extend(v.split('+').map(|x| x.to_string()));
                    } else {
                        vars.push((k.to_string(), v.replace('+', ",")));
                    }
                }
                AbArm { name: name.to_string(), vars, features }
            })
            .collect();
        if arms.first().is_some_and(|a| !a.vars.is_empty() || !a.features.is_empty()) {
            eprintln!("[ab] WARNING: arm 0 ({}) has overrides; arm 0 should be the production path", arms[0].name);
        }
        for (i, a) in arms.iter().enumerate() {
            eprintln!("[ab] arm {i} {}: vars {:?} features {:?}", a.name, a.vars, a.features);
        }
        Some(arms)
    })
    .as_ref()
}

/// Number of in-run A/B arms: BESPOKE_AB_ARMS's count, else 2 (the BESPOKE_AB / BESPOKE_AB_FEATURE pair).
pub fn ab_n() -> usize {
    ab_arms().map_or(2, |a| a.len().max(1))
}

/// An environment setting as the current arm sees it: the arm's override (BESPOKE_AB_ARMS), else the process
/// environment. Code switchable per arm reads its setting through this (per window, or at graph capture: graphs are
/// keyed by the arm).
pub fn ab_var(name: &str) -> Option<String> {
    if let Some(a) = ab_arms().and_then(|arms| arms.get(ab_arm() as usize)) {
        if let Some((_, v)) = a.vars.iter().find(|(k, _)| k == name) {
            return Some(v.clone());
        }
    }
    std::env::var(name).ok()
}

/// The arm names (for reports): BESPOKE_AB_ARMS's, else ["arm0", "arm1"].
pub fn ab_names() -> Vec<String> {
    ab_arms().map_or_else(|| vec!["arm0".into(), "arm1".into()], |a| a.iter().map(|x| x.name.clone()).collect())
}

pub const BLOCK: usize = 32;
/// llama.cpp's IQ4_NL grid.
pub const IQ4NL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// One quantized matrix: `rows` outputs × `cols` inputs (cols % 32 == 0). Block layout per row: scales then codes.
#[derive(Clone)]
pub struct Q4Mat {
    pub rows: usize,
    pub cols: usize,
    pub codebook: [i8; 16],
    /// rows × cols/32 f16 scales.
    pub scales: Vec<u16>,
    /// rows × cols/2 bytes: byte j of a block holds codes of elements j (low nibble) and j + 16 (high nibble).
    pub codes: Vec<u8>,
}

impl Q4Mat {
    pub fn bytes(&self) -> usize {
        self.scales.len() * 2 + self.codes.len()
    }

    /// Round-to-nearest into the codebook with a per-block scale chosen from a few candidates by squared error
    /// (prototype quantizer; the kit's importance-weighted encoder replaces it).
    pub fn quantize(w: &[f32], rows: usize, cols: usize, codebook: [i8; 16]) -> Q4Mat {
        Self::quantize_weighted(w, rows, cols, codebook, None)
    }

    /// As `quantize`, with the per-block scale chosen to minimize Σ imp[c] · (ŵ − w)² (imp: per input feature, e.g.
    /// mean squared activation from calibration statistics; None = uniform). More scale candidates when weighted.
    pub fn quantize_weighted(w: &[f32], rows: usize, cols: usize, codebook: [i8; 16], imp: Option<&[f32]>) -> Q4Mat {
        assert_eq!(cols % BLOCK, 0);
        let nb = cols / BLOCK;
        let mut scales = vec![0u16; rows * nb];
        let mut codes = vec![0u8; rows * cols / 2];
        let cb: Vec<f32> = codebook.iter().map(|&c| c as f32).collect();
        let cmax = cb.iter().fold(0f32, |a, &b| a.max(b.abs()));
        for r in 0..rows {
            for b in 0..nb {
                let x = &w[r * cols + b * BLOCK..r * cols + (b + 1) * BLOCK];
                let amax = x.iter().fold(0f32, |a, &v| a.max(v.abs()));
                let (mut best_d, mut best_err, mut best_q) = (0f32, f32::INFINITY, [0u8; BLOCK]);
                let cands: &[f32] = if imp.is_some() { &[0.7, 0.75, 0.8, 0.85, 0.88, 0.91, 0.94, 0.97, 1.0, 1.03, 1.06, 1.1] } else { &[0.85, 0.9, 0.95, 1.0, 1.05] };
                for &f in cands {
                    let d = if amax > 0.0 { amax / cmax * f } else { 1.0 };
                    let mut q = [0u8; BLOCK];
                    let mut err = 0f32;
                    for (i, &v) in x.iter().enumerate() {
                        let t = v / d;
                        let (mut bi, mut be) = (0usize, f32::INFINITY);
                        for (ci, &c) in cb.iter().enumerate() {
                            let e = (c - t).abs();
                            if e < be {
                                be = e;
                                bi = ci;
                            }
                        }
                        q[i] = bi as u8;
                        let rv = cb[bi] * d - v;
                        err += rv * rv * imp.map_or(1.0, |m| m[b * BLOCK + i]);
                    }
                    if err < best_err {
                        best_err = err;
                        best_d = d;
                        best_q = q;
                    }
                }
                scales[r * nb + b] = half::f16::from_f32(best_d).to_bits();
                let o = (r * nb + b) * 16;
                for j in 0..16 {
                    codes[o + j] = best_q[j] | (best_q[j + 16] << 4);
                }
            }
        }
        Q4Mat { rows, cols, codebook, scales, codes }
    }

    /// Dequantized weight (reference).
    pub fn get(&self, r: usize, c: usize) -> f32 {
        let nb = self.cols / BLOCK;
        let (b, i) = (c / BLOCK, c % BLOCK);
        let byte = self.codes[(r * nb + b) * 16 + (i % 16)];
        let code = if i < 16 { byte & 15 } else { byte >> 4 };
        half::f16::from_bits(self.scales[r * nb + b]).to_f32() * self.codebook[code as usize] as f32
    }
}

/// Activations quantized per 32-block: T rows of `cols` int8 values and T × cols/32 f32 scales.
pub struct Q8Act {
    pub t: usize,
    pub cols: usize,
    pub q: Vec<i8>,
    pub d: Vec<f32>,
}

impl Q8Act {
    pub fn quantize(x: &[f32], t: usize, cols: usize) -> Q8Act {
        let nb = cols / BLOCK;
        let mut q = vec![0i8; t * cols];
        let mut d = vec![0f32; t * nb];
        for r in 0..t {
            for b in 0..nb {
                let s = &x[r * cols + b * BLOCK..r * cols + (b + 1) * BLOCK];
                let amax = s.iter().fold(0f32, |a, &v| a.max(v.abs()));
                let dd = amax / 127.0;
                d[r * nb + b] = dd;
                let inv = if dd > 0.0 { 1.0 / dd } else { 0.0 };
                for (i, &v) in s.iter().enumerate() {
                    q[r * cols + b * BLOCK + i] = (v * inv).round() as i8;
                }
            }
        }
        Q8Act { t, cols, q, d }
    }
}

/// Scalar reference: out[t][r] = Σ_c w[r][c] · x[t][c] on the quantized operands.
pub fn matmul_ref(w: &Q4Mat, x: &Q8Act, out: &mut [f32]) {
    let nb = w.cols / BLOCK;
    for t in 0..x.t {
        for r in 0..w.rows {
            let mut acc = 0f32;
            for b in 0..nb {
                let mut s = 0i32;
                for i in 0..BLOCK {
                    let byte = w.codes[(r * nb + b) * 16 + (i % 16)];
                    let code = if i < 16 { byte & 15 } else { byte >> 4 };
                    s += w.codebook[code as usize] as i32 * x.q[t * w.cols + b * BLOCK + i] as i32;
                }
                acc += s as f32 * half::f16::from_bits(w.scales[r * nb + b]).to_f32() * x.d[t * nb + b];
            }
            out[t * w.rows + r] = acc;
        }
    }
}

/// Rows `r0..r1` of `out[t][r]` (row stride w.rows), AVX2 (+ AVX-VNNI when available).
///
/// # Safety
/// Needs AVX2 (checked by the caller); `out` must hold x.t × w.rows values.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn matmul_rows_avx2(w: &Q4Mat, x: &Q8Act, out: *mut f32, r0: usize, r1: usize, vnni: bool) {
    use std::arch::x86_64::*;
    let nb = w.cols / BLOCK;
    let cb = _mm_loadu_si128(w.codebook.as_ptr() as *const __m128i);
    let cb2 = _mm256_broadcastsi128_si256(cb);
    let m4 = _mm256_set1_epi8(0x0f);
    let ones = _mm256_set1_epi16(1);
    const TMAX: usize = 8;
    debug_assert!(x.t <= TMAX);
    // Two rows per pass share each activation load (T ≤ 5: 2 × T accumulators stay in registers).
    let mut r = r0;
    if x.t <= 5 {
        while r + 2 <= r1 {
            let mut acc0 = [_mm256_setzero_ps(); 5];
            let mut acc1 = [_mm256_setzero_ps(); 5];
            let (c0, c1) = (w.codes.as_ptr().add(r * nb * 16), w.codes.as_ptr().add((r + 1) * nb * 16));
            let (s0, s1) = (w.scales.as_ptr().add(r * nb), w.scales.as_ptr().add((r + 1) * nb));
            for b in 0..nb {
                let raw0 = _mm_loadu_si128(c0.add(b * 16) as *const __m128i);
                let raw1 = _mm_loadu_si128(c1.add(b * 16) as *const __m128i);
                let w0 = _mm256_shuffle_epi8(cb2, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw0, 4), raw0), m4));
                let w1 = _mm256_shuffle_epi8(cb2, _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw1, 4), raw1), m4));
                let (a0, a1) = (_mm256_sign_epi8(w0, w0), _mm256_sign_epi8(w1, w1));
                let sc = _mm_cvtph_ps(_mm_set_epi16(0, 0, 0, 0, 0, 0, *s1.add(b) as i16, *s0.add(b) as i16));
                let (ws0, ws1) = (_mm_cvtss_f32(sc), _mm_cvtss_f32(_mm_shuffle_ps(sc, sc, 1)));
                for t in 0..x.t {
                    let xq = _mm256_loadu_si256(x.q.as_ptr().add(t * w.cols + b * BLOCK) as *const __m256i);
                    let xd = *x.d.get_unchecked(t * nb + b);
                    let (x0, x1) = (_mm256_sign_epi8(xq, w0), _mm256_sign_epi8(xq, w1));
                    let (d0, d1) = if vnni {
                        (dpbusd(a0, x0), dpbusd(a1, x1))
                    } else {
                        (_mm256_madd_epi16(_mm256_maddubs_epi16(a0, x0), ones), _mm256_madd_epi16(_mm256_maddubs_epi16(a1, x1), ones))
                    };
                    acc0[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_set1_ps(ws0 * xd), acc0[t]);
                    acc1[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1), _mm256_set1_ps(ws1 * xd), acc1[t]);
                }
            }
            for t in 0..x.t {
                for (rr, v) in [(r, acc0[t]), (r + 1, acc1[t])] {
                    let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
                    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
                    let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
                    *out.add(t * w.rows + rr) = _mm_cvtss_f32(s);
                }
            }
            r += 2;
        }
    }
    for r in r..r1 {
        let mut acc = [_mm256_setzero_ps(); TMAX];
        let codes = w.codes.as_ptr().add(r * nb * 16);
        let scales = w.scales.as_ptr().add(r * nb);
        for b in 0..nb {
            // 16 code bytes → 32 int8 weights: low nibbles are elements 0..16, high nibbles 16..32.
            let raw = _mm_loadu_si128(codes.add(b * 16) as *const __m128i);
            let both = _mm256_set_m128i(_mm_srli_epi16(raw, 4), raw);
            let idx = _mm256_and_si256(both, m4);
            let wq = _mm256_shuffle_epi8(cb2, idx);
            let ws = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(*scales.add(b) as i32)));
            let wabs = _mm256_sign_epi8(wq, wq);
            for t in 0..x.t {
                let xq = _mm256_loadu_si256(x.q.as_ptr().add(t * w.cols + b * BLOCK) as *const __m256i);
                let xs = _mm256_sign_epi8(xq, wq);
                let dot = if vnni { dpbusd(wabs, xs) } else { _mm256_madd_epi16(_mm256_maddubs_epi16(wabs, xs), ones) };
                let sc = _mm256_set1_ps(ws * *x.d.get_unchecked(t * nb + b));
                acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), sc, acc[t]);
            }
        }
        for t in 0..x.t {
            let v = acc[t];
            let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
            let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
            *out.add(t * w.rows + r) = _mm_cvtss_f32(s);
        }
    }
}

/// u8 × s8 dot products into 8 i32 lanes (`vpdpbusd`, AVX-VNNI, VEX-encoded).
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn dpbusd(u: std::arch::x86_64::__m256i, s: std::arch::x86_64::__m256i) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_si256();
    std::arch::asm!("{{vex}} vpdpbusd {acc}, {u}, {s}", acc = inout(ymm_reg) acc, u = in(ymm_reg) u, s = in(ymm_reg) s,
                    options(pure, nomem, nostack));
    acc
}

pub fn has_avx2() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

pub fn has_vnni() -> bool {
    // AVX-VNNI (VEX) is CPUID leaf 7 subleaf 1, EAX bit 4.
    let r = unsafe { std::arch::x86_64::__cpuid_count(7, 1) };
    (r.eax >> 4) & 1 == 1
}

#[repr(align(64))]
struct CachePadded<T>(T);

struct SpinPoolState {
    epoch: CachePadded<AtomicU64>,
    stop: CachePadded<AtomicBool>,
    job: std::cell::UnsafeCell<Option<JobPtr>>,
    worker_done: Vec<CachePadded<AtomicU64>>,
    busy_ns: Arc<Vec<AtomicU64>>,
    lag_ns: Arc<Vec<AtomicU64>>,
    t_post: CachePadded<AtomicU64>,
}
unsafe impl Sync for SpinPoolState {}

/// Persistent spin pool: `run(n, f)` calls f(i, n) for i in 0..n across the workers and the caller, then returns.
/// Workers busy-wait (no sleeps: C-state wake-ups cost more than an expert).
/// Lock-free acquire/release dispatch: caller writes `job` before `epoch.store(Release)`, each worker signals its own
/// cache-line-padded `worker_done[i]` (zero mutex thundering herd, zero cross-core cache-line bouncing on `done`).
/// Doze mode (opt-in, the Hy4 core; Flash Next keeps pure spinning): `keep_awake` (every engine window) sets AWAKE and
/// stamps the time; idle participants spin while AWAKE (one atomic load per poll); an idle participant clears it once the
/// last stamp is older than keep_awake's span (the engine: 1 s, a stamp per window) (a clock read every 4,096 polls), and then participants park until the next
/// `keep_awake`. No lost wake-ups: a parker announces itself, then re-checks AWAKE; keep_awake sets AWAKE before
/// reading the count. `idle_wait` replaces `spin_loop` in idle polling loops (H-023).
static DOZE: AtomicBool = AtomicBool::new(false);
static AWAKE: AtomicBool = AtomicBool::new(true);
static LAST_AWAKE_NS: AtomicU64 = AtomicU64::new(0);
static AWAKE_FOR_NS: AtomicU64 = AtomicU64::new(1_000_000_000);
static PARKED: std::sync::Mutex<Vec<std::thread::Thread>> = std::sync::Mutex::new(Vec::new());
static PARKING: AtomicU64 = AtomicU64::new(0);
fn doze_now() -> u64 {
    static B: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    B.get_or_init(std::time::Instant::now).elapsed().as_nanos() as u64
}
pub fn doze_enable() {
    LAST_AWAKE_NS.store(doze_now(), Ordering::Relaxed);
    DOZE.store(true, Ordering::Relaxed);
}
/// The engine is about to post work: participants spin until `ms` pass without another call; parked ones wake.
pub fn keep_awake(ms: u64) {
    AWAKE_FOR_NS.store(ms * 1_000_000, Ordering::Relaxed);
    LAST_AWAKE_NS.store(doze_now(), Ordering::Relaxed);
    AWAKE.store(true, Ordering::SeqCst);
    if DOZE.load(Ordering::Relaxed) && PARKING.load(Ordering::SeqCst) > 0 {
        for t in PARKED.lock().unwrap().iter() {
            t.unpark();
        }
    }
}
#[inline]
pub fn idle_wait() {
    if !DOZE.load(Ordering::Relaxed) {
        std::hint::spin_loop();
        return;
    }
    thread_local!(static ST: std::cell::Cell<(u32, bool)> = const { std::cell::Cell::new((0, false)) });
    if AWAKE.load(Ordering::Relaxed) {
        let (n, reg) = ST.with(|c| c.get());
        ST.with(|c| c.set((n.wrapping_add(1), reg)));
        if n % 4096 == 4095 && doze_now().saturating_sub(LAST_AWAKE_NS.load(Ordering::Relaxed)) > AWAKE_FOR_NS.load(Ordering::Relaxed) {
            AWAKE.store(false, Ordering::SeqCst);
        }
        std::hint::spin_loop();
        return;
    }
    let (n, reg) = ST.with(|c| c.get());
    if !reg {
        PARKED.lock().unwrap().push(std::thread::current());
        ST.with(|c| c.set((n, true)));
    }
    PARKING.fetch_add(1, Ordering::SeqCst);
    if !AWAKE.load(Ordering::SeqCst) {
        // the timeout keeps stop flags live
        std::thread::park_timeout(std::time::Duration::from_millis(100));
    }
    PARKING.fetch_sub(1, Ordering::SeqCst);
}

pub struct SpinPool {
    n: usize,
    state: Arc<SpinPoolState>,
    handles: Vec<std::thread::JoinHandle<()>>,
    /// Per participant: nanoseconds working and nanoseconds from the post to its start (BESPOKE_POOL_STATS, Phase V.5).
    pub busy_ns: Arc<Vec<AtomicU64>>,
    pub lag_ns: Arc<Vec<AtomicU64>>,
    base: std::time::Instant,
    timing: bool,
}

#[derive(Clone, Copy)]
struct JobPtr(*const (dyn Fn(usize, usize) + Sync));
unsafe impl Send for JobPtr {}
unsafe impl Sync for JobPtr {}

/// Pin the calling thread to one logical CPU (Linux; a no-op elsewhere or on failure). Returns whether it took.
pub fn pin_current_thread(cpu: usize) -> bool {
    #[cfg(target_os = "linux")]
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_SET(cpu, &mut set);
        return libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) == 0;
    }
    #[allow(unreachable_code)]
    false
}

/// Restrict the calling thread to a set of logical CPUs (Linux; no-op elsewhere). Returns whether it took.
pub fn pin_current_thread_set(cpus: &[usize]) -> bool {
    #[cfg(target_os = "linux")]
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        for &c in cpus {
            libc::CPU_SET(c, &mut set);
        }
        return libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) == 0;
    }
    #[allow(unreachable_code)]
    false
}

/// One logical CPU per physical core (the first sibling of each, cores in order), skipping logical CPU 0's core, at
/// most `n`: pins for a pool that must not share a core between two spinning participants (Linux sysfs; empty
/// elsewhere).
pub fn distinct_core_cpus(n: usize) -> Vec<usize> {
    let mut seen = std::collections::HashSet::new();
    let mut out = vec![];
    let core = |c: usize| -> Option<(String, String)> {
        let b = format!("/sys/devices/system/cpu/cpu{c}/topology");
        Some((std::fs::read_to_string(format!("{b}/physical_package_id")).ok()?, std::fs::read_to_string(format!("{b}/core_id")).ok()?))
    };
    let Some(c0) = core(0) else { return out };
    seen.insert(c0);
    for c in 1..1024 {
        if out.len() >= n {
            break;
        }
        let Some(k) = core(c) else { break };
        if seen.insert(k) {
            out.push(c);
        }
    }
    out
}

/// A list of logical CPUs from an environment variable ("2,4,6"), empty when unset.
pub fn cpu_list_env(var: &str) -> Vec<usize> {
    std::env::var(var).ok().map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect()).unwrap_or_default()
}

impl SpinPool {
    /// `n` participants including the calling thread. BESPOKE_CPU_PIN=c0,c1,..: participant i is pinned to logical CPU
    /// c_i (c0 = the calling thread), Phase V.5.
    pub fn new(n: usize) -> SpinPool {
        SpinPool::with_pins(n, cpu_list_env("BESPOKE_CPU_PIN"))
    }

    /// `new` with the pins given (participant i on logical CPU pins[i]; none past the list).
    pub fn with_pins(n: usize, pins: Vec<usize>) -> SpinPool {
        if let Some(&c) = pins.first() {
            pin_current_thread(c);
        }
        let busy_ns: Arc<Vec<AtomicU64>> = Arc::new((0..n).map(|_| AtomicU64::new(0)).collect());
        let lag_ns: Arc<Vec<AtomicU64>> = Arc::new((0..n).map(|_| AtomicU64::new(0)).collect());
        let state = Arc::new(SpinPoolState {
            epoch: CachePadded(AtomicU64::new(0)),
            stop: CachePadded(AtomicBool::new(false)),
            job: std::cell::UnsafeCell::new(None),
            worker_done: (0..n).map(|_| CachePadded(AtomicU64::new(0))).collect(),
            busy_ns: busy_ns.clone(),
            lag_ns: lag_ns.clone(),
            t_post: CachePadded(AtomicU64::new(0)),
        });
        let mut handles = vec![];
        let base = std::time::Instant::now();
        let timing = std::env::var("BESPOKE_POOL_STATS").is_ok();
        let skip: Option<usize> = std::env::var("BESPOKE_AB_POOL_SKIP").ok().and_then(|v| v.parse().ok());
        for i in 1..n {
            let st = state.clone();
            let pin = pins.get(i).copied();
            handles.push(std::thread::spawn(move || {
                if let Some(c) = pin {
                    pin_current_thread(c);
                }
                let mut seen = 0u64;
                loop {
                    let e = st.epoch.0.load(Ordering::Acquire);
                    if e == seen {
                        if st.stop.0.load(Ordering::Relaxed) {
                            return;
                        }
                        idle_wait();
                        continue;
                    }
                    seen = e;
                    // BESPOKE_AB_POOL_SKIP=i: participant i sits out in arm 0 (the tasks are dealt from a shared counter)
                    if skip == Some(i) && ab_arm() == 0 {
                        st.worker_done[i].0.store(seen, Ordering::Release);
                        continue;
                    }
                    // Safe: caller wrote `st.job` before `st.epoch.store(Release)` and waits for `worker_done[i] == seen`
                    // before mutating `st.job` again or returning.
                    let jp = unsafe { (*st.job.get()).unwrap_unchecked() };
                    if timing {
                        let t0 = base.elapsed().as_nanos() as u64;
                        st.lag_ns[i].fetch_add(t0.saturating_sub(st.t_post.0.load(Ordering::Relaxed)), Ordering::Relaxed);
                        unsafe { (*jp.0)(i, n) };
                        st.busy_ns[i].fetch_add(base.elapsed().as_nanos() as u64 - t0, Ordering::Relaxed);
                    } else {
                        unsafe { (*jp.0)(i, n) };
                    }
                    st.worker_done[i].0.store(seen, Ordering::Release);
                }
            }));
        }
        SpinPool { n, state, handles, busy_ns, lag_ns, base, timing }
    }

    pub fn threads(&self) -> usize {
        self.n
    }

    pub fn run(&self, f: &(dyn Fn(usize, usize) + Sync)) {
        if self.n <= 1 {
            if self.timing {
                let t0 = self.base.elapsed().as_nanos() as u64;
                f(0, 1);
                self.busy_ns[0].fetch_add(self.base.elapsed().as_nanos() as u64 - t0, Ordering::Relaxed);
            } else {
                f(0, 1);
            }
            return;
        }
        // Lifetime erased: all workers finish (`worker_done[i] == next`) before this returns.
        let jp = JobPtr(unsafe { std::mem::transmute::<&(dyn Fn(usize, usize) + Sync), &'static (dyn Fn(usize, usize) + Sync)>(f) });
        unsafe { *self.state.job.get() = Some(jp) };
        if self.timing {
            self.state.t_post.0.store(self.base.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        let next = self.state.epoch.0.load(Ordering::Relaxed) + 1;
        self.state.epoch.0.store(next, Ordering::Release);
        if self.timing {
            let t0 = self.base.elapsed().as_nanos() as u64;
            f(0, self.n);
            self.busy_ns[0].fetch_add(self.base.elapsed().as_nanos() as u64 - t0, Ordering::Relaxed);
        } else {
            f(0, self.n);
        }
        for i in 1..self.n {
            while self.state.worker_done[i].0.load(Ordering::Acquire) < next {
                std::hint::spin_loop();
            }
        }
    }
}

impl Drop for SpinPool {
    fn drop(&mut self) {
        self.state.stop.0.store(true, Ordering::Relaxed);
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

/// Two matrices of the same shape on the same activations in one pool dispatch (gate + up, Phase V.5): each
/// participant computes its row range of both. Same per-row arithmetic as two `matmul` calls.
pub fn matmul2(pool: &SpinPool, w1: &Q4Mat, w2: &Q4Mat, x: &Q8Act, out1: &mut [f32], out2: &mut [f32]) {
    assert!(w1.rows == w2.rows && w1.cols == w2.cols && x.cols == w1.cols && x.t <= 8);
    assert!(out1.len() >= x.t * w1.rows && out2.len() >= x.t * w2.rows);
    let vnni = has_vnni();
    let (p1, p2) = (out1.as_mut_ptr() as usize, out2.as_mut_ptr() as usize);
    pool.run(&|i, n| {
        let per = w1.rows.div_ceil(n).div_ceil(8) * 8;
        let (r0, r1) = ((i * per).min(w1.rows), ((i + 1) * per).min(w1.rows));
        if r0 < r1 {
            unsafe {
                matmul_rows_avx2(w1, x, p1 as *mut f32, r0, r1, vnni);
                matmul_rows_avx2(w2, x, p2 as *mut f32, r0, r1, vnni);
            }
        }
    });
}

/// out[t][r] for all rows, split across the pool.
pub fn matmul(pool: &SpinPool, w: &Q4Mat, x: &Q8Act, out: &mut [f32]) {
    assert!(out.len() >= x.t * w.rows && x.cols == w.cols && x.t <= 8);
    let vnni = has_vnni();
    let ptr = out.as_mut_ptr() as usize;
    pool.run(&|i, n| {
        // Row ranges in multiples of 8 rows (cache-line friendly writes).
        let per = w.rows.div_ceil(n).div_ceil(8) * 8;
        let (r0, r1) = ((i * per).min(w.rows), ((i + 1) * per).min(w.rows));
        if r0 < r1 {
            unsafe { matmul_rows_avx2(w, x, ptr as *mut f32, r0, r1, vnni) };
        }
    });
}

/// A SwiGLU expert: gate, up (inter × hidden), down (hidden × inter).
pub struct Expert {
    pub gate: Q4Mat,
    pub up: Q4Mat,
    pub down: Q4Mat,
}

impl Expert {
    pub fn bytes(&self) -> usize {
        self.gate.bytes() + self.up.bytes() + self.down.bytes()
    }

    /// Reference: the same Q4L weights with f32 activations (no int8 activation quantization); slow, single thread.
    pub fn forward_f32(&self, x: &[f32], t: usize) -> Vec<f32> {
        let (h, inter) = (self.gate.cols, self.gate.rows);
        let mv = |m: &Q4Mat, v: &[f32]| -> Vec<f32> { (0..m.rows).map(|r| (0..m.cols).map(|c| m.get(r, c) * v[c]).sum()).collect() };
        let mut y = vec![0f32; t * h];
        for r in 0..t {
            let xr = &x[r * h..(r + 1) * h];
            let (g, u) = (mv(&self.gate, xr), mv(&self.up, xr));
            let a: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| g / (1.0 + (-g).exp()) * u).collect();
            y[r * h..(r + 1) * h].copy_from_slice(&mv(&self.down, &a));
        }
        let _ = inter;
        y
    }

    /// y[t] = down(silu(gate x[t]) · up x[t]) for T ≤ 8 rows of `x` (hidden wide).
    /// As `forward` on activations quantized once by the caller (one quantization per post for all its experts) and
    /// gate + up in one dispatch (Phase V.5). Bit-identical to `forward`.
    pub fn forward_q(&self, pool: &SpinPool, xq: &Q8Act, t: usize) -> Vec<f32> {
        let (h, inter) = (self.gate.cols, self.gate.rows);
        let mut g = vec![0f32; t * inter];
        let mut u = vec![0f32; t * inter];
        matmul2(pool, &self.gate, &self.up, xq, &mut g, &mut u);
        let a: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| g / (1.0 + (-g).exp()) * u).collect();
        let aq = Q8Act::quantize(&a, t, inter);
        let mut y = vec![0f32; t * h];
        matmul(pool, &self.down, &aq, &mut y);
        y
    }

    pub fn forward(&self, pool: &SpinPool, x: &[f32], t: usize) -> Vec<f32> {
        let (h, inter) = (self.gate.cols, self.gate.rows);
        let xq = Q8Act::quantize(x, t, h);
        let mut g = vec![0f32; t * inter];
        let mut u = vec![0f32; t * inter];
        matmul(pool, &self.gate, &xq, &mut g);
        matmul(pool, &self.up, &xq, &mut u);
        let a: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| g / (1.0 + (-g).exp()) * u).collect();
        let aq = Q8Act::quantize(&a, t, inter);
        let mut y = vec![0f32; t * h];
        matmul(pool, &self.down, &aq, &mut y);
        y
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rnd(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((s >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * 2.0
            })
            .collect()
    }

    #[test]
    fn kernel_matches_reference() {
        if !has_avx2() {
            return;
        }
        let (rows, cols, t) = (72, 256, 3);
        let w = Q4Mat::quantize(&rnd(rows * cols, 1), rows, cols, IQ4NL);
        let x = Q8Act::quantize(&rnd(t * cols, 2), t, cols);
        let mut a = vec![0f32; t * rows];
        let mut b = vec![0f32; t * rows];
        matmul_ref(&w, &x, &mut a);
        let pool = SpinPool::new(3);
        matmul(&pool, &w, &x, &mut b);
        for (p, q) in a.iter().zip(&b) {
            assert!((p - q).abs() <= 1e-3 * p.abs().max(1.0), "{p} vs {q}");
        }
        if has_vnni() {
            let mut c = vec![0f32; t * rows];
            unsafe { matmul_rows_avx2(&w, &x, c.as_mut_ptr(), 0, rows, false) };
            for (p, q) in a.iter().zip(&c) {
                assert!((p - q).abs() <= 1e-3 * p.abs().max(1.0));
            }
        }
    }
}
