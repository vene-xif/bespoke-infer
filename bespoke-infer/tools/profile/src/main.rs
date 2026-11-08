//! Machine profile (docs/recipe/PLAYBOOK.md step 0): what this machine actually does, measured, plus the device facts
//! that shape a core. Writes `machines/<name>.toml`; every bench result is later reported as a % of these numbers.
//!
//! GPU (Vulkan, via the SDK runtime): VRAM streaming read, f32 FMA, packed f16 FMA (RDNA), host→VRAM and VRAM→host
//! DMA copies, zero-copy GPU reads of host RAM (PCIe), empty submit round trip. CPU: memory read bandwidth (1 thread /
//! all threads), f32 FMA (AVX2+FMA, 1 thread / all threads). Best of several runs each.

use anyhow::{Context, Result};
use ash::vk;
use bespoke_sdk_vk::{spirv, Arena, Place, Push, Rec, Vk};
use clap::Parser;
use std::ffi::CStr;
use std::fmt::Write as _;
use std::time::Instant;

#[derive(Parser)]
struct Cli {
    /// Machine name (output file name, `name` field).
    #[arg(long)]
    name: String,
    /// Vulkan device name filter.
    #[arg(long, default_value = "")]
    device: String,
    /// Output path (default machines/<name>.toml).
    #[arg(long)]
    out: Option<std::path::PathBuf>,
    /// Bytes for the GPU VRAM read test (MiB).
    /// (Default 4 GiB: well beyond on-die caches such as RDNA2's 128 MiB Infinity Cache, which inflates a 1 GiB test.)
    #[arg(long, default_value_t = 4096)]
    vram_mib: usize,
    /// Bytes for host-side tests (MiB).
    #[arg(long, default_value_t = 512)]
    host_mib: usize,
}

const RUNS: usize = 5;

/// Best (minimum) seconds of `RUNS` timed runs.
fn best<F: FnMut() -> Result<()>>(mut f: F) -> Result<f64> {
    f()?; // warm-up
    let mut b = f64::MAX;
    for _ in 0..RUNS {
        let t = Instant::now();
        f()?;
        b = b.min(t.elapsed().as_secs_f64());
    }
    Ok(b)
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let v = Vk::new(&cli.device)?;
    let gcn = v.subgroup_size == 64;
    let mut toml = String::new();
    let date = std::process::Command::new("date").arg("-Iseconds").output().map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned()).unwrap_or_default();
    let commit = std::process::Command::new("git").args(["rev-parse", "--short", "HEAD"]).output().map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned()).unwrap_or_default();
    writeln!(toml, "# Machine profile (docs/recipe/PLAYBOOK.md step 0), written by bespoke-profile. Re-run on hardware / driver changes.")?;
    writeln!(toml, "name = {:?}\nmeasured = {date:?}\ntool_commit = {commit:?}\n", cli.name)?;

    // ---- facts -------------------------------------------------------------------------------------------------
    let props = unsafe { v.instance.get_physical_device_properties(v.pdev) };
    let mut drv = vk::PhysicalDeviceDriverProperties::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut drv);
    unsafe { v.instance.get_physical_device_properties2(v.pdev, &mut p2) };
    let driver = format!(
        "{} {}",
        unsafe { CStr::from_ptr(drv.driver_name.as_ptr()) }.to_string_lossy(),
        unsafe { CStr::from_ptr(drv.driver_info.as_ptr()) }.to_string_lossy()
    );
    let mp = unsafe { v.instance.get_physical_device_memory_properties(v.pdev) };
    let qf = unsafe { v.instance.get_physical_device_queue_family_properties(v.pdev) };
    let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
    let mut ff = vk::PhysicalDeviceFeatures2::default().push_next(&mut f12).push_next(&mut f13);
    unsafe { v.instance.get_physical_device_features2(v.pdev, &mut ff) };
    writeln!(toml, "[gpu]\nname = {:?}\ndriver = {driver:?}\nsubgroup_size = {}", v.name, v.subgroup_size)?;
    writeln!(toml, "shared_memory_per_workgroup_bytes = {}", props.limits.max_compute_shared_memory_size)?;
    writeln!(toml, "shader_float16 = {}\nshader_int8 = {}\ninteger_dot_product = {}", f12.shader_float16 != 0, f12.shader_int8 != 0, f13.shader_integer_dot_product != 0)?;
    let heaps: Vec<String> = (0..mp.memory_heap_count as usize)
        .map(|i| {
            let h = mp.memory_heaps[i];
            let types: Vec<String> = (0..mp.memory_type_count as usize).filter(|&t| mp.memory_types[t].heap_index as usize == i).map(|t| format!("{:?}", mp.memory_types[t].property_flags)).collect();
            format!("{{ gib = {:.2}, device_local = {}, types = {:?} }}", h.size as f64 / (1u64 << 30) as f64, h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL), types)
        })
        .collect();
    writeln!(toml, "memory_heaps = [\n  {}\n]", heaps.join(",\n  "))?;
    let qfs: Vec<String> = qf.iter().map(|q| format!("{{ flags = {:?}, count = {} }}", format!("{:?}", q.queue_flags), q.queue_count)).collect();
    writeln!(toml, "queue_families = [\n  {}\n]", qfs.join(",\n  "))?;
    if let Some(l) = pcie_link(&v.name) {
        writeln!(toml, "pcie_link = {l:?}  # slowest link between the GPU and the root complex (sysfs)")?;
    }
    writeln!(toml, "# The SDK uses a compute-only family when there is one (async compute: doesn't block the desktop; amdgpu's\n# watchdog there is 60 s instead of 10 s).\n")?;

    // ---- GPU measurements ---------------------------------------------------------------------------------------
    let read = v.pipe("prof_read", spirv::get("prof_read", gcn).unwrap(), 128, v.subgroup_size)?;
    let fma = v.pipe("prof_fma", spirv::get("prof_fma", gcn).unwrap(), 128, v.subgroup_size)?;
    let fma16 = if gcn { None } else { Some(v.pipe("prof_fma16", spirv::get("prof_fma16", false).unwrap(), 128, v.subgroup_size)?) };
    let mut rec = Rec::new(&v)?;
    let groups = 4096u32;
    let mut dev = Arena::new(Place::DeviceOnly, 64 << 20);
    let mut host = Arena::new(Place::Host, 64 << 20);
    let mut back = Arena::new(Place::Readback, 64 << 20);
    let out = dev.alloc(&v, groups as usize * 256 * 4)?;

    let vbytes = cli.vram_mib << 20;
    let vram = dev.alloc(&v, vbytes)?;
    let passes = 8u32;
    let t = best(|| {
        rec.begin(&v)?;
        rec.dispatch(&v, &read, &Push::new().ptr(vram.addr).ptr(out.addr).u((vbytes / 16) as u32).u(passes), (groups, 1, 1));
        rec.run(&v)
    })?;
    let vram_gbs = vbytes as f64 * passes as f64 / t / 1e9;
    eprintln!("VRAM read: {vram_gbs:.0} GB/s");

    let iters = 16384u32;
    let threads = groups as f64 * 256.0;
    let t = best(|| {
        rec.begin(&v)?;
        rec.dispatch(&v, &fma, &Push::new().ptr(out.addr).u(iters), (groups, 1, 1));
        rec.run(&v)
    })?;
    let f32_tflops = threads * iters as f64 * 16.0 / t / 1e12;
    eprintln!("GPU f32 FMA: {f32_tflops:.1} TFLOPS");
    let f16_tflops = match &fma16 {
        Some(p) => {
            let t = best(|| {
                rec.begin(&v)?;
                rec.dispatch(&v, p, &Push::new().ptr(out.addr).u(iters), (groups, 1, 1));
                rec.run(&v)
            })?;
            let x = threads * iters as f64 * 32.0 / t / 1e12;
            eprintln!("GPU f16 (packed) FMA: {x:.1} TFLOPS");
            Some(x)
        }
        None => None,
    };

    let hbytes = cli.host_mib << 20;
    let hsrc = host.alloc(&v, hbytes)?;
    hsrc.zero();
    let vdst = dev.alloc(&v, hbytes)?;
    let rdst = back.alloc(&v, hbytes)?;
    let reps = 4;
    let t = best(|| {
        rec.begin(&v)?;
        for _ in 0..reps {
            rec.copy(&v, &hsrc, &vdst, hbytes);
        }
        rec.run(&v)
    })?;
    let h2d = hbytes as f64 * reps as f64 / t / 1e9;
    let t = best(|| {
        rec.begin(&v)?;
        for _ in 0..reps {
            rec.copy(&v, &vdst, &rdst, hbytes);
        }
        rec.run(&v)
    })?;
    let d2h = hbytes as f64 * reps as f64 / t / 1e9;
    let t = best(|| {
        rec.begin(&v)?;
        rec.dispatch(&v, &read, &Push::new().ptr(hsrc.addr).ptr(out.addr).u((hbytes / 16) as u32).u(2), (groups, 1, 1));
        rec.run(&v)
    })?;
    let zc = hbytes as f64 * 2.0 / t / 1e9;
    eprintln!("host→VRAM copy {h2d:.1} GB/s, VRAM→host copy {d2h:.1} GB/s, GPU zero-copy read of host RAM {zc:.1} GB/s");
    let mut lat = vec![];
    for _ in 0..200 {
        let t0 = Instant::now();
        rec.begin(&v)?;
        rec.run(&v)?;
        lat.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    lat.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let submit_us = lat[lat.len() / 2];
    eprintln!("empty submit round trip (median): {submit_us:.0} µs");

    writeln!(toml, "[gpu.measured]")?;
    writeln!(toml, "vram_read_gbs = {vram_gbs:.1}")?;
    writeln!(toml, "f32_fma_tflops = {f32_tflops:.2}")?;
    if let Some(x) = f16_tflops {
        writeln!(toml, "f16_packed_fma_tflops = {x:.2}")?;
    }
    writeln!(toml, "host_to_vram_copy_gbs = {h2d:.2}\nvram_to_host_copy_gbs = {d2h:.2}\ngpu_zero_copy_read_host_gbs = {zc:.2}")?;
    writeln!(toml, "submit_round_trip_us = {submit_us:.0}\n")?;
    dev.free_all(&v);
    host.free_all(&v);
    back.free_all(&v);

    // ---- CPU ----------------------------------------------------------------------------------------------------
    let cpuinfo = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let model = cpuinfo.lines().find(|l| l.starts_with("model name")).and_then(|l| l.split(':').nth(1)).unwrap_or("").trim().to_owned();
    let flags: Vec<&str> = cpuinfo.lines().find(|l| l.starts_with("flags")).and_then(|l| l.split(':').nth(1)).unwrap_or("").split_whitespace().collect();
    let isa: Vec<&str> = ["sse4_2", "avx", "avx2", "fma", "f16c", "avx512f", "avx512bw", "avx512_vnni", "avx_vnni", "avx512_bf16"].into_iter().filter(|f| flags.contains(f)).collect();
    let nthreads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let cores: std::collections::BTreeSet<&str> = cpuinfo.lines().filter(|l| l.starts_with("core id")).collect();
    let meminfo = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let mem_kb = |k: &str| meminfo.lines().find(|l| l.starts_with(k)).and_then(|l| l.split_whitespace().nth(1)).and_then(|x| x.parse::<f64>().ok()).unwrap_or(0.0);
    writeln!(toml, "[cpu]\nmodel = {model:?}\nphysical_cores = {}\nthreads = {nthreads}\nisa = {isa:?}", cores.len().max(1))?;
    writeln!(toml, "ram_total_gib = {:.1}\nram_available_gib_at_measure = {:.1}\n", mem_kb("MemTotal:") / 1048576.0, mem_kb("MemAvailable:") / 1048576.0)?;

    let n = (cli.host_mib << 20) / 4;
    let data: Vec<f32> = (0..n).map(|i| (i % 7) as f32).collect();
    let sum_slice = |s: &[f32]| -> f32 {
        let mut acc = [0f32; 16];
        for c in s.chunks_exact(16) {
            for k in 0..16 {
                acc[k] += c[k];
            }
        }
        acc.iter().sum()
    };
    let mut sink = 0f32;
    let t1 = best(|| {
        sink += sum_slice(&data);
        Ok(())
    })?;
    let bw1 = (n * 4) as f64 / t1 / 1e9;
    let tn = best(|| {
        let per = n.div_ceil(nthreads);
        let s: f32 = std::thread::scope(|sc| {
            let hs: Vec<_> = data.chunks(per).map(|ch| sc.spawn(move || sum_slice(ch))).collect();
            hs.into_iter().map(|h| h.join().unwrap()).sum()
        });
        sink += s;
        Ok(())
    })?;
    let bwn = (n * 4) as f64 / tn / 1e9;
    eprintln!("CPU read: 1 thread {bw1:.1} GB/s, {nthreads} threads {bwn:.1} GB/s");
    drop(data);

    let (g1, gn) = if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        let iters = 50_000_000u64;
        let one = || unsafe { cpu_fma(iters) };
        let t1 = best(|| {
            sink += one();
            Ok(())
        })?;
        let tn = best(|| {
            let s: f32 = std::thread::scope(|sc| (0..nthreads).map(|_| sc.spawn(one)).collect::<Vec<_>>().into_iter().map(|h| h.join().unwrap()).sum());
            sink += s;
            Ok(())
        })?;
        let flops = iters as f64 * 10.0 * 8.0 * 2.0;
        (Some(flops / t1 / 1e9), Some(flops * nthreads as f64 / tn / 1e9))
    } else {
        (None, None)
    };
    if let (Some(a), Some(b)) = (g1, gn) {
        eprintln!("CPU f32 FMA (AVX2): 1 thread {a:.0} GFLOPS, {nthreads} threads {b:.0} GFLOPS");
    }
    std::hint::black_box(sink);
    writeln!(toml, "[cpu.measured]\nmem_read_gbs_1_thread = {bw1:.1}\nmem_read_gbs_all_threads = {bwn:.1}")?;
    if let (Some(a), Some(b)) = (g1, gn) {
        writeln!(toml, "f32_fma_gflops_1_thread = {a:.0}\nf32_fma_gflops_all_threads = {b:.0}")?;
    }

    let path = cli.out.unwrap_or_else(|| std::path::PathBuf::from(format!("machines/{}.toml", cli.name)));
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p)?;
    }
    std::fs::write(&path, toml).with_context(|| format!("{}", path.display()))?;
    eprintln!("wrote {}", path.display());
    Ok(())
}

/// 10 independent 8-wide FMA chains, `iters` steps: 160 flops per step.
#[target_feature(enable = "avx2,fma")]
unsafe fn cpu_fma(iters: u64) -> f32 {
    use std::arch::x86_64::*;
    let m = _mm256_set1_ps(0.999_999);
    let c = _mm256_set1_ps(1e-7);
    let mut a = [_mm256_set1_ps(1.0); 10];
    for (i, x) in a.iter_mut().enumerate() {
        *x = _mm256_set1_ps(i as f32);
    }
    for _ in 0..iters {
        for x in a.iter_mut() {
            *x = _mm256_fmadd_ps(*x, m, c);
        }
    }
    let mut out = [0f32; 8];
    let mut s = a[0];
    for x in &a[1..] {
        s = _mm256_add_ps(s, *x);
    }
    _mm256_storeu_ps(out.as_mut_ptr(), s);
    out.iter().sum()
}

/// The slowest PCIe link on the path from the GPU (pci address in the device name, "[pci bb:dd.f]") to the root
/// complex, from sysfs: on-card bridges can report a faster link than the CPU's root port actually runs.
fn pcie_link(dev_name: &str) -> Option<String> {
    let a = dev_name.split("[pci ").nth(1)?.trim_end_matches(']');
    let mut p = std::fs::canonicalize(format!("/sys/bus/pci/devices/0000:{a}")).ok()?;
    let mut best: Option<(f64, u32, String)> = None;
    loop {
        if let (Ok(sp), Ok(w)) = (std::fs::read_to_string(p.join("current_link_speed")), std::fs::read_to_string(p.join("current_link_width"))) {
            let gt: f64 = sp.split_whitespace().next()?.parse().ok()?;
            let w: u32 = w.trim().parse().ok()?;
            let gen = match gt as u32 { 2 => 1, 5 => 2, 8 => 3, 16 => 4, 32 => 5, _ => 0 };
            let desc = format!("PCIe {gen}.0 x{w} ({gt} GT/s)");
            if best.as_ref().is_none_or(|b| (gt * w as f64) < (b.0 * b.1 as f64)) {
                best = Some((gt, w, desc));
            }
        }
        if !p.pop() || !p.to_string_lossy().contains("pci") {
            break;
        }
    }
    best.map(|b| b.2)
}
