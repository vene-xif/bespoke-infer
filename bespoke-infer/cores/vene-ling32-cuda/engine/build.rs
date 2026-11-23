//! Compile every `kernels/*.cu` to a cubin for the target architecture with nvcc (CUDA_ARCH, default sm_86). `ling.cu`
//! includes the Hy4 core's `hy4.cu` and through it the Flash Next core's `gguf.cu`, both unchanged (their
//! bundles stay byte-identical).
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let arch = std::env::var("CUDA_ARCH").unwrap_or_else(|_| "sm_86".into());
    let nvcc = std::env::var("NVCC").unwrap_or_else(|_| "/usr/local/cuda/bin/nvcc".into());
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let shared = "../../vene-flashnext-cuda/engine/kernels";
    let hy4 = "../../vene-hy4-cuda/engine/kernels";
    println!("cargo:rerun-if-env-changed=CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=BESPOKE_SKIP_NVCC");
    println!("cargo:rerun-if-changed=kernels");
    println!("cargo:rerun-if-changed={shared}/gguf.cu");
    println!("cargo:rerun-if-changed={shared}/gguf_tables.cuh");
    println!("cargo:rerun-if-changed={hy4}/hy4.cu");
    let skip = std::env::var("BESPOKE_SKIP_NVCC").is_ok();
    let mut names = vec![];
    for entry in std::fs::read_dir("kernels").unwrap() {
        let path = entry.unwrap().path();
        println!("cargo:rerun-if-changed={}", path.display());
        if path.extension().is_some_and(|e| e == "cu") {
            let stem = path.file_stem().unwrap().to_str().unwrap().to_owned();
            let cubin = out.join(format!("{stem}.cubin"));
            names.push(stem);
            if skip {
                std::fs::write(&cubin, b"").unwrap();
                continue;
            }
            let status = Command::new(&nvcc)
                .args(["-cubin", "-O3", "-std=c++17", "--use_fast_math", "-lineinfo"])
                .arg(format!("-arch={arch}"))
                .arg(format!("-I{shared}"))
                .arg(format!("-I{hy4}"))
                .arg("-o")
                .arg(&cubin)
                .arg(&path)
                .status()
                .unwrap_or_else(|e| panic!("running {nvcc}: {e} (set NVCC, or build this crate only on a CUDA machine)"));
            assert!(status.success(), "nvcc failed on {}", path.display());
        }
    }
    names.sort();
    let consts: String = names
        .iter()
        .map(|n| format!("pub const {}: &[u8] = include_bytes!(concat!(env!(\"OUT_DIR\"), \"/{n}.cubin\"));\n", n.to_uppercase()))
        .collect();
    std::fs::write(out.join("cubins.rs"), consts).unwrap();
}
