//! Compile every `shaders/*.comp` to SPIR-V with glslc.
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let glslc = std::env::var("GLSLC").unwrap_or_else(|_| "glslc".into());
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-env-changed=GLSLC");
    let mut names = vec![];
    for e in std::fs::read_dir("shaders").unwrap() {
        let p = e.unwrap().path();
        println!("cargo:rerun-if-changed={}", p.display());
        if p.extension().is_some_and(|x| x == "comp") {
            let stem = p.file_stem().unwrap().to_str().unwrap().to_owned();
            let spv = out.join(format!("{stem}.spv"));
            let st = Command::new(&glslc)
                .args(["-O", "--target-env=vulkan1.3", "-o"])
                .arg(&spv)
                .arg(&p)
                .status()
                .unwrap_or_else(|e| panic!("running {glslc}: {e}"));
            assert!(st.success(), "glslc failed on {}", p.display());
            names.push(stem);
        }
    }
    names.sort();
    let consts: String = names
        .iter()
        .map(|n| format!("pub const {}: &[u8] = include_bytes!(concat!(env!(\"OUT_DIR\"), \"/{n}.spv\"));\n", n.to_uppercase()))
        .collect();
    std::fs::write(out.join("spirv.rs"), consts).unwrap();
}
