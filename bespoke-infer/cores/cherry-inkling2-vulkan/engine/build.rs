//! Compile `shaders/*.comp` to SPIR-V (glslc, Vulkan 1.3). Kernel variants are specialization constants at runtime.
use std::path::PathBuf;
use std::process::Command;

/// DFly2-KV Stage 2A shaders, explicitly registered here as well as auto-discovered: a missing or
/// misspelled stage fails the build instead of silently dropping part of the draft CB.
const DFLY2KV_SHADERS: [&str; 9] = [
    "dfly2kv_prep", "dfly2kv_mtp", "dfly2kv_qk", "dfly2kv_rel",
    "dfly2kv_attn", "dfly2kv_merge", "dfly2kv_corr", "dfly2kv_sample",
    "draft_lm_head_map",
];

fn main() {
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let glslc = std::env::var("GLSLC").unwrap_or_else(|_| "glslc".into());
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-env-changed=GLSLC");
    let mut code = String::from("/// SPIR-V per shader file stem.\npub fn get(name: &str) -> &'static [u8] {\n    match name {\n");
    let mut names: Vec<String> = std::fs::read_dir("shaders")
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "comp"))
        .map(|p| p.file_stem().unwrap().to_str().unwrap().to_owned())
        .collect();
    for name in DFLY2KV_SHADERS {
        assert!(names.iter().any(|n| n == name), "missing shader shaders/{name}.comp");
    }
    names.sort();
    names.dedup();
    for stem in names {
        let p = PathBuf::from("shaders").join(format!("{stem}.comp"));
        println!("cargo:rerun-if-changed={}", p.display());
        let spv = out.join(format!("{stem}.spv"));
        let st = Command::new(&glslc)
            .args(["-O", "--target-env=vulkan1.3", "-Ishaders", "-o"])
            .arg(&spv)
            .arg(&p)
            .status()
            .unwrap_or_else(|e| panic!("running {glslc}: {e}"));
        assert!(st.success(), "glslc failed on {}", p.display());
        code += &format!("        \"{stem}\" => include_bytes!(concat!(env!(\"OUT_DIR\"), \"/{stem}.spv\")),\n");
    }
    code += "        _ => panic!(\"no shader {name}\"),\n    }\n}\n";
    std::fs::write(out.join("spirv.rs"), code).unwrap();
}
