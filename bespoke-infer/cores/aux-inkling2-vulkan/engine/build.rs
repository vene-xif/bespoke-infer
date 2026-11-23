//! Compile `shaders/*.comp` to SPIR-V (glslc, Vulkan 1.3). Kernel variants are specialization constants at runtime.
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let glslc = std::env::var("GLSLC").unwrap_or_else(|_| "glslc".into());
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-env-changed=GLSLC");
    let mut code = String::from("/// SPIR-V per shader file stem.\npub fn get(name: &str) -> &'static [u8] {\n    match name {\n");
    let mut entries: Vec<_> = std::fs::read_dir("shaders").unwrap().map(|e| e.unwrap().path()).collect();
    entries.sort();
    for p in entries {
        println!("cargo:rerun-if-changed={}", p.display());
        if p.extension().is_none_or(|x| x != "comp") {
            continue;
        }
        let stem = p.file_stem().unwrap().to_str().unwrap().to_owned();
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
