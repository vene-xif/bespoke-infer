//! Compile every `shaders/*.comp` to SPIR-V with glslc, twice: the default (RDNA2) build and the GCN build
//! (`-DGCN`: wave64, no f16 arithmetic) as `<NAME>_GCN`. Shaders whose first line says `// rdna-only` get no GCN build.
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let glslc = std::env::var("GLSLC").unwrap_or_else(|_| "glslc".into());
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-env-changed=GLSLC");
    let mut consts = String::new();
    let mut lookup = String::from("/// SPIR-V by shader file stem; `gcn` picks the GCN build (falls back to the default one).\npub fn get(name: &str, gcn: bool) -> Option<&'static [u8]> {\n    match (name, gcn) {\n");
    let mut entries: Vec<_> = std::fs::read_dir("shaders").unwrap().map(|e| e.unwrap().path()).collect();
    entries.sort();
    for p in entries {
        println!("cargo:rerun-if-changed={}", p.display());
        if p.extension().is_none_or(|x| x != "comp") {
            continue;
        }
        let stem = p.file_stem().unwrap().to_str().unwrap().to_owned();
        let src = std::fs::read_to_string(&p).unwrap();
        let rdna_only = src.lines().nth(1).is_some_and(|l| l.contains("rdna-only"));
        for (suffix, defs) in [("", vec![]), ("_gcn", vec!["-DGCN"])] {
            if rdna_only && !suffix.is_empty() {
                continue;
            }
            let spv = out.join(format!("{stem}{suffix}.spv"));
            let st = Command::new(&glslc)
                .args(["-O", "--target-env=vulkan1.3"])
                .args(&defs)
                .arg("-o")
                .arg(&spv)
                .arg(&p)
                .status()
                .unwrap_or_else(|e| panic!("running {glslc}: {e}"));
            assert!(st.success(), "glslc failed on {}{suffix}", p.display());
            lookup += &format!("        (\"{stem}\", {}) => Some({}),\n", !suffix.is_empty(), format!("{stem}{suffix}").to_uppercase());
            consts += &format!(
                "pub const {}: &[u8] = include_bytes!(concat!(env!(\"OUT_DIR\"), \"/{stem}{suffix}.spv\"));\n",
                format!("{stem}{suffix}").to_uppercase()
            );
        }
    }
    lookup += "        (n, true) => get(n, false),\n        _ => None,\n    }\n}\n";
    std::fs::write(out.join("spirv.rs"), consts + &lookup).unwrap();
}
