//! Render one chat case of a prompt spec with the SDK template (debugging template parity with HF).
//! Usage: cargo run --example render -p bespoke-sdk-tokenize -- MODEL_DIR prompts.json CASE_ID
fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let tpl = bespoke_sdk_tokenize::ChatTemplate::open(std::path::Path::new(&a[1]), None)?;
    let spec: serde_json::Value = serde_json::from_slice(&std::fs::read(&a[2])?)?;
    let c = spec["cases"].as_array().unwrap().iter().find(|c| c["id"] == a[3].as_str()).expect("case");
    let mut kw = serde_json::Map::new();
    kw.insert("enable_thinking".into(), c.get("enable_thinking").cloned().unwrap_or(false.into()));
    print!("{}", tpl.render(&c["messages"], c.get("tools"), true, &kw)?);
    Ok(())
}
