//! gguf_dump GGUF_DIR TENSOR ROWS OUT.f32 [EXPERT] — CPU-dequantize the first ROWS rows of a tensor (or of expert
//! EXPERT of a stacked expert tensor) to raw little-endian f32 (WORKPLAN G.2 cross-check against gguf-py).
use bespoke_sdk_weights::gguf::Gguf;
use bespoke_sdk_weights::gguf_dequant::dequant;
use std::path::PathBuf;

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    anyhow::ensure!(a.len() >= 5, "usage: gguf_dump GGUF_DIR TENSOR ROWS OUT.f32 [EXPERT]");
    let g = Gguf::open(&[PathBuf::from(&a[1])])?;
    let t = g.info(&a[2])?.clone();
    let rows: usize = a[3].parse()?;
    let bytes = match a.get(5) {
        Some(e) => g.expert_bytes(&a[2], e.parse()?)?,
        None => g.bytes(&a[2])?,
    };
    let rb = t.row_bytes();
    let take = &bytes[..rows * rb];
    let mut out = vec![0f32; rows * t.dims[0]];
    dequant(t.ty, take, &mut out)?;
    let raw: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(&a[4], raw)?;
    eprintln!("{} {:?} {:?}: {} rows × {} → {}", a[2], t.ty, t.dims, rows, t.dims[0], a[4]);
    Ok(())
}
