//! HF checkpoint reading for cores: `config.json` (with a `text_config` section when present) and memory-mapped
//! safetensors shards, converted to the host types cores upload (f16 weights, f32 small vectors).

pub mod gguf;
pub mod gguf_dequant;
pub mod gguf_tables;

use anyhow::{anyhow, bail, Context, Result};
use half::{bf16, f16};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use serde_json::Value;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

pub struct Checkpoint {
    pub dir: PathBuf,
    /// The full `config.json`.
    pub config: Value,
    maps: Vec<Mmap>,
    /// tensor name -> shard index
    index: HashMap<String, usize>,
}

impl Checkpoint {
    pub fn open(dir: &Path) -> Result<Checkpoint> {
        let config: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json")).context("config.json")?)?;
        let mut shards: Vec<PathBuf> = std::fs::read_dir(dir)?
            .map(|e| e.map(|e| e.path()))
            .collect::<std::io::Result<_>>()?;
        shards.retain(|p| p.extension().is_some_and(|x| x == "safetensors"));
        shards.sort();
        if shards.is_empty() {
            bail!("no .safetensors in {}", dir.display());
        }
        let mut maps = vec![];
        let mut index = HashMap::new();
        for (i, p) in shards.iter().enumerate() {
            let f = File::open(p).with_context(|| format!("{}", p.display()))?;
            // SAFETY: checkpoint files are read-only inputs, not modified while mapped.
            let m = unsafe { Mmap::map(&f)? };
            for name in SafeTensors::deserialize(&m)?.names() {
                index.insert(name.to_string(), i);
            }
            maps.push(m);
        }
        Ok(Checkpoint { dir: dir.to_owned(), config, maps, index })
    }

    /// The text-model config (`text_config` if present, else the root).
    pub fn text_config(&self) -> &Value {
        self.config.get("text_config").unwrap_or(&self.config)
    }

    /// Integer field of the text config.
    pub fn cfg_usize(&self, key: &str) -> Result<usize> {
        self.text_config().get(key).and_then(Value::as_u64).map(|v| v as usize).ok_or_else(|| anyhow!("config: no integer {key}"))
    }

    pub fn cfg_f64(&self, key: &str) -> Result<f64> {
        self.text_config().get(key).and_then(Value::as_f64).ok_or_else(|| anyhow!("config: no number {key}"))
    }

    pub fn has(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    /// Shape and values of a tensor, converted to f32.
    pub fn f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let i = *self.index.get(name).ok_or_else(|| anyhow!("no tensor {name}"))?;
        let st = SafeTensors::deserialize(&self.maps[i])?;
        let t = st.tensor(name)?;
        let b = t.data();
        let v: Vec<f32> = match t.dtype() {
            Dtype::F32 => b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            Dtype::BF16 => b.chunks_exact(2).map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
            Dtype::F16 => b.chunks_exact(2).map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
            d => bail!("{name}: unsupported dtype {d:?}"),
        };
        Ok((t.shape().to_vec(), v))
    }

    /// Values converted to f16 (bf16 -> f16 overflows to inf beyond 65504; checked).
    pub fn f16(&self, name: &str) -> Result<(Vec<usize>, Vec<f16>)> {
        let (shape, v) = self.f32(name)?;
        let out: Vec<f16> = v.iter().map(|&x| f16::from_f32(x)).collect();
        if let Some(i) = out.iter().position(|x| !x.is_finite()) {
            bail!("{name}: value {} at {i} does not fit f16", v[i]);
        }
        Ok((shape, out))
    }
}
