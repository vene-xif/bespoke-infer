//! Reading reference / candidate logit sets in the published Flash-Next layout:
//! a directory with `manifest.json` and one row-major little-endian f32 `[positions, vocab]` file per case.

use anyhow::{bail, ensure, Context, Result};
use memmap2::Mmap;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};

#[derive(Debug, Deserialize)]
struct ManifestFile {
    cases: Vec<ManifestCase>,
}

#[derive(Debug, Deserialize)]
struct ManifestCase {
    id: String,
    logits_file: String,
    #[serde(default)]
    shape: Option<[usize; 2]>,
    #[serde(default)]
    rows: Option<usize>,
    #[serde(default)]
    vocab_size: Option<usize>,
    #[serde(default)]
    nonfinite_count: u64,
    positions: Vec<usize>,
    #[serde(default, alias = "token_ids_sha256")]
    input_token_ids_sha256: Option<String>,
}

/// One case's logits, memory-mapped.
pub struct RefCase {
    pub id: String,
    pub positions: Vec<usize>,
    pub vocab_size: usize,
    pub token_ids_sha256: Option<String>,
    map: Mmap,
}

impl RefCase {
    pub fn rows(&self) -> usize {
        self.positions.len()
    }

    /// Raw f32 logits of one row.
    pub fn row(&self, i: usize) -> &[f32] {
        let bytes = &self.map[i * self.vocab_size * 4..(i + 1) * self.vocab_size * 4];
        // The file is little-endian f32 and mmaps are page-aligned, so the cast is exact on x86-64.
        bytemuck_f32(bytes)
    }
}

fn bytemuck_f32(bytes: &[u8]) -> &[f32] {
    assert!(cfg!(target_endian = "little"));
    assert_eq!(bytes.as_ptr() as usize % 4, 0);
    // SAFETY: length is a multiple of 4, alignment checked, and any bit pattern is a valid f32.
    unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const f32, bytes.len() / 4) }
}

/// A reference or candidate set: `manifest.json` plus logit files.
pub struct LogitSet {
    pub root: PathBuf,
    pub cases: BTreeMap<String, RefCase>,
}

impl LogitSet {
    /// Open a set. With `only`, open just those cases (the rest of the manifest is ignored, so a partially
    /// downloaded set can be used).
    pub fn open(root: &Path, only: Option<&[String]>) -> Result<LogitSet> {
        let manifest_path = root.join("manifest.json");
        let text = std::fs::read_to_string(&manifest_path).with_context(|| format!("{}", manifest_path.display()))?;
        let manifest: ManifestFile = serde_json::from_str(&text).context("manifest.json")?;
        let mut cases = BTreeMap::new();
        for c in manifest.cases {
            if only.is_some_and(|o| !o.contains(&c.id)) {
                continue;
            }
            let [rows, vocab_size] = match (c.shape, c.rows, c.vocab_size) {
                (Some(s), _, _) => s,
                (None, Some(r), Some(v)) => [r, v],
                _ => bail!("case {}: no shape", c.id),
            };
            ensure!(c.nonfinite_count == 0, "case {}: {} non-finite logits", c.id, c.nonfinite_count);
            ensure!(rows == c.positions.len(), "case {}: {} rows but {} positions", c.id, rows, c.positions.len());
            let path = root.join(&c.logits_file);
            let file = File::open(&path).with_context(|| format!("{}", path.display()))?;
            let len = file.metadata()?.len() as usize;
            ensure!(len == rows * vocab_size * 4, "{}: size {} != {}x{}x4", path.display(), len, rows, vocab_size);
            // SAFETY: the files are read-only inputs and are not modified while mapped.
            let map = unsafe { Mmap::map(&file)? };
            let id = c.id.clone();
            let case = RefCase {
                id: c.id,
                positions: c.positions,
                vocab_size,
                token_ids_sha256: c.input_token_ids_sha256,
                map,
            };
            ensure!(cases.insert(id.clone(), case).is_none(), "duplicate case {id}");
        }
        Ok(LogitSet { root: root.to_owned(), cases })
    }
}

#[derive(Debug, Deserialize)]
struct InputsFile {
    cases: Vec<InputCase>,
}

#[derive(Debug, Deserialize)]
pub struct InputCase {
    pub id: String,
    pub token_ids: Vec<u32>,
    #[serde(default)]
    pub positions: Option<Vec<usize>>,
}

impl InputCase {
    pub fn positions(&self) -> Vec<usize> {
        let mut p = self.positions.clone().unwrap_or_else(|| (0..self.token_ids.len()).collect());
        p.sort_unstable();
        p
    }

    /// Accepts either hash convention used by the published manifests: sha256 of the compact JSON list, or of the
    /// little-endian i32 array.
    pub fn matches_hash(&self, hash: &str) -> bool {
        let h = hash.strip_prefix("sha256:").unwrap_or(hash);
        let json = serde_json::to_string(&self.token_ids).unwrap();
        let mut bin = Vec::with_capacity(self.token_ids.len() * 4);
        for &t in &self.token_ids {
            bin.extend_from_slice(&(t as i32).to_le_bytes());
        }
        h == hex(&Sha256::digest(json.as_bytes())) || h == hex(&Sha256::digest(&bin))
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// The token corpus behind a reference set (`all-cases.json`).
pub struct Inputs {
    pub cases: BTreeMap<String, InputCase>,
    pub sha256: String,
}

impl Inputs {
    pub fn open(path: &Path) -> Result<Inputs> {
        let bytes = std::fs::read(path).with_context(|| format!("{}", path.display()))?;
        let f: InputsFile = serde_json::from_slice(&bytes).context("inputs")?;
        let mut cases = BTreeMap::new();
        for c in f.cases {
            let id = c.id.clone();
            ensure!(cases.insert(id.clone(), c).is_none(), "duplicate input case {id}");
        }
        Ok(Inputs { cases, sha256: hex(&Sha256::digest(&bytes)) })
    }
}

#[derive(Debug, Deserialize)]
struct VocabFile {
    valid_token_ids: Vec<u32>,
}

/// The valid token ids (sorted, unique). Rows beyond the tokenizer's vocabulary are padding and excluded.
pub struct Vocab {
    pub ids: Vec<u32>,
    pub sha256: String,
}

impl Vocab {
    pub fn open(path: &Path) -> Result<Vocab> {
        let bytes = std::fs::read(path).with_context(|| format!("{}", path.display()))?;
        let f: VocabFile = serde_json::from_slice(&bytes).context("vocab")?;
        ensure!(f.valid_token_ids.len() > 1, "empty vocabulary");
        ensure!(f.valid_token_ids.windows(2).all(|w| w[0] < w[1]), "vocabulary ids must be sorted and unique");
        Ok(Vocab { ids: f.valid_token_ids, sha256: hex(&Sha256::digest(&bytes)) })
    }

    /// Column of a token id within the valid vocabulary.
    pub fn column(&self, token: u32) -> Option<usize> {
        self.ids.binary_search(&token).ok()
    }
}
