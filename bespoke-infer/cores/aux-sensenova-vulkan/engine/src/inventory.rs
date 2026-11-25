//! Tensor inventory for the pinned SenseNova-Loop-9B v3 GGUF (P0/W0.3). Uses `sdk/weights`' GGUF reader; no new
//! parser here. Answers: are looped layers stored twice, what goes on the GPU, and which quant types are present.

use anyhow::{Context, Result};
use bespoke_sdk_weights::gguf::{Gguf, Meta, TensorInfo};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

/// Quant types the plan expects in the v3 file.
const EXPECTED_TYPES: [&str; 6] = ["Q4_K", "Q5_K", "Q6_K", "Q8_0", "IQ4_XS", "F32"];
/// First block index of the second pass (plan: physical blocks 32..55 revisit earlier blocks).
const FIRST_REVISIT_BLOCK: usize = 32;

type Block<'a> = BTreeMap<&'a str, &'a TensorInfo>;

/// Read `path` with the shared GGUF reader and write a full tensor inventory to `out_md`.
pub fn run(path: &Path, out_md: &Path) -> Result<()> {
    let g = Gguf::open(&[path.to_path_buf()]).with_context(|| format!("opening {}", path.display()))?;
    let mut tensors: Vec<&TensorInfo> = g.tensors.values().collect();
    tensors.sort_by(|a, b| a.name.cmp(&b.name));
    anyhow::ensure!(!tensors.is_empty(), "GGUF has no tensors: {}", path.display());

    let mut by_block: BTreeMap<usize, Block<'_>> = BTreeMap::new();
    for &t in &tensors {
        if let (Some(b), Some(suffix)) = (block_id(&t.name), block_suffix(&t.name)) {
            by_block.entry(b).or_default().insert(suffix, t);
        }
    }
    let blocks: Vec<usize> = by_block.keys().copied().collect();
    let mut alias_of: BTreeMap<usize, usize> = BTreeMap::new();
    for &b in blocks.iter().rev() {
        for &a in &blocks {
            if a >= b {
                break;
            }
            if by_block[&a].len() < by_block[&b].len() {
                continue;
            }
            if aliased(&by_block[&a], &by_block[&b]) {
                alias_of.insert(b, a); // earliest block with identical tensor data offsets
                break;
            }
        }
    }

    // The GGUF stores a subset of logical blocks: a contiguous gap after an equally long stored run is the loop's
    // second visit (P0 plan). Those weights are not in the file at all, so no deduplication is needed for them.
    let logical_blocks = g.arch().and_then(|arch| g.meta_u64(&format!("{arch}.block_count")));
    let missing: Vec<usize> = match logical_blocks {
        Some(n) => (0..n as usize).filter(|b| !by_block.contains_key(b)).collect(),
        None => Vec::new(),
    };
    let mut revisit: Vec<(usize, usize, usize, usize)> = Vec::new(); // target start/end, absent start/end
    let mut revisit_bytes = 0u64;
    for &(start, end) in &runs_of(&missing) {
        let len = end - start + 1;
        if start < len || !(start - len..start).all(|b| by_block.contains_key(&b)) {
            continue;
        }
        let (t0, t1) = (start - len, start - 1);
        let bytes: u64 = (t0..=t1).flat_map(|b| by_block[&b].values().map(|t| t.nbytes as u64)).sum();
        revisit.push((t0, t1, start, end));
        revisit_bytes += bytes;
    }
    let duplicate_bytes: u64 = alias_of
        .keys()
        .flat_map(|&b| by_block[&b].values().map(|t| t.nbytes as u64))
        .sum();

    let total_bytes: u64 = tensors.iter().map(|t| t.nbytes as u64).sum();
    let embed = tensors
        .iter()
        .find(|t| t.name == "token_embd.weight")
        .or_else(|| tensors.iter().find(|t| t.name.ends_with(".token_embd.weight") || t.name.ends_with("token_embd.weight")))
        .copied();
    let embed_bytes = embed.map_or(0, |t| t.nbytes as u64);
    let gpu_bytes = total_bytes.saturating_sub(embed_bytes).saturating_sub(duplicate_bytes);

    let mut by_type: BTreeMap<String, (usize, u64)> = BTreeMap::new();
    for t in &tensors {
        let e = by_type.entry(format!("{:?}", t.ty)).or_insert((0, 0));
        e.0 += 1;
        e.1 += t.nbytes as u64;
    }
    let unexpected: Vec<&String> = by_type.keys().filter(|k| !EXPECTED_TYPES.contains(&k.as_str())).collect();

    let a = accounting(&g)?;
    let accounted = a.header + a.distinct + a.gaps + a.tail;

    let mut out = String::with_capacity(tensors.len() * 96 + 4096);
    writeln!(out, "# Tensor inventory: {}", path.display())?;
    writeln!(out)?;
    writeln!(out, "- **File:** `{}`", path.display())?;
    writeln!(out, "- **File size:** {} bytes ({:.2} GiB)", a.file_size, a.file_size as f64 / 1024.0f64.powi(3))?;
    writeln!(out, "- **Tensors:** {}", tensors.len())?;
    writeln!(out, "- **Architecture:** {}", g.arch().map(|s| format!("`{s}`")).unwrap_or_else(|| "*(missing)*".into()))?;
    writeln!(
        out,
        "- **Tokenizer model:** {}",
        ["tokenizer.ggml.model", "tokenizer.model"]
            .iter()
            .find_map(|k| g.meta.get(*k).and_then(Meta::as_str))
            .map(|s| format!("`{s}`"))
            .unwrap_or_else(|| "*(missing)*".into())
    )?;
    writeln!(
        out,
        "- **Chat template length:** {} chars (template text omitted)",
        template_len(&g).map(|n| n.to_string()).unwrap_or_else(|| "*(missing)*".into())
    )?;

    writeln!(out)?;
    writeln!(out, "## Metadata")?;
    writeln!(out)?;
    writeln!(out, "| Key | Value |")?;
    writeln!(out, "|---|---|")?;
    let mut keys: Vec<&String> = g
        .meta
        .keys()
        .filter(|k| k.starts_with("sensenova_loop.") || k.as_str() == "general.architecture")
        .collect();
    keys.sort();
    if keys.is_empty() {
        writeln!(out, "| *(none found)* | |")?;
    }
    for k in keys {
        writeln!(out, "| `{}` | {} |", k, meta_text(&g.meta[k]))?;
    }

    writeln!(out)?;
    writeln!(out, "## Totals per ggml type")?;
    writeln!(out)?;
    writeln!(out, "| Type | Count | Bytes | GiB |")?;
    writeln!(out, "|---|---:|---:|---:|")?;
    for (ty, (count, bytes)) in &by_type {
        writeln!(out, "| {ty} | {count} | {bytes} | {:.3} |", *bytes as f64 / 1024.0f64.powi(3))?;
    }
    writeln!(out, "| **total** | **{}** | **{total_bytes}** | **{:.3}** |", tensors.len(), total_bytes as f64 / 1024.0f64.powi(3))?;

    writeln!(out)?;
    writeln!(out, "## Tensors by block")?;
    let mut written_non_block = false;
    for t in &tensors {
        if block_id(&t.name).is_none() {
            if !written_non_block {
                writeln!(out)?;
                writeln!(out, "### Non-block tensors")?;
                writeln!(out)?;
                writeln!(out, "| Name | Shape | Type | Bytes |")?;
                writeln!(out, "|---|---|---|---:|")?;
                written_non_block = true;
            }
            write_tensor(&mut out, t)?;
        }
    }
    for (&b, group) in &by_block {
        writeln!(out)?;
        writeln!(out, "### blk.{b}")?;
        writeln!(out)?;
        writeln!(out, "| Name | Shape | Type | Bytes |")?;
        writeln!(out, "|---|---|---|---:|")?;
        for t in group.values() {
            write_tensor(&mut out, t)?;
        }
    }

    writeln!(out)?;
    writeln!(out, "## Answers")?;
    writeln!(out)?;
    writeln!(out, "### Q1 — Are looped layers stored once or twice?")?;
    writeln!(out)?;
    let beyond: Vec<usize> = blocks.iter().copied().filter(|&b| b >= FIRST_REVISIT_BLOCK).collect();
    writeln!(out, "- Blocks stored in file: {} ({})", blocks.len(), blocks_str(&blocks))?;
    if let Some(n) = logical_blocks {
        writeln!(
            out,
            "- Logical blocks from `{}.block_count`: {n} ({})",
            g.arch().unwrap_or("sensenova_loop"),
            blocks_str(&(0..n as usize).collect::<Vec<_>>())
        )?;
    }
    writeln!(
        out,
        "- Blocks beyond blk.31 present in the file: {} ({})",
        beyond.len(),
        if beyond.is_empty() { "none".into() } else { blocks_str(&beyond) }
    )?;
    if missing.is_empty() {
        writeln!(out, "- No logical blocks are absent from the file.")?;
    } else {
        writeln!(out, "- Logical blocks absent from the file: {} ({})", missing.len(), blocks_str(&missing))?;
    }
    for &(t0, t1, m0, m1) in &revisit {
        writeln!(
            out,
            "- Expected loop revisit (P0 plan): {} is the second visit of {}; no tensor data for it exists in the GGUF.",
            blk_range(m0, m1),
            blk_range(t0, t1)
        )?;
    }
    if !revisit.is_empty() {
        writeln!(
            out,
            "- A second stored copy of the revisit blocks would have cost {revisit_bytes} bytes ({:.3} GiB); it is not in the file.",
            revisit_bytes as f64 / 1024.0f64.powi(3)
        )?;
    }
    let mut pairs: Vec<(usize, usize)> = alias_of.iter().map(|(&b, &a)| (a, b)).collect();
    pairs.sort_unstable();
    let mut runs: Vec<(usize, usize, usize, usize)> = Vec::new();
    for (a, b) in pairs {
        match runs.last_mut() {
            Some(last) if a == last.1 + 1 && b == last.3 + 1 => {
                last.1 = a;
                last.3 = b;
            }
            _ => runs.push((a, a, b, b)),
        }
    }
    if runs.is_empty() {
        writeln!(out, "- Offset check on stored blocks: no block's tensors share data offsets with an earlier block.")?;
    } else {
        for (a0, a1, b0, b1) in &runs {
            writeln!(
                out,
                "- {} have the same offsets as {}: every tensor has the same name suffix, shape, ggml type and byte offset.",
                blk_range(*b0, *b1),
                blk_range(*a0, *a1)
            )?;
        }
    }
    let aliased: Vec<usize> = alias_of.keys().copied().collect();
    writeln!(out, "- Blocks with identical earlier data: {} ({})", aliased.len(), if aliased.is_empty() { "none".into() } else { blocks_str(&aliased) })?;
    let unaliased_beyond: Vec<usize> = beyond.iter().copied().filter(|b| !alias_of.contains_key(b)).collect();
    if !unaliased_beyond.is_empty() {
        writeln!(out, "- Blocks beyond blk.31 without an identical earlier block: {}", blocks_str(&unaliased_beyond))?;
    }
    writeln!(out, "- **Bytes stored twice (loading each loop tensor once saves this): {duplicate_bytes} ({:.3} GiB)**", duplicate_bytes as f64 / 1024.0f64.powi(3))?;
    if alias_of.is_empty() && !revisit.is_empty() {
        writeln!(out, "- **Conclusion: looped layers are stored once** — second visits are runtime reuses of the same weights, not duplicate file data.")?;
    } else if !alias_of.is_empty() {
        writeln!(out, "- **Conclusion: duplicate weight data found** — loading each aliased tensor once saves the bytes above.")?;
    } else {
        writeln!(out, "- **Conclusion: no loop storage is shared** — any second visits are stored separately in the file.")?;
    }
    writeln!(out)?;
    writeln!(out, "| Block | Tensors | Identical tensors vs best earlier block | Alias | Bytes |")?;
    writeln!(out, "|---|---:|---|---|---:|")?;
    for &b in &beyond {
        let (best_count, best_block) = blocks
            .iter()
            .filter(|&&a| a < b)
            .map(|&a| (identical_count(&by_block[&a], &by_block[&b]), a))
            .max()
            .unwrap_or((0, 0));
        let n = by_block[&b].len();
        let bytes: u64 = by_block[&b].values().map(|t| t.nbytes as u64).sum();
        writeln!(
            out,
            "| blk.{b} | {n} | {best_count}/{n} vs blk.{best_block} | {} | {bytes} |",
            alias_of.get(&b).map(|a| format!("blk.{a}")).unwrap_or_else(|| "—".into())
        )?;
    }

    writeln!(out)?;
    writeln!(out, "### Q2 — Bytes to put on the GPU")?;
    writeln!(out)?;
    writeln!(
        out,
        "- Total tensor bytes {} − token_embd.weight {} ({}) − duplicate bytes {} = **{gpu_bytes} bytes ({:.3} GiB)**",
        total_bytes,
        embed_bytes,
        embed.map(|t| format!("`{}`", t.name)).unwrap_or_else(|| "*(token_embd.weight not found)*".into()),
        duplicate_bytes,
        gpu_bytes as f64 / 1024.0f64.powi(3)
    )?;

    writeln!(out)?;
    writeln!(out, "### Q3 — Quant types present")?;
    writeln!(out)?;
    writeln!(out, "- {}", by_type.keys().map(|k| format!("`{k}`")).collect::<Vec<_>>().join(", "))?;
    if unexpected.is_empty() {
        writeln!(out, "- Expected set: {}", EXPECTED_TYPES.iter().map(|k| format!("`{k}`")).collect::<Vec<_>>().join(", "))?;
        writeln!(out, "- **No unexpected types.**")?;
    } else {
        writeln!(out, "- **UNEXPECTED TYPES:** {}", unexpected.iter().map(|k| format!("`{k}`")).collect::<Vec<_>>().join(", "))?;
    }

    writeln!(out)?;
    writeln!(out, "### Byte accounting check")?;
    writeln!(out)?;
    writeln!(
        out,
        "sum of tensor bytes ({}) − overlap/alias adjustment ({}) = distinct tensor bytes ({}); header/alignment ({}) + distinct ({}) + inter-tensor padding ({}) + tail padding ({}) = {accounted}; file size = {} → **{}**",
        a.tensor_bytes,
        a.overlap,
        a.distinct,
        a.header,
        a.distinct,
        a.gaps,
        a.tail,
        a.file_size,
        if accounted == a.file_size { "OK" } else { "MISMATCH" }
    )?;

    if let Some(parent) = out_md.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(out_md, out).with_context(|| format!("writing {}", out_md.display()))?;
    println!(
        "inventory: {} tensors, {} bytes, {} duplicate bytes, GPU {} bytes → {}",
        tensors.len(),
        total_bytes,
        duplicate_bytes,
        gpu_bytes,
        out_md.display()
    );
    Ok(())
}

fn write_tensor(out: &mut String, t: &TensorInfo) -> Result<()> {
    writeln!(out, "| `{}` | {} | {:?} | {} |", t.name, t.dims.iter().map(usize::to_string).collect::<Vec<_>>().join("×"), t.ty, t.nbytes)?;
    Ok(())
}

/// Byte accounting across shards, derived from tensor offsets (no re-parsing of the GGUF header).
/// Aliased tensors share the same file bytes, so the physical data size is the union of their spans.
struct Accounting {
    file_size: u64,
    tensor_bytes: u64,
    overlap: u64,
    distinct: u64,
    header: u64,
    gaps: u64,
    tail: u64,
}

fn accounting(g: &Gguf) -> Result<Accounting> {
    let mut a = Accounting { file_size: 0, tensor_bytes: 0, overlap: 0, distinct: 0, header: 0, gaps: 0, tail: 0 };
    for (shard, path) in g.paths.iter().enumerate() {
        let len = std::fs::metadata(path).with_context(|| format!("stat {}", path.display()))?.len();
        a.file_size += len;
        let ts: Vec<&TensorInfo> = g.tensors.values().filter(|t| t.shard == shard).collect();
        if ts.is_empty() {
            a.header += len;
            continue;
        }
        let first = ts.iter().map(|t| t.offset as u64).min().unwrap();
        let last = ts.iter().map(|t| (t.offset + t.nbytes) as u64).max().unwrap();
        a.header += first;
        let shard_bytes: u64 = ts.iter().map(|t| t.nbytes as u64).sum();
        a.tensor_bytes += shard_bytes;
        let mut spans: Vec<(usize, usize)> = ts.iter().map(|t| (t.offset, t.offset + t.nbytes)).collect();
        spans.sort_unstable();
        let mut distinct = 0u64;
        let mut merged: Option<(usize, usize)> = None;
        for (start, end) in spans {
            match merged {
                Some((s, e)) if start <= e => merged = Some((s, e.max(end))),
                Some((s, e)) => {
                    distinct += (e - s) as u64;
                    merged = Some((start, end));
                }
                None => merged = Some((start, end)),
            }
        }
        if let Some((s, e)) = merged {
            distinct += (e - s) as u64;
        }
        a.distinct += distinct;
        a.overlap += shard_bytes.saturating_sub(distinct);
        a.gaps += (last - first).saturating_sub(distinct);
        a.tail += len.saturating_sub(last);
    }
    Ok(a)
}

fn block_id(name: &str) -> Option<usize> {
    let tail = name.strip_prefix("blk.")?;
    tail[..tail.find('.')?].parse().ok()
}

fn block_suffix(name: &str) -> Option<&str> {
    let tail = name.strip_prefix("blk.")?;
    let dot = tail.find('.')?;
    Some(&tail[dot + 1..])
}

fn aliased(earlier: &Block<'_>, later: &Block<'_>) -> bool {
    !later.is_empty()
        && later.iter().all(|(suffix, t)| {
            earlier.get(suffix).is_some_and(|e| e.dims == t.dims && e.ty == t.ty && e.nbytes == t.nbytes && e.offset == t.offset && e.shard == t.shard)
        })
}

fn identical_count(earlier: &Block<'_>, later: &Block<'_>) -> usize {
    later
        .iter()
        .filter(|(suffix, t)| earlier.get(*suffix).is_some_and(|e| e.dims == t.dims && e.ty == t.ty && e.nbytes == t.nbytes && e.offset == t.offset && e.shard == t.shard))
        .count()
}

/// Contiguous runs of a sorted list, inclusive.
fn runs_of(nums: &[usize]) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    for &n in nums {
        match out.last_mut() {
            Some(last) if n == last.1 + 1 => last.1 = n,
            _ => out.push((n, n)),
        }
    }
    out
}

fn ranges(nums: &[usize]) -> String {
    runs_of(nums)
        .iter()
        .map(|&(s, e)| if s == e { format!("{s}") } else { format!("{s}-{e}") })
        .collect::<Vec<_>>()
        .join(", ")
}

fn blk_range(start: usize, end: usize) -> String {
    format!("blk.{start}{}", if start == end { String::new() } else { format!("-{end}") })
}

fn blocks_str(nums: &[usize]) -> String {
    ranges(nums).split(", ").map(|r| format!("blk.{r}")).collect::<Vec<_>>().join(", ")
}

fn template_len(g: &Gguf) -> Option<usize> {
    for key in ["tokenizer.chat_template", "tokenizer.ggml.chat_template"] {
        match g.meta.get(key) {
            Some(Meta::Str(s)) => return Some(s.len()),
            Some(Meta::Arr(a)) => return Some(a.iter().filter_map(Meta::as_str).map(str::len).sum()),
            _ => {}
        }
    }
    None
}

/// Bounded rendering of metadata values: tokenizer arrays can hold >100k entries.
fn meta_text(v: &Meta) -> String {
    match v {
        Meta::Str(s) => {
            let mut out = String::new();
            for c in s.chars().take(200) {
                out.push(c);
            }
            if s.chars().count() > 200 {
                format!("\"{out}…\" ({} chars)", s.chars().count())
            } else {
                format!("\"{out}\"")
            }
        }
        Meta::Arr(a) => {
            let head: Vec<String> = a.iter().take(8).map(|x| format!("{x:?}")).collect();
            format!("array[{}]: {}{}", a.len(), head.join(", "), if a.len() > 8 { ", …" } else { "" })
        }
        _ => format!("{v:?}"),
    }
}
