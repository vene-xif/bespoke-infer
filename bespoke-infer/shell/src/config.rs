//! Shell configuration: one TOML file (DESIGN 1b.2) with shell settings and a list of cores.

use anyhow::{bail, Context, Result};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Deserialize, Debug)]
pub struct Config {
    pub shell: ShellCfg,
    #[serde(rename = "core", default)]
    pub cores: Vec<CoreCfg>,
}

#[derive(Deserialize, Debug)]
pub struct ShellCfg {
    #[serde(default = "default_host")]
    pub host: String,
    #[serde(default = "default_port")]
    pub port: u16,
    /// Bearer keys accepted on /v1 and /admin; empty = open (fine on the home LAN).
    #[serde(default)]
    pub api_keys: Vec<String>,
    /// Request log (`requests.jsonl`) and per-core output logs (`core-<name>.log`).
    pub log_dir: PathBuf,
    /// Reasoning effort when the client doesn't say (owner: medium).
    #[serde(default = "default_effort")]
    pub default_effort: String,
}

/// One core. v0 launches it from a command line (bundles with manifests come later). `{port}` and `{name}` in the
/// command are replaced; the core must serve the contract on 127.0.0.1:{port}.
#[derive(Deserialize, Debug, Clone)]
pub struct CoreCfg {
    /// Name clients ask for (`model`).
    pub name: String,
    pub command: Vec<String>,
    /// Working directory for the command (default: the config file's directory).
    pub cwd: Option<PathBuf>,
    pub port: u16,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    /// Seconds to wait for /health to say ready.
    #[serde(default = "default_load_timeout")]
    pub load_timeout_s: u64,
}

fn default_host() -> String {
    "0.0.0.0".into()
}
fn default_port() -> u16 {
    8080
}
fn default_effort() -> String {
    "medium".into()
}
fn default_load_timeout() -> u64 {
    900
}

impl Config {
    pub fn load(path: &Path) -> Result<Config> {
        let text = std::fs::read_to_string(path).with_context(|| format!("{}", path.display()))?;
        let mut c: Config = toml::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
        if c.cores.is_empty() {
            bail!("no [[core]] entries in {}", path.display());
        }
        let abs = std::fs::canonicalize(path)?;
        let base = abs.parent().unwrap_or(Path::new("/"));
        for core in &mut c.cores {
            if core.command.is_empty() {
                bail!("core {}: empty command", core.name);
            }
            core.cwd = Some(base.join(core.cwd.clone().unwrap_or_default()));
            // A relative program path with a '/' is relative to the config file (not to the child's cwd).
            if core.command[0].contains('/') && Path::new(&core.command[0]).is_relative() {
                core.command[0] = base.join(&core.command[0]).to_string_lossy().into_owned();
            }
        }
        let mut names: Vec<_> = c.cores.iter().map(|c| &c.name).collect();
        names.sort();
        if names.windows(2).any(|w| w[0] == w[1]) {
            bail!("duplicate core names");
        }
        if !matches!(c.shell.default_effort.as_str(), "none" | "low" | "medium" | "high") {
            bail!("shell.default_effort must be none, low, medium or high");
        }
        Ok(c)
    }
}
