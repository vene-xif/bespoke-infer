//! Core lifecycle (DESIGN 1b, 1b.1): one core active at a time. A request naming a core starts it (stopping the
//! active one first: SIGTERM, then SIGKILL after a timeout), waits for its `/health` to say ready, and holds a read
//! lock for the request's lifetime so a switch waits for in-flight requests. A crashed core is marked failed and its
//! requests fail; no auto-restart — the next request naming it starts it fresh.

use crate::config::CoreCfg;
use anyhow::{anyhow, bail, Result};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::process::{Child, Command};
use tokio::sync::{OwnedRwLockReadGuard, RwLock};

pub struct Running {
    pub name: String,
    pub port: u16,
    child: Mutex<Child>,
}

impl Running {
    /// Still running? (Reaps it if it exited.)
    pub fn alive(&self) -> bool {
        matches!(self.child.lock().unwrap().try_wait(), Ok(None))
    }
    pub fn url(&self, path: &str) -> String {
        format!("http://127.0.0.1:{}{path}", self.port)
    }
}

pub type Lease = OwnedRwLockReadGuard<Option<Running>>;

pub struct Cores {
    pub cfg: Vec<CoreCfg>,
    log_dir: PathBuf,
    active: Arc<RwLock<Option<Running>>>,
    pub http: reqwest::Client,
    /// Per-core state for the admin API: "stopped", "loading <stage> <progress>", "ready", "failed: <reason>".
    state: Mutex<BTreeMap<String, String>>,
    /// Each core's /capabilities, fetched when it became ready (context length for /v1/models, …).
    caps: Mutex<BTreeMap<String, Value>>,
}

impl Cores {
    pub fn new(cfg: Vec<CoreCfg>, log_dir: PathBuf) -> Cores {
        let state = cfg.iter().map(|c| (c.name.clone(), "stopped".to_owned())).collect();
        Cores { cfg, log_dir, active: Arc::new(RwLock::new(None)), http: reqwest::Client::new(), state: Mutex::new(state), caps: Mutex::new(BTreeMap::new()) }
    }

    fn set_state(&self, name: &str, s: impl Into<String>) {
        self.state.lock().unwrap().insert(name.to_owned(), s.into());
    }

    pub fn caps(&self, name: &str) -> Option<Value> {
        self.caps.lock().unwrap().get(name).cloned()
    }

    pub fn states(&self) -> Vec<Value> {
        let st = self.state.lock().unwrap();
        self.cfg.iter().map(|c| json!({"name": c.name, "port": c.port, "state": st.get(&c.name)})).collect()
    }

    /// The core a request's `model` names: exact name, or the only core when there's one.
    pub fn resolve(&self, model: Option<&str>) -> Result<String> {
        if let Some(m) = model {
            if let Some(c) = self.cfg.iter().find(|c| c.name == m) {
                return Ok(c.name.clone());
            }
        }
        if self.cfg.len() == 1 {
            return Ok(self.cfg[0].name.clone());
        }
        let names: Vec<_> = self.cfg.iter().map(|c| c.name.as_str()).collect();
        bail!("unknown model {:?}; configured: {}", model.unwrap_or(""), names.join(", "))
    }

    /// A lease on the named core, starting it if needed.
    pub async fn acquire(&self, name: &str) -> Result<Lease> {
        {
            let g = self.active.clone().read_owned().await;
            if g.as_ref().is_some_and(|r| r.name == name && r.alive()) {
                return Ok(g);
            }
        }
        let mut w = self.active.clone().write_owned().await;
        if w.as_ref().is_some_and(|r| r.name == name && r.alive()) {
            return Ok(w.downgrade());
        }
        if let Some(old) = w.take() {
            let alive = old.alive();
            let oname = old.name.clone();
            stop(old).await;
            if alive {
                self.set_state(&oname, "stopped");
            } else {
                self.set_state(&oname, "failed: process exited");
            }
        }
        match self.start(name).await {
            Ok(r) => {
                *w = Some(r);
                self.set_state(name, "ready");
                Ok(w.downgrade())
            }
            Err(e) => {
                self.set_state(name, format!("failed: {e:#}"));
                Err(e)
            }
        }
    }

    /// Stop the named core if it's the active one.
    pub async fn unload(&self, name: &str) -> bool {
        let mut w = self.active.clone().write_owned().await;
        if w.as_ref().is_some_and(|r| r.name == name) {
            stop(w.take().unwrap()).await;
            self.set_state(name, "stopped");
            return true;
        }
        false
    }

    /// Stop whatever core is active (shell shutdown).
    pub async fn stop_all(&self) {
        let mut w = self.active.clone().write_owned().await;
        if let Some(r) = w.take() {
            let name = r.name.clone();
            stop(r).await;
            self.set_state(&name, "stopped");
        }
    }

    /// The active core's name and port, if any (without waiting on a switch in progress).
    pub fn active_now(&self) -> Option<(String, u16)> {
        self.active.try_read().ok().and_then(|g| g.as_ref().map(|r| (r.name.clone(), r.port)))
    }

    async fn start(&self, name: &str) -> Result<Running> {
        let c = self.cfg.iter().find(|c| c.name == name).ok_or_else(|| anyhow!("no core {name}"))?.clone();
        let args: Vec<String> = c.command.iter().map(|a| a.replace("{port}", &c.port.to_string()).replace("{name}", &c.name)).collect();
        std::fs::create_dir_all(&self.log_dir)?;
        let log_path = self.log_dir.join(format!("core-{name}.log"));
        let log = std::fs::OpenOptions::new().create(true).append(true).open(&log_path)?;
        let mut cmd = Command::new(&args[0]);
        // If the shell dies without cleaning up (SIGKILL), the kernel sends the core SIGTERM: no orphaned engines.
        // SAFETY: prctl is async-signal-safe and touches only the child's own state.
        unsafe {
            cmd.pre_exec(|| {
                libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM);
                Ok(())
            });
        }
        let child = cmd
            .args(&args[1..])
            .current_dir(c.cwd.clone().unwrap_or_default())
            .envs(&c.env)
            .stdin(std::process::Stdio::null())
            .stdout(log.try_clone()?)
            .stderr(log)
            .kill_on_drop(true)
            .spawn()
            .map_err(|e| anyhow!("starting {}: {e}", args[0]))?;
        eprintln!("started core {name} (pid {:?}), log {}", child.id(), log_path.display());
        let run = Running { name: name.to_owned(), port: c.port, child: Mutex::new(child) };
        self.set_state(name, "loading");
        let t0 = Instant::now();
        loop {
            if !run.alive() {
                bail!("core process exited during load (see {})", log_path.display());
            }
            if t0.elapsed() > Duration::from_secs(c.load_timeout_s) {
                stop(run).await;
                bail!("not ready after {} s", c.load_timeout_s);
            }
            if let Ok(resp) = self.http.get(run.url("/health")).timeout(Duration::from_secs(2)).send().await {
                if let Ok(h) = resp.json::<Value>().await {
                    match h["status"].as_str() {
                        Some("ready") => {
                            if let Ok(r) = self.http.get(run.url("/capabilities")).timeout(Duration::from_secs(5)).send().await {
                                if let Ok(c) = r.json::<Value>().await {
                                    self.caps.lock().unwrap().insert(name.to_owned(), c);
                                }
                            }
                            return Ok(run);
                        }
                        Some("failed") => {
                            let reason = h["reason"].as_str().unwrap_or("").to_owned();
                            stop(run).await;
                            bail!("core failed to load: {reason}");
                        }
                        Some("loading") => self.set_state(name, format!("loading {} {:.2}", h["stage"].as_str().unwrap_or(""), h["progress"].as_f64().unwrap_or(0.0))),
                        _ => {}
                    }
                }
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    }
}

/// SIGTERM, wait up to 20 s, then SIGKILL.
async fn stop(r: Running) {
    let mut child = r.child.into_inner().unwrap();
    if let Some(pid) = child.id() {
        // SAFETY: plain kill(2) on our own child's pid.
        unsafe { libc::kill(pid as i32, libc::SIGTERM) };
        if tokio::time::timeout(Duration::from_secs(20), child.wait()).await.is_err() {
            let _ = child.kill().await;
        }
    }
    eprintln!("stopped core {}", r.name);
}
