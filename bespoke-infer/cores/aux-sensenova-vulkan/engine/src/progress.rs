//! Per-token progress journal for long diagnoses (W6.4). Every line is flushed; `sync_data` runs every 16 lines
//! (and on open) so a reboot keeps the tail without adding ~58 ms of fsync to every token. The telemetry script
//! syncs the same filesystem every 5 s, bounding any remaining loss to a few tokens. `BEGIN` is written after the
//! command buffer is recorded but before submit: on a hang it names the last pipeline this token dispatched.
//! `DONE` is written after the fence completes and carries wall time and GPU-only ms. Disabled without `--progress`.

use anyhow::{Context, Result};
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

pub struct Progress {
    file: Option<File>,
    lines: usize,
}

impl Progress {
    pub fn open(path: Option<&Path>) -> Result<Progress> {
        let Some(path) = path else { return Ok(Progress { file: None, lines: 0 }) };
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .with_context(|| format!("progress: {}", path.display()))?;
        writeln!(file, "# ts_unix_ms event pos token wall_s ms dispatches last")?;
        file.flush()?;
        file.sync_data()?;
        Ok(Progress { file: Some(file), lines: 0 })
    }

    pub fn begin(&mut self, pos: usize, token: usize, wall_s: f64, dispatches: usize, last: Option<&str>) -> Result<()> {
        self.line("BEGIN", pos, token, wall_s, None, dispatches, last)
    }

    pub fn done(&mut self, pos: usize, token: usize, wall_s: f64, ms: f64, dispatches: usize, last: Option<&str>) -> Result<()> {
        self.line("DONE", pos, token, wall_s, Some(ms), dispatches, last)
    }

    fn line(&mut self, event: &str, pos: usize, token: usize, wall_s: f64, ms: Option<f64>, dispatches: usize, last: Option<&str>) -> Result<()> {
        let Some(file) = self.file.as_mut() else { return Ok(()) };
        let ts = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_millis();
        match ms {
            Some(ms) => writeln!(
                file,
                "{ts} {event} pos={pos} token={token} wall_s={wall_s:.3} ms={ms:.2} dispatches={dispatches} last={}",
                last.unwrap_or("none")
            )?,
            None => writeln!(
                file,
                "{ts} {event} pos={pos} token={token} wall_s={wall_s:.3} ms=NA dispatches={dispatches} last={}",
                last.unwrap_or("none")
            )?,
        }
        file.flush()?;
        self.lines += 1;
        if self.lines % 16 == 0 {
            file.sync_data()?;
        }
        Ok(())
    }
}
