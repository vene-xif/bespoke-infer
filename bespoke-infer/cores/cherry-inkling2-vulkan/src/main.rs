//! cherry-inkling2-vulkan: forward (oracle logits), bench, serve.

mod serve;

use anyhow::{Context, Result};
use bespoke_cherry_inkling2::engine::{Batch, Engine, NMAX, NOUT, TOPK};
use clap::{Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser)]
struct Cli {
    #[arg(long, default_value = "/mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf")]
    model: PathBuf,
    /// PCI address of the GPU
    #[arg(long, default_value = "03:00.0")]
    device: String,
    /// KV pool pages (default: all free VRAM beyond the desktop reserve)
    #[arg(long)]
    pool_pages: Option<usize>,
    /// QSA indexer weights file (plan L-017): opt-in trained sparse attention; sets CHERRY_QSA
    #[arg(long)]
    qsa: Option<PathBuf>,
    /// L-017b: boot with the KV pool in pinned host RAM instead of VRAM (needs --qsa): the page
    /// count is unchanged, the VRAM it would occupy stays free, only QSA-masked passes may run
    #[arg(long)]
    ram_kv: bool,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Timing only: decode steps of `seqs` sequences at a fake depth (KV pages allocated, contents irrelevant).
    BenchDepth {
        #[arg(long, default_value = "0,8192,32768,131072")]
        depths: String,
        #[arg(long, default_value_t = 1)]
        seqs: usize,
        #[arg(long, default_value_t = 16)]
        steps: usize,
    },
    /// State-move check (G4): park / unpark into another slot and checkpoint rollback must not change any logit.
    StateCheck {
        tokens: PathBuf,
        #[arg(long, default_value_t = 300)]
        prompt: usize,
        #[arg(long, default_value_t = 24)]
        steps: usize,
    },
    /// L-011 swap / park latency bench: two-depth resident slot detach + reattach (with and without an
    /// end-of-turn checkpoint: zero-copy detach), full park + unpark, all as one batched DMA submission each.
    BenchSwap {
        /// comma list of context sizes in tokens
        #[arg(long, default_value = "16384,65536,131072")]
        ctx: String,
    },
    /// L-011 residency stress (G4 extension): at each context size, detach / reattach (plain and zero-copy via
    /// checkpoint), full park / unpark, park from detached, unpark -> park -> unpark, a second park (dedup: zero
    /// DMA) and shared-prefix park / unpark (resident pages pinned, never copied); every move's decode logits
    /// must stay bit-identical to the solo stream.
    ParkCheck {
        tokens: PathBuf,
        /// comma list of context sizes in tokens
        #[arg(long, default_value = "2048,16384")]
        ctx: String,
        /// decode steps compared after every move
        #[arg(long, default_value_t = 16)]
        steps: usize,
    },
    /// Multi-sequence check (G3): sequences from token files run solo, together in one microbatch, and pipelined in
    /// two; logits must match the solo runs.
    MultiCheck {
        files: Vec<PathBuf>,
        #[arg(long, default_value_t = 96)]
        len: usize,
        #[arg(long, default_value_t = 32)]
        chunk: usize,
    },
    /// Mixed load (server-like): sequence 0 decodes one token per step while sequence 1 prefills `chunk`-row chunks of
    /// a long prompt, the two in separate pipelined microbatches; repeated `reps` times (hang / race hunting).
    MixedCheck {
        decode: PathBuf,
        prompt: PathBuf,
        #[arg(long, default_value_t = 256)]
        chunk: usize,
        #[arg(long, default_value_t = 3)]
        reps: usize,
    },
    /// Batched decode check: two sequences decode together in one microbatch (one row each) for `steps` steps,
    /// repeated `reps` times; per-step logits compared with rep 0 (nondeterminism hunting).
    DecodeCheck {
        a: PathBuf,
        b: PathBuf,
        #[arg(long, default_value_t = 48)]
        steps: usize,
        #[arg(long, default_value_t = 3)]
        reps: usize,
    },
    /// mmv7 determinism stress on one device (identical dispatches compared bitwise).
    Mmv7Stress {
        #[arg(long, default_value = "03:00.0")]
        device: String,
        #[arg(long, default_value_t = 200)]
        reps: usize,
    },
    /// L-010 vision tower debug: encode each image file and dump the [n_img][2304] embeddings (raw f32).
    Vision {
        images: Vec<PathBuf>,
        #[arg(long, default_value = "/mnt/dura/models/inkling2/mmproj-Inkling-2-Mini-Q8_0.gguf")]
        mmproj: PathBuf,
        /// write <image>.emb.f32 next to the output dir (default: /tmp)
        #[arg(long, default_value = "/tmp")]
        out: PathBuf,
    },
    /// OpenAI-compatible server (sdk/serve) with the multi-sequence worker.
    Serve {
        #[arg(long, default_value = "0.0.0.0:8080")]
        addr: String,
        #[arg(long, default_value = "inkling-2-mini")]
        name: String,
        /// HF directory with tokenizer.json, config.json and the chat template
        #[arg(long, default_value = "/mnt/dura/models/inkling2/hf")]
        hf: PathBuf,
        /// concurrent sequences (resident slots)
        #[arg(long, default_value_t = 2)]
        slots: usize,
        /// budget source for the **pageable** checkpoint / detached / parked state RAM (hybrid-cache
        /// overhaul: budget = `CHERRY_STATE_RAM_MIB` MiB or max(4 GiB, state_slots x 200 MiB); chunks are
        /// allocated lazily, idle costs 0 MiB)
        #[arg(long, default_value_t = 32)]
        state_slots: usize,
        /// parked KV pages in host memory (L-011 C1: 4096 pages = 1,048,576 tokens, allocated on demand)
        #[arg(long, default_value_t = 4096)]
        host_pages: usize,
        #[arg(long, default_value_t = 32768)]
        max_tokens: usize,
        #[arg(long, default_value_t = 262144)]
        ctx: usize,
        /// KV format: the L-008 recipes near-lossless balanced compact (default), k8v6-style shorthands,
        /// the L-007 names (q5_0 q4_0 q4_1 iq4_nl kvarn2..8), per-slot
        /// "full=k4_0:q8_0,...;swa=q8_0:q8_0;tail=256", or "@file" (engine LOG L-007, L-008)
        #[arg(long, default_value = "balanced")]
        kv: String,
        /// bf16 recent-token tail capacity in positions (KVarN slots; 0 = automatic, 1040 when any KVarN)
        #[arg(long, default_value_t = 0)]
        kv_tail: usize,
        /// DSpark drafter GGUF (L-006); --no-draft or CHERRY_NO_SPEC=1 runs without speculation
        #[arg(long, default_value = "/mnt/dura/models/inkling2/dspark-Inkling-2-Mini-Q8_0.gguf")]
        draft: PathBuf,
        /// Q4_K/Q5_K/Q6_K hot-vocabulary shortlist head for a DFly2-KV drafter (Phase 2B). Also read from
        /// CHERRY_DRAFT_LM_HEAD when absent.
        #[arg(long)]
        draft_lm_head: Option<PathBuf>,
        #[arg(long)]
        no_draft: bool,
        /// draft width for speculative rounds (L-006 engine bench: width 3 dominates 7 on short and long context)
        #[arg(long, default_value_t = 3)]
        draft_max: usize,
        /// vision tower mmproj GGUF (L-010); default: mmproj-Inkling-2-Mini-Q8_0.gguf next to --model,
        /// --no-mmproj serves text-only
        #[arg(long)]
        mmproj: Option<PathBuf>,
        #[arg(long)]
        no_mmproj: bool,
    },
    /// Mat-vec bandwidth benchmark on one device.
    BenchMmv {
        #[arg(long, default_value = "03:00.0")]
        device: String,
    },
    /// Grid-barrier test for persistent kernels: `nwg` workgroups, `phases` dependent phases.
    GridTest {
        #[arg(long, default_value = "03:00.0")]
        device: String,
        #[arg(long, default_value_t = 36)]
        nwg: u32,
        #[arg(long, default_value_t = 1000)]
        phases: u32,
        #[arg(long, default_value_t = 1048576)]
        n: usize,
    },
    /// Streaming read bandwidth of one device.
    MemBw {
        #[arg(long, default_value = "03:00.0")]
        device: String,
    },
    /// Kernel self-tests against CPU references on one device.
    Selftest {
        #[arg(long, default_value = "03:00.0")]
        device: String,
        #[arg(long, default_value = "")]
        filter: String,
        /// mmproj for the vision cases (default: mmproj-Inkling-2-Mini-Q8_0.gguf next to --model)
        #[arg(long)]
        mmproj: Option<PathBuf>,
    },
    /// Speculative-decoding losslessness check (L-006): run a prompt greedily per draft width; every committed
    /// position (token + the deciding row's top-32 candidates) must match the W=0 stream bit-exactly.
    SpecCheck {
        tokens: PathBuf,
        #[arg(long, default_value_t = 300)]
        prompt: usize,
        #[arg(long, default_value_t = 64)]
        steps: usize,
        #[arg(long, default_value = "0,1,2,3,4,7")]
        widths: String,
        #[arg(long, default_value = "/mnt/dura/models/inkling2/dspark-Inkling-2-Mini-Q8_0.gguf")]
        draft: PathBuf,
        /// Q4_K/Q5_K/Q6_K hot-vocabulary shortlist head for a DFly2-KV drafter (Phase 2B, default on for the
        /// surgical bundle when CHERRY_DRAFT_LM_HEAD is set)
        #[arg(long)]
        draft_lm_head: Option<PathBuf>,
    },
    /// L-014: multi-turn / prefix-cache speculation gate: drive `serve`'s worker with a scripted conversation
    /// set (continuation, interleaved two conversations with drafter snapshot/restore, fork-after-rollback)
    /// twice - plain decode baseline, then speculation - asserting every turn's greedy stream is bit-identical,
    /// reused > 0 on every follow-up turn, and draft_n > 0 with > 50 % acceptance on each speculated turn.
    SpecMt {
        tokens: PathBuf,
        #[arg(long, default_value_t = 48)]
        steps: usize,
        #[arg(long, default_value = "/mnt/dura/models/inkling2/dspark-Inkling-2-Mini-Q8_0.gguf")]
        draft: PathBuf,
        #[arg(long, default_value_t = 3)]
        width: usize,
    },
    /// Logits for every position of a token file (u32 LE), written as f32 [positions, vocab_used].
    Forward {
        tokens: PathBuf,
        out: PathBuf,
        #[arg(long, default_value_t = 64)]
        chunk: usize,
        /// only the last position's logits (prefill speed runs)
        #[arg(long)]
        last_only: bool,
        /// all chunks in one pipelined run_many call (consecutive chunks on alternating microbatch slots)
        #[arg(long)]
        pipe: bool,
        /// keep only every Nth position's logits (disk-safe KL runs on deep contexts)
        #[arg(long, default_value_t = 1)]
        stride: usize,
    },
    /// Inkling 2 Mini prefill taps for DFlash-2 `fc.weight`: write a DF2T file with u32 token ids
    /// and [n_tokens, 9216] f32 rows (physical slots 5 / 29 / 47 + final norm), for imatrix calibration.
    DumpTaps {
        /// whitespace-separated u32 token ids (raw u32-LE .tokens files also accepted)
        tokens: PathBuf,
        /// output DF2T file
        out: PathBuf,
        /// keep only the first N tokens (0 = all)
        #[arg(long, default_value_t = 0)]
        max_tokens: usize,
        /// tokens per independent segment (KV / conv state resets; passes are capped at 2048 rows)
        #[arg(long, default_value_t = 2048)]
        chunk: usize,
    },
    /// L-009 sparse-attention probe: one deep sequence, `steps` teacher-forced decode steps replayed for each
    /// mode. The dense pass fixes the token stream (and optionally dumps the exact per-block log-mass with
    /// CHERRY_SPARSE_MASS=1); sparse / oracle replay the same tokens. Writes <out>.<mode>.logits.f32
    /// ([steps, vocab_used] f32 LE), <out>.<mode>.steps.txt, and <out>.mass.f32 (+ .steps.txt) for the dense pass.
    SparseProbe {
        tokens: PathBuf,
        /// prompt length (0 = the whole file minus `steps`)
        #[arg(long, default_value_t = 0)]
        prompt: usize,
        #[arg(long, default_value_t = 16)]
        steps: usize,
        /// prefill chunk (rows per forward)
        #[arg(long, default_value_t = 512)]
        chunk: usize,
        /// comma list of modes: dense / sparse / oracle / qsa (dense always runs first)
        #[arg(long, default_value = "dense,sparse")]
        modes: String,
        /// decode steps excluded from the ms/step average (replay-record + clock-ramp warm-up)
        #[arg(long, default_value_t = 0)]
        warm: usize,
        /// L-017 Phase B: after the qsa arm's prefill, move the KV pool to pinned host RAM and
        /// decode from there (masked reads over PCIe only)
        #[arg(long)]
        ram_evict: bool,
        /// output file prefix
        out: String,
    },
    /// L-017 Phase B: synthetic host-RAM KV decode bench (zero-filled pages past the VRAM pool;
    /// timing only, needs --qsa): the depth a 16 GiB card can no longer keep resident in VRAM
    BenchRam {
        /// context depth in tokens
        depth: usize,
        /// decode steps to time
        #[arg(long, default_value_t = 24)]
        steps: usize,
        /// steps excluded from the average (replay-record + clock ramp)
        #[arg(long, default_value_t = 4)]
        warm: usize,
        /// rows in the decode microbatch (distinct sequences; 1/4/8 gate)
        #[arg(long, default_value_t = 1)]
        rows: usize,
        /// optional raw f32 logits dump for paired bit-identity comparison
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

/// --draft-lm-head wins; CHERRY_DRAFT_LM_HEAD is the scriptable fallback (empty = unset).
fn draft_lm_head_arg(flag: Option<PathBuf>) -> Option<PathBuf> {
    flag.or_else(|| {
        std::env::var_os("CHERRY_DRAFT_LM_HEAD")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    })
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    if let Some(p) = &cli.qsa {
        std::env::set_var("CHERRY_QSA", p);
    }
    if cli.ram_kv {
        std::env::set_var("CHERRY_RAM_KV", "1");
    }
    match cli.cmd {
        Cmd::BenchDepth { depths, seqs, steps } => {
            let mut e = Engine::new(&cli.model, &cli.device, seqs.max(2), cli.pool_pages)?;
            for d in depths.split(',').map(|x| x.trim().parse::<usize>().unwrap()) {
                let pages_per = (d + steps + 1).div_ceil(256);
                anyhow::ensure!(pages_per * seqs <= e.npages(), "depth {d} x {seqs} needs {} pages, pool has {}", pages_per * seqs, e.npages());
                for s in 0..seqs {
                    e.set_pages(s, &((s * pages_per) as u32..((s + 1) * pages_per) as u32).collect::<Vec<_>>());
                    e.reset_res(s)?;
                }
                // KVarN recipes (L-020a): this bench feeds no prefill, so nothing would ever seal and the
                // first decode step's seal_after would bail on the tail-ring window. Pre-seal the frontier
                // (BAR write, the same block seal_after updates): the decode then reads pool tiles below
                // `sealed` and (zero) tail rows above it - the read-path shape of a real deep sequence.
                if e.card.kvf.kvarn() {
                    // L-020a3: pre-seal at the CHERRY_KV_SEAL_LAG-delayed frontier so the bench reads the
                    // same pool/tail split a lagged real decode would (lag 0: unchanged behavior)
                    let hi = ((d - e.card.kvf.seal_lag.min(d)) / 128 * 128) as u32;
                    for s in 0..seqs {
                        e.card.sealed.write(s * 8, &[hi; 8]);
                    }
                }
                let mut times = vec![];
                for st in 0..steps {
                    let rows: Vec<(usize, u32, u32)> = (0..seqs).map(|s| (s, (d + st) as u32, 1000 + st as u32)).collect();
                    let t = std::time::Instant::now();
                    // L-005: the candidate path (on-device top-32) is what serve decodes with; CHERRY_NO_TOPK=1
                    // or emu runs fall back to the full-logits run
                    if seqs >= 2 {
                        let half = seqs.div_ceil(2);
                        let b0 = Batch { rows: rows[..half].to_vec(), outs: (0..half).collect(), img_rows: vec![] };
                        let b1 = Batch { rows: rows[half..].to_vec(), outs: (0..seqs - half).collect(), img_rows: vec![] };
                        if e.topk {
                            e.run_many_cands(&[b0, b1])?;
                        } else {
                            e.run_many(&[b0, b1])?;
                        }
                    } else if e.topk {
                        e.run_cands(&Batch { rows, outs: vec![0], img_rows: vec![] })?;
                    } else {
                        e.run(&Batch { rows, outs: vec![0], img_rows: vec![] })?;
                    }
                    times.push(t.elapsed().as_secs_f64() * 1e3);
                }
                times.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let med = times[times.len() / 2];
                eprintln!("depth {d:7}: {seqs} seq: {med:.1} ms per step (median of {steps}), {:.1} tok/s aggregate", seqs as f64 * 1e3 / med);
                if e.prof {
                    let mut v: Vec<_> = e.profile.iter().map(|(k, v)| (*k, *v)).collect();
                    v.sort_by(|a, b| b.1 .0.partial_cmp(&a.1 .0).unwrap());
                    for (k, (ns, c)) in &v {
                        eprintln!("   {k:16} {:8.2} ms/step {c:6}", ns / 1e6 / steps as f64);
                    }
                    let (sum, n): (f64, u64) = v.iter().fold((0.0, 0), |a, (_, (ns, c))| (a.0 + ns, a.1 + *c as u64));
                    eprintln!("   {:16} {:8.2} ms/step {:6} (kernel time, both cards)", "sum", sum / 1e6 / steps as f64, n / steps as u64);
                    e.profile.clear();
                }
            }
        }
        Cmd::StateCheck { tokens, prompt, steps } => {
            use bespoke_cherry_inkling2::kv::Kv;
            use std::cell::RefCell;
            use std::rc::Rc;
            let raw = std::fs::read(&tokens)?;
            let toks: Vec<u32> = raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            anyhow::ensure!(toks.len() >= prompt + steps);
            let e = Rc::new(RefCell::new(Engine::new(&cli.model, &cli.device, 2, cli.pool_pages)?));
            // feed toks[from..to] to sequence s in chunks, returning the logits of every row
            fn feed(e: &Rc<RefCell<Engine>>, kv: &mut Kv, s: usize, toks: &[u32], from: usize, to: usize, chunk: usize) -> anyhow::Result<Vec<Vec<f32>>> {
                let mut out = vec![];
                let mut p = from;
                while p < to {
                    let n = chunk.min(to - p);
                    kv.reserve(&e.borrow(), s, p + n)?;
                    let r = kv.seq(s).res.unwrap();
                    let b = Batch { rows: (0..n).map(|i| (r, (p + i) as u32, toks[p + i])).collect(), outs: (0..n).collect(), img_rows: vec![] };
                    out.extend(e.borrow_mut().run(&b)?);
                    kv.seq_mut(s).tokens.extend_from_slice(&toks[p..p + n]);
                    p += n;
                }
                Ok(out)
            }
            let same = |a: &[Vec<f32>], b: &[Vec<f32>]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.iter().zip(y).all(|(p, q)| p.is_finite() && p.to_bits() == q.to_bits()));
            // reference (chunked like the rollback run: 0..ck, ck..prompt)
            let ck = prompt * 2 / 3;
            let mut kv = Kv::new(e.clone(), 2, 16, 64)?;
            let s = kv.new_seq();
            kv.attach(&e.borrow(), s, 0)?;
            e.borrow_mut().reset_res(0)?;
            feed(&e, &mut kv, s, &toks, 0, ck, 64)?;
            feed(&e, &mut kv, s, &toks, ck, prompt, 64)?;
            let base = feed(&e, &mut kv, s, &toks, prompt, prompt + steps, 1)?;
            kv.drop_seq(s);
            // park / unpark into the other slot
            let s = kv.new_seq();
            kv.attach(&e.borrow(), s, 0)?;
            e.borrow_mut().reset_res(0)?;
            feed(&e, &mut kv, s, &toks, 0, ck, 64)?;
            feed(&e, &mut kv, s, &toks, ck, prompt, 64)?;
            anyhow::ensure!(kv.park(&e.borrow(), s)?, "park failed");
            kv.unpark(&e.borrow(), s, 1)?;
            let parked = feed(&e, &mut kv, s, &toks, prompt, prompt + steps, 1)?;
            eprintln!("park / unpark (slot 0 -> 1): bit-identical {}", same(&base, &parked));
            kv.drop_seq(s);
            // checkpoint, run on, roll back, re-feed
            let s = kv.new_seq();
            kv.attach(&e.borrow(), s, 0)?;
            e.borrow_mut().reset_res(0)?;
            feed(&e, &mut kv, s, &toks, 0, ck, 64)?;
            kv.checkpoint(&e.borrow(), s)?;
            feed(&e, &mut kv, s, &toks, ck, prompt + steps, 64)?;
            let back = kv.rollback(&e.borrow(), s, ck + 5)?;
            anyhow::ensure!(back == ck, "rolled back to {back}, expected {ck}");
            feed(&e, &mut kv, s, &toks, ck, prompt, 64)?;
            let rolled = feed(&e, &mut kv, s, &toks, prompt, prompt + steps, 1)?;
            eprintln!("checkpoint at {ck}, rollback, re-feed: bit-identical {}", same(&base, &rolled));
            // fork from the checkpoint into the other slot while the source keeps its pages
            anyhow::ensure!(kv.rollback(&e.borrow(), s, ck)? == ck);
            let f = kv.fork(&e.borrow(), s, ck, 1)?;
            feed(&e, &mut kv, f, &toks, ck, prompt, 64)?;
            let forked = feed(&e, &mut kv, f, &toks, prompt, prompt + steps, 1)?;
            eprintln!("fork at {ck} (shared {} pages): bit-identical {}", ck / 256, same(&base, &forked));
            // the source continues on its own pages
            let src = feed(&e, &mut kv, s, &toks, ck, prompt, 64)?;
            let _ = src;
            let src2 = feed(&e, &mut kv, s, &toks, prompt, prompt + steps, 1)?;
            eprintln!("source after the fork: bit-identical {}", same(&base, &src2));
            kv.drop_seq(f);
            kv.drop_seq(s);
            // L-011 C3/C4: fork from a DETACHED source (host checkpoint + pool pages stay shared)
            let s = kv.new_seq();
            kv.attach(&e.borrow(), s, 0)?;
            e.borrow_mut().reset_res(0)?;
            feed(&e, &mut kv, s, &toks, 0, ck, 64)?;
            feed(&e, &mut kv, s, &toks, ck, prompt, 64)?;
            kv.checkpoint(&e.borrow(), s)?;
            anyhow::ensure!(kv.detach_slot(&e.borrow(), s)?, "detach failed");
            // fork at the detached sequence's end (the tool-wait case): the state lives in `dstate`
            let f = kv.fork(&e.borrow(), s, prompt, 1)?;
            let forked = feed(&e, &mut kv, f, &toks, prompt, prompt + steps, 1)?;
            eprintln!("fork at {ck} from a detached source: bit-identical {}", same(&base, &forked));
            kv.drop_seq(f);
            kv.attach(&e.borrow(), s, 1)?;
            let src3 = feed(&e, &mut kv, s, &toks, prompt, prompt + steps, 1)?;
            eprintln!("detached source after that fork: bit-identical {}", same(&base, &src3));
            kv.drop_seq(s);
            // L-011 C3: slot detach keeps the pages in VRAM; attach into the other slot restores the state
            kv.drop_seq(s);
            let s = kv.new_seq();
            kv.attach(&e.borrow(), s, 0)?;
            e.borrow_mut().reset_res(0)?;
            feed(&e, &mut kv, s, &toks, 0, ck, 64)?;
            feed(&e, &mut kv, s, &toks, ck, prompt, 64)?;
            anyhow::ensure!(kv.detach_slot(&e.borrow(), s)?, "detach failed");
            anyhow::ensure!(kv.seq(s).pages.len() * 256 >= prompt, "detach must keep the pages resident");
            kv.attach(&e.borrow(), s, 0)?; // slot 0 again (freed above): attach restores the whole state
            let detached = feed(&e, &mut kv, s, &toks, prompt, prompt + steps, 1)?;
            eprintln!("slot detach / reattach (slot 0 -> 1, pages kept): bit-identical {}", same(&base, &detached));
            kv.drop_seq(s);
            // L-011 C3: park a detached sequence (its checkpointed state is already in host RAM) and unpark it
            let s = kv.new_seq();
            kv.attach(&e.borrow(), s, 0)?;
            e.borrow_mut().reset_res(0)?;
            feed(&e, &mut kv, s, &toks, 0, ck, 64)?;
            feed(&e, &mut kv, s, &toks, ck, prompt, 64)?;
            kv.checkpoint(&e.borrow(), s)?; // ckpt at the current length: detach copies nothing
            anyhow::ensure!(kv.detach_slot(&e.borrow(), s)?, "detach failed");
            // park() on a detached sequence routes through park_detached (no state DMA: dstate is reused)
            anyhow::ensure!(kv.park(&e.borrow(), s)?, "park of a detached sequence must succeed");
            kv.unpark(&e.borrow(), s, 1)?;
            let pd = feed(&e, &mut kv, s, &toks, prompt, prompt + steps, 1)?;
            eprintln!("detach / park-detached / unpark: bit-identical {}", same(&base, &pd));
        }
        Cmd::ParkCheck { tokens: _, ctx, steps } => {
            bespoke_cherry_inkling2::park::check(&cli.model, &cli.device, &ctx, steps)?;
        }
        Cmd::BenchSwap { ctx } => {
            bespoke_cherry_inkling2::park::bench(&cli.model, &cli.device, &ctx)?;
        }
        Cmd::DecodeCheck { a, b, steps, reps } => {
            let rd = |f: &PathBuf| -> Result<Vec<u32>> { Ok(std::fs::read(f)?.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()) };
            let (ta, tb) = (rd(&a)?, rd(&b)?);
            let mut e = Engine::new(&cli.model, &cli.device, 2, cli.pool_pages)?;
            e.set_pages(0, &(0..4).collect::<Vec<_>>());
            e.set_pages(1, &(4..8).collect::<Vec<_>>());
            let maxd = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(p, q)| if p.is_finite() && q.is_finite() { (p - q).abs() } else { f32::INFINITY }).fold(0f32, f32::max);
            let mut first: Option<Vec<[Vec<f32>; 2]>> = None;
            // AUX_FILL_ALL=<hex pattern>: refill all slot / scratch buffers before each rep (stale-read hunting)
            let fill = std::env::var("AUX_FILL_ALL").ok().and_then(|v| u32::from_str_radix(v.trim_start_matches("0x"), 16).ok());
            for rep in 0..reps {
                e.reset_res(0)?;
                e.reset_res(1)?;
                if let Some(v) = fill {
                    e.fill_all(v)?;
                }
                let mut lgs = vec![];
                for s in 0..steps {
                    let b = Batch { rows: vec![(0, s as u32, ta[s % ta.len()]), (1, s as u32, tb[s % tb.len()])], outs: vec![0, 1], img_rows: vec![] };
                    let mut lg = e.run(&b)?;
                    let l1 = lg.pop().unwrap();
                    let l0 = lg.pop().unwrap();
                    lgs.push([l0, l1]);
                }
                if let Some(f) = &first {
                    let bad: Vec<String> = f.iter().zip(&lgs).enumerate().filter_map(|(s, (x, y))| {
                        let (d0, d1) = (maxd(&x[0], &y[0]), maxd(&x[1], &y[1]));
                        (d0 > 0.0 || d1 > 0.0).then(|| format!("step {s}: {d0:.3} / {d1:.3}"))
                    }).take(4).collect();
                    eprintln!("rep {rep}: {}", if bad.is_empty() { "identical".to_string() } else { bad.join(", ") });
                } else {
                    first = Some(lgs);
                    eprintln!("rep 0 done");
                }
            }
        }
        Cmd::MixedCheck { decode, prompt, chunk, reps } => {
            let rd = |f: &PathBuf| -> Result<Vec<u32>> { Ok(std::fs::read(f)?.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()) };
            let (dt, pt) = (rd(&decode)?, rd(&prompt)?);
            let mut e = Engine::new(&cli.model, &cli.device, 2, cli.pool_pages)?;
            let pp = pt.len().div_ceil(256) as u32;
            e.set_pages(0, &(0..4).collect::<Vec<_>>());
            e.set_pages(1, &(4..4 + pp).collect::<Vec<_>>());
            // per rep: the decoding sequence's logits at every step, then the prefilling sequence's final logits
            let mut first: Option<(Vec<Vec<f32>>, Vec<f32>)> = None;
            let maxd = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            for rep in 0..reps {
                e.reset_res(0)?;
                e.reset_res(1)?;
                let t0 = std::time::Instant::now();
                let (mut p1, mut step) = (0usize, 0usize);
                let (mut dec, mut last) = (vec![], vec![]);
                while p1 < pt.len() {
                    let n = chunk.min(pt.len() - p1);
                    let b0 = Batch { rows: vec![(0, step as u32, dt[step % dt.len()])], outs: vec![0], img_rows: vec![] };
                    let b1 = Batch { rows: (0..n).map(|i| (1, (p1 + i) as u32, pt[p1 + i])).collect(), outs: if p1 + n == pt.len() { vec![n - 1] } else { vec![] }, img_rows: vec![] };
                    let lg = e.run_many(&[b0, b1])?;
                    dec.push(lg[0][0].clone());
                    if p1 + n == pt.len() {
                        last = lg[1][0].clone();
                    }
                    p1 += n;
                    step += 1;
                }
                match &first {
                    None => eprintln!("rep 0: {step} steps in {:.1}s", t0.elapsed().as_secs_f64()),
                    Some((d0, l0)) => {
                        let ds: Vec<String> = d0.iter().zip(&dec).map(|(a, b)| format!("{:.2}", maxd(a, b))).collect();
                        eprintln!("rep {rep}: {step} steps in {:.1}s; decode seq per step [{}]; prefill seq final {:.3}", t0.elapsed().as_secs_f64(), ds.join(" "), maxd(l0, &last));
                    }
                }
                if first.is_none() {
                    first = Some((dec, last));
                }
            }
        }
        Cmd::MultiCheck { files, len, chunk } => {
            let seqs: Vec<Vec<u32>> = files
                .iter()
                .map(|f| std::fs::read(f).map(|r| r.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).take(len).collect()))
                .collect::<std::io::Result<_>>()?;
            let ns = seqs.len();
            let mut e = Engine::new(&cli.model, &cli.device, ns.max(2), cli.pool_pages)?;
            let ppseq = len.div_ceil(256) as u32;
            for s in 0..ns {
                e.set_pages(s, &(s as u32 * ppseq..(s as u32 + 1) * ppseq).collect::<Vec<_>>());
            }
            let run = |e: &mut Engine, mode: usize| -> Result<Vec<Vec<Vec<f32>>>> {
                for s in 0..ns {
                    e.reset_res(s)?;
                }
                let mut out: Vec<Vec<Vec<f32>>> = vec![vec![]; ns];
                let mk = |s: usize, p0: usize| -> Batch {
                    let ch = &seqs[s][p0..(p0 + chunk).min(seqs[s].len())];
                    Batch { rows: ch.iter().enumerate().map(|(i, &t)| (s, (p0 + i) as u32, t)).collect(), outs: (0..ch.len()).collect(), img_rows: vec![] }
                };
                let mut p0 = 0;
                while p0 < len {
                    match mode {
                        0 => {
                            for s in 0..ns {
                                out[s].extend(e.run(&mk(s, p0))?);
                            }
                        }
                        1 => {
                            let mut b = Batch::default();
                            let mut spans = vec![];
                            for s in 0..ns {
                                let x = mk(s, p0);
                                let o = b.rows.len();
                                spans.push((o, x.rows.len()));
                                b.outs.extend(x.outs.iter().map(|r| r + o));
                                b.rows.extend(x.rows);
                            }
                            let lg = e.run(&b)?;
                            let mut k = 0;
                            for (s, &(_, n)) in spans.iter().enumerate() {
                                out[s].extend(lg[k..k + n].iter().cloned());
                                k += n;
                            }
                        }
                        _ => {
                            let bs: Vec<Batch> = (0..ns.min(2)).map(|s| mk(s, p0)).collect();
                            let lg = e.run_many(&bs)?;
                            for (s, l) in lg.into_iter().enumerate() {
                                out[s].extend(l);
                            }
                        }
                    }
                    p0 += chunk;
                }
                Ok(out)
            };
            let solo = run(&mut e, 0)?;
            for (mode, name) in [(1, "one microbatch"), (2, "two pipelined microbatches")] {
                let got = run(&mut e, mode)?;
                for s in 0..ns.min(if mode == 2 { 2 } else { ns }) {
                    let mut maxd = 0f32;
                    let mut ident = true;
                    for (a, b) in solo[s].iter().zip(&got[s]) {
                        for (x, y) in a.iter().zip(b) {
                            maxd = maxd.max((x - y).abs());
                            ident &= x.to_bits() == y.to_bits();
                        }
                    }
                    eprintln!("{name}: seq {s}: {} rows, bit-identical {ident}, max |dlogit| {maxd:.3e}", got[s].len());
                }
            }
        }
        Cmd::Serve { addr, name, hf, slots, state_slots, host_pages, max_tokens, ctx, kv, kv_tail, draft, draft_lm_head, no_draft, draft_max, mmproj, no_mmproj } => {
            std::env::set_var("CHERRY_KV", &kv);
            std::env::set_var("AUX_KV", &kv);
            if kv_tail != 0 {
                std::env::set_var("CHERRY_KV_TAIL", kv_tail.to_string());
            }
            let (qsa_on, ram_kv) = (cli.qsa.is_some(), cli.ram_kv);
            // L-006: speculation off = no drafter load (also forced by CHERRY_NO_SPEC=1)
            let spec = if no_draft || draft_max == 0 || std::env::var("CHERRY_NO_SPEC").is_ok() { None } else { Some(draft) };
            let spec_w = spec.as_ref().map_or(0, |_| draft_max);
            let speculation = spec_w > 0;
            let draft_lm_head = draft_lm_head_arg(draft_lm_head);
            anyhow::ensure!(draft_lm_head.is_none() || speculation, "--draft-lm-head requires speculation");
            if let Some(p) = &draft_lm_head {
                anyhow::ensure!(p.exists(), "draft-lm-head not found: {}", p.display());
            }
            // L-010: vision tower unless --no-mmproj; default mmproj sits next to the model
            let mmproj = if no_mmproj {
                None
            } else {
                match mmproj {
                    Some(p) => Some(p),
                    None => {
                        let sib = cli.model.parent().map(|d| d.join("mmproj-Inkling-2-Mini-Q8_0.gguf"));
                        sib.filter(|p| p.exists())
                    }
                }
            };
            if let Some(p) = &mmproj {
                anyhow::ensure!(p.exists(), "mmproj not found: {}", p.display());
            }
            let info = bespoke_serve::contract::CoreInfo {
                name,
                model_dir: hf,
                ctx,
                max_tokens,
                default_thinking: true,
                features: serde_json::json!({"tools": true, "thinking": true, "streaming": true, "logprobs": true, "speculation": speculation,
                                             "tokenize": true, "raw_completion": true, "vision": mmproj.is_some()}),
                extra: serde_json::json!({"core": "cherry-inkling2-vulkan", "machine": "cherry", "quant": "unsloth UD-IQ3_XXS", "slots": slots}),
            };
            let (model, device, pool_pages) = (cli.model.clone(), cli.device.clone(), cli.pool_pages);
            // Inkling 2 Mini server defaults: T=1.0 (model card), top_k=32 (keeps GPU top-32 cands_exact fast path),
            // top_p=0.95 + min_p=0.05 (prunes 3-bit quant tail noise). Clients can still override per request.
            let defaults = bespoke_serve::sampler::SamplerParams {
                temperature: 1.0,
                top_k: 32,
                top_p: 0.95,
                min_p: 0.05,
                ..Default::default()
            };
            bespoke_serve::contract::run_with_defaults(&addr, info, defaults, move |jrx, progress, ready| {
                progress("loading weights", 0.0);
                let e = Engine::new_for_serve(&model, &device, slots, pool_pages, spec.as_deref(), draft_lm_head.as_deref(), mmproj.as_deref(), ctx)?;
                progress("host memory", 0.9);
                eprintln!("[serve] KV recipe <{}>, qsa {}, ram-kv {}, speculation {}", kv, qsa_on, ram_kv, speculation);
                // L-011 C1: host slot pools allocate their chunks lazily; the engine is shared with the kv
                // bookkeeping so a first `take` can allocate its chunk
                let e = std::rc::Rc::new(std::cell::RefCell::new(e));
                let mut kv = bespoke_cherry_inkling2::kv::Kv::new(e.clone(), slots, state_slots, host_pages)?;
                progress("warmup", 0.95);
                serve::warmup(&mut e.borrow_mut(), &mut kv, spec_w)?;
                eprintln!(
                    "[serve] {} KV pages ({} tokens), {} slots, host: {} MiB pageable state budget (from {} state slots), {} pages ({} MiB allocated on demand); {} MiB full-slot state, {} MiB staging GTT",
                    kv.npages,
                    kv.npages * 256,
                    slots,
                    kv.state_cap >> 20,
                    state_slots,
                    host_pages,
                    kv.hpages.allocated() >> 20,
                    e.borrow().state_bytes() >> 20,
                    e.borrow().state_stage_bytes() >> 20
                );
                ready();
                serve::worker(e, kv, jrx, serve::Opts { nres: slots, prefill_with_decode: 256, max_seqs: 64, spec_w, mmproj, n_ctx: ctx })
            })?;
        }
        Cmd::BenchMmv { device } => {
            let m = bespoke_cherry_inkling2::model::Model::open(&cli.model)?;
            bespoke_cherry_inkling2::selftest::bench(&m, &device)?;
        }
        Cmd::GridTest { device, nwg, phases, n } => {
            bespoke_cherry_inkling2::selftest::gridtest(&device, nwg, phases, n)?;
        }
        Cmd::Vision { images, mmproj, out } => {
            use bespoke_cherry_inkling2::vision;
            let mut e = Engine::new_mm(&cli.model, &cli.device, 2, cli.pool_pages, None, &mmproj)?;
            for p in &images {
                let bytes = std::fs::read(p)?;
                let td = std::time::Instant::now();
                let (rgb, w, h) = vision::decode_image(&bytes)?;
                let dms = td.elapsed().as_secs_f64() * 1e3;
                let t = std::time::Instant::now();
                let emb = e.vision_encode(&rgb, w, h)?;
                let ms = t.elapsed().as_secs_f64() * 1e3;
                if std::env::var("CHERRY_VISION_TIME").is_ok() {
                    eprintln!("vtime {}: PNG decode {dms:.1} ms", p.display());
                }
                let n_img = emb.len() / bespoke_cherry_inkling2::engine::D;
                let o = out.join(format!("{}.emb.f32", p.file_name().unwrap().to_string_lossy()));
                let raw: Vec<u8> = emb.iter().flat_map(|v| v.to_le_bytes()).collect();
                std::fs::write(&o, &raw)?;
                let (mut mn, mut mx, mut sum) = (f32::MAX, f32::MIN, 0f64);
                for &v in &emb {
                    mn = mn.min(v);
                    mx = mx.max(v);
                    sum += v as f64;
                }
                println!("{}: {w}x{h} -> {n_img} tok, {ms:.1} ms, mean {sum:.0} min {mn:.3} max {mx:.3} -> {}", p.display(), o.display());
            }
        }
        Cmd::Mmv7Stress { device, reps } => {
            let m = bespoke_cherry_inkling2::model::Model::open(&cli.model)?;
            bespoke_cherry_inkling2::selftest::mmv7_stress(&m, &device, reps)?;
        }
        Cmd::MemBw { device } => {
            bespoke_cherry_inkling2::selftest::membw(&device)?;
        }
        Cmd::Selftest { device, filter, mmproj } => {
            let m = bespoke_cherry_inkling2::model::Model::open(&cli.model)?;
            bespoke_cherry_inkling2::selftest::run(&m, &cli.model, &device, mmproj.as_deref(), &filter)?;
        }
        Cmd::SpecCheck { tokens, prompt, steps, widths, draft, draft_lm_head } => {
            use std::time::Instant;
            use bespoke_cherry_inkling2::dspark::{adaptive_mode, adaptive_w_select, AdaptiveMode};
            let raw = std::fs::read(&tokens).context("tokens")?;
            let toks: Vec<u32> = raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let ws: Vec<usize> = widths.split(',').map(|x| x.trim().parse::<usize>().unwrap()).collect();
            anyhow::ensure!(prompt + steps + 8 <= toks.len(), "token file too short ({} < {})", toks.len(), prompt + steps + 8);
            for &w in &ws {
                anyhow::ensure!(w < bespoke_cherry_inkling2::dspark::DBLOCK, "verify width {w} exceeds the drafter block (max drafts {})", bespoke_cherry_inkling2::dspark::DBLOCK - 1);
            }
            let t0 = Instant::now();
            let draft_lm_head = draft_lm_head_arg(draft_lm_head);
            anyhow::ensure!(draft_lm_head.is_none() || draft.to_str() != Some("NONE"), "--draft-lm-head requires a drafter");
            if let Some(p) = &draft_lm_head {
                anyhow::ensure!(p.exists(), "draft-lm-head not found: {}", p.display());
            }
            let mut e = if draft.to_str() == Some("NONE") {
                Engine::new(&cli.model, &cli.device, 2, cli.pool_pages)?
            } else {
                Engine::new_draft(&cli.model, &cli.device, 2, cli.pool_pages, &draft, draft_lm_head.as_deref())?
            };
            eprintln!("loaded in {:.1}s, {} KV pages, draft ctx {} positions", t0.elapsed().as_secs_f64(), e.npages(), e.draft_ctx());
            if draft.to_str() != Some("NONE") {
                let dc = e.draft_ctx();
                // DFlash-2's ring wraps forever (`usize::MAX` sentinel); stock/2DSD have a linear cap.
                anyhow::ensure!(dc == usize::MAX || prompt + steps + 16 <= dc, "draft ctx {dc} too small for prompt {prompt} + {steps} steps");
            }
            // (bucket warmup for spec-check is done via CHERRY_SPEC_WARM on a dedicated `serve warmup` boot)
            let pages: Vec<u32> = (0..(prompt + steps + 8).div_ceil(256) as u32).collect();
            anyhow::ensure!(pages.len() <= e.npages(), "prompt too long for the pool");
            let mut base: Vec<(u32, Vec<(u32, f32)>)> = vec![];
            let mut fails = 0usize;
            // AUX_PROF=1: a per-width GPU-time table over the decode rounds only (the prefill
            // dispatches are cleared below), so spec=2 verify can be compared against W=0.
            let dump_prof = |e: &mut bespoke_cherry_inkling2::engine::Engine, rounds: usize| {
                if !e.prof { return; }
                let mut v: Vec<_> = std::mem::take(&mut e.profile).into_iter().collect();
                v.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
                for (k, (ns, c)) in &v {
                    eprintln!("   prof {k:16} {:8.3} ms/step {c:6}", ns / 1e6 / rounds.max(1) as f64);
                }
                let sum: f64 = v.iter().map(|(_, (ns, _))| *ns).sum();
                eprintln!("   prof {:16} {:8.3} ms/step", "sum", sum / 1e6 / rounds.max(1) as f64);
            };
            for &w in &ws {
                let adapt = adaptive_mode();
                e.spec_off()?;
                e.reset_res(0)?;
                e.set_pages(0, &pages);
                if w > 0 {
                    e.spec_attach(0, 0, w, 0, None)?;
                }
                // prefill (the last row's candidates decide the first generated token)
                let mut pos = 0usize;
                let mut decide: Vec<(u32, f32)> = vec![];
                for ch in toks[..prompt].chunks(512) {
                    let b = Batch { rows: ch.iter().enumerate().map(|(i, &t)| (0usize, (pos + i) as u32, t)).collect(), outs: vec![ch.len() - 1], img_rows: vec![] };
                    let cd = if w > 0 { e.run_cands_spec(&b, 1)? } else { e.run_cands(&b)? };
                    e.spec_note_pass(ch.len());
                    decide = cd.into_iter().next().unwrap();
                    pos += ch.len();
                }
                e.profile.clear(); // AUX_PROF: time decode rounds only, not the prefill chunks
                let mut pending = decide[0].0;
                let mut emitted: Vec<(u32, Vec<(u32, f32)>)> = vec![];
                let t1 = Instant::now();
                let (mut dn, mut da) = (0usize, 0usize);
                let (mut ws_sum, mut ws_n) = (0usize, 0usize);

                let mut hist = vec![0usize; w + 1];
                if w == 0 {
                    while emitted.len() < steps {
                        let b = Batch { rows: vec![(0usize, (prompt + emitted.len()) as u32, pending)], outs: vec![0], img_rows: vec![] };
                        let cd = e.run_cands(&b)?[0].clone();
                        let next = cd[0].0;
                        emitted.push((pending, decide));
                        decide = cd;
                        pending = next;
                    }
                    base = std::mem::take(&mut emitted);
                    eprintln!("W={w}: {} steps in {:.2}s = {:.1} ms/step (baseline)", steps, t1.elapsed().as_secs_f64(), t1.elapsed().as_secs_f64() * 1e3 / steps as f64);
                    dump_prof(&mut e, steps);
                    continue;
                }
                while emitted.len() < steps {
                    let pos0 = prompt + emitted.len();
                    // L-020a4b: a KVarN seal-tile boundary inside the round would make the verify rows past it
                    // read the exact bf16 tail where the plain stream reads the quantized pool: cap the
                    // round to the positions that share the anchor's seal tile (engine spec_rows_cap).
                    let mut wr = w.min(e.spec_rows_cap(pos0) - 1);
                    if wr == 0 {
                        // no position left in the tile: commit the anchor as a plain pass (the pending conv
                        // rewind has to land first, exactly as on a serve tick)
                        e.spec_flush_rewind()?;
                        let b = Batch { rows: vec![(0usize, pos0 as u32, pending)], outs: vec![0], img_rows: vec![] };
                        let cd = e.run_cands_spec(&b, 1)?[0].clone();
                        e.spec_note_pass(1);
                        emitted.push((pending, std::mem::take(&mut decide)));
                        pending = cd[0].0;
                        decide = cd;
                        continue;
                    }
                    let (drafts, cd, acc, fin) = if e.handoff_on(true) {
                        // L-027: exercise the exact serve path (one submission + 64-B hand). The
                        // cands readback stays in the test harness so dlogit parity remains checkable.
                        // CHERRY_SPEC_HANDOFF_FAST=1 drops the harness-only cands readback so the
                        // wall number measures the real serve path (dlogit column then meaningless).
                        let fast = std::env::var("CHERRY_SPEC_HANDOFF_FAST").is_ok();
                        let r = e.spec_round_begin(pending, pos0, wr)?;
                        let h = e.spec_round_end(&r)?;
                        let cd: Vec<Vec<(u32, f32)>> = if fast {
                            vec![vec![(h.final_tok, 0.0)]; wr + 1]
                        } else {
                            let hc = &e.card.mb[0].cands;
                            (0..wr + 1).map(|row| {
                                let ids = hc.read::<u32>(row * TOPK, TOPK);
                                let vals = hc.read::<f32>(NOUT * TOPK + row * TOPK, TOPK);
                                ids.into_iter().zip(vals).collect()
                            }).collect()
                        };
                        anyhow::ensure!(h.rows == wr + 1, "handoff row count {} != {}", h.rows, wr + 1);
                        (h.drafts, cd, h.acc, h.final_tok)
                    } else {
                        let mut drafts = e.spec_draft_round(pending, pos0, wr)?;
                        if adapt != AdaptiveMode::Off {
                            if wr > 1 {
                                if let Some(confs) = e.dflash2_slot_confs(wr) {
                                    wr = adaptive_w_select(&confs, wr, &adapt).min(wr);
                                    drafts.truncate(wr);
                                }
                            }
                        }
                        if adapt != AdaptiveMode::Off && wr > 0 { ws_sum += wr; ws_n += 1; }
                        let mut rows = vec![(0usize, pos0 as u32, pending)];
                        rows.extend((0..wr).map(|j| (0usize, (pos0 + 1 + j) as u32, drafts[j])));
                        let cd = e.run_cands_spec(&Batch { rows, outs: (0..wr + 1).collect(), img_rows: vec![] }, 2)?;
                        let mut acc = 0usize;
                        let mut fin = 0u32;
                        while acc < wr {
                            if cd[acc][0].0 == drafts[acc] { acc += 1; } else { fin = cd[acc][0].0; break; }
                        }
                        if acc == wr { fin = cd[wr][0].0; }
                        (drafts, cd, acc, fin)
                    };
                    // emitted[i].1 must be the deciding row of token i, exactly like the W=0 base:
                    // token i (position p0+i) is decided by verify row i; the tuple stored at round r
                    // covers positions pos0-1.. so position pos0-1 keeps the previous round's row (cd[acc])
                    emitted.push((pending, std::mem::take(&mut decide)));
                    for j in 0..acc {
                        if emitted.len() < steps {
                            // draft j (token at pos0+1+j) is decided by the logits of verify row j (position pos0+j):
                            // row j's top-1 == drafts[j] is what acceptance tested
                            emitted.push((drafts[j], cd[j].clone()));
                        }
                    }
                    e.spec_after_round(wr + 1, acc)?;
                    dn += wr;
                    da += acc;
                    hist[acc] += 1;
                    decide = cd[acc].clone();
                    pending = fin;
                    if emitted.len() >= steps {
                        // ROI #7a: the last spec-check round has no successor submission to prepend a
                        // deferred seal to; release the handoff flag before the next width's spec_off.
                        e.spec_handoff_stop();
                    }
                }
                let el = t1.elapsed().as_secs_f64();
                // exact greedy token stream comparison against W=0 (plus max |dlogit| on top-1 candidate across nb=1 vs nb>1)
                let mut mism = 0usize;
                let mut max_dl = 0.0f32;
                for i in 0..steps.min(base.len()) {
                    let d0 = (base[i].1[0].1 - emitted[i].1[0].1).abs();
                    max_dl = max_dl.max(d0);
                    if base[i].0 != emitted[i].0 || !emitted[i].1[0].1.is_finite() {
                        if mism == 0 {
                            eprintln!("  first mismatch at gen position {i}: W=0 {:?} vs W={w} {:?}", &base[i].1[..3], &emitted[i].1[..3]);
                        }
                        mism += 1;
                    }
                }
                fails += mism + if emitted.len() >= steps && base.len() >= steps { 0 } else { 1 };
                let avg_w = if ws_n > 0 { format!(", avg W {:.2}", ws_sum as f64 / ws_n as f64) } else { String::new() };
                eprintln!("W={w}: {} steps in {:.2}s = {:.1} ms/step ({:.1} tok/s), drafted {dn} accepted {da} = {:.1}%, {mism} mismatches (max |dlogit| {max_dl:.2e}), accept len {:?}{}", steps, el, el * 1e3 / steps as f64, steps as f64 / el, 100.0 * da as f64 / dn as f64, &hist, avg_w);
                dump_prof(&mut e, emitted.len());
            }
            anyhow::ensure!(fails == 0, "spec-check FAILED: {fails} mismatching positions");
            eprintln!("spec-check PASS: greedy streams bit-identical for widths {widths}");
        }
        Cmd::SpecMt { tokens, steps, draft, width } => {
            spec_mt(&cli.model, &cli.device, cli.pool_pages, &tokens, steps, &draft, width)?;
        }
        Cmd::Forward { tokens, out, chunk, last_only, pipe, stride } => {
            let raw = std::fs::read(&tokens).context("tokens")?;
            let toks: Vec<u32> = raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let t0 = std::time::Instant::now();
            let mut e = Engine::new(&cli.model, &cli.device, 1, cli.pool_pages)?;
            eprintln!("loaded in {:.1}s, {} KV pages", t0.elapsed().as_secs_f64(), e.npages());
            let pages: Vec<u32> = (0..(toks.len().div_ceil(256)) as u32).collect();
            anyhow::ensure!(pages.len() <= e.npages(), "prompt too long for the pool");
            e.set_pages(0, &pages);
            e.reset_res(0)?;
            let mut f = std::fs::File::create(&out)?;
            use std::io::Write;
            let t1 = std::time::Instant::now();
            let batches: Vec<Batch> = toks
                .chunks(chunk)
                .enumerate()
                .map(|(ci, ch)| {
                    let p0 = ci * chunk;
                    let last = p0 + ch.len() == toks.len();
                    let outs = if last_only {
                        if last { vec![ch.len() - 1] } else { vec![] }
                    } else {
                        (0..ch.len()).filter(|&i| (p0 + i) % stride == 0).collect()
                    };
                    Batch { rows: ch.iter().enumerate().map(|(i, &t)| (0usize, (p0 + i) as u32, t)).collect(), outs, img_rows: vec![] }
                })
                .collect();
            let mut write_rows = |rows: Vec<Vec<f32>>| -> Result<()> {
                for row in rows {
                    let bytes: Vec<u8> = row.iter().flat_map(|v| v.to_le_bytes()).collect();
                    f.write_all(&bytes)?;
                }
                Ok(())
            };
            if pipe {
                for grp in batches.chunks(4) {
                    for rows in e.run_many(grp)? {
                        write_rows(rows)?;
                    }
                }
            } else {
                for b in &batches {
                    write_rows(e.run(b)?)?;
                }
            }
            eprintln!("{} positions in {:.2}s", toks.len(), t1.elapsed().as_secs_f64());
            if std::env::var("AUX_ITEM_STATS").is_ok() {
                // debugging: tile fill of the last visit's expert work items
                let hs = e.host_alloc(1 << 16)?;
                let (pi, pi2) = (e.card.bufs.pitems, e.card.bufs.pitems2);
                for (nm, it) in [("gate_up", pi), ("down", pi2)] {
                    e.read_back(&it, &hs, (1 << 16).min(it.bytes))?;
                    let h: Vec<u32> = hs.read(0, 4);
                    let v: Vec<u32> = hs.read(0, 4 + 3 * h[0] as usize);
                    let cnt: Vec<u32> = (0..h[0] as usize).map(|i| v[6 + 3 * i]).collect();
                    let used: u32 = cnt.iter().sum();
                    let cap = *cnt.iter().max().unwrap_or(&1);
                    let mut hist = [0u32; 9];
                    for &c in &cnt { hist[((c as usize * 8).div_ceil(cap as usize)).min(8)] += 1; }
                    eprintln!("{nm}: {} items, {used} pairs, cap {cap}, fill {:.1}%, eighths {:?}", h[0], 100.0 * used as f64 / (h[0] * cap) as f64, &hist[1..]);
                }
            }
            if e.prof {
                let mut v: Vec<_> = e.profile.iter().collect();
                v.sort_by(|a, b| b.1 .0.partial_cmp(&a.1 .0).unwrap());
                for (k, (ns, c)) in v.iter().take(30) {
                    eprintln!("{k:16} {:9.2} ms {c:7}", ns / 1e6);
                }
            }
        }
        Cmd::DumpTaps { tokens, out, max_tokens, chunk } => {
            use std::io::Write;
            anyhow::ensure!(chunk > 0, "--chunk must be > 0");
            let all = read_tokens(&tokens)?;
            let toks = if max_tokens > 0 { &all[..all.len().min(max_tokens)] } else { &all[..] };
            anyhow::ensure!(!toks.is_empty(), "token file {} has no tokens", tokens.display());
            let nt = u32::try_from(toks.len()).context("token count exceeds u32")?;
            const TAP_DIM: usize = 4 * 2304;
            let t0 = std::time::Instant::now();
            let mut e = Engine::new(&cli.model, &cli.device, 1, cli.pool_pages)?;
            eprintln!("loaded in {:.1}s, {} KV pages", t0.elapsed().as_secs_f64(), e.npages());
            let mut f = std::fs::File::create(&out).with_context(|| format!("create {}", out.display()))?;
            let mut hdr = Vec::with_capacity(16);
            hdr.extend_from_slice(b"DF2T");
            hdr.extend_from_slice(&1u32.to_le_bytes());
            hdr.extend_from_slice(&nt.to_le_bytes());
            hdr.extend_from_slice(&(TAP_DIM as u32).to_le_bytes());
            f.write_all(&hdr)?;
            for &t in toks {
                f.write_all(&t.to_le_bytes())?;
            }
            for (si, seg) in toks.chunks(chunk).enumerate() {
                let npages = seg.len().div_ceil(256) as u32;
                anyhow::ensure!(npages as usize <= e.npages(), "segment {si} needs {npages} KV pages (pool {})", e.npages());
                e.reset_res(0)?;
                e.set_pages(0, &(0..npages).collect::<Vec<_>>());
                let mut pos = 0usize;
                for part in seg.chunks(NMAX) {
                    let taps = e.prefill_dump_taps(0, pos, part)?;
                    anyhow::ensure!(taps.len() == part.len() * TAP_DIM, "tap capture size mismatch");
                    for row in taps.chunks_exact(TAP_DIM) {
                        let bytes: Vec<u8> = row.iter().flat_map(|v| v.to_le_bytes()).collect();
                        f.write_all(&bytes)?;
                    }
                    pos += part.len();
                }
                eprintln!("dump-taps segment {si}: {} tokens", seg.len());
            }
            f.flush()?;
            eprintln!("dumped {nt} tokens x {TAP_DIM} f32 to {} in {:.1}s", out.display(), t0.elapsed().as_secs_f64());
        }
        Cmd::BenchRam { depth, steps, warm, rows, out } => {
            anyhow::ensure!(warm < steps, "--warm {warm} must be < --steps {steps}");
            anyhow::ensure!((1..=8).contains(&rows), "--rows must be 1..=8 (got {rows})");
            let mut e = Engine::new(&cli.model, &cli.device, rows.max(2), cli.pool_pages)?;
            anyhow::ensure!(e.qsa_enabled(), "bench-ram needs --qsa <indexer>: only masked passes can read a host pool");
            let pages = depth.div_ceil(256) + 1;
            let total_pages = pages * rows;
            anyhow::ensure!(total_pages <= 2048, "bench depth {depth} x {rows} rows needs {total_pages} pages (limit 2048 x 256)");
            anyhow::ensure!(total_pages <= e.npages(), "bench depth {depth} x {rows} rows needs {total_pages} pages (pool has {})", e.npages());
            e.qsa_ram_evict(0, total_pages)?;
            for r in 0..rows {
                // distinct page ranges keep every row on its own sequence, so `multi` stays false and the
                // gate exercises the real decode (n, 24, 1) path for each row count.
                e.set_pages(r, &((r * pages) as u32..((r + 1) * pages) as u32).collect::<Vec<_>>());
                e.qsa_advance(r, depth as u32);
                // L-020a4: a KVarN recipe on a host pool needs the seal frontier pre-sealed (see
                // `preseal_for_bench`): without it the decode reads its whole context from the tail ring
                if e.card.kvf.kvarn() {
                    e.preseal_for_bench(r, depth as u32);
                }
            }
            let mut dump = Vec::new();
            let mut tavg = 0.0f64;
            for si in 0..steps {
                let pos = (depth + si) as u32;
                let t1 = std::time::Instant::now();
                let logits = e.run(&Batch {
                    rows: (0..rows).map(|r| (r, pos, 1000 + si as u32 + r as u32)).collect(),
                    outs: vec![0], img_rows: vec![],
                })?;
                if out.is_some() {
                    for row in &logits {
                        for &v in row {
                            dump.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                }
                // ROI #10-B proof: opt-in per-step trace for the 512-token re-record spike A/B.
                if std::env::var("CHERRY_STEP_TRACE").is_ok_and(|v| v != "0") {
                    eprintln!("step {si} pos {pos} ms {:.3}", t1.elapsed().as_secs_f64() * 1e3);
                }
                if si >= warm {
                    tavg += t1.elapsed().as_secs_f64();
                }
            }
            if let Some(p) = out {
                std::fs::write(&p, &dump).context("write --out")?;
            }
            eprintln!("bench-ram {depth} rows={rows}: {} decode steps, {:.2} ms/step", steps - warm, tavg * 1e3 / (steps - warm) as f64);
        }
        Cmd::SparseProbe { tokens, prompt, steps, chunk, modes, warm, ram_evict, out } => {
            use std::io::Write;
            let raw = std::fs::read(&tokens).context("tokens")?;
            let toks: Vec<u32> = raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let p = if prompt == 0 { toks.len().saturating_sub(steps) } else { prompt };
            anyhow::ensure!(p >= 257 && p + steps <= toks.len(), "need a token file with prompt >= 257 ({} given, {} tokens)", p, toks.len());
            anyhow::ensure!(warm < steps, "--warm {warm} must be < --steps {steps}");
            let mut e = Engine::new(&cli.model, &cli.device, 2, cli.pool_pages)?;
            let pages = (p + steps + 1).div_ceil(256);
            anyhow::ensure!(pages <= e.npages(), "depth {p} needs {pages} KV pages, pool has {}", e.npages());
            e.set_pages(0, &(0..pages as u32).collect::<Vec<_>>());
            let mass_dump = std::env::var("CHERRY_SPARSE_MASS").is_ok_and(|v| v != "0");
            let vused = e.hp.vocab_used;
            let (method, unit32, frac, bg) = e.sparse_params();
            eprintln!("probe: prompt {p}, steps {steps}, chunk {chunk}, mass dump {mass_dump}, sparse ({} u{}) frac {frac} bg {bg}", ["a", "a2", "b8", "c", "oracle"][method as usize], unit32 * 32);
            // dense pass fixes the teacher-forced stream; mass dumps (if any) feed the oracle masks
            let mut dtoks: Vec<u32> = vec![toks[p - 1]];
            let mut masses: Vec<Vec<f32>> = vec![];
            let mut mf = match mass_dump {
                true => Some(std::fs::File::create(format!("{out}.mass.f32"))?),
                false => None,
            };
            // sparse/oracle arms need the teacher-forced stream; "stream" = dense pass without the logits dump
            let mut mode_list: Vec<&str> = modes.split(',').map(|m| m.trim()).filter(|m| !m.is_empty()).collect();
            anyhow::ensure!(mode_list.iter().all(|m| matches!(*m, "dense" | "sparse" | "oracle" | "qsa")), "unknown mode in {mode_list:?}");
            if !mode_list.contains(&"dense") && mode_list.iter().any(|m| *m != "dense") {
                mode_list.insert(0, "stream");
            }
            for mode0 in mode_list {
                // a stream pass writes the same reference files a dense pass would (sparse-only runs)
                let mode = if mode0 == "stream" { "dense" } else { mode0 };
                e.set_sparse(mode == "sparse" || mode == "oracle")?;
                // L-017: the trained QSA arm (needs --qsa on this run); its own replay of the fixed stream
                e.set_qsa(mode == "qsa")?;
                e.reset_res(0)?;
                let t0 = std::time::Instant::now();
                let mut pos = 0usize;
                while pos < p {
                    let c = chunk.min(p - pos);
                    let rows: Vec<(usize, u32, u32)> = (0..c).map(|i| (0usize, (pos + i) as u32, toks[pos + i])).collect();
                    // one output row only (NOUT caps a batch's outputs at 64; the probe scores decode steps)
                    e.run(&Batch { rows, outs: vec![c - 1], img_rows: vec![] })?;
                    pos += c;
                }
                eprintln!("probe {mode}: prefilled {p} tokens in {:.1}s", t0.elapsed().as_secs_f64());
                e.profile.clear(); // AUX_PROF: the decode-step table below, undiluted by prefill
                if ram_evict && mode == "qsa" {
                    // L-017 Phase B: the pages this sequence owns (ids 0..pages) move to pinned host
                    // RAM; the decode below reads them over PCIe, masked to the QSA selection
                    e.qsa_ram_evict(pages, pages)?;
                }
                let mut lf = std::fs::File::create(format!("{out}.{mode}.logits.f32"))?;
                let mut st = std::fs::File::create(format!("{out}.{mode}.steps.txt"))?;
                let mut tavg = 0.0f64;
                for si in 0..steps {
                    let pos = (p + si) as u32;
                    let tok = if mode == "dense" { dtoks[si] } else { dtoks[si] };
                    if mode == "oracle" && std::env::var("CHERRY_SPARSE_MASKS").is_ok_and(|v| v != "0") {
                        let mask = oracle_mask(&masses[si], pos, frac);
                        e.sparse_mask_write(&mask)?;
                    }
                    let t1 = std::time::Instant::now();
                    let lg = e.run(&Batch { rows: vec![(0usize, pos, tok)], outs: vec![0], img_rows: vec![] })?;
                    if si >= warm {
                        tavg += t1.elapsed().as_secs_f64();
                    }
                    if mode != "dense" && std::env::var("CHERRY_SPARSE_MASKDUMP").is_ok() {
                        let mk = e.sparse_mask_read();
                        let mb: Vec<u8> = mk.iter().flat_map(|v| v.to_le_bytes()).collect();
                        std::fs::write(format!("{out}.{mode}.step{si}.mask.bin"), &mb)?;
                        if si == 0 && method != 4 {
                            let sc = e.sparse_score_read(0);
                            if !sc.is_empty() {
                                let sb: Vec<u8> = sc.iter().flat_map(|v| v.to_le_bytes()).collect();
                                std::fs::write(format!("{out}.{mode}.step0.score0.bin"), &sb)?;
                            }
                            let m1 = e.sparse_m1_read();
                            if !m1.is_empty() {
                                let m1b: Vec<u8> = m1.iter().flat_map(|v| v.to_le_bytes()).collect();
                                std::fs::write(format!("{out}.{mode}.step0.m1.bin"), &m1b)?;
                            }
                        }
                    }
                    let l = &lg[0];
                    let bytes: Vec<u8> = l.iter().flat_map(|v| v.to_le_bytes()).collect();
                    lf.write_all(&bytes)?;
                    // L-017: per-step QSA dumps (needs AUX_DEBUG=1 for a host-mapped scratch)
                    if mode == "qsa" && si < 4 && std::env::var("CHERRY_QSA_DUMP").is_ok_and(|v| v != "0") {
                        for la in 0..8usize {
                            let sc = e.qsa_score_read(0, la);
                            if sc.is_empty() {
                                eprintln!("qsa dump: scratch not host-mapped (AUX_DEBUG=1)");
                                break;
                            }
                            std::fs::write(format!("{out}.qsa.step{si}.score{la}.f32"), sc.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
                        }
                        for la in 0..8usize {
                            let sl = e.qsa_sel_read(0, la);
                            if sl.is_empty() {
                                break;
                            }
                            std::fs::write(format!("{out}.qsa.step{si}.sel{la}.i32"), sl.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
                        }
                        if si == 0 {
                            // raw tensors of the LAST full visit (layer 7) for offline re-verification:
                            // k_proj / q_proj input rows, the per-layer hidden tail, all block keys
                            for j in 0..2usize {
                                let r = e.nrm_row_read(j, 0);
                                if r.is_empty() {
                                    eprintln!("qsa dump: scratch not host-mapped (AUX_MAP_SCRATCH=1)");
                                    break;
                                }
                                std::fs::write(format!("{out}.qsa.nrm{j}.f32"), r.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
                            }
                            for la in 0..8usize {
                                let t = e.qsa_kt_read(0, la);
                                if t.is_empty() {
                                    break;
                                }
                                std::fs::write(format!("{out}.qsa.kt{la}.f32"), t.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
                            }
                            for la in 0..8usize {
                                let t = e.qsa_qi_read(0, la);
                                if t.is_empty() {
                                    break;
                                }
                                std::fs::write(format!("{out}.qsa.qi{la}.f32"), t.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
                            }
                            for la in 0..8usize {
                                let b0 = e.qsa_kc_read(0, la, 0);
                                if b0.is_empty() {
                                    break;
                                }
                                let mut v = b0;
                                for blk in 1..1200usize {
                                    v.extend(e.qsa_kc_read(0, la, blk).into_iter());
                                }
                                std::fs::write(format!("{out}.qsa.kc{la}.f32"), v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>())?;
                            }
                        }
                    }
                    if mode == "dense" {
                        let best = (1..vused).max_by(|&a, &b| l[a].partial_cmp(&l[b]).unwrap()).unwrap_or(0);
                        dtoks.push(best as u32);
                        if let Some(f) = mf.as_mut() {
                            let m = e.sparse_mass_read(1);
                            let bytes: Vec<u8> = m.iter().flat_map(|v| v.to_le_bytes()).collect();
                            f.write_all(&bytes)?;
                            masses.push(m);
                        }
                        writeln!(st, "{si} {pos} {tok} {best}")?;
                    } else {
                        writeln!(st, "{si} {pos} {tok}")?;
                    }
                }
                eprintln!("probe {mode}: {} decode steps, {:.2} ms/step", steps - warm, tavg * 1e3 / (steps - warm).max(1) as f64);
                // L-030: the block-cache counters of the qsa arm (BAR, coherent after each step's
                // fence): key hit rate, traffic counters and the PCIe load the hits removed.
                if mode == "qsa" {
                    if let Some(qc) = e.qsa_cache_stats() {
                        let tot = qc[2] + qc[3];
                        let kb = e.qsa_cache_key_bytes().unwrap_or(0);
                        eprintln!(
                            "  qsa-cache: key hit {:.1}% ({} hits / {} misses), enq-misses {} enq-hits {} fills {} evictions {} overflow {} | host MiB not read {:.1}",
                            if tot > 0 { 100.0 * qc[2] as f64 / tot as f64 } else { 0.0 },
                            qc[2], qc[3], qc[1], qc[7], qc[4], qc[5], qc[6],
                            qc[2] as f64 * kb as f64 / (1u64 << 20) as f64
                        );
                    }
                }
                if e.prof {
                    // AUX_PROF=1: per-dispatch GPU timestamps for this arm's decode steps
                    let mut v: Vec<_> = e.profile.iter().map(|(k, v)| (*k, *v)).collect();
                    v.sort_by(|a, b| b.1 .0.partial_cmp(&a.1 .0).unwrap());
                    for (k, (ns, c)) in &v {
                        eprintln!("   {k:16} {:8.2} ms/step {c:6}", ns / 1e6 / steps.max(1) as f64);
                    }
                    e.profile.clear();
                }
            }
            if let Some(mut f) = mf {
                f.flush()?;
                // the per-step mass layout: steps x [64 (slot*8+g) x 8192 blocks x 3 heads] f32; steps listed in
                // the dense steps file (step pos tok next)
                eprintln!("mass dumps: {} steps x 6 MB -> {out}.mass.f32", masses.len());
            }
        }
    }
    Ok(())
}
/// Token input for `dump-taps`: whitespace-separated decimal u32 ids, or the raw u32-LE
/// `.tokens` files used by `forward` / `spec-check`.
fn read_tokens(path: &std::path::Path) -> Result<Vec<u32>> {
    let raw = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    if let Ok(s) = std::str::from_utf8(&raw) {
        if let Ok(v) = s.split_whitespace().map(|w| w.parse::<u32>()).collect::<Result<Vec<u32>, _>>() {
            return Ok(v);
        }
    }
    anyhow::ensure!(raw.len() % 4 == 0, "{}: expected whitespace-separated u32 ids or raw u32-LE ({} bytes)", path.display(), raw.len());
    Ok(raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
}

/// L-009: the oracle mask for one decode step: for every (slot, kv head), keep the 32-key blocks with the
/// highest exact log-mass (max over the 3 query heads) up to the same budget the production top-K uses;
/// the sink page is always kept. One mask word bit per 8-key sub-block (4 bits per block).
fn oracle_mask(mass: &[f32], pos: u32, frac: f32) -> Vec<u32> {
    let mid_end = if pos + 1 > 1024 { (pos + 1 - 1024) as usize } else { 0 };
    let nunits = mid_end / 32;
    let nforced = 8usize; // the sink page's 8 blocks
    let target = (frac * nunits as f32 + 0.5) as usize;
    let k = if target > nforced { (target - nforced).min(nunits.saturating_sub(nforced)) } else { 0 };
    let mut words = vec![0u32; 8 * 64 * 1024];
    if nunits == 0 {
        return words;
    }
    for sg in 0..64usize {
        // union mass criterion: logsumexp over the three query heads (matches the score kernel's .v[3])
        let mut sc: Vec<(f32, usize)> = (0..nunits)
            .map(|bi| {
                let o = (sg * 8192 + bi) * 3;
                let (a, b, c) = (mass[o], mass[o + 1], mass[o + 2]);
                let m = a.max(b).max(c);
                let v = if m <= -1e29 { m } else { m + ((a - m).exp() + (b - m).exp() + (c - m).exp()).ln() };
                (v, bi)
            })
            .collect();
        let rest = &mut sc[nforced.min(nunits)..];
        rest.sort_unstable_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        let w = &mut words[sg * 1024..sg * 1024 + 1024];
        let keep = |bi: usize, w: &mut [u32]| w[bi >> 3] |= 0xFu32 << (4 * (bi & 7));
        for bi in 0..nforced.min(nunits) {
            keep(bi, w);
        }
        for &(_, bi) in rest.iter().take(k) {
            keep(bi, w);
        }
    }
    words
}

/// L-014 multi-turn gate (`spec-mt`): run a scripted conversation set through the real serve worker three
/// times - once plain (baseline), once speculated with every turn fresh-attached (the per-turn
/// fresh-attach acceptance anchor, L-019a), once speculated (the gate proper) - and assert:
/// - every turn's greedy stream is **bit-identical** to the plain baseline (0 mismatches);
/// - every follow-up turn reports `reused_tokens > 0` (no full re-prefill);
/// - the continuation (hot resume), the interleaved return and the fork-after-rollback (snapshot restores)
///   and the plain fresh turns all speculate: `draft_n > 0` and acceptance >= 50 % of the SAME turn's
///   fresh-attach acceptance and >= 15 % absolute (guards a misaligned drafter: random-guess acceptance).
/// The scenario: A1 (fresh) -> A2 (continuation, drafter hot) -> B1 (second conversation, steals the drafter)
/// -> A3 (continuation after B: end-of-turn snapshot restore) -> A4 (branch from A2's checkpoint: takeover
/// rollback + checkpoint-carried snapshot restore) -> B2 (continuation of B after A stole the drafter back).
fn spec_mt(model: &std::path::Path, device: &str, pool_pages: Option<usize>, tokens: &std::path::Path, steps: usize, draft: &std::path::Path, width: usize) -> Result<()> {
    use bespoke_cherry_inkling2::kv::Kv;
    use std::sync::mpsc::channel;
    let raw = std::fs::read(tokens).context("tokens")?;
    let toks: Vec<u32> = raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    anyhow::ensure!(toks.len() >= 2000, "token file too short for the multi-turn script ({} u32)", toks.len());
    let e = Engine::new_draft(model, device, 2, pool_pages, draft, None)?;
    eprintln!("loaded, {} KV pages, draft ctx {} positions", e.npages(), e.draft_ctx());
    let e = std::rc::Rc::new(std::cell::RefCell::new(e));

    // one pass: fresh KV + worker; the scenario runs on a driver thread (Job is Send, the engine is not:
    // the worker stays on this thread, exactly as in serve). `max_seqs` 1 forces every turn onto a fresh
    // sequence (the previous idle one is dropped at admission): the FRESH-ANCHOR pass.
    let pass = |w: usize, max_seqs: usize| -> Result<(Vec<Vec<u32>>, Vec<bespoke_serve::server::JobStats>)> {
        e.borrow_mut().spec_off()?; // any attach left over from the previous pass
        let mut kv = Kv::new(e.clone(), 2, 16, 128)?;
        serve::warmup(&mut e.borrow_mut(), &mut kv, w)?;
        let (jtx, jrx) = channel::<bespoke_serve::server::Job>();
        let toks2 = toks.clone();
        let drv = std::thread::spawn(move || spec_mt_scenario(&jtx, &toks2, steps));
        serve::worker(e.clone(), kv, jrx, serve::Opts { nres: 2, prefill_with_decode: 256, max_seqs, spec_w: w, mmproj: None, n_ctx: usize::MAX })?;
        drv.join().map_err(|_| anyhow::anyhow!("scenario thread panicked"))?
    };

    let (base, bs0) = pass(0, 8)?;
    for (i, s) in bs0.iter().enumerate() {
        anyhow::ensure!(s.draft_n == 0, "baseline turn {i} drafted with spec_w=0");
    }
    // Fresh anchor (L-019a): every turn re-run on a fresh sequence with a cold drafter (`max_seqs` 1: the
    // idle sequence is evicted at every admission, so every prompt - identical across passes, greedy
    // decode is deterministic - attaches fresh). Its per-turn acceptance is the same-prompt reference a
    // hot/snapshot resume must match; anchoring to the fresh-A1/B1 acceptance instead (pre L-019a)
    // compared *different content* - corpus continuations accept at wildly different rates (spec-mt
    // deep131072: B2 24.1 % hot == snapshot == cold, while A2 accepts 48.7 %: a > 30 % spread across
    // turns of one run, all fully aligned). The anchor streams are NOT asserted bit-identical to the
    // baseline: `max_seqs` 1 turns the branch turns (A4, B2) into fresh full-prompt runs, and a fresh
    // run vs the checkpoint-fork world differs by ulps at deep131072 near-ties (first flip: A4
    // generated position 28) - pre-existing plain-engine sensitivity (plain==spec within each world;
    // state-check fork/park/rollback all bit-identical), tracked as L-019b, not a speculation bug.
    let (_got3, bs3) = pass(width, 1)?;
    for (i, s) in bs3.iter().enumerate() {
        anyhow::ensure!(s.draft_n > 0, "fresh-anchor turn {i} did not speculate");
    }
    let (got, bs) = pass(width, 8)?;
    let names = ["A1", "A2", "B1", "A3", "A4", "B2"];
    // Acceptance floors for the resumed turns (A2/A3/A4/B2): >= 50 % of the SAME turn's fresh-attach
    // acceptance from the anchor pass, and >= 15 % absolute (a drafter that drafts but never hits).
    // The floor guards the failure mode of a misaligned drafter (drafting from another conversation's
    // state: acceptance at the random-guess rate, measured 5-10 % at these depths); it deliberately does
    // NOT demand bit-exact drafter state after a snapshot restore: streams prove correctness, and the
    // restore-vs-cold-attach acceptance wobble is real but bounded (measured 0.70x .. 1.35x, L-019b).
    // The > 50 % acceptance criterion of the plan lives where it belongs: on the live :8088 chat-traffic gate.
    let mut fails = 0usize;
    let mut worst_margin = f64::MAX;
    for (i, name) in names.iter().enumerate() {
        let (b, g) = (&base[i], &got[i]);
        let mism = b.iter().zip(g).filter(|(x, y)| x != y).count() + if b.len() == g.len() { 0 } else { 1 };
        if mism > 0 {
            let first = b.iter().zip(g).position(|(x, y)| x != y).unwrap_or(usize::MAX);
            eprintln!("spec-mt {name}: first divergence at generated position {first} (of {})", b.len());
            if std::env::var("CHERRY_MT_DUMP").is_ok() {
                for (p, (x, y)) in b.iter().zip(g).enumerate().skip(first.saturating_sub(2)) {
                    if x != y {
                        eprintln!("  pos {p}: base {x} spec {y}");
                    }
                }
            }
        }
        let s = &bs[i];
        let spec = s.draft_n > 0;
        let acc = if s.draft_n > 0 { s.draft_accepted as f64 / s.draft_n as f64 } else { 0.0 };
        let acc3 = bs3[i].draft_accepted as f64 / bs3[i].draft_n.max(1) as f64;
        // fresh turns (A1 i=0, B1 i=2) attach cold: only the follow-up turns must show prefix reuse
        let reused_ok = i == 0 || i == 2 || s.reused_tokens > 0;
        let floor = (0.5 * acc3).max(0.15);
        let acc_ok = spec && (i == 0 || i == 2 || acc >= floor);
        if i != 0 && i != 2 && spec && acc3 > 0.0 {
            worst_margin = worst_margin.min(acc / acc3);
        }
        eprintln!("spec-mt {name}: reused {}/{}, generated {}, drafted {} accepted {} = {:.1}% (fresh-anchor {:.1}%), {mism} mismatches{}", s.reused_tokens, s.prompt_tokens, s.generated, s.draft_n, s.draft_accepted, 100.0 * acc, 100.0 * acc3, if reused_ok && acc_ok && mism == 0 { "" } else { " <-- FAILED" });
        fails += mism + if reused_ok { 0 } else { 1 } + if acc_ok { 0 } else { 1 };
    }
    anyhow::ensure!(fails == 0, "spec-mt FAILED: {fails} problems (worst resumed/fresh acceptance ratio {:.2}, floor 0.50)", worst_margin);
    eprintln!("spec-mt PASS: multi-turn streams bit-identical; every cached turn speculated (hot + snapshot resumes accepted >= 50 % of their own fresh-attach acceptance and >= 15 % absolute, worst ratio {:.2})", worst_margin);
    Ok(())
}

/// The scripted turn sequence of `spec_mt`, driven against a live worker (jobs strictly sequential = solo).
fn spec_mt_scenario(jtx: &std::sync::mpsc::Sender<bespoke_serve::server::Job>, toks: &[u32], steps: usize) -> Result<(Vec<Vec<u32>>, Vec<bespoke_serve::server::JobStats>)> {
    use bespoke_serve::sampler::SamplerParams;
    use bespoke_serve::server::{Job, JobStats};
    use std::sync::{Arc, Mutex};
    // one scripted turn: submit the job, collect its stream + stats (the worker admits it as a solo job)
    let run_turn = |name: &'static str, prompt: Vec<u32>| -> Result<(Vec<u32>, JobStats)> {
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<std::result::Result<u32, String>>();
        let stats: Arc<Mutex<Option<JobStats>>> = Arc::new(Mutex::new(None));
        let job = Job {
            prompt,
            params: SamplerParams { temperature: -1.0, ..Default::default() },
            max_tokens: steps,
            stop_ids: vec![],
            turn_start: None,
            prev_turn_start: None,
            out: tx,
            stats: stats.clone(),
            constraint: Mutex::new(None),
            n_probs: 0,
            probs: Arc::new(Mutex::new(vec![])),
            progress: None,
            images: vec![],
        };
        jtx.send(job).map_err(|_| anyhow::anyhow!("worker gone at {name}"))?;
        let mut gen = vec![];
        while let Some(v) = rx.blocking_recv() {
            match v {
                Ok(t) => gen.push(t),
                Err(err) => anyhow::bail!("{name}: turn failed: {err}"),
            }
        }
        let st = stats.lock().unwrap().clone().ok_or_else(|| anyhow::anyhow!("{name}: no stats"))?;
        anyhow::ensure!(gen.len() == steps, "{name}: generated {} of {steps} tokens", gen.len());
        Ok((gen, st))
    };
    let mut streams: Vec<Vec<u32>> = vec![];
    let mut stats: Vec<JobStats> = vec![];
    let p: usize = 300;
    // corpus regions: prompt A = [0, 300) (its continuation lands roughly in [300, 400)), turn suffixes and
    // conversation B live in [400, 2000) - disjoint, so no turn ever re-feeds tokens it already generated
    // (that made a turn trivially predictable and its acceptance meaningless)
    // A1: fresh conversation -> full-prompt speculation (as before L-014)
    { let (g, s) = run_turn("A1", toks[..p].to_vec())?; streams.push(g); stats.push(s); }
    // A2: continuation (history + response + new user tokens): the drafter is still hot on this sequence
    let mut p2 = toks[..p].to_vec();
    p2.extend(streams.iter().next().unwrap());
    p2.extend_from_slice(&toks[400..440]);
    { let (g, s) = run_turn("A2", p2.clone())?; streams.push(g); stats.push(s); }
    // B1: second conversation steals the drafter
    { let (g, s) = run_turn("B1", toks[1000..1000 + p].to_vec())?; streams.push(g); stats.push(s); }
    // A3: A continues after B drafted: restore A's end-of-turn snapshot
    let mut p3 = p2.clone();
    p3.extend(streams[1].iter().cloned());
    p3.extend_from_slice(&toks[500..540]);
    { let (g, s) = run_turn("A3", p3)?; streams.push(g); stats.push(s); }
    // A4: branch at the middle of A2's response: takeover rollback to A2's end-of-prompt checkpoint,
    // speculation resumes from the snapshot that checkpoint carries
    let mut p4 = p2.clone();
    p4.extend(streams[1].iter().take(steps / 2).cloned());
    p4.extend_from_slice(&toks[600..640]);
    { let (g, s) = run_turn("A4", p4)?; streams.push(g); stats.push(s); }
    // B2: B continues after A drafted: restore B's end-of-turn snapshot
    let mut pb2 = toks[1000..1000 + p].to_vec();
    pb2.extend(streams[2].iter().cloned());
    pb2.extend_from_slice(&toks[1400..1440]);
    { let (g, s) = run_turn("B2", pb2)?; streams.push(g); stats.push(s); }
    Ok((streams, stats))
}
