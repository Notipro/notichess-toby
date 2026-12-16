// SPDX-License-Identifier: AGPL-3.0-only

//! Network B through tract: body, policy heads, value head; CPU, Metal, CUDA.
//!
//! The three graphs of docs/CONTRACT.md ("Model files") are checked against
//! their sha256, prepared once at load (symbolic batch `B` and move count
//! `L`), tried on a dummy position, then run as they are: every output is the
//! graph's own, in the reference order; the host does the rest.
//!
//! On the processor the plans hold no thread pool: each pass installs one
//! for its own duration (tract's thread-local executor), B's by default, or
//! another count for the child batches (`body_on`, `value_on`), as the
//! reference changes torch's thread count around them. Same plans, same
//! numbers to the bit: tract splits a matrix product by output tiles, never
//! along a sum.

use std::fmt;
use std::fs::File;
use std::io::{ErrorKind, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use rayon::ThreadPoolBuilder;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use tract_onnx::prelude::multithread::{multithread_tract_scope, Executor};
use tract_onnx::prelude::*;

use crate::encoding::{CONTEXT, PLANES};

// The CUDA runtime registers itself with tract when its crate is linked
// (inventory) and nothing else of it is named: link it explicitly (Metal is
// named by the probe of `runtime`).
#[cfg(feature = "cuda")]
extern crate tract_cuda as _;

pub const BODY_FILE: &str = "toby2_b.body.onnx";
pub const POLICY_FILE: &str = "toby2_b.policy.onnx";
pub const VALUE_FILE: &str = "toby2_b.value.onnx";
pub const META_FILE: &str = "toby2_b.meta.json";
/// Width of a row of `fr`: the value features of a move, then both ratings.
pub const MOVE_FEATURES: usize = 31;
/// Width of `summ`, the Stockfish summary of a position.
pub const SUMMARY: usize = 6;
const SQUARES: usize = 64;
const WDL: usize = 3;
/// lc0's policy grid, which `idx` reads: 64 * 64 plain moves, then three
/// rows of promotions (`vocab::grid_index`).
const POLICY_GRID: i64 = 67 * 64;
/// Order of the W/D/L outputs (`wdl_order` of the meta).
const WDL_ORDER: [&str; WDL] = ["loss", "draw", "win"];
const HASH_CHUNK: usize = 1 << 20;

/// Where the graphs run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    Cpu,
    /// Apple GPU (cargo feature `metal`), probed at load.
    Metal,
    /// NVIDIA GPU (cargo feature `cuda`): CUDA 12.x, that is the driver and
    /// cudart, NVRTC, cuBLAS and cuDNN on the loader's path, and the
    /// toolkit's headers (`CUDA_HOME`), with which NVRTC compiles tract's
    /// kernels at the first load. A missing library is a `NetError::Runtime`;
    /// any other failure of tract-cuda's context (no device, a kernel that
    /// does not compile) stops the process.
    Cuda,
}

impl Device {
    /// tract's name of the runtime, also the cargo feature that compiles it in.
    fn runtime_name(self) -> &'static str {
        match self {
            Device::Cpu => "cpu",
            Device::Metal => "metal",
            Device::Cuda => "cuda",
        }
    }
}

impl fmt::Display for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.runtime_name())
    }
}

/// Fields of `toby2_b.meta.json` that the host needs.
#[derive(Clone, Debug, PartialEq)]
pub struct NetMeta {
    /// lc0 input format of the planes (`input_format_used`, the reference's
    /// `int(meta["lc0_input_format"])`).
    pub lc0_input_format: u32,
    /// Width of a token (E).
    pub embedding: usize,
    /// Value-feature option of the network (`C`, `Cmd` or `none`).
    pub option: String,
    /// The `.pt` the graphs come from, and its sha256 (the dump's label).
    pub source_file: String,
    pub source_sha256: String,
}

/// What `Net::load` reads of the meta file.
#[derive(Deserialize)]
struct MetaFile {
    input_format_used: u32,
    #[serde(rename = "E")]
    embedding: usize,
    option: String,
    source_file: String,
    source_sha256: String,
    /// Value features of a move, Stockfish summary, context inputs, side
    /// inputs (the reference's `T2.NF`, `T2.NS`, `extra_lin.in_features`,
    /// `T2.NSIDE`).
    #[serde(rename = "NF")]
    move_values: usize,
    #[serde(rename = "NS")]
    summary: usize,
    #[serde(rename = "NX")]
    context: usize,
    #[serde(rename = "NSIDE")]
    side: usize,
    wdl_order: Vec<String>,
    onnx: OnnxMeta,
}

#[derive(Deserialize)]
struct OnnxMeta {
    graphs: Graphs,
}

#[derive(Deserialize)]
struct Graphs {
    body: GraphMeta,
    policy: GraphMeta,
    value: GraphMeta,
}

#[derive(Deserialize)]
struct GraphMeta {
    sha256: String,
}

/// Body output, `[batch, 64, E]`.
#[derive(Clone, Debug)]
pub struct Tokens {
    batch: usize,
    embedding: usize,
    data: Vec<f32>,
}

impl Tokens {
    pub fn batch(&self) -> usize {
        self.batch
    }

    pub fn embedding(&self) -> usize {
        self.embedding
    }

    /// Row-major `[batch, 64, E]` values.
    pub fn data(&self) -> &[f32] {
        &self.data
    }
}

/// Outputs of the policy graph for one position, in the reference order.
#[derive(Clone, Debug, PartialEq)]
pub struct PolicyOut {
    pub logits: Vec<f32>,
    pub wdl: [f32; 3],
}

/// Messages name files, never the folder: they end up in the GUI's logs, and
/// a full path holds the user's name.
#[derive(Debug)]
pub enum NetError {
    /// A model file is missing or cannot be read.
    File { file: String, reason: String },
    /// A graph's sha256 differs from its `.sha256` file or from the meta.
    Checksum {
        file: String,
        found: String,
        expected: String,
    },
    /// A meta file lacks a field, is not JSON, or its sizes are not the port's.
    Meta { file: String, reason: String },
    /// tract cannot read, prepare or try a graph.
    Graph { file: String, reason: String },
    /// The device's runtime is not compiled in, or not usable here.
    Runtime { device: Device, reason: String },
    /// Inputs of the wrong size.
    Input { reason: String },
    /// A pass failed.
    Run { reason: String },
}

impl fmt::Display for NetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NetError::File { file, reason } => write!(f, "{file}: {reason}"),
            NetError::Checksum {
                file,
                found,
                expected,
            } => write!(f, "{file}: sha256 {found}, expected {expected}"),
            NetError::Meta { file, reason } => write!(f, "{file}: {reason}"),
            NetError::Graph { file, reason } => write!(f, "{file}: {reason}"),
            NetError::Runtime { device, reason } => {
                write!(f, "{device} runtime unavailable: {reason}")
            }
            NetError::Input { reason } => write!(f, "network input: {reason}"),
            NetError::Run { reason } => write!(f, "network pass: {reason}"),
        }
    }
}

impl std::error::Error for NetError {}

/// Network B, shared between threads (`Send + Sync`).
pub struct Net {
    meta: NetMeta,
    /// The models folder, hidden from the messages.
    dir: PathBuf,
    /// B's threads on the processor, at most the machine's.
    threads: usize,
    /// The level model's plan options: B's pool (`run_options`).
    options: RunOptions,
    pools: Pools,
    body: Box<dyn Runnable>,
    policy: Box<dyn Runnable>,
    value: Box<dyn Runnable>,
}

/// The meta only: a plan prints its whole graph, and the folder names the user.
impl fmt::Debug for Net {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Net")
            .field("meta", &self.meta)
            .finish_non_exhaustive()
    }
}

impl Net {
    /// Reads the three graphs and the meta from `dir`, checks their sha256.
    /// `threads`: threads of the matrix products on the CPU (0 or 1: one, at
    /// most the machine's) for every pass not given its own count; a GPU
    /// ignores it.
    pub fn load(dir: &Path, device: Device, threads: usize) -> Result<Net, NetError> {
        let runtime = runtime(device, dir)?;
        let meta = read_meta(dir)?;
        check_sizes(&meta)?;
        let graphs = &meta.onnx.graphs;
        for (file, expected) in [
            (BODY_FILE, &graphs.body.sha256),
            (POLICY_FILE, &graphs.policy.sha256),
            (VALUE_FILE, &graphs.value.sha256),
        ] {
            check_sha256(dir, file, expected)?;
        }
        let pools = Pools::new(device, threads);
        let threads = pools.cap(threads).max(1);
        // The level model's plan keeps an executor: B's pool.
        let options = RunOptions {
            executor: pools.executor(threads),
            ..RunOptions::default()
        };
        let e = meta.embedding;
        let (f32_, i64_) = (DatumType::F32, DatumType::I64);
        // Without a pool of their own: each pass installs its pool (`run_on`).
        let load_graph = |file: &str, inputs: &[(&str, DatumType, String)]| {
            prepare(dir, file, inputs, runtime, &RunOptions::default())
        };
        let body = load_graph(
            BODY_FILE,
            &[
                ("planes", f32_, format!("B,{PLANES},8,8")),
                ("extra", f32_, format!("B,{CONTEXT}")),
            ],
        )?;
        let policy = load_graph(
            POLICY_FILE,
            &[
                ("x", f32_, format!("1,{SQUARES},{e}")),
                ("idx", i64_, "L".into()),
                ("sqf", i64_, "L".into()),
                ("sqt", i64_, "L".into()),
                ("fr", f32_, format!("L,{MOVE_FEATURES}")),
                ("summ", f32_, format!("1,{SUMMARY}")),
            ],
        )?;
        let value = load_graph(
            VALUE_FILE,
            &[
                ("x", f32_, format!("B,{SQUARES},{e}")),
                ("summ", f32_, format!("B,{SUMMARY}")),
            ],
        )?;
        let net = Net {
            meta: NetMeta {
                lc0_input_format: meta.input_format_used,
                embedding: e,
                option: meta.option,
                source_file: meta.source_file,
                source_sha256: meta.source_sha256,
            },
            dir: dir.to_path_buf(),
            threads,
            options,
            pools,
            body,
            policy,
            value,
        };
        net.trial()?;
        Ok(net)
    }

    pub fn meta(&self) -> &NetMeta {
        &self.meta
    }

    /// The level model's plan options: on the CPU, B's pool, which that plan
    /// installs itself (B's own plans hold none: `on_threads`).
    pub(crate) fn run_options(&self) -> &RunOptions {
        &self.options
    }

    /// B's threads on the processor (at most the machine's).
    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Thread counts of the processor pools made so far, each read from its
    /// pool: B's (more than one thread), then one per count asked for.
    pub fn pools(&self) -> Vec<usize> {
        self.pools.counts()
    }

    /// Makes the processor pool of `threads` threads now (the child batches',
    /// at load): no pass waits for it.
    pub fn prepare_pool(&self, threads: usize) {
        self.pools.executor(threads);
    }

    /// `f` on `threads` threads of the processor (a GPU ignores it).
    pub fn on_threads<R>(&self, threads: usize, f: impl FnOnce() -> R) -> R {
        self.pools.on_threads(threads, f)
    }

    /// One pass of `plan` on `threads` threads of the processor.
    fn run_on(
        &self,
        plan: &dyn Runnable,
        inputs: TVec<TValue>,
        threads: usize,
    ) -> Result<TVec<TValue>, NetError> {
        self.on_threads(threads, || run(plan, inputs, &self.dir))
    }

    /// `planes`: batch * 112 * 64, `extra`: batch * 36.
    pub fn body(&self, planes: &[f32], extra: &[f32], batch: usize) -> Result<Tokens, NetError> {
        self.body_on(planes, extra, batch, self.threads)
    }

    /// `body` on `threads` threads of the processor (a GPU ignores it).
    pub fn body_on(
        &self,
        planes: &[f32],
        extra: &[f32],
        batch: usize,
        threads: usize,
    ) -> Result<Tokens, NetError> {
        let embedding = self.meta.embedding;
        let sizes = batch > 0
            && Some(planes.len()) == batch.checked_mul(PLANES * SQUARES)
            && Some(extra.len()) == batch.checked_mul(CONTEXT);
        let out_len = batch
            .checked_mul(SQUARES)
            .and_then(|n| n.checked_mul(embedding))
            .filter(|_| sizes);
        let Some(out_len) = out_len else {
            return Err(NetError::Input {
                reason: format!(
                    "body: batch {batch}, {} plane values, {} context values",
                    planes.len(),
                    extra.len()
                ),
            });
        };
        let mut planes = tensor(&[batch, PLANES, 8, 8], planes)?;
        let mut extra = tensor(&[batch, CONTEXT], extra)?;
        let half = half_body();
        if half {
            planes = to_half(planes)?;
            extra = to_half(extra)?;
        }
        let mut out = self.run_on(&*self.body, tvec![planes, extra], threads)?;
        if half {
            out[0] = out[0]
                .cast_to::<f32>()
                .map(|c| c.into_owned().into_tvalue())
                .map_err(|e| NetError::Run {
                    reason: e.to_string(),
                })?;
        }
        let data = floats(&out, 0, out_len)?;
        Ok(Tokens {
            batch,
            embedding,
            data,
        })
    }

    /// Heads of position `index` of `tokens`; `fr`: idx.len() * 31.
    #[allow(clippy::too_many_arguments)]
    pub fn policy(
        &self,
        tokens: &Tokens,
        index: usize,
        idx: &[i64],
        sqf: &[i64],
        sqt: &[i64],
        fr: &[f32],
        summ: &[f32; 6],
    ) -> Result<PolicyOut, NetError> {
        let l = idx.len();
        if l == 0
            || sqf.len() != l
            || sqt.len() != l
            || Some(fr.len()) != l.checked_mul(MOVE_FEATURES)
            || index >= tokens.batch
        {
            return Err(NetError::Input {
                reason: format!(
                    "policy: position {index} of {}, {l} idx, {} sqf, {} sqt, {} fr values",
                    tokens.batch,
                    sqf.len(),
                    sqt.len(),
                    fr.len()
                ),
            });
        }
        // tract's Gather stops the process on an index outside its axis and
        // reads a negative one from the end.
        if let Some(bad) = idx.iter().find(|i| !(0..POLICY_GRID).contains(*i)) {
            return Err(NetError::Input {
                reason: format!("policy: idx {bad} outside 0..{POLICY_GRID}"),
            });
        }
        if let Some(bad) = sqf
            .iter()
            .chain(sqt)
            .find(|s| !(0..SQUARES as i64).contains(*s))
        {
            return Err(NetError::Input {
                reason: format!("policy: square {bad} outside 0..{SQUARES}"),
            });
        }
        let width = SQUARES * tokens.embedding;
        let x = &tokens.data[index * width..(index + 1) * width];
        let out = self.run_on(
            &*self.policy,
            tvec![
                tensor(&[1, SQUARES, tokens.embedding], x)?,
                tensor(&[l], idx)?,
                tensor(&[l], sqf)?,
                tensor(&[l], sqt)?,
                tensor(&[l, MOVE_FEATURES], fr)?,
                tensor(&[1, SUMMARY], summ)?,
            ],
            self.threads,
        )?;
        let logits = floats(&out, 0, l)?;
        let w = floats(&out, 1, WDL)?;
        Ok(PolicyOut {
            logits,
            wdl: [w[0], w[1], w[2]],
        })
    }

    /// Value head on every position of `tokens`; `summ`: batch * 6.
    pub fn value(&self, tokens: &Tokens, summ: &[f32]) -> Result<Vec<[f32; 3]>, NetError> {
        self.value_on(tokens, summ, self.threads)
    }

    /// `value` on `threads` threads of the processor (a GPU ignores it).
    pub fn value_on(
        &self,
        tokens: &Tokens,
        summ: &[f32],
        threads: usize,
    ) -> Result<Vec<[f32; 3]>, NetError> {
        let batch = tokens.batch;
        if Some(summ.len()) != batch.checked_mul(SUMMARY) {
            return Err(NetError::Input {
                reason: format!("value: batch {batch}, {} summary values", summ.len()),
            });
        }
        let out = self.run_on(
            &*self.value,
            tvec![
                tensor(&[batch, SQUARES, tokens.embedding], &tokens.data)?,
                tensor(&[batch, SUMMARY], summ)?,
            ],
            threads,
        )?;
        let w = floats(&out, 0, batch * WDL)?;
        Ok(w.chunks_exact(WDL).map(|c| [c[0], c[1], c[2]]).collect())
    }

    /// One pass of each graph on a dummy position: a wrong graph fails at
    /// load (`isready`), not at the first `go`; a GPU compiles its kernels.
    fn trial(&self) -> Result<(), NetError> {
        let graph = |file: &'static str| {
            move |e: NetError| NetError::Graph {
                file: file.to_string(),
                reason: e.to_string(),
            }
        };
        let tokens = self
            .body(&[0.0; PLANES * SQUARES], &[0.0; CONTEXT], 1)
            .map_err(graph(BODY_FILE))?;
        self.policy(
            &tokens,
            0,
            &[0],
            &[0],
            &[0],
            &[0.0; MOVE_FEATURES],
            &[0.0; SUMMARY],
        )
        .map_err(graph(POLICY_FILE))?;
        self.value(&tokens, &[0.0; SUMMARY])
            .map_err(graph(VALUE_FILE))?;
        Ok(())
    }
}

/// The processor pools of the passes, by thread count: B's made at load,
/// the others at their first use (`Net::prepare_pool`), then kept.
struct Pools {
    /// False on a GPU: a pass installs no pool.
    cpu: bool,
    /// The machine's threads, read once (cgroups); B's own on a GPU.
    cores: usize,
    made: Mutex<Vec<(usize, Executor)>>,
}

/// Whether a pool that could not start was said (stderr, once per process).
static POOL_FAILURE_SAID: AtomicBool = AtomicBool::new(false);

impl Pools {
    fn new(device: Device, threads: usize) -> Pools {
        let cpu = device == Device::Cpu;
        // Unknown: no cap.
        let cores = if cpu {
            std::thread::available_parallelism().map_or(usize::MAX, |n| n.get())
        } else {
            threads
        };
        Pools {
            cpu,
            cores,
            made: Mutex::new(Vec::new()),
        }
    }

    /// `threads`, at most the machine's.
    fn cap(&self, threads: usize) -> usize {
        threads.min(self.cores)
    }

    /// `f` with the executor of `threads` threads installed (tract's
    /// thread-local one, read by every op of a plan that holds none).
    fn on_threads<R>(&self, threads: usize, f: impl FnOnce() -> R) -> R {
        match self.executor(threads) {
            Some(pool) => multithread_tract_scope(pool, f),
            None => f(),
        }
    }

    /// None on a GPU, else one thread, or the pool of that count.
    fn executor(&self, threads: usize) -> Option<Executor> {
        if !self.cpu {
            return None;
        }
        let threads = self.cap(threads);
        if threads <= 1 {
            return Some(Executor::SingleThread);
        }
        Some(self.find(threads).unwrap_or_else(|| self.make(threads)))
    }

    fn find(&self, threads: usize) -> Option<Executor> {
        let made = self.made.lock().unwrap_or_else(PoisonError::into_inner);
        made.iter()
            .find(|(n, _)| *n == threads)
            .map(|(_, pool)| pool.clone())
    }

    /// Starts a pool of `threads` threads, outside the lock. One that cannot
    /// start gives the first pool made (B's, same numbers, slower), else one
    /// thread, said once: tract's own constructor would stop the process.
    fn make(&self, threads: usize) -> Executor {
        let built = ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(move |i| format!("toby-net-{threads}-{i}"))
            .build();
        let mut made = self.made.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((_, pool)) = made.iter().find(|(n, _)| *n == threads) {
            return pool.clone();
        }
        let pool = match built {
            Ok(pool) => Executor::MultiThread(Arc::new(pool)),
            Err(e) => {
                let fallback = made.first().map(|(_, pool)| pool.clone());
                if !POOL_FAILURE_SAID.swap(true, Ordering::SeqCst) {
                    eprintln!(
                        "toby: {threads} network threads could not start ({e}): fewer are used"
                    );
                }
                fallback.unwrap_or(Executor::SingleThread)
            }
        };
        made.push((threads, pool.clone()));
        pool
    }

    /// Thread counts of the pools made, each read from its pool.
    fn counts(&self) -> Vec<usize> {
        let made = self.made.lock().unwrap_or_else(PoisonError::into_inner);
        made.iter()
            .map(|(_, pool)| match pool {
                Executor::MultiThread(p) => p.current_num_threads(),
                _ => 1,
            })
            .collect()
    }
}

/// tract's runtime for `device`; the GPU ones exist only with their feature.
/// `dir`: the models folder, hidden from the messages.
pub(crate) fn runtime(device: Device, dir: &Path) -> Result<&'static dyn Runtime, NetError> {
    let name = device.runtime_name();
    let unavailable = |reason: String| NetError::Runtime { device, reason };
    let rt = runtime_for_name(name)
        .map_err(|e| unavailable(tract_reason(&e, dir)))?
        .ok_or_else(|| unavailable(format!("not compiled in (cargo feature `{name}`)")))?;
    // tract-metal's context stops the process without a Metal device: try
    // one here, for an error instead.
    #[cfg(feature = "metal")]
    if device == Device::Metal {
        tract_metal::MetalContext::new().map_err(|e| unavailable(tract_reason(&e, dir)))?;
    }
    Ok(rt)
}

fn read_meta(dir: &Path) -> Result<MetaFile, NetError> {
    let text = std::fs::read_to_string(dir.join(META_FILE)).map_err(|e| NetError::File {
        file: META_FILE.to_string(),
        reason: e.to_string(),
    })?;
    serde_json::from_str(&text).map_err(|e| NetError::Meta {
        file: META_FILE.to_string(),
        reason: e.to_string(),
    })
}

/// The meta's sizes against the port's. A row of `fr` is the move's value
/// features, then both rating RBFs: `extra` without the side inputs.
fn check_sizes(meta: &MetaFile) -> Result<(), NetError> {
    let wrong = |reason: String| {
        Err(NetError::Meta {
            file: META_FILE.to_string(),
            reason,
        })
    };
    let fr = meta
        .move_values
        .checked_add(meta.context)
        .and_then(|n| n.checked_sub(meta.side));
    for (what, found, port) in [
        ("NF + NX - NSIDE", fr, MOVE_FEATURES),
        ("NS", Some(meta.summary), SUMMARY),
        ("NX", Some(meta.context), CONTEXT),
    ] {
        if found != Some(port) {
            return wrong(format!("{what} is {found:?}, the port reads {port}"));
        }
    }
    if meta.wdl_order.iter().map(String::as_str).ne(WDL_ORDER) {
        return wrong(format!(
            "wdl_order {:?}, the port reads {WDL_ORDER:?}",
            meta.wdl_order
        ));
    }
    Ok(())
}

/// `file`'s sha256 against its `.sha256` file (`<hex>  <name>`) and the meta.
pub(crate) fn check_sha256(dir: &Path, file: &str, in_meta: &str) -> Result<(), NetError> {
    let sum_file = format!("{file}.sha256");
    let unreadable = |name: &str| {
        let name = name.to_string();
        move |e: std::io::Error| NetError::File {
            file: name,
            reason: e.to_string(),
        }
    };
    let text = std::fs::read_to_string(dir.join(&sum_file)).map_err(unreadable(&sum_file))?;
    let found = sha256_hex(&dir.join(file)).map_err(unreadable(file))?;
    let listed = text.split_whitespace().next().unwrap_or_default();
    for expected in [listed, in_meta] {
        if !found.eq_ignore_ascii_case(expected) {
            return Err(NetError::Checksum {
                file: file.to_string(),
                found,
                expected: expected.to_string(),
            });
        }
    }
    Ok(())
}

fn sha256_hex(path: &Path) -> std::io::Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; HASH_CHUNK];
    loop {
        match file.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => hasher.update(&buf[..n]),
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

/// The graph `file` of `dir` with the contract's inputs (`(name, type,
/// "dims")`, dims comma-separated, symbols by name), decluttered, then
/// prepared by `runtime` (the CPU runtime optimizes it).
pub(crate) fn prepare(
    dir: &Path,
    file: &str,
    inputs: &[(&str, DatumType, String)],
    runtime: &dyn Runtime,
    options: &RunOptions,
) -> Result<Box<dyn Runnable>, NetError> {
    prepare_graph(&dir.join(file), inputs, runtime, options).map_err(|e| NetError::Graph {
        file: file.to_string(),
        reason: tract_reason(&e, dir),
    })
}

fn prepare_graph(
    path: &Path,
    inputs: &[(&str, DatumType, String)],
    runtime: &dyn Runtime,
    options: &RunOptions,
) -> TractResult<Box<dyn Runnable>> {
    let mut model = tract_onnx::onnx().model_for_path(path)?;
    let names: Vec<&str> = model
        .inputs
        .iter()
        .map(|o| model.node(o.node).name.as_str())
        .collect();
    let expected: Vec<&str> = inputs.iter().map(|(name, _, _)| *name).collect();
    if names != expected {
        return Err(TractError::msg(format!(
            "inputs {names:?}, expected {expected:?}"
        )));
    }
    for (ix, (_, dt, dims)) in inputs.iter().enumerate() {
        let shape = dims
            .split(',')
            .map(|d| model.symbols.parse_tdim(d))
            .collect::<TractResult<TVec<TDim>>>()?;
        model = model.with_input_fact(ix, TypedFact::dt_shape(*dt, shape).into())?;
    }
    let mut typed = model.into_typed()?.into_decluttered()?;
    // EXPERIMENT: the graph in half precision (body only).
    if half_body() && path.file_name().is_some_and(|f| f == BODY_FILE) {
        use tract_onnx::tract_core::floats::FloatPrecisionTranslator;
        use tract_onnx::tract_core::transform::ModelTransform;
        // 2: the operations that lose the most in half precision stay in f32.
        let careful = std::env::var("TOBYX_F16").is_ok_and(|v| v == "2");
        FloatPrecisionTranslator::with_filter(DatumType::F32, DatumType::F16, move |n| {
            let name = n.op.name().to_lowercase();
            !(careful
                && ["softmax", "reduce", "square", "rsqrt", "sqrt", "recip", "div", "pow", "exp", "ln", "tanh"]
                    .iter()
                    .any(|w| name.contains(w)))
        })
        .transform(&mut typed)?;
        typed = typed.into_decluttered()?;
    }
    #[cfg(feature = "metal")]
    if let Ok(kind) = std::env::var("TOBYX_GEMM") {
        use tract_metal::MetalGemmImplKind as K;
        use tract_onnx::tract_core::transform::ModelTransform;
        let gemm_impl = match kind.as_str() {
            "mlx" => Some(K::Mlx),
            "mfa" => Some(K::Mfa),
            "mpp" => Some(K::Mpp),
            _ => Some(K::Ggml),
        };
        if std::env::var_os("TOBYX_OPS").is_some() {
            let mut names = std::collections::BTreeMap::new();
            for n in typed.nodes() {
                *names.entry(n.op.name().to_string()).or_insert(0) += 1;
            }
            eprintln!("{names:?}");
        }
        tract_metal::MetalTransform { gemm_impl }.transform(&mut typed)?;
        let typed = typed.into_optimized()?;
        let options = RunOptions {
            skip_order_opt_ram: true,
            ..options.clone()
        };
        return Ok(Box::new(Arc::new(TypedSimplePlan::build(typed, &options)?)));
    }
    runtime.prepare_with_options(typed, options)
}

/// EXPERIMENT switch.
fn half_body() -> bool {
    std::env::var_os("TOBYX_F16").is_some()
}

fn to_half(t: TValue) -> Result<TValue, NetError> {
    t.cast_to::<f16>()
        .map(|c| c.into_owned().into_tvalue())
        .map_err(|e| NetError::Input {
            reason: e.to_string(),
        })
}

pub(crate) fn tensor<T: Datum + Copy>(shape: &[usize], data: &[T]) -> Result<TValue, NetError> {
    Tensor::from_shape(shape, data)
        .map(IntoTValue::into_tvalue)
        .map_err(|_| NetError::Input {
            reason: format!("{} values for the shape {shape:?}", data.len()),
        })
}

/// One pass of `plan`; `dir`: the models folder, hidden from the messages.
pub(crate) fn run(
    plan: &dyn Runnable,
    inputs: TVec<TValue>,
    dir: &Path,
) -> Result<TVec<TValue>, NetError> {
    plan.run(inputs).map_err(|e| NetError::Run {
        reason: tract_reason(&e, dir),
    })
}

/// Output `ix` as f32 values, `len` of them.
pub(crate) fn floats(out: &[TValue], ix: usize, len: usize) -> Result<Vec<f32>, NetError> {
    let fail = |reason: String| NetError::Run { reason };
    let t = out
        .get(ix)
        .ok_or_else(|| fail(format!("output {ix} missing")))?;
    let v: Vec<f32> = t
        .to_plain_array_view::<f32>()
        .map_err(|_| fail(format!("output {ix}: not f32 values on the host")))?
        .iter()
        .copied()
        .collect();
    if v.len() != len {
        return Err(fail(format!(
            "output {ix}: {} values, expected {len}",
            v.len()
        )));
    }
    Ok(v)
}

/// A tract error as a message, through `hide_paths`.
fn tract_reason(err: &TractError, dir: &Path) -> String {
    hide_paths(&format!("{err:#}"), dir)
}

/// `text` without the models folder `dir` (`<models>`) nor the home folder
/// (`~`). Every message that comes from tract goes through it: messages end
/// up in the GUI's logs, and a full path names the user (tract-cuda names its
/// kernel cache, `~/.cache/tract/...`).
pub(crate) fn hide_paths(text: &str, dir: &Path) -> String {
    hide(text, dir, std::env::home_dir().as_deref())
}

/// `dir` first (it is often under `home`). Each is hidden in every form a
/// message can carry: raw, escaped (`{:?}` doubles the Windows backslashes,
/// which is how tract writes a path), and with `/` separators.
fn hide(text: &str, dir: &Path, home: Option<&Path>) -> String {
    let mut out = text.to_string();
    for (path, label) in [(Some(dir), "<models>"), (home, "~")] {
        // A root or relative-dot folder names nobody and would match everywhere.
        let Some(path) = path.filter(|p| p.file_name().is_some()) else {
            continue;
        };
        let raw = path.to_string_lossy();
        let mut forms: Vec<String> = Vec::new();
        for form in [raw.to_string(), raw.replace('\\', "/")] {
            let escaped = format!("{form:?}");
            forms.push(escaped[1..escaped.len() - 1].to_string());
            forms.push(form);
        }
        // Longest first, so a form that contains another is not left half hidden.
        forms.sort_by_key(|f| std::cmp::Reverse(f.len()));
        for form in forms {
            out = out.replace(&form, label);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_of_known_input() {
        let dir = std::env::temp_dir().join(format!("toby-net-sha-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("abc");
        std::fs::write(&path, b"abc").unwrap();
        assert_eq!(
            sha256_hex(&path).unwrap(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn hide_removes_the_folders() {
        let (dir, home) = (
            Path::new("/home/someone/models"),
            Path::new("/home/someone"),
        );
        let text = "Opening \"/home/someone/models/toby2_b.body.onnx\": /home/someone/.cache";
        assert_eq!(
            hide(text, dir, Some(home)),
            "Opening \"<models>/toby2_b.body.onnx\": ~/.cache"
        );
        let windows = format!("{:?}", r"C:\Users\someone\models\a.onnx");
        assert_eq!(
            hide(&windows, Path::new(r"C:\Users\someone\models"), None),
            format!("{:?}", r"<models>\a.onnx")
        );
        assert_eq!(hide("a.b", Path::new("."), Some(Path::new("/"))), "a.b");
    }

    /// Inside `on_threads(n)` tract's ops see n threads (at most the
    /// machine's); on a GPU nothing is installed.
    #[test]
    fn on_threads_installs_that_many() {
        use tract_onnx::prelude::multithread::current_executor_threads;
        let pools = Pools::new(Device::Cpu, 2);
        for n in [1, 2, 3, 6] {
            let want = pools.cap(n).max(1);
            assert_eq!(pools.on_threads(n, current_executor_threads), want, "{n}");
        }
        let gpu = Pools::new(Device::Cuda, 2);
        let outside = current_executor_threads();
        assert_eq!(gpu.on_threads(6, current_executor_threads), outside);
        assert!(gpu.counts().is_empty());
    }

    /// B's three plans hold no executor: tract would install a plan's own
    /// inside `on_threads`'s, and it would win. The level model's keeps B's.
    #[test]
    fn plans_hold_no_executor() {
        let dir = std::env::var_os("TOBY_MODELS").map(PathBuf::from);
        let Some(dir) = dir.filter(|d| d.join(META_FILE).exists()) else {
            let require = std::env::var("TOBY_REQUIRE_MODEL").as_deref() == Ok("1");
            assert!(!require, "TOBY_MODELS holds no {META_FILE}");
            eprintln!("skipped: TOBY_MODELS not set");
            return;
        };
        let net = Net::load(&dir, Device::Cpu, 2).expect("network");
        for (file, plan) in [
            (BODY_FILE, &net.body),
            (POLICY_FILE, &net.policy),
            (VALUE_FILE, &net.value),
        ] {
            assert!(
                format!("{plan:?}").contains("executor: None"),
                "{file}: the plan holds an executor"
            );
        }
        assert!(net.run_options().executor.is_some());
    }

    /// Every form a Windows path takes in a message: raw, escaped (tract's
    /// `{:?}`), `/` separators, mixed separators, canonical `\\?\` prefix.
    #[test]
    fn hide_handles_every_windows_form() {
        let dir = Path::new(r"C:\Users\someone\AppData\Local\Temp\toby-net-hide-1");
        let home = Path::new(r"C:\Users\someone");
        let forms = [
            r"C:\Users\someone\AppData\Local\Temp\toby-net-hide-1\m.onnx",
            r"C:\\Users\\someone\\AppData\\Local\\Temp\\toby-net-hide-1\\m.onnx",
            "C:/Users/someone/AppData/Local/Temp/toby-net-hide-1/m.onnx",
            r"C:\Users\someone\AppData\Local\Temp\toby-net-hide-1/m.onnx",
            r"\\?\C:\Users\someone\AppData\Local\Temp\toby-net-hide-1\m.onnx",
            r"\\\\?\\C:\\Users\\someone\\AppData\\Local\\Temp\\toby-net-hide-1\\m.onnx",
        ];
        for form in forms {
            let out = hide(&format!("Opening \"{form}\""), dir, Some(home));
            assert!(!out.contains("someone"), "{form} -> {out}");
            assert!(out.contains("m.onnx"), "{out}");
        }
        // The home alone, escaped or with `/`.
        let out = hide(
            r"C:\\Users\\someone\\x and C:/Users/someone/y",
            dir,
            Some(home),
        );
        assert!(!out.contains("someone"), "{out}");
    }

    /// A real tract message names the file it cannot open; the error keeps
    /// the file's name, not the folder nor the user.
    #[test]
    fn tract_messages_hide_the_folder() {
        let dir = std::env::temp_dir().join(format!("toby-net-hide-{}", std::process::id()));
        let folder = dir.to_string_lossy().into_owned();
        let escaped = format!("{folder:?}");
        let user = std::env::var("USERNAME")
            .or_else(|_| std::env::var("USER"))
            .ok()
            .filter(|u| u.len() > 2);
        let raw = tract_onnx::onnx()
            .model_for_path(dir.join("missing.onnx"))
            .expect_err("no such graph");
        let raw = format!("{raw:#}");
        // tract writes the path with `{:?}`: backslashes doubled on Windows.
        assert!(
            raw.contains(&folder) || raw.contains(&escaped[1..escaped.len() - 1]),
            "tract no longer names the path: this test proves nothing: {raw}"
        );
        let rt = runtime(Device::Cpu, &dir).expect("cpu runtime");
        let err = prepare(&dir, "missing.onnx", &[], rt, &RunOptions::default())
            .expect_err("no such graph");
        let text = err.to_string();
        let slashed = folder.replace('\\', "/");
        let escaped = escaped[1..escaped.len() - 1].to_string();
        for form in [&folder, &escaped, &slashed] {
            assert!(!text.contains(form.as_str()), "raw: {raw}\nhidden: {text}");
        }
        if let Some(user) = user {
            assert!(
                !text.contains(&user),
                "user leaks.\nraw: {raw}\nhidden: {text}"
            );
        }
        assert!(
            text.contains("<models>") && text.contains("missing.onnx"),
            "{text}"
        );
    }
}
