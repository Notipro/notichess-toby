// SPDX-License-Identifier: AGPL-3.0-only

//! Network B through tract: body, policy heads, value head; CPU, Metal, CUDA.
//!
//! The three graphs of docs/CONTRACT.md ("Model files") are checked against
//! their sha256, prepared once at load (symbolic batch `B` and move count
//! `L`), tried on a dummy position, then run as they are: every output is the
//! graph's own, in the reference order; the host does the rest.

use std::fmt;
use std::fs::File;
use std::io::{ErrorKind, Read};
use std::path::Path;

use serde::Deserialize;
use sha2::{Digest, Sha256};
use tract_onnx::prelude::multithread::Executor;
use tract_onnx::prelude::*;

use crate::encoding::{CONTEXT, PLANES};

// The GPU runtimes register themselves with tract when their crate is linked
// (inventory) and nothing else of them is named: link them explicitly.
#[cfg(feature = "cuda")]
extern crate tract_cuda as _;
#[cfg(feature = "metal")]
extern crate tract_metal as _;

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
const HASH_CHUNK: usize = 1 << 20;

/// Where the graphs run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    Cpu,
    Metal,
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
    /// The meta file lacks a field or is not JSON.
    Meta { reason: String },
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
            NetError::Meta { reason } => write!(f, "{META_FILE}: {reason}"),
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
#[derive(Debug)]
pub struct Net {
    meta: NetMeta,
    body: Box<dyn Runnable>,
    policy: Box<dyn Runnable>,
    value: Box<dyn Runnable>,
}

impl Net {
    /// Reads the three graphs and the meta from `dir`, checks their sha256.
    /// `threads`: threads of the matrix products on the CPU (0 or 1: one).
    pub fn load(dir: &Path, device: Device, threads: usize) -> Result<Net, NetError> {
        let runtime = runtime(device)?;
        let meta = read_meta(dir)?;
        let graphs = &meta.onnx.graphs;
        for (file, expected) in [
            (BODY_FILE, &graphs.body.sha256),
            (POLICY_FILE, &graphs.policy.sha256),
            (VALUE_FILE, &graphs.value.sha256),
        ] {
            check_sha256(dir, file, expected)?;
        }
        let executor = if threads > 1 {
            Executor::multithread(threads)
        } else {
            Executor::SingleThread
        };
        let options = RunOptions {
            executor: Some(executor),
            ..RunOptions::default()
        };
        let e = meta.embedding;
        let (f32_, i64_) = (DatumType::F32, DatumType::I64);
        let load_graph = |file: &str, inputs: &[(&str, DatumType, String)]| {
            prepare(&dir.join(file), inputs, runtime, &options).map_err(|err| NetError::Graph {
                file: file.to_string(),
                reason: hide_dir(&format!("{err:#}"), dir),
            })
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

    /// `planes`: batch * 112 * 64, `extra`: batch * 36.
    pub fn body(&self, planes: &[f32], extra: &[f32], batch: usize) -> Result<Tokens, NetError> {
        if batch == 0 || planes.len() != batch * PLANES * SQUARES || extra.len() != batch * CONTEXT
        {
            return Err(NetError::Input {
                reason: format!(
                    "body: batch {batch}, {} plane values, {} context values",
                    planes.len(),
                    extra.len()
                ),
            });
        }
        let out = run(
            &*self.body,
            tvec![
                tensor(&[batch, PLANES, 8, 8], planes)?,
                tensor(&[batch, CONTEXT], extra)?,
            ],
        )?;
        let embedding = self.meta.embedding;
        let data = floats(&out, 0, batch * SQUARES * embedding)?;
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
            || fr.len() != l * MOVE_FEATURES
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
        let width = SQUARES * tokens.embedding;
        let x = &tokens.data[index * width..(index + 1) * width];
        let out = run(
            &*self.policy,
            tvec![
                tensor(&[1, SQUARES, tokens.embedding], x)?,
                tensor(&[l], idx)?,
                tensor(&[l], sqf)?,
                tensor(&[l], sqt)?,
                tensor(&[l, MOVE_FEATURES], fr)?,
                tensor(&[1, SUMMARY], summ)?,
            ],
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
        let batch = tokens.batch;
        if summ.len() != batch * SUMMARY {
            return Err(NetError::Input {
                reason: format!("value: batch {batch}, {} summary values", summ.len()),
            });
        }
        let out = run(
            &*self.value,
            tvec![
                tensor(&[batch, SQUARES, tokens.embedding], &tokens.data)?,
                tensor(&[batch, SUMMARY], summ)?,
            ],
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

/// tract's runtime for `device`; the GPU ones exist only with their feature.
pub(crate) fn runtime(device: Device) -> Result<&'static dyn Runtime, NetError> {
    let name = device.runtime_name();
    match runtime_for_name(name) {
        Ok(Some(rt)) => Ok(rt),
        Ok(None) => Err(NetError::Runtime {
            device,
            reason: format!("not compiled in (cargo feature `{name}`)"),
        }),
        Err(e) => Err(NetError::Runtime {
            device,
            reason: format!("{e:#}"),
        }),
    }
}

fn read_meta(dir: &Path) -> Result<MetaFile, NetError> {
    let text = std::fs::read_to_string(dir.join(META_FILE)).map_err(|e| NetError::File {
        file: META_FILE.to_string(),
        reason: e.to_string(),
    })?;
    serde_json::from_str(&text).map_err(|e| NetError::Meta {
        reason: e.to_string(),
    })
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

/// The graph at `path` with the contract's inputs (`(name, type, "dims")`,
/// dims comma-separated, symbols by name), decluttered, then prepared by
/// `runtime` (the CPU runtime optimizes it).
pub(crate) fn prepare(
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
    let typed = model.into_typed()?.into_decluttered()?;
    runtime.prepare_with_options(typed, options)
}

pub(crate) fn tensor<T: Datum + Copy>(shape: &[usize], data: &[T]) -> Result<TValue, NetError> {
    Tensor::from_shape(shape, data)
        .map(IntoTValue::into_tvalue)
        .map_err(|e| NetError::Input {
            reason: format!("{e:#}"),
        })
}

pub(crate) fn run(plan: &dyn Runnable, inputs: TVec<TValue>) -> Result<TVec<TValue>, NetError> {
    plan.run(inputs).map_err(|e| NetError::Run {
        reason: format!("{e:#}"),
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
        .map_err(|e| fail(format!("{e:#}")))?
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

/// `text` without `dir`, written raw or escaped (`{:?}`, `\\` on Windows).
pub(crate) fn hide_dir(text: &str, dir: &Path) -> String {
    // A root or relative-dot folder names nobody and would match everywhere.
    if dir.file_name().is_none() {
        return text.to_string();
    }
    let raw = dir.to_string_lossy();
    let escaped = format!("{raw:?}");
    text.replace(&escaped[1..escaped.len() - 1], "<models>")
        .replace(raw.as_ref(), "<models>")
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
    fn hide_dir_removes_the_folder() {
        let dir = Path::new("/home/someone/models");
        let text = "Opening \"/home/someone/models/toby2_b.body.onnx\" failed";
        assert_eq!(
            hide_dir(text, dir),
            "Opening \"<models>/toby2_b.body.onnx\" failed"
        );
        assert_eq!(hide_dir("a.b", Path::new(".")), "a.b");
    }
}
