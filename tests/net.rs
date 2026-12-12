// SPDX-License-Identifier: AGPL-3.0-only

//! Network B: parity with the reference heads and children (`net.jsonl`),
//! a batch of 32 against single passes, load errors.
//!
//! The network tests need the converted models in `$TOBY_MODELS`; without
//! them they are skipped with a message, unless `TOBY_REQUIRE_MODEL=1`. With
//! the `cuda` (or `metal`) feature they run on that device, at the GPU
//! tolerance. `--nocapture` prints the measured maxima and the timings.

mod common;

use common::{fixtures, game_of};
use notichess_toby::encoding::{encode, CONTEXT, PLANES};
use notichess_toby::net::{
    Device, Net, NetError, Tokens, BODY_FILE, META_FILE, POLICY_FILE, SUMMARY, VALUE_FILE,
};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;

#[cfg(feature = "cuda")]
const DEVICE: Device = Device::Cuda;
#[cfg(all(feature = "metal", not(feature = "cuda")))]
const DEVICE: Device = Device::Metal;
#[cfg(not(any(feature = "cuda", feature = "metal")))]
const DEVICE: Device = Device::Cpu;

/// docs/CONTRACT.md, "Tolerances": probabilities, log-probabilities of the
/// moves above `LOG_FLOOR` (CPU only), W/D/L probabilities.
struct Tolerance {
    prob: f64,
    log: Option<f64>,
    wdl: f64,
}

const TOLERANCE: Tolerance = if matches!(DEVICE, Device::Cpu) {
    Tolerance {
        prob: 1e-4,
        log: Some(5e-4),
        wdl: 1e-4,
    }
} else {
    Tolerance {
        prob: 1e-3,
        log: None,
        wdl: 1e-3,
    }
};
const LOG_FLOOR: f64 = 1e-6;
/// Children per body pass, as the reference (`toby2.CHILD_BATCH`).
const CHILD_BATCH: usize = 32;
/// Cases of the full sets checked by `parity` beyond the committed ones,
/// evenly spread; `parity_full` (ignored) checks them all.
const SAMPLE: usize = 120;

fn require_model() -> bool {
    std::env::var("TOBY_REQUIRE_MODEL").as_deref() == Ok("1")
}

fn models_dir() -> Option<PathBuf> {
    let dir = std::env::var_os("TOBY_MODELS").map(PathBuf::from);
    match dir {
        Some(d) if d.join(META_FILE).exists() => Some(d),
        _ if require_model() => panic!("TOBY_MODELS holds no {META_FILE}"),
        _ => {
            eprintln!("skipped: TOBY_MODELS not set or without network B");
            None
        }
    }
}

/// The network, loaded once for every test of this file.
fn net() -> Option<&'static Net> {
    static NET: OnceLock<Option<Net>> = OnceLock::new();
    NET.get_or_init(|| {
        let dir = models_dir()?;
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        let started = Instant::now();
        let net = Net::load(&dir, DEVICE, threads).unwrap_or_else(|e| panic!("{e}"));
        eprintln!(
            "loaded on {DEVICE} ({threads} threads) in {:.1} s",
            started.elapsed().as_secs_f64()
        );
        Some(net)
    })
    .as_ref()
}

// ---- fixtures

fn base64(text: &str) -> Vec<u8> {
    const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = Vec::new();
    let (mut acc, mut bits) = (0u32, 0);
    for c in text.bytes().filter(|&c| c != b'=') {
        let v = ALPHABET.iter().position(|&a| a == c).expect("base64") as u32;
        acc = (acc << 6) | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    out
}

/// f32 little endian, base64 (`planes_b64`, `fr_b64`).
fn f32s_b64(v: &Value) -> Vec<f32> {
    base64(v.as_str().expect("base64 field"))
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

fn f32s(v: &Value) -> Vec<f32> {
    v.as_array()
        .expect("number list")
        .iter()
        .map(|x| x.as_f64().expect("number") as f32)
        .collect()
}

fn f64s(v: &Value) -> Vec<f64> {
    v.as_array()
        .expect("number list")
        .iter()
        .map(|x| x.as_f64().expect("number"))
        .collect()
}

/// One position: its case, `encoding`, `vocab` and `net` rows.
struct Position {
    case: Value,
    encoding: Value,
    vocab: Value,
    net: Value,
}

/// Every position of `net.jsonl`, committed subset first, each once. Rows
/// are joined on the whole case (the same id can name a committed case and
/// a case of the full set).
fn positions() -> Vec<Position> {
    let index = |file: &str| -> HashMap<String, Value> {
        fixtures(file)
            .into_iter()
            .map(|(case, row)| (case.to_string(), row))
            .collect()
    };
    let (encoding, vocab) = (index("encoding.jsonl"), index("vocab.jsonl"));
    let mut seen = HashSet::new();
    fixtures("net.jsonl")
        .into_iter()
        .filter(|(case, _)| seen.insert(case.to_string()))
        .map(|(case, net)| {
            let key = case.to_string();
            Position {
                encoding: encoding[&key].clone(),
                vocab: vocab[&key].clone(),
                case,
                net,
            }
        })
        .collect()
}

/// Rows of the committed subset (`tests/fixtures/*/net.jsonl`).
fn committed_count() -> usize {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    std::fs::read_dir(root)
        .expect("tests/fixtures")
        .flatten()
        .filter_map(|set| std::fs::read_to_string(set.path().join("net.jsonl")).ok())
        .map(|text| text.lines().filter(|l| !l.trim().is_empty()).count())
        .sum()
}

// ---- measures

fn log_softmax(logits: &[f32]) -> Vec<f64> {
    let max = logits
        .iter()
        .fold(f64::NEG_INFINITY, |m, &x| m.max(x.into()));
    let sum: f64 = logits.iter().map(|&x| (f64::from(x) - max).exp()).sum();
    logits
        .iter()
        .map(|&x| f64::from(x) - max - sum.ln())
        .collect()
}

fn softmax(logits: &[f32]) -> Vec<f64> {
    log_softmax(logits).into_iter().map(f64::exp).collect()
}

/// Largest gap of each measure, with the case where it happened.
#[derive(Default)]
struct Gaps {
    max: Vec<(&'static str, f64, String)>,
    failures: Vec<String>,
}

impl Gaps {
    fn add(&mut self, what: &'static str, gap: f64, bound: Option<f64>, id: &str) {
        match self.max.iter_mut().find(|(w, _, _)| *w == what) {
            Some(m) if gap > m.1 || gap.is_nan() => *m = (what, gap, id.to_string()),
            Some(_) => {}
            None => self.max.push((what, gap, id.to_string())),
        }
        if bound.is_some_and(|b| gap > b || gap.is_nan()) {
            self.failures.push(format!("{id}: {what} {gap:.3e}"));
        }
    }

    fn print(&self, title: &str) {
        eprintln!("{title} on {DEVICE}:");
        for (what, gap, id) in &self.max {
            eprintln!("  max |rust - reference| {what}: {gap:.3e} ({id})");
        }
    }
}

/// The larger of two gaps; NaN wins (`f64::max` would hide it).
fn worst(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    }
}

fn max_gap(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "lengths");
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, worst)
}

/// Probabilities, log-probabilities above the floor and W/D/L of one policy
/// pass against the reference (`ref_logp`, `ref_wdl`: the host's answer).
fn compare_heads(
    gaps: &mut Gaps,
    logits: &[f32],
    wdl: &[f32; 3],
    ref_logp: &[f64],
    ref_wdl: &[f64],
    id: &str,
) {
    let lp = log_softmax(logits);
    let p: Vec<f64> = lp.iter().map(|x| x.exp()).collect();
    let ref_p: Vec<f64> = ref_logp.iter().map(|x| x.exp()).collect();
    gaps.add(
        "move probabilities",
        max_gap(&p, &ref_p),
        Some(TOLERANCE.prob),
        id,
    );
    let above: Vec<usize> = (0..p.len()).filter(|&k| ref_p[k] > LOG_FLOOR).collect();
    let log_gap = above
        .iter()
        .map(|&k| (lp[k] - ref_logp[k]).abs())
        .fold(0.0, worst);
    gaps.add("log-probabilities above 1e-6", log_gap, TOLERANCE.log, id);
    gaps.add(
        "W/D/L probabilities",
        max_gap(&softmax(wdl), ref_wdl),
        Some(TOLERANCE.wdl),
        id,
    );
}

/// The policy graph's inputs of `pos` for the head `which` (`masked` or
/// `valued`), and its outputs on `tokens` (position `index`).
fn run_heads(
    net: &Net,
    tokens: &Tokens,
    index: usize,
    pos: &Position,
    which: &str,
) -> (Vec<f32>, [f32; 3]) {
    let id = &pos.case["id"];
    let moves = pos.vocab["moves"].as_array().expect("vocab moves");
    let column = |key: &str| -> Vec<i64> {
        moves
            .iter()
            .map(|m| m[key].as_i64().expect("vocab index"))
            .collect()
    };
    let head = &pos.net[which];
    let summ: [f32; SUMMARY] = f32s(&head["summ"]).try_into().expect("summ");
    let out = net
        .policy(
            tokens,
            index,
            &column("idx"),
            &column("sqf"),
            &column("sqt"),
            &f32s_b64(&head["fr_b64"]),
            &summ,
        )
        .unwrap_or_else(|e| panic!("case {id}, {which}: {e}"));
    (out.logits, out.wdl)
}

/// Body passes of `pos`'s root (batch 1) and of its children (batches of
/// 32, as the engine), heads and value head against the reference.
fn check_position(net: &Net, pos: &Position, gaps: &mut Gaps) {
    let id = pos.case["id"].as_str().unwrap_or_default().to_string();
    let planes = f32s_b64(&pos.encoding["planes_b64"]);
    let tokens = net
        .body(&planes, &f32s(&pos.encoding["extra"]), 1)
        .unwrap_or_else(|e| panic!("case {id}: {e}"));
    for which in ["masked", "valued"] {
        let head = &pos.net[which];
        if head.is_null() {
            continue;
        }
        let (logits, wdl) = run_heads(net, &tokens, 0, pos, which);
        let raw = f64s(&head["logits"]);
        let ours: Vec<f64> = logits.iter().map(|&x| x.into()).collect();
        gaps.add("raw logits (information)", max_gap(&ours, &raw), None, &id);
        compare_heads(
            gaps,
            &logits,
            &wdl,
            &f64s(&head["logp"]),
            &f64s(&head["wdl_prob"]),
            &id,
        );
    }
    let children = pos.net["child_wdl"].as_array().cloned().unwrap_or_default();
    let fmt = pos.encoding["input_format"].as_u64().expect("input_format") as u32;
    let extra = f32s(&pos.encoding["extra_child"]);
    let summ = f32s(&pos.net["masked"]["summ"]);
    let game = game_of(&pos.case);
    for part in children.chunks(CHILD_BATCH) {
        let mut planes = Vec::with_capacity(part.len() * PLANES * 64);
        for child in part {
            let mut g = game.clone();
            g.push_uci(child[0].as_str().expect("child move"))
                .unwrap_or_else(|e| panic!("case {id}: child {}: {e}", child[0]));
            planes.extend(encode(&g, fmt).planes);
        }
        let n = part.len();
        let tokens = net
            .body(&planes, &extra.repeat(n), n)
            .unwrap_or_else(|e| panic!("case {id}: children: {e}"));
        let wdl = net
            .value(&tokens, &summ.repeat(n))
            .unwrap_or_else(|e| panic!("case {id}: children: {e}"));
        for (child, w) in part.iter().zip(&wdl) {
            gaps.add(
                "child W/D/L probabilities",
                max_gap(&softmax(w), &f64s(&child[1])),
                Some(TOLERANCE.wdl),
                &format!("{id} {}", child[0]),
            );
        }
    }
}

/// Parity on the committed positions and `sample` positions of the full sets
/// (every one with `None`).
fn parity(sample: Option<usize>) {
    let Some(net) = net() else { return };
    let all = positions();
    let committed = committed_count().min(all.len());
    let rest = all.len() - committed;
    let stride = sample.map_or(1, |s| rest.div_ceil(s.max(1)).max(1));
    let chosen: Vec<&Position> = all
        .iter()
        .enumerate()
        .filter(|(k, _)| *k < committed || (k - committed).is_multiple_of(stride))
        .map(|(_, p)| p)
        .collect();
    let started = Instant::now();
    let mut gaps = Gaps::default();
    for (k, pos) in chosen.iter().enumerate() {
        check_position(net, pos, &mut gaps);
        if (k + 1).is_multiple_of(50) {
            eprintln!(
                "parity: {}/{} positions, {:.0} s",
                k + 1,
                chosen.len(),
                started.elapsed().as_secs_f64()
            );
        }
    }
    gaps.print(&format!(
        "parity, {} positions of {} ({} s)",
        chosen.len(),
        all.len(),
        started.elapsed().as_secs()
    ));
    assert!(!chosen.is_empty(), "no net.jsonl position");
    assert!(
        gaps.failures.is_empty(),
        "{} gaps above the tolerance, first ones: {:#?}",
        gaps.failures.len(),
        &gaps.failures[..gaps.failures.len().min(20)]
    );
}

#[test]
fn parity_with_the_reference() {
    parity(Some(SAMPLE));
}

/// Every position of the full sets (long on the CPU):
/// `-- --test net -- --ignored --nocapture parity_full`.
#[test]
#[ignore]
fn parity_full() {
    parity(None);
}

/// A batch of 32 positions gives each position's numbers within the
/// tolerance of its single pass; prints the body's timings.
#[test]
fn batch_of_32_matches_single_passes() {
    let Some(net) = net() else { return };
    let all = positions();
    let batch: Vec<&Position> = all.iter().take(32).collect();
    assert_eq!(batch.len(), 32, "32 committed positions");
    let planes: Vec<f32> = batch
        .iter()
        .flat_map(|p| f32s_b64(&p.encoding["planes_b64"]))
        .collect();
    let extra: Vec<f32> = batch
        .iter()
        .flat_map(|p| f32s(&p.encoding["extra"]))
        .collect();
    let started = Instant::now();
    let together = net.body(&planes, &extra, 32).expect("batch of 32");
    let batch_time = started.elapsed();
    let summ: Vec<f32> = batch
        .iter()
        .flat_map(|p| f32s(&p.net["masked"]["summ"]))
        .collect();
    let wdl_together = net.value(&together, &summ).expect("value, batch of 32");
    let mut gaps = Gaps::default();
    let mut single_time = std::time::Duration::ZERO;
    let width = 64 * net.meta().embedding;
    for (k, pos) in batch.iter().enumerate() {
        let id = pos.case["id"].as_str().unwrap_or_default();
        let started = Instant::now();
        let alone = net
            .body(
                &planes[k * PLANES * 64..(k + 1) * PLANES * 64],
                &extra[k * CONTEXT..(k + 1) * CONTEXT],
                1,
            )
            .expect("single pass");
        single_time += started.elapsed();
        let tokens: Vec<f64> = together.data()[k * width..(k + 1) * width]
            .iter()
            .map(|&x| x.into())
            .collect();
        let tokens_alone: Vec<f64> = alone.data().iter().map(|&x| x.into()).collect();
        gaps.add(
            "tokens (information)",
            max_gap(&tokens, &tokens_alone),
            None,
            id,
        );
        let (logits, wdl) = run_heads(net, &together, k, pos, "masked");
        let (logits_alone, wdl_alone) = run_heads(net, &alone, 0, pos, "masked");
        compare_heads(
            &mut gaps,
            &logits,
            &wdl,
            &log_softmax(&logits_alone),
            &softmax(&wdl_alone),
            id,
        );
        let value_alone = net
            .value(&alone, &summ[k * SUMMARY..(k + 1) * SUMMARY])
            .expect("value, single");
        gaps.add(
            "value head W/D/L probabilities",
            max_gap(&softmax(&wdl_together[k]), &softmax(&value_alone[0])),
            Some(TOLERANCE.wdl),
            id,
        );
    }
    gaps.print("batch of 32 against single passes");
    eprintln!(
        "body on {DEVICE}: batch 1 {:.1} ms (mean of 32), batch 32 {:.1} ms",
        single_time.as_secs_f64() * 1000.0 / 32.0,
        batch_time.as_secs_f64() * 1000.0
    );
    assert!(gaps.failures.is_empty(), "{:#?}", gaps.failures);
}

#[test]
fn net_is_send_and_sync() {
    fn shared<T: Send + Sync>() {}
    shared::<Net>();
}

// ---- load errors (no model needed)

/// An empty folder of this test's own, removed by the caller.
fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("toby-net-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("scratch folder");
    dir
}

fn sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// A model folder whose three graphs are `graph`, each with its `.sha256`
/// and the meta listing `listed` (None: the real digest) for every graph.
fn fake_models(dir: &Path, graph: &[u8], listed: Option<&str>) {
    let digest = sha256(graph);
    let listed = listed.unwrap_or(&digest);
    for file in [BODY_FILE, POLICY_FILE, VALUE_FILE] {
        std::fs::write(dir.join(file), graph).expect("graph");
        std::fs::write(
            dir.join(format!("{file}.sha256")),
            format!("{listed}  {file}\n"),
        )
        .expect("sha256");
    }
    let meta = serde_json::json!({
        "input_format_used": 1, "E": 8, "option": "C", "source_file": "toby2_b.pt",
        "source_sha256": "0", "onnx": {"graphs": {
            "body": {"sha256": listed}, "policy": {"sha256": listed}, "value": {"sha256": listed}}},
    });
    std::fs::write(dir.join(META_FILE), meta.to_string()).expect("meta");
}

/// The load error for `dir`, whose message must not name the folder.
fn load_error(dir: &Path) -> NetError {
    let err = Net::load(dir, Device::Cpu, 1).expect_err("the load must fail");
    let text = err.to_string();
    let folder = dir.to_string_lossy();
    assert!(!text.contains(folder.as_ref()), "folder in {text:?}");
    err
}

#[test]
fn empty_folder() {
    let dir = scratch("empty");
    let err = load_error(&dir);
    assert!(
        matches!(&err, NetError::File { file, .. } if file == META_FILE),
        "{err:?}"
    );
    std::fs::remove_dir_all(&dir).expect("cleanup");
}

#[test]
fn wrong_sha256() {
    let dir = scratch("sha256");
    fake_models(&dir, b"not a graph", Some("0".repeat(64).as_str()));
    let err = load_error(&dir);
    assert!(
        matches!(&err, NetError::Checksum { file, .. } if file == BODY_FILE),
        "{err:?}"
    );
    std::fs::remove_dir_all(&dir).expect("cleanup");
}

/// A graph cut in half (the real value graph when the models are there,
/// else bytes that are no graph), with matching digests.
#[test]
fn truncated_graph() {
    let dir = scratch("truncated");
    let real = std::env::var_os("TOBY_MODELS")
        .and_then(|d| std::fs::read(Path::new(&d).join(VALUE_FILE)).ok());
    let graph = match &real {
        Some(bytes) => bytes[..bytes.len() / 2].to_vec(),
        None => b"\x08\x07\x12\x05torch\x3a".to_vec(),
    };
    fake_models(&dir, &graph, None);
    let err = load_error(&dir);
    assert!(matches!(err, NetError::Graph { .. }), "{err:?}");
    std::fs::remove_dir_all(&dir).expect("cleanup");
}

#[test]
fn runtime_not_compiled_in() {
    let dir = scratch("runtime");
    let missing: &[Device] = &[
        #[cfg(not(feature = "metal"))]
        Device::Metal,
        #[cfg(not(feature = "cuda"))]
        Device::Cuda,
    ];
    for &device in missing {
        let err = Net::load(&dir, device, 1).expect_err("no runtime");
        assert!(
            matches!(err, NetError::Runtime { device: d, .. } if d == device),
            "{err:?}"
        );
    }
    std::fs::remove_dir_all(&dir).expect("cleanup");
}
