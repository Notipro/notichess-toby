// SPDX-License-Identifier: AGPL-3.0-only

//! Network B: parity with the reference heads and children (`net.jsonl`),
//! a batch of 32 against single passes, two threads at once, thread counts,
//! input and load errors.
//!
//! The network tests need the converted models in `$TOBY_MODELS`; without
//! them they are skipped with a message, unless `TOBY_REQUIRE_MODEL=1`. With
//! the `cuda` (or `metal`) feature they run on that device, at the GPU
//! tolerance. `--nocapture` prints the measured maxima and the timings.

mod common;

use common::{fixtures, game_of};
use notichess_toby::encoding::{encode, CONTEXT, PLANES};
use notichess_toby::net::{
    Device, Net, NetError, Tokens, BODY_FILE, META_FILE, MOVE_FEATURES, POLICY_FILE, SUMMARY,
    VALUE_FILE,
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
    // Measured on the full set (7264 positions): 1.52e-4, 2.60e-3 and
    // 1.10e-4 at most; thresholds at twice these maxima (docs/CONTRACT.md).
    Tolerance {
        prob: 3e-4,
        log: Some(5e-3),
        wdl: 2.5e-4,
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
/// Positions checked with `TOBY_PARITY_QUICK=1`.
const QUICK_POSITIONS: usize = 2;

/// Emulated without AVX (release.yml), a batch of 32 takes about 50 min:
/// `TOBY_PARITY_QUICK=1` checks the root passes of a few positions only.
fn quick() -> bool {
    std::env::var("TOBY_PARITY_QUICK").as_deref() == Ok("1")
}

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
    if quick() {
        return;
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
    let mut chosen: Vec<&Position> = all
        .iter()
        .enumerate()
        .filter(|(k, _)| *k < committed || (k - committed).is_multiple_of(stride))
        .map(|(_, p)| p)
        .collect();
    if quick() {
        chosen.truncate(QUICK_POSITIONS);
    }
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

/// Body, masked heads and value head of one position.
type Pass = (Vec<f32>, [f32; 3], [f32; 3]);

fn one_pass(net: &Net, pos: &Position) -> Pass {
    let tokens = net
        .body(
            &f32s_b64(&pos.encoding["planes_b64"]),
            &f32s(&pos.encoding["extra"]),
            1,
        )
        .expect("body");
    let (logits, wdl) = run_heads(net, &tokens, 0, pos, "masked");
    let value = net
        .value(&tokens, &f32s(&pos.net["masked"]["summ"]))
        .expect("value");
    (logits, wdl, value[0])
}

/// Two threads through body, policy and value on the same `Net` at once
/// give what one thread gives: to the bit on the CPU, within the tolerance
/// on a GPU (one stream per thread).
#[test]
fn two_threads_at_once() {
    let Some(net) = net() else { return };
    let all = positions();
    let (a, b) = (&all[..4], &all[4..8]);
    let pass = |pos: &Position| one_pass(net, pos);
    let alone: Vec<Pass> = all[..8].iter().map(pass).collect();
    let together: Vec<Pass> = std::thread::scope(|s| {
        let ta = s.spawn(|| a.iter().map(pass).collect::<Vec<_>>());
        let tb = s.spawn(|| b.iter().map(pass).collect::<Vec<_>>());
        let mut out = ta.join().expect("first thread");
        out.extend(tb.join().expect("second thread"));
        out
    });
    if DEVICE == Device::Cpu {
        assert!(together == alone, "two threads differ from one");
        return;
    }
    let mut gaps = Gaps::default();
    for (pos, (two, one)) in all.iter().zip(together.iter().zip(&alone)) {
        let id = pos.case["id"].as_str().unwrap_or_default();
        compare_heads(
            &mut gaps,
            &two.0,
            &two.1,
            &log_softmax(&one.0),
            &softmax(&one.1),
            id,
        );
        gaps.add(
            "value head W/D/L probabilities",
            max_gap(&softmax(&two.2), &softmax(&one.2)),
            Some(TOLERANCE.wdl),
            id,
        );
    }
    gaps.print("two threads against one");
    assert!(gaps.failures.is_empty(), "{:#?}", gaps.failures);
}

/// A child batch on one thread, two, three or six (`body_on`, `value_on`)
/// gives the same numbers to the bit on the CPU, each count on a pool of
/// that many threads.
#[test]
fn thread_counts_give_the_same_numbers() {
    let Some(net) = net() else { return };
    if DEVICE != Device::Cpu {
        eprintln!("skipped: a GPU ignores the thread count");
        return;
    }
    let all = positions();
    let batch = &all[..CHILD_BATCH];
    let planes: Vec<f32> = batch
        .iter()
        .flat_map(|p| f32s_b64(&p.encoding["planes_b64"]))
        .collect();
    let extra: Vec<f32> = batch
        .iter()
        .flat_map(|p| f32s(&p.encoding["extra"]))
        .collect();
    let summ: Vec<f32> = batch
        .iter()
        .flat_map(|p| f32s(&p.net["masked"]["summ"]))
        .collect();
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
    let pass = |threads: usize| {
        let tokens = net
            .body_on(&planes, &extra, CHILD_BATCH, threads)
            .expect("body");
        let wdl = net.value_on(&tokens, &summ, threads).expect("value");
        (bits(tokens.data()), bits(wdl.as_flattened()))
    };
    let one = pass(1);
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    for threads in [2, 3, 6] {
        let started = Instant::now();
        assert!(pass(threads) == one, "{threads} threads differ from one");
        eprintln!(
            "batch of {CHILD_BATCH} on {threads} threads: {:.1} ms",
            started.elapsed().as_secs_f64() * 1000.0
        );
        let (n, pools) = (threads.min(cores), net.pools());
        assert!(
            n == 1 || pools.contains(&n),
            "no pool of {n} threads: {pools:?}"
        );
    }
}

/// Inputs of the wrong size or outside the graphs' domain are errors, never
/// a pass (tract would stop the process on an index outside its axis).
#[test]
fn inputs_outside_the_domain() {
    let Some(net) = net() else { return };
    let input = |r: Result<(), NetError>| matches!(r, Err(NetError::Input { .. }));
    let (planes, extra) = (vec![0.0; PLANES * 64], vec![0.0; CONTEXT]);
    let body = |p: &[f32], e: &[f32], n| net.body(p, e, n).map(drop);
    assert!(input(body(&planes[1..], &extra, 1)));
    assert!(input(body(&planes, &extra[1..], 1)));
    assert!(input(body(&planes, &extra, 2)));
    assert!(input(body(&[], &[], 0)));
    assert!(input(body(&planes, &extra, usize::MAX)));
    let tokens = net.body(&planes, &extra, 1).expect("body");
    let (fr, summ) = ([0.0; MOVE_FEATURES], [0.0; SUMMARY]);
    let policy = |index, idx: &[i64], sqf: &[i64], sqt: &[i64]| {
        let fr = fr.repeat(idx.len());
        net.policy(&tokens, index, idx, sqf, sqt, &fr, &summ)
            .map(drop)
    };
    assert!(policy(0, &[0, 67 * 64 - 1], &[0, 63], &[63, 0]).is_ok());
    for (idx, sqf, sqt) in [(67 * 64, 0, 0), (-1, 0, 0), (0, 64, 0), (0, 0, -1)] {
        assert!(
            input(policy(0, &[idx], &[sqf], &[sqt])),
            "{idx} {sqf} {sqt}"
        );
    }
    assert!(input(policy(1, &[0], &[0], &[0])));
    assert!(input(policy(0, &[0, 1], &[0], &[0, 1])));
    assert!(input(policy(0, &[], &[], &[])));
    assert!(input(
        net.policy(&tokens, 0, &[0], &[0], &[0], &fr[1..], &summ)
            .map(drop)
    ));
    assert!(input(net.value(&tokens, &[0.0; SUMMARY + 1]).map(drop)));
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
/// file listing `in_file` and the meta listing `in_meta` (None: the real
/// digest); returns the meta written.
fn fake_models(dir: &Path, graph: &[u8], in_file: Option<&str>, in_meta: Option<&str>) -> Value {
    let digest = sha256(graph);
    let (in_file, in_meta) = (in_file.unwrap_or(&digest), in_meta.unwrap_or(&digest));
    for file in [BODY_FILE, POLICY_FILE, VALUE_FILE] {
        std::fs::write(dir.join(file), graph).expect("graph");
        std::fs::write(
            dir.join(format!("{file}.sha256")),
            format!("{in_file}  {file}\n"),
        )
        .expect("sha256");
    }
    let meta = serde_json::json!({
        "input_format_used": 1, "E": 8, "option": "C", "source_file": "toby2_b.pt",
        "source_sha256": "0", "NF": 7, "NS": 6, "NX": 36, "NSIDE": 12,
        "wdl_order": ["loss", "draw", "win"], "onnx": {"graphs": {
            "body": {"sha256": in_meta}, "policy": {"sha256": in_meta}, "value": {"sha256": in_meta}}},
    });
    std::fs::write(dir.join(META_FILE), meta.to_string()).expect("meta");
    meta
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

/// A wrong digest in the `.sha256` file, then in the meta only: each is
/// the one the error expects.
#[test]
fn wrong_sha256() {
    let bad = "0".repeat(64);
    for (in_file, in_meta) in [(Some(bad.as_str()), None), (None, Some(bad.as_str()))] {
        let dir = scratch("sha256");
        fake_models(&dir, b"not a graph", in_file, in_meta);
        let err = load_error(&dir);
        assert!(
            matches!(&err, NetError::Checksum { file, expected, .. }
                if file == BODY_FILE && *expected == bad),
            "{err:?}"
        );
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }
}

/// Sizes of the meta that are not the port's.
#[test]
fn meta_of_another_network() {
    let edits = [
        ("NF", serde_json::json!(8)),
        ("NS", serde_json::json!(7)),
        ("NX", serde_json::json!(35)),
        ("NSIDE", serde_json::json!(13)),
        ("wdl_order", serde_json::json!(["win", "draw", "loss"])),
    ];
    for (key, value) in edits {
        let dir = scratch("meta");
        let mut meta = fake_models(&dir, b"not a graph", None, None);
        meta[key] = value;
        std::fs::write(dir.join(META_FILE), meta.to_string()).expect("meta");
        let err = load_error(&dir);
        assert!(
            matches!(&err, NetError::Meta { file, .. } if file == META_FILE),
            "{key}: {err:?}"
        );
        std::fs::remove_dir_all(&dir).expect("cleanup");
    }
}

/// The value graph in the body's place, digests recomputed: its inputs are
/// not the body's.
#[test]
fn graph_with_other_inputs() {
    let Some(models) = models_dir() else { return };
    let dir = scratch("inputs");
    let graph = std::fs::read(models.join(VALUE_FILE)).expect("value graph");
    fake_models(&dir, &graph, None, None);
    let err = load_error(&dir);
    assert!(
        matches!(&err, NetError::Graph { file, reason }
            if file == BODY_FILE && reason.contains("expected [\"planes\", \"extra\"]")),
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
    fake_models(&dir, &graph, None, None);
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
