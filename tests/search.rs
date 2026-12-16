// SPDX-License-Identifier: AGPL-3.0-only

//! The search's steps replayed on the reference dumps (`dump.jsonl`) and the
//! layers they came from (`net.jsonl`, `stockfish.jsonl`, `board.jsonl`,
//! `encoding.jsonl`), without network or Stockfish; then the whole search,
//! network B and Stockfish, against the reference dumps when the models are
//! there (docs/CONTRACT.md, end to end).

mod common;

use notichess_toby::board::Game;
use notichess_toby::dump;
use notichess_toby::encoding::Cadence;
use notichess_toby::math;
use notichess_toby::net::{Device, Net};
use notichess_toby::rating::RatingSource;
use notichess_toby::search::{self, Answer, Engines, Go, PositionEval, Searcher, Settings, Y60Raw};
use notichess_toby::stockfish::Values;
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// docs/CONTRACT.md: value features and side inputs (f32 with transcendental functions).
const FEATURES_TOL: f64 = 1e-6;
/// Formulas, f64.
const MATH_TOL: f64 = 1e-12;
/// Network on CPU: probabilities, log-probabilities above `LOG_FLOOR`, W/D/L
/// of the position and of the children.
const PROB_TOL: f64 = 3e-4;
const LOG_TOL: f64 = 5e-3;
const LOG_FLOOR: f64 = 1e-6;
const WDL_TOL: f64 = 2.5e-4;
/// End to end: positions with the same candidates, values and best move.
const SAME_SHARE: f64 = 0.995;

fn id(v: &Value) -> String {
    v["id"].as_str().unwrap_or_default().to_string()
}

fn f(v: &Value) -> f64 {
    v.as_f64().unwrap_or_else(|| panic!("not a number: {v}"))
}

fn fs(v: &Value) -> Vec<f64> {
    v.as_array()
        .map(|a| a.iter().map(f).collect())
        .unwrap_or_default()
}

fn f32s(v: &Value) -> Vec<f32> {
    fs(v).into_iter().map(|x| x as f32).collect()
}

fn strs(v: &Value) -> Vec<String> {
    v.as_array()
        .map(|a| {
            a.iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

/// Pairs of a JSON object or of a list of `[uci, cp]`, in their order.
fn values_of(v: &Value) -> Values {
    match v {
        Value::Object(m) => m
            .iter()
            .map(|(u, cp)| (u.clone(), cp.as_i64().expect("cp") as i32))
            .collect(),
        Value::Array(a) => a
            .iter()
            .map(|p| {
                (
                    p[0].as_str().expect("move").to_string(),
                    p[1].as_i64().expect("cp") as i32,
                )
            })
            .collect(),
        _ => Vec::new(),
    }
}

/// Rows of `file` by case id, every fixture set, each row once.
fn by_id(file: &str) -> HashMap<String, Vec<Value>> {
    let mut seen = HashSet::new();
    let mut out: HashMap<String, Vec<Value>> = HashMap::new();
    for (_, row) in common::fixtures(file) {
        if seen.insert(row.to_string()) {
            out.entry(id(&row)).or_default().push(row);
        }
    }
    out
}

/// `stockfish.jsonl` by case id, every fixture set; the `startup` records
/// (the engines' first searches) belong to no case and are left out.
fn stockfish_by_id() -> HashMap<String, Vec<Value>> {
    let mut roots = vec![PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")];
    roots.extend(std::env::var_os("TOBY_FIXTURES").map(PathBuf::from));
    let mut seen = HashSet::new();
    let mut out: HashMap<String, Vec<Value>> = HashMap::new();
    for root in roots {
        let mut sets: Vec<PathBuf> = std::fs::read_dir(&root)
            .map(|d| d.flatten().map(|e| e.path()).collect())
            .unwrap_or_default();
        sets.sort();
        for file in sets
            .iter()
            .map(|s| s.join("stockfish.jsonl"))
            .filter(|f| f.exists())
        {
            let text = std::fs::read_to_string(&file)
                .unwrap_or_else(|e| panic!("{}: {e}", file.display()));
            for line in text
                .lines()
                .filter(|l| !l.trim().is_empty() && seen.insert(l.to_string()))
            {
                let row: Value = serde_json::from_str(line)
                    .unwrap_or_else(|e| panic!("{}: {e}", file.display()));
                if row["id"] != "startup" {
                    out.entry(id(&row)).or_default().push(row);
                }
            }
        }
    }
    out
}

fn cases() -> HashMap<String, Value> {
    by_id("cases.jsonl")
        .into_iter()
        .filter_map(|(k, mut v)| v.pop().map(|c| (k, c)))
        .collect()
}

/// The search lines of a case, in their order (root first, then Deepening's).
fn dump_lines(dumps: &HashMap<String, Vec<Value>>, cid: &str) -> Vec<Value> {
    let mut lines = dumps.get(cid).cloned().unwrap_or_default();
    lines.sort_by_key(|d| d["seq"].as_u64());
    lines
}

fn opt<'a>(case: &'a Value, k: &str) -> Option<&'a str> {
    case["options"].get(k).and_then(Value::as_str)
}

/// `max(0, int(float(v)))` and the like, as the reference reads spin options.
fn int_opt(case: &Value, k: &str) -> Option<i64> {
    opt(case, k)?.parse::<f64>().ok().map(|v| v.trunc() as i64)
}

/// The options of a case as the search reads them (`toby_uci.set_option`).
fn settings_of(case: &Value) -> Settings {
    let rating = |k| int_opt(case, k).map_or(0, |v| v.clamp(0, i64::from(u32::MAX)) as u32);
    Settings {
        white_rating: rating("White Rating"),
        black_rating: rating("Black Rating"),
        source: opt(case, "Rating Source")
            .and_then(RatingSource::from_name)
            .unwrap_or(RatingSource::Fide),
        cadence: match opt(case, "Time Control") {
            Some("Rapid") => Cadence::Rapid,
            Some("Blitz") => Cadence::Blitz,
            _ => Cadence::Classical,
        },
        base: int_opt(case, "Base Time")
            .filter(|v| *v > 0)
            .map(|v| v as f64),
        increment: int_opt(case, "Increment")
            .filter(|v| *v >= 0)
            .map(|v| v as f64),
        move_evals: opt(case, "Move Evaluations").is_none_or(|v| v == "Toby 2"),
        position_eval: if opt(case, "Position Evaluation") == Some("Network") {
            PositionEval::Network
        } else {
            PositionEval::Toby2
        },
        deepening: opt(case, "Deepening").is_none_or(|v| v.eq_ignore_ascii_case("true")),
        // The port's own option: the reference has none.
        human_lines: false,
        human_replies: usize::MAX,
    }
}

fn cadence_of(case: &Value) -> Cadence {
    settings_of(case).cadence
}

fn go_of(case: &Value, game: &Game) -> Go {
    let line = format!("go {}", case["go"].as_str().unwrap_or(""));
    let tokens: Vec<&str> = line.split_whitespace().collect();
    Go::parse(&tokens, game.position().turn()).unwrap_or_else(|e| panic!("{}: {e}", id(case)))
}

/// Little-endian f32 of a base64 text.
fn b64_f32(s: &str) -> Vec<f32> {
    const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let (mut bytes, mut acc, mut bits) = (Vec::new(), 0u32, 0u32);
    for c in s.bytes().filter(|&c| c != b'=') {
        let v = ALPHABET.iter().position(|&a| a == c).expect("base64") as u32;
        acc = (acc << 6) | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            bytes.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

/// Largest gap of a comparison, checked against its tolerance, said at the end.
struct Gap {
    what: &'static str,
    tol: f64,
    max: f64,
    n: usize,
}

impl Gap {
    fn new(what: &'static str, tol: f64) -> Gap {
        Gap {
            what,
            tol,
            max: 0.0,
            n: 0,
        }
    }

    fn add(&mut self, got: f64, want: f64, ctx: &dyn Fn() -> String) {
        let d = if got == want { 0.0 } else { (got - want).abs() };
        assert!(
            d <= self.tol,
            "{}: {} gives {got}, the reference {want} ({d:e})",
            self.what,
            ctx()
        );
        self.max = self.max.max(d);
        self.n += 1;
    }

    fn all(&mut self, got: &[f64], want: &[f64], ctx: &dyn Fn() -> String) {
        assert_eq!(got.len(), want.len(), "{}: {}: lengths", self.what, ctx());
        for (g, w) in got.iter().zip(want) {
            self.add(*g, *w, ctx);
        }
    }
}

impl Drop for Gap {
    fn drop(&mut self) {
        eprintln!(
            "{}: {} values, largest gap {:e}",
            self.what, self.n, self.max
        );
    }
}

fn to_f64(v: &[f32]) -> Vec<f64> {
    v.iter().map(|&x| f64::from(x)).collect()
}

/// The legal moves' values in their order.
fn aligned(values: &Values, legal: &[String]) -> Vec<i32> {
    legal
        .iter()
        .map(|u| {
            values
                .iter()
                .find(|(v, _)| v == u)
                .map(|(_, cp)| *cp)
                .expect("a value per legal move")
        })
        .collect()
}

fn argmax(legal: &[String], logp: &[f32]) -> String {
    search::top_moves(legal, logp, 1).pop().unwrap_or_default()
}

/// The search lines (not Deepening's) of every case, with their case.
fn search_lines() -> Vec<(Value, Value)> {
    let cases = cases();
    let mut out = Vec::new();
    for (cid, lines) in by_id("dump.jsonl") {
        for d in lines.into_iter().filter(|d| d.get("deepened").is_none()) {
            out.push((cases[&cid].clone(), d));
        }
    }
    out
}

#[test]
fn context_matches_the_encoding_fixtures() {
    let cases = cases();
    let mut side = Gap::new("context inputs", FEATURES_TOL);
    for (cid, rows) in by_id("encoding.jsonl") {
        let (case, enc) = (&cases[&cid], &rows[0]);
        let game = common::game_of(case);
        let ctx = search::context(&game, &settings_of(case), &go_of(case, &game));
        assert_eq!(ctx.elo, f(&enc["E"]), "{cid}: E");
        assert_eq!(ctx.elo_opp, f(&enc["Eo"]), "{cid}: Eo");
        side.all(&to_f64(&ctx.inputs()), &fs(&enc["extra"]), &|| {
            format!("{cid} root")
        });
        side.all(
            &to_f64(&ctx.child().inputs()),
            &fs(&enc["extra_child"]),
            &|| format!("{cid} child"),
        );
    }
}

#[test]
fn features_and_host_heads_match_the_network_fixtures() {
    let (enc_rows, board_rows) = (by_id("encoding.jsonl"), by_id("board.jsonl"));
    let mut fr_gap = Gap::new("value features", FEATURES_TOL);
    let mut logp_gap = Gap::new("host log-softmax", 1e-5);
    let mut wdl_gap = Gap::new("host W/D/L softmax", 1e-6);
    for (cid, rows) in by_id("net.jsonl") {
        let net = &rows[0];
        let legal = strs(&board_rows[&cid][0]["legal"]);
        let ratings = f32s(&enc_rows[&cid][0]["extra"]);
        for kind in ["masked", "valued"] {
            let h = &net[kind];
            if h.is_null() {
                continue;
            }
            let values = (kind == "valued").then(|| aligned(&values_of(&h["values"]), &legal));
            let (fr, summ) =
                search::value_features(legal.len(), values.as_deref(), f(&net["E"]), &ratings);
            let ctx = || format!("{cid} {kind}");
            fr_gap.all(
                &to_f64(&fr),
                &to_f64(&b64_f32(h["fr_b64"].as_str().expect("fr"))),
                &ctx,
            );
            fr_gap.all(&to_f64(&summ), &fs(&h["summ"]), &ctx);
            logp_gap.all(
                &to_f64(&search::log_softmax(&f32s(&h["logits"]))),
                &fs(&h["logp"]),
                &ctx,
            );
            let w = f32s(&h["wdl"]);
            wdl_gap.all(
                &to_f64(&search::softmax3([w[0], w[1], w[2]])),
                &fs(&h["wdl_prob"]),
                &ctx,
            );
        }
    }
}

/// The reference engine's Stockfish records of one search of a case.
fn sf_records<'a>(sf: &'a HashMap<String, Vec<Value>>, cid: &str, fen: &str) -> Vec<&'a Value> {
    sf.get(cid)
        .map(|r| r.iter().filter(|x| x["fen"] == fen).collect())
        .unwrap_or_default()
}

#[test]
fn candidates_and_values_match_stockfish() {
    let (sf, nets) = (stockfish_by_id(), by_id("net.jsonl"));
    let (mut checked, mut no_record, mut guess_checked) = (0, 0, 0);
    for (case, d) in search_lines() {
        let cid = id(&case);
        let fen = d["fen"].as_str().expect("fen");
        let recs = sf_records(&sf, &cid, fen);
        let Some(pass1) = recs.iter().find(|r| r["pass"] == 1 && r["role"] == "main") else {
            if !d["values"].is_null() {
                no_record += 1;
            }
            continue;
        };
        let base = values_of(&pass1["values"]);
        let spec = recs.iter().find(|r| r["pass"] == 2 && r["role"] == "spec");
        let legal = strs(&d["legal"]);
        let mine = (d["seq"] == 0).then(|| nets.get(&cid)).flatten().map(|n| {
            search::top_moves(
                &legal,
                &f32s(&n[0]["masked"]["logp"]),
                search::NETWORK_CANDIDATES,
            )
        });
        // B's top 3: the speculative search's moves when it ran, else ours.
        let guess = match (spec, &mine) {
            (Some(s), Some(m)) => {
                assert_eq!(&strs(&s["searchmoves"]), m, "{cid}: B's top 3");
                guess_checked += 1;
                m.clone()
            }
            (Some(s), None) => strs(&s["searchmoves"]),
            (None, Some(m)) => m.clone(),
            (None, None) => continue,
        };
        let cands = search::v2_candidates(&guess, &base);
        assert_eq!(cands, strs(&d["candidates"]), "{cid}: candidates");
        let mut values = base.clone();
        if cands.len() >= 2 {
            let Some(p2) = recs
                .iter()
                .find(|r| r["pass"] == 2 && strs(&r["searchmoves"]) == cands && r["used"] != false)
            else {
                no_record += 1;
                continue;
            };
            for (u, cp) in values_of(&p2["values"]) {
                if let Some(e) = values.iter_mut().find(|(v, _)| *v == u) {
                    e.1 = cp;
                }
            }
        }
        assert_eq!(
            values,
            values_of(&d["values"]),
            "{cid}: values (order included)"
        );
        checked += 1;
    }
    eprintln!("candidates and values: {checked} searches checked ({guess_checked} top 3 against the speculative search), {no_record} without their Stockfish records (cache hits)");
    assert!(checked > 0, "no search checked");
}

#[test]
fn penalty_applied_to_the_heads_gives_the_dump() {
    let nets = by_id("net.jsonl");
    let mut prob = Gap::new("penalised probabilities", PROB_TOL);
    let mut logp = Gap::new("penalised log-probabilities above 1e-6", LOG_TOL);
    for (case, d) in search_lines().into_iter().filter(|(_, d)| d["seq"] == 0) {
        let cid = id(&case);
        let Some(valued) = nets
            .get(&cid)
            .map(|n| &n[0]["valued"])
            .filter(|v| !v.is_null())
        else {
            continue;
        };
        let legal = strs(&d["legal"]);
        let values = values_of(&d["values"]);
        let (lq, beta) = math::blunder_penalty(
            &f32s(&valued["logp"]),
            &aligned(&values, &legal),
            f(&d["E"]),
            cadence_of(&case),
        );
        let text = if beta > 0.0 {
            format!("beta {beta:.4}")
        } else {
            "off for this cadence / rating".to_string()
        };
        assert_eq!(d["path"]["blunder_penalty"], text.as_str(), "{cid}: path");
        for ((u, g), w) in legal.iter().zip(&lq).zip(fs(&d["logp"])) {
            let g = f64::from(*g);
            prob.add(g.exp(), w.exp(), &|| format!("{cid} {u}"));
            if w.exp() > LOG_FLOOR {
                logp.add(g, w, &|| format!("{cid} {u}"));
            }
        }
    }
}

/// The children of a dump line, recomputed from its own numbers.
fn children_of(case: &Value, d: &Value) -> Option<search::Children> {
    let ev = d.get("evals2")?;
    let legal = strs(&d["legal"]);
    let logp = f32s(&d["logp"]);
    let moves = strs(&ev["moves"]);
    let raw: Vec<[f64; 3]> = moves
        .iter()
        .map(|u| {
            let w = fs(&ev["wdl"][u.as_str()]);
            [w[0], w[1], w[2]]
        })
        .collect();
    let dist: Vec<(String, f64)> = legal
        .iter()
        .cloned()
        .zip(logp.iter().map(|&v| f64::from(v).exp()))
        .collect();
    let values = values_of(&d["values"]);
    Some(search::summarize_children(
        &moves,
        &raw,
        &dist,
        &values,
        f(&d["E"]),
        f(&d["Eo"]),
        math::y60_rule(cadence_of(case)),
    ))
}

#[test]
fn children_match_the_dump() {
    let boards = by_id("board.jsonl");
    let mut y60 = Gap::new("Y60", MATH_TOL);
    let mut position = Gap::new("position W/D/L", MATH_TOL);
    let mut n = 0;
    for (case, d) in search_lines() {
        let cid = id(&case);
        let Some(ev) = d.get("evals2") else {
            continue;
        };
        let moves = search::final_child_moves(
            &strs(&d["legal"]),
            &f32s(&d["logp"]),
            &values_of(&d["values"]),
        );
        assert_eq!(moves, strs(&ev["moves"]), "{cid}: child_set");
        if let Some(b) = boards.get(&cid).filter(|b| b[0]["fen"] == d["fen"]) {
            for u in &moves {
                let want = match b[0]["terminal"][u.as_str()].as_str() {
                    Some("checkmate") => Some(vec![1.0, 0.0, 0.0]),
                    Some(_) => Some(vec![0.0, 1.0, 0.0]),
                    None => None,
                };
                if let Some(w) = want {
                    assert_eq!(fs(&ev["wdl"][u.as_str()]), w, "{cid}: {u} ends the game");
                }
            }
        }
        let c = children_of(&case, &d).expect("evals2");
        let ctx = || cid.clone();
        match (&c.y60, ev["wdl_y60"].as_object()) {
            (Some(got), Some(want)) => {
                for (u, g) in moves.iter().zip(got) {
                    y60.all(g, &fs(&want[u.as_str()]), &ctx);
                }
            }
            (None, None) => {}
            (got, _) => panic!("{cid}: Y60 {got:?}, the reference {}", ev["wdl_y60"]),
        }
        position.add(c.covered, f(&ev["covered"]), &ctx);
        let (wl, dr) = c.eval();
        position.all(&search::to_wdl(wl, dr), &fs(&ev["position"]), &ctx);
        n += 1;
    }
    eprintln!("children: {n} searches");
}

#[test]
fn terminal_moves_match_the_board_fixtures() {
    let cases = cases();
    for (cid, rows) in by_id("board.jsonl") {
        let game = common::game_of(&cases[&cid]);
        let position = game.position();
        for m in position.legal_moves() {
            let want = match rows[0]["terminal"][m.uci().as_str()].as_str() {
                Some("checkmate") => Some([1.0, 0.0, 0.0]),
                Some(_) => Some([0.0, 1.0, 0.0]),
                None => None,
            };
            assert_eq!(
                search::terminal_wdl(position, m),
                want,
                "{cid}: {}",
                m.uci()
            );
        }
    }
}

#[test]
fn deepened_lines_match_the_dump() {
    let cases = cases();
    let mut gap = Gap::new("deepened", MATH_TOL);
    let dumps = by_id("dump.jsonl");
    for cid in dumps.keys() {
        let case = &cases[cid];
        let lines = dump_lines(&dumps, cid);
        let Some(root) = lines.first() else {
            continue;
        };
        for line in lines.iter().filter_map(|l| l.get("deepened")) {
            let listed = strs(&line["listed"]);
            let dist: Vec<(String, f64)> = listed
                .iter()
                .map(|u| (u.clone(), f(&line["p"][u.as_str()])))
                .collect();
            let pair = |v: &Value| (f(&v[0]), f(&v[1]));
            let views: Vec<(String, (f64, f64))> = listed
                .iter()
                .map(|u| (u.clone(), pair(&line["views"][u.as_str()])))
                .collect();
            let rule = math::y60_rule(cadence_of(case));
            let values = values_of(&root["values"]);
            let raw: Vec<(String, Y60Raw)> = match (rule, root.get("evals2")) {
                (Some(_), Some(ev)) => strs(&ev["moves"])
                    .into_iter()
                    .map(|u| {
                        let w = fs(&ev["wdl"][u.as_str()]);
                        let value = values
                            .iter()
                            .find(|(v, _)| *v == u)
                            .map(|(_, cp)| f64::from(*cp));
                        let y = Y60Raw {
                            wdl: [w[0], w[1], w[2]],
                            value,
                            e_child: f(&root["Eo"]),
                            e_opp: f(&root["E"]),
                        };
                        (u, y)
                    })
                    .collect(),
                _ => Vec::new(),
            };
            let nested = line["nested"].as_object().cloned().unwrap_or_default();
            let mut evaluate = |u: &str| ControlFlow::Continue(nested.get(u).map(pair));
            let fen = line["fen"].as_str().expect("fen");
            let d = search::deepen_blend(fen, &dist, &views, &raw, rule, &mut evaluate)
                .expect("a deepened block");
            assert_eq!(d.chosen, strs(&line["chosen"]), "{cid}: chosen");
            let ctx = || cid.clone();
            for (u, m) in &d.inputs {
                gap.all(m, &fs(&line["inputs"][u.as_str()]), &ctx);
            }
            for (u, (wl, dr)) in &d.upd {
                gap.all(&[*wl, *dr], &fs(&line["upd"][u.as_str()]), &ctx);
            }
            gap.all(&d.position, &fs(&line["position"]), &ctx);
        }
    }
}

#[test]
fn path_lines_match_the_dump() {
    let mut n = 0;
    for (case, d) in search_lines() {
        let want: Vec<(String, String)> = d["path"]
            .as_object()
            .expect("path")
            .iter()
            .map(|(k, v)| (k.clone(), v.as_str().expect("text").to_string()))
            .collect();
        // The network's label (file, runtime) is the reference's own.
        let label: Vec<(String, String)> = want
            .iter()
            .take_while(|(k, _)| k != "candidates")
            .cloned()
            .collect();
        let valued = !d["values"].is_null();
        let cadence = cadence_of(&case);
        let beta = valued.then(|| math::penalty_beta(f(&d["E"]), cadence));
        let clocked = go_of(&case, &common::game_of(&case)).clock.is_some();
        assert_eq!(
            search::search_path(&label, valued, beta, cadence, clocked),
            want,
            "{} seq {}",
            id(&case),
            d["seq"]
        );
        n += 1;
    }
    eprintln!("path lines: {n}");
    assert!(n > 0, "no dump line");
}

#[test]
fn timer_sets_stop_when_the_budget_runs_out() {
    let stop = Arc::new(AtomicBool::new(false));
    let t0 = Instant::now();
    let _timer = search::start_timer(Some(search::TIMER_MIN_SECONDS), Arc::clone(&stop))
        .expect("a timer from TIMER_MIN_SECONDS on");
    while !stop.load(Ordering::SeqCst) && t0.elapsed() < Duration::from_secs(10) {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(stop.load(Ordering::SeqCst), "the timer never fired");
    assert!(t0.elapsed() >= Duration::from_secs_f64(search::TIMER_MIN_SECONDS));
}

#[test]
fn dropped_timer_never_fires() {
    let stop = Arc::new(AtomicBool::new(false));
    drop(search::start_timer(Some(0.5), Arc::clone(&stop)).expect("a timer"));
    std::thread::sleep(Duration::from_millis(800));
    assert!(!stop.load(Ordering::SeqCst), "a dropped timer fired");
}

#[test]
fn timer_dropped_at_its_deadline_writes_nothing_after() {
    for _ in 0..5 {
        let stop = Arc::new(AtomicBool::new(false));
        let timer = search::start_timer(Some(search::TIMER_MIN_SECONDS), Arc::clone(&stop))
            .expect("a timer");
        std::thread::sleep(Duration::from_secs_f64(search::TIMER_MIN_SECONDS));
        drop(timer);
        let at_drop = stop.load(Ordering::SeqCst);
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(
            stop.load(Ordering::SeqCst),
            at_drop,
            "the timer wrote stop after its drop"
        );
    }
}

#[test]
fn no_timer_below_its_threshold() {
    let stop = Arc::new(AtomicBool::new(false));
    for budget in [
        None,
        Some(0.0),
        Some(search::TIMER_MIN_SECONDS - 0.01),
        Some(f64::NAN),
    ] {
        assert!(
            search::start_timer(budget, Arc::clone(&stop)).is_none(),
            "a timer for {budget:?}"
        );
    }
}

/// A fake Stockfish (shell script): pass 1 gives `values` at depth 8 in their
/// order, pass 2 answers only `stop`; the file returned appears when a pass 2
/// starts.
#[cfg(unix)]
fn fake_stockfish(name: &str, values: &[(String, i32)]) -> (PathBuf, PathBuf) {
    use std::os::unix::fs::PermissionsExt;
    let dir = std::env::temp_dir().join(format!("toby-search-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temporary directory");
    let (script, started) = (dir.join("engine.sh"), dir.join("pass2-started"));
    let _ = std::fs::remove_file(&started);
    let pass1: String = values
        .iter()
        .enumerate()
        .map(|(k, (u, cp))| {
            format!(
                "echo 'info depth 8 multipv {} score cp {cp} nodes 1000 pv {u}'; ",
                k + 1
            )
        })
        .collect();
    let best = &values[0].0;
    let text = format!(
        r#"#!/bin/sh
while IFS= read -r line; do
  case "$line" in
    uci) echo "id name Stockfish 19"; echo "option name Threads type spin default 1 min 1 max 1024"; echo "option name Hash type spin default 16 min 1 max 33554432"; echo "option name Clear Hash type button"; echo "option name MultiPV type spin default 1 min 1 max 256"; echo uciok;;
    isready) echo readyok;;
    go*searchmoves*) echo "$line" >> '{started}';;
    go*) {pass1}echo 'bestmove {best}';;
    stop) echo 'bestmove {best}';;
  esac
done
"#,
        started = started.display()
    );
    std::fs::write(&script, text).expect("fake engine");
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).expect("executable");
    (script, started)
}

/// `stop` while the search waits for the second engine's pass 2 (the
/// candidates are B's top 3): the search ends at once, without an answer.
#[cfg(unix)]
#[test]
fn stop_during_the_speculative_pass2_ends_the_search_at_once() {
    let require = std::env::var("TOBY_REQUIRE_MODEL").as_deref() == Ok("1");
    let Some(models) = std::env::var_os("TOBY_MODELS") else {
        assert!(!require, "TOBY_REQUIRE_MODEL=1 but TOBY_MODELS is not set");
        eprintln!("skipped: TOBY_MODELS not set");
        return;
    };
    let threads = search::network_threads(0);
    let net = Arc::new(Net::load(Path::new(&models), Device::Cpu, threads).expect("network"));
    let game = common::game_of(&serde_json::json!({"root_fen": "startpos", "moves": []}));
    let settings = Settings {
        white_rating: 1500,
        black_rating: 1500,
        source: RatingSource::Fide,
        cadence: Cadence::Classical,
        base: None,
        increment: None,
        move_evals: false,
        position_eval: PositionEval::Network,
        deepening: false,
        human_lines: false,
        human_replies: usize::MAX,
    };
    let go = Go::default();
    // Stockfish's top 2 among B's top 3: the candidates are B's top 3.
    let alone = Searcher::new(Arc::clone(&net), None, Vec::new())
        .network_alone(&game, &settings, &go)
        .expect("network alone");
    let top = search::top_moves(&alone.legal, &alone.prior, search::NETWORK_CANDIDATES);
    let mut values: Vec<(String, i32)> = top.iter().cloned().zip([50, 40, 30]).collect();
    values.extend(
        alone
            .legal
            .iter()
            .filter(|u| !top.contains(u))
            .map(|u| (u.clone(), -100)),
    );
    let (script, started) = fake_stockfish("speculation-stop", &values);
    let engines = Engines::launch(&script, threads).expect("fake Stockfish");
    if engines.spec.is_none() {
        eprintln!("skipped: one core, no second engine");
        return;
    }
    let searcher = Searcher::new(net, Some(engines), Vec::new());
    let stop = Arc::new(AtomicBool::new(false));
    let (tx, rx) = std::sync::mpsc::channel();
    let flag = Arc::clone(&stop);
    std::thread::spawn(move || {
        let r = searcher.search(&game, &settings, &go, &flag);
        let _ = tx.send(r.map(|a| a.is_some()).map_err(|e| e.to_string()));
    });
    let t0 = Instant::now();
    while !started.exists() {
        assert!(t0.elapsed() < Duration::from_secs(60), "no pass 2 started");
        std::thread::sleep(Duration::from_millis(10));
    }
    // Pass 1 is over (the fake answers at once): the search waits for pass 2.
    std::thread::sleep(Duration::from_millis(200));
    let ts = Instant::now();
    stop.store(true, Ordering::SeqCst);
    let answered = rx
        .recv_timeout(Duration::from_secs(3))
        .expect("the search still runs 3 s after stop")
        .expect("search");
    eprintln!(
        "search ended {:.3} s after stop",
        ts.elapsed().as_secs_f64()
    );
    assert!(!answered, "a stopped search gives no answer");
}

/// Same JSON: objects with the same keys in the same order, numbers within `tol`.
fn same_json(got: &Value, want: &Value, tol: f64, at: &str) {
    match (got, want) {
        (Value::Object(g), Value::Object(w)) => {
            let (gk, wk): (Vec<&String>, Vec<&String>) = (g.keys().collect(), w.keys().collect());
            assert_eq!(gk, wk, "{at}: keys");
            for (k, v) in g {
                same_json(v, &w[k], tol, &format!("{at}.{k}"));
            }
        }
        (Value::Array(g), Value::Array(w)) => {
            assert_eq!(g.len(), w.len(), "{at}: length");
            for (k, (a, b)) in g.iter().zip(w).enumerate() {
                same_json(a, b, tol, &format!("{at}[{k}]"));
            }
        }
        (Value::Number(a), Value::Number(b)) => {
            let (a, b) = (
                a.as_f64().unwrap_or(f64::NAN),
                b.as_f64().unwrap_or(f64::NAN),
            );
            assert!(a == b || (a - b).abs() <= tol, "{at}: {a} != {b}");
        }
        _ => assert_eq!(got, want, "{at}"),
    }
}

#[test]
fn dump_lines_have_the_reference_form() {
    let mut n = 0;
    for (case, d) in search_lines() {
        let path: Vec<(String, String)> = d["path"]
            .as_object()
            .expect("path")
            .iter()
            .map(|(k, v)| (k.clone(), v.as_str().expect("text").to_string()))
            .collect();
        let ans = Answer {
            fen: d["fen"].as_str().expect("fen").to_string(),
            moves: strs(&d["moves"]),
            elo: f(&d["E"]),
            elo_opp: f(&d["Eo"]),
            legal: strs(&d["legal"]),
            logp: f32s(&d["logp"]),
            prior: Vec::new(),
            wdl: {
                let w = f32s(&d["wdl"]);
                [w[0], w[1], w[2]]
            },
            values: (!d["values"].is_null()).then(|| values_of(&d["values"])),
            base: None,
            candidates: (!d["candidates"].is_null()).then(|| strs(&d["candidates"])),
            beta: 0.0,
            path,
            timings: Vec::new(),
            children: children_of(&case, &d),
            children_error: None,
        };
        let mut got: Value =
            serde_json::from_str(&dump::search_line(&ans).text()).expect("our line is JSON");
        let mut want = d.clone();
        if let (Some(g), Some(w)) = (got.as_object_mut(), want.as_object_mut()) {
            g.shift_remove("timings");
            w.shift_remove("id");
            w.shift_remove("seq");
        }
        same_json(&got, &want, MATH_TOL, &id(&case));
        n += 1;
    }
    eprintln!("dump lines rewritten: {n}");
    assert!(n > 0, "no dump line");
}

// ---------------------------------------------------------------------------
// End to end
// ---------------------------------------------------------------------------

/// Two probabilities closer than this are a tie: each side is within
/// `PROB_TOL` of the reference.
const TIE: f64 = 2.0 * PROB_TOL;
/// Two (W - L) views closer than this are a tie: W and L each within
/// `WDL_TOL` of the reference, on both sides.
const VIEW_TIE: f64 = 4.0 * WDL_TOL;
/// The quantities compared end to end and their tolerances.
const GAPS: [(&str, f64); 6] = [
    ("probabilities", PROB_TOL),
    ("log-probabilities above 1e-6", LOG_TOL),
    ("W/D/L", WDL_TOL),
    ("children W/D/L", WDL_TOL),
    ("position W/D/L", WDL_TOL),
    ("deepened (W - L, D)", VIEW_TIE),
];

#[derive(Default)]
struct Stats {
    searches: usize,
    /// Same candidates, values and best move.
    same: usize,
    explained: Vec<String>,
    unexplained: Vec<String>,
    lines_missing: usize,
    path_diff: usize,
    deepened: usize,
    /// Largest gap of each quantity of `GAPS` where both searches had the
    /// same inputs, and where.
    gaps: Vec<(&'static str, f64, String)>,
    /// Seconds per step of our searches (dump `timings`) and per case.
    timings: Vec<(String, Vec<f64>)>,
    case_seconds: Vec<f64>,
}

impl Stats {
    /// A difference, explained by a tie (`why`) or not.
    fn record(&mut self, why: Option<String>, what: String) {
        match why {
            Some(w) => self.explained.push(format!("{what}: {w}")),
            None => self.unexplained.push(what),
        }
    }

    fn gap(&mut self, what: &'static str, v: f64, at: &str) {
        match self.gaps.iter_mut().find(|(w, _, _)| *w == what) {
            Some(g) if v <= g.1 => {}
            Some(g) => {
                g.1 = v;
                g.2 = at.to_string();
            }
            None => self.gaps.push((what, v, at.to_string())),
        }
    }

    fn timing(&mut self, k: &str, v: f64) {
        match self.timings.iter_mut().find(|(n, _)| n == k) {
            Some((_, all)) => all.push(v),
            None => self.timings.push((k.to_string(), vec![v])),
        }
    }
}

fn max_gap(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

fn probs(logp: &[f32]) -> Vec<f64> {
    logp.iter().map(|&v| f64::from(v).exp()).collect()
}

/// The candidates differ: pass 1 is the same search, so only B's top 3 can
/// (`v2_candidates` puts them first). A tie when each of our first three has
/// the reference's move at the same rank within `TIE` in our masked
/// distribution (`masked`).
fn candidates_tie(ours: &[String], theirs: &[String], masked: &[(String, f64)]) -> Option<String> {
    let k = ours.len().min(theirs.len()).min(search::NETWORK_CANDIDATES);
    if ours[..k] == theirs[..k] {
        return None;
    }
    let p = |u: &str| masked.iter().find(|(v, _)| v == u).map_or(0.0, |(_, p)| *p);
    let gap = (0..k)
        .map(|i| (p(&ours[i]) - p(&theirs[i])).abs())
        .fold(0.0, f64::max);
    (gap <= TIE).then(|| format!("B's masked probabilities within {gap:.2e}"))
}

/// The children lists differ: a tie when the same moves come in another
/// order, each rank's two moves within `TIE` in probability; or when each
/// move of the difference has another one within `TIE` of its probability
/// (their order), or the probability above it within the total gap of the
/// probabilities of `CHILD_MASS` (where the list stops).
fn child_set_tie(
    legal: &[String],
    ours: &[f32],
    theirs: &[f32],
    got: &[String],
    want: &[String],
) -> Option<String> {
    let p = probs(theirs);
    let mass_gap: f64 = probs(ours).iter().zip(&p).map(|(a, b)| (a - b).abs()).sum();
    let prob = |u: &str| legal.iter().position(|l| l == u).map_or(0.0, |i| p[i]);
    let above = |u: &str| p.iter().filter(|&&q| q > prob(u)).sum::<f64>();
    let diff: Vec<&String> = got
        .iter()
        .filter(|u| !want.contains(u))
        .chain(want.iter().filter(|u| !got.contains(u)))
        .collect();
    if diff.is_empty() {
        let order = got
            .iter()
            .zip(want)
            .map(|(a, b)| (prob(a) - prob(b)).abs())
            .fold(0.0, f64::max);
        return (order <= TIE).then(|| format!("same moves, ranks tied within {order:.2e}"));
    }
    let tied = |u: &str| {
        diff.iter()
            .any(|v| v.as_str() != u && (prob(u) - prob(v)).abs() <= TIE)
            || (above(u) - search::CHILD_MASS).abs() <= mass_gap
    };
    diff.iter()
        .all(|u| tied(u))
        .then(|| format!("probabilities tied, total gap {mass_gap:.2e}"))
}

/// The probability of `u` in the reference's line.
fn p_of(line: &Value, u: &str) -> f64 {
    let legal = strs(&line["legal"]);
    let lp = f32s(&line["logp"]);
    legal
        .iter()
        .position(|l| l == u)
        .map_or(0.0, |i| f64::from(lp[i]).exp())
}

fn compare_search(
    at: &str,
    got: &Value,
    want: &Value,
    st: &mut Stats,
    masked: &mut dyn FnMut(&Value) -> Vec<(String, f64)>,
) {
    st.searches += 1;
    let legal = strs(&want["legal"]);
    assert_eq!(strs(&got["legal"]), legal, "{at}: legal moves");
    assert_eq!(got["E"], want["E"], "{at}: E");
    assert_eq!(got["Eo"], want["Eo"], "{at}: Eo");
    for (k, v) in got["timings"].as_object().into_iter().flatten() {
        st.timing(k, v.as_f64().unwrap_or(0.0));
    }
    let tail = |v: &Value| -> Vec<(String, Value)> {
        v["path"]
            .as_object()
            .map(|m| {
                m.iter()
                    .skip_while(|(k, _)| *k != "candidates")
                    .map(|(k, x)| (k.clone(), x.clone()))
                    .collect()
            })
            .unwrap_or_default()
    };
    if tail(got) != tail(want) {
        st.path_diff += 1;
        eprintln!("{at}: path {} / {}", got["path"], want["path"]);
    }
    let (gc, wc) = (strs(&got["candidates"]), strs(&want["candidates"]));
    if gc != wc {
        let why = candidates_tie(&gc, &wc, &masked(want));
        st.record(why, format!("{at}: candidates {gc:?} / {wc:?}"));
        return;
    }
    if got["values"].is_null() != want["values"].is_null()
        || values_of(&got["values"]) != values_of(&want["values"])
    {
        st.unexplained.push(format!(
            "{at}: same candidates, values {} / {}",
            got["values"], want["values"]
        ));
        return;
    }
    // Same inputs to the heads: every gap is the network's.
    let (gl, wl) = (f32s(&got["logp"]), f32s(&want["logp"]));
    let (gb, wb) = (argmax(&legal, &gl), argmax(&legal, &wl));
    if gb == wb {
        st.same += 1;
    } else {
        let (pg, pw) = (p_of(want, &gb), p_of(want, &wb));
        let why =
            ((pg - pw).abs() <= TIE).then(|| format!("reference probabilities {pg:.6} {pw:.6}"));
        st.record(why, format!("{at}: best move {gb} / {wb}"));
    }
    for ((u, g), w) in legal.iter().zip(&gl).zip(&wl) {
        let (g, w) = (f64::from(*g), f64::from(*w));
        let here = || format!("{at} {u} (reference p {:.3e})", w.exp());
        st.gap("probabilities", (g.exp() - w.exp()).abs(), &here());
        if w.exp() > LOG_FLOOR {
            st.gap("log-probabilities above 1e-6", (g - w).abs(), &here());
        }
    }
    st.gap("W/D/L", max_gap(&fs(&got["wdl"]), &fs(&want["wdl"])), at);
    match (got.get("evals2"), want.get("evals2")) {
        (Some(g), Some(w)) => {
            let (gm, wm) = (strs(&g["moves"]), strs(&w["moves"]));
            if gm != wm {
                let why = child_set_tie(&legal, &gl, &wl, &gm, &wm);
                st.record(why, format!("{at}: children {gm:?} / {wm:?}"));
                return;
            }
            for u in &wm {
                let gap = max_gap(&fs(&g["wdl"][u.as_str()]), &fs(&w["wdl"][u.as_str()]));
                st.gap("children W/D/L", gap, &format!("{at} {u}"));
            }
            let gap = max_gap(&fs(&g["position"]), &fs(&w["position"]));
            st.gap("position W/D/L", gap, at);
        }
        (None, None) => {}
        (g, w) => st.unexplained.push(format!(
            "{at}: children computed {} / {}",
            g.is_some(),
            w.is_some()
        )),
    }
}

/// `listed` (moves by probability) and `chosen` (the first three, plus the
/// best view): a tie when the same moves are listed, each rank's two moves
/// within `TIE` in probability, and each other chosen move within
/// `VIEW_TIE` of the best view.
fn deepened_tie(got: &Value, want: &Value) -> Option<String> {
    let (gl, wl) = (strs(&got["listed"]), strs(&want["listed"]));
    let (mut a, mut b) = (gl.clone(), wl.clone());
    a.sort();
    b.sort();
    if a != b {
        return None;
    }
    let p = |u: &str| want["p"][u].as_f64().unwrap_or(0.0);
    let view = |u: &str| want["views"][u][0].as_f64().unwrap_or(0.0);
    let order = gl
        .iter()
        .zip(&wl)
        .map(|(a, b)| (p(a) - p(b)).abs())
        .fold(0.0, f64::max);
    let best = wl.iter().map(|u| view(u)).fold(f64::NEG_INFINITY, f64::max);
    let first = |l: &[String], u: &String| l.iter().take(search::DEEPEN_MOVES).any(|v| v == u);
    let (gc, wc) = (strs(&got["chosen"]), strs(&want["chosen"]));
    let views = gc
        .iter()
        .filter(|u| !wc.contains(u))
        .chain(wc.iter().filter(|u| !gc.contains(u)))
        .filter(|u| !first(&gl, u) && !first(&wl, u))
        .map(|u| best - view(u))
        .fold(0.0, f64::max);
    (order <= TIE && views <= VIEW_TIE)
        .then(|| format!("probabilities within {order:.2e}, views within {views:.2e}"))
}

fn compare_deepened(at: &str, got: &Value, want: &Value, st: &mut Stats, explained: bool) {
    st.deepened += 1;
    let above = explained.then(|| "a search above differs".to_string());
    let what = || format!("{at}: deepened {got} / {want}");
    if got["listed"] != want["listed"] || got["chosen"] != want["chosen"] {
        let why = deepened_tie(got, want).or(above);
        st.record(why, what());
        return;
    }
    let moves = |v: &Value| v.as_object().map(|m| m.keys().cloned().collect::<Vec<_>>());
    if moves(&got["upd"]) != moves(&want["upd"]) {
        st.record(above, what());
        return;
    }
    for u in strs(&want["listed"]) {
        if let Some(w) = want["upd"].get(u.as_str()) {
            let gap = max_gap(&fs(&got["upd"][u.as_str()]), &fs(w));
            st.gap("deepened (W - L, D)", gap, &format!("{at} {u}"));
        }
    }
    let gap = max_gap(&fs(&got["position"]), &fs(&want["position"]));
    st.gap("deepened (W - L, D)", gap, at);
}

/// A dump line's kind and position: the root search, a nested search, or
/// the deepened block.
fn line_key(v: &Value) -> (bool, String) {
    match v.get("deepened") {
        Some(d) => (true, d["fen"].to_string()),
        None => (false, v["fen"].to_string()),
    }
}

/// `t2_child_threads`: the usable cores but two, at most 8, never fewer than
/// B's threads; `TOBY2_CHILD_THREADS` (0: automatic) replaces the cores'
/// count, never B's floor.
#[test]
fn child_threads_follow_the_reference() {
    for (net, cores, forced, want) in [
        (2, 8, None, 6),
        (2, 16, None, 8),
        (2, 4, None, 2),
        (1, 2, None, 1),
        (4, 5, None, 4),
        (2, 8, Some(12), 12),
        (2, 8, Some(1), 2),
        (2, 8, Some(0), 6),
    ] {
        assert_eq!(
            search::child_threads(net, cores, forced),
            want,
            "B {net}, {cores} cores, forced {forced:?}"
        );
    }
}

/// B's threads: an explicit Network Threads as it is; automatic, the child
/// batches' count from the reference's.
#[test]
fn cpu_threads_follow_the_child_batches() {
    assert_eq!(search::cpu_threads(3), 3);
    if std::env::var_os(search::CHILD_THREADS_ENV).is_none() {
        let cores = search::usable_cores();
        let want = search::child_threads(search::network_threads(0), cores, None);
        assert_eq!(search::cpu_threads(0), want);
    }
}

/// A search with the per-move W/D/L runs its child batches, the prefetch's
/// and those after the search, on the searcher's child threads, from a pool
/// made at load.
#[test]
fn child_batches_run_on_the_child_threads() {
    let require = std::env::var("TOBY_REQUIRE_MODEL").as_deref() == Ok("1");
    let (Some(models), Some(sf)) = (
        std::env::var_os("TOBY_MODELS"),
        std::env::var_os("STOCKFISH"),
    ) else {
        assert!(
            !require,
            "TOBY_REQUIRE_MODEL=1 but TOBY_MODELS or STOCKFISH is not set"
        );
        eprintln!("skipped: TOBY_MODELS or STOCKFISH not set");
        return;
    };
    // B on the reference's 2 threads: the child batches' count differs.
    let threads = search::network_threads(0);
    let net = Arc::new(Net::load(Path::new(&models), Device::Cpu, threads).expect("network"));
    let engines = Engines::launch(Path::new(&sf), threads).expect("Stockfish");
    let searcher = Searcher::new(Arc::clone(&net), Some(engines), Vec::new());
    let k = searcher.child_threads().min(search::usable_cores());
    let loaded = net.pools();
    let game = common::game_of(&serde_json::json!({"root_fen": "startpos", "moves": []}));
    let settings = Settings {
        white_rating: 1500,
        black_rating: 1500,
        source: RatingSource::Fide,
        cadence: Cadence::Classical,
        base: None,
        increment: None,
        move_evals: true,
        position_eval: PositionEval::Network,
        deepening: false,
        human_lines: false,
        human_replies: usize::MAX,
    };
    let stop = Arc::new(AtomicBool::new(false));
    let answer = searcher
        .search(&game, &settings, &Go::default(), &stop)
        .expect("search")
        .expect("an answer");
    let c = answer.children.expect("the per-move W/D/L");
    eprintln!(
        "B on {} threads, child batches on {k}: pools {loaded:?} at load, {:?} after; \
         prefetch on {} threads ({} children), after the search on {} ({})",
        net.threads(),
        net.pools(),
        c.prefetch_threads,
        c.prefetched,
        c.after_threads,
        c.computed_after
    );
    assert!(c.prefetched > 0, "no prefetch batch");
    assert!(c.replies.is_empty(), "replies without Human Lines");
    assert_eq!(c.prefetch_threads, k, "the prefetch's batches");
    assert_eq!(c.after_threads, k, "the batches after the search");
    assert!(k == 1 || loaded.contains(&k), "no pool of {k} at load");
    assert_eq!(net.pools(), loaded, "a pool made during the search");
}

/// Fast Search: every legal move keeps a value, and the answer stays close to
/// the reference's search (its quality is measured in docs/PERFORMANCE.md). A
/// pass 1 started for another position (`warm`) is not taken, and a stopped
/// search does not disturb the next one.
#[test]
fn fast_search_values_every_move_and_stays_close() {
    let Some(reference) = real_searcher() else {
        return;
    };
    assert!(
        reference.engines().is_some_and(|e| e.fast.is_none()),
        "Fast Search is off by default"
    );
    let sf = std::env::var_os("STOCKFISH").expect("real_searcher read it");
    let engines = Engines::launch_with(Path::new(&sf), 2, true).expect("Stockfish");
    if search::usable_cores() < 4 {
        assert!(engines.fast.is_none(), "too few cores");
        eprintln!("skipped: fewer than 4 cores");
        return;
    }
    assert!(engines.fast.is_some(), "the engine of Fast Search");
    let fast = Searcher::new(Arc::clone(reference.net()), Some(engines), Vec::new());
    let settings = Settings {
        white_rating: 1500,
        black_rating: 1500,
        source: RatingSource::LichessBlitz,
        cadence: Cadence::Blitz,
        base: None,
        increment: None,
        move_evals: true,
        position_eval: PositionEval::Toby2,
        deepening: false,
        human_lines: false,
        human_replies: usize::MAX,
    };
    let game = |moves: &[&str]| {
        common::game_of(&serde_json::json!({"root_fen": "startpos", "moves": moves}))
    };
    let other = game(&["d2d4"]);
    for moves in [
        &["e2e4", "c7c5", "g1f3", "d7d6"][..],
        &["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "f3g5"][..],
    ] {
        let g = game(moves);
        let stop = Arc::new(AtomicBool::new(false));
        let search = |s: &Searcher| {
            s.search(&g, &settings, &Go::default(), &stop)
                .expect("search")
                .expect("an answer")
        };
        let a = search(&reference);
        fast.warm(&other, &stop);
        let cold = search(&fast);
        fast.warm(&g, &stop);
        for b in [cold, search(&fast)] {
            let values = b.values.as_ref().expect("values");
            assert_eq!(values.len(), b.legal.len(), "a value per legal move");
            assert!(b.legal.iter().all(|m| values.iter().any(|(v, _)| v == m)));
            assert!(b.children.is_some(), "the per-move W/D/L");
            let far = a
                .probabilities()
                .iter()
                .zip(b.probabilities())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, f64::max);
            eprintln!("{moves:?}: largest probability gap {far:.4}");
            assert!(far < 0.1, "a probability moved by {far}");
        }
    }
    // Stopped before it starts: no answer, then the same position is answered.
    let stop = Arc::new(AtomicBool::new(true));
    let g = game(&["g1f3"]);
    fast.warm(&g, &stop);
    let none = fast
        .search(&g, &settings, &Go::default(), &stop)
        .expect("search");
    assert!(none.is_none(), "an answer after stop");
    let stop = Arc::new(AtomicBool::new(false));
    let next = fast
        .search(&g, &settings, &Go::default(), &stop)
        .expect("search")
        .expect("an answer");
    assert_eq!(next.values.expect("values").len(), next.legal.len());
}

/// Fast Search's engine dies in pass 2: the main engine's, the reference's,
/// answers.
#[cfg(unix)]
#[test]
fn fast_search_falls_back_to_the_reference_pass2() {
    let Some(reference) = real_searcher() else {
        return;
    };
    let game = common::game_of(&serde_json::json!({"root_fen": "startpos", "moves": ["e2e4"]}));
    let values: Vec<(String, i32)> = game
        .position()
        .legal_moves()
        .iter()
        .enumerate()
        .map(|(i, m)| (m.uci(), 40 - i as i32))
        .collect();
    let (script, _) = fake_stockfish("fast-dead", &values);
    let text = std::fs::read_to_string(&script).expect("fake engine");
    let pass2 =
        "\"go nodes 250000 searchmoves\"*) set -- $line; shift 4; k=1; for m in \"$@\"; do \
                 echo \"info depth 9 multipv $k score cp 77 nodes 2000 pv $m\"; k=$((k+1)); done; \
                 echo \"bestmove $1\";;\n    go*searchmoves*) exit 1;;";
    let i = text.find("go*searchmoves*)").expect("the pass 2 case");
    let j = i + text[i..].find(";;").expect("its end") + 2;
    let text = format!("{}{pass2}{}", &text[..i], &text[j..]);
    std::fs::write(&script, text).expect("fake engine");
    let engines = Engines::launch_with(&script, 2, true).expect("fake Stockfish");
    if engines.fast.is_none() {
        eprintln!("skipped: fewer than 4 cores");
        return;
    }
    let searcher = Searcher::new(Arc::clone(reference.net()), Some(engines), Vec::new());
    let settings = Settings {
        white_rating: 1500,
        black_rating: 1500,
        source: RatingSource::Fide,
        cadence: Cadence::Blitz,
        base: None,
        increment: None,
        move_evals: false,
        position_eval: PositionEval::Network,
        deepening: false,
        human_lines: false,
        human_replies: usize::MAX,
    };
    let stop = Arc::new(AtomicBool::new(false));
    let a = searcher
        .search(&game, &settings, &Go::default(), &stop)
        .expect("search")
        .expect("an answer");
    let got = a.values.expect("values");
    assert_eq!(got.len(), values.len());
    for c in a.candidates.expect("candidates") {
        assert!(got.contains(&(c.clone(), 77)), "pass 2's value of {c}");
    }
}

/// `stop` during Fast Search's pass 2 ends the search at once.
#[cfg(unix)]
#[test]
fn stop_during_the_fast_pass2_ends_the_search_at_once() {
    let Some(reference) = real_searcher() else {
        return;
    };
    let game = common::game_of(&serde_json::json!({"root_fen": "startpos", "moves": ["e2e4"]}));
    let values: Vec<(String, i32)> = game
        .position()
        .legal_moves()
        .iter()
        .map(|m| (m.uci(), 0))
        .collect();
    // This fake never answers a search of chosen moves before `stop`.
    let (script, started) = fake_stockfish("fast-stop", &values);
    let engines = Engines::launch_with(&script, 2, true).expect("fake Stockfish");
    if engines.fast.is_none() {
        eprintln!("skipped: fewer than 4 cores");
        return;
    }
    let searcher = Searcher::new(Arc::clone(reference.net()), Some(engines), Vec::new());
    let settings = Settings {
        white_rating: 1500,
        black_rating: 1500,
        source: RatingSource::Fide,
        cadence: Cadence::Blitz,
        base: None,
        increment: None,
        move_evals: false,
        position_eval: PositionEval::Network,
        deepening: false,
        human_lines: false,
        human_replies: usize::MAX,
    };
    let stop = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&stop);
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let r = searcher.search(&game, &settings, &Go::default(), &flag);
        let _ = tx.send(r.map(|a| a.is_some()).map_err(|e| e.to_string()));
    });
    let t0 = Instant::now();
    while !started.exists() {
        assert!(t0.elapsed() < Duration::from_secs(60), "pass 2 not started");
        std::thread::sleep(Duration::from_millis(10));
    }
    std::thread::sleep(Duration::from_millis(100));
    stop.store(true, Ordering::SeqCst);
    let answered = rx
        .recv_timeout(Duration::from_secs(3))
        .expect("the search still runs 3 s after stop")
        .expect("search");
    assert!(!answered, "an answer after stop");
}

/// The body in half precision stays close to the full one.
#[cfg(feature = "metal")]
#[test]
fn the_half_precision_body_stays_close() {
    let Some(models) = std::env::var_os("TOBY_MODELS") else {
        eprintln!("skipped: TOBY_MODELS not set");
        return;
    };
    let load = |half| Net::load_with(Path::new(&models), Device::Metal, 1, half).expect("network");
    let (full, half) = (load(false), load(true));
    assert!(half.half() && !full.half());
    let planes = vec![0.5f32; 112 * 64];
    let extra = [0.1f32; 36];
    let wdl = |n: &Net| {
        let t = n.body(&planes, &extra, 1).expect("body");
        n.value(&t, &[0.0, 0.0, 0.0, 0.0, 0.0, 1.0]).expect("value")[0]
    };
    for (a, b) in wdl(&full).iter().zip(wdl(&half)) {
        assert!((a - b).abs() < 0.2, "{a} and {b}");
    }
}

/// B on the reference's 2 threads and Stockfish, None (the test skipped)
/// without them.
fn real_searcher() -> Option<Searcher> {
    let require = std::env::var("TOBY_REQUIRE_MODEL").as_deref() == Ok("1");
    let (Some(models), Some(sf)) = (
        std::env::var_os("TOBY_MODELS"),
        std::env::var_os("STOCKFISH"),
    ) else {
        assert!(
            !require,
            "TOBY_REQUIRE_MODEL=1 but TOBY_MODELS or STOCKFISH is not set"
        );
        eprintln!("skipped: TOBY_MODELS or STOCKFISH not set");
        return None;
    };
    let threads = search::network_threads(0);
    let net = Arc::new(Net::load(Path::new(&models), Device::Cpu, threads).expect("network"));
    let engines = Engines::launch(Path::new(&sf), threads).expect("Stockfish");
    Some(Searcher::new(net, Some(engines), Vec::new()))
}

/// Human Lines on, children computed, no Deepening.
fn human_lines_settings(white_rating: u32, black_rating: u32) -> Settings {
    Settings {
        white_rating,
        black_rating,
        source: RatingSource::Fide,
        cadence: Cadence::Classical,
        base: None,
        increment: None,
        move_evals: true,
        position_eval: PositionEval::Toby2,
        deepening: false,
        human_lines: true,
        human_replies: usize::MAX,
    }
}

/// `game` after `line`.
fn played(game: &Game, line: &[&str]) -> Game {
    let mut g = game.clone();
    for u in line {
        g.push_uci(u).expect("a legal move");
    }
    g
}

/// `got` is `alone`'s move, or ties it within `PROB_TOL` (the batches and
/// the single pass differ in the last bits).
fn same_move(got: &str, alone: &Answer, what: &str) {
    let p = |u: &str| {
        alone
            .legal
            .iter()
            .zip(alone.probabilities())
            .find(|(m, _)| *m == u)
            .map_or(f64::NAN, |(_, p)| p)
    };
    let best = alone.best_move();
    assert!(
        got == best || (p(best) - p(got)).abs() < PROB_TOL,
        "{what}: {got} ({}) against B alone's {best} ({})",
        p(got),
        p(best)
    );
}

/// Human Lines, equal ratings and no clock (the child's context is then its
/// own): each child's reply is network B's move there, value inputs masked.
#[test]
fn each_reply_is_network_b_alone_in_the_child() {
    let Some(searcher) = real_searcher() else {
        return;
    };
    let game = common::game_of(&serde_json::json!({"root_fen": "startpos", "moves": ["e2e4"]}));
    let settings = human_lines_settings(1800, 1800);
    let go = Go::default();
    let stop = Arc::new(AtomicBool::new(false));
    let answer = searcher
        .search(&game, &settings, &go, &stop)
        .expect("search")
        .expect("an answer");
    let c = answer.children.expect("the per-move W/D/L");
    assert!(!c.replies.is_empty(), "no reply");
    for (u, r) in &c.replies {
        assert!(c.moves.contains(u), "{u} has a reply, not a W/D/L");
        let alone = searcher
            .network_alone(&played(&game, &[u.as_str()]), &settings, &go)
            .expect("B alone");
        same_move(r, &alone, u);
    }
}

/// The lines' growth takes each mover's context from the root's, as the
/// children do: after an odd number of moves the root's `child()` (clocks
/// swapped, rating gap bounded from the root's side), after an even number
/// the root's own, which is then `network_alone`'s.
#[test]
fn human_moves_take_each_movers_context_from_the_root() {
    let Some(searcher) = real_searcher() else {
        return;
    };
    // A gap far above `MAX_ELO_GAP` and clocks far apart: the contexts differ.
    let settings = human_lines_settings(2800, 800);
    let go = Go {
        clock: Some((600.0, 20.0)),
        ..Go::default()
    };
    // Positions where the level and the clock weigh on the human move.
    let roots = [
        "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N2N2/PP2BPPP/R2QKB1R w KQ - 0 9",
        "2r2rk1/pp1bqppp/2n1pn2/3p4/3P4/P1NBPN2/1PQ2PPP/R4RK1 w - - 3 14",
        "8/5pk1/6p1/3R4/5P2/6P1/r5KP/8 w - - 0 45",
    ];
    let stop = Arc::new(AtomicBool::new(false));
    let mut odd = Vec::new();
    for fen in roots {
        let game = common::game_of(&serde_json::json!({"root_fen": fen, "moves": []}));
        let answer = searcher
            .search(&game, &settings, &go, &stop)
            .expect("search")
            .expect("an answer");
        let replies = answer.children.expect("the per-move W/D/L").replies;
        assert!(!replies.is_empty(), "no reply in {fen}");
        let firsts: Vec<Vec<String>> = replies.iter().map(|(u, _)| vec![u.clone()]).collect();
        let got = searcher
            .human_moves(&game, &settings, &go, &firsts)
            .expect("human moves");
        for ((u, r), m) in replies.iter().zip(&got) {
            if m.as_deref() != Some(r.as_str()) {
                odd.push(format!("{fen} {u}: {m:?} against the child's {r}"));
            }
        }
        let seconds: Vec<Vec<String>> = replies
            .iter()
            .map(|(u, r)| vec![u.clone(), r.clone()])
            .collect();
        let got = searcher
            .human_moves(&game, &settings, &go, &seconds)
            .expect("human moves");
        for (line, m) in seconds.iter().zip(&got) {
            let moves: Vec<&str> = line.iter().map(String::as_str).collect();
            let alone = searcher
                .network_alone(&played(&game, &moves), &settings, &go)
                .expect("B alone");
            let what = format!("{fen} {}", line.join(" "));
            same_move(m.as_deref().expect("a move"), &alone, &what);
        }
    }
    // After one move, the children's context: their reply.
    assert!(odd.is_empty(), "{odd:#?}");
}

fn env_number(k: &str) -> Option<usize> {
    std::env::var(k).ok().and_then(|v| v.parse().ok())
}

fn mean_max(v: &[f64]) -> (f64, f64) {
    let m = v.iter().sum::<f64>() / v.len().max(1) as f64;
    (m, v.iter().copied().fold(0.0, f64::max))
}

/// The whole search, network B and Stockfish, against the reference's dump
/// lines. `TOBY_E2E_PREFIX`: the cases whose id starts with it;
/// `TOBY_E2E_EVERY=k`: one case in k (ids in order); `TOBY_E2E_LIMIT`: at most
/// that many cases.
#[test]
fn end_to_end() {
    let require = std::env::var("TOBY_REQUIRE_MODEL").as_deref() == Ok("1");
    let (Some(models), Some(sf)) = (
        std::env::var_os("TOBY_MODELS"),
        std::env::var_os("STOCKFISH"),
    ) else {
        assert!(
            !require,
            "TOBY_REQUIRE_MODEL=1 but TOBY_MODELS or STOCKFISH is not set"
        );
        eprintln!("skipped: TOBY_MODELS or STOCKFISH not set");
        return;
    };
    // The front end's counts: B on `cpu_threads`, the engines' rule on the reference's.
    let threads = search::network_threads(0);
    let cpu = search::cpu_threads(0);
    let net = Arc::new(Net::load(Path::new(&models), Device::Cpu, cpu).expect("network"));
    let cases = cases();
    let dumps = by_id("dump.jsonl");
    let every = env_number("TOBY_E2E_EVERY").unwrap_or(1).max(1);
    let limit = env_number("TOBY_E2E_LIMIT").unwrap_or(usize::MAX);
    let prefix = std::env::var("TOBY_E2E_PREFIX").unwrap_or_default();
    let mut ids: Vec<&String> = dumps.keys().filter(|k| k.starts_with(&prefix)).collect();
    ids.sort();
    let ids: Vec<&String> = ids.into_iter().step_by(every).take(limit).collect();
    // The reference's label (network file, runtime) starts every path line.
    let label: Vec<(String, String)> = dumps
        .values()
        .flatten()
        .find_map(|d| d["path"].as_object())
        .map(|m| {
            m.iter()
                .take_while(|(k, _)| *k != "candidates")
                .map(|(k, v)| (k.clone(), v.as_str().unwrap_or_default().to_string()))
                .collect()
        })
        .unwrap_or_default();
    let engines = Engines::launch(Path::new(&sf), threads).expect("Stockfish");
    eprintln!(
        "end to end: {} cases, network threads {cpu}, second engine {}, third engine {}",
        ids.len(),
        engines.spec.is_some(),
        engines.spec3.is_some()
    );
    let mut searcher = Searcher::new(net, Some(engines), label);
    let dir = std::env::temp_dir().join(format!("toby-e2e-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temporary directory");
    let mut st = Stats::default();
    let (total, t_all) = (ids.len(), Instant::now());
    for (k, cid) in ids.into_iter().enumerate() {
        let case = &cases[cid];
        let want = dump_lines(&dumps, cid);
        let game = common::game_of(case);
        let (settings, go) = (settings_of(case), go_of(case, &game));
        let file = dir.join(format!("{k}.jsonl"));
        searcher.set_dump(Some(file.clone()));
        let stop = Arc::new(AtomicBool::new(false));
        let tc = Instant::now();
        let root = searcher
            .search(&game, &settings, &go, &stop)
            .unwrap_or_else(|e| panic!("{cid}: {e}"));
        if let Some(root) = &root {
            searcher.deepen(&game, &settings, &go, root, &stop);
        }
        st.case_seconds.push(tc.elapsed().as_secs_f64());
        let got: Vec<Value> = std::fs::read_to_string(&file)
            .unwrap_or_default()
            .lines()
            .map(|l| serde_json::from_str(l).expect("our dump line"))
            .collect();
        let _ = std::fs::remove_file(&file);
        // B alone on a line's position, for the ties of the candidates.
        let mut masked = |line: &Value| -> Vec<(String, f64)> {
            let mut c = case.clone();
            c["moves"] = line["moves"].clone();
            let a = searcher
                .network_alone(&common::game_of(&c), &settings, &go)
                .unwrap_or_else(|e| panic!("{cid}: network alone: {e}"));
            a.legal
                .iter()
                .cloned()
                .zip(a.prior_probabilities())
                .collect()
        };
        let mut left: Vec<&Value> = got.iter().collect();
        let (mut pairs, mut unmatched) = (Vec::new(), 0);
        for w in &want {
            match left.iter().position(|g| line_key(g) == line_key(w)) {
                Some(i) => pairs.push((left.remove(i), w)),
                None => unmatched += 1,
            }
        }
        unmatched += left.len();
        let before = st.explained.len();
        for (g, w) in pairs.iter().filter(|(_, w)| w.get("deepened").is_none()) {
            let at = format!("{cid} seq {}", w["seq"]);
            compare_search(&at, g, w, &mut st, &mut masked);
        }
        let explained = st.explained.len() > before;
        for (g, w) in pairs.iter().filter(|(_, w)| w.get("deepened").is_some()) {
            compare_deepened(cid, &g["deepened"], &w["deepened"], &mut st, explained);
        }
        if unmatched > 0 {
            let what = format!(
                "{cid}: {unmatched} dump lines without their match ({} ours, {} the reference's)",
                got.len(),
                want.len()
            );
            if explained {
                st.explained.push(format!("{what}: a search above differs"));
            } else {
                st.lines_missing += unmatched;
                eprintln!("{what}");
            }
        }
        if (k + 1) % 20 == 0 || k + 1 == total {
            eprintln!(
                "end to end: {}/{total} cases in {:.0} s, {}/{} searches the same, {} explained, {} not",
                k + 1,
                t_all.elapsed().as_secs_f64(),
                st.same,
                st.searches,
                st.explained.len(),
                st.unexplained.len()
            );
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    for d in &st.explained {
        eprintln!("explained: {d}");
    }
    for d in &st.unexplained {
        eprintln!("NOT EXPLAINED: {d}");
    }
    let (case_mean, case_max) = mean_max(&st.case_seconds);
    eprintln!("seconds per case: mean {case_mean:.3}, max {case_max:.3}");
    for (k, v) in &st.timings {
        let (m, x) = mean_max(v);
        eprintln!(
            "timing {k}: {} searches, mean {m:.3} s, max {x:.3} s",
            v.len()
        );
    }
    for (what, gap, at) in &st.gaps {
        eprintln!("largest gap, {what}: {gap:e} at {at}");
    }
    eprintln!(
        "end to end: {} searches, {} the same ({:.2} %), {} explained differences, {} not; \
         lines missing or extra {}; paths differing {}; deepened blocks {}",
        st.searches,
        st.same,
        100.0 * st.same as f64 / st.searches.max(1) as f64,
        st.explained.len(),
        st.unexplained.len(),
        st.lines_missing,
        st.path_diff,
        st.deepened
    );
    assert!(st.searches > 0, "no search compared");
    assert!(
        st.unexplained.is_empty(),
        "{} differences without a tie",
        st.unexplained.len()
    );
    assert_eq!(st.lines_missing, 0, "dump lines missing or extra");
    assert_eq!(st.path_diff, 0, "path lines differ");
    for (what, tol) in GAPS {
        if let Some((_, gap, at)) = st.gaps.iter().find(|(w, _, _)| *w == what) {
            assert!(
                *gap <= tol,
                "end to end: {what} {gap:e} above {tol:e} at {at}"
            );
        }
    }
    assert!(
        st.same as f64 >= SAME_SHARE * st.searches as f64,
        "end to end: below {} %",
        100.0 * SAME_SHARE
    );
}
