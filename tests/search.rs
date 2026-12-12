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
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

/// docs/CONTRACT.md: value features and side inputs (f32 with transcendental functions).
const FEATURES_TOL: f64 = 1e-6;
/// Formulas, f64.
const MATH_TOL: f64 = 1e-12;
/// Network on CPU: probabilities, log-probabilities above `LOG_FLOOR`, W/D/L.
const PROB_TOL: f64 = 1e-4;
const LOG_TOL: f64 = 5e-4;
const LOG_FLOOR: f64 = 1e-6;
/// End to end: positions with the same candidates, values and best move.
const SAME_SHARE: f64 = 0.995;
/// The error of the skeleton of `src/net.rs`.
const NET_SKELETON: &str = "network not available";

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
        let Some(pass1) = recs
            .iter()
            .find(|r| r["pass"] == 1 && r["engine"] == "main")
        else {
            if !d["values"].is_null() {
                no_record += 1;
            }
            continue;
        };
        let base = values_of(&pass1["values"]);
        let spec = recs
            .iter()
            .find(|r| r["pass"] == 2 && r["engine"] == "spec");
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
        let legal = strs(&d["legal"]);
        let logp = f32s(&d["logp"]);
        let values = values_of(&d["values"]);
        let top = argmax(&legal, &logp);
        let best = search::best_valued(&values).map(str::to_string);
        let extra: Vec<&str> = std::iter::once(top.as_str())
            .chain(best.as_deref())
            .collect();
        let moves = search::child_set(&legal, &logp, &extra);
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

#[derive(Default)]
struct Stats {
    searches: usize,
    same: usize,
    diffs: Vec<String>,
    lines_missing: usize,
    max_prob: f64,
    max_log: f64,
    max_wdl: f64,
    children_moves_diff: usize,
    max_child: f64,
    max_position: f64,
    path_diff: usize,
    deepened: usize,
    deepened_moves_diff: usize,
    max_deepened: f64,
}

fn max_gap(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

fn compare_search(cid: &str, got: &Value, want: &Value, st: &mut Stats) {
    st.searches += 1;
    let legal = strs(&want["legal"]);
    assert_eq!(strs(&got["legal"]), legal, "{cid}: legal moves");
    assert_eq!(got["E"], want["E"], "{cid}: E");
    assert_eq!(got["Eo"], want["Eo"], "{cid}: Eo");
    let (gl, wl) = (f32s(&got["logp"]), f32s(&want["logp"]));
    let same_cands = got["candidates"] == want["candidates"];
    let same_values = values_of(&got["values"]) == values_of(&want["values"])
        && got["values"].is_null() == want["values"].is_null();
    let (gb, wb) = (argmax(&legal, &gl), argmax(&legal, &wl));
    if same_cands && same_values && gb == wb {
        st.same += 1;
    } else {
        let mut probs: Vec<f64> = wl.iter().map(|&v| f64::from(v).exp()).collect();
        probs.sort_by(|a, b| b.total_cmp(a));
        st.diffs.push(format!(
            "{cid} seq {}: candidates {} / {}, values same {same_values}, best {gb} / {wb} (reference top two {:.6} {:.6})",
            want["seq"], got["candidates"], want["candidates"], probs.first().unwrap_or(&0.0), probs.get(1).unwrap_or(&0.0)
        ));
    }
    for (g, w) in gl.iter().zip(&wl) {
        let (g, w) = (f64::from(*g), f64::from(*w));
        st.max_prob = st.max_prob.max((g.exp() - w.exp()).abs());
        if w.exp() > LOG_FLOOR {
            st.max_log = st.max_log.max((g - w).abs());
        }
    }
    st.max_wdl = st.max_wdl.max(max_gap(&fs(&got["wdl"]), &fs(&want["wdl"])));
    match (got.get("evals2"), want.get("evals2")) {
        (Some(g), Some(w)) if g["moves"] == w["moves"] => {
            for u in strs(&w["moves"]) {
                st.max_child = st.max_child.max(max_gap(
                    &fs(&g["wdl"][u.as_str()]),
                    &fs(&w["wdl"][u.as_str()]),
                ));
            }
            st.max_position = st
                .max_position
                .max(max_gap(&fs(&g["position"]), &fs(&w["position"])));
        }
        (None, None) => {}
        _ => st.children_moves_diff += 1,
    }
    // The path without the network's label (the port's runtime is not torch).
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
        eprintln!("{cid}: path {} / {}", got["path"], want["path"]);
    }
}

fn compare_deepened(cid: &str, got: &Value, want: &Value, st: &mut Stats) {
    st.deepened += 1;
    if got["listed"] != want["listed"]
        || got["chosen"] != want["chosen"]
        || got["upd"].as_object().map(|m| m.len()) != want["upd"].as_object().map(|m| m.len())
    {
        st.deepened_moves_diff += 1;
        eprintln!("{cid}: deepened {got} / {want}");
        return;
    }
    for u in strs(&want["listed"]) {
        if let Some(w) = want["upd"].get(u.as_str()) {
            st.max_deepened = st
                .max_deepened
                .max(max_gap(&fs(&got["upd"][u.as_str()]), &fs(w)));
        }
    }
    st.max_deepened = st
        .max_deepened
        .max(max_gap(&fs(&got["position"]), &fs(&want["position"])));
}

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
    let threads = search::network_threads(0);
    let net = match Net::load(Path::new(&models), Device::Cpu, threads) {
        Ok(n) => Arc::new(n),
        // The skeleton of src/net.rs (before lot 3) has no network code: its
        // only error says so. Matched by text, so the test compiles with both.
        Err(e) if e.to_string() == NET_SKELETON => {
            eprintln!("skipped: the network is not available yet (src/net.rs, lot 3)");
            return;
        }
        Err(e) => panic!("network: {e}"),
    };
    let cases = cases();
    let dumps = by_id("dump.jsonl");
    let mut ids: Vec<&String> = dumps.keys().collect();
    ids.sort();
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
    let mut searcher = Searcher::new(net, Some(engines), label);
    let limit = std::env::var("TOBY_E2E_LIMIT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(usize::MAX);
    let dir = std::env::temp_dir().join(format!("toby-e2e-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temporary directory");
    let mut st = Stats::default();
    let total = ids.len().min(limit);
    for (k, cid) in ids.into_iter().take(limit).enumerate() {
        let case = &cases[cid];
        let want = dump_lines(&dumps, cid);
        let game = common::game_of(case);
        let (settings, go) = (settings_of(case), go_of(case, &game));
        let file = dir.join(format!("{k}.jsonl"));
        searcher.set_dump(Some(file.clone()));
        let stop = Arc::new(AtomicBool::new(false));
        let root = searcher
            .search(&game, &settings, &go, &stop)
            .unwrap_or_else(|e| panic!("{cid}: {e}"));
        if let Some(root) = &root {
            searcher.deepen(&game, &settings, &go, root, &stop);
        }
        let got: Vec<Value> = std::fs::read_to_string(&file)
            .unwrap_or_default()
            .lines()
            .map(|l| serde_json::from_str(l).expect("our dump line"))
            .collect();
        let _ = std::fs::remove_file(&file);
        st.lines_missing += want.len().abs_diff(got.len());
        for (g, w) in got.iter().zip(&want) {
            match (g.get("deepened"), w.get("deepened")) {
                (Some(gd), Some(wd)) => compare_deepened(cid, gd, wd, &mut st),
                (None, None) => compare_search(cid, g, w, &mut st),
                _ => st.lines_missing += 1,
            }
        }
        if (k + 1) % 20 == 0 || k + 1 == total {
            eprintln!(
                "end to end: {}/{total} cases, {}/{} searches the same",
                k + 1,
                st.same,
                st.searches
            );
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    for d in &st.diffs {
        eprintln!("difference: {d}");
    }
    eprintln!(
        "end to end: {} searches, {} the same ({:.2} %); lines missing or extra {}; largest gaps: probabilities {:e}, \
         log-probabilities {:e}, W/D/L {:e}, children W/D/L {:e}, position {:e}, deepened {:e}; children lists differing {}, \
         paths differing {}, deepened blocks {} ({} with other moves)",
        st.searches,
        st.same,
        100.0 * st.same as f64 / st.searches.max(1) as f64,
        st.lines_missing,
        st.max_prob,
        st.max_log,
        st.max_wdl,
        st.max_child,
        st.max_position,
        st.max_deepened,
        st.children_moves_diff,
        st.path_diff,
        st.deepened,
        st.deepened_moves_diff
    );
    assert!(st.searches > 0, "no search compared");
    assert!(
        st.same as f64 >= SAME_SHARE * st.searches as f64,
        "end to end: below {} %",
        100.0 * SAME_SHARE
    );
}
