// SPDX-License-Identifier: AGPL-3.0-only

//! Tests of the Stockfish driver: replay of the reference transcripts,
//! hand-written transcripts for each reading rule, the real Stockfish.

use std::collections::BTreeMap;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use notichess_toby::stockfish::*;
use serde_json::Value;

const KIWIPETE: &str = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";
const BACK_RANK: &str = "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1";

fn strings(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| (*s).to_string()).collect()
}

fn values(pairs: &[(&str, i32)]) -> Values {
    pairs.iter().map(|(k, v)| ((*k).to_string(), *v)).collect()
}

/// `info depth <d> multipv <rank> score <score> nodes <n> pv <moves>`
fn info(depth: u32, rank: u32, score: &str, nodes: u64, pv: &str) -> String {
    format!("info depth {depth} seldepth {depth} multipv {rank} score {score} nodes {nodes} nps 1000 hashfull 0 tbhits 0 time 5 pv {pv}")
}

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

fn find_files(dir: &Path, name: &str, depth: u32, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() && depth > 0 {
            find_files(&path, name, depth - 1, out);
        } else if path.file_name().is_some_and(|n| n == name) {
            out.push(path);
        }
    }
}

/// `stockfish.jsonl` of the committed subset and of `$TOBY_FIXTURES`.
fn fixture_files() -> Vec<PathBuf> {
    let mut found = Vec::new();
    let committed = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    find_files(&committed, "stockfish.jsonl", 3, &mut found);
    if let Ok(dir) = std::env::var("TOBY_FIXTURES") {
        find_files(Path::new(&dir), "stockfish.jsonl", 3, &mut found);
    }
    found
}

fn require_model() -> bool {
    std::env::var("TOBY_REQUIRE_MODEL").is_ok_and(|v| v == "1")
}

fn str_list(v: &Value) -> Vec<String> {
    v.as_array()
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default()
}

fn value_of(values: &Values, key: &str) -> i32 {
    values.iter().find(|e| e.0 == key).expect("move present").1
}

/// `[[uci, cp], ...]` in the order recorded; None for null.
fn expected_values(v: &Value) -> Option<Values> {
    Some(
        v.as_array()?
            .iter()
            .map(|p| {
                (
                    p[0].as_str().expect("uci").to_string(),
                    i32::try_from(p[1].as_i64().expect("cp")).expect("cp fits"),
                )
            })
            .collect(),
    )
}

/// FEN of the `position` line of a transcript (`startpos` gives the start FEN).
fn fen_of(sent: &[String]) -> String {
    let line = sent
        .iter()
        .find(|l| l.starts_with("position "))
        .expect("a position line");
    match line.strip_prefix("position fen ") {
        Some(fen) => fen.to_string(),
        None => START_FEN.to_string(),
    }
}

/// A planner in the state of a fresh engine, as the reference was when it recorded a case.
fn fresh_protocol() -> Protocol {
    Protocol::new(vec![
        parse_option_line("name Threads type spin default 1 min 1 max 1024").unwrap(),
        parse_option_line("name Hash type spin default 16 min 1 max 33554432").unwrap(),
        parse_option_line("name Clear Hash type button").unwrap(),
        parse_option_line("name Ponder type check default false").unwrap(),
        parse_option_line("name MultiPV type spin default 1 min 1 max 256").unwrap(),
    ])
}

#[test]
fn replays_reference_transcripts() {
    let files = fixture_files();
    if files.is_empty() {
        assert!(
            !require_model(),
            "TOBY_REQUIRE_MODEL=1 but no stockfish.jsonl found"
        );
        eprintln!("skipped: no stockfish.jsonl fixture");
        return;
    }
    let mut checked = 0;
    for file in files {
        let text = std::fs::read_to_string(&file).expect("readable fixture");
        // One Protocol per reference engine process, its searches in `seq` order.
        // The reference runs several jobs at once: each has its own `main`,
        // `spec`, `level`... engines, told apart by `process`.
        let mut engines: BTreeMap<String, Vec<Value>> = BTreeMap::new();
        for line in text.lines().filter(|l| !l.trim().is_empty()) {
            let rec: Value = serde_json::from_str(line).expect("valid JSON line");
            let key = format!(
                "{}/{}",
                rec["process"].as_str().unwrap_or(""),
                rec["engine"].as_str().unwrap_or("main")
            );
            engines.entry(key).or_default().push(rec);
        }
        // The committed subset keeps only some cases, so an engine's searches
        // have gaps there: after a gap the engine's state (MultiPV, game) is
        // unknown, the planner is brought back in step by planning the search
        // without comparing its commands (values are still compared). The
        // full sets have no gap.
        // The subset lives in tests/fixtures (committed) and in the `ci`
        // directory of a full reference run.
        let subset = file
            .components()
            .any(|c| c.as_os_str() == "tests" || c.as_os_str() == "ci");
        let mut gaps = 0;
        for (engine, mut recs) in engines {
            recs.sort_by_key(|r| r["seq"].as_u64().unwrap_or(0));
            let mut proto = fresh_protocol();
            let mut previous: Option<u64> = None;
            for rec in recs {
                let seq = rec["seq"].as_u64().expect("seq");
                let in_step = seq == 0 || previous == Some(seq - 1);
                previous = Some(seq);
                if !in_step {
                    gaps += 1;
                }
                let id = format!("{} {engine} #{}", rec["id"], rec["seq"]);
                let sent = str_list(&rec["sent"]);
                let received = str_list(&rec["received"]);
                let nodes = rec["nodes"].as_u64().expect("nodes");
                let n = usize::try_from(rec["legal"].as_u64().expect("legal")).unwrap();
                let fen = fen_of(&sent);
                let want = expected_values(&rec["values"]);
                let mut expect = Vec::new();
                if rec["seq"].as_u64() == Some(0) {
                    let threads = sent
                        .iter()
                        .find_map(|l| l.strip_prefix("setoption name Threads value "))
                        .map_or(1, |v| v.parse().expect("Threads"));
                    expect.extend(proto.launch_lines(threads, None).expect("launch"));
                }
                let recorded: Vec<String> = sent.iter().filter(|l| *l != "uci").cloned().collect();
                if rec["pass"].as_i64() == Some(1) {
                    expect.extend(proto.plan_pass1(&fen, nodes, n).expect("plan").lines());
                    if in_step {
                        assert_eq!(expect, recorded, "pass 1 commands of {id}");
                    }
                    let got = parse_pass1(received.iter().map(String::as_str), n, nodes)
                        .map(|r| r.values);
                    assert_eq!(got, want, "pass 1 values of {id}");
                } else {
                    let moves = str_list(&rec["searchmoves"]);
                    expect.extend(proto.plan_pass2(&fen, nodes, &moves).expect("plan").lines());
                    if in_step {
                        assert_eq!(expect, recorded, "pass 2 commands of {id}");
                    }
                    let got = parse_pass2(received.iter().map(String::as_str));
                    // A speculative search the reference did not use (its
                    // moves were not the final candidates) was dropped
                    // there: no values to compare, and none reach the output.
                    let dropped = rec["used"].as_bool() == Some(false) && want.is_none();
                    if !dropped {
                        assert_eq!(Some(got), want, "pass 2 values of {id}");
                    }
                }
                checked += 1;
            }
        }
        assert!(
            subset || gaps == 0,
            "{gaps} gaps in the searches of an engine in {}",
            file.display()
        );
        eprintln!("{}: {gaps} gaps", file.display());
    }
    eprintln!("replayed {checked} transcripts");
}

// ---------------------------------------------------------------------------
// Commands
// ---------------------------------------------------------------------------

#[test]
fn builds_the_reference_commands() {
    assert_eq!(position_command(START_FEN), "position startpos");
    assert_eq!(
        position_command(BACK_RANK),
        format!("position fen {BACK_RANK}")
    );
    assert_eq!(go_command(150_000, None), "go nodes 150000");
    assert_eq!(
        go_command(250_000, Some(&strings(&["e2e4", "d2d4"]))),
        "go nodes 250000 searchmoves e2e4 d2d4"
    );
    assert_eq!(
        go_command(1, Some(&[])),
        "go nodes 1 searchmoves 0000",
        "empty list"
    );
    assert_eq!(
        setoption_command("Clear Hash", None),
        "setoption name Clear Hash"
    );
    assert_eq!(
        setoption_command("Hash", Some("64")),
        "setoption name Hash value 64"
    );
}

#[test]
fn plans_the_search_sequence_of_python_chess() {
    let mut p = fresh_protocol();
    assert_eq!(
        p.launch_lines(1, None).unwrap(),
        strings(&["setoption name Hash value 64"])
    );
    // First search: MultiPV changes, new game.
    let a = p.plan_pass1(START_FEN, 150_000, 20).unwrap();
    assert_eq!(
        a.lines(),
        strings(&[
            "setoption name Clear Hash",
            "setoption name MultiPV value 20",
            "ucinewgame",
            "isready",
            "position startpos",
            "go nodes 150000",
        ])
    );
    assert!(a.new_game);
    // Pass 1 again, same MultiPV: neither MultiPV nor ucinewgame.
    let b = p.plan_pass1(KIWIPETE, 150_000, 20).unwrap();
    assert_eq!(
        b.lines(),
        strings(&[
            "setoption name Clear Hash",
            &format!("position fen {KIWIPETE}"),
            "go nodes 150000",
        ])
    );
    assert!(!b.new_game);
    // Pass 2: always a new game.
    let c = p
        .plan_pass2(KIWIPETE, 250_000, &strings(&["e2a6", "d5e6", "g2g3"]))
        .unwrap();
    assert_eq!(
        c.lines(),
        strings(&[
            "setoption name Clear Hash",
            "setoption name MultiPV value 3",
            "ucinewgame",
            "isready",
            &format!("position fen {KIWIPETE}"),
            "go nodes 250000 searchmoves e2a6 d5e6 g2g3",
        ])
    );
    // Pass 1 after a pass 2: a new game again (game object differs from None).
    let d = p.plan_pass1(KIWIPETE, 150_000, 3).unwrap();
    assert!(d.new_game);
    assert_eq!(
        d.pre,
        strings(&["setoption name Clear Hash", "ucinewgame", "isready"]),
        "MultiPV 3 is unchanged"
    );
}

#[test]
fn threads_are_sent_only_when_not_the_default() {
    let mut p = fresh_protocol();
    assert_eq!(
        p.launch_lines(4, None).unwrap(),
        strings(&[
            "setoption name Threads value 4",
            "setoption name Hash value 256"
        ])
    );
    assert_eq!(
        fresh_protocol().launch_lines(4, Some(32)).unwrap(),
        strings(&[
            "setoption name Threads value 4",
            "setoption name Hash value 32"
        ]),
        "the hash asked for"
    );
    assert_eq!(
        fresh_protocol().launch_lines(4, Some(16)).unwrap(),
        strings(&["setoption name Threads value 4"]),
        "the engine's own default is not sent"
    );
}

#[test]
fn out_of_range_and_unknown_options_are_errors() {
    let mut p = fresh_protocol();
    let mut out = Vec::new();
    assert!(matches!(
        p.set_option(&mut out, "MultiPV", OptValue::Int(0)),
        Err(StockfishError::InvalidOption(_))
    ));
    assert!(matches!(
        p.set_option(&mut out, "Nope", OptValue::Int(1)),
        Err(StockfishError::UnsupportedOption(_))
    ));
}

#[test]
fn reads_option_lines() {
    let o = parse_option_line("name Hash type spin default 16 min 1 max 33554432").unwrap();
    assert_eq!(o.name, "Hash");
    assert_eq!(
        o.kind,
        OptionKind::Spin {
            min: Some(1),
            max: Some(33_554_432)
        }
    );
    assert_eq!(o.default.as_deref(), Some("16"));
    let b = parse_option_line("name Clear Hash type button").unwrap();
    assert_eq!(
        (b.name.as_str(), b.kind, b.default),
        ("Clear Hash", OptionKind::Button, None)
    );
}

#[test]
fn reads_versions() {
    assert_eq!(parse_version("Stockfish 19"), Some((19, 0)));
    assert_eq!(parse_version("Stockfish 19.1"), Some((19, 1)));
    assert_eq!(parse_version("Stockfish 17.1 extra"), Some((17, 1)));
    assert_eq!(parse_version("Stockfish 19-dev"), None);
    assert_eq!(parse_version("Komodo 14"), None);
    assert!(version_warning("Stockfish 19").is_none());
    assert!(version_warning("Stockfish 20").is_none());
    assert!(version_warning("Stockfish 18").is_some());
    assert!(version_warning("Stockfish 19-dev").is_some());
}

// ---------------------------------------------------------------------------
// Pass 1 reading rules
// ---------------------------------------------------------------------------

const BUDGET: u64 = 1000;

fn run1(lines: &[String], n: usize) -> Option<Pass1Result> {
    parse_pass1(lines.iter().map(String::as_str), n, BUDGET)
}

#[test]
fn pass1_takes_the_deepest_complete_depth_within_the_budget() {
    let lines = vec![
        "info string NNUE evaluation using nn-xxxx.nnue".to_string(),
        info(8, 1, "cp 10", 300, "e2e4 e7e5"),
        info(8, 2, "cp -5", 310, "d2d4 d7d5"),
        info(9, 1, "cp 20", 900, "e2e4 e7e5"),
        info(9, 2, "cp -15", 950, "d2d4 d7d5"),
        // Depth 10 is complete but over budget.
        info(10, 1, "cp 30", 1500, "e2e4 e7e5"),
        info(10, 2, "cp -25", 1600, "d2d4 d7d5"),
        "bestmove e2e4".to_string(),
    ];
    let r = run1(&lines, 2).unwrap();
    assert_eq!(r.values, values(&[("e2e4", 20), ("d2d4", -15)]));
    assert_eq!(r.detail.depth, Some(9));
    assert_eq!(r.detail.nodes, Some(950), "maximum seen at that depth");
}

#[test]
fn pass1_incomplete_depth_is_not_a_candidate() {
    let lines = vec![
        info(8, 1, "cp 10", 300, "e2e4"),
        info(8, 2, "cp -5", 310, "d2d4"),
        info(9, 1, "cp 20", 400, "e2e4"), // depth 9 has only one move
    ];
    let r = run1(&lines, 2).unwrap();
    assert_eq!(r.detail.depth, Some(8));
    assert_eq!(r.values, values(&[("e2e4", 10), ("d2d4", -5)]));
}

#[test]
fn pass1_bounds_do_not_count_from_depth_8() {
    let lines = vec![
        info(8, 1, "cp 10", 300, "e2e4"),
        info(8, 2, "cp -5 upperbound", 310, "d2d4"),
    ];
    // Depth 8 never completes with exact lines: the last values cover both moves.
    let r = run1(&lines, 2).unwrap();
    assert_eq!(r.values, values(&[("e2e4", 10), ("d2d4", -5)]));
    assert_eq!(r.detail.depth, Some(8), "max depth seen in per");
    let lines = vec![
        info(8, 1, "cp 10", 300, "e2e4"),
        info(8, 2, "cp -5", 310, "d2d4"),
        info(9, 1, "cp 99 lowerbound", 320, "e2e4"),
    ];
    let r = run1(&lines, 2).unwrap();
    assert_eq!(
        value_of(&r.values, "e2e4"),
        10,
        "a bound at depth 9 does not replace the exact value"
    );
}

#[test]
fn pass1_mates_are_ten_thousand() {
    let lines = vec![
        info(8, 1, "mate 3", 300, "a1a8"),
        info(8, 2, "mate -2", 310, "g1f1"),
        info(8, 3, "mate 0", 320, "g1h1"),
    ];
    let r = run1(&lines, 3).unwrap();
    assert_eq!(
        r.values,
        values(&[("a1a8", 10_000), ("g1f1", -10_000), ("g1h1", -10_000)])
    );
    assert_eq!(r.detail.mate["a1a8"], Some(3));
    assert_eq!(r.detail.mate["g1f1"], Some(-2));
}

#[test]
fn pass1_over_budget_everywhere_takes_the_shallowest_complete_depth() {
    let lines = vec![
        info(8, 1, "cp 10", 2000, "e2e4"),
        info(8, 2, "cp -5", 2100, "d2d4"),
        info(9, 1, "cp 20", 3000, "e2e4"),
        info(9, 2, "cp -15", 3100, "d2d4"),
    ];
    let r = run1(&lines, 2).unwrap();
    assert_eq!(r.detail.depth, Some(8));
    assert_eq!(r.values, values(&[("e2e4", 10), ("d2d4", -5)]));
}

#[test]
fn pass1_reemitted_lines_at_the_stop_overwrite_depth_d_minus_1() {
    let lines = vec![
        info(8, 1, "cp 10", 300, "e2e4"),
        info(8, 2, "cp -5", 310, "d2d4"),
        info(9, 1, "cp 20", 900, "e2e4"),
        // The stop re-emits depth 8 lines with other values and more nodes.
        info(8, 2, "cp -7", 1200, "d2d4"),
        info(8, 1, "cp 11", 1300, "e2e4"),
    ];
    let r = run1(&lines, 2).unwrap();
    // Depth 8 is the only complete one; its nodes are the maximum seen (1300 > 1000):
    // over budget, so it is taken as the shallowest complete depth, with the re-emitted values.
    assert_eq!(r.detail.depth, Some(8));
    assert_eq!(r.detail.nodes, Some(1300));
    assert_eq!(r.values, values(&[("e2e4", 11), ("d2d4", -7)]));
}

#[test]
fn pass1_without_checkpoint_uses_the_last_values_when_they_cover_every_move() {
    let lines = vec![
        info(3, 1, "cp 10", 30, "e2e4"),
        info(4, 2, "cp -5", 40, "d2d4"),
        info(5, 1, "cp 12", 50, "e2e4"),
    ];
    let r = run1(&lines, 2).unwrap();
    assert_eq!(r.values, values(&[("e2e4", 12), ("d2d4", -5)]));
    assert_eq!(r.detail.depth, Some(0));
    assert_eq!(r.detail.nodes, Some(0));
}

#[test]
fn pass1_without_enough_lines_gives_nothing() {
    assert!(run1(&[], 2).is_none());
    assert!(run1(&[info(9, 1, "cp 10", 30, "e2e4")], 2).is_none());
    // Lines without pv or score are ignored.
    let lines = vec![
        "info depth 12 multipv 1 nodes 5".to_string(),
        "info depth 12 multipv 1 pv e2e4".to_string(),
        "info depth 12 multipv 1 score cp 3".to_string(),
        "info string pv e2e4 score cp 3".to_string(),
    ];
    assert!(run1(&lines, 1).is_none());
}

#[test]
fn pass1_calls_back_each_complete_iteration() {
    let mut parser = Pass1Parser::new(2, BUDGET);
    assert!(parser.feed(&info(8, 1, "cp 10", 300, "e2e4")).is_none());
    let (d, v) = parser.feed(&info(8, 2, "cp -5", 310, "d2d4")).unwrap();
    assert_eq!((d, v), (8, values(&[("e2e4", 10), ("d2d4", -5)])));
    assert!(
        parser.feed(&info(7, 1, "cp 1", 1, "e2e4")).is_none(),
        "below depth 8"
    );
}

#[test]
fn pass1_keeps_twelve_half_moves_of_the_line() {
    let pv = "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f8e7 f1e1 b7b5 a4b3 d7d6";
    let r = run1(&[info(8, 1, "cp 10", 1, pv)], 1).unwrap();
    assert_eq!(
        r.detail.pv["e2e4"],
        "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6 e1g1 f8e7 f1e1 b7b5"
    );
}

// ---------------------------------------------------------------------------
// Pass 2 reading rules
// ---------------------------------------------------------------------------

#[test]
fn pass2_takes_the_last_line_of_each_rank_without_filters() {
    let lines = [
        info(5, 1, "cp 10", 100, "e2e4 e7e5"),
        info(5, 2, "cp -5", 110, "d2d4 d7d5"),
        info(9, 1, "cp 40 lowerbound", 900, "e2e4 e7e5"), // bound: still taken
        info(7, 2, "cp -3", 910, "d2d4 d7d5"),            // shallower: still taken
        "bestmove e2e4".to_string(),
    ];
    assert_eq!(
        parse_pass2(lines.iter().map(String::as_str)),
        values(&[("e2e4", 40), ("d2d4", -3)])
    );
}

#[test]
fn pass2_merges_keys_per_rank_like_python_chess() {
    // A later line without pv updates the score only: the earlier pv stays.
    let lines = [
        info(5, 1, "cp 10", 100, "e2e4 e7e5"),
        "info depth 6 multipv 1 score cp 55 nodes 200".to_string(),
        info(5, 2, "mate 2", 110, "d2d4"),
    ];
    assert_eq!(
        parse_pass2(lines.iter().map(String::as_str)),
        values(&[("e2e4", 55), ("d2d4", 10_000)])
    );
}

#[test]
fn pass2_without_lines_is_empty() {
    assert!(parse_pass2(["bestmove e2e4"]).is_empty());
}

// ---------------------------------------------------------------------------
// Cache
// ---------------------------------------------------------------------------

#[test]
fn cache_key_has_the_reference_layout() {
    let history = strings(&[
        "a2a3", "a7a6", "b2b3", "b7b6", "c2c3", "c7c6", "d2d3", "d7d6", "e2e3",
    ]);
    assert_eq!(
        cache_key("FEN", &history, &pass1_budget(150_000), 1, "Stockfish 19"),
        "FEN|a7a6 b2b3 b7b6 c2c3 c7c6 d2d3 d7d6 e2e3|150000|1|Stockfish 19|v3"
    );
    assert_eq!(
        cache_key(
            "FEN",
            &[],
            &pass2_budget(250_000, &strings(&["e2e4", "d2d4"])),
            1,
            "Stockfish 19"
        ),
        "FEN||ext250000:e2e4,d2d4|1|Stockfish 19|v3"
    );
}

#[test]
fn cache_drops_the_least_recently_used() {
    let cache = SfCache::new(2);
    let put = |k: &str| cache.put(k, values(&[("e2e4", 1)]), Detail::default());
    put("a");
    put("b");
    assert!(cache.get("a").is_some(), "a becomes the most recently used");
    put("c");
    assert!(cache.get("b").is_none(), "b was the least recently used");
    assert!(cache.get("a").is_some() && cache.get("c").is_some());
    assert_eq!(cache.len(), 2);
    let off = SfCache::new(0);
    off.put("a", values(&[]), Detail::default());
    assert!(off.get("a").is_none());
}

// ---------------------------------------------------------------------------
// Errors at launch
// ---------------------------------------------------------------------------

#[test]
fn launch_errors_are_typed() {
    let missing = Path::new("/nonexistent/stockfish");
    assert!(matches!(
        Stockfish::launch(missing, &LaunchOptions::default()),
        Err(StockfishError::NotFound(_))
    ));
    // A real program that is not a UCI engine: `true` exits at once.
    for candidate in ["/usr/bin/true", "/bin/true"] {
        if Path::new(candidate).is_file() {
            assert!(matches!(
                Stockfish::launch(Path::new(candidate), &LaunchOptions::default()),
                Err(StockfishError::NotUci(_))
            ));
            return;
        }
    }
}

// ---------------------------------------------------------------------------
// The real Stockfish
// ---------------------------------------------------------------------------

fn stockfish_path() -> Option<PathBuf> {
    match std::env::var("STOCKFISH") {
        Ok(p) if Path::new(&p).is_file() => Some(PathBuf::from(p)),
        _ => {
            assert!(
                !require_model(),
                "TOBY_REQUIRE_MODEL=1 but STOCKFISH is not set"
            );
            eprintln!("skipped: STOCKFISH not set");
            None
        }
    }
}

#[test]
fn real_stockfish_values_are_stable_and_cached() {
    let Some(path) = stockfish_path() else {
        return;
    };
    let cache = Arc::new(SfCache::new(100));
    let opts = LaunchOptions {
        threads: 1,
        hash_mb: None,
        cache: Some(cache.clone()),
    };
    let a = Stockfish::launch(&path, &opts).expect("launch");
    assert!(
        a.version_warning().is_none(),
        "tested with Stockfish 19: {}",
        a.name()
    );
    let never = AtomicBool::new(false);
    let pos = Position {
        fen: START_FEN,
        history: &[],
    };
    let mut depths = Vec::new();
    let first = a
        .pass1(&pos, 20, 20_000, &never, &mut |d, v| {
            depths.push((d, v.len()))
        })
        .unwrap()
        .expect("values");
    assert_eq!(first.values.len(), 20);
    assert!(depths.iter().all(|(_, n)| *n == 20));
    assert_eq!(cache.len(), 1);

    // Another engine without the cache: same values (hash cleared, one thread, same order).
    let b = Stockfish::launch(&path, &LaunchOptions::default()).expect("launch");
    let again = b
        .pass1(&pos, 20, 20_000, &never, &mut |_, _| {})
        .unwrap()
        .expect("values");
    assert_eq!(first.values, again.values);
    assert_eq!(first.detail.depth, again.detail.depth);

    // Pass 2 on the same engine after pass 1 (new game, MultiPV 3), then the cache.
    let cands = strings(&["e2e4", "d2d4", "g1f3"]);
    let p2 = a
        .pass2(&pos, &cands, 20_000, &never)
        .unwrap()
        .expect("values");
    assert_eq!(p2.len(), 3);
    let p2b = b
        .pass2(&pos, &cands, 20_000, &never)
        .unwrap()
        .expect("values");
    assert_eq!(p2, p2b, "same values on another engine");
    assert_eq!(cache.len(), 2);
    // Pass 1 after pass 2 still works (MultiPV back to 20).
    let b2 = b
        .pass1(
            &Position {
                fen: KIWIPETE,
                history: &[],
            },
            48,
            20_000,
            &never,
            &mut |_, _| {},
        )
        .unwrap()
        .expect("values");
    assert_eq!(b2.values.len(), 48);
}

#[test]
fn real_stockfish_finds_a_mate_and_cancels() {
    let Some(path) = stockfish_path() else {
        return;
    };
    let sf = Stockfish::launch(&path, &LaunchOptions::default()).expect("launch");
    let never = AtomicBool::new(false);
    let pos = Position {
        fen: BACK_RANK,
        history: &[],
    };
    let v = sf
        .pass2(&pos, &strings(&["a1a8", "g1f1"]), 20_000, &never)
        .unwrap()
        .expect("values");
    assert_eq!(value_of(&v, "a1a8"), 10_000);
    let stop = AtomicBool::new(true);
    assert!(sf
        .pass1(&pos, 20, 150_000, &stop, &mut |_, _| {})
        .unwrap()
        .is_none());
    // The engine is still in sync after a cancelled search.
    assert!(sf
        .pass2(&pos, &strings(&["a1a8", "g1f1"]), 20_000, &never)
        .unwrap()
        .is_some());
}

// ---------------------------------------------------------------------------
// Order, compact detail, planner, input checks
// ---------------------------------------------------------------------------

#[test]
fn pass1_keeps_the_multipv_order_not_the_alphabetical_one() {
    let lines = [
        info(8, 1, "cp -5", 100, "d2d4 d7d5"),
        info(8, 2, "cp 10", 110, "a2a3 a7a6"),
    ];
    let r = run1(&lines, 2).unwrap();
    assert_eq!(r.values, values(&[("d2d4", -5), ("a2a3", 10)]));
    let mut parser = Pass1Parser::new(2, BUDGET);
    parser.feed(&lines[0]);
    let (_, at_depth) = parser.feed(&lines[1]).unwrap();
    assert_eq!(at_depth, r.values, "on_depth gets the same order");
    // Pass 2: rank order.
    let two = [info(5, 1, "cp 1", 1, "d2d4"), info(5, 2, "cp 2", 1, "a2a3")];
    assert_eq!(
        parse_pass2(two.iter().map(String::as_str)),
        values(&[("d2d4", 1), ("a2a3", 2)])
    );
}

#[test]
fn cache_returns_the_same_order() {
    let cache = SfCache::new(4);
    let v = values(&[("d2d4", 1), ("a2a3", 1), ("c2c3", 1)]);
    cache.put("k", v.clone(), Detail::default());
    assert_eq!(cache.get("k").unwrap().values, v);
}

fn ten_moves() -> Vec<String> {
    let spec = [
        ("a2a3", "cp 5"),
        ("a2a4", "cp 5"),
        ("b2b3", "mate 3"),
        ("b2b4", "cp -1"),
        ("c2c3", "cp 7"),
        ("c2c4", "cp -9"),
        ("d2d3", "cp 0"),
        ("d2d4", "cp 3"),
        ("e2e3", "cp -20"),
        ("e2e4", "cp -30"),
    ];
    spec.iter()
        .enumerate()
        .map(|(i, (m, score))| {
            let pv = format!("{m} a7a6 a3a4 a6a5 b2b3 b7b6 c2c3 c7c6 d2d3 d7d6");
            info(8, u32::try_from(i + 1).unwrap(), score, 100, &pv)
        })
        .collect()
}

#[test]
fn compact_detail_keeps_what_the_reference_cache_keeps() {
    let r = run1(&ten_moves(), 10).unwrap();
    let c = compact_detail(&r);
    // 8 best by a stable sort: ties (a2a3, a2a4) keep the MultiPV order.
    let kept: Vec<&str> = c.pv.keys().map(String::as_str).collect();
    let mut want = vec![
        "b2b3", "c2c3", "a2a3", "a2a4", "d2d4", "d2d3", "b2b4", "c2c4",
    ];
    want.sort_unstable();
    assert_eq!(kept, want);
    assert_eq!(
        c.pv["a2a3"], "a2a3 a7a6 a3a4 a6a5 b2b3 b7b6 c2c3 c7c6",
        "8 half-moves"
    );
    assert_eq!(c.mate.len(), 1, "only the mates that exist");
    assert_eq!(c.mate["b2b3"], Some(3));
    assert_eq!((c.depth, c.nodes), (Some(8), Some(100)));
    // The 8th place goes to the earlier of equal values.
    let tie: Values = (0..9).map(|i| (format!("a2a{}", i % 8 + 1), 1)).collect();
    let r = Pass1Result {
        values: tie,
        detail: Detail::default(),
    };
    let c = compact_detail(&r);
    assert_eq!(c.pv.len(), 8);
    assert_eq!(c.pv["a2a1"], "a2a1", "default pv is the move itself");
}

#[test]
fn planner_pass2_twice_sends_the_new_game_again_but_not_an_unchanged_multipv() {
    let mut p = fresh_protocol();
    let cands = strings(&["e2e4", "d2d4"]);
    let a = p.plan_pass2(START_FEN, 250_000, &cands).unwrap();
    assert!(a
        .pre
        .contains(&"setoption name MultiPV value 2".to_string()));
    let b = p.plan_pass2(KIWIPETE, 250_000, &cands).unwrap();
    assert_eq!(
        b.lines(),
        strings(&[
            "setoption name Clear Hash",
            "ucinewgame",
            "isready",
            &format!("position fen {KIWIPETE}"),
            "go nodes 250000 searchmoves e2e4 d2d4",
        ])
    );
}

#[test]
fn line_breaks_are_refused() {
    let mut p = fresh_protocol();
    assert!(matches!(
        p.plan_pass1("8/8/8/8/8/8/8/8 w - - 0 1\nquit", 1, 1),
        Err(StockfishError::InvalidInput(_))
    ));
    assert!(matches!(
        p.plan_pass2(START_FEN, 1, &strings(&["e2e4\rquit"])),
        Err(StockfishError::InvalidInput(_))
    ));
}

// ---------------------------------------------------------------------------
// A fake UCI engine (shell script): the exact lines written to a process
// ---------------------------------------------------------------------------

#[cfg(unix)]
mod fake_engine {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    pub struct Fake {
        pub script: PathBuf,
        pub log: PathBuf,
    }

    /// `go_body` and `stop_body` are shell commands run on `go` and `stop`.
    pub fn make(name: &str, go_body: &str, stop_body: &str) -> Fake {
        let dir = std::env::temp_dir().join(format!("toby-fake-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let log = dir.join("log.txt");
        let script = dir.join("engine.sh");
        let _ = std::fs::remove_file(&log);
        let text = format!(
            r##"#!/bin/sh
LOG='{log}'
while IFS= read -r line; do
  echo "$line" >> "$LOG"
  case "$line" in
    uci) echo "id name Stockfish 19"; echo "option name Threads type spin default 1 min 1 max 1024"; echo "option name Hash type spin default 16 min 1 max 33554432"; echo "option name Clear Hash type button"; echo "option name MultiPV type spin default 1 min 1 max 256"; echo uciok;;
    isready) sleep 0.2; echo "# readyok" >> "$LOG"; echo readyok;;
    go*) {go_body} ;;
    stop) {stop_body} ;;
  esac
done
"##,
            log = log.display()
        );
        let mut f = std::fs::File::create(&script).unwrap();
        f.write_all(text.as_bytes()).unwrap();
        f.sync_all().unwrap();
        drop(f);
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
        Fake { script, log }
    }

    pub fn launch(f: &Fake, opts: &LaunchOptions) -> Stockfish {
        // A script just written can be "text file busy" while another test forks.
        for _ in 0..20 {
            match Stockfish::launch(&f.script, opts) {
                Ok(sf) => return sf,
                Err(StockfishError::Spawn { .. }) => {
                    std::thread::sleep(std::time::Duration::from_millis(100));
                }
                Err(e) => panic!("launch: {e}"),
            }
        }
        panic!("cannot start the fake engine");
    }

    pub fn log(f: &Fake) -> Vec<String> {
        std::fs::read_to_string(&f.log)
            .unwrap_or_default()
            .lines()
            .map(str::to_string)
            .collect()
    }
}

#[cfg(unix)]
#[test]
fn fake_engine_receives_the_exact_lines_and_cache_hits_do_not_touch_it() {
    use fake_engine::*;
    // Noise first (info string with invalid UTF-8, garbage), then two exact lines.
    let go = r#"printf 'info string caf\377 x\n'; echo garbage; echo "info depth 8 multipv 1 score cp -5 nodes 100 pv d2d4 d7d5"; echo "info depth 8 multipv 2 score cp 10 nodes 110 pv a2a3 a7a6"; echo "bestmove d2d4""#;
    let fake = make("normal", go, ":");
    let cache = Arc::new(SfCache::new(10));
    let sf = launch(
        &fake,
        &LaunchOptions {
            threads: 1,
            hash_mb: None,
            cache: Some(cache),
        },
    );
    assert_eq!(sf.name(), "Stockfish 19");
    let never = AtomicBool::new(false);
    let pos = Position {
        fen: START_FEN,
        history: &[],
    };
    let r = sf
        .pass1(&pos, 2, 1000, &never, &mut |_, _| {})
        .unwrap()
        .unwrap();
    assert_eq!(r.values, values(&[("d2d4", -5), ("a2a3", 10)]));
    let expected = strings(&[
        "uci",
        "setoption name Hash value 64",
        "setoption name Clear Hash",
        "setoption name MultiPV value 2",
        "ucinewgame",
        "isready",
        "# readyok", // the engine answered before `position` was written
        "position startpos",
        "go nodes 1000",
    ]);
    assert_eq!(log(&fake), expected);
    let again = sf
        .pass1(&pos, 2, 1000, &never, &mut |_, _| {})
        .unwrap()
        .unwrap();
    assert_eq!(again.values, r.values, "same order from the cache");
    assert_eq!(again.detail, compact_detail(&r));
    assert_eq!(log(&fake), expected, "nothing written on a cache hit");
}

#[cfg(unix)]
#[test]
fn fake_engine_is_stopped_on_cancel_and_ignores_lines_until_bestmove() {
    use fake_engine::*;
    let go = r#"echo "info depth 8 multipv 1 score cp 1 nodes 1 pv e2e4""#;
    let fake = make("cancel", go, r#"echo "bestmove e2e4""#);
    let sf = launch(&fake, &LaunchOptions::default());
    let stop = AtomicBool::new(true);
    let pos = Position {
        fen: START_FEN,
        history: &[],
    };
    assert!(sf
        .pass1(&pos, 1, 1000, &stop, &mut |_, _| {})
        .unwrap()
        .is_none());
    let lines = log(&fake);
    assert_eq!(&lines[lines.len() - 2..], ["go nodes 1000", "stop"]);
}

#[cfg(unix)]
#[test]
fn fake_engine_death_gives_engine_exited_now_and_later() {
    use fake_engine::*;
    let fake = make("die", "exit 0", ":");
    let sf = launch(&fake, &LaunchOptions::default());
    let never = AtomicBool::new(false);
    let pos = Position {
        fen: START_FEN,
        history: &[],
    };
    let first = sf.pass1(&pos, 2, 1000, &never, &mut |_, _| {});
    assert!(
        matches!(first, Err(StockfishError::EngineExited)),
        "{first:?}"
    );
    let later = sf.pass2(&pos, &strings(&["e2e4", "d2d4"]), 1000, &never);
    assert!(
        matches!(later, Err(StockfishError::EngineExited)),
        "{later:?}"
    );
}

#[test]
fn real_stockfish_does_not_depend_on_what_it_searched_before() {
    let Some(path) = stockfish_path() else {
        return;
    };
    let never = AtomicBool::new(false);
    let kiwi = Position {
        fen: KIWIPETE,
        history: &[],
    };
    let used = Stockfish::launch(&path, &LaunchOptions::default()).expect("launch");
    let start = Position {
        fen: START_FEN,
        history: &[],
    };
    used.pass1(&start, 20, 20_000, &never, &mut |_, _| {})
        .unwrap();
    used.pass2(&kiwi, &strings(&["e2a6", "d5e6"]), 20_000, &never)
        .unwrap();
    let a = used
        .pass1(&kiwi, 48, 20_000, &never, &mut |_, _| {})
        .unwrap()
        .unwrap();
    let fresh = Stockfish::launch(&path, &LaunchOptions::default()).expect("launch");
    let b = fresh
        .pass1(&kiwi, 48, 20_000, &never, &mut |_, _| {})
        .unwrap()
        .unwrap();
    assert_eq!(a.values, b.values);
}
