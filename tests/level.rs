// SPDX-License-Identifier: AGPL-3.0-only

//! `toby level` (lot 7): the pure part without the network (command, loss
//! classes, context, number formats), then parity with the reference's
//! `level.jsonl` (curves, `dist` lines, end lines, errors).
//!
//! The parity tests need the converted models (with `toby2_level.onnx`) in
//! `$TOBY_MODELS`; without them they are skipped with a message, unless
//! `TOBY_REQUIRE_MODEL=1`. `--nocapture` prints the measured maxima.

use notichess_toby::board::{Game, Position};
use notichess_toby::encoding::Cadence;
use notichess_toby::level::{
    self, ctx_vec, dist_line, end_line, error_lines, format_g6, loss_bin, parse_command, ply,
    LevelNet, LevelRequest, LevelService, ValuesMode, LEVEL_FILE,
};
use notichess_toby::net::{Device, Net, META_FILE};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, OnceLock};
use tract_onnx::prelude::RunOptions;

/// The CONTRACT.md line "level curve": 1.1e-3 absolute on CPU, 2.1e-3 on GPU (the two
/// summed network terms at their own tolerance, plus the rounding of `.4f`).
#[cfg(not(any(feature = "cuda", feature = "metal")))]
const CURVE_TOL: f64 = 1.1e-3;
#[cfg(any(feature = "cuda", feature = "metal"))]
const CURVE_TOL: f64 = 2.1e-3;
/// The move term alone, unrounded (mode "values none"): about twice the CPU maximum measured
/// on the full set (1.02e-3), as CONTRACT.md fixes its tolerances; the parity test prints the
/// maximum it measures. Well inside the network's 5e-3 in log.
#[cfg(not(any(feature = "cuda", feature = "metal")))]
const TERM_TOL: f64 = 2e-3;
#[cfg(any(feature = "cuda", feature = "metal"))]
const TERM_TOL: f64 = 4e-3;
/// Move probabilities of a `dist` line: 1e-4 on CPU (the "level curve" line), the GPU row of
/// the network tolerances (1e-3) on GPU.
#[cfg(not(any(feature = "cuda", feature = "metal")))]
const PROB_TOL: f64 = 1e-4;
#[cfg(any(feature = "cuda", feature = "metal"))]
const PROB_TOL: f64 = 1e-3;

#[cfg(feature = "cuda")]
const DEVICE: Device = Device::Cuda;
#[cfg(all(feature = "metal", not(feature = "cuda")))]
const DEVICE: Device = Device::Metal;
#[cfg(not(any(feature = "cuda", feature = "metal")))]
const DEVICE: Device = Device::Cpu;

// ---- the pure part

#[test]
fn g6_is_python_g() {
    for (x, want) in [
        (0.0, "0"),
        (1.0, "1"),
        (0.5, "0.5"),
        (0.18477, "0.18477"),
        (0.0823664, "0.0823664"),
        (0.866911, "0.866911"),
        (0.000123456789, "0.000123457"),
        (0.0000123456789, "1.23457e-05"),
        (1e-7, "1e-07"),
        (9.999996e-5, "0.0001"),
        (123456.7, "123457"),
        (1234567.0, "1.23457e+06"),
        (2.5e-10, "2.5e-10"),
        (1e-100, "1e-100"),
    ] {
        assert_eq!(format_g6(x), want, "{x}");
    }
}

#[test]
fn loss_classes() {
    // ES(1500, v) = 100 / (1 + exp(-0.00363 v)): 0 against -2 / -10 / -30 lose 0.18 / 0.91 / 2.7 points.
    assert_eq!(loss_bin(Some(0), Some(-2)).map(|b| b.0), Some(1));
    assert_eq!(loss_bin(Some(0), Some(-10)).map(|b| b.0), Some(2));
    assert_eq!(loss_bin(Some(0), Some(-30)).map(|b| b.0), Some(3));
    assert_eq!(loss_bin(Some(0), Some(-100)).map(|b| b.0), Some(4));
    assert_eq!(loss_bin(Some(0), Some(-200)).map(|b| b.0), Some(5));
    assert_eq!(loss_bin(Some(0), Some(-400)).map(|b| b.0), Some(6));
    assert_eq!(loss_bin(Some(0), Some(-1000)).map(|b| b.0), Some(7));
    // The best move is raised to the played one: no loss.
    let (k, es) = loss_bin(Some(10), Some(40)).expect("values");
    assert_eq!(k, 0);
    let (_, es_same) = loss_bin(Some(40), Some(40)).expect("values");
    assert_eq!(es, es_same);
    // Mates stay uncapped, other values are capped at +-2000.
    assert_eq!(loss_bin(Some(10000), Some(-10000)).map(|b| b.0), Some(7));
    // 25000 is a mate (10000), 9500 is capped at 2000: ES 100 against 99.93, a loss of 0.07 point.
    assert_eq!(loss_bin(Some(25000), Some(9500)).map(|b| b.0), Some(1));
    assert_eq!(
        loss_bin(Some(2500), Some(2000)).map(|b| b.0),
        Some(0),
        "above the cap is the cap"
    );
    // ES(1500, 0) / 100.
    let (_, half) = loss_bin(Some(0), Some(0)).expect("values");
    assert!((half - 0.5).abs() < 1e-12);
    // Missing values.
    assert_eq!(loss_bin(None, Some(0)), None);
    assert_eq!(loss_bin(Some(0), None), None);
}

#[test]
fn context_vector() {
    let v = ctx_vec(0.25, 21, "rapid", 30, 1.5);
    assert_eq!(v[0], 0.25);
    assert_eq!(v[1], 0.21);
    assert_eq!(&v[2..5], &[0.0, 1.0, 0.0]);
    assert_eq!(v[5], (30.0f64).ln() as f32);
    assert_eq!(v[6], 1.5);
    assert_eq!(&ctx_vec(0.0, 0, "blitz", 1, 0.0)[2..5], &[0.0, 0.0, 1.0]);
    assert_eq!(
        &ctx_vec(0.0, 0, "classical", 1, 0.0)[2..5],
        &[1.0, 0.0, 0.0]
    );
}

#[test]
fn ply_follows_the_fen_move_number() {
    let at = |fen: &str| ply(&Position::from_fen(fen).expect("fen"));
    assert_eq!(
        at("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
        0
    );
    assert_eq!(
        at("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"),
        1
    );
    assert_eq!(
        at("rnbq1rk1/1pp3b1/p3pn1p/5pp1/2BP4/P1N1P3/1PQB1PPP/2KR2NR b - - 0 11"),
        21
    );
}

#[test]
fn command_parsing() {
    let p = |s: &str| parse_command(&s.split_whitespace().collect::<Vec<_>>());
    assert_eq!(
        p("toby level move e2e4 best 10.7 played -3 cadence RAPID dist 1800"),
        Ok(LevelRequest {
            uci: "e2e4".into(),
            best: Some(10),
            played: Some(-3),
            cadence: Some("rapid".into()),
            dist: Some(1800),
        })
    );
    assert_eq!(p("toby level move e2e4").map(|r| r.best), Ok(None));
    let usage = "usage: toby level move <uci> [best <cp> played <cp>] [cadence classical|rapid|blitz] [dist <elo>]";
    assert_eq!(p("toby level e1g1"), Err(usage.to_string()));
    assert_eq!(p("toby level move"), Err(usage.to_string()));
    assert_eq!(
        p("toby level move e2e4 foo 1"),
        Err("unknown keyword foo".into())
    );
    assert_eq!(
        p("toby level move e2e4 best"),
        Err("list index out of range".into())
    );
    assert_eq!(
        p("toby level move e2e4 best x"),
        Err("could not convert string to float: 'x'".into())
    );
}

#[test]
fn default_cadence_follows_the_time_control() {
    assert_eq!(level::default_cadence(Cadence::Rapid), "rapid");
    assert_eq!(level::default_cadence(Cadence::Blitz), "blitz");
    assert_eq!(level::default_cadence(Cadence::Classical), "classical");
    // Bullet is not a cadence of the level model: classical.
    assert_eq!(level::default_cadence(Cadence::Bullet), "classical");
}

#[test]
fn float_syntax_of_the_values() {
    let p = |s: &str| parse_command(&s.split_whitespace().collect::<Vec<_>>());
    // Python's `float()`: `_` between digits, exponent, sign, dot forms; `int()` truncates.
    let req = p("toby level move e2e4 best 1_000 played -1e2 dist 1e10").expect("parsed");
    assert_eq!(
        (req.best, req.played, req.dist),
        (Some(1000), Some(-100), Some(10_000_000_000))
    );
    assert_eq!(
        p("toby level move e2e4 best +.5e1 played 5.").map(|r| (r.best, r.played)),
        Ok((Some(5), Some(5)))
    );
    for bad in ["_1", "1_", "1__0", "1_.5"] {
        assert_eq!(
            p(&format!("toby level move e2e4 best {bad}")),
            Err(format!("could not convert string to float: '{bad}'"))
        );
    }
    assert_eq!(
        dist_line(10_000_000_000, &[]),
        "info string toby dist 10000000000"
    );
}

#[test]
fn output_lines() {
    assert_eq!(
        end_line(ValuesMode::Searched {
            best: -99,
            played: -99
        }),
        "info string toby level end model toby2-level-v1 values searched best -99 played -99"
    );
    assert_eq!(
        end_line(ValuesMode::Given),
        "info string toby level end model toby2-level-v1 values given"
    );
    assert_eq!(
        error_lines("illegal move e1e3"),
        [
            "info string toby level error illegal move e1e3",
            "info string toby level end model toby2-level-v1 values none"
        ]
    );
    // Most probable first, legal order on a tie.
    let d = vec![
        ("a2a3".to_string(), 0.25f32),
        ("b2b3".to_string(), 0.5),
        ("c2c3".to_string(), 0.25),
    ];
    assert_eq!(
        dist_line(1500, &d),
        "info string toby dist 1500 b2b3 0.5 a2a3 0.25 c2c3 0.25"
    );
    let curve: Vec<f32> = (0..73).map(|i| -(i as f32) / 100.0).collect();
    let line = level::curve_line("e2e4", &curve);
    assert!(line.starts_with("info string toby level e2e4 1200 -0.0000 1250 -0.0200 1300 -0.0400 "));
    assert!(line.ends_with(" 3000 -0.7200"));
}

#[test]
fn load_errors_name_the_file() {
    let dir = std::env::temp_dir().join("toby-level-test-empty");
    std::fs::create_dir_all(&dir).expect("temp dir");
    let err =
        LevelNet::load(&dir, Device::Cpu, &RunOptions::default(), 1024).expect_err("no model here");
    assert!(err.to_string().contains(level::LEVEL_META_FILE), "{err}");
}

// ---- parity with the reference

fn require_model() -> bool {
    std::env::var("TOBY_REQUIRE_MODEL").as_deref() == Ok("1")
}

fn models_dir() -> Option<PathBuf> {
    match std::env::var_os("TOBY_MODELS").map(PathBuf::from) {
        Some(d) if d.join(META_FILE).exists() && d.join(LEVEL_FILE).exists() => Some(d),
        _ if require_model() => panic!("TOBY_MODELS holds no {META_FILE} and {LEVEL_FILE}"),
        _ => {
            eprintln!("skipped: TOBY_MODELS not set or without network B and the level graph");
            None
        }
    }
}

fn service() -> Option<&'static LevelService> {
    static SERVICE: OnceLock<Option<LevelService>> = OnceLock::new();
    SERVICE
        .get_or_init(|| {
            let dir = models_dir()?;
            let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
            let net = Net::load(&dir, DEVICE, threads).unwrap_or_else(|e| panic!("{e}"));
            Some(LevelService::load(Arc::new(net), &dir, DEVICE).unwrap_or_else(|e| panic!("{e}")))
        })
        .as_ref()
}

/// The error line of a command on `fen` (no values to search, none given).
fn error_of(
    service: &LevelService,
    fen: &str,
    command: &str,
    search: Option<level::Search<'_>>,
) -> String {
    let game = Game::from_position_command(&format!("fen {fen}")).expect("fen");
    let tokens: Vec<&str> = command.split_whitespace().collect();
    let req = parse_command(&tokens).expect("command");
    let lines = service.answer(&game, &req, "classical", search);
    assert_eq!(lines.len(), 2, "{lines:?}");
    lines[0]
        .strip_prefix("info string toby level error ")
        .unwrap_or_else(|| panic!("not an error: {lines:?}"))
        .to_string()
}

const START: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

/// `Move.from_uci` (python-chess 1.11.2) and the legality test: the reference's texts.
#[test]
fn move_errors_in_the_reference_words() {
    let Some(service) = service() else {
        return;
    };
    let e = |uci: &str| error_of(service, START, &format!("toby level move {uci}"), None);
    assert_eq!(
        e("e2e"),
        "expected uci string to be of length 4 or 5: 'e2e'"
    );
    assert_eq!(
        e("e2e4e4"),
        "expected uci string to be of length 4 or 5: 'e2e4e4'"
    );
    assert_eq!(e("e2e2"), "invalid uci (use 0000 for null moves): 'e2e2'");
    assert_eq!(e("e2z4"), "invalid uci: 'e2z4'");
    assert_eq!(e("e7e8x"), "invalid uci: 'e7e8x'");
    assert_eq!(e("X@e4"), "invalid uci: 'X@e4'");
    assert_eq!(e("P@e4"), "illegal move P@e4");
    assert_eq!(e("0000"), "illegal move 0000");
    assert_eq!(e("e2e5"), "illegal move e2e5");
}

/// Castling written king takes rook: the first test accepts it exactly when the castling is
/// legal, then `curve` refuses the raw move (the reference's `v[u]` and `moves.index`).
#[test]
fn castling_written_king_takes_rook() {
    let Some(service) = service() else {
        return;
    };
    let legal = "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1";
    let blocked = "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/RN2K2R w KQkq - 0 1";
    let valued = |_: &Game| {
        Ok(Some(vec![
            ("e1g1".to_string(), 10),
            ("a2a3".to_string(), 20),
        ]))
    };
    // Searched values are keyed by the standard castling: `e1h1` has none.
    assert_eq!(
        error_of(
            service,
            legal,
            "toby level move e1h1",
            Some(&valued as level::Search<'_>)
        ),
        "'e1h1'"
    );
    // Given values: the raw move is not among the legal ones.
    assert_eq!(
        error_of(service, legal, "toby level move e1h1 best 0 played 0", None),
        "illegal move e1h1"
    );
    // Castling illegal (a piece between): refused at the first test.
    assert_eq!(
        error_of(
            service,
            blocked,
            "toby level move e1a1 best 0 played 0",
            None
        ),
        "illegal move e1a1"
    );
}

fn strings(v: &Value) -> Vec<&str> {
    v.as_array()
        .map(|a| a.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default()
}

/// The `toby level` / `toby dist` lines of a reference answer, one block per
/// command, each ending with its `toby level end` line.
fn blocks(received: &Value) -> Vec<Vec<&str>> {
    let mut out = vec![Vec::new()];
    for line in strings(received) {
        if line.starts_with("info string toby level") || line.starts_with("info string toby dist") {
            out.last_mut().expect("block").push(line);
            if line.starts_with("info string toby level end") {
                out.push(Vec::new());
            }
        }
    }
    out.retain(|b| !b.is_empty());
    out
}

/// The blocks of `row` in the order of its items. A syntax error prints on
/// receipt, so in a batch it comes BEFORE the answers of the earlier commands:
/// those items take the block equal to their error text, the others the
/// remaining blocks in order.
fn blocks_by_item(row: &Value) -> Vec<Vec<&str>> {
    let items = row["items"].as_array().expect("items");
    let mut rest = blocks(&row["received"]);
    let mut taken: Vec<Option<Vec<&str>>> = items
        .iter()
        .map(|item| {
            let tokens: Vec<&str> = item["command"]
                .as_str()
                .expect("command")
                .split_whitespace()
                .collect();
            let text = parse_command(&tokens).err()?;
            let want = error_lines(&text);
            let at = rest.iter().position(|b| b.iter().eq(want.iter()))?;
            Some(rest.remove(at))
        })
        .collect();
    let mut rest = rest.into_iter();
    let out: Vec<Vec<&str>> = taken
        .iter_mut()
        .map(|t| t.take().or_else(|| rest.next()).unwrap_or_default())
        .collect();
    assert!(
        out.iter().all(|b| !b.is_empty()),
        "{}: a command has no answer",
        row["id"]
    );
    assert!(
        rest.next().is_none(),
        "{}: more answers than commands",
        row["id"]
    );
    out
}

/// The default cadence of a row: its Time Control option through `level::default_cadence`.
fn default_cadence_of(options: &Value) -> &'static str {
    level::default_cadence(match options["Time Control"].as_str() {
        Some("Rapid") => Cadence::Rapid,
        Some("Blitz") => Cadence::Blitz,
        Some("Bullet") => Cadence::Bullet,
        _ => Cadence::Classical,
    })
}

/// `elo value elo value ...` after the first `skip` words.
fn pairs(line: &str, skip: usize) -> Vec<(String, f64)> {
    let words: Vec<&str> = line.split_whitespace().skip(skip).collect();
    words
        .chunks_exact(2)
        .map(|c| (c[0].to_string(), c[1].parse().expect("number")))
        .collect()
}

/// `best` and `played` of a reference end line ("values searched best b played p").
fn searched_of(end: &str) -> Option<(i32, i32)> {
    let w: Vec<&str> = end.split_whitespace().collect();
    let at = |key: &str| {
        w.iter()
            .position(|&x| x == key)
            .and_then(|i| w.get(i + 1))
            .and_then(|v| v.parse().ok())
    };
    if w.contains(&"searched") {
        Some((at("best")?, at("played")?))
    } else {
        None
    }
}

/// The game of an item: root FEN (or `startpos`) and legal UCI moves. Not
/// `common::game_of`: `common` would be dead code here (`level.jsonl` rows need
/// no join with `cases.jsonl`).
fn game_of(item: &Value) -> Game {
    let root = item["root_fen"].as_str().unwrap_or("startpos");
    let moves: Vec<&str> = item["moves"]
        .as_array()
        .map(|a| a.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let setup = if root == "startpos" || root.is_empty() {
        "startpos".to_string()
    } else {
        format!("fen {root}")
    };
    let game = Game::from_position_command(&format!("{setup} moves {}", moves.join(" ")))
        .expect("root FEN");
    assert_eq!(game.moves().len(), moves.len(), "an illegal move in {item}");
    game
}

/// The rows of `level.jsonl` in every fixture set (committed subset, then
/// `$TOBY_FIXTURES`). Self-contained rows (each item carries its FEN): no join
/// with `cases.jsonl`, unlike `common::fixtures`.
fn require_fixtures() -> bool {
    std::env::var("TOBY_REQUIRE_FIXTURES").as_deref() == Ok("1")
}

/// The full set of references (`$TOBY_FIXTURES`) when it holds a `level.jsonl`.
fn full_set() -> Option<PathBuf> {
    let dir = PathBuf::from(std::env::var_os("TOBY_FIXTURES")?);
    let has = std::fs::read_dir(&dir)
        .map(|d| d.flatten().any(|e| e.path().join("level.jsonl").exists()))
        .unwrap_or(false);
    has.then_some(dir)
}

fn level_rows() -> Vec<Value> {
    let mut roots = vec![PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")];
    match full_set() {
        Some(dir) => roots.push(dir),
        None => {
            assert!(
                !require_fixtures(),
                "TOBY_REQUIRE_FIXTURES=1 but TOBY_FIXTURES holds no full set with a level.jsonl"
            );
            eprintln!(
                "full set absent: checking the committed subset{}",
                if require_model() {
                    " with the real model"
                } else {
                    ""
                }
            );
        }
    }
    let mut out = Vec::new();
    for root in roots {
        let mut sets: Vec<PathBuf> = std::fs::read_dir(&root)
            .map(|d| d.flatten().map(|e| e.path()).collect())
            .unwrap_or_default();
        sets.sort();
        for file in sets
            .iter()
            .map(|s| s.join("level.jsonl"))
            .filter(|f| f.exists())
        {
            let text = std::fs::read_to_string(&file)
                .unwrap_or_else(|e| panic!("{}: {e}", file.display()));
            out.extend(text.lines().filter(|l| !l.trim().is_empty()).map(|l| {
                serde_json::from_str::<Value>(l)
                    .unwrap_or_else(|e| panic!("{}: {e}", file.display()))
            }));
        }
    }
    assert!(
        !out.is_empty() || !require_model(),
        "TOBY_REQUIRE_MODEL=1 but no level.jsonl"
    );
    if out.is_empty() {
        eprintln!("skipped: no level.jsonl");
    }
    out
}

/// The mode "values none" (the move term alone) against `detail.move` of the reference,
/// unrounded, for every answered command.
fn values_none_term(
    service: &LevelService,
    row: &Value,
    at: usize,
    item: &Value,
    id: &str,
    worst: &mut f64,
) {
    let detail = &row["detail"][at];
    let Some(want) = detail["move"].as_array() else {
        return;
    };
    let tokens: Vec<&str> = item["command"]
        .as_str()
        .expect("command")
        .split_whitespace()
        .collect();
    let req = parse_command(&tokens).expect("command");
    let cadence = detail["cadence"].as_str().expect("cadence");
    let r = service
        .curve(&game_of(item), &req.uci, cadence, None, None, None)
        .unwrap_or_else(|e| panic!("{id}: {e}"));
    assert_eq!(r.move_logp.len(), want.len(), "{id}: move term length");
    assert!(r.loss.is_none(), "{id}: no values, no loss term");
    for (k, (g, w)) in r.move_logp.iter().zip(want).enumerate() {
        let w = w.as_f64().expect("number");
        let d = (f64::from(*g) - w).abs();
        *worst = worst.max(d);
        if d > TERM_TOL {
            eprintln!("{id}: move term {k}: {g} against {w}");
        }
    }
}

#[test]
fn parity_with_the_reference() {
    let Some(service) = service() else {
        return;
    };
    let rows = level_rows();
    if full_set().is_some() {
        // The batch whose syntax error prints before the answers: the full set must hold it.
        let found = rows.iter().any(|r| r["id"] == "limits-level-batch-errors");
        eprintln!("limits-level-batch-errors in the full set: {found}");
        assert!(found, "limits-level-batch-errors missing from the full set");
    }
    let (mut curves, mut worst_curve, mut worst_prob, mut worst_term) =
        (0usize, 0.0f64, 0.0f64, 0.0f64);
    for row in &rows {
        let items = row["items"].as_array().expect("items");
        let expected = blocks_by_item(row);
        assert_eq!(
            items.len(),
            expected.len(),
            "{}: one answer per command",
            row["id"]
        );
        for (at, (item, want)) in items.iter().zip(&expected).enumerate() {
            let id = format!("{} {}", row["id"], item["command"]);
            values_none_term(service, row, at, item, &id, &mut worst_term);
            let tokens: Vec<&str> = item["command"]
                .as_str()
                .expect("command")
                .split_whitespace()
                .collect();
            let end = want.last().expect("end line");
            let got = match parse_command(&tokens) {
                Err(text) => error_lines(&text),
                Ok(req) => {
                    let game = game_of(item);
                    // The values the reference searched are fed back: Stockfish is not under test here.
                    let searched = searched_of(end);
                    let values: Vec<(String, i32)> = searched
                        .map(|(best, played)| {
                            vec![(req.uci.clone(), played), ("best".to_string(), best)]
                        })
                        .unwrap_or_default();
                    let search = move |_: &Game| Ok(Some(values.clone()));
                    service.answer(
                        &game,
                        &req,
                        default_cadence_of(&row["options"]),
                        searched.map(|_| &search as level::Search<'_>),
                    )
                }
            };
            assert_eq!(
                got.len(),
                want.len(),
                "{id}: lines {got:?} against {want:?}"
            );
            let (got_end, want_end) = (got.last().expect("end"), end);
            assert_eq!(got_end, want_end, "{id}: end line");
            for (g, w) in got.iter().zip(want).take(want.len() - 1) {
                if w.starts_with("info string toby level error") {
                    assert_eq!(g, w, "{id}");
                } else if w.starts_with("info string toby dist") {
                    let (gp, wp) = (pairs(g, 5), pairs(w, 5));
                    assert_eq!(
                        g.split_whitespace().nth(4),
                        w.split_whitespace().nth(4),
                        "{id}: dist rating"
                    );
                    assert_eq!(gp.len(), wp.len(), "{id}: dist moves");
                    // The order of the moves is the reference's, except between two
                    // probabilities within the tolerance.
                    for (i, ((gm, _), (wm, wprob))) in gp.iter().zip(&wp).enumerate() {
                        if gm != wm {
                            let ref_p = wp.iter().find(|(m, _)| m == gm).map(|x| x.1);
                            let close = ref_p.is_some_and(|q| (q - wprob).abs() <= PROB_TOL);
                            assert!(close, "{id}: dist order at {i}: {gm} against {wm}");
                        }
                    }
                    for (m, p) in &wp {
                        let q = gp
                            .iter()
                            .find(|(n, _)| n == m)
                            .unwrap_or_else(|| panic!("{id}: move {m}"));
                        worst_prob = worst_prob.max((q.1 - p).abs());
                        assert!(
                            (q.1 - p).abs() <= PROB_TOL,
                            "{id}: p({m}) {} against {p}",
                            q.1
                        );
                    }
                } else {
                    assert_eq!(
                        g.split_whitespace().nth(4),
                        w.split_whitespace().nth(4),
                        "{id}: move"
                    );
                    let (gc, wc) = (pairs(g, 5), pairs(w, 5));
                    assert_eq!(gc.len(), wc.len(), "{id}: ratings");
                    for ((ge, gv), (we, wv)) in gc.iter().zip(&wc) {
                        assert_eq!(ge, we, "{id}");
                        worst_curve = worst_curve.max((gv - wv).abs());
                        assert!(
                            (gv - wv).abs() <= CURVE_TOL,
                            "{id}: {ge}: {gv} against {wv}"
                        );
                    }
                    curves += 1;
                }
            }
        }
    }
    assert!(curves > 0 || rows.is_empty(), "no curve compared");
    assert!(worst_term <= TERM_TOL, "move term: {worst_term}");
    eprintln!("{curves} curves, max curve difference {worst_curve:.5}, max probability difference {worst_prob:.6}, max move term difference {worst_term:.6}");
}

/// With a real Stockfish, the "searched" values are the reference's. Not a
/// network test: the values come from Stockfish 19 at 150,000 nodes.
#[test]
fn searched_values_match_the_reference() {
    let path = match std::env::var("STOCKFISH") {
        Ok(p) if Path::new(&p).is_file() => PathBuf::from(p),
        _ => {
            assert!(
                !require_model(),
                "TOBY_REQUIRE_MODEL=1 but STOCKFISH is not set"
            );
            eprintln!("skipped: STOCKFISH not set");
            return;
        }
    };
    let engine = notichess_toby::stockfish::Stockfish::launch(
        &path,
        &notichess_toby::stockfish::LaunchOptions::default(),
    )
    .unwrap_or_else(|e| panic!("{e}"));
    let cancel = AtomicBool::new(false);
    let mut checked = 0;
    for row in level_rows() {
        let items = row["items"].as_array().expect("items");
        for (item, want) in items.iter().zip(blocks_by_item(&row)) {
            let Some((best, played)) = want.last().and_then(|e| searched_of(e)) else {
                continue;
            };
            let tokens: Vec<&str> = item["command"]
                .as_str()
                .expect("command")
                .split_whitespace()
                .collect();
            let req = parse_command(&tokens).expect("command");
            let values = level::search_values(&engine, &game_of(item), &cancel)
                .unwrap_or_else(|e| panic!("{e}"))
                .expect("not cancelled");
            let top = values.iter().map(|v| v.1).max().expect("values");
            let own = values
                .iter()
                .find(|v| v.0 == req.uci)
                .expect("played move valued")
                .1;
            assert_eq!(
                (top, own),
                (best, played),
                "{} {}",
                row["id"],
                item["command"]
            );
            checked += 1;
        }
    }
    assert!(
        checked > 0 || level_rows().is_empty(),
        "no searched value compared"
    );
    eprintln!("{checked} searched values checked");
}
