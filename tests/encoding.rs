// SPDX-License-Identifier: AGPL-3.0-only

//! Encoding: parity with the reference planes and context inputs
//! (`encoding.jsonl`), and hand-checked cases of `lc0_history`,
//! `choose_transform`, `lc0_planes` and the context inputs.

use notichess_toby::board::{Color, Game};
use notichess_toby::encoding::{
    choose_transform, encode, lc0_history, log1p_sleef, rating_rbf, side_inputs, Cadence, Context,
    Venue, CANON_HECTO, CANON_HECTO_ARM, CANON_V2, CLASSICAL, FLIP, MIRROR, PLANES, TRANSPOSE,
};
use notichess_toby::rating::{side_ratings, venue, RatingSource};
use serde_json::Value;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

// ---- fixtures (docs/CONTRACT.md)

fn require_model() -> bool {
    std::env::var("TOBY_REQUIRE_MODEL").as_deref() == Ok("1")
}

fn read_jsonl(path: &Path) -> Vec<Value> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap_or_else(|e| panic!("{}: {e}", path.display())))
        .collect()
}

/// `(case, row)` of `file` in every fixture set (committed subset, then
/// `$TOBY_FIXTURES`), joined on `id` with `cases.jsonl`.
fn fixtures(file: &str) -> Vec<(Value, Value)> {
    let mut roots = vec![PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")];
    let full = std::env::var_os("TOBY_FIXTURES").map(PathBuf::from);
    match &full {
        Some(dir) => roots.push(dir.clone()),
        None if require_model() => panic!("TOBY_FIXTURES is not set"),
        None => eprintln!("skipped: TOBY_FIXTURES not set, full {file} not checked"),
    }
    let mut out = Vec::new();
    for root in roots {
        let before = out.len();
        let mut sets: Vec<PathBuf> = std::fs::read_dir(&root)
            .map(|d| d.flatten().map(|e| e.path()).collect())
            .unwrap_or_default();
        sets.sort();
        for set in sets.into_iter().filter(|s| s.join(file).exists()) {
            let cases: HashMap<String, Value> = read_jsonl(&set.join("cases.jsonl"))
                .into_iter()
                .map(|c| (c["id"].to_string(), c))
                .collect();
            for row in read_jsonl(&set.join(file)) {
                let case = cases
                    .get(&row["id"].to_string())
                    .unwrap_or_else(|| panic!("{}: no case {}", set.display(), row["id"]));
                out.push((case.clone(), row));
            }
        }
        if out.len() == before {
            if Some(&root) == full.as_ref() && require_model() {
                panic!("no {file} in {}", root.display());
            }
            eprintln!("skipped: no {file} in {}", root.display());
        }
    }
    out
}

fn game_of(case: &Value) -> Game {
    let root = case["root_fen"].as_str().unwrap_or("startpos");
    let moves: Vec<&str> = case["moves"]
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
    assert_eq!(
        game.moves().len(),
        moves.len(),
        "case {}: an illegal move",
        case["id"]
    );
    game
}

fn base64(text: &str) -> Vec<u8> {
    const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = Vec::new();
    let (mut acc, mut bits) = (0u32, 0);
    for c in text
        .bytes()
        .filter(|&c| c != b'=' && !c.is_ascii_whitespace())
    {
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

/// What the reference's options and `go` give `t2_side` and `side_ratings`
/// (`toby_uci.set_option`, `go_clock`, `T2_GO_INC`).
fn context_of(case: &Value, turn: Color) -> Context {
    let opts = &case["options"];
    let text = |name: &str| -> Option<String> {
        match &opts[name] {
            Value::String(s) => Some(s.clone()),
            Value::Null => None,
            v => Some(v.to_string()),
        }
    };
    let int = |name: &str, default: i64| {
        text(name).map_or(default, |s| s.trim().parse::<f64>().expect("number") as i64)
    };
    let white = int("White Rating", 0).max(0) as u32;
    let black = int("Black Rating", 0).max(0) as u32;
    let source = RatingSource::from_name(&text("Rating Source").unwrap_or_else(|| "FIDE".into()))
        .expect("source");
    let cadence = match text("Time Control").as_deref() {
        None | Some("Classical") => Cadence::Classical,
        Some("Rapid") => Cadence::Rapid,
        Some("Blitz") => Cadence::Blitz,
        Some("Bullet") => Cadence::Bullet,
        Some(other) => panic!("time control {other}"),
    };
    let base_opt = int("Base Time", 0).max(0);
    let inc_opt = int("Increment", -1).max(-1);
    let go: Vec<String> = match &case["go"] {
        Value::String(s) => s.split_whitespace().map(String::from).collect(),
        Value::Array(a) => a
            .iter()
            .map(|v| v.as_str().map_or_else(|| v.to_string(), String::from))
            .collect(),
        _ => Vec::new(),
    };
    let num = |key: &str| {
        go.iter()
            .position(|t| t == key)
            .and_then(|i| go.get(i + 1))
            .and_then(|v| v.parse::<f64>().ok())
    };
    let clocks = match (num("wtime"), num("btime")) {
        (Some(w), Some(b)) => Some(if turn == Color::White {
            (w / 1000.0, b / 1000.0)
        } else {
            (b / 1000.0, w / 1000.0)
        }),
        _ => None,
    };
    let go_inc = num(if turn == Color::White { "winc" } else { "binc" }).map(|v| v / 1000.0);
    let (elo, opp) = side_ratings(white, black, source, turn);
    Context {
        elo,
        elo_opp: opp.unwrap_or(elo),
        base: (base_opt != 0).then_some(base_opt as f64),
        increment: if inc_opt >= 0 {
            Some(inc_opt as f64)
        } else {
            clocks.and(go_inc)
        },
        clock: clocks.map(|c| c.0),
        clock_opp: clocks.map(|c| c.1),
        cadence,
        venue: venue(source, cadence),
    }
}

/// docs/CONTRACT.md: f32 inputs computed with transcendental functions
/// (`side`, `extra`) agree within this; everything else is identical.
const TRANSCENDENTAL_TOLERANCE: f64 = 1e-6;

/// Compares f32 values with the reference's within the contract's tolerance;
/// returns how many differ at all (expected 0: the port follows torch's own
/// operations, SLEEF's log1p included).
fn close(mine: &[f32], theirs: &Value, what: &str, id: &Value) -> usize {
    let theirs: Vec<f64> = theirs
        .as_array()
        .unwrap_or_else(|| panic!("{what}, case {id}: no array"))
        .iter()
        .map(|x| x.as_f64().expect("number"))
        .collect();
    assert_eq!(mine.len(), theirs.len(), "{what} size, case {id}");
    let mut inexact = 0;
    for (k, (&a, &b)) in mine.iter().zip(&theirs).enumerate() {
        let a = f64::from(a);
        assert!(
            (a - b).abs() <= TRANSCENDENTAL_TOLERANCE,
            "{what}[{k}], case {id}: {a} against {b}"
        );
        if a != b {
            inexact += 1;
            eprintln!("{what}[{k}], case {id}: {a:e} against {b:e}");
        }
    }
    inexact
}

#[test]
fn parity_with_the_reference_encoding() {
    let rows = fixtures("encoding.jsonl");
    let mut inexact = 0;
    for (case, row) in &rows {
        let id = &row["id"];
        let game = game_of(case);
        let fmt = row["input_format"].as_u64().expect("input_format") as u32;
        let enc = encode(&game, fmt);
        assert_eq!(
            Some(u64::from(enc.transform)),
            row["transform"].as_u64(),
            "transform, case {id}"
        );
        let bytes = base64(row["planes_b64"].as_str().expect("planes_b64"));
        let expected: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        assert_eq!(expected.len(), PLANES * 64, "planes size, case {id}");
        for (k, (a, b)) in enc.planes.iter().zip(&expected).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "plane {} square {}, case {id}",
                k / 64,
                k % 64
            );
        }
        let ctx = context_of(case, game.position().turn());
        let (opts, go) = (&case["options"], &case["go"]);
        assert_eq!(
            Some(ctx.elo),
            row["E"].as_f64(),
            "E, case {id}, {opts} go {go}"
        );
        assert_eq!(
            Some(ctx.elo_opp),
            row["Eo"].as_f64(),
            "Eo, case {id}, {opts} go {go}"
        );
        let child = ctx.child();
        inexact += close(&side_inputs(&ctx), &row["side"], "side", id);
        inexact += close(&side_inputs(&child), &row["side_child"], "side_child", id);
        inexact += close(&ctx.inputs(), &row["extra"], "extra", id);
        inexact += close(&child.inputs(), &row["extra_child"], "extra_child", id);
    }
    eprintln!(
        "encoding parity: {} positions, {inexact} context values not bit-identical",
        rows.len()
    );
}

// ---- hand-checked cases

fn game(cmd: &str) -> Game {
    Game::from_position_command(cmd).expect("position")
}

fn plane(planes: &[f32], k: usize) -> u64 {
    (0..64)
        .filter(|&sq| planes[k * 64 + sq] == 1.0)
        .fold(0, |acc, sq| acc | 1 << sq)
}

const RANK_2: u64 = 0xff00;
const RANK_7: u64 = 0xff << 48;

#[test]
fn start_position_planes() {
    let enc = encode(&game("startpos"), CANON_HECTO_ARM);
    let p = &enc.planes;
    assert_eq!(enc.transform, 0, "castling rights: no transform");
    assert_eq!(plane(p, 0), RANK_2, "our pawns");
    assert_eq!(plane(p, 5), 1 << 4, "our king e1");
    assert_eq!(plane(p, 6), RANK_7, "their pawns");
    assert_eq!(plane(p, 11), 1 << 60, "their king e8");
    assert!(
        (13..104).all(|k| plane(p, k) == 0),
        "FEN-only history: no earlier step"
    );
    assert_eq!(
        plane(p, 104),
        1 | 1 << 56,
        "O-O-O rights: a1 ours, a8 theirs"
    );
    assert_eq!(plane(p, 105), 1 << 7 | 1 << 63, "O-O rights");
    assert_eq!(plane(p, 108), 0, "no en passant");
    assert!(p[109 * 64..110 * 64].iter().all(|&v| v == 0.0));
    assert!(
        p[110 * 64..111 * 64].iter().all(|&v| v == 0.0),
        "White to move"
    );
    assert!(p[111 * 64..].iter().all(|&v| v == 1.0));
}

#[test]
fn black_to_move_is_mirrored_and_history_stops_at_a_pawn_move() {
    let g = game("startpos moves g1f3 e7e5");
    // Black's e7e5 zeroes the rule-50 counter: canonical formats stop there.
    let enc = encode(&g, CANON_HECTO_ARM);
    let p = &enc.planes;
    assert_eq!(plane(p, 0), RANK_2, "White to move: our pawns as they are");
    assert_eq!(
        plane(p, 6),
        (RANK_7 & !(1 << 52)) | 1 << 36,
        "their pawns, e5"
    );
    assert!((13..104).all(|k| plane(p, k) == 0));
    // The classical format keeps the history, each step in the mover's frame.
    let enc = encode(&g, CLASSICAL);
    let p = &enc.planes;
    // Step 1 (after g1f3, Black to move) is brought back into White's frame.
    assert_eq!(plane(p, 13), RANK_2, "step 1: our pawns");
    assert_eq!(plane(p, 14), 1 << 1 | 1 << 21, "step 1: our knights b1, f3");
    assert_eq!(plane(p, 13 + 6), RANK_7, "step 1: their pawns before e7e5");
    assert_eq!(
        plane(p, 27),
        1 << 1 | 1 << 6,
        "step 2: the start, knights b1, g1"
    );
    assert!(
        p[108 * 64..109 * 64].iter().all(|&v| v == 0.0),
        "White to move"
    );
    assert!(
        (104..108).all(|k| plane(p, k) == u64::MAX),
        "classical castling planes"
    );

    let enc = encode(&game("startpos moves e2e4"), CLASSICAL);
    assert!(
        enc.planes[108 * 64..109 * 64].iter().all(|&v| v == 1.0),
        "classical: Black to move"
    );
    let enc = encode(&game("startpos moves e2e4"), CANON_HECTO_ARM);
    assert!(
        enc.planes[110 * 64..111 * 64].iter().all(|&v| v == 1.0),
        "armageddon plane: Black to move"
    );
    let enc = encode(&game("startpos moves e2e4"), CANON_HECTO);
    assert!(
        enc.planes[110 * 64..111 * 64].iter().all(|&v| v == 0.0),
        "no armageddon plane"
    );
}

#[test]
fn rule_50_plane() {
    let g = game("fen 4k3/8/8/8/8/8/8/4K3 w - - 37 50");
    assert!(encode(&g, CANON_HECTO_ARM).planes[109 * 64..110 * 64]
        .iter()
        .all(|&v| v == 37.0f32 / 100.0));
    assert!(encode(&g, CLASSICAL).planes[109 * 64..110 * 64]
        .iter()
        .all(|&v| v == 37.0));
}

#[test]
fn en_passant_flag_follows_lc0() {
    let h = lc0_history(&game("startpos moves e2e4"));
    assert_eq!(h[1].ep, None, "no black pawn attacks e3");
    let g = game("startpos moves e2e4 d7d5 e4e5 f7f5");
    assert_eq!(lc0_history(&g)[4].ep, Some(5));
    assert_eq!(
        plane(&encode(&g, CANON_HECTO_ARM).planes, 108),
        1 << 61,
        "f-file flag on the eighth rank"
    );
    // The flag ignores pins: d4xc3 would expose the black king.
    let g = game("fen 8/8/8/8/R2p3k/8/2P5/4K3 w - - 0 1 moves c2c4");
    assert_eq!(lc0_history(&g)[1].ep, Some(2));
    // A capturable en passant square in the root FEN counts; an impossible one does not.
    assert_eq!(
        lc0_history(&game("fen 4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1"))[0].ep,
        Some(3)
    );
    assert_eq!(
        lc0_history(&game("fen 4k3/8/8/3p4/8/8/8/4K3 w - d6 0 1"))[0].ep,
        None
    );
}

#[test]
fn repetitions_and_the_v2_history() {
    let g = game("startpos moves g1f3 g8f6 f3g1 f6g8");
    let reps: Vec<u32> = lc0_history(&g).iter().map(|h| h.reps).collect();
    assert_eq!(reps, [0, 0, 0, 0, 1]);
    let p = encode(&g, CANON_HECTO_ARM).planes;
    assert_eq!(
        plane(&p, 12),
        u64::MAX,
        "repetition plane of the current step"
    );
    assert_eq!(
        plane(&p, 4 * 13),
        RANK_2,
        "the root is step 4, the rule-50 counter stops the history there"
    );
    assert_eq!(plane(&p, 4 * 13 + 12), 0);
    // CANON_V2 skips the steps that are no repetition.
    let p = encode(&g, CANON_V2).planes;
    assert!((13..104).all(|k| plane(&p, k) == 0));
}

#[test]
fn transform_branches() {
    let t = |fen: &str| {
        let h = lc0_history(&game(&format!("fen {fen}")));
        choose_transform(&h[0])
    };
    assert_eq!(
        t("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
        0,
        "castling rights"
    );
    assert_eq!(
        t("4k3/8/8/8/8/8/P7/2K5 w - - 0 1"),
        FLIP,
        "king on c1, pawns"
    );
    assert_eq!(t("4k3/8/8/8/8/8/P7/5K2 w - - 0 1"), 0, "king on f1, pawns");
    assert_eq!(t("4k3/8/8/8/8/8/8/4K3 w - - 0 1"), 0, "king on e1, no pawn");
    assert_eq!(t("4k3/8/8/8/8/8/7K/8 w - - 0 1"), TRANSPOSE, "king on h2");
    assert_eq!(
        t("8/K7/8/8/8/8/8/4k3 w - - 0 1"),
        FLIP | MIRROR | TRANSPOSE,
        "king on a7"
    );
    assert_eq!(
        t("8/8/1k6/8/8/8/8/4K3 b - - 0 1"),
        FLIP | TRANSPOSE,
        "Black king b6, seen on b3 in its frame"
    );
    // King on the a8-h1 diagonal: the boards decide.
    assert_eq!(t("k7/8/8/8/8/8/8/N6K w - - 0 1"), 0);
    assert_eq!(t("k6N/8/8/8/8/8/8/7K w - - 0 1"), TRANSPOSE);
    // The transform reaches the planes: our king h2 seen on g1.
    let enc = encode(&game("fen 4k3/8/8/8/8/8/7K/8 w - - 0 1"), CANON_HECTO_ARM);
    assert_eq!(enc.transform, TRANSPOSE);
    assert_eq!(plane(&enc.planes, 5), 1 << 6);
    assert!(enc.planes[111 * 64..].iter().all(|&v| v == 1.0));
}

#[test]
fn rating_rbf_values() {
    let r = rating_rbf(600.0);
    assert_eq!(r[0], 1.0);
    assert!((r[1] - (-((809.090_9f64 - 600.0) / 250.0f64).powi(2)).exp() as f32).abs() < 1e-6);
    assert_eq!(rating_rbf(f64::from(2900.0f32))[11], 1.0);
    assert!(rating_rbf(2000.0).iter().all(|&v| v > 0.0 && v <= 1.0));
}

fn ctx() -> Context {
    Context {
        elo: 2000.0,
        elo_opp: 1500.0,
        base: None,
        increment: None,
        clock: None,
        clock_opp: None,
        cadence: Cadence::Classical,
        venue: Venue::Otb,
    }
}

#[test]
fn side_inputs_columns() {
    // Nothing known: only the one-hots, times 10.
    assert_eq!(
        side_inputs(&ctx()),
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0, 0.0, 10.0]
    );
    let blitz = Context {
        cadence: Cadence::Blitz,
        venue: Venue::Online,
        ..ctx()
    };
    assert_eq!(side_inputs(&blitz)[6..], [0.0, 10.0, 0.0, 0.0, 10.0, 0.0]);

    // f(7200 s) = log1p(120) / ln 121 = 1; g(60) = log1p(60) / ln 61 = 1.
    let c = Context {
        base: Some(7200.0),
        increment: Some(60.0),
        clock: Some(300.0),
        clock_opp: Some(7200.0),
        ..ctx()
    };
    let s = side_inputs(&c);
    assert_eq!(s[0], 10.0, "clocks known");
    assert!((s[1] - 10.0).abs() < 1e-5);
    assert!((s[2] - 10.0).abs() < 1e-5);
    assert!((s[3] - 10.0 * (1.0f64 + 5.0).ln() as f32 / 121.0f64.ln() as f32).abs() < 1e-5);
    assert!((s[4] - 10.0).abs() < 1e-5);
    assert_eq!(s[5], 10.0 * (300.0f32 / 7200.0));

    // The share is capped at 2 and divides by at least 1 s.
    let c = Context {
        base: Some(0.5),
        clock: Some(3.0),
        clock_opp: Some(1.0),
        ..ctx()
    };
    assert_eq!(side_inputs(&c)[5], 20.0);
    // One clock missing: both unknown.
    let c = Context {
        base: Some(600.0),
        clock: Some(300.0),
        ..ctx()
    };
    let s = side_inputs(&c);
    assert_eq!((s[0], s[3], s[4], s[5]), (0.0, 0.0, 0.0, 0.0));
    assert!(s[1] > 0.0);
    // Negative clocks count as 0.
    let c = Context {
        clock: Some(-5.0),
        clock_opp: Some(0.0),
        ..ctx()
    };
    assert_eq!(side_inputs(&c)[3], 0.0);
}

#[test]
fn context_inputs_and_children() {
    let c = Context {
        clock: Some(30.0),
        clock_opp: Some(90.0),
        ..ctx()
    };
    let x = c.inputs();
    assert_eq!(x[..12], rating_rbf(2000.0));
    assert_eq!(x[12..24], rating_rbf(1500.0));
    assert_eq!(x[24..], side_inputs(&c));
    let child = c.child();
    assert_eq!(
        (child.elo, child.elo_opp, child.clock, child.clock_opp),
        (1500.0, 2000.0, Some(90.0), Some(30.0))
    );
    assert_eq!(child.inputs()[24 + 3], x[24 + 4]);
}

#[test]
fn log1p_sleef_is_within_one_ulp() {
    assert_eq!(log1p_sleef(0.0), 0.0);
    assert!(log1p_sleef(-0.0).is_sign_negative());
    assert_eq!(log1p_sleef(-1.0), f32::NEG_INFINITY);
    assert!(log1p_sleef(-2.0).is_nan());
    assert_eq!(log1p_sleef(3e38), f32::INFINITY);
    let mut x = 1e-7f32;
    while x < 1e7 {
        let exact = f64::from(x).ln_1p();
        let got = log1p_sleef(x);
        let ulp = f64::from(f32::from_bits((exact as f32).to_bits() + 1)) - f64::from(exact as f32);
        assert!(
            (f64::from(got) - exact).abs() <= ulp,
            "log1p({x}) = {got}, exact {exact}"
        );
        x *= 1.013;
    }
}
