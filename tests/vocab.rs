// SPDX-License-Identifier: AGPL-3.0-only

//! Vocabulary: parity with the reference policy indices (`vocab.jsonl`) and
//! hand-checked cases of `vidx`, `vocab_index`, `castle_fix`, `move_squares`.

use notichess_toby::board::{Color, Game, Move, PieceType};
use notichess_toby::encoding::{encode, CANON_HECTO_ARM, FLIP, MIRROR, TRANSPOSE};
use notichess_toby::vocab::{
    castle_fix, grid_index, king_on_e1, move_entries, move_squares, transform_square,
    transformed_squares, vocab_index, VOCAB_SIZE,
};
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

#[test]
fn parity_with_the_reference_vocabulary() {
    // The input format of each position comes with its encoding.
    let formats: HashMap<String, u32> = fixtures("encoding.jsonl")
        .into_iter()
        .map(|(_, row)| {
            (
                row["id"].to_string(),
                row["input_format"].as_u64().expect("input_format") as u32,
            )
        })
        .collect();
    let rows = fixtures("vocab.jsonl");
    for (case, row) in &rows {
        let id = &row["id"];
        let game = game_of(case);
        let p = game.position();
        let fmt = formats
            .get(&id.to_string())
            .copied()
            .unwrap_or(CANON_HECTO_ARM);
        let enc = encode(&game, fmt);
        let legal = p.legal_moves();
        let entries =
            move_entries(&legal, p.turn(), enc.transform, &enc.planes).expect("vocabulary");
        let expected = row["moves"].as_array().expect("moves");
        assert_eq!(entries.len(), expected.len(), "moves, case {id}");
        for ((m, e), x) in legal.iter().zip(&entries).zip(expected) {
            assert_eq!(Some(m.uci().as_str()), x["uci"].as_str(), "uci, case {id}");
            let got = (Some(e.vocab as i64), Some(e.idx), Some(e.sqf), Some(e.sqt));
            let want = (
                x["vi"].as_i64(),
                x["idx"].as_i64(),
                x["sqf"].as_i64(),
                x["sqt"].as_i64(),
            );
            assert_eq!(got, want, "vi, idx, sqf, sqt of {m}, case {id}");
        }
    }
    eprintln!("vocab parity: {} positions", rows.len());
}

// ---- hand-checked cases

fn m(uci: &str) -> Move {
    Move::from_uci(uci).expect("uci")
}

#[test]
fn vocabulary_indices() {
    assert_eq!(vocab_index(m("e2e4"), Color::White), Some(12 * 64 + 28));
    assert_eq!(
        vocab_index(m("e7e5"), Color::Black),
        Some(12 * 64 + 28),
        "mirrored"
    );
    assert_eq!(vocab_index(m("e1g1"), Color::White), Some(4 * 64 + 6));
    assert_eq!(vocab_index(m("e8c8"), Color::Black), Some(4 * 64 + 2));
    assert_eq!(vocab_index(m("a7a8q"), Color::White), Some(4096));
    assert_eq!(vocab_index(m("a7b8n"), Color::White), Some(4096 + 4 + 3));
    assert_eq!(
        vocab_index(m("b2a1q"), Color::Black),
        Some(4096 + 32),
        "b7a8q mirrored"
    );
    assert_eq!(vocab_index(m("h7h8r"), Color::White), Some(VOCAB_SIZE - 3));
    assert_eq!(
        vocab_index(m("a7a8"), Color::White),
        Some(48 * 64 + 56),
        "a plain move to the last rank"
    );
    assert_eq!(vocab_index(m("a6a7q"), Color::White), None);
    assert_eq!(vocab_index(m("a7a8k"), Color::White), None);
    assert_eq!(vocab_index(Move::NULL, Color::White), None);
    assert_eq!(Move::new(52, 60, Some(PieceType::Queen)).uci(), "e7e8q");
}

#[test]
fn move_squares_and_transforms() {
    assert_eq!(move_squares(12 * 64 + 28), (12, 28));
    assert_eq!(move_squares(4096 + (2 * 8 + 3) * 4 + 1), (50, 59), "c7d8r");
    assert_eq!(transform_square(0, FLIP), 7);
    assert_eq!(transform_square(0, MIRROR), 56);
    assert_eq!(
        transform_square(56, TRANSPOSE),
        7,
        "a8 to h1: rank and file swapped"
    );
    assert_eq!(
        transform_square(1, FLIP | MIRROR | TRANSPOSE),
        55,
        "b1, flipped g1, mirrored g8, transposed h7"
    );
    assert_eq!(
        transformed_squares(4 * 64 + 6, FLIP),
        (3, 1),
        "e1g1 seen as d1b1"
    );
}

#[test]
fn grid_entries() {
    // Plain moves: from * 64 + to in the transformed frame.
    assert_eq!(grid_index(12 * 64 + 28, 0), 12 * 64 + 28);
    assert_eq!(
        grid_index(12 * 64 + 28, FLIP),
        11 * 64 + 27,
        "e2e4 read as d2d4"
    );
    // Promotions to q, r, b in the rows after the grid; the knight plain.
    let c7d8 = 4096 + (2 * 8 + 3) * 4;
    assert_eq!(grid_index(c7d8, 0), 4096 + 2 * 24 + 3 * 3);
    assert_eq!(grid_index(c7d8 + 2, 0), 4096 + 2 * 24 + 3 * 3 + 2);
    assert_eq!(grid_index(c7d8 + 3, 0), 50 * 64 + 59);
    assert_eq!(grid_index(c7d8, FLIP), 4096 + 5 * 24 + 4 * 3, "f7e8q");
}

#[test]
fn castle_fix_reads_king_takes_rook() {
    let e1g1 = 4 * 64 + 6;
    let e1c1 = 4 * 64 + 2;
    assert_eq!(castle_fix(e1g1, 262, true), 4 * 64 + 7);
    assert_eq!(castle_fix(e1c1, 258, true), 4 * 64);
    assert_eq!(castle_fix(e1g1, 262, false), 262);
    assert_eq!(castle_fix(12 * 64 + 28, 796, true), 796);

    let game =
        Game::from_position_command("fen r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1").expect("position");
    let enc = encode(&game, CANON_HECTO_ARM);
    assert!(
        king_on_e1(&enc.planes),
        "Black's king e8 is on e1 in its frame"
    );
    let p = game.position();
    let legal = p.legal_moves();
    let entries = move_entries(&legal, p.turn(), enc.transform, &enc.planes).expect("vocabulary");
    let at = |uci: &str| entries[legal.iter().position(|x| x.uci() == uci).expect("legal")];
    assert_eq!(at("e8g8").idx, 4 * 64 + 7);
    assert_eq!(at("e8c8").idx, 4 * 64);
    assert_eq!(
        (at("e8g8").sqf, at("e8g8").sqt),
        (4, 6),
        "the head reads the king's squares"
    );
    // A king move from e1 to g1 without castling rights is fixed too (the
    // reference does not look at the rights).
    let game = Game::from_position_command("fen 4k3/8/8/8/8/8/8/4K3 w - - 0 1").expect("position");
    let enc = encode(&game, CANON_HECTO_ARM);
    assert_eq!(enc.transform, 0);
    let p = game.position();
    let entries =
        move_entries(&p.legal_moves(), p.turn(), enc.transform, &enc.planes).expect("vocabulary");
    assert!(
        entries.iter().all(|e| e.idx != 4 * 64 + 7),
        "e1g1 is not a king move here"
    );
    // King on d1, flipped onto e1: the fix applies to the vocabulary's e1g1 / e1c1.
    let game = Game::from_position_command("fen 4k3/8/8/8/8/8/P7/3K4 w - - 0 1").expect("position");
    let enc = encode(&game, CANON_HECTO_ARM);
    assert_eq!(enc.transform, FLIP);
    assert!(king_on_e1(&enc.planes));
}
