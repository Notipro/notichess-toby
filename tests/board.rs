// SPDX-License-Identifier: AGPL-3.0-only

//! Board: parity with python-chess on the reference fixtures (`board.jsonl`),
//! perft, and hand-checked cases of python-chess's order, SAN and FEN.

use notichess_toby::board::{Game, Move, Position};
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

/// The game of a case: root FEN (or `startpos`) and UCI moves, all legal.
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

fn strings(v: &Value) -> Vec<String> {
    v.as_array()
        .expect("array")
        .iter()
        .map(|s| s.as_str().expect("string").to_string())
        .collect()
}

#[test]
fn parity_with_python_chess() {
    let rows = fixtures("board.jsonl");
    for (case, row) in &rows {
        let game = game_of(case);
        let p = game.position();
        let id = &row["id"];
        let legal = p.legal_moves();
        assert_eq!(p.fen(), row["fen"].as_str().expect("fen"), "fen, case {id}");
        assert_eq!(
            legal.iter().map(|m| m.uci()).collect::<Vec<_>>(),
            strings(&row["legal"]),
            "legal, case {id}"
        );
        assert_eq!(
            legal.iter().map(|&m| p.san(m)).collect::<Vec<_>>(),
            strings(&row["san"]),
            "san, case {id}"
        );
        assert_eq!(
            Some(u64::from(p.halfmove_clock())),
            row["halfmove"].as_u64(),
            "halfmove, case {id}"
        );
        assert_eq!(
            Some(u64::from(p.fullmove_number())),
            row["fullmove"].as_u64(),
            "fullmove, case {id}"
        );
        assert_eq!(
            Some(p.is_check()),
            row["check"].as_bool(),
            "check, case {id}"
        );
        assert_eq!(
            Some(p.is_checkmate()),
            row["checkmate"].as_bool(),
            "checkmate, case {id}"
        );
        assert_eq!(
            Some(p.is_stalemate()),
            row["stalemate"].as_bool(),
            "stalemate, case {id}"
        );
        let reps: Vec<u64> = notichess_toby::encoding::lc0_history(&game)
            .iter()
            .map(|h| u64::from(h.reps))
            .collect();
        let expected: Vec<u64> = row["repetitions"]
            .as_array()
            .expect("repetitions")
            .iter()
            .filter_map(Value::as_u64)
            .collect();
        assert_eq!(reps, expected, "repetitions, case {id}");
    }
    eprintln!("board parity: {} positions", rows.len());
}

// ---- hand-checked cases

fn pos(fen: &str) -> Position {
    Position::from_fen(fen).expect("valid FEN")
}

fn ucis(p: &Position) -> Vec<String> {
    p.legal_moves().iter().map(|m| m.uci()).collect()
}

fn mv(p: &Position, uci: &str) -> Move {
    p.parse_uci(uci).expect("legal move")
}

fn perft(p: &Position, depth: u32) -> u64 {
    let moves = p.legal_moves();
    if depth == 1 {
        return moves.len() as u64;
    }
    moves
        .iter()
        .map(|&m| {
            let mut c = p.clone();
            c.push(m);
            perft(&c, depth - 1)
        })
        .sum()
}

#[test]
fn perft_matches_the_known_counts() {
    let cases: [(&str, &[u64]); 6] = [
        (
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            &[20, 400, 8902, 197281],
        ),
        (
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            &[48, 2039, 97862],
        ),
        (
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            &[14, 191, 2812, 43238, 674624],
        ),
        (
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            &[6, 264, 9467],
        ),
        (
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            &[44, 1486, 62379],
        ),
        (
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
            &[46, 2079, 89890],
        ),
    ];
    for (fen, counts) in cases {
        let p = pos(fen);
        for (depth, &n) in counts.iter().enumerate() {
            assert_eq!(perft(&p, depth as u32 + 1), n, "{fen} depth {}", depth + 1);
        }
    }
}

#[test]
fn legal_moves_follow_python_chess_order() {
    // Pieces from h8 down (g1 before b1), their targets from h8 down, then
    // single pushes, then double pushes.
    let start = Position::startpos();
    let expected = [
        "g1h3", "g1f3", "b1c3", "b1a3", "h2h3", "g2g3", "f2f3", "e2e3", "d2d3", "c2c3", "b2b3",
        "a2a3", "h2h4", "g2g4", "f2f4", "e2e4", "d2d4", "c2c4", "b2b4", "a2a4",
    ];
    assert_eq!(ucis(&start), expected);

    // In check: king moves first, then captures and blocks.
    let p = pos("4k3/8/8/8/8/7N/8/R3K2r w - - 0 1");
    assert_eq!(ucis(&p), ["e1f2", "e1e2", "e1d2", "h3g1"]);

    // Castling after every piece move, h side first.
    let p = pos("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1");
    let moves = ucis(&p);
    assert_eq!(moves[moves.len() - 2..], ["e1g1", "e1c1"]);
    assert_eq!(moves[0], "h1h8");

    // Pawn captures before pushes, promotions q, r, b, n.
    let p = pos("n7/1P6/8/8/8/8/6k1/K7 w - - 0 1");
    assert_eq!(
        ucis(&p),
        [
            "a1b2", "a1a2", "a1b1", "b7a8q", "b7a8r", "b7a8b", "b7a8n", "b7b8q", "b7b8r", "b7b8b",
            "b7b8n"
        ]
    );

    // En passant last.
    let p = pos("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1");
    assert_eq!(
        ucis(&p),
        ["e1f2", "e1e2", "e1d2", "e1f1", "e1d1", "e5e6", "e5d6"]
    );
}

#[test]
fn en_passant_that_exposes_the_king_is_illegal() {
    // After c2c4, d4xc3 would open the fourth rank to the a4 rook.
    let mut game = Game::from_position_command("fen 8/8/8/8/R2p3k/8/2P5/4K3 w - - 0 1 moves c2c4")
        .expect("position");
    let p = game.position().clone();
    assert!(!ucis(&p).contains(&"d4c3".to_string()));
    assert_eq!(p.fen(), "8/8/8/8/R1Pp3k/8/8/4K3 b - - 0 1");
    assert!(!p.has_legal_en_passant());
    assert!(game.push_uci("d4c3").is_err());
}

#[test]
fn san_matches_python_chess() {
    let san = |fen: &str, uci: &str| {
        let p = pos(fen);
        p.san(mv(&p, uci))
    };
    // Disambiguation: file, rank, both.
    assert_eq!(san("4k3/8/8/8/8/8/8/1N2KN2 w - - 0 1", "b1d2"), "Nbd2");
    assert_eq!(san("4k3/8/8/8/8/1N6/8/1N2K3 w - - 0 1", "b1d2"), "N1d2");
    assert_eq!(san("4k3/8/8/8/8/1N6/8/1N2K3 w - - 0 1", "b3d2"), "N3d2");
    assert_eq!(san("4k3/8/8/8/8/1N6/8/1N2KN2 w - - 0 1", "b1d2"), "Nb1d2");
    assert_eq!(san("4k3/8/8/8/8/1N6/8/1N2KN2 w - - 0 1", "f1d2"), "Nfd2");
    // A pinned knight does not count.
    assert_eq!(san("7k/4r3/8/8/8/8/4N3/1N2K3 w - - 0 1", "b1c3"), "Nc3");
    assert_eq!(san("7k/8/8/8/8/8/4N3/1N2K3 w - - 0 1", "b1c3"), "Nbc3");
    // Check and mate.
    assert_eq!(san("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1", "a1a8"), "Ra8#");
    assert_eq!(san("4k3/8/8/8/8/8/8/R3K3 w - - 0 1", "a1a8"), "Ra8+");
    // Castling, also written king takes rook.
    assert_eq!(san("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1"), "O-O");
    assert_eq!(san("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1a1"), "O-O-O");
    assert_eq!(san("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "e8c8"), "O-O-O");
    // Pawns: captures, promotions, en passant.
    assert_eq!(
        san("n7/1P6/8/8/8/8/6k1/K7 w - - 0 1", "b7a8q"),
        "bxa8=Q+",
        "the queen sees g2"
    );
    assert_eq!(san("n7/1P6/8/8/8/8/6k1/K7 w - - 0 1", "b7b8n"), "b8=N");
    assert_eq!(san("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6"), "exd6");
    assert_eq!(san("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1", "e4d5"), "exd5");
    assert_eq!(Position::startpos().san(Move::NULL), "--");
}

#[test]
fn fen_matches_python_chess() {
    let after = |cmd: &str| {
        Game::from_position_command(cmd)
            .expect("position")
            .position()
            .fen()
    };
    // The en passant square only when a capture is legal.
    assert_eq!(
        after("startpos moves e2e4"),
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
    );
    assert_eq!(
        after("startpos moves e2e4 d7d5 e4e5 f7f5"),
        "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3"
    );
    // Castling rights need the king on e1 / e8 and the rook in its corner.
    assert_eq!(
        pos("r3k2r/8/8/8/8/8/8/R2K3R w KQkq - 0 1").fen(),
        "r3k2r/8/8/8/8/8/8/R2K3R w kq - 0 1"
    );
    assert_eq!(
        pos("r3k3/8/8/8/8/8/8/4K2R w KQkq - 0 1").fen(),
        "r3k3/8/8/8/8/8/8/4K2R w Kq - 0 1"
    );
    // Rights lost by moving the rook stay lost when it comes back.
    assert_eq!(
        after("fen 4k3/8/8/8/8/8/8/4K2R w K - 0 1 moves h1h2 e8d8 h2h1 d8e8"),
        "4k3/8/8/8/8/8/8/4K2R w - - 4 3"
    );
    // Missing fields, full-move 0, promoted marks.
    assert_eq!(
        pos("8/8/8/8/8/8/8/K6k").fen(),
        "8/8/8/8/8/8/8/K6k w - - 0 1"
    );
    assert_eq!(
        pos("8/8/8/8/8/8/8/K6k b - - 3 0").fen(),
        "8/8/8/8/8/8/8/K6k b - - 3 1"
    );
    assert_eq!(
        pos("Q~7/8/8/8/8/8/8/K6k w - - 0 1").fen(),
        "Q7/8/8/8/8/8/8/K6k w - - 0 1"
    );
    for bad in [
        "",
        "8/8/8/8/8/8/8 w - - 0 1",
        "9/8/8/8/8/8/8/K6k w - - 0 1",
        "44/8/8/8/8/8/8/K6k w - - 0 1",
        "8/8/8/8/8/8/8/K6k x - - 0 1",
        "8/8/8/8/8/8/8/K6k w KQK - 0 1",
        "8/8/8/8/8/8/8/K6k w - e9 0 1",
        "8/8/8/8/8/8/8/K6k w - - -1 1",
        "8/8/8/8/8/8/8/K6k w - - 0 1 extra",
        "~7/8/8/8/8/8/8/K6k w - - 0 1",
    ] {
        assert!(Position::from_fen(bad).is_err(), "{bad:?}");
    }
}

#[test]
fn position_command_stops_at_the_first_illegal_move() {
    let game = Game::from_position_command("startpos moves e2e4 e7e5 e1e3 g1f3").expect("position");
    assert_eq!(game.moves().len(), 2);
    let game =
        Game::from_position_command("startpos moves e2e4 e7e5 e2e4x g1f3").expect("position");
    assert_eq!(game.moves().len(), 2);
    // Moves without the `moves` keyword are ignored, as the reference.
    assert_eq!(
        Game::from_position_command("startpos e2e4")
            .expect("position")
            .moves()
            .len(),
        0
    );
    // Castling written king takes rook is stored as the two-square move.
    let game =
        Game::from_position_command("fen r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1 moves e1h1 e8a8")
            .expect("position");
    assert_eq!(
        game.moves().iter().map(|m| m.uci()).collect::<Vec<_>>(),
        ["e1g1", "e8c8"]
    );
    assert_eq!(game.position().fen(), "2kr3r/8/8/8/8/8/8/R4RK1 w - - 2 2");
    // The null move passes.
    let game = Game::from_position_command("startpos moves e2e4 0000 d2d4").expect("position");
    assert_eq!(game.moves().len(), 3);
    assert_eq!(
        game.position().fen(),
        "rnbqkbnr/pppppppp/8/8/3PP3/8/PPP2PPP/RNBQKBNR b KQkq - 0 2"
    );
    assert!(Game::from_position_command("fen not a fen").is_err());
    assert!(Game::from_position_command("somewhere").is_err());
    assert!(Game::from_position_command("").is_err());
}

#[test]
fn game_end_and_repetitions() {
    let shuffle = "g1f3 g8f6 f3g1 f6g8";
    let game = Game::from_position_command(&format!("startpos moves {shuffle} {shuffle}"))
        .expect("position");
    assert!(game.is_repetition(3));
    assert!(!game.is_repetition(4));
    assert!(!game.is_game_over());
    let game = Game::from_position_command(&format!(
        "startpos moves {shuffle} {shuffle} {shuffle} {shuffle}"
    ))
    .expect("position");
    assert!(game.is_repetition(5));
    assert!(game.is_game_over());

    let mate = Game::from_position_command("startpos moves f2f3 e7e5 g2g4 d8h4").expect("position");
    assert!(mate.position().is_checkmate());
    assert!(mate.is_game_over());
    let stalemate = pos("7k/5Q2/8/8/8/8/8/K7 b - - 0 1");
    assert!(stalemate.is_stalemate() && !stalemate.is_checkmate());
    assert!(Game::new(stalemate).is_game_over());

    assert!(pos("8/8/8/8/8/8/8/K6k w - - 0 1").is_insufficient_material());
    assert!(pos("8/8/8/8/8/8/8/KN5k w - - 0 1").is_insufficient_material());
    // Bishops on squares of the same colour (b1, a2), then of both colours (b1, b2).
    assert!(pos("8/8/8/8/8/8/b7/KB5k w - - 0 1").is_insufficient_material());
    assert!(!pos("8/8/8/8/8/8/1b6/KB5k w - - 0 1").is_insufficient_material());
    assert!(!pos("8/8/8/8/8/8/8/KR5k w - - 0 1").is_insufficient_material());
}
