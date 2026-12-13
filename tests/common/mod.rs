// SPDX-License-Identifier: AGPL-3.0-only

//! Reference fixtures (docs/CONTRACT.md) shared by the board, encoding and
//! vocabulary tests.

use notichess_toby::board::Game;
use serde_json::Value;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// `TOBY_REQUIRE_FIXTURES=1`: the full set must exist (the server). The model
/// alone (`TOBY_REQUIRE_MODEL=1`, the CI) does not require it.
fn require_fixtures() -> bool {
    std::env::var("TOBY_REQUIRE_FIXTURES").as_deref() == Ok("1")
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
pub fn fixtures(file: &str) -> Vec<(Value, Value)> {
    let mut roots = vec![PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")];
    let full = std::env::var_os("TOBY_FIXTURES").map(PathBuf::from);
    match &full {
        Some(dir) => roots.push(dir.clone()),
        None if require_fixtures() => panic!("TOBY_FIXTURES is not set"),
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
            if Some(&root) == full.as_ref() && require_fixtures() {
                panic!("no {file} in {}", root.display());
            }
            eprintln!("skipped: no {file} in {}", root.display());
        }
    }
    out
}

/// The game of a case: root FEN (or `startpos`) and UCI moves, all legal.
pub fn game_of(case: &Value) -> Game {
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
