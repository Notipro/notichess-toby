// SPDX-License-Identifier: AGPL-3.0-only

//! The UCI binary: protocol tests (no model needed) and parity with the
//! reference's `uci_<display>.jsonl` (needs `TOBY_MODELS` and `STOCKFISH`,
//! skipped with a message without them, unless `TOBY_REQUIRE_MODEL=1`).

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::thread;
use std::time::{Duration, Instant};

use notichess_toby::board::Game;
use serde_json::Value;

const WAIT: Duration = Duration::from_secs(120);

/// One running `notichess-toby`, its stdout read by a thread.
struct Session {
    child: Child,
    stdin: Option<ChildStdin>,
    lines: Receiver<String>,
}

impl Session {
    /// A session with neither models nor Stockfish unless `env` gives them.
    fn start(env: &[(&str, &str)]) -> Session {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_notichess-toby"));
        for var in [
            "TOBY_MODELS",
            "STOCKFISH",
            "TOBY_DEFAULT_DISPLAY",
            "TOBY2_DUMP",
        ] {
            cmd.env_remove(var);
        }
        let mut child = cmd
            .envs(env.iter().copied())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("start notichess-toby");
        let stdin = child.stdin.take();
        let stdout = child.stdout.take().expect("stdout");
        let (tx, lines) = mpsc::channel();
        thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            let mut raw = Vec::new();
            while matches!(reader.read_until(b'\n', &mut raw), Ok(n) if n > 0) {
                let line = String::from_utf8_lossy(&raw).trim_end().to_string();
                raw.clear();
                if tx.send(line).is_err() {
                    break;
                }
            }
        });
        let mut session = Session {
            child,
            stdin,
            lines,
        };
        // The server is shared: two threads for the network, not the machine's size.
        if env.iter().any(|(k, _)| *k == "TOBY_MODELS") {
            session.send("setoption name Network Threads value 2");
        }
        session
    }

    fn send_raw(&mut self, bytes: &[u8]) {
        let stdin = self.stdin.as_mut().expect("stdin open");
        stdin.write_all(bytes).expect("write");
        stdin.flush().expect("flush");
    }

    fn send(&mut self, line: &str) {
        self.send_raw(format!("{line}\n").as_bytes());
    }

    /// Lines up to and including the first one `done` accepts.
    fn until(&self, done: impl Fn(&str) -> bool) -> Vec<String> {
        let mut got = Vec::new();
        let end = Instant::now() + WAIT;
        loop {
            let left = end.saturating_duration_since(Instant::now());
            match self.lines.recv_timeout(left) {
                Ok(l) => {
                    let stop = done(&l);
                    got.push(l);
                    if stop {
                        return got;
                    }
                }
                Err(_) => {
                    let said: Vec<&String> = got
                        .iter()
                        .filter(|l| !l.starts_with("info string toby alive"))
                        .collect();
                    panic!("timeout, got so far: {said:#?}")
                }
            }
        }
    }

    fn until_prefix(&self, prefix: &str) -> Vec<String> {
        self.until(|l| l.starts_with(prefix))
    }

    /// `until`, its panic at `WAIT` naming `what` with the last lines only.
    fn until_said(&self, what: &str, done: impl Fn(&str) -> bool) -> Vec<String> {
        let end = Instant::now() + WAIT;
        let mut got = Vec::new();
        while let Ok(l) = self
            .lines
            .recv_timeout(end.saturating_duration_since(Instant::now()))
        {
            let stop = done(&l);
            got.push(l);
            if stop {
                return got;
            }
        }
        let last = &got[got.len().saturating_sub(12)..];
        panic!("no {what} within {WAIT:?}, last lines: {last:#?}")
    }

    /// Closes stdin and returns what was left; the process must end.
    fn finish(mut self) -> Vec<String> {
        drop(self.stdin.take());
        let mut rest = Vec::new();
        let end = Instant::now() + WAIT;
        loop {
            match self
                .lines
                .recv_timeout(end.saturating_duration_since(Instant::now()))
            {
                Ok(l) => rest.push(l),
                Err(RecvTimeoutError::Disconnected) => break,
                Err(RecvTimeoutError::Timeout) => {
                    panic!("the engine did not end at the end of stdin")
                }
            }
        }
        let _ = self.child.wait();
        rest
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        // `quit` lets the engine end its Stockfish processes; a kill would leave them behind.
        if let Some(mut stdin) = self.stdin.take() {
            let _ = writeln!(stdin, "quit");
        }
        let end = Instant::now() + Duration::from_secs(10);
        while Instant::now() < end {
            if matches!(self.child.try_wait(), Ok(Some(_))) {
                return;
            }
            thread::sleep(Duration::from_millis(20));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Sends `lines`, then the end of input; everything the engine said.
fn dialogue(lines: &[&str]) -> Vec<String> {
    let mut s = Session::start(&[]);
    for l in lines {
        s.send(l);
    }
    s.finish()
}

fn bestmove(lines: &[String]) -> &str {
    lines
        .iter()
        .find_map(|l| l.strip_prefix("bestmove "))
        .expect("a bestmove")
}

fn is_uci_move(s: &str) -> bool {
    let b = s.as_bytes();
    (b.len() == 4 || b.len() == 5)
        && b[0].is_ascii_lowercase()
        && b[1].is_ascii_digit()
        && b[2].is_ascii_lowercase()
        && b[3].is_ascii_digit()
}

// ---------------------------------------------------------------------------
// Protocol, no model
// ---------------------------------------------------------------------------

#[test]
fn handshake_lists_the_options_and_ends_with_uciok() {
    let out = dialogue(&["uci"]);
    assert!(
        out[0].starts_with("id name Toby 2 (notichess-toby "),
        "{out:?}"
    );
    assert_eq!(
        out[1],
        "id author Toby © Yosha Iglesias, toby.tribychess.org"
    );
    assert_eq!(out[2], "info string toby version 2.0");
    let options: Vec<&str> = out
        .iter()
        .filter_map(|l| l.strip_prefix("option name "))
        .collect();
    let expect = [
        "White Rating type spin default 0 min 0 max 3600",
        "Black Rating type spin default 0 min 0 max 3600",
        "Rating Source type combo default FIDE var FIDE var Lichess Classical var Lichess Rapid var Lichess Blitz var Chess.com Rapid var Chess.com Blitz",
        "Time Control type combo default Classical var Classical var Rapid var Blitz",
        "Display type combo default Standard var ChessBase var Nibbler var Standard var Full",
        "MultiPV type spin default 500 min 1 max 500",
        "UCI_ShowWDL type check default true",
        "Provisional Lines type check default true",
        "Deepening type check default true",
        "Toby 2 Product type combo default Standard var Standard",
    ];
    assert_eq!(&options[..expect.len()], expect, "{options:#?}");
    for name in [
        "Network Device",
        "Network Threads",
        "Move Evaluations type combo default Toby 2 var Toby 2 var Off",
        "Position Evaluation type combo default Toby 2 var Toby 2 var Network",
        "Human Blunder Check type check default true",
        "Human Lines type check default false",
        "Fast Search type check default false",
        "Base Time type spin default 0 min 0 max 36000",
        "Increment type spin default -1 min -1 max 600",
        "WeightsFile type string",
        "Stockfish Path type string",
    ] {
        assert!(options.iter().any(|o| o.starts_with(name)), "{name}");
    }
    for no in ["Leela", "Maia", "Precision"] {
        assert!(!options.iter().any(|o| o.contains(no)), "{no}");
    }
    let ok = out.iter().position(|l| l == "uciok").expect("uciok");
    assert!(out.contains(&"info string toby capabilities".to_string()));
    assert!(out
        .iter()
        .any(|l| l.starts_with("info string toby likelihood unavailable (")));
    assert!(out.contains(&"info string toby capabilities level".to_string()));
    // The calibration and display lines come after uciok.
    assert_eq!(out.len(), ok + 5, "{out:#?}");
    assert!(out[ok + 1]
        .starts_with("info string toby level calibration model toby2-level-v1 group classical"));
    assert!(out[ok + 4]
        .starts_with("info string toby level display model toby2-level-v1 group rapidblitz"));
}

#[test]
fn nibbler_as_default_display_changes_the_name() {
    let mut s = Session::start(&[("TOBY_DEFAULT_DISPLAY", "Nibbler")]);
    s.send("uci");
    let out = s.until_prefix("uciok");
    assert!(out[0].ends_with("(Lc0-compatible)"), "{out:?}");
    assert!(out
        .iter()
        .any(|l| l.contains("Display type combo default Nibbler")));
}

#[test]
fn removed_rating_option_is_said_and_unknown_options_are_silent() {
    let out = dialogue(&[
        "setoption name Elo value 1500",
        "setoption name Foo Bar value 3",
        "setoption name Leela Head value On",
        "setoption name Move Network value Toby 1.0",
        "setoption name Position Evaluation value Mix",
        "setoption name MultiPV value abc",
        "isready",
    ]);
    assert_eq!(
        out[0],
        "info string Toby: the option Rating no longer exists, use White Rating and Black Rating (one filled = both sides get it)"
    );
    // Nothing else before isready's own lines.
    assert!(
        out[1..].iter().all(|l| l.contains("Toby 2 unavailable")
            || l.contains("toby timing")
            || l == "readyok"),
        "{out:#?}"
    );
    assert_eq!(out.last().map(String::as_str), Some("readyok"));
}

#[test]
fn isready_without_models_says_so_and_is_ready() {
    let out = dialogue(&["uci", "isready"]);
    let tail = &out[out.iter().position(|l| l == "uciok").unwrap() + 5..];
    assert!(
        tail.iter()
            .any(|l| l.starts_with("info string Toby 2 unavailable (")),
        "{tail:?}"
    );
    assert!(tail
        .iter()
        .any(|l| l.starts_with("info string toby timing since launch")));
    assert_eq!(tail.last().map(String::as_str), Some("readyok"));
}

#[test]
fn unusable_model_folders_never_show_the_folder() {
    let base = std::env::temp_dir().join(format!("toby é dossier {}", std::process::id()));
    let empty = base.join("vide avec espaces");
    let corrupt = base.join("corrompu");
    std::fs::create_dir_all(&empty).unwrap();
    std::fs::create_dir_all(&corrupt).unwrap();
    std::fs::write(corrupt.join("toby2_b.meta.json"), b"{ not json").unwrap();
    std::fs::write(corrupt.join("toby2_b.body.onnx"), b"garbage").unwrap();
    for dir in [&empty, &corrupt, &base.join("absent")] {
        let mut s = Session::start(&[]);
        s.send(&format!(
            "setoption name WeightsFile value {}",
            dir.display()
        ));
        s.send("isready");
        let out = s.until_prefix("readyok");
        let said = out.join("\n");
        assert!(said.contains("Toby 2 unavailable ("), "{said}");
        assert!(!said.contains(base.to_string_lossy().as_ref()), "{said}");
        assert!(!said.contains("dossier"), "{said}");
    }
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn go_without_a_network_plays_a_legal_move() {
    // Without B nor Stockfish: the first legal move, said.
    let mut s = Session::start(&[]);
    s.send("position startpos");
    s.send("go");
    let got = s.until_prefix("bestmove");
    assert!(
        got.iter().any(|l| l.contains("Toby 2 unavailable (")),
        "{got:?}"
    );
    assert!(is_uci_move(bestmove(&got)));
}

#[test]
fn position_stops_at_the_first_illegal_move() {
    let mut s = Session::start(&[]);
    s.send("position startpos moves e2e4 e2e4 d2d4");
    s.send("go");
    let got = s.until_prefix("bestmove");
    // After e2e4 it is Black's move: the first legal move starts on rank 7 or 8.
    let m = bestmove(&got);
    assert!(
        is_uci_move(m) && matches!(m.as_bytes()[1], b'7' | b'8'),
        "{m}"
    );
}

#[test]
fn a_position_without_legal_move_answers_0000() {
    let mut s = Session::start(&[]);
    s.send("position fen 7k/5Q2/6K1/8/8/8/8/8 b - - 0 1");
    s.send("go");
    assert_eq!(bestmove(&s.until_prefix("bestmove")), "0000");
}

#[test]
fn a_bad_position_keeps_the_previous_one() {
    let mut s = Session::start(&[]);
    s.send("position fen 7k/5Q2/6K1/8/8/8/8/8 b - - 0 1");
    s.send("position fen not a fen");
    s.send("position nonsense");
    s.send("go");
    assert_eq!(bestmove(&s.until_prefix("bestmove")), "0000");
}

#[test]
fn go_infinite_waits_for_stop() {
    let mut s = Session::start(&[]);
    s.send("position startpos");
    s.send("go infinite");
    assert!(
        s.lines
            .recv_timeout(Duration::from_millis(700))
            .map_or(true, |l| !l.starts_with("bestmove")),
        "bestmove before stop"
    );
    s.send("stop");
    let got = s.until_prefix("bestmove");
    assert!(is_uci_move(bestmove(&got)));
}

#[test]
fn every_go_form_is_accepted() {
    for go in [
        "go wtime 60000 btime 60000 winc 1000 binc 1000 movestogo 20",
        "go movetime 1000",
        "go depth 5 nodes 1000",
        "go wtime 5000 btime 5000",
    ] {
        let mut s = Session::start(&[]);
        s.send("position startpos");
        s.send(go);
        assert!(is_uci_move(bestmove(&s.until_prefix("bestmove"))), "{go}");
    }
}

#[test]
fn a_go_value_that_is_not_a_number_is_said_and_answered() {
    let mut s = Session::start(&[]);
    s.send("go movetime abc");
    let got = s.until_prefix("bestmove");
    assert!(got[0].starts_with("info string Toby ERROR"), "{got:?}");
}

#[test]
fn stop_and_newgame_with_nothing_running_are_harmless() {
    let out = dialogue(&["stop", "ucinewgame", "stop", "isready"]);
    assert_eq!(out.last().map(String::as_str), Some("readyok"));
}

#[test]
fn a_line_that_is_not_utf8_is_skipped() {
    let mut s = Session::start(&[]);
    s.send_raw(b"setoption name \xff\xfe value \xff\n");
    s.send("isready");
    assert_eq!(
        s.until_prefix("readyok").last().map(String::as_str),
        Some("readyok")
    );
}

#[test]
fn quit_ends_the_engine_and_so_does_the_end_of_stdin() {
    let mut s = Session::start(&[]);
    s.send("quit");
    s.finish();
    // Closing stdin during a search ends it too.
    let mut s = Session::start(&[]);
    s.send("go infinite");
    let rest = s.finish();
    assert!(rest.iter().any(|l| l.starts_with("bestmove")), "{rest:?}");
}

#[test]
fn likelihood_is_unavailable_alone_and_in_a_batch() {
    let mut s = Session::start(&[]);
    for l in [
        "toby likelihood e2e4 2000 2100",
        "toby batch begin",
        "toby likelihood e2e4 2000",
        "toby batch end",
    ] {
        s.send(l);
    }
    let out = s.until_prefix("info string toby batch end");
    let err = "info string toby likelihood error Toby 1.0 is not shipped with this Toby (Maia-3 left out): use 'toby level'";
    let end = "info string toby likelihood end model T5";
    let said: Vec<&str> = out
        .iter()
        .map(String::as_str)
        .filter(|l| l.contains("likelihood") || l.contains("batch"))
        .collect();
    assert_eq!(
        said,
        [err, end, err, end, "info string toby batch end"],
        "{out:#?}"
    );
}

#[test]
fn level_errors_come_with_their_end_line() {
    let mut s = Session::start(&[]);
    for l in [
        "toby level",
        "toby level move e2e4 foo 1",
        "toby level move e2e4",
    ] {
        s.send(l);
    }
    // The last one is answered on a thread: wait for its end line.
    let end = "info string toby level end model toby2-level-v1 values none";
    let mut out = s.until(|l| l == end);
    out.extend(s.until(|l| l == end));
    out.extend(s.until(|l| l == end));
    let errors: Vec<&str> = out
        .iter()
        .map(String::as_str)
        .filter(|l| l.starts_with("info string toby level error "))
        .collect();
    assert_eq!(errors.len(), 3, "{out:#?}");
    assert_eq!(
        errors[0],
        "info string toby level error usage: toby level move <uci> [best <cp> played <cp>] [cadence classical|rapid|blitz] [dist <elo>]"
    );
    assert_eq!(
        errors[1],
        "info string toby level error unknown keyword foo"
    );
}

#[cfg(unix)]
#[test]
fn a_stockfish_that_dies_does_not_stop_the_answer() {
    use std::os::unix::fs::PermissionsExt;
    let dir = std::env::temp_dir().join(format!("toby é fake {}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let script: PathBuf = dir.join("faux stockfish.sh");
    std::fs::write(
        &script,
        r##"#!/bin/sh
while IFS= read -r line; do
  case "$line" in
    uci) echo "id name Stockfish 19"; echo "option name Threads type spin default 1 min 1 max 1024"; echo "option name Hash type spin default 16 min 1 max 33554432"; echo "option name Clear Hash type button"; echo "option name MultiPV type spin default 1 min 1 max 256"; echo uciok;;
    isready) echo readyok;;
    go*) exit 0;;
  esac
done
"##,
    )
    .unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
    let mut s = Session::start(&[("STOCKFISH", script.to_str().unwrap())]);
    s.send("isready");
    let ready = s.until_prefix("readyok").join("\n");
    assert!(!ready.contains("faux"), "{ready}");
    s.send("position startpos");
    s.send("go");
    let got = s.until_prefix("bestmove");
    assert!(is_uci_move(bestmove(&got)), "{got:?}");
    assert!(!got.join("\n").contains("é fake"));
    let _ = std::fs::remove_dir_all(&dir);
}

fn count_bestmoves(lines: &[String]) -> usize {
    lines.iter().filter(|l| l.starts_with("bestmove ")).count()
}

/// Every line until `readyok` (an `isready` is the last thing sent).
fn drain(s: &mut Session) -> Vec<String> {
    s.send("isready");
    s.until(|l| l == "readyok")
}

#[test]
fn two_go_in_a_row_give_exactly_two_bestmoves() {
    let mut s = Session::start(&[]);
    s.send("position startpos");
    s.send("go infinite");
    s.send("go infinite");
    s.send("stop");
    // The first search ends when the second one starts, the second at `stop`.
    let mut got = s.until(|l| l.starts_with("bestmove"));
    got.extend(s.until(|l| l.starts_with("bestmove")));
    got.extend(drain(&mut s));
    assert_eq!(count_bestmoves(&got), 2, "{got:#?}");
}

#[test]
fn isready_during_a_search_answers_at_once() {
    let mut s = Session::start(&[]);
    s.send("go infinite");
    s.send("isready");
    let got = s.until(|l| l == "readyok");
    assert_eq!(count_bestmoves(&got), 0, "{got:#?}");
    s.send("stop");
    let rest = s.until_prefix("bestmove");
    assert_eq!(count_bestmoves(&rest), 1);
}

#[test]
fn newgame_and_position_during_a_search() {
    let mut s = Session::start(&[]);
    s.send("go infinite");
    s.send("position startpos moves e2e4");
    // The position does not touch the search running; `ucinewgame` stops it.
    s.send("isready");
    let got = s.until(|l| l == "readyok");
    assert_eq!(count_bestmoves(&got), 0, "{got:#?}");
    s.send("ucinewgame");
    let mut rest = s.until_prefix("bestmove");
    rest.extend(drain(&mut s));
    assert_eq!(count_bestmoves(&rest), 1, "{rest:#?}");
}

#[test]
fn stop_during_a_batch_answers_every_command_then_ends_it() {
    let mut s = Session::start(&[]);
    s.send("toby batch begin");
    for _ in 0..300 {
        s.send("toby likelihood e2e4 2000");
    }
    s.send("toby batch end");
    s.send("stop");
    let got = s.until_prefix("info string toby batch end");
    let errors: Vec<&String> = got
        .iter()
        .filter(|l| l.starts_with("info string toby likelihood error"))
        .collect();
    assert_eq!(errors.len(), 300, "{} lines", got.len());
    assert!(errors
        .iter()
        .all(|l| l.contains("not shipped") || l.ends_with("stopped")));
}

/// A Stockfish alive but deaf to `stop`, and a `go` that never answers.
#[cfg(unix)]
#[test]
fn a_stockfish_that_ignores_stop_does_not_freeze_the_engine() {
    use std::os::unix::fs::PermissionsExt;
    let dir = std::env::temp_dir().join(format!("toby sourd {}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let script = dir.join("sf.sh");
    std::fs::write(
        &script,
        r##"#!/bin/sh
while IFS= read -r line; do
  case "$line" in
    uci) echo "id name Stockfish 19"; echo "option name Threads type spin default 1 min 1 max 1024"; echo "option name Hash type spin default 16 min 1 max 33554432"; echo "option name Clear Hash type button"; echo "option name MultiPV type spin default 1 min 1 max 256"; echo uciok;;
    isready) echo readyok;;
    go*) exec sleep 600;;
  esac
done
"##,
    )
    .unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
    let mut s = Session::start(&[("STOCKFISH", script.to_str().unwrap())]);
    s.send("isready");
    s.until_prefix("readyok");
    s.send("position startpos");
    s.send("go");
    thread::sleep(Duration::from_millis(300));
    s.send("stop");
    let start = Instant::now();
    let got = s.until_prefix("bestmove");
    assert!(is_uci_move(bestmove(&got)), "{got:?}");
    assert!(
        start.elapsed() < Duration::from_secs(20),
        "{:?}",
        start.elapsed()
    );
    // The engine answers, loads again and ends on `quit`.
    s.send("isready");
    s.until_prefix("readyok");
    s.send("go");
    thread::sleep(Duration::from_millis(300));
    s.send("go");
    let got = s.until_prefix("bestmove");
    assert!(is_uci_move(bestmove(&got)), "{got:?}");
    s.send("quit");
    s.finish();
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// With the model and Stockfish
// ---------------------------------------------------------------------------

fn real_env() -> Option<(String, String)> {
    let get = |v: &str| std::env::var(v).ok().filter(|s| !s.is_empty());
    match (get("TOBY_MODELS"), get("STOCKFISH")) {
        (Some(m), Some(s)) if Path::new(&m).is_dir() => Some((m, s)),
        _ if std::env::var("TOBY_REQUIRE_MODEL").as_deref() == Ok("1") => {
            panic!("TOBY_REQUIRE_MODEL=1 but TOBY_MODELS or STOCKFISH is not set")
        }
        _ => {
            eprintln!("skipped: TOBY_MODELS or STOCKFISH not set");
            None
        }
    }
}

fn real_session() -> Option<Session> {
    let (m, s) = real_env()?;
    Some(Session::start(&[("TOBY_MODELS", &m), ("STOCKFISH", &s)]))
}

const STANDARD_OPTIONS: [&str; 3] = [
    "setoption name Display value Standard",
    "setoption name White Rating value 2000",
    "setoption name Black Rating value 2000",
];

#[test]
fn a_search_shows_the_provisional_block_then_the_final_one() {
    let Some(mut s) = real_session() else { return };
    for o in STANDARD_OPTIONS {
        s.send(o);
    }
    s.send("isready");
    s.until_prefix("readyok");
    s.send("position startpos");
    // A budget far above any search: a slow runner still reaches the final block.
    s.send("go movetime 60000");
    let got = s.until_prefix("bestmove");
    let summaries: Vec<&String> = got
        .iter()
        .filter(|l| l.starts_with("info string Toby"))
        .collect();
    assert!(
        summaries.iter().any(|l| l.contains("(provisional):")),
        "{got:#?}"
    );
    assert!(
        summaries
            .iter()
            .any(|l| l.starts_with("info string Toby: ")),
        "{got:#?}"
    );
    assert!(got.iter().any(|l| l.starts_with("info string toby path {")));
    assert!(
        got.iter()
            .any(|l| l.starts_with("info depth 6 ") && l.contains(" nodes 1 ")),
        "{got:#?}"
    );
    assert!(
        got.iter()
            .any(|l| l.starts_with("info depth 16 ") && l.contains(" nodes 150000 ")),
        "{got:#?}"
    );
    assert!(is_uci_move(bestmove(&got)));
}

#[test]
fn multipv_and_wdl_options_shape_the_lines() {
    let Some(mut s) = real_session() else { return };
    for o in [
        "setoption name Provisional Lines value false",
        "setoption name MultiPV value 2",
        "setoption name UCI_ShowWDL value false",
    ] {
        s.send(o);
    }
    s.send("isready");
    s.until_prefix("readyok");
    s.send("position startpos");
    s.send("go");
    let got = s.until_prefix("bestmove");
    let infos: Vec<&String> = got.iter().filter(|l| l.starts_with("info depth")).collect();
    assert_eq!(infos.len(), 2, "{got:#?}");
    assert!(infos.iter().all(|l| !l.contains(" wdl ")));
    assert!(!got.iter().any(|l| l.contains("(provisional)")));
}

#[test]
fn stop_during_a_long_search_gives_a_legal_move() {
    let Some(mut s) = real_session() else { return };
    s.send("isready");
    s.until_prefix("readyok");
    s.send("position startpos moves e2e4 e7e5");
    s.send("go infinite");
    thread::sleep(Duration::from_millis(300));
    s.send("stop");
    let got = s.until_prefix("bestmove");
    assert!(is_uci_move(bestmove(&got)), "{got:#?}");
}

#[test]
fn the_network_alone_answers_when_stockfish_is_missing() {
    let Some((m, _)) = real_env() else { return };
    let mut s = Session::start(&[("TOBY_MODELS", &m)]);
    s.send("isready");
    s.until_prefix("readyok");
    s.send("position startpos");
    s.send("go");
    let got = s.until_prefix("bestmove");
    assert!(
        got.iter().any(|l| l.contains("Stockfish not found")),
        "{got:#?}"
    );
    assert!(is_uci_move(bestmove(&got)));
}

#[test]
fn a_network_with_another_fingerprint_is_refused() {
    let Some((m, _)) = real_env() else { return };
    let dir = std::env::temp_dir().join(format!("toby é modèle {}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for f in [
        "toby2_b.meta.json",
        "toby2_b.body.onnx",
        "toby2_b.policy.onnx",
        "toby2_b.value.onnx",
    ] {
        let src = Path::new(&m).join(f);
        if src.is_file() {
            let mut bytes = Vec::new();
            std::fs::File::open(&src)
                .unwrap()
                .read_to_end(&mut bytes)
                .unwrap();
            if f == "toby2_b.body.onnx" {
                bytes.push(0);
            }
            std::fs::write(dir.join(f), bytes).unwrap();
        }
    }
    let mut s = Session::start(&[]);
    s.send(&format!(
        "setoption name WeightsFile value {}",
        dir.display()
    ));
    s.send("isready");
    let said = s.until_prefix("readyok").join("\n");
    assert!(
        said.contains("Toby 2 unavailable (") && said.contains("sha256"),
        "{said}"
    );
    assert!(!said.contains("modèle"), "{said}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// The moves of an `info depth` line's pv.
fn pv(line: &str) -> Vec<&str> {
    line.split_once(" pv ")
        .map_or_else(Vec::new, |(_, pv)| pv.split_whitespace().collect())
}

/// `HUMAN_LINE_MOVES` of src/uci.rs: the longest line, its first move included.
const HUMAN_LINE_MOVES: usize = 10;
/// Longest wait from `stop` to `bestmove` while the lines grow: one round,
/// on a loaded runner.
const HUMAN_LINES_STOP: Duration = Duration::from_secs(10);
/// `HUMAN_LINES_DONE` of src/uci.rs.
const HUMAN_LINES_DONE: &str = "info string toby human lines done";

/// Every pv of `infos` is legal from `root`.
fn assert_legal_pvs(root: &str, infos: &[&String]) {
    for l in infos {
        let mut game = Game::from_position_command(root).expect("position");
        for u in pv(l) {
            assert!(
                is_uci_move(u) && game.push_uci(u).is_ok(),
                "{u} is not legal in {l}"
            );
        }
    }
}

#[test]
fn human_lines_follow_each_move_with_the_likely_replies() {
    let Some(mut s) = real_session() else { return };
    for o in [
        // ChessBase lists by probability: line 1 is the move played.
        "setoption name Display value ChessBase",
        "setoption name White Rating value 2000",
        "setoption name Black Rating value 2000",
        "setoption name Human Lines value true",
    ] {
        s.send(o);
    }
    s.send("isready");
    let ready = s.until_prefix("readyok");
    assert!(
        !ready.iter().any(|l| l.contains("unavailable")),
        "{ready:#?}"
    );
    let root = "startpos moves e2e4";
    s.send(&format!("position {root}"));
    s.send("go infinite");
    // The final block: each move, then its reply.
    let mut got = s.until_said("pv of 2 moves", |l| {
        (l.starts_with("info depth") && pv(l).len() >= 2) || l.starts_with("bestmove")
    });
    // Then, until stop, each line grows by network B's own move.
    got.extend(s.until_said("pv of 4 moves", |l| {
        (l.starts_with("info depth") && pv(l).len() >= 4) || l.starts_with("bestmove")
    }));
    assert!(!got.iter().any(|l| l.starts_with("bestmove")), "{got:#?}");
    let t = Instant::now();
    s.send("stop");
    got.extend(s.until_prefix("bestmove"));
    let waited = t.elapsed();
    assert!(waited < HUMAN_LINES_STOP, "bestmove {waited:?} after stop");
    let infos: Vec<&String> = got.iter().filter(|l| l.starts_with("info depth")).collect();
    assert_legal_pvs(root, &infos);
    let first = infos
        .iter()
        .rev()
        .find(|l| l.contains(" multipv 1 "))
        .expect("a line 1");
    assert_eq!(pv(first).first().copied(), Some(bestmove(&got)), "{got:#?}");

    // Without Deepening, a line only grows: up to its longest, then no more.
    s.send("setoption name Deepening value false");
    s.send("go infinite");
    // Every round, up to the line saying that none comes after.
    let mut got = s.until_said("end of the lines' growth", |l| {
        l == HUMAN_LINES_DONE || l.starts_with("bestmove")
    });
    assert_eq!(got.last().map(String::as_str), Some(HUMAN_LINES_DONE));
    s.send("stop");
    got.extend(s.until_prefix("bestmove"));
    let infos: Vec<&String> = got.iter().filter(|l| l.starts_with("info depth")).collect();
    assert_legal_pvs(root, &infos);
    assert!(
        infos.iter().any(|l| pv(l).len() == HUMAN_LINE_MOVES),
        "{got:#?}"
    );
    let mut last: HashMap<&str, Vec<&str>> = HashMap::new();
    for l in &infos {
        let line = pv(l);
        assert!(line.len() <= HUMAN_LINE_MOVES, "{l}");
        if let Some(before) = last.get(line[0]) {
            assert!(line.starts_with(before), "{l} after {before:?}");
        }
        last.insert(line[0], line);
    }
}

/// The Full display's blocks of `got`, from `toby begin` to `toby end`.
fn toby_blocks(got: &[String]) -> Vec<&[String]> {
    let mut out = Vec::new();
    let mut start = None;
    for (i, l) in got.iter().enumerate() {
        if l.starts_with("info string toby begin ") {
            start = Some(i);
        } else if l.starts_with("info string toby end ") {
            if let Some(s) = start.take() {
                out.push(&got[s..=i]);
            }
        }
    }
    out
}

/// NotiChess's Analysis reads Full blocks only, drops a line without `wdl`
/// and takes its bar from `toby position wdl`: a block sent again as a line
/// grows is the block before it, line for line, its pvs longer.
#[test]
fn growing_lines_keep_the_full_block_of_the_analysis() {
    let Some(mut s) = real_session() else { return };
    for o in [
        "setoption name Display value Full",
        "setoption name Provisional Lines value false",
        "setoption name UCI_ShowWDL value true",
        "setoption name MultiPV value 4",
        "setoption name Deepening value false",
        "setoption name White Rating value 2000",
        "setoption name Black Rating value 2000",
        "setoption name Human Lines value true",
    ] {
        s.send(o);
    }
    s.send("isready");
    s.until_prefix("readyok");
    s.send("position startpos moves e2e4");
    s.send("go infinite");
    let mut got =
        s.until(|l| (l.starts_with("info depth") && pv(l).len() >= 4) || l.starts_with("bestmove"));
    s.send("stop");
    got.extend(s.until_prefix("bestmove"));
    let finals: Vec<&[String]> = toby_blocks(&got)
        .into_iter()
        .filter(|b| b[0].contains(" stage 3 final 1 "))
        .collect();
    // The search's block, then at least two rounds of growth.
    assert!(finals.len() >= 3, "{got:#?}");
    let moves = |b: &[String]| {
        b.iter()
            .filter(|l| l.starts_with("info string toby move "))
            .count()
    };
    let depths = |b: &[String]| b.iter().filter(|l| l.starts_with("info depth")).count();
    for b in &finals {
        assert!(moves(b) > 0 && moves(b) == depths(b), "{b:#?}");
        assert!(
            b.iter()
                .any(|l| l.starts_with("info string toby position wdl ")),
            "{b:#?}"
        );
    }
    for w in finals.windows(2) {
        let (before, after) = (w[0], w[1]);
        assert_eq!(before.len(), after.len(), "{before:#?} then {after:#?}");
        for (a, b) in before.iter().zip(after) {
            if a.starts_with("info depth") {
                // Same line, score and wdl; only the time and the pv move on.
                let head = |l: &str| l.split_once(" nodes ").map(|(h, _)| h.to_string());
                assert_eq!(head(a), head(b), "{a} then {b}");
                assert!(b.contains(" score cp ") && b.contains(" wdl "), "{b}");
                assert!(pv(b).starts_with(&pv(a)), "{a} then {b}");
            } else {
                assert_eq!(a, b);
            }
        }
    }
    let last = finals.last().expect("a block");
    assert!(last.iter().any(|l| pv(l).len() >= 4), "{last:#?}");
}

// ---------------------------------------------------------------------------
// Parity with the reference
// ---------------------------------------------------------------------------

/// `received` is compared after the contract's normalisation: volatile lines
/// and pairs removed, the path line without the network's label.
fn normalize(line: &str) -> Option<String> {
    // The reference's records place `readyok` and the answer to a setoption
    // (sent before it) by the harness's reading order, not by the engine's:
    // both are left out on each side, and tested on their own above.
    if line == "readyok" || line.starts_with("info string Toby: the option Rating no longer") {
        return None;
    }
    if line.starts_with("info string toby timing") || line.starts_with("info string toby alive") {
        return None;
    }
    if let Some(json) = line.strip_prefix("info string toby path ") {
        let mut v: Value = serde_json::from_str(json).ok()?;
        if let Some(o) = v.as_object_mut() {
            for k in [
                "network",
                "sha256",
                "source_model",
                "runtime",
                "device",
                "dtype",
                "timings",
            ] {
                o.remove(k);
            }
        }
        return Some(format!("info string toby path {v}"));
    }
    if line.starts_with("info ") && !line.starts_with("info string") {
        let mut out = Vec::new();
        let mut it = line.split_whitespace();
        while let Some(t) = it.next() {
            if t == "time" || t == "nps" {
                it.next();
            } else {
                out.push(t);
            }
        }
        return Some(out.join(" "));
    }
    Some(line.split_whitespace().collect::<Vec<_>>().join(" "))
}

/// What the network's tolerance (docs/CONTRACT.md: probabilities 3e-4, W/D/L
/// 2.5e-4) allows on token `i` of a line, with one unit of the last digit shown
/// for the rounding. None: the token must be identical (depth, nodes, ranks,
/// counts, moves, ratings, `E`: nothing there comes from the network).
fn tolerance(t: &[&str], i: usize, display: &str) -> Option<f64> {
    const PROB: f64 = 3e-4;
    const WDL: f64 = 2.5e-4;
    let num = |s: &str| s.trim_matches(['(', ')', '%', '+']).parse::<f64>().ok();
    let key = if i > 0 { t[i - 1] } else { "" };
    let count = |name: &str| {
        t.iter()
            .position(|x| *x == name)
            .and_then(|k| t.get(k + 1))
            .and_then(|x| num(x))
            .unwrap_or(1.0)
    };
    match key {
        "prob" | "maia" => return Some(PROB + 1e-5),
        "es" => return Some(PROB + 1e-4),
        "gap" => return Some(2.0 * PROB + 1e-4),
        "covered" => return Some(PROB * count("evaluated").max(1.0) + 1e-4),
        // The mass of the moves not listed: a sum of their probabilities.
        "others" => return Some(PROB * num(t.get(i + 1)?).unwrap_or(1.0).max(1.0) + 1e-4),
        "N:" => return Some(PROB * 1e5 + 1.0),
        "(P:" => return Some(PROB * 100.0 + 0.01),
        "(WL:" | "(Q:" | "(S:" => return Some(2.0 * WDL + 1e-5),
        "(D:" => return Some(WDL + 1e-3),
        "(V:" => return Some(2.0 * WDL + 1e-4),
        "cp" => {
            let c = num(t[i])?;
            // A probability in percent, or W - L through the tan of the score.
            let slope = 111.714640912 * 1.5620688421 * (1.0 + (c / 111.714640912).powi(2));
            let from_wl = 2.0 * WDL * slope + 1.0;
            return Some(if display == "chessbase" {
                PROB * 100.0 + 1.0
            } else {
                from_wl.max(PROB * 100.0 + 1.0)
            });
        }
        _ => {}
    }
    // W/D/L in per mille: the three numbers after `wdl`.
    if (1..=3).any(|k| i >= k && t[i - k] == "wdl") {
        return Some(WDL * 1000.0 + 1.0);
    }
    // A probability in percent (the summary line).
    if t[i].ends_with('%') {
        return Some(PROB * 100.0 + 0.1);
    }
    None
}

/// Same line, each number within its field's tolerance.
fn same_line(a: &str, b: &str, display: &str) -> bool {
    let (ta, tb): (Vec<&str>, Vec<&str>) = (a.split(' ').collect(), b.split(' ').collect());
    let num = |t: &str| t.trim_matches(['(', ')', '%', '+']).parse::<f64>().ok();
    ta.len() == tb.len()
        && (0..ta.len()).all(|i| {
            ta[i] == tb[i]
                || match (tolerance(&ta, i, display), num(ta[i]), num(tb[i])) {
                    (Some(tol), Some(p), Some(q)) => (p - q).abs() <= tol,
                    _ => false,
                }
        })
}

#[test]
fn tolerances_are_per_field() {
    let d = "standard";
    // Inside the network's tolerance, shown rounded the other way.
    assert!(same_line(
        "prob 0.02867 maia 0.02867",
        "prob 0.02868 maia 0.02868",
        d
    ));
    assert!(same_line("(P: 75.52%) N: 75523", "(P: 75.53%) N: 75540", d));
    assert!(same_line(
        "wdl 557 354 89 es 0.7340",
        "wdl 557 354 89 es 0.7339",
        d
    ));
    // Outside, or not from the network: identical.
    assert!(!same_line("N: 75523", "N: 75600", d));
    assert!(!same_line("nodes 150000", "nodes 150300", d));
    assert!(!same_line("rating 2000 (FIDE)", "rating 2004 (FIDE)", d));
    assert!(!same_line("E = 2000", "E = 2001", d));
    assert!(!same_line("multipv 3", "multipv 4", d));
    assert!(!same_line("depth 10", "depth 11", d));
    assert!(!same_line("prob 0.0500", "prob 0.0510", d));
    assert!(!same_line("wdl 500 300 200", "wdl 503 300 197", d));
    assert!(!same_line("others 0.1000 5", "others 0.1100 5", d));
    assert!(!same_line("pv e2e4", "pv d2d4", d));
}

fn read_jsonl(path: &Path) -> Vec<Value> {
    std::fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .filter(|l| !l.trim().is_empty())
        .filter_map(|l| serde_json::from_str(l).ok())
        .collect()
}

/// The records of `uci_<display>.jsonl` in the committed subset and `$TOBY_FIXTURES`.
fn records(display: &str, subset_only: bool) -> Vec<Value> {
    let mut roots = vec![PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")];
    if !subset_only {
        roots.extend(std::env::var_os("TOBY_FIXTURES").map(PathBuf::from));
    }
    let mut out = Vec::new();
    for root in roots {
        let Ok(dir) = std::fs::read_dir(&root) else {
            continue;
        };
        let mut sets: Vec<PathBuf> = dir.flatten().map(|e| e.path()).collect();
        sets.sort();
        for set in sets {
            out.extend(read_jsonl(&set.join(format!("uci_{display}.jsonl"))));
        }
    }
    // The committed subset is part of the full set: each case counts once.
    let mut seen = std::collections::HashSet::new();
    out.retain(|r| seen.insert(r["id"].to_string()));
    out
}

/// Replays one record: its commands, `stop` where the harness sent it.
fn replay(s: &mut Session, sent: &[String]) -> Vec<String> {
    // Deepening runs only with Move Evaluations on.
    let deepening_off = sent.iter().any(|l| {
        l == "setoption name Deepening value false"
            || l == "setoption name Move Evaluations value Off"
    });
    let infinite = sent
        .iter()
        .any(|l| l.starts_with("go") && l.contains("infinite"));
    // The record's `stop` is sent after the final block, not at once.
    for l in sent.iter().filter(|l| *l != "stop") {
        s.send(l);
    }
    if !infinite {
        return s.until_prefix("bestmove");
    }
    let mut got = s.until(|l| {
        l == "info string toby deepened"
            || l.starts_with("bestmove")
            || (deepening_off && l.starts_with("info string Toby: "))
    });
    if !got.last().is_some_and(|l| l.starts_with("bestmove")) {
        s.send("stop");
        got.extend(s.until_prefix("bestmove"));
    }
    got
}

/// What the reference sends to every engine before its first case
/// (docs/CONTRACT.md): once-only messages are said there.
fn preamble(s: &mut Session) {
    let defaults = [
        ("White Rating", "0"),
        ("Black Rating", "0"),
        ("Rating Source", "FIDE"),
        ("Time Control", "Classical"),
        ("Display", "Standard"),
        ("MultiPV", "500"),
        ("UCI_ShowWDL", "true"),
        ("Provisional Lines", "true"),
        ("Deepening", "true"),
        ("Move Evaluations", "Toby 2"),
        ("Position Evaluation", "Toby 2"),
        ("Base Time", "0"),
        ("Increment", "-1"),
    ];
    s.send("uci");
    s.until_prefix("uciok");
    s.send("isready");
    s.until_prefix("readyok");
    for (n, v) in defaults {
        s.send(&format!("setoption name {n} value {v}"));
    }
    s.send("position startpos");
    s.send("go movetime 300");
    s.until_prefix("bestmove");
}

/// Cases where moves of equal probability within the network's tolerance swap
/// places in the list (the lines are identical otherwise): the contract's
/// explained ties. Checked by hand.
const KNOWN_TIES: [&str; 1] = ["limits-max_moves-218-0"];

/// Replays the records of a display; returns (cases compared, cases that differ).
fn parity(display: &str, subset_only: bool) -> (usize, usize) {
    let Some((m, sf)) = real_env() else {
        return (0, 0);
    };
    let records = records(display, subset_only);
    assert!(!records.is_empty(), "no uci_{display}.jsonl fixture");
    let (mut wrong, mut compared) = (0, 0);
    for r in &records {
        let id = r["id"].as_str().unwrap_or("?");
        eprintln!("case {id}");
        let sent: Vec<String> = r["sent"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect();
        if id.contains("handshake") {
            continue; // the port's own handshake, checked above
        }
        compared += 1;
        let want: Vec<String> = r["received"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|v| v.as_str())
            .filter_map(normalize)
            .collect();
        let mut s = Session::start(&[("TOBY_MODELS", &m), ("STOCKFISH", &sf)]);
        preamble(&mut s);
        let got: Vec<String> = replay(&mut s, &sent)
            .iter()
            .filter_map(|l| normalize(l))
            .collect();
        let same =
            got.len() == want.len() && got.iter().zip(&want).all(|(a, b)| same_line(a, b, display));
        if !same && KNOWN_TIES.contains(&id) {
            eprintln!("{id}: differs by a tie order, accepted");
        } else if !same {
            wrong += 1;
            let commands: Vec<&String> = sent
                .iter()
                .filter(|l| !l.starts_with("setoption") && !l.starts_with("position"))
                .collect();
            eprintln!(
                "{id}: differs, sent {commands:?}\n--- got\n{}\n--- want\n{}",
                got.join("\n"),
                want.join("\n")
            );
        }
    }
    (compared, wrong)
}

/// Docs/CONTRACT.md: the same answer on at least 99.5 % of the positions.
fn check_parity(display: &str) {
    let (compared, wrong) = parity(display, false);
    assert!(
        wrong * 200 <= compared,
        "{wrong} of {compared} cases differ"
    );
}

#[test]
fn parity_standard() {
    check_parity("standard");
}

#[test]
fn parity_chessbase() {
    check_parity("chessbase");
}

#[test]
fn parity_nibbler() {
    check_parity("nibbler");
}

#[test]
fn parity_full_display() {
    check_parity("full");
}

/// The committed subset alone, strictly: every case identical within the tolerances.
#[test]
fn parity_subset() {
    let mut bad = 0;
    for d in ["standard", "chessbase", "nibbler", "full"] {
        let (compared, wrong) = parity(d, true);
        eprintln!("subset {d}: {wrong} of {compared} differ");
        bad += wrong;
    }
    assert_eq!(bad, 0);
}
