// SPDX-License-Identifier: AGPL-3.0-only

//! Stockfish 19 driver: exact command sequence, pass 1 and pass 2 parsing, cache.
//!
//! Mirrors `StockfishCalc` of the reference (`toby_uci.py`) as driven through
//! python-chess 1.11.2 (`chess/engine.py`, `UciProtocol`). The network learned
//! on these exact values, so commands and reading rules must not drift.
//!
//! # Commands sent (python-chess 1.11.2)
//!
//! Launch: `uci`, then (Threads is 1 = default, so not sent) `setoption name
//! Hash value 64` (64 MB per thread; `Threads` sent only when != its default).
//! There is no `isready` at launch.
//!
//! One search, in this order (each `setoption` only when the value differs from
//! what python-chess believes the engine holds, except the button):
//! 1. `setoption name Clear Hash`
//! 2. `Ponder` false / `UCI_AnalyseMode` true, only if the engine lists them
//! 3. `setoption name MultiPV value <n>` (pass 1: legal move count; pass 2: number of candidates)
//! 4. `ucinewgame` then `isready` (wait for `readyok`), when it is the engine's first
//!    search, or when the previous search was of the other kind: pass 1 passes
//!    `game=None`, pass 2 a fresh object each time, so pass 2 always sends them and
//!    pass 1 sends them again after a pass 2
//! 5. `position startpos` or `position fen <FEN only, no moves>`
//! 6. `go nodes <N>` (pass 2 adds ` searchmoves <candidates, given order>`)
//!
//! # Reading
//!
//! Pass 1 ([`Pass1Parser`]): only `info` lines with a `pv` and a `score`.
//! Pass 2 ([`Pass2Parser`]): last value per MultiPV rank, python-chess merge.
//!
//! Known, accepted differences: the legality of the `pv` moves is not checked
//! (python-chess drops a `pv` holding an illegal move; Stockfish never sends
//! one); `currline` and `refutation` are not interpreted (Stockfish only sends
//! them on request); the optional on-disk cache file (`TOBY_SF_CACHE_FILE`) is
//! not ported; the process priority tweak (`match_priority`) is not ported.

use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

/// Node budget of pass 1 (`V2_BASE`).
pub const PASS1_NODES: u64 = 150_000;
/// Node budget of pass 2 (`V2_EXT`).
pub const PASS2_NODES: u64 = 250_000;
/// Hash size per search thread, in MB.
pub const HASH_MB_PER_THREAD: u32 = 64;
/// Default size of the answer cache (`TOBY_SF_CACHE_SIZE`).
pub const CACHE_CAPACITY: usize = 20_000;
/// Value of a mate for the side to move (the networks learned it).
pub const MATE_CP: i32 = 10_000;
/// First depth taken as a checkpoint in pass 1.
pub const MIN_CHECKPOINT_DEPTH: u32 = 8;
/// Half-moves of a principal variation kept in the detail.
pub const PV_KEPT: usize = 12;
/// Last moves of the game history that enter the cache key.
pub const HISTORY_IN_KEY: usize = 8;
/// Last component of the cache key (changes when the key semantics change).
pub const CACHE_KEY_VERSION: &str = "v3";
/// The version the networks were trained and tested with.
pub const TESTED_VERSION: (u32, u32) = (19, 0);
/// Name of the tested version, for messages.
pub const TESTED_NAME: &str = "Stockfish 19";
/// FEN python-chess writes as `startpos`.
pub const START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);
const READY_TIMEOUT: Duration = Duration::from_secs(60);
const POLL: Duration = Duration::from_millis(50);
/// How long an engine may take to answer `stop` before it is killed.
const STOP_GRACE: Duration = Duration::from_secs(3);
/// Stockfish accepts at most 256 lines; a larger rank is a corrupt line.
const MAX_RANK: u32 = 1024;
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// What can go wrong while launching or driving Stockfish.
#[derive(Debug)]
pub enum StockfishError {
    /// No file at this path.
    NotFound(PathBuf),
    /// The file exists but could not be started.
    Spawn {
        path: PathBuf,
        source: std::io::Error,
    },
    /// The program did not answer `uci` with `uciok` (not a UCI engine).
    NotUci(String),
    /// An option the driver needs is not listed by the engine.
    UnsupportedOption(String),
    /// A value outside the range the engine announced for an option.
    InvalidOption(String),
    /// Reading or writing the engine's pipes failed.
    Io(std::io::Error),
    /// The engine process ended.
    EngineExited,
    /// The engine did not answer in time or said something unexpected.
    Protocol(String),
    /// A line break in a FEN or a move: it would inject a second command.
    InvalidInput(String),
    /// A thread panicked while it owned the engine: its state is unknown.
    Poisoned,
}

impl fmt::Display for StockfishError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFound(p) => write!(f, "Stockfish not found at {}", p.display()),
            Self::Spawn { path, source } => {
                write!(f, "cannot start {}: {source}", path.display())
            }
            Self::NotUci(why) => write!(f, "not a UCI engine: {why}"),
            Self::UnsupportedOption(n) => write!(f, "engine does not support option {n}"),
            Self::InvalidOption(m) => write!(f, "invalid option value: {m}"),
            Self::Io(e) => write!(f, "engine I/O error: {e}"),
            Self::EngineExited => write!(f, "engine process ended"),
            Self::Protocol(m) => write!(f, "engine protocol error: {m}"),
            Self::InvalidInput(m) => write!(f, "invalid input: {m}"),
            Self::Poisoned => write!(f, "engine state lost after a panic"),
        }
    }
}

impl std::error::Error for StockfishError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Spawn { source, .. } => Some(source),
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for StockfishError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

// ---------------------------------------------------------------------------
// Version
// ---------------------------------------------------------------------------

/// `(major, minor)` of an `id name` such as `Stockfish 19` or `Stockfish 19.1`,
/// None for anything else (the reference regex `Stockfish (\d+)(?:\.(\d+))?(?:\s|$)`).
pub fn parse_version(name: &str) -> Option<(u32, u32)> {
    let rest = name.strip_prefix("Stockfish ")?;
    let (major, rest) = take_digits(rest)?;
    let boundary = |s: &str| s.is_empty() || s.starts_with(char::is_whitespace);
    if boundary(rest) {
        return Some((major, 0));
    }
    let (minor, rest) = take_digits(rest.strip_prefix('.')?)?;
    boundary(rest).then_some((major, minor))
}

fn take_digits(s: &str) -> Option<(u32, &str)> {
    let end = s.find(|c: char| !c.is_ascii_digit()).unwrap_or(s.len());
    if end == 0 {
        return None;
    }
    Some((s[..end].parse().ok()?, &s[end..]))
}

/// The warning for a Stockfish older than the tested one, or one that cannot be
/// read (`check_version`); None when it is the tested version or a newer one.
/// The caller prints it, once per process.
pub fn version_warning(engine_name: &str) -> Option<String> {
    match parse_version(engine_name) {
        Some(v) if v >= TESTED_VERSION => None,
        _ => Some(format!(
            "Toby: WARNING Stockfish '{engine_name}' is older than the tested version or not \
             recognized ({TESTED_NAME}): Toby's numbers are not validated with it"
        )),
    }
}

// ---------------------------------------------------------------------------
// Pure command builders
// ---------------------------------------------------------------------------

/// `position startpos` or `position fen <fen>` (no moves: the position alone).
pub fn position_command(fen: &str) -> String {
    if fen == START_FEN {
        "position startpos".to_string()
    } else {
        format!("position fen {fen}")
    }
}

/// `go nodes <n>`, plus ` searchmoves <moves>` when given (`0000` for an empty list).
pub fn go_command(nodes: u64, search_moves: Option<&[String]>) -> String {
    let mut line = format!("go nodes {}", nodes.max(1));
    if let Some(moves) = search_moves {
        line.push_str(" searchmoves");
        if moves.is_empty() {
            line.push_str(" 0000");
        }
        for m in moves {
            line.push(' ');
            line.push_str(m);
        }
    }
    line
}

/// `setoption name <name>` with ` value <value>` when there is one.
pub fn setoption_command(name: &str, value: Option<&str>) -> String {
    match value {
        Some(v) => format!("setoption name {name} value {v}"),
        None => format!("setoption name {name}"),
    }
}

// ---------------------------------------------------------------------------
// Options and the command planner (python-chess UciProtocol state)
// ---------------------------------------------------------------------------

/// Type of an option announced by `option name ... type ...`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OptionKind {
    Check,
    Spin { min: Option<i64>, max: Option<i64> },
    Combo,
    Button,
    Text,
}

/// An option as announced by the engine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OptionDef {
    pub name: String,
    pub kind: OptionKind,
    /// Default, normalised the way the planner compares values (`true`/`false`, integers).
    pub default: Option<String>,
}

/// A value to give to an option.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OptValue {
    Int(i64),
    Bool(bool),
    /// The value of a button option: nothing, always sent.
    Button,
}

/// Parses what follows `option` in an `option name X type spin default 1 min 1 max 9` line.
pub fn parse_option_line(rest: &str) -> Option<OptionDef> {
    const KEYS: [&str; 5] = ["name", "type", "default", "min", "max"];
    let mut parts: HashMap<&str, Vec<&str>> = HashMap::new();
    let mut current: Option<&str> = None;
    for tok in rest.split_whitespace() {
        if let Some(key) = KEYS.iter().copied().find(|k| *k == tok) {
            if !parts.contains_key(key) {
                parts.insert(key, Vec::new());
                current = Some(key);
                continue;
            }
        } else if tok == "var" {
            current = None; // combo values are not needed
            continue;
        }
        if let Some(words) = current.and_then(|key| parts.get_mut(key)) {
            words.push(tok);
        }
    }
    let join = |k: &str| parts.get(k).map(|w| w.join(" ")).unwrap_or_default();
    let name = join("name");
    if name.is_empty() {
        return None;
    }
    let number = |k: &str| join(k).parse::<i64>().ok();
    let raw_default = join("default");
    let (kind, default) = match join("type").as_str() {
        "check" => (
            OptionKind::Check,
            Some(normalise_bool(&raw_default).to_string()),
        ),
        "spin" => (
            OptionKind::Spin {
                min: number("min"),
                max: number("max"),
            },
            raw_default.parse::<i64>().ok().map(|v| v.to_string()),
        ),
        "combo" => (OptionKind::Combo, Some(raw_default)),
        "button" => (OptionKind::Button, None),
        _ => (OptionKind::Text, Some(raw_default)),
    };
    Some(OptionDef {
        name,
        kind,
        default,
    })
}

fn normalise_bool(s: &str) -> bool {
    !s.is_empty() && s != "false"
}

/// Lines to write for one search, in order. When `new_game` is set, `pre` ends
/// with `ucinewgame` and `isready`, and the caller waits for `readyok` before `post`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SearchPlan {
    pub pre: Vec<String>,
    pub new_game: bool,
    pub post: Vec<String>,
}

impl SearchPlan {
    /// Every line written, in order (what the fixtures call `sent`).
    pub fn lines(&self) -> Vec<String> {
        self.pre.iter().chain(self.post.iter()).cloned().collect()
    }
}

/// What python-chess keeps about the engine between two searches, to send only
/// what changed. Pure: no I/O, so transcripts replay without an engine.
#[derive(Clone, Debug)]
pub struct Protocol {
    options: HashMap<String, OptionDef>,
    config: HashMap<String, String>,
    first_game: bool,
    /// The previous `game` argument was an object (pass 2), not None (pass 1).
    game_is_object: bool,
}

impl Protocol {
    /// State right after the handshake: every option at its default.
    pub fn new(defs: Vec<OptionDef>) -> Self {
        let mut options = HashMap::new();
        let mut config = HashMap::new();
        for def in defs {
            let key = def.name.to_lowercase();
            if let Some(d) = &def.default {
                config.insert(key.clone(), d.clone());
            }
            options.insert(key, def);
        }
        Self {
            options,
            config,
            first_game: true,
            game_is_object: false,
        }
    }

    pub fn has_option(&self, name: &str) -> bool {
        self.options.contains_key(&name.to_lowercase())
    }

    /// `_setoption`: pushes the `setoption` line when the value differs from the
    /// one held (a button is always sent) and remembers it.
    pub fn set_option(
        &mut self,
        out: &mut Vec<String>,
        name: &str,
        value: OptValue,
    ) -> Result<(), StockfishError> {
        let key = name.to_lowercase();
        let def = self
            .options
            .get(&key)
            .ok_or_else(|| StockfishError::UnsupportedOption(name.to_string()))?;
        let parsed: Option<String> = match (&def.kind, value) {
            (OptionKind::Button, _) => None,
            (OptionKind::Spin { min, max }, OptValue::Int(v)) => {
                if min.is_some_and(|m| v < m) || max.is_some_and(|m| v > m) {
                    return Err(StockfishError::InvalidOption(format!("{name} = {v}")));
                }
                Some(v.to_string())
            }
            (OptionKind::Check, OptValue::Bool(b)) => Some(b.to_string()),
            _ => {
                return Err(StockfishError::InvalidOption(format!(
                    "{name}: value of the wrong kind"
                )))
            }
        };
        if parsed.is_none() || self.config.get(&key) != parsed.as_ref() {
            out.push(setoption_command(name, parsed.as_deref()));
            match parsed {
                Some(v) => {
                    self.config.insert(key, v);
                }
                None => {
                    self.config.remove(&key);
                }
            }
        }
        Ok(())
    }

    /// Lines written right after the handshake: `Threads` (when not the default)
    /// then `Hash`, as `configure({"Threads": t, "Hash": 64 * t})`.
    /// `hash_mb`: another `Hash`.
    pub fn launch_lines(
        &mut self,
        threads: u32,
        hash_mb: Option<u32>,
    ) -> Result<Vec<String>, StockfishError> {
        let t = threads.max(1);
        let mut out = Vec::new();
        self.set_option(&mut out, "Threads", OptValue::Int(i64::from(t)))?;
        self.set_option(
            &mut out,
            "Hash",
            OptValue::Int(i64::from(hash_mb.unwrap_or(HASH_MB_PER_THREAD * t))),
        )?;
        Ok(out)
    }

    /// Lines of a pass 1 search: MultiPV = legal move count, `go nodes <nodes>`.
    pub fn plan_pass1(
        &mut self,
        fen: &str,
        nodes: u64,
        legal_moves: usize,
    ) -> Result<SearchPlan, StockfishError> {
        self.plan(fen, go_command(nodes, None), legal_moves, false)
    }

    /// Lines of a pass 2 search: MultiPV = candidates, `searchmoves` in the given order.
    pub fn plan_pass2(
        &mut self,
        fen: &str,
        nodes: u64,
        candidates: &[String],
    ) -> Result<SearchPlan, StockfishError> {
        let go = go_command(nodes, Some(candidates));
        self.plan(fen, go, candidates.len(), true)
    }

    fn plan(
        &mut self,
        fen: &str,
        go: String,
        multipv: usize,
        fresh_game: bool,
    ) -> Result<SearchPlan, StockfishError> {
        check_line(fen)?;
        check_line(&go)?;
        let mut pre = Vec::new();
        self.set_option(&mut pre, "Clear Hash", OptValue::Button)?;
        if self.has_option("Ponder") {
            self.set_option(&mut pre, "Ponder", OptValue::Bool(false))?;
        }
        if self.has_option("UCI_AnalyseMode") {
            self.set_option(&mut pre, "UCI_AnalyseMode", OptValue::Bool(true))?;
        }
        let multipv = i64::try_from(multipv).unwrap_or(i64::MAX);
        if self.has_option("MultiPV") || multipv > 1 {
            self.set_option(&mut pre, "MultiPV", OptValue::Int(multipv))?;
        }
        // python-chess: `first_game or engine.game != game`; pass 1 gives None,
        // pass 2 a new object every time.
        let new_game = self.first_game || fresh_game || self.game_is_object;
        if new_game {
            self.game_is_object = fresh_game;
            self.first_game = false;
            pre.push("ucinewgame".to_string());
            pre.push("isready".to_string());
        }
        Ok(SearchPlan {
            pre,
            new_game,
            post: vec![position_command(fen), go],
        })
    }
}

/// A command is one line: a line break in an argument would send a second command.
fn check_line(text: &str) -> Result<(), StockfishError> {
    if text.contains(['\r', '\n']) {
        return Err(StockfishError::InvalidInput(
            "line break in a command".to_string(),
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Info line parsing
// ---------------------------------------------------------------------------

/// A score as Stockfish sends it, from the side to move.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Score {
    Cp(i32),
    Mate(i32),
}

impl Score {
    /// Centipawns for the side to move, a mate being +-10 000
    /// (`mate()` > 0 gives +10 000, anything else -10 000).
    pub fn value(self) -> i32 {
        match self {
            Self::Cp(c) => c,
            Self::Mate(m) if m > 0 => MATE_CP,
            Self::Mate(_) => -MATE_CP,
        }
    }

    fn mate_distance(self) -> Option<i32> {
        match self {
            Self::Mate(m) => Some(m),
            Self::Cp(_) => None,
        }
    }
}

/// The keys of an `info` line the reference reads.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct InfoLine {
    pub depth: Option<u32>,
    pub nodes: Option<u64>,
    pub multipv: Option<u32>,
    pub score: Option<Score>,
    /// `lowerbound` or `upperbound` followed the score.
    pub bound: bool,
    /// Moves of the `pv` key when present (possibly empty).
    pub pv: Option<Vec<String>>,
}

fn is_uci_move(tok: &str) -> bool {
    if tok == "0000" {
        return true;
    }
    let b = tok.as_bytes();
    let square = |f: u8, r: u8| (b'a'..=b'h').contains(&f) && (b'1'..=b'8').contains(&r);
    match b.len() {
        4 => square(b[0], b[1]) && square(b[2], b[3]),
        5 => square(b[0], b[1]) && square(b[2], b[3]) && b"pnbrqk".contains(&b[4]),
        _ => false,
    }
}

/// Takes the next token when there is one (python-chess consumes it before converting it).
fn next<'a>(toks: &[&'a str], i: &mut usize) -> Option<&'a str> {
    let t = toks.get(*i).copied();
    if t.is_some() {
        *i += 1;
    }
    t
}

/// Reads what follows `info`, token by token, as python-chess `_parse_uci_info` does.
pub fn parse_info(rest: &str) -> InfoLine {
    let toks: Vec<&str> = rest.split_whitespace().collect();
    let mut out = InfoLine::default();
    let mut i = 0;
    while i < toks.len() {
        let param = toks[i];
        i += 1;
        match param {
            "string" => break,
            "depth" => {
                out.depth = next(&toks, &mut i)
                    .and_then(|t| t.parse().ok())
                    .or(out.depth)
            }
            "nodes" => {
                out.nodes = next(&toks, &mut i)
                    .and_then(|t| t.parse().ok())
                    .or(out.nodes)
            }
            "multipv" => {
                out.multipv = next(&toks, &mut i)
                    .and_then(|t| t.parse().ok())
                    .or(out.multipv);
            }
            "seldepth" | "currmovenumber" | "hashfull" | "nps" | "tbhits" | "cpuload" | "time"
            | "ebf" | "currmove" => {
                next(&toks, &mut i);
            }
            "score" => {
                let kind = next(&toks, &mut i);
                let value = next(&toks, &mut i);
                if matches!(toks.get(i), Some(&"lowerbound" | &"upperbound")) {
                    out.bound = true;
                    i += 1;
                }
                let n = value.and_then(|v| v.parse::<i32>().ok());
                out.score = match (kind, n) {
                    (Some("cp"), Some(n)) => Some(Score::Cp(n)),
                    (Some("mate"), Some(n)) => Some(Score::Mate(n)),
                    _ => out.score,
                };
            }
            "wdl" => {
                for _ in 0..3 {
                    next(&toks, &mut i);
                }
            }
            "pv" => {
                let mut moves = Vec::new();
                while i < toks.len() && is_uci_move(toks[i]) {
                    moves.push(toks[i].to_string());
                    i += 1;
                }
                out.pv = Some(moves);
            }
            _ => {}
        }
    }
    out
}

/// What follows `info` on an engine line, None for any other line.
fn info_rest(line: &str) -> Option<&str> {
    let rest = line.trim_start().strip_prefix("info")?;
    (rest.is_empty() || rest.starts_with(char::is_whitespace)).then_some(rest)
}

// ---------------------------------------------------------------------------
// Pass 1 parser
// ---------------------------------------------------------------------------

/// Details of the iteration pass 1 was read from (`StockfishCalc.last`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Detail {
    pub depth: Option<u32>,
    pub nodes: Option<u64>,
    /// Mate distance per move (None when the move has a centipawn score).
    pub mate: BTreeMap<String, Option<i32>>,
    /// First `PV_KEPT` half-moves of the principal variation, space separated.
    pub pv: BTreeMap<String, String>,
}

/// Move (UCI) to centipawns for the side to move, in the order the reference
/// dictionary holds them: Stockfish's MultiPV order. Ties are broken by this
/// order (`max(base, key=base.get)`, stable `sorted`), so it must be kept.
pub type Values = Vec<(String, i32)>;

/// Values of pass 1.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pass1Result {
    pub values: Values,
    pub detail: Detail,
}

/// Sets a value, keeping the position of the first insertion (a Python dict).
fn upsert(values: &mut Values, key: &str, value: i32) {
    match values.iter_mut().find(|e| e.0 == key) {
        Some(e) => e.1 = value,
        None => values.push((key.to_string(), value)),
    }
}

#[derive(Clone, Debug, Default)]
struct DepthData {
    values: Values,
    nodes: u64,
    mate: BTreeMap<String, Option<i32>>,
    pv: BTreeMap<String, String>,
}

/// Reads the lines of a pass 1 search as they arrive.
#[derive(Clone, Debug)]
pub struct Pass1Parser {
    legal_moves: usize,
    budget: u64,
    per: BTreeMap<u32, DepthData>,
    last: Values,
}

impl Pass1Parser {
    /// `legal_moves`: number of legal moves (the MultiPV given); `budget`: the node limit.
    pub fn new(legal_moves: usize, budget: u64) -> Self {
        Self {
            legal_moves,
            budget,
            per: BTreeMap::new(),
            last: Values::new(),
        }
    }

    /// Reads one raw line (anything but `info` is ignored). Returns the depth and
    /// its values each time an iteration of depth >= 8 has a value for every legal
    /// move (the `on_depth` callback of the reference).
    pub fn feed(&mut self, line: &str) -> Option<(u32, Values)> {
        self.feed_info(info_rest(line)?)
    }

    /// Same, for what follows `info`.
    pub fn feed_info(&mut self, rest: &str) -> Option<(u32, Values)> {
        let info = parse_info(rest);
        let (Some(pv), Some(score)) = (info.pv.as_ref(), info.score) else {
            return None;
        };
        let first = pv.first()?;
        let cp = score.value();
        upsert(&mut self.last, first, cp);
        let depth = info.depth.unwrap_or(0);
        if depth < MIN_CHECKPOINT_DEPTH || info.bound {
            return None;
        }
        let data = self.per.entry(depth).or_default();
        upsert(&mut data.values, first, cp);
        data.nodes = data.nodes.max(info.nodes.unwrap_or(0));
        data.mate.insert(first.clone(), score.mate_distance());
        let line: Vec<&str> = pv.iter().take(PV_KEPT).map(String::as_str).collect();
        data.pv.insert(first.clone(), line.join(" "));
        (data.values.len() == self.legal_moves).then(|| (depth, data.values.clone()))
    }

    /// The final choice: the deepest complete iteration within the budget, else
    /// the shallowest complete one, else the last values when they cover every
    /// move, else None.
    pub fn finish(self) -> Option<Pass1Result> {
        let n = self.legal_moves;
        let full: Vec<u32> = self
            .per
            .iter()
            .filter(|(_, d)| d.values.len() == n)
            .map(|(k, _)| *k)
            .collect();
        // `full` only holds keys of `per`, so the lookups below cannot miss.
        let within = full
            .iter()
            .copied()
            .filter(|d| self.per.get(d).is_some_and(|x| x.nodes <= self.budget))
            .max();
        let chosen = within.or_else(|| full.iter().copied().min());
        if let Some((d, data)) = chosen.and_then(|d| Some((d, self.per.get(&d)?))) {
            return Some(Pass1Result {
                values: data.values.clone(),
                detail: Detail {
                    depth: Some(d),
                    nodes: Some(data.nodes),
                    mate: data.mate.clone(),
                    pv: data.pv.clone(),
                },
            });
        }
        if self.last.len() == n {
            let d = self.per.keys().max().copied().unwrap_or(0);
            let data = self.per.get(&d);
            return Some(Pass1Result {
                values: self.last.clone(),
                detail: Detail {
                    depth: Some(d),
                    nodes: Some(data.map_or(0, |x| x.nodes)),
                    mate: data.map(|x| x.mate.clone()).unwrap_or_default(),
                    pv: data.map(|x| x.pv.clone()).unwrap_or_default(),
                },
            });
        }
        None
    }
}

/// Reads a whole pass 1 transcript (raw lines received) without an engine.
pub fn parse_pass1<'a>(
    lines: impl IntoIterator<Item = &'a str>,
    legal_moves: usize,
    budget: u64,
) -> Option<Pass1Result> {
    let mut parser = Pass1Parser::new(legal_moves, budget);
    for line in lines {
        parser.feed(line);
    }
    parser.finish()
}

// ---------------------------------------------------------------------------
// Pass 2 parser
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
struct RankState {
    pv: Option<Vec<String>>,
    score: Option<Score>,
}

/// Reads the lines of a pass 2 search: the last `pv` and `score` seen per MultiPV rank
/// (python-chess `AnalysisResult.multipv`), with no bound or depth filter.
#[derive(Clone, Debug)]
pub struct Pass2Parser {
    ranks: Vec<RankState>,
}

impl Default for Pass2Parser {
    fn default() -> Self {
        Self::new()
    }
}

impl Pass2Parser {
    pub fn new() -> Self {
        Self {
            ranks: vec![RankState::default()],
        }
    }

    /// Reads one raw line (anything but `info` is ignored).
    pub fn feed(&mut self, line: &str) {
        if let Some(rest) = info_rest(line) {
            self.feed_info(rest);
        }
    }

    /// Same, for what follows `info`.
    pub fn feed_info(&mut self, rest: &str) {
        let info = parse_info(rest);
        let rank = info.multipv.unwrap_or(1);
        if rank == 0 || rank > MAX_RANK {
            return;
        }
        let rank = rank as usize;
        if self.ranks.len() < rank {
            self.ranks.resize_with(rank, RankState::default);
        }
        let state = &mut self.ranks[rank - 1];
        if info.pv.is_some() {
            state.pv = info.pv;
        }
        if info.score.is_some() {
            state.score = info.score;
        }
    }

    /// Move (first of the `pv`) to centipawns, in rank order, for the ranks that have both.
    pub fn finish(self) -> Values {
        let mut out = Values::new();
        for r in self.ranks {
            if let (Some(pv), Some(score)) = (r.pv, r.score) {
                if let Some(first) = pv.into_iter().next() {
                    upsert(&mut out, &first, score.value());
                }
            }
        }
        out
    }
}

/// Reads a whole pass 2 transcript (raw lines received) without an engine.
pub fn parse_pass2<'a>(lines: impl IntoIterator<Item = &'a str>) -> Values {
    let mut parser = Pass2Parser::new();
    for line in lines {
        parser.feed(line);
    }
    parser.finish()
}

// ---------------------------------------------------------------------------
// Cache
// ---------------------------------------------------------------------------

/// Budget part of the cache key of a pass 1 search.
pub fn pass1_budget(nodes: u64) -> String {
    nodes.to_string()
}

/// Budget part of the cache key of a pass 2 search: the moves, in their order
/// (Stockfish's answer depends on it).
pub fn pass2_budget(nodes: u64, candidates: &[String]) -> String {
    format!("ext{nodes}:{}", candidates.join(","))
}

/// `FEN | last 8 moves | budget | threads | Stockfish name | v3`.
pub fn cache_key(
    fen: &str,
    history: &[String],
    budget: &str,
    threads: u32,
    engine_name: &str,
) -> String {
    let tail = &history[history.len().saturating_sub(HISTORY_IN_KEY)..];
    [
        fen,
        &tail.join(" "),
        budget,
        &threads.to_string(),
        engine_name,
        CACHE_KEY_VERSION,
    ]
    .join("|")
}

#[derive(Debug, Clone)]
struct CacheEntry {
    values: Values,
    detail: Detail,
    tick: u64,
}

#[derive(Debug, Default)]
struct CacheState {
    entries: HashMap<String, CacheEntry>,
    /// Use tick to key: the smallest is the least recently used.
    by_tick: BTreeMap<u64, String>,
    clock: u64,
}

/// Bounded cache of Stockfish answers, least recently used dropped first.
/// Shared between engines and threads (`Arc<SfCache>`).
#[derive(Debug)]
pub struct SfCache {
    capacity: usize,
    state: Mutex<CacheState>,
}

/// A cached answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheHit {
    pub values: Values,
    pub detail: Detail,
}

impl SfCache {
    /// `capacity` 0 turns the cache off.
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            state: Mutex::new(CacheState::default()),
        }
    }

    /// Capacity from `TOBY_SF_CACHE_SIZE`, `CACHE_CAPACITY` when unset or unreadable.
    pub fn from_env() -> Self {
        // Like the reference: an integer, zero or negative turns the cache off.
        let capacity = std::env::var("TOBY_SF_CACHE_SIZE")
            .ok()
            .and_then(|v| v.trim().parse::<i64>().ok())
            .map_or(CACHE_CAPACITY, |n| usize::try_from(n).unwrap_or(0));
        Self::new(capacity)
    }

    pub fn len(&self) -> usize {
        self.state.lock().map_or(0, |s| s.entries.len())
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The answer for a key; a hit becomes the most recently used.
    pub fn get(&self, key: &str) -> Option<CacheHit> {
        if self.capacity == 0 {
            return None;
        }
        let mut guard = self.state.lock().ok()?;
        let st = &mut *guard;
        st.clock += 1;
        let tick = st.clock;
        let entry = st.entries.get_mut(key)?;
        let old = std::mem::replace(&mut entry.tick, tick);
        let hit = CacheHit {
            values: entry.values.clone(),
            detail: entry.detail.clone(),
        };
        st.by_tick.remove(&old);
        st.by_tick.insert(tick, key.to_string());
        Some(hit)
    }

    /// Stores an answer; the least recently used beyond the capacity are dropped.
    pub fn put(&self, key: &str, values: Values, detail: Detail) {
        if self.capacity == 0 {
            return;
        }
        let Ok(mut guard) = self.state.lock() else {
            return;
        };
        let st = &mut *guard;
        st.clock += 1;
        let tick = st.clock;
        let entry = CacheEntry {
            values,
            detail,
            tick,
        };
        if let Some(old) = st.entries.insert(key.to_string(), entry) {
            st.by_tick.remove(&old.tick);
        }
        st.by_tick.insert(tick, key.to_string());
        while st.entries.len() > self.capacity {
            let Some((_, oldest)) = st.by_tick.pop_first() else {
                break;
            };
            st.entries.remove(&oldest);
        }
    }
}

/// What the reference keeps of a pass 1 answer: the 8 best moves' lines, 8
/// half-moves each, and only the mate distances that exist.
pub fn compact_detail(result: &Pass1Result) -> Detail {
    let mut top: Vec<&(String, i32)> = result.values.iter().collect();
    top.sort_by_key(|(_, v)| Reverse(*v)); // stable: ties keep the MultiPV order
    top.truncate(8);
    let pv = top
        .into_iter()
        .map(|(u, _)| {
            let line = result.detail.pv.get(u).unwrap_or(u);
            let kept: Vec<&str> = line.split_whitespace().take(8).collect();
            (u.clone(), kept.join(" "))
        })
        .collect();
    Detail {
        depth: result.detail.depth,
        nodes: result.detail.nodes,
        mate: result
            .detail
            .mate
            .iter()
            .filter(|(_, m)| m.is_some())
            .map(|(k, m)| (k.clone(), *m))
            .collect(),
        pv,
    }
}

// ---------------------------------------------------------------------------
// The engine
// ---------------------------------------------------------------------------

/// How to start an engine.
#[derive(Clone, Debug)]
pub struct LaunchOptions {
    /// Search threads: 1 reproduces the training values; more changes them.
    pub threads: u32,
    /// Cache shared by the engines of the process (None: no cache).
    pub cache: Option<Arc<SfCache>>,
    /// `Hash` in MB (None: the reference's, `HASH_MB_PER_THREAD` per thread).
    pub hash_mb: Option<u32>,
}

impl Default for LaunchOptions {
    fn default() -> Self {
        Self {
            threads: 1,
            hash_mb: None,
            cache: None,
        }
    }
}

/// A position to search: the FEN alone is sent to Stockfish, the last moves only
/// enter the cache key (repetitions).
#[derive(Clone, Copy, Debug)]
pub struct Position<'a> {
    pub fen: &'a str,
    pub history: &'a [String],
}

struct Io {
    child: Child,
    stdin: ChildStdin,
    lines: Receiver<String>,
}

impl Io {
    fn send(&mut self, line: &str) -> Result<(), StockfishError> {
        let written = writeln!(self.stdin, "{line}").and_then(|()| self.stdin.flush());
        match written {
            Ok(()) => Ok(()),
            // A dead engine is reported as such, not as a broken pipe.
            Err(e) => {
                let gone = e.kind() == std::io::ErrorKind::BrokenPipe
                    || matches!(self.child.try_wait(), Ok(Some(_)));
                Err(if gone {
                    StockfishError::EngineExited
                } else {
                    StockfishError::Io(e)
                })
            }
        }
    }

    fn recv(&self, timeout: Duration) -> Result<Option<String>, StockfishError> {
        match self.lines.recv_timeout(timeout) {
            Ok(l) => Ok(Some(l)),
            Err(RecvTimeoutError::Timeout) => Ok(None),
            Err(RecvTimeoutError::Disconnected) => Err(StockfishError::EngineExited),
        }
    }

    fn wait_ready(&self) -> Result<(), StockfishError> {
        let deadline = Instant::now() + READY_TIMEOUT;
        while Instant::now() < deadline {
            if let Some(line) = self.recv(POLL)? {
                if line.trim() == "readyok" {
                    return Ok(());
                }
            }
        }
        Err(StockfishError::Protocol("no readyok".to_string()))
    }
}

impl Drop for Io {
    fn drop(&mut self) {
        let _ = writeln!(self.stdin, "quit");
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

struct Inner {
    io: Io,
    proto: Protocol,
}

/// One Stockfish process. `Sync`: share it as `Arc<Stockfish>`; searches on the
/// same engine run one at a time (the engine is a single resource), engines run
/// in parallel. The speculative and third engines of the search are separate
/// instances sharing one [`SfCache`].
pub struct Stockfish {
    inner: Mutex<Inner>,
    name: String,
    threads: u32,
    cache: Option<Arc<SfCache>>,
}

impl Stockfish {
    /// Starts the engine at `path`, runs the UCI handshake and sets `Hash`.
    pub fn launch(path: &Path, options: &LaunchOptions) -> Result<Self, StockfishError> {
        if !path.is_file() {
            return Err(StockfishError::NotFound(path.to_path_buf()));
        }
        let mut cmd = Command::new(path);
        // Never the parent's stderr: its handle may be invalid in a GUI process.
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        let mut child = cmd.spawn().map_err(|source| StockfishError::Spawn {
            path: path.to_path_buf(),
            source,
        })?;
        let (Some(stdin), Some(stdout)) = (child.stdin.take(), child.stdout.take()) else {
            let _ = child.kill();
            let _ = child.wait();
            return Err(StockfishError::Protocol("no pipes".to_string()));
        };
        let (tx, lines) = mpsc::channel();
        let reader = thread::Builder::new()
            .name("stockfish-reader".to_string())
            .spawn(move || read_lines(stdout, &tx));
        if let Err(e) = reader {
            let _ = child.kill();
            let _ = child.wait();
            return Err(StockfishError::Io(e));
        }
        let mut io = Io {
            child,
            stdin,
            lines,
        };
        let (name, defs) = handshake(&mut io)?;
        let mut proto = Protocol::new(defs);
        let threads = options.threads.max(1);
        for line in proto.launch_lines(threads, options.hash_mb)? {
            io.send(&line)?;
        }
        Ok(Self {
            inner: Mutex::new(Inner { io, proto }),
            name,
            threads,
            cache: options.cache.clone(),
        })
    }

    /// `id name` of the engine, e.g. `Stockfish 19`.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Threads this engine searches with.
    pub fn threads(&self) -> u32 {
        self.threads
    }

    /// Warning to show when this is not the tested Stockfish (see [`version_warning`]).
    pub fn version_warning(&self) -> Option<String> {
        version_warning(&self.name)
    }

    /// Pass 1: every legal move valued by one MultiPV search of `nodes` nodes.
    /// `legal_moves` is the number of legal moves of the position. `on_depth` is
    /// called each time an iteration of depth >= 8 has a value for every move.
    /// Ok(None): cancelled, or the search ended without a value for every move.
    ///
    /// `fen` is the text of python-chess `Board.fen()` (en passant square only when a
    /// capture is legal). `on_depth` is called while this engine is locked: it must not
    /// search with the same engine. Cancellation: unlike the reference, which only
    /// looks at its stop flag when a line arrives, a search is also stopped while the
    /// engine is silent; the result is None in both.
    pub fn pass1(
        &self,
        pos: &Position<'_>,
        legal_moves: usize,
        nodes: u64,
        cancel: &AtomicBool,
        on_depth: &mut dyn FnMut(u32, &Values),
    ) -> Result<Option<Pass1Result>, StockfishError> {
        let key = cache_key(
            pos.fen,
            pos.history,
            &pass1_budget(nodes),
            self.threads,
            &self.name,
        );
        if let Some(hit) = self.cache.as_ref().and_then(|c| c.get(&key)) {
            return Ok(Some(Pass1Result {
                values: hit.values,
                detail: hit.detail,
            }));
        }
        let mut guard = self.inner.lock().map_err(|_| StockfishError::Poisoned)?;
        let inner = &mut *guard;
        let plan = inner.proto.plan_pass1(pos.fen, nodes, legal_moves)?;
        let mut parser = Pass1Parser::new(legal_moves, nodes);
        let stopped = drive(&mut inner.io, &plan, cancel, |rest| {
            if let Some((depth, values)) = parser.feed_info(rest) {
                on_depth(depth, &values);
            }
        })?;
        if stopped {
            return Ok(None);
        }
        let Some(result) = parser.finish() else {
            return Ok(None);
        };
        if let Some(cache) = &self.cache {
            cache.put(&key, result.values.clone(), compact_detail(&result));
        }
        Ok(Some(result))
    }

    /// Pass 2: a search over the `candidates` only (MultiPV over them, in the given
    /// order), final values in MultiPV rank order. Ok(None): cancelled (also before the
    /// search starts; the reference without a cancel event only looks at its stop flag
    /// before and after, and drops the values at the end: same result, shorter wait).
    pub fn pass2(
        &self,
        pos: &Position<'_>,
        candidates: &[String],
        nodes: u64,
        cancel: &AtomicBool,
    ) -> Result<Option<Values>, StockfishError> {
        let key = cache_key(
            pos.fen,
            pos.history,
            &pass2_budget(nodes, candidates),
            self.threads,
            &self.name,
        );
        if let Some(hit) = self.cache.as_ref().and_then(|c| c.get(&key)) {
            return Ok(Some(hit.values));
        }
        if cancel.load(Ordering::Relaxed) {
            return Ok(None);
        }
        let mut guard = self.inner.lock().map_err(|_| StockfishError::Poisoned)?;
        let inner = &mut *guard;
        let plan = inner.proto.plan_pass2(pos.fen, nodes, candidates)?;
        let mut parser = Pass2Parser::new();
        let stopped = drive(&mut inner.io, &plan, cancel, |rest| {
            parser.feed_info(rest);
        })?;
        if stopped || cancel.load(Ordering::Relaxed) {
            return Ok(None);
        }
        let values = parser.finish();
        if let Some(cache) = &self.cache {
            cache.put(&key, values.clone(), Detail::default());
        }
        Ok(Some(values))
    }
}

/// Sends the engine's lines, one per message; bytes that are not UTF-8 are replaced.
fn read_lines(stdout: std::process::ChildStdout, tx: &mpsc::Sender<String>) {
    let mut reader = BufReader::new(stdout);
    let mut buf = Vec::new();
    loop {
        buf.clear();
        match reader.read_until(b'\n', &mut buf) {
            Ok(0) | Err(_) => break,
            Ok(_) => {
                let line = String::from_utf8_lossy(&buf);
                if tx
                    .send(line.trim_end_matches(['\r', '\n']).to_string())
                    .is_err()
                {
                    break;
                }
            }
        }
    }
}

/// `uci` handshake: the engine name and its options.
fn handshake(io: &mut Io) -> Result<(String, Vec<OptionDef>), StockfishError> {
    // A program that is gone already (not an engine) fails here or at the first read.
    io.send("uci")
        .map_err(|e| StockfishError::NotUci(e.to_string()))?;
    let deadline = Instant::now() + HANDSHAKE_TIMEOUT;
    let mut name = String::new();
    let mut defs = Vec::new();
    while Instant::now() < deadline {
        let line = match io.recv(POLL) {
            Ok(Some(l)) => l,
            Ok(None) => continue,
            Err(_) => return Err(StockfishError::NotUci("the program ended".to_string())),
        };
        let mut toks = line.trim_start().splitn(2, char::is_whitespace);
        match (toks.next(), toks.next()) {
            (Some("uciok"), _) => return Ok((name, defs)),
            (Some("option"), Some(rest)) => defs.extend(parse_option_line(rest)),
            (Some("id"), Some(rest)) => {
                let mut kv = rest.trim_start().splitn(2, char::is_whitespace);
                if let (Some("name"), Some(v)) = (kv.next(), kv.next()) {
                    name = v.trim().to_string();
                }
            }
            _ => {}
        }
    }
    Err(StockfishError::NotUci("no uciok".to_string()))
}

/// Writes a plan, waits for `readyok` when asked, then feeds each `info` line (what
/// follows `info`) to `on_info` until `bestmove`. When `cancel` is set it sends
/// `stop`, drops the remaining lines and returns true once the engine has finished.
fn drive(
    io: &mut Io,
    plan: &SearchPlan,
    cancel: &AtomicBool,
    mut on_info: impl FnMut(&str),
) -> Result<bool, StockfishError> {
    for line in &plan.pre {
        io.send(line)?;
    }
    if plan.new_game {
        io.wait_ready()?;
    }
    for line in &plan.post {
        io.send(line)?;
    }
    let mut stopped: Option<Instant> = None;
    loop {
        if stopped.is_none() && cancel.load(Ordering::Relaxed) {
            io.send("stop")?;
            stopped = Some(Instant::now());
        }
        // An engine that ignores `stop` is killed: its next `bestmove` would be
        // read by the next search, and the caller would wait for ever.
        if stopped.is_some_and(|t| t.elapsed() > STOP_GRACE) {
            let _ = io.child.kill();
            return Err(StockfishError::Protocol(
                "the engine ignored stop".to_string(),
            ));
        }
        let Some(line) = io.recv(POLL)? else {
            continue;
        };
        if let Some(rest) = info_rest(&line) {
            if stopped.is_none() {
                on_info(rest);
            }
        } else if line.trim_start().starts_with("bestmove") {
            return Ok(stopped.is_some());
        }
    }
}
