// SPDX-License-Identifier: AGPL-3.0-only

//! Toby 2 search: candidates, features, heads, children, Deepening, time budget, fallbacks.
//!
//! Port of `toby2.Toby2Search.run` (candidate source "Network", candidate
//! pass "masked"), of the Toby 2 part of `toby_uci._search_t2_answer` (blunder
//! penalty, path line, per-move W/D/L of `T2Children`), of `deepen`,
//! `t2_fallback_answer` and `time_budget`. One search:
//!
//! 1. t = 0: B's body on one thread, Stockfish pass 1 (every legal move,
//!    `PASS1_NODES`) on the main engine.
//! 2. Body done: B's heads with every value input masked give B's top 3; a
//!    second engine starts pass 2 on them at once, a third one (machines with
//!    free cores) on the list each completed pass-1 iteration would give.
//! 3. Candidates: top 3 + Stockfish's top 2 at pass 1 (`v2_candidates`); pass 2
//!    over them (`PASS2_NODES`), a speculative result taken only when its list
//!    is exactly the candidates (same search, cleared hash: same values). The
//!    children's W/D/L of the provisional distribution run meanwhile, on a
//!    thread of their own that a stopped search does not wait for.
//! 4. Values: pass 1's, pass 2's on the candidates; B's heads on them, the
//!    blunder penalty (classical), the children's W/D/L with Y60 (classical).
//!
//! Not ported:
//! - Settings of other products or modules: Maia candidates, the Leela head
//!   (Accurate), the `base150k` candidate pass, the Toby 1.0 modules.
//! - The reference's environment overrides (`TOBY2_CHILD_MASS`,
//!   `TOBY2_CHILD_MIN`, `TOBY2_VALUES_BELOW`, `TOBY2_EVAL_TIMEOUT`,
//!   `TOBY2_SPEC3_FREE`, `TOBY2_SPEC3_MIN_CORES`, `TOBY2_SF_THREADS`,
//!   `TOBY2_CHILD_PREFETCH`, ...): their defaults are constants here
//!   (`TOBY2_CHILD_THREADS` is read).
//! - The 30 s bound of the per-move W/D/L (`T2_EVAL_TIMEOUT`, against a
//!   blocked batch): `stop`, and so the timer, end the child batches here
//!   between two batches, where the reference lets them finish.
//! - The second engine's lock (`_SPEC["busy"]`, shared with review batches): a
//!   speculation the candidates did not use is cancelled at once here, where
//!   the reference lets it run and skips the next search's speculation while
//!   the engine is busy. Same values either way.
//! - Output-identical speed-ups: the Deepening body pipelining (off on the
//!   processor in the reference). The child batches' larger thread count
//!   (`t2_child_threads`) is ported; the reference turns it off when another
//!   torch job may run meanwhile (that pipelining, Toby 1.0's Maia
//!   prefetch), none of which is ported: it is always on here.
//! - The final heads do not wait for the child batch (`before_heads`: the
//!   reference waits so that torch's global thread count is back). tract's
//!   pools are per pass: the heads run on B's while the batch runs on its
//!   own, and waiting measured no faster.
//! - B's threads when Network Threads is 0 (automatic): the child batches'
//!   count (`cpu_threads`), where the reference keeps 2. Same numbers; the
//!   cores are free when B's body or heads run. The third engine's rule
//!   still counts the reference's 2 (`network_threads`).
//!
//! Under a clock (budget of at least `TIMER_MIN_SECONDS`), the timer stops the
//! search and the fallback answers: near the budget, the answer depends on the
//! machine's speed in both engines, and the last two points make the port's
//! speed differ (the best move comes before the children either way, so the
//! child batch's speed never changes it).
//!
//! Left to the UCI facade: the answer when network B is unavailable
//! (Stockfish's best move at `PASS1_NODES` from [`Engines`] alone, else the
//! first legal move: there is no [`Searcher`] without a network), and the
//! path keys of the product options (`sf_threads`, `requested`,
//! `accurate_unavailable`).

use std::fmt;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use tract_onnx::prelude::multithread::current_executor_threads;

use crate::board::{Color, Game, Move, Position};
use crate::dump;
use crate::encoding::{self, Cadence, Context};
use crate::math::{self, Y60Rule};
use crate::net::{Net, NetError, Tokens};
use crate::rating::{self, RatingSource};
use crate::stockfish::{
    self, LaunchOptions, SfCache, Stockfish, StockfishError, Values, PASS1_NODES, PASS2_NODES,
};
use crate::vocab::{self, MoveEntry};

/// Seconds for the move below which B answers alone, value inputs masked (`T2_VALUES_BELOW`).
pub const VALUES_MIN_SECONDS: f64 = 0.6;
/// Seconds for the move from which a timer stops the search (`MAIA_ONLY_BELOW`).
pub const TIMER_MIN_SECONDS: f64 = 0.4;
/// Seconds on the mover's clock below which the budget is 0 (`ZEITNOT_CLOCK`).
pub const ZEITNOT_SECONDS: f64 = 10.0;
/// Moves to go when `go` gives none.
pub const MOVES_TO_GO: f64 = 30.0;
/// Share of the increment a move may use.
const INCREMENT_SHARE: f64 = 0.75;
/// Largest share of the clock a move may use.
const CLOCK_SHARE: f64 = 0.25;
/// Safety margin taken off every budget, in seconds.
const TIME_MARGIN: f64 = 0.15;
const MS_PER_S: f64 = 1000.0;
/// B's own candidates (its top 3) and Stockfish's (its top 2 at pass 1).
pub const NETWORK_CANDIDATES: usize = 3;
pub const STOCKFISH_CANDIDATES: usize = 2;
/// Fewest candidates for a pass 2.
const MIN_PASS2: usize = 2;
/// `child_set`: probability covered and least number of moves (`CHILD_MASS`, `CHILD_MIN`).
pub const CHILD_MASS: f64 = 0.99;
pub const CHILD_MIN: usize = 3;
/// Fast Search: most engines of pass 1, and most threads of pass 2.
pub const FAST_CORES: usize = 4;
/// Fast Search: the nodes of each pass. More than the reference's in pass 2:
/// several threads search less well than one for the same nodes.
pub const FAST_PASS1_NODES: u64 = 100_000;
pub const FAST_PASS2_NODES: u64 = 400_000;
/// Fast Search: hash per engine, cleared before each search.
const FAST_HASH_MB: u32 = 16;
/// Fast Search: probability covered by the children started before pass 1 ends.
const EARLY_MASS: f64 = 0.97;
/// Children per body pass (`CHILD_BATCH`).
pub const CHILD_BATCH: usize = 32;
/// Most threads of a child batch on the processor (`t2_child_threads`).
pub const CHILD_THREADS_MAX: usize = 8;
/// Cores a child batch leaves to the two single-thread engines of pass 2.
const CHILD_THREADS_SPARE: usize = 2;
/// The reference's override of the child batches' threads
/// (`T2_CHILD_THREADS`; unset or 0: automatic).
pub const CHILD_THREADS_ENV: &str = "TOBY2_CHILD_THREADS";
/// Free cores, besides B's threads and two engines, for the third engine (`T2_SPEC3_FREE`).
pub const SPEC3_FREE_CORES: usize = 16;
/// Deepening: weight of the next position's line (`nn/deepening_params.json`, `w`).
pub const DEEPEN_W: f64 = 0.55;
/// Deepening: the most probable listed moves deepened.
pub const DEEPEN_MOVES: usize = 3;
/// Per-move value features, position summary, rating features, all per-move inputs.
const N_FEATURES: usize = 7;
const N_SUMMARY: usize = 6;
const N_RATING: usize = 24;
const N_FR: usize = N_FEATURES + N_RATING;
/// `model.value_features` with no move valued (masked rows, children).
const MASKED_SUMMARY: [f32; N_SUMMARY] = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
/// Values beyond this (in absolute value) are mates (not capped).
const MATE_THRESHOLD: f32 = 9000.0;
const CP_CAP: f32 = 2000.0;
/// What `bestmove` says without a legal move.
const NULL_MOVE: &str = "0000";

// ---------------------------------------------------------------------------
// Settings, go, errors
// ---------------------------------------------------------------------------

/// Option Position Evaluation: Toby 2 (sum over the moves of p x their W/D/L)
/// or Network (B's W/D/L head). The Toby 1.0 modules are not ported.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PositionEval {
    Toby2,
    Network,
}

/// The UCI options a search reads.
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    /// White Rating, Black Rating (0 = not set).
    pub white_rating: u32,
    pub black_rating: u32,
    pub source: RatingSource,
    /// Time Control.
    pub cadence: Cadence,
    /// Base Time in seconds, None for 0.
    pub base: Option<f64>,
    /// Increment in seconds, None for -1 (then the GUI's, with its clocks).
    pub increment: Option<f64>,
    /// Move Evaluations = Toby 2 (false: Off).
    pub move_evals: bool,
    pub position_eval: PositionEval,
    pub deepening: bool,
    /// Human Lines (the port's own option): each child's most probable reply
    /// is computed with its W/D/L, and Deepening keeps its nested answers.
    pub human_lines: bool,
}

/// What a `go` command sets (`time_budget`, `go_clock`, the mover's increment).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Go {
    /// Seconds for the move, None: no limit (analysis).
    pub budget: Option<f64>,
    pub infinite: bool,
    /// (mover's, opponent's) clock in seconds, from `wtime` and `btime`.
    pub clock: Option<(f64, f64)>,
    /// The mover's increment in seconds (`winc` or `binc`).
    pub increment: Option<f64>,
}

/// A `go` value that is not a number (the reference's `ValueError`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GoError(pub String);

impl fmt::Display for GoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "could not convert string to float: '{}'", self.0)
    }
}

impl std::error::Error for GoError {}

#[derive(Debug)]
pub enum SearchError {
    Net(NetError),
    Stockfish(StockfishError),
    /// The position has no legal move.
    NoLegalMove,
    /// A legal move outside the vocabulary (the reference raises).
    Vocabulary,
    /// Stockfish gave no value for these legal moves.
    MissingValues(Vec<String>),
    /// A thread of the search could not start, or panicked.
    Thread,
    /// No W/D/L was computed for this child (an invariant broken).
    ChildMissing(String),
    /// `stop` came while the children ran.
    Stopped,
}

impl fmt::Display for SearchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SearchError::Net(e) => write!(f, "network: {e}"),
            SearchError::Stockfish(e) => write!(f, "Stockfish: {e}"),
            SearchError::NoLegalMove => write!(f, "no legal move"),
            SearchError::Vocabulary => write!(f, "move outside the vocabulary"),
            SearchError::MissingValues(m) => write!(f, "Stockfish gave no value for {m:?}"),
            SearchError::Thread => write!(f, "a search thread failed"),
            SearchError::ChildMissing(u) => write!(f, "no W/D/L for the child after {u}"),
            SearchError::Stopped => write!(f, "stopped"),
        }
    }
}

impl std::error::Error for SearchError {}

impl From<NetError> for SearchError {
    fn from(e: NetError) -> Self {
        SearchError::Net(e)
    }
}

impl From<StockfishError> for SearchError {
    fn from(e: StockfishError) -> Self {
        SearchError::Stockfish(e)
    }
}

// ---------------------------------------------------------------------------
// Answer
// ---------------------------------------------------------------------------

/// Toby 2's per-move W/D/L (`T2Children.finish`), the root mover's view.
#[derive(Clone, Debug, PartialEq)]
pub struct Children {
    /// `child_set` of the final distribution.
    pub moves: Vec<String>,
    /// (W, D, L) of each move: B's W/D/L head on the child, or the game's end.
    pub raw: Vec<[f64; 3]>,
    /// (W, D, L) after Y60 (classical), else None.
    pub y60: Option<Vec<[f64; 3]>>,
    /// (W - L, D) shown for each move (after Y60).
    pub evals: Vec<(f64, f64)>,
    /// Probability of the moves evaluated.
    pub covered: f64,
    /// (W, D, L) of the position: sum of p x W/D/L over the moves, / covered.
    pub wdl: [f64; 3],
    /// Children computed during pass 2, and after the search.
    pub prefetched: usize,
    pub computed_after: usize,
    /// Why the prefetch failed (its moves were computed after the search).
    pub prefetch_error: Option<String>,
    /// Threads tract saw in the child batches of the prefetch and of those
    /// after the search (0: no prefetch).
    pub prefetch_threads: usize,
    pub after_threads: usize,
    /// Human Lines: B's most probable reply after each move computed (value
    /// inputs masked); empty without the option.
    pub replies: Vec<(String, String)>,
}

impl Children {
    /// (W - L, D) of the position.
    pub fn eval(&self) -> (f64, f64) {
        (self.wdl[0] - self.wdl[2], self.wdl[1])
    }
}

/// One Toby 2 answer: what the displays, the dump and `bestmove` read.
#[derive(Clone, Debug, PartialEq)]
pub struct Answer {
    /// python-chess `board.fen()` of the position and the moves from the root.
    pub fen: String,
    pub moves: Vec<String>,
    /// Strengths of the mover and of its opponent.
    pub elo: f64,
    pub elo_opp: f64,
    /// Legal moves, python-chess order.
    pub legal: Vec<String>,
    /// Log-probabilities of `legal`, after the blunder penalty.
    pub logp: Vec<f32>,
    /// B's log-probabilities with every value input masked (Nibbler's "P").
    pub prior: Vec<f32>,
    /// B's W/D/L head (loss, draw, win) for the side to move.
    pub wdl: [f32; 3],
    /// Final values (pass 1, pass 2 on the candidates), Stockfish's order; None: masked.
    pub values: Option<Values>,
    /// Pass-1 values.
    pub base: Option<Values>,
    pub candidates: Option<Vec<String>>,
    /// Beta of the blunder penalty (0: none).
    pub beta: f64,
    /// The `info string toby path` object, in order (all values are text).
    pub path: Vec<(String, String)>,
    /// Seconds per step (volatile: left out of every comparison).
    pub timings: Vec<(&'static str, f64)>,
    /// Per-move W/D/L, when asked for and computed.
    pub children: Option<Children>,
    /// Why the per-move W/D/L are missing although asked for.
    pub children_error: Option<String>,
}

impl Answer {
    /// Probabilities of `legal` (`math.exp` of each log-probability).
    pub fn probabilities(&self) -> Vec<f64> {
        self.logp.iter().map(|&v| f64::from(v).exp()).collect()
    }

    /// Masked probabilities of `legal` (Nibbler's "P").
    pub fn prior_probabilities(&self) -> Vec<f64> {
        self.prior.iter().map(|&v| f64::from(v).exp()).collect()
    }

    /// `pick_move`: the most probable move, the first in legal order on a tie;
    /// `0000` without a legal move.
    pub fn best_move(&self) -> &str {
        most_probable(&self.legal, &self.logp).unwrap_or(NULL_MOVE)
    }

    /// (W - L, D) of B's W/D/L head (`net_root`).
    pub fn head_eval(&self) -> (f64, f64) {
        let [l, d, w] = self.wdl.map(f64::from);
        (w - l, d)
    }

    /// The position's (W - L, D) shown: the children's sum with Position
    /// Evaluation = Toby 2 when they were computed, else the head's.
    pub fn position_eval(&self, pe: PositionEval) -> (f64, f64) {
        match (&self.children, pe) {
            (Some(c), PositionEval::Toby2) => c.eval(),
            _ => self.head_eval(),
        }
    }

    /// The `toby others` numbers: probability and count of the legal moves
    /// not in `listed`.
    pub fn others(&self, listed: &[&str]) -> (f64, usize) {
        let rest: f64 = self
            .legal
            .iter()
            .zip(self.probabilities())
            .filter(|(u, _)| !listed.contains(&u.as_str()))
            .map(|(_, p)| p)
            .sum();
        (
            0.0f64.max(rest),
            self.legal.len().saturating_sub(listed.len()),
        )
    }
}

/// W/D/L from (W - L, D) (`to_wdl` of `toby_uci.deepen`).
pub fn to_wdl(wl: f64, d: f64) -> [f64; 3] {
    [(1.0 - d + wl) / 2.0, d, (1.0 - d - wl) / 2.0]
}

/// Expected score (0-1) of (W - L, D): W + D / 2.
pub fn expected(wl: f64, d: f64) -> f64 {
    let [w, d, _] = to_wdl(wl, d);
    w + d / 2.0
}

// ---------------------------------------------------------------------------
// Time budget
// ---------------------------------------------------------------------------

/// Python's `min(a, b)`: `a` unless `b < a` (NaN kept as Python keeps it).
fn py_min(a: f64, b: f64) -> f64 {
    if b < a {
        b
    } else {
        a
    }
}

/// `num(k)` of `time_budget`: the number after the first token `k`, None
/// when `k` is missing or last. Rust's float syntax stands for Python's
/// `float` (Python also reads `1_000` and non-ASCII digits).
fn go_number(tokens: &[&str], key: &str) -> Result<Option<f64>, GoError> {
    let Some(i) = tokens.iter().position(|t| *t == key) else {
        return Ok(None);
    };
    match tokens.get(i + 1) {
        None => Ok(None),
        Some(v) => v
            .parse::<f64>()
            .map(Some)
            .map_err(|_| GoError((*v).to_string())),
    }
}

fn mover_keys(turn: Color) -> (&'static str, &'static str) {
    match turn {
        Color::White => ("wtime", "winc"),
        Color::Black => ("btime", "binc"),
    }
}

/// `toby_uci.time_budget`: seconds for the move, None without a limit
/// (`infinite`, no clock: analysis). `tokens`: the `go` command split on
/// spaces (with or without `go`).
pub fn time_budget(tokens: &[&str], turn: Color) -> Result<Option<f64>, GoError> {
    if tokens.contains(&"infinite") {
        return Ok(None);
    }
    if let Some(ms) = go_number(tokens, "movetime")? {
        return Ok(Some(0.0f64.max(ms / MS_PER_S - TIME_MARGIN)));
    }
    let (mine, inc) = mover_keys(turn);
    let Some(left) = go_number(tokens, mine)? else {
        return Ok(None);
    };
    let left = left / MS_PER_S;
    if left < ZEITNOT_SECONDS {
        return Ok(Some(0.0));
    }
    // `num(...) or default`: 0 is false in Python, NaN is true.
    let mtg = go_number(tokens, "movestogo")?
        .filter(|v| *v != 0.0)
        .unwrap_or(MOVES_TO_GO);
    let inc_s = go_number(tokens, inc)?.filter(|v| *v != 0.0).unwrap_or(0.0) / MS_PER_S;
    let share = py_min(left / mtg + INCREMENT_SHARE * inc_s, CLOCK_SHARE * left);
    Ok(Some(0.0f64.max(share - TIME_MARGIN)))
}

/// `toby_uci.go_clock`: (mover's, opponent's) seconds from `wtime` and
/// `btime`, None unless both are numbers.
pub fn go_clock(tokens: &[&str], turn: Color) -> Option<(f64, f64)> {
    let w = go_number(tokens, "wtime").ok()?? / MS_PER_S;
    let b = go_number(tokens, "btime").ok()?? / MS_PER_S;
    Some(match turn {
        Color::White => (w, b),
        Color::Black => (b, w),
    })
}

/// The mover's increment in seconds (`T2_GO_INC` of the reference's main loop).
pub fn go_inc(tokens: &[&str], turn: Color) -> Option<f64> {
    Some(go_number(tokens, mover_keys(turn).1).ok()?? / MS_PER_S)
}

impl Go {
    /// What the reference's main loop reads from `go` for the side `turn`.
    pub fn parse(tokens: &[&str], turn: Color) -> Result<Go, GoError> {
        Ok(Go {
            budget: time_budget(tokens, turn)?,
            infinite: tokens.contains(&"infinite"),
            clock: go_clock(tokens, turn),
            increment: go_inc(tokens, turn),
        })
    }
}

/// `toby_uci.search`'s timer: sets `stop` when the budget runs out, for a
/// budget of at least `TIMER_MIN_SECONDS`. Dropping it cancels it and waits
/// for its thread: once dropped, it never writes `stop` (the facade reuses
/// the flag for the next search).
pub struct Timer {
    cancel: Option<mpsc::Sender<()>>,
    thread: Option<JoinHandle<()>>,
}

impl Drop for Timer {
    fn drop(&mut self) {
        // The thread's wait ends at once without its sender.
        drop(self.cancel.take());
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// Starts the timer of a budget (None: no timer).
pub fn start_timer(budget: Option<f64>, stop: Arc<AtomicBool>) -> Option<Timer> {
    let seconds = budget.filter(|b| *b >= TIMER_MIN_SECONDS)?;
    let wait = Duration::try_from_secs_f64(seconds).unwrap_or(Duration::MAX);
    let (tx, rx) = mpsc::channel::<()>();
    let thread = thread::Builder::new()
        .name("toby2-timer".to_string())
        .spawn(move || {
            if rx.recv_timeout(wait) == Err(RecvTimeoutError::Timeout) {
                stop.store(true, Ordering::SeqCst);
            }
        })
        .ok()?;
    Some(Timer {
        cancel: Some(tx),
        thread: Some(thread),
    })
}

// ---------------------------------------------------------------------------
// Pure steps
// ---------------------------------------------------------------------------

/// B's inputs besides the board for a position: ratings (`side_ratings`),
/// options and clocks (`t2_side`). The children's are `context(..).child()`.
pub fn context(game: &Game, settings: &Settings, go: &Go) -> Context {
    let turn = game.position().turn();
    let (elo, opp) = rating::side_ratings(
        settings.white_rating,
        settings.black_rating,
        settings.source,
        turn,
    );
    let (clock, clock_opp) = match go.clock {
        Some((a, b)) => (Some(a), Some(b)),
        None => (None, None),
    };
    let increment = settings.increment.or(if go.clock.is_some() {
        go.increment
    } else {
        None
    });
    Context {
        elo,
        elo_opp: opp.unwrap_or(elo),
        base: settings.base,
        increment,
        clock,
        clock_opp,
        cadence: settings.cadence,
        venue: rating::venue(settings.source, settings.cadence),
    }
}

/// Whether a search computes the per-move W/D/L (`t2_eval_wants`): Move
/// Evaluations = Toby 2 in analysis, or Position Evaluation = Toby 2.
pub fn wants_children(settings: &Settings, go: &Go) -> bool {
    (settings.move_evals && go.budget.is_none()) || settings.position_eval == PositionEval::Toby2
}

/// The reference's cadence name (`TIME_CONTROL_CADENCE`).
pub fn cadence_name(cadence: Cadence) -> &'static str {
    match cadence {
        Cadence::Bullet => "bullet",
        Cadence::Blitz => "blitz",
        Cadence::Rapid => "rapid",
        Cadence::Classical => "classical",
    }
}

/// The path keys of `Toby2Search.run` after the network's label: how the
/// candidates and the values were taken.
fn path_head(label: &[(String, String)], valued: bool) -> Vec<(String, String)> {
    let mut p = label.to_vec();
    let (c, v) = if valued {
        ("Network", "Stockfish V2")
    } else {
        ("-", "masked")
    };
    p.push(("candidates".to_string(), c.to_string()));
    p.push(("values".to_string(), v.to_string()));
    p
}

/// The `info string toby path` object of a search (`_search_t2_answer`):
/// `label` (network, runtime), the candidates and values, `beta` of the
/// blunder penalty when the search had values, the product, the cadence,
/// `clocked`: `go` gave both clocks.
pub fn search_path(
    label: &[(String, String)],
    valued: bool,
    beta: Option<f64>,
    cadence: Cadence,
    clocked: bool,
) -> Vec<(String, String)> {
    let mut p = path_head(label, valued);
    if valued {
        p.push(("candidate_pass".to_string(), "masked".to_string()));
    }
    if let Some(beta) = beta {
        let text = if beta > 0.0 {
            format!("beta {beta:.4}")
        } else {
            "off for this cadence / rating".to_string()
        };
        p.push(("blunder_penalty".to_string(), text));
    }
    let clock = if clocked {
        "game clocks"
    } else {
        "cadence only"
    };
    for (k, v) in [
        ("product", math::PRODUCT),
        ("config_sha256", math::CONFIG_SHA256),
        ("cadence", cadence_name(cadence)),
        ("clock", clock),
        ("head", "-"),
    ] {
        p.push((k.to_string(), v.to_string()));
    }
    p
}

/// `model.value_features` (option C) in f32, as torch computes it: the expected
/// score of a value at strength `elo`, 0-1.
fn es_unit(elo: f32, cp: f32) -> f32 {
    let k = elo * (math::ES_SLOPE as f32) + (math::ES_INTERCEPT as f32);
    let c = if cp.abs() < MATE_THRESHOLD {
        cp.clamp(-CP_CAP, CP_CAP)
    } else {
        cp
    };
    let ex = f64::from(k * c).exp() as f32;
    // torch writes `2 / t` as `t.reciprocal() * 2`.
    0.5 + 0.5 * ((1.0 / (1.0 + ex)) * 2.0 - 1.0)
}

/// The heads' value inputs of `n` legal moves (`Toby2Net.features` with
/// option C): per move `[ES(move), ES(best), valued, 0, 0, 0, 0]` then the 24
/// rating features (`ratings`: the first 24 context inputs), and the summary
/// `[ES(best), ES(best) - ES(2nd), valued share, 0, 0, 1]`. `values`: the
/// centipawns of the legal moves in their order, None: every input masked.
pub fn value_features(
    n: usize,
    values: Option<&[i32]>,
    elo: f64,
    ratings: &[f32],
) -> (Vec<f32>, [f32; N_SUMMARY]) {
    let mut fr = vec![0.0f32; n * N_FR];
    for row in fr.chunks_mut(N_FR) {
        row[N_FEATURES..].copy_from_slice(&ratings[..N_RATING]);
    }
    let Some(values) = values else {
        return (fr, MASKED_SUMMARY);
    };
    let e = elo as f32;
    let es: Vec<f32> = values.iter().map(|&v| es_unit(e, v as f32)).collect();
    let mut top = es.clone();
    top.sort_by(|a, b| b.total_cmp(a));
    let best = top.first().copied().unwrap_or(-1.0).max(0.0);
    let gap = match top.get(1) {
        Some(&second) if second >= 0.0 => top[0] - second,
        _ => 0.0,
    };
    for (row, &s) in fr.chunks_mut(N_FR).zip(&es) {
        row[0] = s;
        row[1] = best;
        row[2] = 1.0;
    }
    (fr, [best, gap, 1.0, 0.0, 0.0, 1.0])
}

/// Indices in numpy's `argsort(-lp, kind="stable")` order (Python's
/// `sorted(key=-p)` alike): larger first, ties in order, NaN last, -0 equal to 0.
fn descending(lp: &[f64]) -> Vec<usize> {
    let key = |v: f64| {
        if v.is_nan() {
            f64::NEG_INFINITY
        } else {
            v + 0.0
        }
    };
    let mut order: Vec<usize> = (0..lp.len()).collect();
    order.sort_by(|&a, &b| key(lp[b]).total_cmp(&key(lp[a])));
    order
}

/// `toby2.top_moves`: the `k` most probable moves, legal order on a tie.
pub fn top_moves(legal: &[String], logp: &[f32], k: usize) -> Vec<String> {
    let lp: Vec<f64> = logp.iter().map(|&v| f64::from(v)).collect();
    descending(&lp)
        .into_iter()
        .take(k)
        .map(|i| legal[i].clone())
        .collect()
}

/// `toby2.v2_candidates`: `top` + Stockfish's top 2 of `base` (cp descending,
/// Stockfish's order on a tie), no duplicate, only moves of `base`.
pub fn v2_candidates(top: &[String], base: &Values) -> Vec<String> {
    let mut sf: Vec<&(String, i32)> = base.iter().collect();
    sf.sort_by_key(|(_, cp)| std::cmp::Reverse(*cp));
    let mut out: Vec<String> = Vec::new();
    for u in top
        .iter()
        .chain(sf.iter().take(STOCKFISH_CANDIDATES).map(|(u, _)| u))
    {
        if !out.contains(u) {
            out.push(u.clone());
        }
    }
    out.retain(|u| base.iter().any(|(b, _)| b == u));
    out
}

/// `toby2.child_set`: the most probable moves until `CHILD_MASS` of the
/// probability is covered, at least `CHILD_MIN`, then each legal move of
/// `extra` not in yet.
pub fn child_set(legal: &[String], logp: &[f32], extra: &[&str]) -> Vec<String> {
    child_set_to(legal, logp, extra, CHILD_MASS)
}

fn child_set_to(legal: &[String], logp: &[f32], extra: &[&str], mass: f64) -> Vec<String> {
    let lp: Vec<f64> = logp.iter().map(|&v| f64::from(v)).collect();
    let mut res: Vec<String> = Vec::new();
    let mut tot = 0.0;
    for i in descending(&lp) {
        if tot >= mass && res.len() >= CHILD_MIN {
            break;
        }
        res.push(legal[i].clone());
        tot += lp[i].exp();
    }
    for &u in extra {
        if legal.iter().any(|l| l == u) && !res.iter().any(|r| r == u) {
            res.push(u.to_string());
        }
    }
    res
}

/// The moves `T2Children.finish` evaluates: `child_set` of the final
/// distribution, plus its most probable move and Stockfish's best move.
pub fn final_child_moves(legal: &[String], logp: &[f32], values: &Values) -> Vec<String> {
    let top = most_probable(legal, logp);
    let extra: Vec<&str> = top.into_iter().chain(best_valued(values)).collect();
    child_set(legal, logp, &extra)
}

/// `pick_move`: the most probable move of `legal`, the first in legal order
/// on a tie; None without a legal move.
fn most_probable<'a>(legal: &'a [String], logp: &[f32]) -> Option<&'a str> {
    first_max(
        legal
            .iter()
            .map(String::as_str)
            .zip(logp.iter().map(|&v| f64::from(v).exp())),
    )
}

/// The first key with the largest value (Python's `max(d, key=d.get)`).
fn first_max<'a, T: PartialOrd>(items: impl IntoIterator<Item = (&'a str, T)>) -> Option<&'a str> {
    let mut best: Option<(&str, T)> = None;
    for (u, v) in items {
        if best.as_ref().is_none_or(|(_, b)| v > *b) {
            best = Some((u, v));
        }
    }
    best.map(|(u, _)| u)
}

/// Stockfish's best move of `values` (first maximum, Stockfish's order).
pub fn best_valued(values: &Values) -> Option<&str> {
    first_max(values.iter().map(|(u, cp)| (u.as_str(), *cp)))
}

fn value_of(values: &Values, u: &str) -> Option<i32> {
    values.iter().find(|(v, _)| v == u).map(|(_, cp)| *cp)
}

/// The values of `legal` in its order.
fn aligned(values: &Values, legal: &[String]) -> Result<Vec<i32>, SearchError> {
    let missing: Vec<String> = legal
        .iter()
        .filter(|u| value_of(values, u).is_none())
        .cloned()
        .collect();
    if !missing.is_empty() {
        return Err(SearchError::MissingValues(missing));
    }
    Ok(legal.iter().filter_map(|u| value_of(values, u)).collect())
}

/// (W, D, L) of the mover when move `m` ends the game (`T2Children`: the
/// child without its history): mate (1, 0, 0), any other end (0, 1, 0).
pub fn terminal_wdl(position: &Position, m: Move) -> Option<[f64; 3]> {
    let mut child = position.clone();
    child.push(m);
    if child.is_checkmate() {
        Some([1.0, 0.0, 0.0])
    } else if Game::new(child).is_game_over() {
        Some([0.0, 1.0, 0.0])
    } else {
        None
    }
}

/// The end of `T2Children.finish` once every W/D/L is known: Y60 on each move
/// with a value (`rule`: the cadence's, None outside classical), (W - L, D)
/// per move, the position's W/D/L = sum p x W/D/L / covered. `raw`: (W, D, L)
/// of `moves`; `dist`: the legal moves and their probabilities.
pub fn summarize_children(
    moves: &[String],
    raw: &[[f64; 3]],
    dist: &[(String, f64)],
    values: &Values,
    elo: f64,
    elo_opp: f64,
    rule: Option<&Y60Rule>,
) -> Children {
    let mut evals = Vec::with_capacity(moves.len());
    let mut y60 = rule.map(|_| Vec::with_capacity(moves.len()));
    let (mut tot, mut acc) = (0.0, [0.0f64; 3]);
    for (u, &wdl) in moves.iter().zip(raw) {
        let mut wdl = wdl;
        if let (Some(rule), Some(out)) = (rule, y60.as_mut()) {
            if let Some(v) = value_of(values, u) {
                wdl = math::y60_correct(wdl, f64::from(v), elo_opp, elo, rule, 1.0);
            }
            out.push(wdl);
        }
        evals.push((wdl[0] - wdl[2], wdl[1]));
        let p = dist.iter().find(|(l, _)| l == u).map_or(0.0, |(_, p)| *p);
        tot += p;
        for (a, w) in acc.iter_mut().zip(wdl) {
            *a += p * w;
        }
    }
    let wdl = if tot > 0.0 {
        acc.map(|a| a / tot)
    } else {
        [0.0, 1.0, 0.0]
    };
    Children {
        moves: moves.to_vec(),
        raw: raw.to_vec(),
        y60,
        evals,
        covered: tot,
        wdl,
        prefetched: 0,
        computed_after: 0,
        prefetch_error: None,
        prefetch_threads: 0,
        after_threads: 0,
        replies: Vec::new(),
    }
}

/// Log-softmax over the legal moves (the host's part of `Toby2Net.heads`), in
/// f64 then f32.
pub fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let m = logits
        .iter()
        .map(|&x| f64::from(x))
        .fold(f64::NEG_INFINITY, f64::max);
    let s: f64 = logits.iter().map(|&x| (f64::from(x) - m).exp()).sum();
    let ls = s.ln();
    logits
        .iter()
        .map(|&x| (f64::from(x) - m - ls) as f32)
        .collect()
}

/// Softmax of a W/D/L head's logits (loss, draw, win), in f64 then f32.
pub fn softmax3(x: [f32; 3]) -> [f32; 3] {
    let m = x
        .iter()
        .map(|&v| f64::from(v))
        .fold(f64::NEG_INFINITY, f64::max);
    let e = x.map(|v| (f64::from(v) - m).exp());
    let s = e[0] + e[1] + e[2];
    e.map(|v| (v / s) as f32)
}

// ---------------------------------------------------------------------------
// Deepening
// ---------------------------------------------------------------------------

/// A child's inputs to Y60 kept for Deepening (`Y60_RAW`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Y60Raw {
    /// The mover's (W, D, L) before Y60.
    pub wdl: [f64; 3],
    /// The move's root value, None without one.
    pub value: Option<f64>,
    /// The child's mover (the root's opponent) and the root's mover.
    pub e_child: f64,
    pub e_opp: f64,
}

/// What `deepen` computed (its dump line and its block).
#[derive(Clone, Debug, PartialEq)]
pub struct Deepened {
    pub fen: String,
    /// The moves with a view, by probability (legal order on a tie).
    pub listed: Vec<String>,
    /// Their probabilities and (W - L, D) views.
    pub p: Vec<f64>,
    pub views: Vec<(f64, f64)>,
    /// The deepened moves: the 3 most probable listed, plus the best view.
    pub chosen: Vec<String>,
    /// Per deepened move with a line: the move's view (W, D, L) blended, the
    /// next position's line (W - L, D for its mover), the result (W - L, D).
    pub inputs: Vec<(String, [f64; 3])>,
    pub nested: Vec<(String, (f64, f64))>,
    pub upd: Vec<(String, (f64, f64))>,
    /// (W, D, L) of the position: sum p x W/D/L over the listed moves / sum p.
    pub position: [f64; 3],
    pub w: f64,
    /// Human Lines: per deepened move with a line, the move then the next
    /// position's answer.
    pub lines: Vec<(String, Vec<String>)>,
}

impl Deepened {
    /// (W - L, D) of the position (the block's root line).
    pub fn eval(&self) -> (f64, f64) {
        (self.position[0] - self.position[2], self.position[1])
    }
}

/// Deepening's search of the position after a move: its own line (W - L, D
/// for its mover), None without one, `Break` when stopped.
pub type NextLine<'a> = dyn FnMut(&str) -> ControlFlow<(), Option<(f64, f64)>> + 'a;

/// `toby_uci.deepen` around its searches. `dist`: probabilities of the legal
/// moves in legal order; `views`: the (W - L, D) shown per move (`EV_LAST`);
/// `raw`: Y60 inputs per move, read with `rule` (None: no Y60); `evaluate(u)`:
/// the next position's own line after `u` for its mover, None when the move
/// ends the game or the search gives no line, `Break` when stopped (then no
/// result). None also when no move has a view.
pub fn deepen_blend(
    fen: &str,
    dist: &[(String, f64)],
    views: &[(String, (f64, f64))],
    raw: &[(String, Y60Raw)],
    rule: Option<&Y60Rule>,
    evaluate: &mut NextLine<'_>,
) -> Option<Deepened> {
    let view = |u: &str| views.iter().find(|(v, _)| v == u).map(|(_, e)| *e);
    let probs: Vec<f64> = dist.iter().map(|(_, p)| *p).collect();
    let listed: Vec<(&str, f64, (f64, f64))> = descending(&probs)
        .into_iter()
        .filter_map(|i| {
            let (u, p) = &dist[i];
            view(u).map(|e| (u.as_str(), *p, e))
        })
        .collect();
    let best = first_max(listed.iter().map(|(u, _, e)| (*u, e.0)))?;
    let mut chosen: Vec<String> = listed
        .iter()
        .take(DEEPEN_MOVES)
        .map(|(u, _, _)| u.to_string())
        .collect();
    if !chosen.iter().any(|u| *u == best) {
        chosen.push(best.to_string());
    }
    let (mut inputs, mut nested, mut upd) = (Vec::new(), Vec::new(), Vec::new());
    for u in &chosen {
        let r = match evaluate(u) {
            ControlFlow::Break(()) => return None,
            ControlFlow::Continue(None) => continue,
            ControlFlow::Continue(Some(r)) => r,
        };
        let (wl, d) = view(u)?;
        let mut m = to_wdl(wl, d);
        let y = raw.iter().find(|(v, _)| v == u).map(|(_, y)| y);
        if let (Some(rule), Some(y)) = (rule, y) {
            if let Some(v) = y.value {
                m = math::y60_correct(y.wdl, v, y.e_child, y.e_opp, rule, rule.deepened_scale);
            }
        }
        // The next position's line is for its mover: flipped.
        let [lc, dc, wc] = to_wdl(r.0, r.1);
        let w_ = (1.0 - DEEPEN_W) * m[0] + DEEPEN_W * wc;
        let d_ = (1.0 - DEEPEN_W) * m[1] + DEEPEN_W * dc;
        let l_ = (1.0 - DEEPEN_W) * m[2] + DEEPEN_W * lc;
        inputs.push((u.clone(), m));
        nested.push((u.clone(), r));
        upd.push((u.clone(), (w_ - l_, d_)));
    }
    let shown = |u: &str| {
        upd.iter()
            .find(|(v, _)| v == u)
            .map(|(_, e)| *e)
            .or_else(|| view(u))
            .unwrap_or((0.0, 1.0))
    };
    let tot: f64 = listed.iter().map(|(_, p, _)| p).sum();
    let mut position = [0.0f64; 3];
    for (k, out) in position.iter_mut().enumerate() {
        let s: f64 = listed
            .iter()
            .map(|(u, p, _)| {
                let (wl, d) = shown(u);
                p * to_wdl(wl, d)[k]
            })
            .sum();
        *out = s / tot;
    }
    Some(Deepened {
        fen: fen.to_string(),
        listed: listed.iter().map(|(u, _, _)| u.to_string()).collect(),
        p: listed.iter().map(|(_, p, _)| *p).collect(),
        views: listed.iter().map(|(_, _, e)| *e).collect(),
        chosen,
        inputs,
        nested,
        upd,
        position,
        w: DEEPEN_W,
        lines: Vec::new(),
    })
}

// ---------------------------------------------------------------------------
// Engines and the search
// ---------------------------------------------------------------------------

/// Cores this process may use (affinity and container quota).
pub fn usable_cores() -> usize {
    thread::available_parallelism().map_or(1, |n| n.get())
}

/// B's threads in the reference (`t2_threads`): option Network Threads, else
/// 2 with at least 4 cores, else 1. The third engine's rule counts them.
pub fn network_threads(option: usize) -> usize {
    if option > 0 {
        option
    } else if usable_cores() >= 4 {
        2
    } else {
        1
    }
}

/// B's threads on the processor: option Network Threads, else the child
/// batches' count (`child_threads` from the reference's), the cores the
/// engines leave.
pub fn cpu_threads(option: usize) -> usize {
    if option > 0 {
        return option;
    }
    child_threads(network_threads(0), usable_cores(), child_threads_from_env())
}

/// `t2_child_threads`: the child batches' threads on the processor: `forced`
/// (`TOBY2_CHILD_THREADS`), else the usable cores but the two engines' of
/// pass 2, at most `CHILD_THREADS_MAX`; never fewer than B's `net_threads`.
pub fn child_threads(net_threads: usize, cores: usize, forced: Option<usize>) -> usize {
    forced
        .filter(|&k| k > 0)
        .unwrap_or_else(|| {
            cores
                .saturating_sub(CHILD_THREADS_SPARE)
                .min(CHILD_THREADS_MAX)
        })
        .max(net_threads)
}

/// `TOBY2_CHILD_THREADS`, when it is a number.
fn child_threads_from_env() -> Option<usize> {
    std::env::var(CHILD_THREADS_ENV)
        .ok()
        .and_then(|v| v.trim().parse().ok())
}

/// The search's single-thread Stockfish engines, sharing one cache: the main
/// one, a second with at least 2 cores (speculative pass 2 on B's top 3), a
/// third with `SPEC3_FREE_CORES` free cores (`t2_spec3_wanted`).
pub struct Engines {
    pub main: Arc<Stockfish>,
    pub spec: Option<Arc<Stockfish>>,
    pub spec3: Option<Arc<Stockfish>>,
    /// Fast Search (the port's own option): None, the reference's two passes.
    pub fast: Option<FastEngines>,
}

/// The engines of Fast Search. The reference runs its two passes one after the
/// other on one core; here pass 1 is shared by several engines, each valuing
/// its share of the moves, and pass 2 runs on several threads. The values
/// differ from the reference's, not their quality (docs/PERFORMANCE.md).
#[derive(Clone)]
pub struct FastEngines {
    /// The engines that share pass 1, one thread each.
    pub pool: Vec<Arc<Stockfish>>,
    /// The engine of pass 2.
    pub wide: Arc<Stockfish>,
}

impl FastEngines {
    /// None: too few cores, or an engine did not start (the reference's passes
    /// are used).
    fn launch(path: &Path, cache: &Option<Arc<SfCache>>) -> Option<FastEngines> {
        // Half the cores at most: the rest drives the network and the interface.
        let cores = (usable_cores() / 2).min(FAST_CORES);
        if cores < 2 {
            return None;
        }
        let start = |threads: usize| {
            let options = LaunchOptions {
                threads: u32::try_from(threads).unwrap_or(1),
                cache: cache.clone(),
                hash_mb: Some(FAST_HASH_MB),
            };
            Stockfish::launch(path, &options).ok().map(Arc::new)
        };
        Some(FastEngines {
            pool: (0..cores).map(|_| start(1)).collect::<Option<_>>()?,
            wide: start(cores)?,
        })
    }
}

impl Engines {
    /// Starts the engines at `path`; `net_threads`: B's threads.
    pub fn launch(path: &Path, net_threads: usize) -> Result<Engines, StockfishError> {
        Engines::launch_with(path, net_threads, false)
    }

    /// `launch`, with the engines of Fast Search when `fast`.
    pub fn launch_with(
        path: &Path,
        net_threads: usize,
        fast: bool,
    ) -> Result<Engines, StockfishError> {
        let options = LaunchOptions {
            threads: 1,
            cache: Some(Arc::new(SfCache::from_env())),
            hash_mb: None,
        };
        let start = || Stockfish::launch(path, &options).ok().map(Arc::new);
        let cores = usable_cores();
        let main = Arc::new(Stockfish::launch(path, &options)?);
        let fast = fast
            .then(|| FastEngines::launch(path, &options.cache))
            .flatten();
        // Fast Search does not speculate: no second nor third engine.
        let alone = fast.is_some();
        let spec = if cores >= 2 && !alone { start() } else { None };
        let spec3 = if cores.saturating_sub(net_threads + 2) >= SPEC3_FREE_CORES && !alone {
            start()
        } else {
            None
        };
        Ok(Engines {
            main,
            spec,
            spec3,
            fast,
        })
    }
}

/// The position as the engines get it, owned (threads outlive no search).
#[derive(Clone)]
struct SfJob {
    fen: String,
    history: Vec<String>,
    stop: Arc<AtomicBool>,
}

impl SfJob {
    fn new(game: &Game, stop: &Arc<AtomicBool>) -> SfJob {
        SfJob {
            fen: game.position().fen(),
            history: game.moves().iter().map(|m| m.uci()).collect(),
            stop: Arc::clone(stop),
        }
    }

    fn position(&self) -> stockfish::Position<'_> {
        stockfish::Position {
            fen: &self.fen,
            history: &self.history,
        }
    }

    /// Pass 2 on a thread of its own (a speculation: errors give None),
    /// stopped by `cancel`.
    fn spawn_pass2(
        &self,
        engine: &Arc<Stockfish>,
        moves: Vec<String>,
        cancel: Arc<AtomicBool>,
    ) -> Option<Speculation> {
        let (job, engine, flag) = (self.clone(), Arc::clone(engine), Arc::clone(&cancel));
        let (tx, result) = mpsc::channel();
        thread::Builder::new()
            .name("toby2-pass2".to_string())
            .spawn(move || {
                let v = engine
                    .pass2(&job.position(), &moves, PASS2_NODES, &flag)
                    .ok()
                    .flatten();
                // Nobody listens to an abandoned speculation.
                let _ = tx.send(v);
            })
            .ok()?;
        Some(Speculation { cancel, result })
    }
}

/// Fast Search's pass 1: each engine of `pool` values its share of the legal
/// moves with its share of `FAST_PASS1_NODES`. Best value first, as a pass.
/// None: stopped, or a move without a value.
fn shared_pass1(
    pool: &[Arc<Stockfish>],
    job: &SfJob,
    legal: &[String],
    stop: &AtomicBool,
) -> Result<Option<Values>, StockfishError> {
    let k = pool.len();
    let parts: Vec<Vec<String>> = (0..k)
        .map(|i| legal.iter().skip(i).step_by(k).cloned().collect())
        .collect();
    let got: Vec<Result<Option<Values>, StockfishError>> = thread::scope(|s| {
        let runs: Vec<_> = pool
            .iter()
            .zip(&parts)
            .filter(|(_, p)| !p.is_empty())
            .map(|(e, p)| {
                let nodes = FAST_PASS1_NODES * p.len() as u64 / legal.len().max(1) as u64;
                thread::Builder::new()
                    .name("toby2-pass1".to_string())
                    .spawn_scoped(s, move || e.pass2(&job.position(), p, nodes, stop))
            })
            .collect();
        runs.into_iter()
            .map(|h| match h {
                Ok(h) => h.join().unwrap_or(Err(StockfishError::Poisoned)),
                Err(e) => Err(StockfishError::Io(e)),
            })
            .collect()
    });
    let mut all = Values::new();
    for g in got {
        match g? {
            Some(v) => all.extend(v),
            None => return Ok(None),
        }
    }
    all.sort_by_key(|(_, cp)| std::cmp::Reverse(*cp));
    Ok((all.len() == legal.len()).then_some(all))
}

/// How often a wait for a speculation reads `stop`.
const STOP_POLL: Duration = Duration::from_millis(5);

/// A speculative pass 2 on another engine. Its search reads only `cancel`
/// (the search's `stop` is not its own): whoever waits for it relays `stop`.
struct Speculation {
    cancel: Arc<AtomicBool>,
    result: Receiver<Option<Values>>,
}

impl Speculation {
    /// Its values; `stop` cancels it during the wait (then None).
    fn wait(self, stop: &AtomicBool) -> Option<Values> {
        loop {
            if stop.load(Ordering::SeqCst) {
                self.cancel.store(true, Ordering::SeqCst);
            }
            match self.result.recv_timeout(STOP_POLL) {
                Ok(v) => return v,
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => return None,
            }
        }
    }

    /// Stops it and waits until its engine is free.
    fn stop(self) {
        self.cancel.store(true, Ordering::SeqCst);
        let _ = self.result.recv();
    }
}

/// The third engine's speculation (`maybe_spec3`).
#[derive(Default)]
struct Spec3 {
    guess: Option<Vec<String>>,
    last: Option<Values>,
    target: Option<Vec<String>>,
    run: Option<Speculation>,
    starts: u32,
}

type Spec3Shared = (Arc<Stockfish>, Arc<Mutex<Spec3>>);

/// As soon as B's top 3 and a completed pass-1 iteration are both known, the
/// list they give is searched on the third engine when it differs from the
/// top 3 alone; a newer iteration that changes the list restarts it.
fn spec3_update(
    shared: &Spec3Shared,
    job: &SfJob,
    guess: Option<&[String]>,
    last: Option<&Values>,
) {
    let Ok(mut st) = shared.1.lock() else {
        return;
    };
    if let Some(g) = guess {
        st.guess = Some(g.to_vec());
    }
    if let Some(v) = last {
        st.last = Some(v.clone());
    }
    let list = {
        let (Some(g), Some(last)) = (&st.guess, &st.last) else {
            return;
        };
        let list = v2_candidates(g, last);
        if list.len() < MIN_PASS2 || list == *g {
            return;
        }
        list
    };
    if st.target.as_ref() == Some(&list) {
        return;
    }
    if let Some(run) = st.run.take() {
        run.stop();
    }
    let cancel = Arc::new(AtomicBool::new(false));
    if let Some(run) = job.spawn_pass2(&shared.0, list.clone(), cancel) {
        st.run = Some(run);
        st.target = Some(list);
        st.starts += 1;
    }
}

/// The third engine's values when its list is `cands`; `stop` cancels it.
fn spec3_take(shared: &Spec3Shared, cands: &[String], stop: &AtomicBool) -> Option<Values> {
    let mut st = shared.1.lock().ok()?;
    if st.target.as_deref() != Some(cands) {
        return None;
    }
    st.run.take()?.wait(stop)
}

/// Stops an obsolete speculation, so the third engine is free.
fn spec3_stop(shared: &Spec3Shared) {
    if let Ok(mut st) = shared.1.lock() {
        if let Some(run) = st.run.take() {
            run.stop();
        }
    }
}

/// Stops the third engine's speculation however the search ends.
struct Spec3Guard(Option<Spec3Shared>);

impl Drop for Spec3Guard {
    fn drop(&mut self) {
        if let Some(s) = &self.0 {
            spec3_stop(s);
        }
    }
}

/// Raises a cancel flag however the search ends: the second engine's
/// speculation stops as soon as the search no longer needs it.
struct CancelOnDrop(Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

fn secs(t: Instant) -> f64 {
    t.elapsed().as_secs_f64()
}

/// A position's network inputs (`Toby2Net.encode`).
struct Enc {
    uci: Vec<String>,
    planes: Vec<f32>,
    entries: Vec<MoveEntry>,
}

fn encode(net: &Net, game: &Game) -> Result<Enc, SearchError> {
    let position = game.position();
    let legal = position.legal_moves();
    let e = encoding::encode(game, net.meta().lc0_input_format);
    let entries = vocab::move_entries(&legal, position.turn(), e.transform, &e.planes)
        .ok_or(SearchError::Vocabulary)?;
    Ok(Enc {
        uci: legal.iter().map(|m| m.uci()).collect(),
        planes: e.planes,
        entries,
    })
}

/// `Toby2Net.heads` on position `index` of `tokens`: log-probabilities over
/// the legal moves of `entries` and W/D/L.
fn heads(
    net: &Net,
    tokens: &Tokens,
    index: usize,
    entries: &[MoveEntry],
    fr: &[f32],
    summ: &[f32; N_SUMMARY],
) -> Result<(Vec<f32>, [f32; 3]), SearchError> {
    let idx: Vec<i64> = entries.iter().map(|e| e.idx).collect();
    let sqf: Vec<i64> = entries.iter().map(|e| e.sqf).collect();
    let sqt: Vec<i64> = entries.iter().map(|e| e.sqt).collect();
    // `policy` checks that it gives one logit per entry, one per legal move.
    let out = net.policy(tokens, index, &idx, &sqf, &sqt, fr, summ)?;
    Ok((log_softmax(&out.logits), softmax3(out.wdl)))
}

/// What the body thread hands over; the encoding and the tokens are shared
/// with the children's thread.
struct Body {
    enc: Arc<Enc>,
    tokens: Arc<Tokens>,
    masked_logp: Vec<f32>,
    guess: Vec<String>,
    spec: Option<Speculation>,
    /// Fast Search: the children of the masked distribution, started at once.
    early: Option<(PrefetchRun, Vec<String>)>,
    timings: Vec<(&'static str, f64)>,
}

/// The second engine and the flag that cancels its speculation.
type SpecShared = (Arc<Stockfish>, Arc<AtomicBool>);

/// The body thread: encoding, B's body, the masked heads, B's top 3, the
/// speculative pass 2 on the second engine and the third one's update.
#[allow(clippy::too_many_arguments)]
fn body_pass(
    net: &Net,
    last: &LastBody,
    game: &Game,
    ctx: &Context,
    job: &SfJob,
    spec: Option<&SpecShared>,
    spec3: Option<&Spec3Shared>,
    t0: Instant,
) -> Result<Body, SearchError> {
    let te = Instant::now();
    let enc = encode(net, game)?;
    let t_encode = secs(te);
    let tb = Instant::now();
    let extra = ctx.inputs();
    let tokens = root_body(net, last, &enc.planes, &extra)?;
    let t_body = secs(tb);
    let (fr, summ) = value_features(enc.uci.len(), None, ctx.elo, &extra[..N_RATING]);
    let (masked_logp, _) = heads(net, &tokens, 0, &enc.entries, &fr, &summ)?;
    let guess = top_moves(&enc.uci, &masked_logp, NETWORK_CANDIDATES);
    let spec = spec
        .filter(|_| guess.len() >= MIN_PASS2)
        .and_then(|(e, cancel)| job.spawn_pass2(e, guess.clone(), Arc::clone(cancel)));
    if let Some(s3) = spec3 {
        spec3_update(s3, job, Some(&guess), None);
    }
    let timings = vec![
        ("encode", t_encode),
        ("body", t_body),
        ("candidates_known", secs(t0)),
    ];
    Ok(Body {
        enc: Arc::new(enc),
        tokens,
        masked_logp,
        guess,
        spec,
        early: None,
        timings,
    })
}

/// Result of pass 2.
enum Pass2 {
    /// Fewer than two candidates: no pass 2.
    Skipped,
    Done(Values),
    Stopped,
}

/// Pass 2 of `Toby2Search.run`: the second engine's result when the
/// candidates are B's top 3, else the third engine's when its list is the
/// same, else a search on the main engine.
fn extension(
    main: &Stockfish,
    wide: Option<&Stockfish>,
    job: &SfJob,
    spec: Option<Speculation>,
    spec3: Option<&Spec3Shared>,
    guess: &[String],
    cands: &[String],
) -> (Result<Pass2, StockfishError>, Vec<(&'static str, f64)>) {
    let mut tm = Vec::new();
    if cands.len() < MIN_PASS2 {
        return (Ok(Pass2::Skipped), tm);
    }
    let mut ext = spec
        .filter(|_| cands == guess)
        .and_then(|s| s.wait(&job.stop));
    tm.push(("spec_used", if ext.is_some() { 1.0 } else { 0.0 }));
    if ext.is_none() {
        if let Some(s3) = spec3 {
            ext = spec3_take(s3, cands, &job.stop);
            tm.push(("spec3_used", if ext.is_some() { 1.0 } else { 0.0 }));
        }
    }
    if let Some(wide) = wide {
        // Fast Search; an engine that fails leaves the reference's pass.
        ext = wide
            .pass2(&job.position(), cands, FAST_PASS2_NODES, &job.stop)
            .ok()
            .flatten();
        if ext.is_none() && job.stop.load(Ordering::SeqCst) {
            return (Ok(Pass2::Stopped), tm);
        }
    }
    if ext.is_none() {
        match main.pass2(&job.position(), cands, PASS2_NODES, &job.stop) {
            Ok(v) => ext = v,
            Err(e) => return (Err(e), tm),
        }
    }
    (Ok(ext.map_or(Pass2::Stopped, Pass2::Done)), tm)
}

/// The children's W/D/L computed during pass 2, and how long they took.
struct Prefetch {
    got: Vec<(String, [f64; 3])>,
    /// Human Lines: B's reply after each move of `got`.
    replies: Vec<(String, String)>,
    error: Option<String>,
    seconds: f64,
    /// Threads tract saw in its batches (0: none ran).
    threads: usize,
}

impl Prefetch {
    /// The prefetch's result, once its thread is done (none: every move is
    /// computed after the search).
    fn wait(run: Option<PrefetchRun>) -> Prefetch {
        match run.as_ref().map(|p| p.result.recv()) {
            None => Prefetch::none(None),
            Some(Ok(p)) => p,
            // The thread ended without its answer (a panic): every move is computed now.
            Some(Err(_)) => Prefetch::none(Some(SearchError::Thread.to_string())),
        }
    }

    fn none(error: Option<String>) -> Prefetch {
        Prefetch {
            got: Vec::new(),
            replies: Vec::new(),
            error,
            seconds: 0.0,
            threads: 0,
        }
    }
}

/// A search with values and its children's prefetch.
type Valued = (Answer, Vec<PrefetchRun>);

/// The children's prefetch on its thread. Dropping it stops the thread at its
/// next batch: a search that ends without the children (stopped, failed)
/// leaves no work behind.
struct PrefetchRun {
    result: Receiver<Prefetch>,
    cancel: Arc<AtomicBool>,
}

impl Drop for PrefetchRun {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::SeqCst);
    }
}

/// `Toby2Net.child_wdl` on the moves of `moves` that do not end the game:
/// (W, D, L) of the root mover, batches of `CHILD_BATCH` on `threads` threads
/// of the processor, and the thread count tract sees there; with `replies`
/// (Human Lines), B's most probable reply in each child too. `halt` is read
/// before each batch (then `SearchError::Stopped`) and before each reply.
fn children_wdl(
    net: &Net,
    game: &Game,
    moves: &[String],
    ctx_child: &Context,
    replies: bool,
    threads: usize,
    halt: &dyn Fn() -> bool,
) -> Result<ChildWdl, SearchError> {
    let position = game.position();
    let legal = position.legal_moves();
    let todo: Vec<(&String, Move)> = moves
        .iter()
        .filter_map(|u| {
            let m = *legal.iter().find(|m| m.uci() == *u)?;
            terminal_wdl(position, m).is_none().then_some((u, m))
        })
        .collect();
    let fmt = net.meta().lc0_input_format;
    let extra = ctx_child.inputs();
    let mut out = Vec::with_capacity(todo.len());
    let mut found = Vec::new();
    for part in todo.chunks(CHILD_BATCH) {
        if halt() {
            return Err(SearchError::Stopped);
        }
        let n = part.len();
        let mut planes = Vec::with_capacity(n * encoding::PLANES * 64);
        // Human Lines: each child's legal moves and their policy entries.
        let mut kids = Vec::new();
        for (_, m) in part {
            let mut child = game.clone();
            child.push(*m);
            let e = encoding::encode(&child, fmt);
            if replies {
                kids.push(reply_moves(&child, &e));
            }
            planes.extend(e.planes);
        }
        let tokens = net.body_on(&planes, &extra.repeat(n), n, threads)?;
        let wdl = net.value_on(&tokens, &MASKED_SUMMARY.repeat(n), threads)?;
        for (i, ((u, _), row)) in part.iter().zip(wdl).enumerate() {
            // The child's (loss, draw, win) is the root mover's (W, D, L).
            out.push(((*u).clone(), softmax3(row).map(f64::from)));
            // A reply is a policy pass of its own: a clock's `stop` does not
            // wait for the batch's; its W/D/L stays, the next batch stops.
            let kid = kids.get(i).and_then(Option::as_ref).filter(|_| !halt());
            if let Some(r) = kid.and_then(|k| reply(net, &tokens, i, k, ctx_child)) {
                found.push(((*u).clone(), r));
            }
        }
    }
    Ok(ChildWdl {
        wdl: out,
        replies: found,
        threads: net.on_threads(threads, current_executor_threads),
    })
}

/// The W/D/L of `moves` on a thread of its own (`Prefetch`).
fn spawn_children(
    net: &Arc<Net>,
    game: &Game,
    ctx: &Context,
    moves: Vec<String>,
    replies: bool,
    threads: usize,
    stop: &Arc<AtomicBool>,
) -> Option<PrefetchRun> {
    let cancel = Arc::new(AtomicBool::new(false));
    let (net, game, ctx, stop, own) = (
        Arc::clone(net),
        game.clone(),
        *ctx,
        Arc::clone(stop),
        Arc::clone(&cancel),
    );
    let (tx, result) = mpsc::channel();
    thread::Builder::new()
        .name("toby2-early".to_string())
        .spawn(move || {
            let t = Instant::now();
            let halt = || stop.load(Ordering::SeqCst) || own.load(Ordering::SeqCst);
            let p = match children_wdl(&net, &game, &moves, &ctx.child(), replies, threads, &halt) {
                Ok(d) => Prefetch {
                    got: d.wdl,
                    replies: d.replies,
                    error: None,
                    seconds: secs(t),
                    threads: d.threads,
                },
                Err(e) => Prefetch::none(Some(e.to_string())),
            };
            let _ = tx.send(p);
        })
        .ok()?;
    Some(PrefetchRun { result, cancel })
}

/// A child's legal moves and their policy entries (Human Lines).
type ReplyMoves = (Vec<String>, Vec<MoveEntry>);

/// The `ReplyMoves` of a child encoded as `e`; None when a move is outside the
/// vocabulary (the child keeps its W/D/L, without a reply).
fn reply_moves(child: &Game, e: &encoding::Encoded) -> Option<ReplyMoves> {
    let position = child.position();
    let legal = position.legal_moves();
    let entries = vocab::move_entries(&legal, position.turn(), e.transform, &e.planes)?;
    Some((legal.iter().map(|m| m.uci()).collect(), entries))
}

/// B's most probable move in position `index` of `tokens`, every value input
/// masked (`network_alone`'s move there). None when the heads fail: the
/// child's W/D/L stands without its reply.
fn reply(
    net: &Net,
    tokens: &Tokens,
    index: usize,
    (uci, entries): &ReplyMoves,
    ctx: &Context,
) -> Option<String> {
    let extra = ctx.inputs();
    let (fr, summ) = value_features(uci.len(), None, ctx.elo, &extra[..N_RATING]);
    let (logp, _) = heads(net, tokens, index, entries, &fr, &summ)
        .inspect_err(|e| eprintln!("Toby 2: human reply unavailable ({e})"))
        .ok()?;
    most_probable(uci, &logp).map(str::to_string)
}

/// The children's (W, D, L), their replies (Human Lines) and the threads of
/// their batches.
struct ChildWdl {
    wdl: Vec<(String, [f64; 3])>,
    replies: Vec<(String, String)>,
    threads: usize,
}

/// Network B with Stockfish's values (or alone), the children, Deepening and
/// the fallbacks of one engine process.
pub struct Searcher {
    net: Arc<Net>,
    engines: Option<Engines>,
    label: Vec<(String, String)>,
    /// Where the dump lines go (`TOBY2_DUMP`), None: no dump.
    dump: Option<PathBuf>,
    /// The child batches' threads on the processor (`child_threads`).
    child_threads: usize,
    /// The last root's body, by its exact inputs: the provisional block and
    /// the search that follows it read the same one.
    last_body: LastBody,
    /// Fast Search: a pass 1 started before its search (`warm`).
    warm: Mutex<Option<Warm>>,
}

/// The inputs (planes, context) of a body pass and its output.
type LastBody = Arc<Mutex<Option<(Vec<f32>, Vec<f32>, Arc<Tokens>)>>>;

/// A pass 1 running for a position.
struct Warm {
    fen: String,
    history: Vec<String>,
    result: Receiver<Result<Option<Values>, StockfishError>>,
}

/// The root's body: the last one when its inputs are the same.
fn root_body(
    net: &Net,
    last: &LastBody,
    planes: &[f32],
    extra: &[f32],
) -> Result<Arc<Tokens>, NetError> {
    if let Ok(l) = last.lock() {
        if let Some((p, e, t)) = &*l {
            if p == planes && e == extra {
                return Ok(Arc::clone(t));
            }
        }
    }
    let t = Arc::new(net.body(planes, extra, 1)?);
    if let Ok(mut l) = last.lock() {
        *l = Some((planes.to_vec(), extra.to_vec(), Arc::clone(&t)));
    }
    Ok(t)
}

impl Searcher {
    /// Fast Search: starts pass 1 of `game` now, while the provisional block
    /// is computed; the search of the same position takes it.
    pub fn warm(&self, game: &Game, stop: &Arc<AtomicBool>) {
        let Some(fast) = self.engines.as_ref().and_then(|e| e.fast.as_ref()) else {
            return;
        };
        let job = SfJob::new(game, stop);
        let legal: Vec<String> = game
            .position()
            .legal_moves()
            .iter()
            .map(|m| m.uci())
            .collect();
        if legal.is_empty() {
            return;
        }
        let (fen, history) = (job.fen.clone(), job.history.clone());
        let (pool, stop) = (fast.pool.clone(), Arc::clone(stop));
        let (tx, result) = mpsc::channel();
        let run = thread::Builder::new()
            .name("toby2-warm".to_string())
            .spawn(move || {
                let _ = tx.send(shared_pass1(&pool, &job, &legal, &stop));
            });
        if let (Ok(_), Ok(mut w)) = (run, self.warm.lock()) {
            *w = Some(Warm {
                fen,
                history,
                result,
            });
        }
    }

    /// `engines` None: no Stockfish, B answers alone with its value inputs
    /// masked (the reference says so). `label`: the keys and values the path
    /// line starts with (`network`, `sha256`, `source_model`, `runtime`,
    /// `device`, `dtype` of `Toby2Net.label`). The dump file is `TOBY2_DUMP`'s,
    /// the child batches' threads `TOBY2_CHILD_THREADS`'s.
    pub fn new(net: Arc<Net>, engines: Option<Engines>, label: Vec<(String, String)>) -> Searcher {
        let child_threads = child_threads(net.threads(), usable_cores(), child_threads_from_env());
        // At load: a pool that cannot start says so now, never in a search.
        net.prepare_pool(child_threads);
        Searcher {
            net,
            engines,
            label,
            dump: dump::path_from_env(),
            child_threads,
            last_body: LastBody::default(),
            warm: Mutex::new(None),
        }
    }

    /// The child batches on `threads` threads too (option Network Threads): an
    /// interface that runs another engine beside Toby shares its cores. Same
    /// numbers whatever the count. `TOBY2_CHILD_THREADS` comes first.
    pub fn with_child_threads(mut self, threads: usize) -> Searcher {
        if child_threads_from_env().is_none_or(|n| n == 0) {
            self.child_threads = threads.max(1);
            self.net.prepare_pool(self.child_threads);
        }
        self
    }

    /// The child batches' threads on the processor (a GPU ignores it).
    pub fn child_threads(&self) -> usize {
        self.child_threads
    }

    /// Sends the dump lines to `path` instead (None: no dump).
    pub fn set_dump(&mut self, path: Option<PathBuf>) {
        self.dump = path;
    }

    pub fn net(&self) -> &Arc<Net> {
        &self.net
    }

    pub fn engines(&self) -> Option<&Engines> {
        self.engines.as_ref()
    }

    /// An answer of B's heads (`logp`, `prior`, `wdl`) before the values.
    fn answer(
        &self,
        game: &Game,
        ctx: &Context,
        legal: Vec<String>,
        out: (Vec<f32>, Vec<f32>, [f32; 3]),
        valued: bool,
    ) -> Answer {
        let (logp, prior, wdl) = out;
        Answer {
            fen: game.position().fen(),
            moves: game.moves().iter().map(|m| m.uci()).collect(),
            elo: ctx.elo,
            elo_opp: ctx.elo_opp,
            legal,
            logp,
            prior,
            wdl,
            values: None,
            base: None,
            candidates: None,
            beta: 0.0,
            path: path_head(&self.label, valued),
            timings: Vec::new(),
            children: None,
            children_error: None,
        }
    }

    /// Network B alone, every value input masked (`run(values=False)`): the
    /// provisional block (shown at once before a search with values, when
    /// Provisional Lines is on, in analysis without clocks and unmuted), the
    /// answer under `VALUES_MIN_SECONDS` or without Stockfish, the fallback.
    pub fn network_alone(
        &self,
        game: &Game,
        settings: &Settings,
        go: &Go,
    ) -> Result<Answer, SearchError> {
        self.masked(game, &context(game, settings, go))
    }

    /// Human Lines: network B's most probable move after each line played
    /// from `game`, every value input masked, the lines in batches of
    /// `CHILD_BATCH` on the child batches' threads. Each mover's context is
    /// the root's, as for the children: its own after an even number of
    /// moves, its `child()` after an odd one (clocks swapped, the rating gap
    /// bounded from the root's side). None for a line that is illegal, ends
    /// the game or leaves the vocabulary.
    pub fn human_moves(
        &self,
        game: &Game,
        settings: &Settings,
        go: &Go,
        lines: &[Vec<String>],
    ) -> Result<Vec<Option<String>>, SearchError> {
        let fmt = self.net.meta().lc0_input_format;
        let root = context(game, settings, go);
        let mut out = vec![None; lines.len()];
        // (line, its moves and entries, its mover's context), one per position.
        let mut todo = Vec::new();
        let mut planes = Vec::new();
        for (k, line) in lines.iter().enumerate() {
            let mut g = game.clone();
            if line.iter().any(|u| g.push_uci(u).is_err()) || g.is_game_over() {
                continue;
            }
            let ctx = if line.len() % 2 == 0 {
                root
            } else {
                root.child()
            };
            let e = encoding::encode(&g, fmt);
            if let Some(moves) = reply_moves(&g, &e) {
                planes.push(e.planes);
                todo.push((k, moves, ctx));
            }
        }
        for (part, planes) in todo.chunks(CHILD_BATCH).zip(planes.chunks(CHILD_BATCH)) {
            let extra: Vec<f32> = part.iter().flat_map(|(_, _, c)| c.inputs()).collect();
            let tokens =
                self.net
                    .body_on(&planes.concat(), &extra, part.len(), self.child_threads)?;
            for (i, (k, moves, ctx)) in part.iter().enumerate() {
                out[*k] = reply(&self.net, &tokens, i, moves, ctx);
            }
        }
        Ok(out)
    }

    fn masked(&self, game: &Game, ctx: &Context) -> Result<Answer, SearchError> {
        let t0 = Instant::now();
        let enc = encode(&self.net, game)?;
        let extra = ctx.inputs();
        let tokens = root_body(&self.net, &self.last_body, &enc.planes, &extra)?;
        let t_body = secs(t0);
        let (fr, summ) = value_features(enc.uci.len(), None, ctx.elo, &extra[..N_RATING]);
        let (logp, wdl) = heads(&self.net, &tokens, 0, &enc.entries, &fr, &summ)?;
        let mut a = self.answer(game, ctx, enc.uci, (logp.clone(), logp, wdl), false);
        a.timings = vec![("body", t_body), ("total", secs(t0))];
        Ok(a)
    }

    /// One Toby 2 search (`_search_t2` without its displays). Ok(None): stopped
    /// before the answer, or Stockfish ended without a value for every move:
    /// the caller answers with [`Searcher::fallback`]. When `stop` is set as
    /// this returns an answer, the reference plays it without its final block.
    /// Writes the dump line when the searcher has a dump file.
    pub fn search(
        &self,
        game: &Game,
        settings: &Settings,
        go: &Go,
        stop: &Arc<AtomicBool>,
    ) -> Result<Option<Answer>, SearchError> {
        if game.position().legal_moves().is_empty() {
            return Err(SearchError::NoLegalMove);
        }
        let t0 = Instant::now();
        let ctx = context(game, settings, go);
        let children = wants_children(settings, go);
        let valued = go.budget.is_none_or(|b| b >= VALUES_MIN_SECONDS);
        let replies = settings.human_lines;
        let (mut ans, prefetch) = match self.engines.as_ref().filter(|_| valued) {
            Some(eng) => match self.valued(eng, game, &ctx, children, replies, stop)? {
                Some(r) => r,
                None => return Ok(None),
            },
            None => (self.masked(game, &ctx)?, Vec::new()),
        };
        if stop.load(Ordering::SeqCst) {
            return Ok(None);
        }
        let beta = match &ans.values {
            Some(values) => {
                let v = aligned(values, &ans.legal)?;
                let (lq, beta) = math::blunder_penalty(&ans.logp, &v, ctx.elo, settings.cadence);
                ans.logp = lq;
                ans.beta = beta;
                Some(beta)
            }
            None => None,
        };
        ans.path = search_path(
            &self.label,
            ans.values.is_some(),
            beta,
            settings.cadence,
            go.clock.is_some(),
        );
        if children && ans.values.is_some() && !stop.load(Ordering::SeqCst) {
            let tk = Instant::now();
            // The prefetch reads `stop` between its batches: the wait ends with it.
            let mut pre = Prefetch::none(None);
            for run in prefetch {
                let p = Prefetch::wait(Some(run));
                pre.got.extend(p.got);
                pre.replies.extend(p.replies);
                pre.error = pre.error.or(p.error);
                pre.seconds = pre.seconds.max(p.seconds);
                pre.threads = pre.threads.max(p.threads);
            }
            ans.timings.push(("children_wait", secs(tk)));
            ans.timings.push(("children_prefetch", pre.seconds));
            match self.finish_children(game, &ans, &ctx, pre, replies, stop) {
                Ok(c) => ans.children = Some(c),
                Err(e) => ans.children_error = Some(e.to_string()),
            }
            ans.timings.push(("children_finish", secs(tk)));
        }
        ans.timings.push(("answer", secs(t0)));
        if let Some(path) = &self.dump {
            dump::append(path, &dump::search_line(&ans));
        }
        Ok(Some(ans))
    }

    /// `Toby2Search.run` with values: see the module documentation. Also
    /// gives the children's prefetch, when `children` (with their replies,
    /// when `replies`).
    fn valued(
        &self,
        eng: &Engines,
        game: &Game,
        ctx: &Context,
        children: bool,
        replies: bool,
        stop: &Arc<AtomicBool>,
    ) -> Result<Option<Valued>, SearchError> {
        let t0 = Instant::now();
        let job = SfJob::new(game, stop);
        let n_legal = game.position().legal_moves().len();
        let spec3: Option<Spec3Shared> = eng
            .spec3
            .as_ref()
            .map(|e| (Arc::clone(e), Arc::new(Mutex::new(Spec3::default()))));
        let _guard = Spec3Guard(spec3.clone());
        let spec_cancel = Arc::new(AtomicBool::new(false));
        let _spec_guard = CancelOnDrop(Arc::clone(&spec_cancel));
        let body = {
            let (net, game, ctx, job, s3) = (
                Arc::clone(&self.net),
                game.clone(),
                *ctx,
                job.clone(),
                spec3.clone(),
            );
            let last = Arc::clone(&self.last_body);
            let early = children && eng.fast.is_some();
            let threads = self.child_threads;
            let spec: Option<SpecShared> = eng
                .spec
                .as_ref()
                .map(|e| (Arc::clone(e), Arc::clone(&spec_cancel)));
            thread::Builder::new()
                .name("toby2-body".to_string())
                .spawn(move || {
                    let mut b = body_pass(
                        &net,
                        &last,
                        &game,
                        &ctx,
                        &job,
                        spec.as_ref(),
                        s3.as_ref(),
                        t0,
                    )?;
                    if early {
                        let moves = child_set_to(&b.enc.uci, &b.masked_logp, &[], EARLY_MASS);
                        b.early = spawn_children(
                            &net,
                            &game,
                            &ctx,
                            moves.clone(),
                            replies,
                            threads,
                            &job.stop,
                        )
                        .map(|r| (r, moves));
                    }
                    Ok::<Body, SearchError>(b)
                })
                .map_err(|_| SearchError::Thread)?
        };
        let tp = Instant::now();
        // An engine of Fast Search that fails leaves the reference's pass.
        let shared = eng.fast.as_ref().and_then(|fast| {
            let legal: Vec<String> = game
                .position()
                .legal_moves()
                .iter()
                .map(|m| m.uci())
                .collect();
            let warm = self.warm.lock().ok().and_then(|mut w| w.take());
            match warm.filter(|w| w.fen == job.fen && w.history == job.history) {
                Some(w) => w.result.recv().unwrap_or(Ok(None)),
                None => shared_pass1(&fast.pool, &job, &legal, stop),
            }
            .ok()
            .flatten()
        });
        let pass1 = match shared {
            Some(v) => Ok(Some(v)),
            None if eng.fast.is_some() && stop.load(Ordering::SeqCst) => Ok(None),
            None => eng
                .main
                .pass1(
                    &job.position(),
                    n_legal,
                    PASS1_NODES,
                    stop,
                    &mut |_: u32, v: &Values| {
                        if let Some(s3) = &spec3 {
                            spec3_update(s3, &job, None, Some(v));
                        }
                    },
                )
                .map(|r| r.map(|r| r.values)),
        };
        let mut tm = vec![("sf_pass1", secs(tp))];
        let mut body = body.join().map_err(|_| SearchError::Thread)??;
        tm.append(&mut body.timings);
        let Some(base) = pass1? else {
            return Ok(None);
        };
        let cands = v2_candidates(&body.guess, &base);
        if cands != body.guess {
            // The second engine's speculation is of no use: it stops now.
            spec_cancel.store(true, Ordering::SeqCst);
        }
        let t2 = Instant::now();
        let p2 = {
            let wide = eng.fast.as_ref().map(|f| Arc::clone(&f.wide));
            let (main, job, spec, s3, guess, c) = (
                Arc::clone(&eng.main),
                job.clone(),
                body.spec.take(),
                spec3.clone(),
                body.guess.clone(),
                cands.clone(),
            );
            thread::Builder::new()
                .name("toby2-pass2".to_string())
                .spawn(move || {
                    extension(&main, wide.as_deref(), &job, spec, s3.as_ref(), &guess, &c)
                })
                .map_err(|_| SearchError::Thread)?
        };
        let mut prefetch = Vec::new();
        if children {
            let (run, done) = body.early.take().unzip();
            prefetch.extend(run);
            let done = done.unwrap_or_default();
            prefetch.extend(self.spawn_prefetch(game, &body, &base, ctx, replies, stop, done));
        }
        let (ext, mut tm2) = p2.join().map_err(|_| SearchError::Thread)?;
        tm.append(&mut tm2);
        tm.push(("sf_pass2_wait", secs(t2)));
        if let Some(s3) = &spec3 {
            spec3_stop(s3);
        }
        let mut values = base.clone();
        match ext? {
            Pass2::Stopped => return Ok(None),
            Pass2::Skipped => {}
            Pass2::Done(ext) => {
                for (u, cp) in ext {
                    if let Some(e) = values.iter_mut().find(|(v, _)| *v == u) {
                        e.1 = cp;
                    }
                }
            }
        }
        let th = Instant::now();
        let extra = ctx.inputs();
        let v = aligned(&values, &body.enc.uci)?;
        let (fr, summ) = value_features(n_legal, Some(&v), ctx.elo, &extra[..N_RATING]);
        let (logp, wdl) = heads(&self.net, &body.tokens, 0, &body.enc.entries, &fr, &summ)?;
        tm.push(("heads", secs(th)));
        tm.push(("total", secs(t0)));
        let prior = std::mem::take(&mut body.masked_logp);
        let mut a = self.answer(game, ctx, body.enc.uci.clone(), (logp, prior, wdl), true);
        a.values = Some(values);
        a.base = Some(base);
        a.candidates = Some(cands);
        a.timings = tm;
        Ok(Some((a, prefetch)))
    }

    /// `T2Children.on_base` on a thread of its own: B's heads on the pass-1
    /// values, their `child_set` (plus Stockfish's best move), those children's
    /// W/D/L on the child batches' threads (and their replies with `replies`),
    /// sent on the channel. `stop`, or the handle dropped, ends the thread at
    /// its next batch. None: the thread could not start.
    #[allow(clippy::too_many_arguments)]
    fn spawn_prefetch(
        &self,
        game: &Game,
        body: &Body,
        base: &Values,
        ctx: &Context,
        replies: bool,
        stop: &Arc<AtomicBool>,
        done: Vec<String>,
    ) -> Option<PrefetchRun> {
        let cancel = Arc::new(AtomicBool::new(false));
        let (net, game, enc, tokens, base, ctx, stop, own) = (
            Arc::clone(&self.net),
            game.clone(),
            Arc::clone(&body.enc),
            Arc::clone(&body.tokens),
            base.clone(),
            *ctx,
            Arc::clone(stop),
            Arc::clone(&cancel),
        );
        let threads = self.child_threads;
        let (tx, result) = mpsc::channel();
        thread::Builder::new()
            .name("toby2-children".to_string())
            .spawn(move || {
                let t = Instant::now();
                let run = || -> Result<ChildWdl, SearchError> {
                    let extra = ctx.inputs();
                    let v = aligned(&base, &enc.uci)?;
                    let (fr, summ) = value_features(v.len(), Some(&v), ctx.elo, &extra[..N_RATING]);
                    let (lp, _) = heads(&net, &tokens, 0, &enc.entries, &fr, &summ)?;
                    let extra_moves: Vec<&str> = best_valued(&base).into_iter().collect();
                    let mut moves = child_set(&enc.uci, &lp, &extra_moves);
                    moves.retain(|m| !done.contains(m));
                    let halt = || stop.load(Ordering::SeqCst) || own.load(Ordering::SeqCst);
                    children_wdl(&net, &game, &moves, &ctx.child(), replies, threads, &halt)
                };
                let p = match run() {
                    Ok(done) => Prefetch {
                        got: done.wdl,
                        replies: done.replies,
                        error: None,
                        seconds: secs(t),
                        threads: done.threads,
                    },
                    Err(e) => Prefetch {
                        seconds: secs(t),
                        ..Prefetch::none(Some(e.to_string()))
                    },
                };
                // Nobody listens when the search is over: nothing to do then.
                let _ = tx.send(p);
            })
            .ok()?;
        Some(PrefetchRun { result, cancel })
    }

    /// `T2Children.finish` on the final distribution: the prefetch's moves
    /// (`pre`), the others computed now (with their replies, when `replies`);
    /// `stop` ends them between two batches.
    fn finish_children(
        &self,
        game: &Game,
        ans: &Answer,
        ctx: &Context,
        pre: Prefetch,
        replies: bool,
        stop: &AtomicBool,
    ) -> Result<Children, SearchError> {
        let values = ans
            .values
            .as_ref()
            .ok_or_else(|| SearchError::MissingValues(Vec::new()))?;
        let moves = final_child_moves(&ans.legal, &ans.logp, values);
        let todo: Vec<String> = moves
            .iter()
            .filter(|u| !pre.got.iter().any(|(h, _)| h == *u))
            .cloned()
            .collect();
        let halt = || stop.load(Ordering::SeqCst);
        let after = children_wdl(
            &self.net,
            game,
            &todo,
            &ctx.child(),
            replies,
            self.child_threads,
            &halt,
        )?;
        let position = game.position();
        let legal = position.legal_moves();
        let mut raw = Vec::with_capacity(moves.len());
        for u in &moves {
            let i = ans
                .legal
                .iter()
                .position(|l| l == u)
                .ok_or(SearchError::Vocabulary)?;
            let w = terminal_wdl(position, legal[i])
                .or_else(|| {
                    pre.got
                        .iter()
                        .chain(&after.wdl)
                        .find(|(v, _)| v == u)
                        .map(|(_, w)| *w)
                })
                .ok_or_else(|| SearchError::ChildMissing(u.clone()))?;
            raw.push(w);
        }
        let dist: Vec<(String, f64)> = ans.legal.iter().cloned().zip(ans.probabilities()).collect();
        let mut c = summarize_children(
            &moves,
            &raw,
            &dist,
            values,
            ctx.elo,
            ctx.elo_opp,
            math::y60_rule(ctx.cadence),
        );
        c.prefetched = pre.got.len();
        c.computed_after = after.wdl.len();
        c.prefetch_error = pre.error;
        c.prefetch_threads = pre.threads;
        c.after_threads = after.threads;
        c.replies = pre.replies.into_iter().chain(after.replies).collect();
        Ok(c)
    }

    /// Option Deepening (`go infinite`, after the final block): the next
    /// positions' own searches, muted, blended into the listed moves' W/D/L;
    /// None when Deepening does not apply, no move is listed, or `stop` came
    /// first. Writes the `deepened` dump line.
    pub fn deepen(
        &self,
        game: &Game,
        settings: &Settings,
        go: &Go,
        root: &Answer,
        stop: &Arc<AtomicBool>,
    ) -> Option<Deepened> {
        if !(go.infinite && settings.deepening && settings.move_evals) {
            return None;
        }
        let kids = root.children.as_ref()?;
        let dist: Vec<(String, f64)> = root
            .legal
            .iter()
            .cloned()
            .zip(root.probabilities())
            .collect();
        let views: Vec<(String, (f64, f64))> = kids
            .moves
            .iter()
            .cloned()
            .zip(kids.evals.iter().copied())
            .collect();
        let rule = math::y60_rule(settings.cadence);
        let raw: Vec<(String, Y60Raw)> = match (rule, &root.values) {
            (Some(_), Some(values)) => kids
                .moves
                .iter()
                .zip(&kids.raw)
                .map(|(u, w)| {
                    let y = Y60Raw {
                        wdl: *w,
                        value: value_of(values, u).map(f64::from),
                        e_child: root.elo_opp,
                        e_opp: root.elo,
                    };
                    (u.clone(), y)
                })
                .collect(),
            _ => Vec::new(),
        };
        // The nested searches keep the root's clocks as they are (`CLOCK`).
        let nested_go = Go {
            budget: None,
            infinite: false,
            ..*go
        };
        // Human Lines: the nested searches compute no reply; the line's third
        // move comes from the lines' growth (`human_moves`), for `b` only.
        let nested = Settings {
            human_lines: false,
            ..settings.clone()
        };
        let stopped = || stop.load(Ordering::SeqCst);
        let mut lines = Vec::new();
        let mut evaluate = |u: &str| {
            if stopped() {
                return ControlFlow::Break(());
            }
            let Ok(m) = game.position().parse_uci(u) else {
                return ControlFlow::Continue(None);
            };
            let mut child = game.clone();
            child.push(m);
            if child.is_game_over() {
                return ControlFlow::Continue(None);
            }
            let r = self.search(&child, &nested, &nested_go, stop);
            if stopped() {
                return ControlFlow::Break(());
            }
            ControlFlow::Continue(match r {
                Ok(Some(a)) => {
                    if settings.human_lines {
                        // The move, then the next position's answer (B with values).
                        let b = a.best_move().to_string();
                        lines.push((u.to_string(), vec![u.to_string(), b]));
                    }
                    Some(a.position_eval(settings.position_eval))
                }
                _ => None,
            })
        };
        let mut d = deepen_blend(&root.fen, &dist, &views, &raw, rule, &mut evaluate)?;
        d.lines = lines;
        if stopped() {
            return None;
        }
        if let Some(path) = &self.dump {
            dump::append(path, &dump::deepened_line(&d));
        }
        Some(d)
    }

    /// `t2_fallback_answer`: the move when [`Searcher::search`] gave none: the
    /// provisional block's if it was shown for this position and `stop` came,
    /// else B alone (masked), else Stockfish's best at `PASS1_NODES`, else the
    /// first legal move.
    pub fn fallback(
        &self,
        game: &Game,
        settings: &Settings,
        go: &Go,
        provisional: Option<&Answer>,
        stop: &Arc<AtomicBool>,
    ) -> Fallback {
        let fen = game.position().fen();
        if let Some(p) = provisional.filter(|p| p.fen == fen && stop.load(Ordering::SeqCst)) {
            return Fallback {
                best_move: p.best_move().to_string(),
                kind: FallbackKind::Provisional,
                answer: None,
                error: None,
            };
        }
        let error = match self.network_alone(game, settings, go) {
            Ok(mut a) => {
                a.path
                    .push(("fallback".to_string(), "network alone".to_string()));
                return Fallback {
                    best_move: a.best_move().to_string(),
                    kind: FallbackKind::Network,
                    answer: Some(a),
                    error: None,
                };
            }
            Err(e) => e.to_string(),
        };
        let legal = game.position().legal_moves();
        let mut fb = Fallback {
            best_move: legal
                .first()
                .map_or_else(|| NULL_MOVE.to_string(), |m| m.uci()),
            kind: FallbackKind::FirstLegal,
            answer: None,
            error: Some(error),
        };
        if let Some(eng) = &self.engines {
            let job = SfJob::new(game, stop);
            if let Ok(Some(r)) = eng.main.pass1(
                &job.position(),
                legal.len(),
                PASS1_NODES,
                stop,
                &mut |_: u32, _: &Values| {},
            ) {
                if let Some(u) = best_valued(&r.values) {
                    fb.best_move = u.to_string();
                    fb.kind = FallbackKind::Stockfish;
                }
            }
        }
        fb
    }
}

/// Which fallback gave the move.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FallbackKind {
    /// The provisional block's move (stopped before the full answer).
    Provisional,
    /// B alone, value inputs masked (path gets `fallback: network alone`).
    Network,
    /// Stockfish's best move at `PASS1_NODES` (network unavailable).
    Stockfish,
    /// The first legal move.
    FirstLegal,
}

/// The move of `t2_fallback_answer` and what gave it.
#[derive(Clone, Debug)]
pub struct Fallback {
    pub best_move: String,
    pub kind: FallbackKind,
    /// B's answer when it gave the move.
    pub answer: Option<Answer>,
    /// Why B alone could not answer.
    pub error: Option<String>,
}
