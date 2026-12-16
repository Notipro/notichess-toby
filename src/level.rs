// SPDX-License-Identifier: AGPL-3.0-only

//! toby level: per-move likelihood curve over ratings.
//!
//! Port of `toby2net/levelgen.py` (`GenService.move`, `Base.run`, `student`,
//! `ctx_vec`, `loss_bin`) and of `toby_uci.level_move` / `parse_level`.
//!
//! For one position and one legal move the reference runs network B at each
//! anchor rating (mover = opponent = the anchor, the chosen cadence, over the
//! board, clocks unknown), hands the legal moves' logits and tokens to the
//! level model (`toby2_level.onnx`, docs/CONTRACT.md) and reads the
//! log-likelihood of the move at the 73 ratings of the grid (1200 to 3000 by
//! 25), plus, when the Stockfish values of the best and played moves are
//! known, the log-probability of the played move's loss class.
//!
//! # API for the facade
//!
//! ```text
//! // A missing or broken level head does not stop the engine: the commands
//! // answer with its reason, as the reference does.
//! let service = LevelService::load(net.clone(), &models_dir, net_device).map_err(|e| e.to_string());
//! // `toby level move ...`, and the same line queued in `toby batch`:
//! let lines = match (&service, level::parse_command(&tokens)) {
//!     (_, Err(text)) => level::error_lines(&text),
//!     (Err(reason), Ok(_)) => level::error_lines(reason),
//!     (Ok(service), Ok(req)) => {
//!         service.answer(&game, &req, level::default_cadence(time_control), Some(&search))
//!     }
//! };
//! ```
//!
//! `answer` never fails: it returns the `info string toby level ...` lines to
//! print, in order, the last one always being `toby level end ...` (an error
//! gives `toby level error <reason>` then the end line with `values none`).
//! `search` supplies Stockfish's values when the command gives none: `None`
//! without Stockfish (`values none`), else a function of the game, for
//! instance `&|g| level::search_values(&engine, g, &cancel)` (pass 1, 150,000
//! nodes). A batch is the same call per queued command, answers printed in the
//! order of the commands. The service is `Send + Sync` and `answer` takes
//! `&self`; the reference's lock around the network is the caller's to add if
//! it wants one. Not here: the `toby level calibration` and `display` lines of
//! the handshake.

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use serde::Deserialize;
use tract_onnx::prelude::*;

use crate::board::{Color, Game, Move, Position};
use crate::encoding::{self, Cadence, Context, Venue};
use crate::math;
use crate::net::{self, Device, Net, NetError};
use crate::search::{log_softmax, value_features};
use crate::stockfish::{self, Stockfish, Values, PASS1_NODES};
use crate::vocab::{self, MoveEntry};

pub const LEVEL_FILE: &str = "toby2_level.onnx";
pub const LEVEL_META_FILE: &str = "toby2_level.meta.json";
/// `LEVEL_MODEL`: the model name on the end line.
pub const LEVEL_MODEL: &str = "toby2-level-v1";
/// `levelhead.GRID`: 1200 to 3000 by 25.
pub const GRID_START: u32 = 1200;
pub const GRID_END: u32 = 3000;
pub const GRID_STEP: u32 = 25;
pub const GRID_LEN: usize = ((GRID_END - GRID_START) / GRID_STEP + 1) as usize;
/// `LEVEL_GRID`: the ratings of the answer (every second grid rating).
pub const ANSWER_STEP: u32 = 50;
/// `levelgen.LOSS_BINS`: bin 0 is a loss of exactly 0, bin k is (edge k-1, edge k], the last is above 40.
pub const LOSS_BINS: [f64; 7] = [0.0, 0.5, 2.0, 5.0, 10.0, 20.0, 40.0];
const N_BINS: usize = LOSS_BINS.len() + 1;
/// `levelgen.N_CTXS`: ES(1500, best) / 100, ply / 100, cadence x 3, log(legal), entropy.
const N_CTX: usize = 7;
/// Width of an `rbf` row (`model.rating_rbf`) and of the ratings in `fr`.
const RBF: usize = 12;
const RATINGS: usize = 2 * RBF;
/// The rating the loss classes are measured at (`loss_bin`).
const LOSS_RATING: f64 = 1500.0;
/// `levelhead.E_BODY`: the anchor nearest to it gives the entropy.
const E_BODY: f64 = 2000.0;
const SQUARES: usize = 64;

/// Cadences of the level model, in the order of `levelhead.CADS`.
const CADENCES: [&str; 3] = ["classical", "rapid", "blitz"];

/// Why an answer could not be computed: the text goes after `toby level error`.
#[derive(Debug)]
pub enum LevelError {
    /// The model files or a pass of a graph.
    Net(NetError),
    /// The command or the position is refused, in the reference's words.
    Refused(String),
}

impl std::fmt::Display for LevelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LevelError::Net(e) => write!(f, "{e}"),
            LevelError::Refused(s) => write!(f, "{s}"),
        }
    }
}

impl std::error::Error for LevelError {}

impl From<NetError> for LevelError {
    fn from(e: NetError) -> Self {
        LevelError::Net(e)
    }
}

/// Python's `repr` of a `str` for the texts of the reference's errors.
fn py_repr(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::from(quote);
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

fn is_square_name(s: &[char]) -> bool {
    s.len() == 2 && ('a'..='h').contains(&s[0]) && ('1'..='8').contains(&s[1])
}

/// python-chess 1.11.2 `Move.from_uci`, with its error texts. A drop (`P@e4`)
/// is a valid move of the library and never a legal one: it gives the text of
/// an illegal move.
fn uci_move(uci: &str) -> Result<Move, LevelError> {
    let c: Vec<char> = uci.chars().collect();
    let invalid = || format!("invalid uci: {}", py_repr(uci));
    if uci == "0000" {
        return Ok(Move::NULL);
    }
    if c.len() == 4 && c[1] == '@' {
        let piece = c[0]
            .to_lowercase()
            .next()
            .is_some_and(|p| "pnbrqk".contains(p));
        return refused(if piece && is_square_name(&c[2..]) {
            format!("illegal move {uci}")
        } else {
            invalid()
        });
    }
    if !(4..=5).contains(&c.len()) {
        return refused(format!(
            "expected uci string to be of length 4 or 5: {}",
            py_repr(uci)
        ));
    }
    if !is_square_name(&c[0..2])
        || !is_square_name(&c[2..4])
        || c.get(4).is_some_and(|p| !"pnbrqk".contains(*p))
    {
        return refused(invalid());
    }
    if c[0..2] == c[2..4] {
        return refused(format!(
            "invalid uci (use 0000 for null moves): {}",
            py_repr(uci)
        ));
    }
    Move::from_uci(uci).map_err(|_| LevelError::Refused(invalid()))
}

fn refused<T>(text: impl Into<String>) -> Result<T, LevelError> {
    Err(LevelError::Refused(text.into()))
}

// ---------------------------------------------------------------------------
// Pure part: command, loss classes, context, formats
// ---------------------------------------------------------------------------

/// `toby level move <uci> [best <cp> played <cp>] [cadence c] [dist <elo>]`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LevelRequest {
    pub uci: String,
    /// Both or neither are used (one alone is ignored, the values are searched).
    pub best: Option<i32>,
    pub played: Option<i32>,
    /// Lower-case, checked by `answer` (classical, rapid, blitz).
    pub cadence: Option<String>,
    pub dist: Option<i64>,
}

const USAGE: &str = "usage: toby level move <uci> [best <cp> played <cp>] [cadence classical|rapid|blitz] [dist <elo>]";

/// Python's `int(float(text))`.
fn int_of_float(text: &str) -> Result<i64, String> {
    let bad = || format!("could not convert string to float: {}", py_repr(text));
    // `float()` takes `_` between two digits only (`1_000`).
    let t = text.trim();
    let chars: Vec<char> = t.chars().collect();
    let sound = chars.iter().enumerate().all(|(i, &c)| {
        c != '_'
            || (i > 0
                && chars[i - 1].is_ascii_digit()
                && chars.get(i + 1).is_some_and(char::is_ascii_digit))
    });
    let v: f64 = if sound {
        t.replace('_', "").parse().ok()
    } else {
        None
    }
    .ok_or_else(bad)?;
    if v.is_nan() {
        return Err("cannot convert float NaN to integer".to_string());
    }
    if v.is_infinite() {
        return Err("cannot convert float infinity to integer".to_string());
    }
    // ponytail: saturates beyond i64, Python's int is unbounded; no real value is that large.
    Ok(v.trunc() as i64)
}

/// A value in centipawns, saturating (no real value is beyond i32).
fn to_cp(v: i64) -> i32 {
    v.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
}

/// `toby_uci.parse_level`: the tokens of the whole command (`toby level move
/// <uci> ...`). The error is the reference's text.
pub fn parse_command(tokens: &[&str]) -> Result<LevelRequest, String> {
    if tokens.len() < 4 || tokens[2] != "move" {
        return Err(USAGE.to_string());
    }
    let mut req = LevelRequest {
        uci: tokens[3].to_string(),
        ..LevelRequest::default()
    };
    let mut rest = &tokens[4..];
    while let Some(&key) = rest.first() {
        let value = rest.get(1).copied().ok_or("list index out of range");
        match key {
            "best" => req.best = Some(to_cp(int_of_float(value?)?)),
            "played" => req.played = Some(to_cp(int_of_float(value?)?)),
            "cadence" => req.cadence = Some(value?.to_lowercase()),
            "dist" => req.dist = Some(int_of_float(value?)?),
            _ => return Err(format!("unknown keyword {key}")),
        }
        rest = &rest[2..];
    }
    Ok(req)
}

/// `levelhead.score_to_cp`: mates stay at ±10000, other values are capped at ±2000.
pub fn score_to_cp(v: f64) -> f64 {
    if v.abs() >= 10000.0 {
        return if v > 0.0 { 10000.0 } else { -10000.0 };
    }
    v.clamp(-2000.0, 2000.0)
}

/// `levelgen.loss_bin`: the loss class of the played move and
/// ES(1500, best) / 100, or None when a value is missing. The best value is
/// raised to the played one when that is higher.
pub fn loss_bin(best: Option<i32>, played: Option<i32>) -> Option<(usize, f64)> {
    let (best, played) = (best?, played?);
    let p = score_to_cp(f64::from(played));
    let b = score_to_cp(f64::from(best)).max(p);
    // `math::expected_score` caps the non-mate values itself: the identity after `score_to_cp`.
    let eb = math::expected_score(LOSS_RATING, b);
    let loss = eb - math::expected_score(LOSS_RATING, p);
    let k = if loss <= 0.0 {
        0
    } else {
        // np.searchsorted(LOSS_BINS[1:], loss, side="left"): the edges strictly below the loss.
        1 + LOSS_BINS[1..].iter().filter(|&&edge| edge < loss).count()
    };
    Some((k.min(LOSS_BINS.len()), eb / 100.0))
}

/// `chess.Board.ply()`: from the position's move number, not from a move stack.
pub fn ply(position: &Position) -> u64 {
    2 * position.fullmove_number().saturating_sub(1) + u64::from(position.turn() == Color::Black)
}

/// `levelgen.ctx_vec`, as torch makes the tensor (f32).
pub fn ctx_vec(
    es_best: f64,
    ply: u64,
    cadence: &str,
    n_legal: usize,
    entropy: f64,
) -> [f32; N_CTX] {
    let mut v = [0.0f32; N_CTX];
    v[0] = es_best as f32;
    v[1] = (ply as f64 / 100.0) as f32;
    for (i, name) in CADENCES.iter().enumerate() {
        v[2 + i] = f32::from(u8::from(cadence == *name));
    }
    v[5] = (n_legal as f64).ln() as f32;
    v[6] = entropy as f32;
    v
}

/// Python's `format(x, ".6g")` of a finite float.
pub fn format_g6(x: f64) -> String {
    if x == 0.0 {
        return if x.is_sign_negative() { "-0" } else { "0" }.to_string();
    }
    let sci = format!("{x:.5e}");
    let (mantissa, exp) = sci.split_once('e').unwrap_or((&sci, "0"));
    let exp: i32 = exp.parse().unwrap_or(0);
    let trim = |s: &str| {
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            s.to_string()
        }
    };
    if !(-4..6).contains(&exp) {
        let sign = if exp < 0 { '-' } else { '+' };
        format!("{}e{sign}{:02}", trim(mantissa), exp.abs())
    } else {
        trim(&format!("{x:.*}", (5 - exp) as usize))
    }
}

/// `info string toby level <uci> <elo> <l> ...` (`.4f`, every `ANSWER_STEP`).
pub fn curve_line(uci: &str, curve: &[f32]) -> String {
    let mut line = format!("info string toby level {uci}");
    for elo in (GRID_START..=GRID_END).step_by(ANSWER_STEP as usize) {
        let l = curve[((elo - GRID_START) / GRID_STEP) as usize];
        line.push_str(&format!(" {elo} {:.4}", f64::from(l)));
    }
    line
}

/// `info string toby dist <elo> <uci> <p> ...`, most probable first, legal order on a tie.
pub fn dist_line(elo: i64, dist: &[(String, f32)]) -> String {
    let mut order: Vec<&(String, f32)> = dist.iter().collect();
    // Python's `sorted(key=-p)` is stable, so is this sort.
    order.sort_by(|a, b| f64::from(b.1).total_cmp(&f64::from(a.1)));
    let mut line = format!("info string toby dist {elo}");
    for (uci, p) in order {
        line.push_str(&format!(" {uci} {}", format_g6(f64::from(*p))));
    }
    line
}

/// How the values of the end line were found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValuesMode {
    Given,
    Searched { best: i32, played: i32 },
    None,
}

/// `info string toby level end model toby2-level-v1 values ...`.
pub fn end_line(values: ValuesMode) -> String {
    let tail = match values {
        ValuesMode::Given => " values given".to_string(),
        ValuesMode::Searched { best, played } => {
            format!(" values searched best {best} played {played}")
        }
        ValuesMode::None => " values none".to_string(),
    };
    format!("info string toby level end model {LEVEL_MODEL}{tail}")
}

/// The two lines of a refused command.
pub fn error_lines(reason: &str) -> Vec<String> {
    vec![
        format!("info string toby level error {reason}"),
        end_line(ValuesMode::None),
    ]
}

/// Cadence name from the Time Control option (`TC_CADENCE`; Bullet is not one: classical).
pub fn default_cadence(time_control: Cadence) -> &'static str {
    match time_control {
        Cadence::Rapid => "rapid",
        Cadence::Blitz => "blitz",
        Cadence::Classical | Cadence::Bullet => "classical",
    }
}

fn cadence_of(name: &str) -> Option<Cadence> {
    match name {
        "classical" => Some(Cadence::Classical),
        "rapid" => Some(Cadence::Rapid),
        "blitz" => Some(Cadence::Blitz),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// The level graph
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct OnnxMeta {
    sha256: String,
}

#[derive(Deserialize)]
struct LevelMetaFile {
    anchors: Vec<f64>,
    n_anchor: usize,
    n_bins: usize,
    n_ctx: usize,
    loss_bins: Vec<f64>,
    cadences: Vec<String>,
    onnx: OnnxMeta,
}

/// `toby2_level.onnx` and what its meta says (anchors, bins).
pub struct LevelNet {
    graph: Box<dyn Runnable>,
    /// The models folder: what error texts hide.
    dir: PathBuf,
    anchors: Vec<f64>,
    /// `rating_rbf` of the 73 grid ratings, `[73, 12]` flattened.
    grid_rbf: Vec<f32>,
    embedding: usize,
}

impl std::fmt::Debug for LevelNet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LevelNet")
            .field("anchors", &self.anchors)
            .finish_non_exhaustive()
    }
}

/// What the graph answers for one position.
struct GraphOut {
    /// `[K, L]` logits.
    moves: Vec<f32>,
    /// `[K, 8]` log-probabilities of the loss classes.
    loss: Vec<f32>,
}

impl LevelNet {
    /// Reads `toby2_level.onnx`, checks its sha256 against its `.sha256` file
    /// and the meta, and tries it once. `embedding`: width of B's tokens;
    /// `options`: the CPU pool of the `Net` (`Net::run_options`), none on GPU.
    pub fn load(
        dir: &Path,
        device: Device,
        options: &RunOptions,
        embedding: usize,
    ) -> Result<LevelNet, NetError> {
        let text =
            std::fs::read_to_string(dir.join(LEVEL_META_FILE)).map_err(|e| NetError::File {
                file: LEVEL_META_FILE.to_string(),
                reason: e.to_string(),
            })?;
        let meta: LevelMetaFile = serde_json::from_str(&text).map_err(|e| NetError::Meta {
            file: LEVEL_META_FILE.to_string(),
            reason: e.to_string(),
        })?;
        let wrong = |what: &str| NetError::Meta {
            file: LEVEL_META_FILE.to_string(),
            reason: what.to_string(),
        };
        if meta.anchors.is_empty() || meta.anchors.len() != meta.n_anchor {
            return Err(wrong("anchors"));
        }
        if meta.n_bins != N_BINS || meta.loss_bins != LOSS_BINS || meta.n_ctx != N_CTX {
            return Err(wrong("loss bins or context size differ from the port's"));
        }
        if meta.cadences != CADENCES {
            return Err(wrong("cadences"));
        }
        net::check_sha256(dir, LEVEL_FILE, &meta.onnx.sha256)?;
        let runtime = net::runtime(device, dir)?;
        let (a, wide) = (meta.n_anchor, embedding * meta.n_anchor);
        let f = DatumType::F32;
        let graph = net::prepare(
            dir,
            LEVEL_FILE,
            &[
                ("base", f, format!("L,{a}")),
                ("xf", f, format!("L,{wide}")),
                ("xt", f, format!("L,{wide}")),
                ("xm", f, format!("1,{wide}")),
                ("rbf", f, format!("K,{RBF}")),
                ("ctx", f, format!("1,{N_CTX}")),
            ],
            runtime,
            options,
            false,
        )?;
        let grid_rbf = (GRID_START..=GRID_END)
            .step_by(GRID_STEP as usize)
            .flat_map(|elo| encoding::rating_rbf(f64::from(elo)))
            .collect();
        let level = LevelNet {
            graph,
            dir: dir.to_path_buf(),
            anchors: meta.anchors,
            grid_rbf,
            embedding,
        };
        // A wrong graph fails at load, not at the first command.
        let (l, a) = (2, level.anchors.len());
        let w = embedding * a;
        level.run(
            &vec![0.0; l * a],
            &vec![0.0; l * w],
            &vec![0.0; l * w],
            &vec![0.0; w],
            &[0.0; RBF],
            &[0.0; N_CTX],
        )?;
        Ok(level)
    }

    /// The anchor ratings of the model, in the order B's passes are concatenated.
    pub fn anchors(&self) -> &[f64] {
        &self.anchors
    }

    fn run(
        &self,
        base: &[f32],
        xf: &[f32],
        xt: &[f32],
        xm: &[f32],
        rbf: &[f32],
        ctx: &[f32; N_CTX],
    ) -> Result<GraphOut, NetError> {
        let (a, w) = (self.anchors.len(), self.embedding * self.anchors.len());
        let (l, k) = (base.len() / a, rbf.len() / RBF);
        let out = net::run(
            &*self.graph,
            tvec![
                net::tensor(&[l, a], base)?,
                net::tensor(&[l, w], xf)?,
                net::tensor(&[l, w], xt)?,
                net::tensor(&[1, w], xm)?,
                net::tensor(&[k, RBF], rbf)?,
                net::tensor(&[1, N_CTX], ctx)?,
            ],
            &self.dir,
        )?;
        Ok(GraphOut {
            moves: net::floats(&out, 0, k * l)?,
            loss: net::floats(&out, 1, k * N_BINS)?,
        })
    }
}

// ---------------------------------------------------------------------------
// The service
// ---------------------------------------------------------------------------

/// The numbers of `GenService.move` for one move.
#[derive(Clone, Debug)]
pub struct LevelCurve {
    /// Log-likelihood of the move at each rating of the grid.
    pub move_logp: Vec<f32>,
    /// Log-probability of the played move's loss class, when the values are known.
    pub loss: Option<Vec<f32>>,
    /// `move_logp + loss`.
    pub curve: Vec<f32>,
    /// The model's move distribution at the asked rating, legal order.
    pub dist: Option<Vec<(String, f32)>>,
}

/// What B gives for one anchor.
struct Pass {
    base: Vec<f32>,
    tokens_from: Vec<f32>,
    tokens_to: Vec<f32>,
    mean: Vec<f32>,
}

/// Stockfish's values of every legal move of the game's position (its order);
/// `Ok(None)`: stopped.
pub type Search<'a> = &'a (dyn Fn(&Game) -> Result<Option<Values>, String> + Sync);

/// Network B and the level graph.
#[derive(Debug)]
pub struct LevelService {
    net: Arc<Net>,
    level: LevelNet,
}

impl LevelService {
    /// `device` must be the one `net` was loaded with: the graph shares the
    /// `Net`'s run options (its CPU pool), which GPU runs do not have; the
    /// other device would run the level graph on a single thread.
    pub fn load(net: Arc<Net>, dir: &Path, device: Device) -> Result<LevelService, NetError> {
        let level = LevelNet::load(dir, device, net.run_options(), net.meta().embedding)?;
        Ok(LevelService { net, level })
    }

    /// B at mover = opponent = `anchor`, the cadence, over the board, clocks
    /// unknown (`Base.run`), and the entropy of its masked policy.
    fn pass(
        &self,
        planes: &[f32],
        entries: &[MoveEntry],
        anchor: f64,
        cadence: Cadence,
    ) -> Result<(Pass, f64), LevelError> {
        let ctx = Context {
            elo: anchor,
            elo_opp: anchor,
            base: None,
            increment: None,
            clock: None,
            clock_opp: None,
            cadence,
            venue: Venue::Otb,
        };
        let extra = ctx.inputs();
        let tokens = self.net.body(planes, &extra, 1)?;
        // Value inputs masked: zeros then both ratings (the vpath term is the
        // same for every move, no softmax sees it).
        let (fr, summ) = value_features(entries.len(), None, anchor, &extra[..RATINGS]);
        let idx: Vec<i64> = entries.iter().map(|e| e.idx).collect();
        let sqf: Vec<i64> = entries.iter().map(|e| e.sqf).collect();
        let sqt: Vec<i64> = entries.iter().map(|e| e.sqt).collect();
        let out = self.net.policy(&tokens, 0, &idx, &sqf, &sqt, &fr, &summ)?;
        let e = tokens.embedding();
        let data = tokens.data();
        let rows = |squares: &[i64]| -> Vec<f32> {
            squares
                .iter()
                .flat_map(|&s| &data[s as usize * e..(s as usize + 1) * e])
                .copied()
                .collect()
        };
        let mean = (0..e)
            .map(|c| {
                (0..SQUARES)
                    .map(|s| f64::from(data[s * e + c]))
                    .sum::<f64>() as f32
                    / SQUARES as f32
            })
            .collect();
        let lp = log_softmax(&out.logits);
        let entropy = -lp
            .iter()
            .map(|&l| f64::from(l.exp()) * f64::from(l))
            .sum::<f64>();
        Ok((
            Pass {
                tokens_from: rows(&sqf),
                tokens_to: rows(&sqt),
                base: out.logits,
                mean,
            },
            entropy,
        ))
    }

    /// `GenService.move`: the move's curve over the grid, from the position of
    /// `game` before the move. `cadence`: classical, rapid or blitz.
    /// `dist_elo`: also the move distribution at that rating.
    pub fn curve(
        &self,
        game: &Game,
        uci: &str,
        cadence: &str,
        best: Option<i32>,
        played: Option<i32>,
        dist_elo: Option<i64>,
    ) -> Result<LevelCurve, LevelError> {
        let cad =
            cadence_of(cadence).ok_or_else(|| LevelError::Refused(format!("cadence {cadence}")))?;
        let position = game.position();
        let m = uci_move(uci)?;
        let moves = position.legal_moves();
        let Some(j) = moves.iter().position(|&x| x == m) else {
            return refused(format!("illegal move {uci}"));
        };
        let enc = encoding::encode(game, self.net.meta().lc0_input_format);
        let Some(entries) =
            vocab::move_entries(&moves, position.turn(), enc.transform, &enc.planes)
        else {
            return refused("move outside the vocabulary");
        };
        let n = moves.len();
        // `student`: the passes at every anchor, features concatenated; the
        // entropy is the one of the anchor nearest 2000 (the first on a tie).
        let mut passes = Vec::new();
        let (mut entropy, mut nearest) = (0.0, f64::INFINITY);
        for &a in self.level.anchors() {
            let (pass, ent) = self.pass(&enc.planes, &entries, a, cad)?;
            if (a - E_BODY).abs() < nearest {
                nearest = (a - E_BODY).abs();
                entropy = ent;
            }
            passes.push(pass);
        }
        let e = self.net.meta().embedding;
        let mut base = Vec::new();
        let (mut xf, mut xt) = (Vec::new(), Vec::new());
        for l in 0..n {
            base.extend(passes.iter().map(|p| p.base[l]));
            for p in &passes {
                xf.extend_from_slice(&p.tokens_from[l * e..(l + 1) * e]);
                xt.extend_from_slice(&p.tokens_to[l * e..(l + 1) * e]);
            }
        }
        let xm: Vec<f32> = passes.iter().flat_map(|p| p.mean.iter().copied()).collect();
        let bin = loss_bin(best, played);
        // Without values the graph still wants a context; its loss output is not read.
        let ctx = bin.map_or([0.0; N_CTX], |(_, es)| {
            ctx_vec(es, ply(position), cadence, n, entropy)
        });
        let out = self
            .level
            .run(&base, &xf, &xt, &xm, &self.level.grid_rbf, &ctx)?;
        let move_logp: Vec<f32> = (0..GRID_LEN)
            .map(|k| log_softmax(&out.moves[k * n..(k + 1) * n])[j])
            .collect();
        let loss = bin.map(|(b, _)| {
            (0..GRID_LEN)
                .map(|k| out.loss[k * N_BINS + b])
                .collect::<Vec<f32>>()
        });
        let curve = match &loss {
            Some(l) => move_logp.iter().zip(l).map(|(m, l)| m + l).collect(),
            None => move_logp.clone(),
        };
        let dist = match dist_elo {
            None => None,
            Some(elo) => {
                let rbf = encoding::rating_rbf(elo as f64);
                let d = self.level.run(&base, &xf, &xt, &xm, &rbf, &ctx)?;
                let p = log_softmax(&d.moves[..n]);
                Some(
                    moves
                        .iter()
                        .zip(p)
                        .map(|(m, lp)| (m.uci(), lp.exp()))
                        .collect(),
                )
            }
        };
        Ok(LevelCurve {
            move_logp,
            loss,
            curve,
            dist,
        })
    }

    /// `toby_uci.level_move`: the lines to print for one command, the end line
    /// last. Never fails. `default_cadence`: from [`default_cadence`].
    pub fn answer(
        &self,
        game: &Game,
        req: &LevelRequest,
        default_cadence: &str,
        search: Option<Search<'_>>,
    ) -> Vec<String> {
        self.try_answer(game, req, default_cadence, search)
            .unwrap_or_else(|e| error_lines(&e.to_string()))
    }

    fn try_answer(
        &self,
        game: &Game,
        req: &LevelRequest,
        default_cadence: &str,
        search: Option<Search<'_>>,
    ) -> Result<Vec<String>, LevelError> {
        let cadence = req.cadence.as_deref().unwrap_or(default_cadence);
        if cadence_of(cadence).is_none() {
            return refused(format!("cadence {cadence}"));
        }
        // The reference's first test: `parse_uci` takes `e1h1` exactly when that castling is
        // legal. `curve` then looks the raw move up (the reference's `v[u]` and `moves.index`).
        let m = uci_move(&req.uci)?;
        if m.is_null() || game.position().parse_uci(&req.uci).is_err() {
            return refused(format!("illegal move {}", req.uci));
        }
        let (mut best, mut played, mut mode) = (req.best, req.played, ValuesMode::Given);
        if best.is_none() || played.is_none() {
            (best, played, mode) = (None, None, ValuesMode::None);
            if let Some(search) = search {
                let Some(values) = search(game).map_err(LevelError::Refused)? else {
                    return refused("stopped");
                };
                let top = values.iter().map(|v| v.1).max();
                let own = values.iter().find(|v| v.0 == req.uci).map(|v| v.1);
                let (Some(top), Some(own)) = (top, own) else {
                    return refused(format!("'{}'", req.uci));
                };
                best = Some(top);
                played = Some(own);
                mode = ValuesMode::Searched {
                    best: top,
                    played: own,
                };
            }
        }
        let r = self.curve(game, &req.uci, cadence, best, played, req.dist)?;
        let mut lines = vec![curve_line(&req.uci, &r.curve)];
        if let (Some(elo), Some(dist)) = (req.dist, &r.dist) {
            lines.push(dist_line(elo, dist));
        }
        lines.push(end_line(mode));
        Ok(lines)
    }
}

/// Stockfish's pass 1 at `PASS1_NODES` on the position alone: the "searched"
/// values of `toby level`. `Ok(None)`: cancelled.
pub fn search_values(
    engine: &Stockfish,
    game: &Game,
    cancel: &AtomicBool,
) -> Result<Option<Values>, String> {
    let fen = game.position().fen();
    let history: Vec<String> = game.moves().iter().map(|m| m.uci()).collect();
    let n = game.position().legal_moves().len();
    let pos = stockfish::Position {
        fen: &fen,
        history: &history,
    };
    engine
        .pass1(&pos, n, PASS1_NODES, cancel, &mut |_, _| {})
        .map(|r| r.map(|r| r.values))
        .map_err(|e| e.to_string())
}
