// SPDX-License-Identifier: AGPL-3.0-only

//! Output formats of a block of moves: Standard, ChessBase, Nibbler, Full.
//!
//! Port of `toby_uci.emit`. The reference keeps its display state in globals
//! (`EV_LAST`, `T2_SHOWN`, `LISTED`); [`Shown`] holds the same state for one
//! search. Every number is formatted as Python formats it (`round` is
//! `round_half_even`, `:.2f` is Rust's `{:.2}`). The lines are returned, never
//! written: the caller sends them.

use std::collections::{HashMap, HashSet};

use crate::board::{Move, Position};
use crate::math::{q_to_cp, round_half_even};

/// Moves the search evaluates (`SF_EVAL_MOVES`): no more are listed before an evaluation.
pub const EVAL_MOVES: usize = 12;
/// Probability below which a move is not listed (unless evaluated, or Nibbler listed it).
const LIST_MIN: f64 = 0.001;
/// Moves of the `info string Toby:` summary line.
const SUMMARY_MOVES: usize = 6;
/// Nodes of a Nibbler line (lc0's visit count scale).
const NIBBLER_NODES: u64 = 100_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Display {
    ChessBase,
    Nibbler,
    Standard,
    Full,
}

impl Display {
    /// In the order the option lists them.
    pub const ALL: [Display; 4] = [
        Display::ChessBase,
        Display::Nibbler,
        Display::Standard,
        Display::Full,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Display::ChessBase => "ChessBase",
            Display::Nibbler => "Nibbler",
            Display::Standard => "Standard",
            Display::Full => "Full",
        }
    }

    pub fn from_name(name: &str) -> Option<Display> {
        Display::ALL.into_iter().find(|d| d.name() == name)
    }
}

/// The options a block reads.
#[derive(Clone, Copy, Debug)]
pub struct DisplayOptions {
    pub display: Display,
    /// MultiPV as the reference reads it: any integer (a negative one slices from the end).
    pub multipv: i64,
    pub show_wdl: bool,
}

/// One block of a search.
pub struct Block<'a> {
    /// 1 (provisional), 2 or 3 (final).
    pub stage: u8,
    pub provisional: bool,
    /// Probability of each legal move, legal order.
    pub dist: &'a [(String, f64)],
    /// B's masked probabilities (Nibbler's `P`); a move not in it shows its own.
    pub prior: &'a [(String, f64)],
    /// Evaluations (W - L, D) this block gives or renews.
    pub evals: &'a [(String, (f64, f64))],
    /// The position's (W - L, D).
    pub root_eval: Option<(f64, f64)>,
    pub nodes: u64,
    /// Milliseconds since the search began.
    pub elapsed_ms: u64,
}

/// What stays from block to block within a search.
#[derive(Clone, Debug, Default)]
pub struct Shown {
    /// Last evaluation of each move (`EV_LAST`).
    ev_last: HashMap<String, (f64, f64)>,
    /// Moves Toby 2 evaluated: all listed, also below 0.1 % (`T2_SHOWN`).
    shown: HashSet<String>,
    /// Moves already listed to Nibbler (`LISTED`).
    listed: HashSet<String>,
    /// Human Lines (the port's own): a move's line, the move then its likely
    /// replies, written as its pv.
    lines: HashMap<String, Vec<String>>,
    /// The moves the last block listed, in probability order.
    last: Vec<String>,
}

/// Python's `seq[:n]`, `n` negative included.
pub fn head<T>(items: Vec<T>, n: i64) -> Vec<T> {
    let len = items.len();
    let keep = if n >= 0 {
        usize::try_from(n).unwrap_or(usize::MAX).min(len)
    } else {
        len.saturating_sub(usize::try_from(n.unsigned_abs()).unwrap_or(usize::MAX))
    };
    items.into_iter().take(keep).collect()
}

/// (W, D, L) per mille and the expected score of (W - L, D).
fn wdl(wl: f64, d: f64) -> (i64, i64, i64, f64) {
    let (w, l) = ((1.0 - d + wl) / 2.0, (1.0 - d - wl) / 2.0);
    (
        round_half_even(1000.0 * w),
        round_half_even(1000.0 * d),
        round_half_even(1000.0 * l),
        w + d / 2.0,
    )
}

/// `<w> <d> <l>` in per mille.
pub fn wdl_text(wl: f64, d: f64) -> String {
    let (w, d, l, _) = wdl(wl, d);
    format!("{w} {d} {l}")
}

type Row<'a> = (&'a String, f64);
/// A move, its probability, its (W - L, D) when evaluated.
type Scored<'a> = (&'a String, f64, Option<(f64, f64)>);

impl Shown {
    /// Runs a block that must leave no Nibbler list behind (the provisional
    /// one: the final block is then the one the reference prints).
    pub fn without_trace<R>(&mut self, f: impl FnOnce(&mut Shown) -> R) -> R {
        let saved = self.listed.clone();
        let r = f(self);
        self.listed = saved;
        r
    }

    /// Moves evaluated by the search: they are all listed.
    pub fn show_all<'a>(&mut self, moves: impl IntoIterator<Item = &'a String>) {
        self.shown.extend(moves.into_iter().cloned());
    }

    /// Human Lines: each (move, line) replaces the move's line; a line starts
    /// with its move.
    pub fn set_lines(&mut self, lines: impl IntoIterator<Item = (String, Vec<String>)>) {
        self.lines.extend(lines);
    }

    /// The line of `u`: the move alone without one.
    pub fn line(&self, u: &str) -> Vec<String> {
        self.lines
            .get(u)
            .cloned()
            .unwrap_or_else(|| vec![u.to_string()])
    }

    /// The moves the last block listed, in probability order.
    pub fn last_moves(&self) -> &[String] {
        &self.last
    }

    /// The pv of `u`'s line: `u` alone without Human Lines.
    fn pv(&self, u: &str) -> String {
        self.lines
            .get(u)
            .map_or_else(|| u.to_string(), |l| l.join(" "))
    }

    /// The lines of a block (`emit`).
    pub fn emit(&mut self, pos: &Position, o: &DisplayOptions, b: &Block<'_>) -> Vec<String> {
        let fmt = o.display;
        self.ev_last
            .extend(b.evals.iter().map(|(u, v)| (u.clone(), *v)));
        let mut sorted: Vec<Row> = b.dist.iter().map(|(u, p)| (u, *p)).collect();
        sorted.sort_by(|a, c| c.1.total_cmp(&a.1)); // stable: legal order on a tie
        let mut keep: Vec<Row> = sorted
            .iter()
            .copied()
            .filter(|(u, p)| {
                *p >= LIST_MIN
                    || self.shown.contains(*u)
                    || (fmt == Display::Nibbler && self.listed.contains(*u))
            })
            .collect();
        if keep.is_empty() {
            keep = sorted.iter().copied().take(1).collect();
        }
        if fmt == Display::Nibbler {
            self.listed.extend(keep.iter().map(|(u, _)| (*u).clone()));
        }
        // Nibbler sends its own MultiPV: ignored, every move above 0.1 % is shown.
        let mut items = if fmt == Display::Nibbler {
            keep.clone()
        } else {
            head(keep.clone(), o.multipv)
        };
        // Only the moves the search evaluated are listed; before any evaluation,
        // at most as many as it will evaluate.
        if self.ev_last.is_empty() {
            items.truncate(EVAL_MOVES);
        } else {
            items.retain(|(u, _)| self.ev_last.contains_key(*u));
        }
        if items.is_empty() {
            items = keep.iter().copied().take(1).collect();
        }
        self.last = items.iter().map(|(u, _)| (*u).clone()).collect();
        let listed: HashSet<&String> = items.iter().map(|(u, _)| *u).collect();
        let rest: f64 = b
            .dist
            .iter()
            .filter(|(u, _)| !listed.contains(u))
            .map(|(_, p)| p)
            .sum();
        let legal = pos.legal_moves().len();
        let others = format!(
            "info string toby others {:.4} {}",
            rest.max(0.0),
            legal.saturating_sub(listed.len())
        );
        let ms = b.elapsed_ms.max(1);
        let secs = (ms as f64 / 1000.0).max(0.001);
        // The depth is only a progress marker. ChessBase draws no line below 10.
        let depth = match (fmt == Display::ChessBase, b.stage) {
            (true, 1) => 10,
            (true, 2) => 13,
            (false, 1) => 6,
            (false, 2) => 10,
            _ => 16,
        };
        let nps = |nodes: u64| (nodes as f64 / secs) as i64;
        let san = |u: &str| match Move::from_uci(u) {
            Ok(m) => pos.san(m),
            Err(_) => u.to_string(),
        };
        let prior: HashMap<&str, f64> = b.prior.iter().map(|(u, p)| (u.as_str(), *p)).collect();
        let ev = |u: &str| self.ev_last.get(u).copied();
        let mut out = Vec::new();
        match fmt {
            Display::Nibbler => {
                // Like lc0: least visited move first (Nibbler reads the list backwards).
                for (k, (u, p)) in items.iter().enumerate().rev() {
                    let (wl, d) = ev(u).unwrap_or((0.0, 0.0));
                    let pr = prior.get(u.as_str()).copied().unwrap_or(*p);
                    out.push(format!(
                        "info string {u:<5} ({:<4}) N: {:7} (+ 0) (P: {:5.2}%) (WL: {wl:8.5}) (D: {d:5.3}) (M:  60.0) (Q: {wl:8.5}) (U: 0.01000) (S: {:8.5}) (V: {wl:7.4})",
                        k + 1,
                        round_half_even(p * NIBBLER_NODES as f64),
                        100.0 * pr,
                        wl + 0.01,
                    ));
                }
                let (wl, d) = b.root_eval.unwrap_or((0.0, 0.0));
                out.push(format!(
                    "info string node  (  1) N: {NIBBLER_NODES:7} (+ 0) (P:  0.00%) (WL: {wl:8.5}) (D: {d:5.3}) (M:  60.0) (Q: {wl:8.5}) (V: {wl:7.4})"
                ));
                // Classic MultiPV lines with wdl: Nibbler reads each move's WDL there.
                for (k, (u, _)) in items.iter().enumerate() {
                    let Some((wl, d)) = ev(u) else { continue };
                    out.push(format!(
                        "info depth {depth} seldepth {depth} multipv {} score cp {} wdl {} nodes {NIBBLER_NODES} nps {} time {ms} pv {}",
                        k + 1,
                        q_to_cp(wl),
                        wdl_text(wl, d),
                        nps(NIBBLER_NODES),
                        self.pv(u),
                    ));
                }
            }
            Display::Full => {
                out.push(format!(
                    "info string toby begin stage {} final {} moves {} model network",
                    b.stage,
                    i32::from(!b.provisional),
                    items.len()
                ));
                for (k, (u, p)) in items.iter().enumerate() {
                    let (evs, cp, wdl_s) = match ev(u) {
                        Some((wl, d)) => {
                            let (_, _, _, es) = wdl(wl, d);
                            (
                                format!("wdl {} es {es:.4}", wdl_text(wl, d)),
                                q_to_cp(wl),
                                format!(" wdl {}", wdl_text(wl, d)),
                            )
                        }
                        None => ("wdl - - - es -".to_string(), 0, String::new()),
                    };
                    out.push(format!(
                        "info string toby move {u} san {} prob {p:.5} maia {:.5} {evs}",
                        san(u),
                        prior.get(u.as_str()).copied().unwrap_or(0.0),
                    ));
                    out.push(format!(
                        "info depth {depth} seldepth {depth} multipv {} score cp {cp}{wdl_s} nodes {} nps {} time {ms} pv {}",
                        k + 1,
                        b.nodes,
                        nps(b.nodes),
                        self.pv(u),
                    ));
                }
                if let Some((wl, d)) = b.root_eval {
                    let (_, _, _, es) = wdl(wl, d);
                    out.push(format!(
                        "info string toby position wdl {} es {es:.4}",
                        wdl_text(wl, d)
                    ));
                }
                out.push(others.clone());
                out.push(format!(
                    "info string toby end stage {} final {}",
                    b.stage,
                    i32::from(!b.provisional)
                ));
            }
            Display::Standard | Display::ChessBase => {
                let mut rows: Vec<Scored> = items.iter().map(|(u, p)| (*u, *p, ev(u))).collect();
                if fmt == Display::Standard {
                    // Best evaluation first; a move without one sorts last (-9), as in the reference.
                    rows.sort_by(|a, c| {
                        let key = |r: &Scored| -r.2.map_or(-9.0, |v| v.0);
                        key(a).total_cmp(&key(c))
                    });
                }
                for (k, (u, p, v)) in rows.iter().enumerate() {
                    // ChessBase's score column carries the move probability (%).
                    let cp = match v {
                        Some((wl, _)) if fmt != Display::ChessBase => q_to_cp(*wl),
                        _ => round_half_even(100.0 * p),
                    };
                    let w = match v {
                        Some((wl, d)) if o.show_wdl => format!(" wdl {}", wdl_text(*wl, *d)),
                        _ => String::new(),
                    };
                    out.push(format!(
                        "info depth {depth} seldepth {depth} multipv {} score cp {cp}{w} nodes {} nps {} time {ms} pv {}",
                        k + 1,
                        b.nodes,
                        nps(b.nodes),
                        self.pv(u),
                    ));
                }
            }
        }
        if fmt != Display::Full {
            out.push(others);
        }
        let text: Vec<String> = items
            .iter()
            .take(SUMMARY_MOVES)
            .map(|(u, p)| format!("{} {:.1}%", san(u), 100.0 * p))
            .collect();
        let note = if b.provisional { " (provisional)" } else { "" };
        out.push(format!("info string Toby{note}: {}", text.join(" ")));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_is_the_pv_of_its_move_in_every_display() {
        let pos = Position::startpos();
        let dist = vec![("e2e4".to_string(), 0.6), ("d2d4".to_string(), 0.4)];
        let evals = vec![
            ("e2e4".to_string(), (0.1, 0.5)),
            ("d2d4".to_string(), (0.0, 0.6)),
        ];
        let block = Block {
            stage: 3,
            provisional: false,
            dist: &dist,
            prior: &dist,
            evals: &evals,
            root_eval: Some((0.05, 0.5)),
            nodes: 1,
            elapsed_ms: 1,
        };
        for display in Display::ALL {
            let o = DisplayOptions {
                display,
                multipv: 500,
                show_wdl: true,
            };
            let mut shown = Shown::default();
            let line = vec!["e2e4".to_string(), "e7e5".to_string()];
            shown.set_lines([("e2e4".to_string(), line)]);
            let out = shown.emit(&pos, &o, &block);
            let pvs: Vec<&str> = out
                .iter()
                .filter(|l| l.starts_with("info depth"))
                .filter_map(|l| l.split_once(" pv ").map(|(_, pv)| pv))
                .collect();
            assert_eq!(pvs.len(), 2, "{display:?}: {out:#?}");
            assert!(pvs.contains(&"e2e4 e7e5"), "{display:?}: {out:#?}");
            assert!(pvs.contains(&"d2d4"), "{display:?}: {out:#?}");
            assert_eq!(shown.last_moves(), ["e2e4", "d2d4"], "{display:?}");
        }
    }
}
