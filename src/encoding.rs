// SPDX-License-Identifier: AGPL-3.0-only

//! lc0 history, transforms, the 112 input planes and the 36 context inputs (lot 2).
//!
//! Port of `leela_torch.lc0_history`, `choose_transform`, `lc0_planes`,
//! `planes_tensor` (lc0's encoder as the reference rewrote it) and of the
//! context inputs (`model.rating_rbf`, `encode.side_inputs`), computed in f32
//! with torch's own operations: the planes and the side inputs are the
//! reference's to the bit, the rating RBFs within one ulp (`rating_rbf`).
//!
//! Kept from the reference although lc0 differs: from a FEN alone the seven
//! history steps stay at zero (the loop stops at the root, lc0 would repeat
//! the root); the en passant flag only needs a pawn of the side to move
//! attacking the passed square (pins ignored); the vocabulary transposes
//! squares on the a1-h8 diagonal (`vocab::transform_square`) while the planes
//! are transposed on a8-h1 (`transpose_bits`, lc0's).

use crate::board::{square_file, Bitboard, Color, Game, Move, PieceType, Position};

/// lc0 input formats (`meta.lc0_input_format` of the network).
pub const CLASSICAL: u32 = 1;
pub const CASTLING_PLANE: u32 = 2;
pub const CANON: u32 = 3;
pub const CANON_HECTO: u32 = 4;
pub const CANON_HECTO_ARM: u32 = 132;
pub const CANON_V2: u32 = 5;
pub const CANON_V2_ARM: u32 = 133;

/// Transform bits: FLIP files, MIRROR ranks, TRANSPOSE the board.
pub const FLIP: u8 = 1;
pub const MIRROR: u8 = 2;
pub const TRANSPOSE: u8 = 4;

/// Planes of the network input, each 8 x 8 (rank, file).
pub const PLANES: usize = 112;
/// Context inputs: two rating RBFs then the side inputs.
pub const CONTEXT: usize = 36;
const AUX: usize = 104;
const MASKS: usize = AUX + 5;
const HISTORY: usize = 8;
const ALL: Bitboard = u64::MAX;

fn rev_bits_in_bytes(v: Bitboard) -> Bitboard {
    v.reverse_bits().swap_bytes()
}

fn rev_bytes(v: Bitboard) -> Bitboard {
    v.swap_bytes()
}

fn transpose_bits(mut v: Bitboard) -> Bitboard {
    v = ((v & 0xAA00_AA00_AA00_AA00) >> 9)
        | ((v & 0x0055_0055_0055_0055) << 9)
        | (v & 0x55AA_55AA_55AA_55AA);
    v = ((v & 0xCCCC_0000_CCCC_0000) >> 18)
        | ((v & 0x0000_3333_0000_3333) << 18)
        | (v & 0x3333_CCCC_3333_CCCC);
    ((v & 0xF0F0_F0F0_0000_0000) >> 36)
        | ((v & 0x0000_0000_0F0F_0F0F) << 36)
        | (v & 0x0F0F_0F0F_F0F0_F0F0)
}

fn apply_transform(mut v: Bitboard, t: u8) -> Bitboard {
    if t & FLIP != 0 {
        v = rev_bits_in_bytes(v);
    }
    if t & MIRROR != 0 {
        v = rev_bytes(v);
    }
    if t & TRANSPOSE != 0 {
        v = transpose_bits(v);
    }
    v
}

fn is_canonical(fmt: u32) -> bool {
    fmt >= CANON
}

/// One position of the history in lc0's terms (`leela_torch.Pos`): masks in
/// the frame of its own side to move (ranks mirrored for Black).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HistoryEntry {
    pub ours: Bitboard,
    pub theirs: Bitboard,
    pub pawns: Bitboard,
    pub knights: Bitboard,
    pub bishops: Bitboard,
    pub rooks: Bitboard,
    pub queens: Bitboard,
    pub kings: Bitboard,
    /// We O-O-O, we O-O, they O-O-O, they O-O.
    pub castle: [bool; 4],
    /// File of the en passant flag (lc0's rule, see the module doc).
    pub ep: Option<u8>,
    pub r50: u64,
    pub black: bool,
    /// `PositionHistory::ComputeLastMoveRepetitions`.
    pub reps: u32,
}

impl HistoryEntry {
    fn new(p: &Position, ep: Option<u8>) -> HistoryEntry {
        let black = p.turn() == Color::Black;
        let f = |v: Bitboard| if black { rev_bytes(v) } else { v };
        let c = p.castling_rights();
        let (wq, wk, bq, bk) = (
            c & 1 != 0,
            c & (1 << 7) != 0,
            c & (1 << 56) != 0,
            c & (1 << 63) != 0,
        );
        HistoryEntry {
            ours: f(p.occupied_co(p.turn())),
            theirs: f(p.occupied_co(!p.turn())),
            pawns: f(p.pieces_bb(PieceType::Pawn)),
            knights: f(p.pieces_bb(PieceType::Knight)),
            bishops: f(p.pieces_bb(PieceType::Bishop)),
            rooks: f(p.pieces_bb(PieceType::Rook)),
            queens: f(p.pieces_bb(PieceType::Queen)),
            kings: f(p.pieces_bb(PieceType::King)),
            castle: if black {
                [bq, bk, wq, wk]
            } else {
                [wq, wk, bq, bk]
            },
            ep,
            r50: p.halfmove_clock(),
            black,
            reps: 0,
        }
    }

    /// Everything but the rule-50 counter and the repetitions.
    fn same_key(&self, o: &HistoryEntry) -> bool {
        (
            self.ours,
            self.theirs,
            self.pawns,
            self.knights,
            self.bishops,
            self.rooks,
            self.queens,
            self.kings,
        ) == (
            o.ours, o.theirs, o.pawns, o.knights, o.bishops, o.rooks, o.queens, o.kings,
        ) && (self.castle, self.ep, self.black) == (o.castle, o.ep, o.black)
    }
}

/// `leela_torch.lc0_history`: the root of the game and every position after
/// it, current last.
pub fn lc0_history(game: &Game) -> Vec<HistoryEntry> {
    let positions = game.positions();
    let root = &positions[0];
    // The reference rebuilds the root from its FEN, which keeps the en
    // passant square only when a capture is legal.
    let ep0 = match root.ep_square() {
        Some(sq) if root.has_legal_en_passant() => Some(square_file(sq)),
        _ => None,
    };
    let mut out = vec![HistoryEntry::new(root, ep0)];
    for (i, &m) in game.moves().iter().enumerate() {
        let (before, after) = (&positions[i], &positions[i + 1]);
        let mut p = HistoryEntry::new(after, lc0_ep(before, m, after));
        if p.r50 >= 4 {
            let mut k = out.len() as isize - 4;
            while k >= 0 {
                let q = &out[k as usize];
                if q.same_key(&p) {
                    p.reps = 1 + q.reps;
                    break;
                }
                if q.r50 < 2 {
                    break;
                }
                k -= 2;
            }
        }
        out.push(p);
    }
    out
}

/// lc0's en passant flag after `m`: a double pawn push past a square that a
/// pawn of the side now to move attacks.
fn lc0_ep(before: &Position, m: Move, after: &Position) -> Option<u8> {
    let double =
        before.piece_type_at(m.from) == Some(PieceType::Pawn) && m.from.abs_diff(m.to) == 16;
    if !double {
        return None;
    }
    let passed = (m.from + m.to) / 2;
    let us = after.turn();
    let attackers =
        after.attackers_mask(us, passed) & after.pieces_bb(PieceType::Pawn) & after.occupied_co(us);
    (attackers != 0).then(|| square_file(m.to))
}

/// `leela_torch.choose_transform` (canonical formats).
pub fn choose_transform(p: &HistoryEntry) -> u8 {
    if p.castle.iter().any(|&c| c) {
        return 0;
    }
    let mut our_king = p.kings & p.ours;
    let mut t = 0;
    if our_king & 0x0F0F_0F0F_0F0F_0F0F != 0 {
        t |= FLIP;
        our_king = rev_bits_in_bytes(our_king);
    }
    if p.pawns != 0 {
        return t;
    }
    if our_king & 0xFFFF_FFFF_0000_0000 != 0 {
        t |= MIRROR;
        our_king = rev_bytes(our_king);
    }
    if our_king & 0xE0C0_8000 != 0 {
        t |= TRANSPOSE;
    } else if our_king & 0x1020_4080 != 0 {
        for b in [
            p.ours | p.theirs,
            p.ours,
            p.kings,
            p.queens,
            p.rooks,
            p.knights,
            p.bishops,
        ] {
            let mut v = b;
            if t & FLIP != 0 {
                v = rev_bits_in_bytes(v);
            }
            if t & MIRROR != 0 {
                v = rev_bytes(v);
            }
            let alt = transpose_bits(v);
            if v < alt {
                return t;
            }
            if v > alt {
                return t | TRANSPOSE;
            }
        }
    }
    t
}

/// `leela_torch.lc0_planes`: masks of planes 0 to 108, the rule-50 counter and
/// the transform of the last position of `hist`.
fn lc0_masks(hist: &[HistoryEntry], fmt: u32) -> ([Bitboard; MASKS], u64, u8) {
    let mut m = [0; MASKS];
    let Some(cur) = hist.last() else {
        return (m, 0, 0);
    };
    let canon = is_canonical(fmt);
    let t = if canon { choose_transform(cur) } else { 0 };
    if fmt == CLASSICAL {
        for (k, &right) in cur.castle.iter().enumerate() {
            if right {
                m[AUX + k] = ALL;
            }
        }
    } else {
        let [we000, we00, th000, th00] = cur.castle;
        m[AUX] = u64::from(we000) | (u64::from(th000) << 56);
        m[AUX + 1] = (u64::from(we00) << 7) | (u64::from(th00) << 63);
    }
    if canon {
        m[AUX + 4] = cur.ep.map_or(0, |f| 1 << (56 + f));
    } else if cur.black {
        m[AUX + 4] = ALL;
    }
    let skip_non_repeats = fmt == CANON_V2 || fmt == CANON_V2_ARM;
    let swapped = [cur.castle[2], cur.castle[3], cur.castle[0], cur.castle[1]];
    let n = hist.len() - 1;
    let (mut i, mut idx) = (0, n as isize);
    while i < HISTORY {
        if idx < 0 {
            break; // FillEmptyHistory::FEN_ONLY from the start position
        }
        let p = &hist[idx as usize];
        let same_side = p.black == cur.black;
        let castle_now = if same_side { cur.castle } else { swapped };
        if canon && p.castle != castle_now {
            break;
        }
        if canon && idx as usize != n && p.ep.is_some() {
            break;
        }
        if skip_non_repeats && p.reps == 0 && i > 0 {
            if p.r50 == 0 {
                break;
            }
            idx -= 1;
            continue;
        }
        // lc0 mirrors the history boards into the current side's frame.
        let mir = |v: Bitboard| if same_side { v } else { rev_bytes(v) };
        let (ours, theirs) = if same_side {
            (p.ours, p.theirs)
        } else {
            (p.theirs, p.ours)
        };
        let (ours, theirs) = (mir(ours), mir(theirs));
        let pieces = [p.pawns, p.knights, p.bishops, p.rooks, p.queens, p.kings].map(mir);
        let base = i * 13;
        for (k, &pc) in pieces.iter().enumerate() {
            m[base + k] = ours & pc;
            m[base + 6 + k] = theirs & pc;
        }
        if p.reps >= 1 {
            m[base + 12] = ALL;
        }
        i += 1;
        idx -= 1;
        if canon && p.r50 == 0 {
            break;
        }
    }
    if t != 0 {
        for v in m.iter_mut() {
            if *v != 0 && *v != ALL {
                *v = apply_transform(*v, t);
            }
        }
    }
    (m, cur.r50, t)
}

/// Network input of a position.
#[derive(Clone, Debug, PartialEq)]
pub struct Encoded {
    /// `[112 * 64]`, index `plane * 64 + square` (a1 = 0): the reference's
    /// `(112, 8, 8)` tensor flattened.
    pub planes: Vec<f32>,
    pub transform: u8,
}

/// `lc0_planes` then `planes_tensor` on a history (current last). Plane 109:
/// rule-50 plies (/ 100 in the hectoplies formats); 110: Black to move
/// (armageddon formats); 111: ones.
pub fn planes(hist: &[HistoryEntry], fmt: u32) -> Encoded {
    let (masks, r50, transform) = lc0_masks(hist, fmt);
    let black = hist.last().is_some_and(|p| p.black);
    let mut planes = vec![0.0f32; PLANES * 64];
    for (k, &mask) in masks.iter().enumerate() {
        for sq in 0..64 {
            if (mask >> sq) & 1 != 0 {
                planes[k * 64 + sq] = 1.0;
            }
        }
    }
    let hecto = matches!(fmt, CANON_HECTO | CANON_HECTO_ARM | CANON_V2 | CANON_V2_ARM);
    let r = if hecto {
        r50 as f32 / 100.0
    } else {
        r50 as f32
    };
    let arm = if matches!(fmt, CANON_HECTO_ARM | CANON_V2_ARM) && black {
        1.0
    } else {
        0.0
    };
    for (plane, value) in [(MASKS, r), (MASKS + 1, arm), (MASKS + 2, 1.0)] {
        planes[plane * 64..(plane + 1) * 64].fill(value);
    }
    Encoded { planes, transform }
}

/// The network input of the game's current position (`toby2.encode`).
pub fn encode(game: &Game, fmt: u32) -> Encoded {
    planes(&lc0_history(game), fmt)
}

// ---- context inputs

/// Cadence, with the training indices (`toby2.CADENCES`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cadence {
    Bullet,
    Blitz,
    Rapid,
    Classical,
}

/// Where the game is played (`toby2.VENUES`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Venue {
    Online,
    Otb,
}

/// What body B reads besides the board, for the side to move.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Context {
    /// Strength (FIDE equivalent) of the side to move.
    pub elo: f64,
    /// Strength of its opponent.
    pub elo_opp: f64,
    /// Seconds; None = unknown, the reference's masked (NaN) path.
    pub base: Option<f64>,
    pub increment: Option<f64>,
    /// The mover's clock, then the opponent's.
    pub clock: Option<f64>,
    pub clock_opp: Option<f64>,
    pub cadence: Cadence,
    pub venue: Venue,
}

impl Context {
    /// `Toby2Net.extra`: `[rbf(elo), rbf(elo_opp), side inputs]`.
    pub fn inputs(&self) -> [f32; CONTEXT] {
        let mut out = [0.0; CONTEXT];
        out[..12].copy_from_slice(&rating_rbf(self.elo));
        out[12..24].copy_from_slice(&rating_rbf(self.elo_opp));
        out[24..].copy_from_slice(&side_inputs(self));
        out
    }

    /// The context of the positions after a move (`t2_side(child=True)` and
    /// `child_wdl`): the other side moves, ratings and clocks swap.
    pub fn child(&self) -> Context {
        Context {
            elo: self.elo_opp,
            elo_opp: self.elo,
            clock: self.clock_opp,
            clock_opp: self.clock,
            ..*self
        }
    }
}

/// `model.RBF_C`: `torch.linspace(600, 2900, 12)` in f32, as torch computes it
/// (from the start up to the middle, from the end beyond).
fn rbf_centre(k: usize) -> f32 {
    let (start, end) = (600.0f32, 2900.0f32);
    let step = (end - start) / 11.0;
    if k < 6 {
        start + step * k as f32
    } else {
        end - step * (11 - k) as f32
    }
}

/// `model.rating_rbf`: `exp(-((E - c) / 250)^2)` for the 12 centres, in f32.
/// torch takes this exponential from MKL (`vmsExp`, high accuracy), closed
/// source: the f64 exponential rounded to f32 stands for it and differs by
/// one ulp on a few percent of the values (docs/CONTRACT.md tolerance 1e-6);
/// SLEEF's `expf`, measured too, differs more often.
pub fn rating_rbf(elo: f64) -> [f32; 12] {
    let e = elo as f32;
    std::array::from_fn(|k| {
        let d = (e - rbf_centre(k)) / 250.0;
        f64::from(-(d * d)).exp() as f32
    })
}

/// `math.log(121.0)` and `math.log(61.0)` as torch divides by them (f32).
const LN_121: f32 = 4.795_790_545_596_741_f64 as f32;
const LN_61: f32 = 4.110_873_864_173_311_f64 as f32;
const SIDE_SCALE: f32 = 10.0;

/// `encode.side_inputs` (scale 10): clock known, f(base), g(increment),
/// f(clock), f(opponent's clock), share of the base left, cadence one-hot,
/// venue one-hot; f(s) = log1p(max(s, 0) / 60) / ln 121, g(s) = log1p(s) /
/// ln 61; unknown values give 0. As torch: a value is read as f32 (beyond
/// its range: an infinity), NaN counts as unknown (`isnan`), ±inf as
/// ±`f32::MAX` (`nan_to_num`).
pub fn side_inputs(c: &Context) -> [f32; 12] {
    let g = |v: Option<f64>| {
        v.map(|x| x as f32)
            .filter(|x| !x.is_nan())
            .map(|x| x.clamp(-f32::MAX, f32::MAX))
    };
    let (base, inc, clk, clko) = (g(c.base), g(c.increment), g(c.clock), g(c.clock_opp));
    let f = |s: f32| log1p_sleef(s.max(0.0) / 60.0) / LN_121;
    let mut cols = [0.0f32; 12];
    if let (Some(clk), Some(clko)) = (clk, clko) {
        cols[0] = 1.0;
        cols[3] = f(clk);
        cols[4] = f(clko);
        if let Some(base) = base {
            cols[5] = (clk / base.max(1.0)).min(2.0);
        }
    }
    if let Some(base) = base {
        cols[1] = f(base);
    }
    if let Some(inc) = inc {
        cols[2] = log1p_sleef(inc) / LN_61;
    }
    cols[6 + c.cadence as usize] = 1.0;
    cols[10 + c.venue as usize] = 1.0;
    cols.map(|v| v * SIDE_SCALE)
}

/// SLEEF 3.6 `xlog1pf` (1.0 ulp, FMA build): what torch 2.4 computes for
/// `log1p` on f32 tensors on x86-64 (`Sleef_log1pf8_u10`, AVX2, or its AVX-512
/// twin, equal on these inputs). Ported operation by operation, every fused
/// multiply-add kept fused, so the result is SLEEF's to the bit.
pub fn log1p_sleef(d: f32) -> f32 {
    type Df = (f32, f32);
    // Double-float helpers of SLEEF's df.h (ENABLE_FMA_SP).
    let df_add_ff = |x: f32, y: f32| -> Df {
        let s = x + y;
        (s, (x - s) + y)
    };
    let df_add_dd = |x: Df, y: Df| -> Df {
        let s = x.0 + y.0;
        (s, (((x.0 - s) + y.0) + x.1) + y.1)
    };
    let df_add_df = |x: Df, y: f32| -> Df {
        let s = x.0 + y;
        (s, ((x.0 - s) + y) + x.1)
    };
    let df_mul_df = |x: Df, y: f32| -> Df {
        let s = x.0 * y;
        (s, x.1.mul_add(y, x.0.mul_add(y, -s)))
    };
    let df_div = |n: Df, d: Df| -> Df {
        let t = 1.0 / d.0;
        let s = n.0 * t;
        let u = t.mul_add(n.0, -s);
        let v = (-d.1).mul_add(t, (-d.0).mul_add(t, 1.0));
        (s, s.mul_add(v, n.1.mul_add(t, u)))
    };

    let mut dp1 = d + 1.0;
    let tiny = dp1 < f32::MIN_POSITIVE;
    if tiny {
        dp1 *= (1u64 << 32) as f32 * (1u64 << 32) as f32;
    }
    // vilogb2k: the biased exponent field, unbiased.
    let mut e = (((dp1 * (1.0f32 / 0.75f32)).to_bits() >> 23) & 0xff) as i32 - 0x7f;
    // vldexp3(1, -e): 2^-e by adding to the exponent field.
    let t = f32::from_bits(1.0f32.to_bits().wrapping_add(((-e) << 23) as u32));
    let m = d.mul_add(t, t - 1.0);
    if tiny {
        e -= 64;
    }
    // SLEEF's literals, written as the f32 values they round to: ln 2 as
    // 0.69314718246459960938 - 1.904654323148236017e-9, then the polynomial
    // 0.3027294874, 0.3996108174, 0.6666694880.
    let s = df_mul_df((std::f32::consts::LN_2, -1.904_654_2e-9), e as f32);
    let x = df_div((m, 0.0), df_add_ff(2.0, m));
    let x2 = x.0 * x.0;
    let mut t = 0.302_729_5f32;
    t = t.mul_add(x2, 0.399_610_82);
    t = t.mul_add(x2, 0.666_669_5);
    let s = df_add_dd(s, (x.0 * 2.0, x.1 * 2.0));
    let s = df_add_df(s, x2 * x.0 * t);
    let r = s.0 + s.1;
    if d > 1e38 {
        f32::INFINITY
    } else if -1.0 > d || d.is_nan() {
        f32::NAN
    } else if d == -1.0 {
        f32::NEG_INFINITY
    } else if d == 0.0 && d.is_sign_negative() {
        -0.0
    } else {
        r
    }
}
