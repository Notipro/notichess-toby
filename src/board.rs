// SPDX-License-Identifier: AGPL-3.0-only

//! Position, game history, legal moves in python-chess order, SAN (lot 2).
//!
//! The reference engine sees the game through python-chess 1.11.2: the order
//! of its legal moves breaks ties between equal candidates, its SAN is shown
//! and its FEN keys the caches. This module ports the parts of
//! `chess/__init__.py` (python-chess, Niklas Fiekas, GPL-3.0-or-later) that the
//! engine uses, standard chess only, function by function: same bitboards, same
//! generation order (non-pawn pieces from h8 down to a1 with their targets from
//! h8 down, castling h side first, pawn captures, single pushes, double pushes,
//! en passant; king moves first when in check), same handling of odd FENs.
//! Not ported: Chess960, drops, promoted-piece marks (`~` is read and ignored:
//! it only matters for promoted kings, which standard chess has not).

use std::fmt;

/// a1 = 0, b1 = 1, ..., h8 = 63 (python-chess numbering).
pub type Square = u8;
pub type Bitboard = u64;

const ALL: Bitboard = u64::MAX;
const RANK_1: Bitboard = 0xff;
const RANK_8: Bitboard = 0xff << 56;
const FILE_A: Bitboard = 0x0101_0101_0101_0101;
const LIGHT_SQUARES: Bitboard = 0x55aa_55aa_55aa_55aa;
const DARK_SQUARES: Bitboard = 0xaa55_aa55_aa55_aa55;
const E1: Square = 4;
const E8: Square = 60;

pub const STARTING_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BoardError {
    InvalidFen(String),
    InvalidUci(String),
    IllegalMove(String),
    InvalidPositionCommand(String),
}

impl fmt::Display for BoardError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BoardError::InvalidFen(s) => write!(f, "invalid fen: {s}"),
            BoardError::InvalidUci(s) => write!(f, "invalid uci: {s}"),
            BoardError::IllegalMove(s) => write!(f, "illegal move: {s}"),
            BoardError::InvalidPositionCommand(s) => write!(f, "invalid position command: {s}"),
        }
    }
}

impl std::error::Error for BoardError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Color {
    White,
    Black,
}

impl std::ops::Not for Color {
    type Output = Color;
    fn not(self) -> Color {
        match self {
            Color::White => Color::Black,
            Color::Black => Color::White,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum PieceType {
    Pawn = 1,
    Knight,
    Bishop,
    Rook,
    Queen,
    King,
}

impl PieceType {
    /// Lower-case letter, as python-chess `piece_symbol`.
    pub fn symbol(self) -> char {
        b"?pnbrqk"[self as usize] as char
    }

    fn from_symbol(c: char) -> Option<PieceType> {
        Some(match c {
            'p' => PieceType::Pawn,
            'n' => PieceType::Knight,
            'b' => PieceType::Bishop,
            'r' => PieceType::Rook,
            'q' => PieceType::Queen,
            'k' => PieceType::King,
            _ => return None,
        })
    }
}

const fn bb(sq: Square) -> Bitboard {
    debug_assert!(sq < 64, "square off the board");
    1 << sq
}

pub fn square_file(sq: Square) -> u8 {
    sq & 7
}

pub fn square_rank(sq: Square) -> u8 {
    sq >> 3
}

pub fn square_name(sq: Square) -> String {
    format!(
        "{}{}",
        (b'a' + square_file(sq)) as char,
        (b'1' + square_rank(sq)) as char
    )
}

/// `SQUARE_NAMES.index(name)`: lower-case file then rank, nothing else.
pub fn parse_square(name: &str) -> Option<Square> {
    match name.as_bytes() {
        [f @ b'a'..=b'h', r @ b'1'..=b'8'] => Some((r - b'1') * 8 + (f - b'a')),
        _ => None,
    }
}

fn file_bb(file: u8) -> Bitboard {
    FILE_A << file
}

fn rank_bb(rank: u8) -> Bitboard {
    RANK_1 << (8 * rank)
}

/// python-chess `msb`, called only on a non-empty board.
fn msb(b: Bitboard) -> Square {
    63 - b.leading_zeros() as Square
}

/// Squares of `b` from h8 down to a1 (python-chess `scan_reversed`).
fn scan_reversed(mut b: Bitboard) -> impl Iterator<Item = Square> {
    std::iter::from_fn(move || {
        if b == 0 {
            return None;
        }
        let sq = msb(b);
        b ^= bb(sq);
        Some(sq)
    })
}

fn square_distance(a: i32, b: i32) -> i32 {
    ((a & 7) - (b & 7)).abs().max(((a >> 3) - (b >> 3)).abs())
}

/// python-chess `_sliding_attacks`: rays until the edge or the first occupied
/// square; a step that wraps around the board ends the ray.
fn sliding_attacks(sq: Square, occupied: Bitboard, deltas: &[i32]) -> Bitboard {
    let mut attacks = 0;
    for &delta in deltas {
        let mut s = sq as i32;
        loop {
            s += delta;
            if !(0..64).contains(&s) || square_distance(s, s - delta) > 2 {
                break;
            }
            attacks |= 1 << s;
            if occupied & (1 << s) != 0 {
                break;
            }
        }
    }
    attacks
}

fn knight_attacks(sq: Square) -> Bitboard {
    sliding_attacks(sq, ALL, &[17, 15, 10, 6, -17, -15, -10, -6])
}

fn king_attacks(sq: Square) -> Bitboard {
    sliding_attacks(sq, ALL, &[9, 8, 7, 1, -9, -8, -7, -1])
}

/// Squares a pawn of `color` on `sq` attacks.
fn pawn_attacks(color: Color, sq: Square) -> Bitboard {
    match color {
        Color::White => sliding_attacks(sq, ALL, &[7, 9]),
        Color::Black => sliding_attacks(sq, ALL, &[-7, -9]),
    }
}

fn diag_attacks(sq: Square, occupied: Bitboard) -> Bitboard {
    sliding_attacks(sq, occupied, &[-9, -7, 7, 9])
}

fn file_attacks(sq: Square, occupied: Bitboard) -> Bitboard {
    sliding_attacks(sq, occupied, &[-8, 8])
}

fn rank_attacks(sq: Square, occupied: Bitboard) -> Bitboard {
    sliding_attacks(sq, occupied, &[-1, 1])
}

/// The whole line through `a` and `b` (rank, file or diagonal), empty if none.
fn ray(a: Square, b: Square) -> Bitboard {
    let (diag, rank, file) = (diag_attacks(a, 0), rank_attacks(a, 0), file_attacks(a, 0));
    if diag & bb(b) != 0 {
        (diag & diag_attacks(b, 0)) | bb(a) | bb(b)
    } else if rank & bb(b) != 0 {
        rank | bb(a)
    } else if file & bb(b) != 0 {
        file | bb(a)
    } else {
        0
    }
}

/// Squares strictly between `a` and `b` on their line.
fn between(a: Square, b: Square) -> Bitboard {
    let (lo, hi) = (a.min(b), a.max(b));
    let x = ray(a, b) & ((ALL << lo) ^ (ALL << hi));
    x & x.wrapping_sub(1)
}

fn backrank(color: Color) -> Bitboard {
    match color {
        Color::White => RANK_1,
        Color::Black => RANK_8,
    }
}

/// `^(?:-|[KQABCDEFGH]{0,2}[kqabcdefgh]{0,2})\Z` (python-chess).
fn castling_fen_is_valid(s: &str) -> bool {
    if s == "-" {
        return true;
    }
    let upper = s.bytes().take_while(|c| b"KQABCDEFGH".contains(c)).count();
    let lower = &s.as_bytes()[upper..];
    upper <= 2 && lower.len() <= 2 && lower.iter().all(|c| b"kqabcdefgh".contains(c))
}

/// A move as python-chess `Move` (no drops). The null move is a1a1.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Move {
    pub from: Square,
    pub to: Square,
    pub promotion: Option<PieceType>,
}

impl Move {
    pub const NULL: Move = Move {
        from: 0,
        to: 0,
        promotion: None,
    };

    pub fn new(from: Square, to: Square, promotion: Option<PieceType>) -> Move {
        debug_assert!(from < 64 && to < 64, "square off the board");
        Move {
            from,
            to,
            promotion,
        }
    }

    pub fn is_null(self) -> bool {
        self.from == 0 && self.to == 0 && self.promotion.is_none()
    }

    /// python-chess `Move.from_uci`: `0000` is the null move; drops are
    /// refused (python-chess reads them, and every drop is illegal).
    pub fn from_uci(uci: &str) -> Result<Move, BoardError> {
        let invalid = || BoardError::InvalidUci(uci.to_string());
        if uci == "0000" {
            return Ok(Move::NULL);
        }
        if !uci.is_ascii() || !(4..=5).contains(&uci.len()) {
            return Err(invalid());
        }
        let from = parse_square(&uci[0..2]).ok_or_else(invalid)?;
        let to = parse_square(&uci[2..4]).ok_or_else(invalid)?;
        let promotion = match uci[4..].chars().next() {
            None => None,
            Some(c) => Some(PieceType::from_symbol(c).ok_or_else(invalid)?),
        };
        if from == to {
            return Err(invalid());
        }
        Ok(Move::new(from, to, promotion))
    }

    /// python-chess `Move.uci` (castling as the king's two-square move).
    pub fn uci(self) -> String {
        if self.is_null() {
            return "0000".to_string();
        }
        let mut s = square_name(self.from) + &square_name(self.to);
        if let Some(p) = self.promotion {
            s.push(p.symbol());
        }
        s
    }
}

impl fmt::Display for Move {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.uci())
    }
}

/// A position as python-chess `Board` without its move stack.
///
/// `castling_rights` always holds what python-chess `clean_castling_rights`
/// returns: python-chess cleans the rights read from a FEN at the first move
/// and only removes rights afterwards, so cleaning once when reading the FEN
/// gives the same rights at every later position.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Position {
    pawns: Bitboard,
    knights: Bitboard,
    bishops: Bitboard,
    rooks: Bitboard,
    queens: Bitboard,
    kings: Bitboard,
    occupied_co: [Bitboard; 2],
    turn: Color,
    castling_rights: Bitboard,
    ep_square: Option<Square>,
    halfmove_clock: u64,
    fullmove_number: u64,
}

impl Default for Position {
    fn default() -> Position {
        Position::startpos()
    }
}

impl Position {
    pub fn startpos() -> Position {
        Position {
            pawns: 0x00ff_0000_0000_ff00,
            knights: 0x4200_0000_0000_0042,
            bishops: 0x2400_0000_0000_0024,
            rooks: 0x8100_0000_0000_0081,
            queens: 0x0800_0000_0000_0008,
            kings: 0x1000_0000_0000_0010,
            occupied_co: [0xffff, 0xffff_0000_0000_0000],
            turn: Color::White,
            castling_rights: 0x8100_0000_0000_0081,
            ep_square: None,
            halfmove_clock: 0,
            fullmove_number: 1,
        }
    }

    /// python-chess `Board(fen)`: missing fields take their defaults (White,
    /// no castling, no en passant, 0, 1); a full-move number of 0 reads as 1;
    /// the position itself is not checked (no king, pawns on the last rank...).
    /// Counters above `i64::MAX` are refused: python-chess reads them, the
    /// reference then fails on them (`torch.tensor` of the rule-50 counter).
    pub fn from_fen(fen: &str) -> Result<Position, BoardError> {
        let invalid = || BoardError::InvalidFen(fen.to_string());
        let mut parts = fen.split_whitespace();
        let board_part = parts.next().ok_or_else(invalid)?;
        let turn = match parts.next() {
            None | Some("w") => Color::White,
            Some("b") => Color::Black,
            Some(_) => return Err(invalid()),
        };
        let castling = parts.next().unwrap_or("-");
        if !castling_fen_is_valid(castling) {
            return Err(invalid());
        }
        let ep_square = match parts.next() {
            None | Some("-") => None,
            Some(s) => Some(parse_square(s).ok_or_else(invalid)?),
        };
        let counter = |part: Option<&str>, default: u64| -> Result<u64, BoardError> {
            match part {
                None => Ok(default),
                Some(s) => s
                    .parse::<i64>()
                    .ok()
                    .and_then(|v| u64::try_from(v).ok())
                    .ok_or_else(invalid),
            }
        };
        let halfmove_clock = counter(parts.next(), 0)?;
        let fullmove_number = counter(parts.next(), 1)?.max(1);
        if parts.next().is_some() {
            return Err(invalid());
        }
        let mut pos = Position {
            pawns: 0,
            knights: 0,
            bishops: 0,
            rooks: 0,
            queens: 0,
            kings: 0,
            occupied_co: [0, 0],
            turn,
            castling_rights: 0,
            ep_square,
            halfmove_clock,
            fullmove_number,
        };
        pos.set_board_fen(board_part).ok_or_else(invalid)?;
        pos.castling_rights = pos.castling_fen_rights(castling);
        pos.castling_rights = pos.clean_castling_rights();
        Ok(pos)
    }

    fn set_board_fen(&mut self, fen: &str) -> Option<()> {
        let rows: Vec<&str> = fen.split('/').collect();
        if rows.len() != 8 {
            return None;
        }
        for row in &rows {
            let (mut sum, mut digit, mut piece) = (0, false, false);
            for c in row.chars() {
                if ('1'..='8').contains(&c) {
                    if digit {
                        return None;
                    }
                    sum += c as u32 - '0' as u32;
                    (digit, piece) = (true, false);
                } else if c == '~' {
                    if !piece {
                        return None;
                    }
                    (digit, piece) = (false, false);
                } else if c.is_ascii() && PieceType::from_symbol(c.to_ascii_lowercase()).is_some() {
                    sum += 1;
                    (digit, piece) = (false, true);
                } else {
                    return None;
                }
            }
            if sum != 8 {
                return None;
            }
        }
        // 8 rows of 8 squares, checked above: the index stays below 64.
        let mut index: u8 = 0;
        for c in fen.chars() {
            if ('1'..='8').contains(&c) {
                index += c as u8 - b'0';
            } else if let Some(piece) = PieceType::from_symbol(c.to_ascii_lowercase()) {
                let color = if c.is_ascii_uppercase() {
                    Color::White
                } else {
                    Color::Black
                };
                // SQUARES_180: the FEN runs from a8 to h1.
                self.set_piece_at(index ^ 56, piece, color);
                index += 1;
            }
        }
        Some(())
    }

    /// python-chess `_set_castling_fen`: the rook squares the castling field
    /// names (`K` the outermost rook beyond the king, `Q` the outermost on the
    /// other side, a file letter that file), before cleaning.
    fn castling_fen_rights(&self, castling: &str) -> Bitboard {
        if castling == "-" {
            return 0;
        }
        let mut rights = 0;
        for flag in castling.chars() {
            let color = if flag.is_ascii_uppercase() {
                Color::White
            } else {
                Color::Black
            };
            let backrank = backrank(color);
            let rooks = self.occupied_co(color) & self.rooks & backrank;
            let king = self.king(color);
            match flag.to_ascii_lowercase() {
                // lsb(0) is -1 in python-chess: below any king.
                'q' => match king {
                    Some(k) if rooks == 0 || rooks.trailing_zeros() < k as u32 => {
                        rights |= rooks & rooks.wrapping_neg()
                    }
                    _ => rights |= FILE_A & backrank,
                },
                'k' => match king {
                    Some(k) if rooks != 0 && k < msb(rooks) => rights |= bb(msb(rooks)),
                    _ => rights |= file_bb(7) & backrank,
                },
                f => rights |= file_bb(f as u8 - b'a') & backrank,
            }
        }
        rights
    }

    /// python-chess `clean_castling_rights` for standard chess: rooks on a1,
    /// h1, a8, h8 with their king on e1, e8.
    fn clean_castling_rights(&self) -> Bitboard {
        let castling = self.castling_rights & self.rooks;
        let mut white = castling & RANK_1 & self.occupied_co(Color::White) & (bb(0) | bb(7));
        let mut black = castling & RANK_8 & self.occupied_co(Color::Black) & (bb(56) | bb(63));
        if self.occupied_co(Color::White) & self.kings & bb(E1) == 0 {
            white = 0;
        }
        if self.occupied_co(Color::Black) & self.kings & bb(E8) == 0 {
            black = 0;
        }
        white | black
    }

    // ---- accessors

    pub fn turn(&self) -> Color {
        self.turn
    }

    pub fn halfmove_clock(&self) -> u64 {
        self.halfmove_clock
    }

    pub fn fullmove_number(&self) -> u64 {
        self.fullmove_number
    }

    /// The en passant square as python-chess keeps it: set after every double
    /// pawn push, whether a capture is possible or not.
    pub fn ep_square(&self) -> Option<Square> {
        self.ep_square
    }

    /// Rook squares that keep a castling right.
    pub fn castling_rights(&self) -> Bitboard {
        self.castling_rights
    }

    pub fn occupied_co(&self, color: Color) -> Bitboard {
        self.occupied_co[color as usize]
    }

    pub fn occupied(&self) -> Bitboard {
        self.occupied_co[0] | self.occupied_co[1]
    }

    /// Squares of every piece of this type, both colours.
    pub fn pieces_bb(&self, piece: PieceType) -> Bitboard {
        match piece {
            PieceType::Pawn => self.pawns,
            PieceType::Knight => self.knights,
            PieceType::Bishop => self.bishops,
            PieceType::Rook => self.rooks,
            PieceType::Queen => self.queens,
            PieceType::King => self.kings,
        }
    }

    pub fn piece_type_at(&self, sq: Square) -> Option<PieceType> {
        let mask = bb(sq);
        if self.occupied() & mask == 0 {
            return None;
        }
        Some(if self.pawns & mask != 0 {
            PieceType::Pawn
        } else if self.knights & mask != 0 {
            PieceType::Knight
        } else if self.bishops & mask != 0 {
            PieceType::Bishop
        } else if self.rooks & mask != 0 {
            PieceType::Rook
        } else if self.queens & mask != 0 {
            PieceType::Queen
        } else {
            PieceType::King
        })
    }

    pub fn color_at(&self, sq: Square) -> Option<Color> {
        if self.occupied_co(Color::White) & bb(sq) != 0 {
            Some(Color::White)
        } else if self.occupied_co(Color::Black) & bb(sq) != 0 {
            Some(Color::Black)
        } else {
            None
        }
    }

    /// The king of `color` (the highest one if a FEN gives several).
    pub fn king(&self, color: Color) -> Option<Square> {
        let mask = self.occupied_co(color) & self.kings;
        (mask != 0).then(|| msb(mask))
    }

    fn remove_piece_at(&mut self, sq: Square) -> Option<PieceType> {
        let piece = self.piece_type_at(sq)?;
        let mask = bb(sq);
        match piece {
            PieceType::Pawn => self.pawns ^= mask,
            PieceType::Knight => self.knights ^= mask,
            PieceType::Bishop => self.bishops ^= mask,
            PieceType::Rook => self.rooks ^= mask,
            PieceType::Queen => self.queens ^= mask,
            PieceType::King => self.kings ^= mask,
        }
        self.occupied_co[0] &= !mask;
        self.occupied_co[1] &= !mask;
        Some(piece)
    }

    fn set_piece_at(&mut self, sq: Square, piece: PieceType, color: Color) {
        self.remove_piece_at(sq);
        let mask = bb(sq);
        match piece {
            PieceType::Pawn => self.pawns |= mask,
            PieceType::Knight => self.knights |= mask,
            PieceType::Bishop => self.bishops |= mask,
            PieceType::Rook => self.rooks |= mask,
            PieceType::Queen => self.queens |= mask,
            PieceType::King => self.kings |= mask,
        }
        self.occupied_co[color as usize] |= mask;
    }

    // ---- attacks

    fn attacks_mask(&self, sq: Square) -> Bitboard {
        let mask = bb(sq);
        if mask & self.pawns != 0 {
            let color = if mask & self.occupied_co(Color::White) != 0 {
                Color::White
            } else {
                Color::Black
            };
            pawn_attacks(color, sq)
        } else if mask & self.knights != 0 {
            knight_attacks(sq)
        } else if mask & self.kings != 0 {
            king_attacks(sq)
        } else {
            let occupied = self.occupied();
            let mut attacks = 0;
            if mask & (self.bishops | self.queens) != 0 {
                attacks = diag_attacks(sq, occupied);
            }
            if mask & (self.rooks | self.queens) != 0 {
                attacks |= rank_attacks(sq, occupied) | file_attacks(sq, occupied);
            }
            attacks
        }
    }

    /// Pieces of `color` attacking `sq`, sliders blocked by `occupied`.
    fn attackers_with(&self, color: Color, sq: Square, occupied: Bitboard) -> Bitboard {
        let queens_and_rooks = self.queens | self.rooks;
        let queens_and_bishops = self.queens | self.bishops;
        let attackers = (king_attacks(sq) & self.kings)
            | (knight_attacks(sq) & self.knights)
            | (rank_attacks(sq, occupied) & queens_and_rooks)
            | (file_attacks(sq, occupied) & queens_and_rooks)
            | (diag_attacks(sq, occupied) & queens_and_bishops)
            | (pawn_attacks(!color, sq) & self.pawns);
        attackers & self.occupied_co(color)
    }

    /// python-chess `attackers_mask(color, square)`.
    pub fn attackers_mask(&self, color: Color, sq: Square) -> Bitboard {
        self.attackers_with(color, sq, self.occupied())
    }

    fn pin_mask(&self, color: Color, sq: Square) -> Bitboard {
        let Some(king) = self.king(color) else {
            return ALL;
        };
        let square_mask = bb(sq);
        let rq = self.rooks | self.queens;
        let bq = self.bishops | self.queens;
        for (rays, sliders) in [
            (file_attacks(king, 0), rq),
            (rank_attacks(king, 0), rq),
            (diag_attacks(king, 0), bq),
        ] {
            if rays & square_mask != 0 {
                let snipers = rays & sliders & self.occupied_co(!color);
                for sniper in scan_reversed(snipers) {
                    if between(sniper, king) & (self.occupied() | square_mask) == square_mask {
                        return ray(king, sniper);
                    }
                }
                break;
            }
        }
        ALL
    }

    fn checkers_mask(&self) -> Bitboard {
        match self.king(self.turn) {
            None => 0,
            Some(king) => self.attackers_mask(!self.turn, king),
        }
    }

    pub fn is_check(&self) -> bool {
        self.checkers_mask() != 0
    }

    // ---- move generation (python-chess order)

    /// python-chess tests `if self.ep_square:`, so a square on a1 counts as none.
    fn ep_truthy(&self) -> Option<Square> {
        self.ep_square.filter(|&sq| sq != 0)
    }

    fn generate_pseudo_legal_moves(
        &self,
        from_mask: Bitboard,
        to_mask: Bitboard,
        out: &mut Vec<Move>,
    ) {
        let our_pieces = self.occupied_co(self.turn);
        for from in scan_reversed(our_pieces & !self.pawns & from_mask) {
            for to in scan_reversed(self.attacks_mask(from) & !our_pieces & to_mask) {
                out.push(Move::new(from, to, None));
            }
        }
        if from_mask & self.kings != 0 {
            self.generate_castling_moves(from_mask, to_mask, out);
        }
        let pawns = self.pawns & our_pieces & from_mask;
        if pawns == 0 {
            return;
        }
        let pawn_move = |out: &mut Vec<Move>, from: Square, to: Square| {
            if square_rank(to) == 0 || square_rank(to) == 7 {
                for p in [
                    PieceType::Queen,
                    PieceType::Rook,
                    PieceType::Bishop,
                    PieceType::Knight,
                ] {
                    out.push(Move::new(from, to, Some(p)));
                }
            } else {
                out.push(Move::new(from, to, None));
            }
        };
        for from in scan_reversed(pawns) {
            for to in scan_reversed(
                pawn_attacks(self.turn, from) & self.occupied_co(!self.turn) & to_mask,
            ) {
                pawn_move(out, from, to);
            }
        }
        let occupied = self.occupied();
        let (single, double) = match self.turn {
            Color::White => {
                let single = (pawns << 8) & !occupied;
                (
                    single,
                    (single << 8) & !occupied & (rank_bb(2) | rank_bb(3)),
                )
            }
            Color::Black => {
                let single = (pawns >> 8) & !occupied;
                (
                    single,
                    (single >> 8) & !occupied & (rank_bb(5) | rank_bb(4)),
                )
            }
        };
        // Pushes land on ranks 2 to 7 (single) or 3 to 6 (double): the origin
        // square is on the board.
        let origin = |to: Square, n: u8| match self.turn {
            Color::White => to - n,
            Color::Black => to + n,
        };
        for to in scan_reversed(single & to_mask) {
            pawn_move(out, origin(to, 8), to);
        }
        for to in scan_reversed(double & to_mask) {
            out.push(Move::new(origin(to, 16), to, None));
        }
        if self.ep_truthy().is_some() {
            self.generate_pseudo_legal_ep(from_mask, to_mask, out);
        }
    }

    fn generate_pseudo_legal_ep(
        &self,
        from_mask: Bitboard,
        to_mask: Bitboard,
        out: &mut Vec<Move>,
    ) {
        let Some(ep) = self.ep_truthy() else {
            return;
        };
        if bb(ep) & to_mask == 0 || bb(ep) & self.occupied() != 0 {
            return;
        }
        let fifth = match self.turn {
            Color::White => rank_bb(4),
            Color::Black => rank_bb(3),
        };
        let capturers = self.pawns
            & self.occupied_co(self.turn)
            & from_mask
            & pawn_attacks(!self.turn, ep)
            & fifth;
        for from in scan_reversed(capturers) {
            out.push(Move::new(from, ep, None));
        }
    }

    fn attacked_for_king(&self, path: Bitboard, occupied: Bitboard) -> bool {
        scan_reversed(path).any(|sq| self.attackers_with(!self.turn, sq, occupied) != 0)
    }

    fn generate_castling_moves(&self, from_mask: Bitboard, to_mask: Bitboard, out: &mut Vec<Move>) {
        let backrank = backrank(self.turn);
        let mut king = self.occupied_co(self.turn) & self.kings & backrank & from_mask;
        king &= king.wrapping_neg();
        if king == 0 {
            return;
        }
        let occupied = self.occupied();
        let (bb_c, bb_d, bb_f, bb_g) = (
            file_bb(2) & backrank,
            file_bb(3) & backrank,
            file_bb(5) & backrank,
            file_bb(6) & backrank,
        );
        for candidate in scan_reversed(self.castling_rights & backrank & to_mask) {
            let rook = bb(candidate);
            let a_side = rook < king;
            let (king_to, rook_to) = if a_side { (bb_c, bb_d) } else { (bb_g, bb_f) };
            let king_path = between(msb(king), msb(king_to));
            let rook_path = between(candidate, msb(rook_to));
            let blocked =
                (occupied ^ king ^ rook) & (king_path | rook_path | king_to | rook_to) != 0;
            if !(blocked
                || self.attacked_for_king(king_path | king, occupied ^ king)
                || self.attacked_for_king(king_to, occupied ^ king ^ rook ^ rook_to))
            {
                out.push(self.castling_to_standard(Move::new(msb(king), candidate, None)));
            }
        }
    }

    /// python-chess `_from_chess960` in standard chess: king takes own rook
    /// from e1 / e8 becomes the king's two-square move.
    fn castling_to_standard(&self, m: Move) -> Move {
        if m.promotion.is_none() {
            for (king, (rook_h, to_h), (rook_a, to_a)) in
                [(E1, (7, 6), (0, 2)), (E8, (63, 62), (56, 58))]
            {
                if m.from == king && self.kings & bb(king) != 0 {
                    if m.to == rook_h {
                        return Move::new(king, to_h, None);
                    }
                    if m.to == rook_a {
                        return Move::new(king, to_a, None);
                    }
                    return m;
                }
            }
        }
        m
    }

    /// python-chess `_to_chess960`: the king's two-square move from e1 / e8
    /// becomes king takes rook (and loses any promotion letter).
    fn castling_to_rook(&self, m: Move) -> Move {
        for (king, (to_h, rook_h), (to_a, rook_a)) in
            [(E1, (6, 7), (2, 0)), (E8, (62, 63), (58, 56))]
        {
            if m.from == king && self.kings & bb(king) != 0 {
                if m.to == to_h && self.rooks & bb(to_h) == 0 {
                    return Move::new(king, rook_h, None);
                }
                if m.to == to_a && self.rooks & bb(to_a) == 0 {
                    return Move::new(king, rook_a, None);
                }
                return m;
            }
        }
        m
    }

    fn slider_blockers(&self, king: Square) -> Bitboard {
        let rq = self.rooks | self.queens;
        let bq = self.bishops | self.queens;
        let snipers = (rank_attacks(king, 0) & rq)
            | (file_attacks(king, 0) & rq)
            | (diag_attacks(king, 0) & bq);
        let mut blockers = 0;
        for sniper in scan_reversed(snipers & self.occupied_co(!self.turn)) {
            let b = between(king, sniper) & self.occupied();
            if b != 0 && bb(msb(b)) == b {
                blockers |= b;
            }
        }
        blockers & self.occupied_co(self.turn)
    }

    fn is_en_passant(&self, m: Move) -> bool {
        self.ep_square == Some(m.to)
            && self.pawns & bb(m.from) != 0
            && matches!((m.to as i32 - m.from as i32).abs(), 7 | 9)
            && self.occupied() & bb(m.to) == 0
    }

    fn is_castling(&self, m: Move) -> bool {
        if self.kings & bb(m.from) != 0 {
            let diff = square_file(m.from) as i32 - square_file(m.to) as i32;
            return diff.abs() > 1 || self.rooks & self.occupied_co(self.turn) & bb(m.to) != 0;
        }
        false
    }

    /// Only called on en passant captures, which python-chess generates from
    /// a fifth-rank pawn: the en passant square is on the sixth (third) rank.
    fn ep_skewered(&self, king: Square, capturer: Square) -> bool {
        let Some(ep) = self.ep_square else {
            return false;
        };
        let last_double = match self.turn {
            Color::White => ep - 8,
            Color::Black => ep + 8,
        };
        let occupancy = (self.occupied() & !bb(last_double) & !bb(capturer)) | bb(ep);
        let them = self.occupied_co(!self.turn);
        rank_attacks(king, occupancy) & them & (self.rooks | self.queens) != 0
            || diag_attacks(king, occupancy) & them & (self.bishops | self.queens) != 0
    }

    fn is_safe(&self, king: Square, blockers: Bitboard, m: Move) -> bool {
        if m.from == king {
            self.is_castling(m) || self.attackers_mask(!self.turn, m.to) == 0
        } else if self.is_en_passant(m) {
            self.pin_mask(self.turn, m.from) & bb(m.to) != 0 && !self.ep_skewered(king, m.from)
        } else {
            blockers & bb(m.from) == 0 || ray(m.from, m.to) & bb(king) != 0
        }
    }

    fn generate_evasions(
        &self,
        king: Square,
        checkers: Bitboard,
        from_mask: Bitboard,
        to_mask: Bitboard,
        out: &mut Vec<Move>,
    ) {
        let sliders = checkers & (self.bishops | self.rooks | self.queens);
        let mut attacked = 0;
        for checker in scan_reversed(sliders) {
            attacked |= ray(king, checker) & !bb(checker);
        }
        if bb(king) & from_mask != 0 {
            let targets = king_attacks(king) & !self.occupied_co(self.turn) & !attacked & to_mask;
            for to in scan_reversed(targets) {
                out.push(Move::new(king, to, None));
            }
        }
        let checker = msb(checkers);
        if bb(checker) == checkers {
            let target = between(king, checker) | checkers;
            self.generate_pseudo_legal_moves(!self.kings & from_mask, target & to_mask, out);
            if let Some(ep) = self.ep_truthy() {
                if bb(ep) & target == 0 {
                    let last_double = match self.turn {
                        Color::White => ep as i32 - 8,
                        Color::Black => ep as i32 + 8,
                    };
                    if last_double == checker as i32 {
                        self.generate_pseudo_legal_ep(from_mask, to_mask, out);
                    }
                }
            }
        }
    }

    fn generate_legal_moves(&self, from_mask: Bitboard, to_mask: Bitboard) -> Vec<Move> {
        let mut moves = Vec::new();
        let king_mask = self.kings & self.occupied_co(self.turn);
        if king_mask == 0 {
            self.generate_pseudo_legal_moves(from_mask, to_mask, &mut moves);
            return moves;
        }
        let king = msb(king_mask);
        let blockers = self.slider_blockers(king);
        let checkers = self.attackers_mask(!self.turn, king);
        if checkers != 0 {
            self.generate_evasions(king, checkers, from_mask, to_mask, &mut moves);
        } else {
            self.generate_pseudo_legal_moves(from_mask, to_mask, &mut moves);
        }
        moves.retain(|&m| self.is_safe(king, blockers, m));
        moves
    }

    /// Legal moves in python-chess `board.legal_moves` order.
    pub fn legal_moves(&self) -> Vec<Move> {
        self.generate_legal_moves(ALL, ALL)
    }

    /// A move among the generated ones, as `legal_moves` writes it: castling is the
    /// king's two-square move. `e1h1` is not accepted here; `parse_uci` converts it.
    pub fn is_legal(&self, m: Move) -> bool {
        self.legal_moves().contains(&m)
    }

    fn is_into_check(&self, m: Move) -> bool {
        let Some(king) = self.king(self.turn) else {
            return false;
        };
        let checkers = self.attackers_mask(!self.turn, king);
        if checkers != 0 {
            let mut evasions = Vec::new();
            self.generate_evasions(king, checkers, bb(m.from), bb(m.to), &mut evasions);
            if !evasions.contains(&m) {
                return true;
            }
        }
        !self.is_safe(king, self.slider_blockers(king), m)
    }

    /// An en passant capture is legal now (python-chess `has_legal_en_passant`).
    pub fn has_legal_en_passant(&self) -> bool {
        let mut moves = Vec::new();
        self.generate_pseudo_legal_ep(ALL, ALL, &mut moves);
        moves.into_iter().any(|m| !self.is_into_check(m))
    }

    pub fn is_checkmate(&self) -> bool {
        self.is_check() && self.legal_moves().is_empty()
    }

    pub fn is_stalemate(&self) -> bool {
        !self.is_check() && self.legal_moves().is_empty()
    }

    fn has_insufficient_material(&self, color: Color) -> bool {
        let ours = self.occupied_co(color);
        if ours & (self.pawns | self.rooks | self.queens) != 0 {
            return false;
        }
        if ours & self.knights != 0 {
            return ours.count_ones() <= 2
                && self.occupied_co(!color) & !self.kings & !self.queens == 0;
        }
        if ours & self.bishops != 0 {
            let same_color = self.bishops & DARK_SQUARES == 0 || self.bishops & LIGHT_SQUARES == 0;
            return same_color && self.pawns == 0 && self.knights == 0;
        }
        true
    }

    pub fn is_insufficient_material(&self) -> bool {
        self.has_insufficient_material(Color::White) && self.has_insufficient_material(Color::Black)
    }

    // ---- moves

    /// python-chess `parse_uci`: syntax, castling also written king takes
    /// rook (`e1h1`), legality. The null move `0000` is accepted as it is.
    pub fn parse_uci(&self, uci: &str) -> Result<Move, BoardError> {
        let m = Move::from_uci(uci)?;
        if m.is_null() {
            return Ok(m);
        }
        let m = self.castling_to_standard(self.castling_to_rook(m));
        if !self.is_legal(m) {
            return Err(BoardError::IllegalMove(uci.to_string()));
        }
        Ok(m)
    }

    fn is_zeroing(&self, m: Move) -> bool {
        let touched = bb(m.from) ^ bb(m.to);
        touched & self.pawns != 0 || touched & self.occupied_co(!self.turn) != 0
    }

    /// python-chess `push` without the move stack. The move must be legal (or
    /// null), as `legal_moves` or `parse_uci` give it; checked in debug builds
    /// only.
    pub fn push(&mut self, m: Move) {
        debug_assert!(
            m.is_null() || self.is_legal(m),
            "push of an illegal move {m}"
        );
        let m = self.castling_to_rook(m);
        let ep_square = self.ep_square.take();
        self.halfmove_clock = self.halfmove_clock.saturating_add(1);
        if self.turn == Color::Black {
            self.fullmove_number = self.fullmove_number.saturating_add(1);
        }
        if m.is_null() {
            self.turn = !self.turn;
            return;
        }
        if self.is_zeroing(m) {
            self.halfmove_clock = 0;
        }
        let (from_bb, to_bb) = (bb(m.from), bb(m.to));
        let Some(mut piece) = self.remove_piece_at(m.from) else {
            // python-chess asserts here: an empty origin square is a caller bug.
            self.turn = !self.turn;
            return;
        };
        let captured = self.piece_type_at(m.to);
        self.castling_rights &= !to_bb & !from_bb;
        if piece == PieceType::King {
            self.castling_rights &= !backrank(self.turn);
        } else if captured == Some(PieceType::King) {
            if self.turn == Color::White && square_rank(m.to) == 7 {
                self.castling_rights &= !RANK_8;
            } else if self.turn == Color::Black && square_rank(m.to) == 0 {
                self.castling_rights &= !RANK_1;
            }
        }
        if piece == PieceType::Pawn {
            let diff = m.to as i32 - m.from as i32;
            if diff == 16 && square_rank(m.from) == 1 {
                self.ep_square = Some(m.from + 8);
            } else if diff == -16 && square_rank(m.from) == 6 {
                self.ep_square = Some(m.from - 8);
            } else if Some(m.to) == ep_square && matches!(diff.abs(), 7 | 9) && captured.is_none() {
                // The captured pawn stands behind the en passant square.
                let behind = match self.turn {
                    Color::White => m.to - 8,
                    Color::Black => m.to + 8,
                };
                self.remove_piece_at(behind);
            }
        }
        if let Some(p) = m.promotion {
            piece = p;
        }
        if piece == PieceType::King && self.occupied_co(self.turn) & to_bb != 0 {
            let a_side = square_file(m.to) < square_file(m.from);
            self.remove_piece_at(m.from);
            self.remove_piece_at(m.to);
            let base = if self.turn == Color::White { 0 } else { 56 };
            let (king_to, rook_to) = if a_side { (2, 3) } else { (6, 5) };
            self.set_piece_at(base + king_to, PieceType::King, self.turn);
            self.set_piece_at(base + rook_to, PieceType::Rook, self.turn);
        } else {
            self.set_piece_at(m.to, piece, self.turn);
        }
        self.turn = !self.turn;
    }

    /// python-chess `san`: disambiguation by file, then rank, then both;
    /// `x`, `=Q`, `O-O`, `O-O-O`, then `+` or `#`. The null move is `--`.
    /// The move must be legal (checked in debug builds only).
    pub fn san(&self, m: Move) -> String {
        debug_assert!(
            m.is_null() || self.is_legal(m),
            "san of an illegal move {m}"
        );
        let san = self.san_without_suffix(m);
        if m.is_null() {
            return san;
        }
        let mut after = self.clone();
        after.push(m);
        if after.is_checkmate() {
            san + "#"
        } else if after.is_check() {
            san + "+"
        } else {
            san
        }
    }

    fn san_without_suffix(&self, m: Move) -> String {
        if m.is_null() {
            return "--".to_string();
        }
        if self.is_castling(m) {
            return if square_file(m.to) < square_file(m.from) {
                "O-O-O".to_string()
            } else {
                "O-O".to_string()
            };
        }
        let Some(piece) = self.piece_type_at(m.from) else {
            return m.uci();
        };
        let capture = bb(m.to) & self.occupied_co(!self.turn) != 0 || self.is_en_passant(m);
        let file_char = |sq: Square| (b'a' + square_file(sq)) as char;
        let mut san = String::new();
        if piece == PieceType::Pawn {
            if capture {
                san.push(file_char(m.from));
            }
        } else {
            san.push(piece.symbol().to_ascii_uppercase());
            let from_mask = self.pieces_bb(piece) & self.occupied_co(self.turn) & !bb(m.from);
            let others = self
                .generate_legal_moves(from_mask, bb(m.to))
                .iter()
                .fold(0, |acc, c| acc | bb(c.from));
            if others != 0 {
                let row = others & file_bb(square_file(m.from)) != 0;
                let column = others & rank_bb(square_rank(m.from)) != 0 || !row;
                if column {
                    san.push(file_char(m.from));
                }
                if row {
                    san.push((b'1' + square_rank(m.from)) as char);
                }
            }
        }
        if capture {
            san.push('x');
        }
        san += &square_name(m.to);
        if let Some(p) = m.promotion {
            san.push('=');
            san.push(p.symbol().to_ascii_uppercase());
        }
        san
    }

    // ---- FEN

    pub fn board_fen(&self) -> String {
        let mut out = String::new();
        let mut empty = 0;
        for i in 0..64u8 {
            let sq = i ^ 56;
            match self.piece_type_at(sq) {
                None => empty += 1,
                Some(piece) => {
                    if empty > 0 {
                        out += &empty.to_string();
                        empty = 0;
                    }
                    let c = piece.symbol();
                    out.push(if self.color_at(sq) == Some(Color::White) {
                        c.to_ascii_uppercase()
                    } else {
                        c
                    });
                }
            }
            if square_file(sq) == 7 {
                if empty > 0 {
                    out += &empty.to_string();
                    empty = 0;
                }
                if sq != 7 {
                    out.push('/');
                }
            }
        }
        out
    }

    /// python-chess `castling_xfen`.
    fn castling_xfen(&self) -> String {
        let mut out = String::new();
        for color in [Color::White, Color::Black] {
            let Some(king) = self.king(color) else {
                continue;
            };
            let backrank = backrank(color);
            for rook in scan_reversed(self.castling_rights & backrank) {
                let a_side = square_file(rook) < square_file(king);
                let others = self.occupied_co(color) & self.rooks & backrank & !bb(rook);
                let mut ch = if scan_reversed(others)
                    .any(|o| (square_file(o) < square_file(rook)) == a_side)
                {
                    (b'a' + square_file(rook)) as char
                } else if a_side {
                    'q'
                } else {
                    'k'
                };
                if color == Color::White {
                    ch = ch.to_ascii_uppercase();
                }
                out.push(ch);
            }
        }
        if out.is_empty() {
            out.push('-');
        }
        out
    }

    /// python-chess `board.fen()`: the en passant square only when a legal
    /// capture exists.
    pub fn fen(&self) -> String {
        let ep = match self.ep_square {
            Some(sq) if self.has_legal_en_passant() => square_name(sq),
            _ => "-".to_string(),
        };
        format!(
            "{} {} {} {} {} {}",
            self.board_fen(),
            if self.turn == Color::White { "w" } else { "b" },
            self.castling_xfen(),
            ep,
            self.halfmove_clock,
            self.fullmove_number
        )
    }

    /// python-chess `is_irreversible`.
    fn is_irreversible(&self, m: Move) -> bool {
        let touched = bb(m.from) ^ bb(m.to);
        let cr = self.castling_rights;
        let reduces = touched & cr != 0
            || (cr & RANK_1 != 0 && touched & self.kings & self.occupied_co(Color::White) != 0)
            || (cr & RANK_8 != 0 && touched & self.kings & self.occupied_co(Color::Black) != 0);
        self.is_zeroing(m) || reduces || self.has_legal_en_passant()
    }

    /// python-chess `_transposition_key`: pieces, side to move, castling
    /// rights, en passant square when a capture is legal.
    fn transposition_key(&self) -> (Position, Option<Square>) {
        let ep = if self.has_legal_en_passant() {
            self.ep_square
        } else {
            None
        };
        let mut p = self.clone();
        p.ep_square = None;
        p.halfmove_clock = 0;
        p.fullmove_number = 0;
        (p, ep)
    }
}

/// A game: its root position and the moves played from it, as python-chess
/// `Board` with its move stack (the GUI's `position ... moves ...`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Game {
    /// Root first, current last: one more than `moves`.
    positions: Vec<Position>,
    moves: Vec<Move>,
}

impl Game {
    pub fn new(root: Position) -> Game {
        Game {
            positions: vec![root],
            moves: Vec::new(),
        }
    }

    /// Arguments of the UCI `position` command, read as the reference
    /// `setpos`: `startpos [moves ...]` or `fen <fen> [moves ...]`. The moves
    /// are played up to the first invalid or illegal one, the rest is ignored.
    /// Errors: neither `startpos` nor `fen`, or a FEN python-chess refuses.
    pub fn from_position_command(args: &str) -> Result<Game, BoardError> {
        let tokens: Vec<&str> = args.split_whitespace().collect();
        let (root, rest) = match tokens.first() {
            Some(&"startpos") => (Position::startpos(), &tokens[1..]),
            Some(&"fen") => {
                let end = tokens
                    .iter()
                    .position(|&t| t == "moves")
                    .unwrap_or(tokens.len());
                (
                    Position::from_fen(&tokens[1..end].join(" "))?,
                    &tokens[end..],
                )
            }
            _ => return Err(BoardError::InvalidPositionCommand(args.to_string())),
        };
        let mut game = Game::new(root);
        if rest.first() == Some(&"moves") {
            for uci in &rest[1..] {
                if game.push_uci(uci).is_err() {
                    break;
                }
            }
        }
        Ok(game)
    }

    pub fn root(&self) -> &Position {
        &self.positions[0]
    }

    /// The current position.
    pub fn position(&self) -> &Position {
        &self.positions[self.moves.len()]
    }

    /// Every position from the root, current last.
    pub fn positions(&self) -> &[Position] {
        &self.positions
    }

    /// The moves from the root, as python-chess `move_stack`.
    pub fn moves(&self) -> &[Move] {
        &self.moves
    }

    /// Plays a legal (or null) move, unchecked.
    pub fn push(&mut self, m: Move) {
        let before = self.position();
        // python-chess stacks the move written as the king's two-square move.
        let stacked = before.castling_to_standard(before.castling_to_rook(m));
        let mut next = before.clone();
        next.push(m);
        self.moves.push(stacked);
        self.positions.push(next);
    }

    /// python-chess `push_uci`.
    pub fn push_uci(&mut self, uci: &str) -> Result<Move, BoardError> {
        let m = self.position().parse_uci(uci)?;
        self.push(m);
        Ok(m)
    }

    /// python-chess `is_repetition(count)`: the current position occurred
    /// `count` times since the last irreversible move.
    pub fn is_repetition(&self, mut count: usize) -> bool {
        let current = self.position();
        let occupied = current.occupied();
        let maybe = 1 + self.positions[..self.moves.len()]
            .iter()
            .filter(|p| p.occupied() == occupied)
            .count();
        if maybe < count {
            return false;
        }
        let key = current.transposition_key();
        let mut idx = self.moves.len();
        loop {
            if count <= 1 {
                return true;
            }
            if idx < count - 1 {
                return false;
            }
            idx -= 1;
            let before = &self.positions[idx];
            if before.is_irreversible(self.moves[idx]) {
                return false;
            }
            if before.transposition_key() == key {
                count -= 1;
            }
        }
    }

    /// python-chess `is_game_over()` without claimed draws: checkmate,
    /// insufficient material, stalemate, 75-move rule, fivefold repetition.
    pub fn is_game_over(&self) -> bool {
        let p = self.position();
        p.legal_moves().is_empty()
            || p.is_insufficient_material()
            || p.halfmove_clock >= 150
            || self.is_repetition(5)
    }
}
