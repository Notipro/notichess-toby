// SPDX-License-Identifier: AGPL-3.0-only

//! The 4352-move vocabulary and castle_fix (lot 2).
//!
//! The vocabulary is Maia-3's, in the mover's frame (Black's moves mirrored
//! rank-wise): `from * 64 + to` for the 4096 plain moves (a1 = 0), then the
//! promotions `4096 + (from_file * 8 + to_file) * 4 + piece` for q, r, b, n
//! (`toby2._vocab`, `toby2.vidx`). Network B reads lc0's policy grid
//! (`67 * 64` entries) through `grid_index` for the position's transform
//! (`leela_torch.vocab_index`), then `castle_fix`; its per-move head reads the
//! transformed squares of `transformed_squares` (`model.BodyB.sqt`).

use crate::board::{square_file, square_rank, Color, Move, PieceType, Square};
use crate::encoding::{FLIP, MIRROR, TRANSPOSE};

/// Number of moves in the vocabulary.
pub const VOCAB_SIZE: usize = 4352;
const PLAIN: usize = 4096;
const E1G1: usize = 4 * 64 + 6;
const E1C1: usize = 4 * 64 + 2;
/// lc0 writes castling as king takes rook.
const E1H1: i64 = 4 * 64 + 7;
const E1A1: i64 = 4 * 64;

/// Vocabulary index of a move of the side `turn` (`toby2.vidx`), None for a
/// move outside the vocabulary (a promotion that is not seventh to eighth
/// rank in the mover's frame, a promotion to a king or a pawn, the null move).
pub fn vocab_index(m: Move, turn: Color) -> Option<usize> {
    let frame = |sq: Square| if turn == Color::White { sq } else { sq ^ 56 };
    let (from, to) = (frame(m.from), frame(m.to));
    match m.promotion {
        None if !m.is_null() => Some(from as usize * 64 + to as usize),
        None => None,
        Some(piece) => {
            let p = match piece {
                PieceType::Queen => 0,
                PieceType::Rook => 1,
                PieceType::Bishop => 2,
                PieceType::Knight => 3,
                _ => return None,
            };
            (square_rank(from) == 6 && square_rank(to) == 7).then(|| {
                PLAIN + (square_file(from) as usize * 8 + square_file(to) as usize) * 4 + p
            })
        }
    }
}

/// `model.move_squares`: (from, to) of each vocabulary entry, untransformed;
/// promotions read their seventh-rank and eighth-rank squares.
pub fn move_squares(vocab: usize) -> (Square, Square) {
    if vocab < PLAIN {
        ((vocab / 64) as Square, (vocab % 64) as Square)
    } else {
        let j = vocab - PLAIN;
        ((48 + j / 32) as Square, (56 + (j % 32) / 4) as Square)
    }
}

/// `leela_torch._sq_t`: a square under a transform (FLIP files, MIRROR ranks,
/// then TRANSPOSE).
pub fn transform_square(sq: Square, transform: u8) -> Square {
    let (mut r, mut f) = (sq / 8, sq % 8);
    if transform & FLIP != 0 {
        f = 7 - f;
    }
    if transform & MIRROR != 0 {
        r = 7 - r;
    }
    if transform & TRANSPOSE != 0 {
        (r, f) = (f, r);
    }
    r * 8 + f
}

/// `model.BodyB.sqt[transform][vocab]`: the transformed (from, to) squares the
/// per-move head reads (the king's squares for castling).
pub fn transformed_squares(vocab: usize, transform: u8) -> (Square, Square) {
    let (from, to) = move_squares(vocab);
    (
        transform_square(from, transform),
        transform_square(to, transform),
    )
}

/// `leela_torch.vocab_index(transform)[vocab]`: the entry of lc0's policy grid
/// for a vocabulary move. Plain moves `from * 64 + to`; promotions to q, r, b
/// in the three rows after the grid, `4096 + from_file * 24 + to_file * 3 +
/// piece`; a knight promotion reads the plain entry, as lc0.
pub fn grid_index(vocab: usize, transform: u8) -> i64 {
    let (from, to) = transformed_squares(vocab, transform);
    let plain = from as i64 * 64 + to as i64;
    if vocab < PLAIN {
        return plain;
    }
    let p = ((vocab - PLAIN) % 4) as i64;
    if p == 3 {
        plain
    } else {
        PLAIN as i64 + square_file(from) as i64 * 24 + square_file(to) as i64 * 3 + p
    }
}

/// `leela_torch.castle_fix` for one position: plane 5 (our king, step 0) has
/// a bit on e1.
pub fn king_on_e1(planes: &[f32]) -> bool {
    planes[5 * 64 + 4] > 0.5
}

/// `leela_torch.castle_fix`: with our king on e1 (no transform, castling
/// rights forbid any), the vocabulary's e1g1 / e1c1 read lc0's king-takes-rook
/// entries e1h1 / e1a1. The reference applies it whatever the castling rights
/// (a king on d1 flipped to e1 included): kept as it is.
pub fn castle_fix(vocab: usize, grid: i64, king_e1: bool) -> i64 {
    match vocab {
        E1G1 if king_e1 => E1H1,
        E1C1 if king_e1 => E1A1,
        _ => grid,
    }
}

/// The policy-head inputs of one legal move: its vocabulary index, its grid
/// entry after `castle_fix`, its transformed squares.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoveEntry {
    pub vocab: usize,
    pub idx: i64,
    pub sqf: i64,
    pub sqt: i64,
}

/// `idx`, `sqf`, `sqt` of the legal moves, in their order (`toby2.heads`).
/// `planes`: the position's encoding (for `castle_fix`). None if a move is
/// outside the vocabulary (the reference raises).
pub fn move_entries(
    moves: &[Move],
    turn: Color,
    transform: u8,
    planes: &[f32],
) -> Option<Vec<MoveEntry>> {
    let king_e1 = king_on_e1(planes);
    moves
        .iter()
        .map(|&m| {
            let vocab = vocab_index(m, turn)?;
            let (sqf, sqt) = transformed_squares(vocab, transform);
            Some(MoveEntry {
                vocab,
                idx: castle_fix(vocab, grid_index(vocab, transform), king_e1),
                sqf: sqf as i64,
                sqt: sqt as i64,
            })
        })
        .collect()
}
