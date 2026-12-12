// Copyright (C) 2026 NotiChess contributors
// Port of Toby 2, Copyright (C) 2026 Yosha Iglesias (toby.tribychess.org)
// SPDX-License-Identifier: AGPL-3.0-only

//! Rust port of Toby 2, the human-move engine of Yosha Iglesias.
//!
//! Each module mirrors one part of the Python engine (commit 56ccef2 of
//! https://github.com/Yosha87/Toby) and must give the same results. The
//! contract between modules, the ONNX graphs and the reference fixtures is
//! written in docs/CONTRACT.md.

pub mod board;
pub mod display;
pub mod dump;
pub mod encoding;
pub mod level;
pub mod math;
pub mod net;
pub mod rating;
pub mod search;
pub mod stockfish;
pub mod uci;
pub mod vocab;
