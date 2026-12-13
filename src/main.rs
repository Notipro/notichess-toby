// SPDX-License-Identifier: AGPL-3.0-only

//! notichess-toby: Toby 2 behind UCI. Stdout is the UCI channel; logs go to stderr.

fn main() {
    notichess_toby::uci::run_stdio();
}
