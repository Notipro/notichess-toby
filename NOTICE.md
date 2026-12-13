# Notice

notichess-toby is a Rust port of **Toby 2**, the human-move engine of Yosha
Iglesias.

**Toby © Yosha Iglesias, toby.tribychess.org**

- This port is a modified version of Toby (https://github.com/Yosha87/Toby,
  commit `56ccef2b36face1c4db493be337b8ed36c546fef`), translated from Python to
  Rust by the NotiChess contributors. It is not presented as Toby nor as made
  or approved by Yosha Iglesias, and it gives no right to the names "Toby",
  "The Oracle By Yosha" or "Yosha" (additional terms 7(b), 7(c) and 7(e) of
  Toby's NOTICE.md, which this port keeps).
- License: GNU Affero General Public License version 3 (`LICENSE`), with the
  additional terms above.
- Network B (converted, published separately): fine-tuned by Yosha Iglesias
  from the Leela Chess Zero network BT4-1024x15x32h-swa-6147500-policytune-332;
  GPL-3.0 or later.
- Stockfish 19: GPL-3.0, started as a separate program, not included.
- Crates built into the executables: `THIRD-PARTY-NOTICES`.
- Move order and SAN notation: reproduce the behavior of python-chess
  (https://github.com/niklasf/python-chess, GPL-3.0-or-later), which the
  reference uses.
