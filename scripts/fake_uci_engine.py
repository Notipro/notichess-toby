# Copyright (C) 2026 NotiChess contributors
# SPDX-License-Identifier: AGPL-3.0-only
"""A fake Toby-shaped UCI engine, only for `bench.py --self-test`: the same lines as the real ones (rating line,
provisional block, final line, `deepened`, `bestmove`) after fixed delays. `go infinite` waits for `stop`."""
import argparse
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--delay", type=float, default=0.02)
ap.add_argument("--load", type=float, default=0.05)
ap.add_argument("--deepen", type=float, default=0.02)
a = ap.parse_args()
deepening = False


def out(s):
    print(s, flush=True)


for line in sys.stdin:
    t = line.split()
    if not t:
        continue
    if t[0] == "uci":
        out("id name fake")
        out("uciok")
    elif t[0] == "setoption" and "Deepening" in line:
        deepening = line.split()[-1] == "true"
    elif t[0] == "isready":
        time.sleep(a.load)
        out("readyok")
    elif t[0] == "go":
        out("info string Toby 2: rating 0 (FIDE) -> strength E = 1500; time control Classical")
        time.sleep(a.delay / 4)
        out("info depth 1 score cp 10 nodes 1 pv e2e4")
        out("info string Toby (provisional): e4 50.0%")
        time.sleep(a.delay)
        out("info string Toby: e4 50.0% d4 50.0%")
        if "infinite" in t:
            if deepening:
                time.sleep(a.deepen)
                out("info string toby deepened")
            for nxt in sys.stdin:
                if nxt.split()[:1] == ["stop"]:
                    break
        out("bestmove " + ("e2e4" if len(line) % 2 else "d2d4"))
    elif t[0] == "quit":
        break
