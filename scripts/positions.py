# Copyright (C) 2026 NotiChess contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""Case sets of the reference fixtures (docs/CONTRACT.md): `e2e`, `limits`, `net`, and the
`toby level` commands of `e2e` and `limits`.

    python3 scripts/positions.py --out fixtures/inputs   # <set>/cases.jsonl, <set>/level_cases.jsonl

golden.py calls build() itself; this command line only shows the sets. Deterministic: one
seed, the public game files pinned by sha256 (downloaded on first use into the cache), the
hand-made cases written below. Only positions and moves are kept from the games (no names).

A case: id, root_fen, moves (UCI from the root), options (every option golden.py resets, by
exact UCI name, values as sent), go (the arguments after `go`), tags (how it was drawn).
`script` (limits only): raw UCI lines sent instead of options / position / go.
"""

import argparse
import ctypes
import ctypes.util
import hashlib
import io
import json
import random
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import chess
import chess.pgn

SEED = 20261212
USER_AGENT = "notichess-toby-fixtures"   # TWIC refuses Python's default agent
GAMES_PER_SOURCE = 4000
N_E2E, N_NET, N_E2E_LEVEL, E2E_LEVEL_BATCHES = 2000, 5000, 950, 10

SOURCES = [
    {"name": "lichess-2013-01", "venue": "online", "packing": "zst",
     "url": "https://database.lichess.org/standard/lichess_db_standard_rated_2013-01.pgn.zst",
     "file": "lichess_db_standard_rated_2013-01.pgn.zst", "size": 17761302,
     "sha256": "aa40b3671fa3cf1072eb182892cd90b0e1e003a4a5943492f64b77e7f3fd1635",
     "license": "CC0 (database.lichess.org)"},
    {"name": "twic-1500", "venue": "otb", "packing": "zip", "member": "twic1500.pgn",
     "url": "https://theweekinchess.com/zips/twic1500g.zip", "file": "twic1500g.zip", "size": 2222039,
     "sha256": "498d5c32251ab44dc6e8c53722859b6417bd7be3f2ef4f44bcad835c15b363df",
     "license": "The Week in Chess 1500 (free download, theweekinchess.com)"},
]

DISPLAYS = ("Standard", "Full", "ChessBase", "Nibbler")
TIME_CONTROLS = ("Classical", "Rapid", "Blitz")
PLATFORMS = ("Lichess Classical", "Lichess Rapid", "Lichess Blitz", "Chess.com Rapid", "Chess.com Blitz")
# Every option golden.py sends before each case, in this order (the engine keeps options between cases).
DEFAULT_OPTIONS = {
    "White Rating": "0", "Black Rating": "0", "Rating Source": "FIDE", "Time Control": "Classical",
    "Display": "Standard", "MultiPV": "500", "UCI_ShowWDL": "true", "Provisional Lines": "true",
    "Deepening": "true", "Move Evaluations": "Toby 2", "Position Evaluation": "Toby 2",
    "Base Time": "0", "Increment": "-1",
}


# ------------------------------------------------------------------------------------------------ sources
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(src, cache, log):
    """The source file in the cache, downloaded if missing, checked against its sha256."""
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / src["file"]
    if path.exists() and sha256(path) == src["sha256"]:
        return path
    tmp = cache / (src["file"] + ".part")
    for attempt in range(4):
        try:
            log(f"download {src['url']}")
            req = urllib.request.Request(src["url"], headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as fh:
                shutil.copyfileobj(resp, fh, 1 << 20)
            break
        except urllib.error.HTTPError as exc:
            if 400 <= exc.code < 500 or attempt == 3:
                raise
        except OSError:
            if attempt == 3:
                raise
        time.sleep(2 ** attempt + random.random())
    digest = sha256(tmp)
    if digest != src["sha256"]:
        raise SystemExit(f"{src['url']}: sha256 {digest}, expected {src['sha256']}")
    tmp.replace(path)
    return path


def zstd_decompress(data):
    """Whole-file zstd decompression: the zstandard module, else the zstd command, else the system
    libzstd through ctypes (present on Ubuntu, dpkg depends on it)."""
    try:
        import zstandard
        return zstandard.ZstdDecompressor().stream_reader(io.BytesIO(data)).read()
    except ImportError:
        pass
    exe = shutil.which("zstd")
    if exe:
        return subprocess.run([exe, "-dc"], input=data, capture_output=True, check=True).stdout
    name = ctypes.util.find_library("zstd") or "libzstd.so.1"
    lib = ctypes.CDLL(name)

    class Buffer(ctypes.Structure):   # ZSTD_inBuffer and ZSTD_outBuffer share this layout
        _fields_ = [("ptr", ctypes.c_void_p), ("size", ctypes.c_size_t), ("pos", ctypes.c_size_t)]

    lib.ZSTD_createDStream.restype = ctypes.c_void_p
    lib.ZSTD_initDStream.argtypes = [ctypes.c_void_p]
    lib.ZSTD_initDStream.restype = ctypes.c_size_t
    lib.ZSTD_decompressStream.argtypes = [ctypes.c_void_p, ctypes.POINTER(Buffer), ctypes.POINTER(Buffer)]
    lib.ZSTD_decompressStream.restype = ctypes.c_size_t
    lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
    lib.ZSTD_isError.restype = ctypes.c_uint
    lib.ZSTD_freeDStream.argtypes = [ctypes.c_void_p]
    lib.ZSTD_DStreamOutSize.restype = ctypes.c_size_t
    src = ctypes.create_string_buffer(data, len(data))
    out_size = lib.ZSTD_DStreamOutSize()
    dst = ctypes.create_string_buffer(out_size)
    inb = Buffer(ctypes.cast(src, ctypes.c_void_p), len(data), 0)
    ds = lib.ZSTD_createDStream()
    lib.ZSTD_initDStream(ds)
    res = bytearray()
    try:
        while True:
            outb = Buffer(ctypes.cast(dst, ctypes.c_void_p), out_size, 0)
            r = lib.ZSTD_decompressStream(ds, ctypes.byref(outb), ctypes.byref(inb))
            if lib.ZSTD_isError(r):
                raise RuntimeError(f"zstd error {r}")
            res += dst.raw[:outb.pos]
            if inb.pos >= inb.size and outb.pos < out_size:
                break
    finally:
        lib.ZSTD_freeDStream(ds)
    return bytes(res)


def pgn_text(src, path):
    if src["packing"] == "zip":
        with zipfile.ZipFile(path) as z:
            return z.read(src["member"]).decode("utf-8", "replace")
    return zstd_decompress(path.read_bytes()).decode("utf-8", "replace")


def read_games(src, text):
    """The first GAMES_PER_SOURCE standard games of at least 12 plies, from the standard start, legal."""
    fh = io.StringIO(text)
    games, k = [], -1
    while len(games) < GAMES_PER_SOURCE:
        g = chess.pgn.read_game(fh)
        if g is None:
            break
        k += 1
        h = g.headers
        if g.errors or "FEN" in h or h.get("SetUp") == "1" or h.get("Variant", "Standard").lower() not in ("standard", "chess"):
            continue
        moves = [m.uci() for m in g.mainline_moves()]
        if len(moves) >= 12:
            games.append({"source": src["name"], "game": k, "venue": src["venue"], "moves": moves})
    return games


# ------------------------------------------------------------------------------------------------ drawing positions
def phase_of(board, ply):
    if ply < 20:
        return "opening"
    return "middlegame" if len(board.piece_map()) > 14 else "endgame"


def pick(rng, games, phase, need_next):
    """(game, ply) of a position of that phase, not over (and with a next move when need_next)."""
    for _ in range(500):
        g = rng.choice(games)
        b = chess.Board()
        cands = []
        last = len(g["moves"]) - (1 if need_next else 0)
        for p in range(last + 1):
            if p:
                b.push_uci(g["moves"][p - 1])
            if phase_of(b, p) == phase and not b.is_game_over():
                cands.append(p)
        if cands:
            return g, rng.choice(cands)
    raise RuntimeError(f"no {phase} position found")


def make_root(rng, g, p, mode):
    """(root_fen, moves) of the position after p plies: full history, FEN only, or FEN p - k plies back."""
    moves = g["moves"][:p]
    if mode == "full" or p == 0:
        return chess.STARTING_FEN, moves, "full"
    k = 0 if mode == "fen" else rng.randint(1, min(12, p))
    b = chess.Board()
    for u in moves[:p - k]:
        b.push_uci(u)
    return b.fen(), moves[p - k:], mode


def board_of(root_fen, moves):
    b = chess.Board(root_fen)
    for u in moves:
        b.push_uci(u)
    return b


def rating(rng):
    t = rng.randrange(10)   # tranches of 300 points from 600 to 3600
    return rng.randint(600 + 300 * t, 899 + 300 * t)


def sample_options(rng, display):
    o = dict(DEFAULT_OPTIONS)
    o["Time Control"] = rng.choice(TIME_CONTROLS)
    o["Rating Source"] = "FIDE" if rng.random() < 0.4 else rng.choice(PLATFORMS)
    who = rng.choices(["both", "white", "black", "none"], [50, 15, 15, 20])[0]
    if who in ("both", "white"):
        o["White Rating"] = str(rating(rng))
    if who in ("both", "black"):
        o["Black Rating"] = str(rating(rng))
    o["Display"] = display
    if rng.random() < 0.3:
        o["MultiPV"] = str(rng.choice([1, 2, 3, 5, 10]))
    if rng.random() < 0.1:
        o["UCI_ShowWDL"] = "false"
    if rng.random() < 0.15:
        o["Provisional Lines"] = "false"
    if rng.random() < 0.2:
        o["Deepening"] = "false"
    if rng.random() < 0.1:
        o["Move Evaluations"] = "Off"
    if rng.random() < 0.15:
        o["Position Evaluation"] = "Network"
    if rng.random() < 0.15:
        base, inc = rng.choice([(5400, 30), (900, 10), (180, 2), (600, 0), (60, 0)])
        o["Base Time"], o["Increment"] = str(base), str(inc)
    return o


def clock_go(rng, turn, mine_ms, inc_ms, movestogo=None, theirs_ms=None):
    if theirs_ms is None:
        theirs_ms = max(0, int(mine_ms * rng.uniform(0.2, 2.0)))
    w, b = (mine_ms, theirs_ms) if turn == chess.WHITE else (theirs_ms, mine_ms)
    parts = [f"wtime {w}", f"btime {b}"]
    if inc_ms or rng.random() < 0.5:
        parts += [f"winc {inc_ms}", f"binc {inc_ms}"]
    if movestogo:
        parts.append(f"movestogo {movestogo}")
    return " ".join(parts)


def sample_go(rng, turn):
    """`go` arguments the engine answers the same way at any machine speed: analysis, or a time budget
    either below 0.4 s (no timer, value inputs masked) or of at least 59.85 s (time_budget)."""
    kind = rng.choices(["analysis", "infinite", "limits", "masked", "movetime", "zeitnot", "short", "long", "mtg1"],
                       [25, 10, 5, 5, 10, 10, 5, 18, 12])[0]
    if kind == "analysis":
        return "", kind
    if kind == "infinite":
        return "infinite", kind
    if kind == "limits":
        return rng.choice(["nodes 1000", "depth 12"]), kind
    if kind == "masked":
        return f"movetime {rng.randint(1, 549)}", kind
    if kind == "movetime":
        return "movetime 600000", kind
    if kind == "zeitnot":
        return clock_go(rng, turn, rng.randint(0, 9999), rng.choice([0, 0, 1000, 2000])), kind
    if kind == "short":
        return clock_go(rng, turn, rng.randint(10000, 16000), 0), kind
    if kind == "long":
        return clock_go(rng, turn, rng.randint(1_800_000, 7_200_000), rng.choice([0, 10000, 30000])), kind
    return clock_go(rng, turn, rng.randint(240_000, 1_500_000), rng.choice([0, 2000, 5000]), movestogo=1), kind


def sample_go_any(rng, turn):
    """`net` set: no engine runs, any clocks (the side inputs of the whole range)."""
    r = rng.random()
    if r < 0.3:
        return "", "analysis"
    if r < 0.4:
        return "infinite", "infinite"
    mine = int(10 ** rng.uniform(2.7, 7.04))   # 0.5 s to 3 h
    theirs = int(10 ** rng.uniform(2.7, 7.04))
    inc = rng.choice([0, 1000, 2000, 3000, 5000, 10000, 15000, 30000, 60000])
    return clock_go(rng, turn, mine, inc, movestogo=rng.choice([None, None, None, 1, 20]), theirs_ms=theirs), "clocks"


def synth_values(rng, board):
    """Stockfish-like values of every legal move for the `net` set (mates, the 2000 and 9000 caps)."""
    best = rng.gauss(0, 250)
    out = []
    for m in board.legal_moves:
        r = rng.random()
        if r < 0.04:
            v = rng.choice([10000, -10000])
        elif r < 0.07:
            v = rng.choice([-1, 1]) * rng.randint(9000, 9999)
        elif r < 0.12:
            v = rng.choice([-1, 1]) * rng.randint(2001, 8999)
        else:
            v = int(round(best - abs(rng.gauss(0, 150))))
        out.append([m.uci(), v])
    return out


def draw_cases(rng, games, n, prefix, go_fn, net=False):
    cases, seen = [], set()
    while len(cases) < n:
        src = rng.choice(sorted(games))
        phase = rng.choices(["opening", "middlegame", "endgame"], [30, 45, 25])[0]
        g, p = pick(rng, games[src], phase, False)
        mode = rng.choices(["full", "fen", "partial"], [70, 15, 15])[0]
        root, moves, mode = make_root(rng, g, p, mode)
        if (root, tuple(moves)) in seen:
            continue
        seen.add((root, tuple(moves)))
        b = board_of(root, moves)
        i = len(cases)
        go, regime = go_fn(rng, b.turn)
        case = {"id": f"{prefix}-{i:04d}", "root_fen": root, "moves": moves,
                "options": sample_options(rng, DISPLAYS[i % 4]), "go": go,
                "tags": {"source": g["source"], "game": g["game"], "ply": p, "phase": phase, "history": mode, "go": regime}}
        if net:
            case["values"] = synth_values(rng, b) if rng.random() < 0.9 else None
        cases.append(case)
    return cases


def level_params(rng, board, u):
    cmd = f"toby level move {u}"
    parts = []
    if rng.random() < 0.6:
        best = rng.choice([10000, -10000]) if rng.random() < 0.05 else int(round(rng.gauss(0, 300)))
        played = best - int(rng.expovariate(1 / 80.0))
        if rng.random() < 0.05:
            played = best + rng.randint(1, 50)
        if rng.random() < 0.05:
            played = rng.choice([10000, -10000])
        parts.append(f"best {best} played {played}")
    if rng.random() < 0.6:
        parts.append("cadence " + rng.choice(["classical", "rapid", "blitz"]))
    if rng.random() < 0.25:
        parts.append(f"dist {rng.randint(600, 3600)}")
    rng.shuffle(parts)
    return " ".join([cmd] + parts)


def level_item(rng, games):
    src = rng.choice(sorted(games))
    g, p = pick(rng, games[src], rng.choices(["opening", "middlegame", "endgame"], [30, 45, 25])[0], True)
    mode = rng.choices(["full", "fen", "partial"], [70, 15, 15])[0]
    root, moves, mode = make_root(rng, g, p, mode)
    b = board_of(root, moves)
    return {"root_fen": root, "moves": moves, "command": level_params(rng, b, g["moves"][p]),
            "tags": {"source": g["source"], "game": g["game"], "ply": p, "history": mode}}


def level_options(rng):
    o = dict(DEFAULT_OPTIONS)
    o["Time Control"] = rng.choice(TIME_CONTROLS)
    return o


def draw_levels(rng, games):
    out = []
    for i in range(N_E2E_LEVEL):
        out.append({"id": f"e2e-level-{i:04d}", "kind": "single", "options": level_options(rng), "items": [level_item(rng, games)]})
    for j in range(E2E_LEVEL_BATCHES):
        out.append({"id": f"e2e-level-batch-{j:02d}", "kind": "batch", "options": level_options(rng),
                    "items": [level_item(rng, games) for _ in range(5)]})
    return out


# ------------------------------------------------------------------------------------------------ hand-made cases (limits)
START = chess.STARTING_FEN
R0_W = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"
R0_B = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 4"
KNIGHTS = "g1f3 g8f6 f3g1 f6g8"

# (family, name, root_fen, moves): positions run with several option / go variants.
BASES = [
    ("castling", "both_w", "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1", ""),
    ("castling", "both_b", "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R b KQkq - 0 1", ""),
    ("castling", "only_K", "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w K - 0 1", ""),
    ("castling", "only_Q", "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w Q - 0 1", ""),
    ("castling", "only_kq_b", "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R b kq - 0 1", ""),
    ("castling", "only_q_b", "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R b q - 0 1", ""),
    ("castling", "none_w", "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w - - 0 1", ""),
    ("castling", "through_check", "r3k2r/pppp1ppp/8/8/2b5/8/PPPP1PPP/R3K2R w KQkq - 0 1", ""),
    ("castling", "in_check", "r3k2r/pppp1ppp/8/8/8/8/PPPPqPPP/R3K2R w KQkq - 0 1", ""),
    ("castling", "history_can", START, "e2e4 e7e5 g1f3 b8c6 f1c4 g8f6"),
    ("castling", "history_castled", START, "e2e4 e7e5 g1f3 b8c6 f1c4 g8f6 e1g1"),
    ("castling", "history_lost", START, "e2e4 e7e5 e1e2 e8e7 e2e1 e7e8"),
    ("castling", "history_long", START, "d2d4 d7d5 c1f4 c8f5 b1c3 b8c6 d1d2 d8d7 e1c1 e8c8"),
    ("castle_fix", "d1_rook_w", "k7/8/8/8/8/8/8/3KR3 w - - 0 1", ""),
    ("castle_fix", "d1_queen_w", "k7/8/8/8/8/8/8/3KQ3 w - - 0 1", ""),
    ("castle_fix", "d1_rook_pawns_w", "k7/pp6/8/8/8/8/PP6/3KR3 w - - 0 1", ""),
    ("castle_fix", "d8_rook_b", "3kr3/8/8/8/8/8/8/K7 b - - 0 1", ""),
    ("castle_fix", "e1_no_rights", "4k3/8/8/8/8/8/8/4K2R w - - 0 1", ""),
    ("castle_fix", "e1_rights", "4k3/8/8/8/8/8/8/4K2R w K - 0 1", ""),
    ("en_passant", "fen_w", "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3", ""),
    ("en_passant", "history_b", START, "a2a3 e7e5 a3a4 e5e4 d2d4"),
    ("en_passant", "history_w", START, "e2e4 a7a6 e4e5 d7d5"),
    ("en_passant", "pinned", "4k3/8/8/K2pP2r/8/8/8/8 w - d6 0 1", ""),
    ("en_passant", "fen_root_history", "4k3/3p4/8/4P3/8/8/8/4K3 b - - 0 1", "d7d5"),
    ("en_passant", "no_capturer", START, "e2e4"),
    ("promotion", "white", "1n6/P7/8/8/8/8/6k1/4K3 w - - 0 1", ""),
    ("promotion", "black", "4k3/8/8/8/8/8/1p4K1/R7 b - - 0 1", ""),
    ("promotion", "knight_fork", "8/4P3/3k1q2/8/8/8/8/4K3 w - - 0 1", ""),
    ("promotion", "captures", "r1b1k3/1P6/8/8/8/8/8/4K3 w - - 0 1", ""),
    ("promotion", "check_b", "4k3/8/8/8/8/8/3p4/5K2 b - - 0 1", ""),
    ("promotion", "many", "1r1r4/P1P1P1P1/8/8/8/8/2k5/4K3 w - - 0 1", ""),
    ("promotion", "fen_then_moves", "8/4P3/8/8/8/2k5/8/K7 w - - 0 1", "a1b1 c3d3"),
    ("repetition", "twice", START, KNIGHTS),
    ("repetition", "threefold", START, f"{KNIGHTS} {KNIGHTS}"),
    ("repetition", "fivefold", START, f"{KNIGHTS} {KNIGHTS} {KNIGHTS} {KNIGHTS}"),
    ("repetition", "rights_lost", "4k3/8/8/8/8/8/8/R3K3 w Q - 0 30", "a1a2 e8d8 a2a1 d8e8"),
    ("repetition", "no_rights", "4k3/8/8/8/8/8/8/R3K3 w - - 10 30", "a1a2 e8d8 a2a1 d8e8 a1a2 e8d8 a2a1 d8e8"),
    ("repetition", "middlegame", R0_W, "f3g1 f6g8 g1f3 g8f6"),
    ("few_moves", "single_w", "6k1/8/8/8/8/8/6q1/7K w - - 0 1", ""),
    ("few_moves", "single_b", "7k/6Q1/8/8/8/8/8/6K1 b - - 0 1", ""),
    ("few_moves", "two_w", "7k/8/8/8/8/8/5q2/6K1 w - - 0 1", ""),
    ("mate", "in_one_w", "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", ""),
    ("mate", "in_one_b", "3r2k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1", ""),
    ("mate", "scholar", "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4", ""),
    ("mate", "fool", START, "f2f3 e7e5 g2g4"),
    ("mate", "fool_before", START, "f2f3 e7e5"),
    ("mate", "stalemate_trap", "7k/5Q2/6K1/8/8/8/8/8 w - - 0 1", ""),
    ("mate", "insufficient_capture", "8/8/8/4k3/8/3n4/3K4/2B5 w - - 0 1", ""),
    ("mate", "k_vs_k", "8/8/4k3/8/8/3K4/8/8 w - - 0 1", ""),
    ("max_moves", "218", "R6R/3Q4/1Q4Q1/4Q3/2Q4Q/Q4Q2/pp1Q4/kBNN1KB1 w - - 0 1", ""),
]
# Positions with no legal move: one case each (the engine answers bestmove 0000 at once).
OVER = [
    ("over", "mated_w", "6k1/5ppp/8/8/8/8/5PPP/1r4K1 w - - 0 1", ""),
    ("over", "mated_b", "1R4k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1", ""),
    ("over", "stalemate", "7k/5Q2/7K/8/8/8/8/8 b - - 0 1", ""),
    ("over", "fool_mate", START, "f2f3 e7e5 g2g4 d8h4"),
]
FIFTY = "8/8/4k3/8/8/8/4K3/R7 {turn} - - {h} 120"
VARIANT_GOS = ["infinite", "movetime 600000", "wtime 3600000 btime 2400000 winc 10000 binc 10000", "wtime 4000 btime 8000"]

RATING_EDGES = [   # White Rating, Black Rating, Rating Source, Time Control
    (0, 0, "FIDE", "Classical"), (1, 0, "FIDE", "Rapid"), (0, 1, "FIDE", "Blitz"), (3600, 3600, "FIDE", "Classical"),
    (600, 3600, "FIDE", "Classical"), (3600, 600, "FIDE", "Blitz"), (2000, 2499, "FIDE", "Rapid"), (2000, 2501, "FIDE", "Rapid"),
    (400, 3000, "Lichess Blitz", "Blitz"), (100, 2900, "Chess.com Rapid", "Rapid"), (3600, 0, "Chess.com Blitz", "Blitz"),
    (800, 0, "Lichess Classical", "Classical"), (0, 1500, "Lichess Rapid", "Classical"), (1659, 1661, "Chess.com Blitz", "Blitz"),
    (1399, 1401, "Lichess Blitz", "Rapid"),
]
CLOCK_EDGES = [   # go, Base Time, Increment (None: default)
    ("wtime 9999 btime 1", None, None), ("wtime 10000 btime 10000", None, None), ("wtime 5000", None, None),
    ("btime 5000", None, None), ("movetime 0", None, None), ("movetime 549", None, None), ("wtime 0 btime 0", None, None),
    ("wtime 300000 btime 5000 movestogo 1", None, None), ("wtime 3600000 btime 3600000 winc 30000 binc 30000", None, None),
    ("wtime 7200000 btime 60000 winc 0 binc 0", None, None), ("wtime 1800000 btime 1800000 winc 30000", None, None),
    ("nodes 5000", None, None), ("depth 1", None, None),
    ("wtime 3600000 btime 3500000", "5400", "30"), ("wtime 4000 btime 9000", "60", None),
    ("wtime 3600000 btime 3600000 winc 30000 binc 30000", "0", "0"), ("", "5400", "30"), ("", "0", "15"),
]
DISPLAY_EDGES = [   # Display, extra options, go
    ("Standard", {"MultiPV": "1"}, ""), ("Standard", {"MultiPV": "3"}, ""), ("ChessBase", {"UCI_ShowWDL": "false"}, ""),
    ("Nibbler", {"MultiPV": "3"}, ""), ("Full", {"Move Evaluations": "Off"}, ""), ("Standard", {"Position Evaluation": "Network"}, ""),
    ("Full", {"Position Evaluation": "Network"}, ""), ("ChessBase", {"Provisional Lines": "false"}, ""),
    ("Nibbler", {"Provisional Lines": "false"}, ""), ("Standard", {}, "movetime 300"), ("Full", {}, "movetime 300"),
    ("ChessBase", {}, "movetime 300"), ("Nibbler", {}, "movetime 300"), ("Full", {"Deepening": "false"}, "infinite"),
    ("Nibbler", {}, "infinite"), ("Standard", {"Move Evaluations": "Off"}, "infinite"),
]


def opts(**kw):
    o = dict(DEFAULT_OPTIONS)
    o.update(kw)
    return o


def limit_case(fam, name, root, moves, options, go, tags=None):
    return {"id": f"limits-{fam}-{name}", "root_fen": root, "moves": moves.split() if isinstance(moves, str) else moves,
            "options": options, "go": go, "tags": dict(tags or {}, family=fam)}


def transform_family():
    """Pawnless positions with the mover's king on squares that select every lc0 transform."""
    out = []
    kings = ["a1", "d1", "e1", "h1", "c3", "f3", "g2", "e4", "h4", "h2", "d5", "b6", "a8", "e8", "h8"]
    others = ["a8", "h8", "a1", "h1", "d4", "e5", "b2", "g7", "c6"]
    for color in (chess.WHITE, chess.BLACK):
        for ks in kings:
            done = False
            for oks in others:
                for rs in others:
                    sq = {chess.parse_square(s) for s in (ks, oks, rs)}
                    if len(sq) < 3:
                        continue
                    b = chess.Board(None)
                    b.set_piece_at(chess.parse_square(ks), chess.Piece(chess.KING, color))
                    b.set_piece_at(chess.parse_square(oks), chess.Piece(chess.KING, not color))
                    b.set_piece_at(chess.parse_square(rs), chess.Piece(chess.ROOK, color))
                    b.turn = color
                    if b.is_valid() and any(b.legal_moves):
                        out.append((f"{'w' if color else 'b'}_{ks}", b.fen()))
                        done = True
                        break
                if done:
                    break
    return out


def limits_cases(rng):
    fams = {}

    def add(case):
        fams.setdefault(case["tags"]["family"], []).append(case)

    for k, (fam, name, root, moves) in enumerate(BASES):
        o = sample_options(rng, DISPLAYS[k % 4])
        add(limit_case(fam, f"{name}-0", root, moves, o, ""))
        o = sample_options(rng, DISPLAYS[(k + 1) % 4])
        add(limit_case(fam, f"{name}-1", root, moves, o, VARIANT_GOS[k % len(VARIANT_GOS)]))
        if fam in ("castling", "en_passant", "promotion", "repetition", "mate", "castle_fix"):
            o = sample_options(rng, DISPLAYS[(k + 2) % 4])
            add(limit_case(fam, f"{name}-2", root, moves, o, ""))
    for k, (fam, name, root, moves) in enumerate(OVER):
        add(limit_case(fam, name, root, moves, sample_options(rng, DISPLAYS[k % 4]), "infinite" if k == 0 else ""))
    for k, h in enumerate([0, 50, 98, 99, 100, 149, 150, 200]):
        add(limit_case("fifty", f"w_{h}", FIFTY.format(turn="w", h=h), "", sample_options(rng, DISPLAYS[k % 4]), ""))
    for k, h in enumerate([99, 149]):
        add(limit_case("fifty", f"b_{h}", FIFTY.format(turn="b", h=h), "", sample_options(rng, DISPLAYS[k % 4]), ""))
    add(limit_case("fifty", "history_100", FIFTY.format(turn="w", h=97), "a1a2 e6d6 a2a1", sample_options(rng, "Full"), ""))
    for k, (name, fen) in enumerate(transform_family()):
        add(limit_case("transform", name, fen, "", sample_options(rng, DISPLAYS[k % 4]), ""))
    for k, (w, b, src, tc) in enumerate(RATING_EDGES):
        for turn, fen in (("w", R0_W), ("b", R0_B)):
            o = opts(**{"White Rating": str(w), "Black Rating": str(b), "Rating Source": src, "Time Control": tc,
                        "Display": DISPLAYS[(k + (turn == "b")) % 4]})
            add(limit_case("ratings", f"{k:02d}_{turn}", fen, "", o, ""))
    for k, (go, base, inc) in enumerate(CLOCK_EDGES):
        o = sample_options(rng, DISPLAYS[k % 4])
        o["Base Time"], o["Increment"] = DEFAULT_OPTIONS["Base Time"], DEFAULT_OPTIONS["Increment"]
        if base is not None:
            o["Base Time"] = base
        if inc is not None:
            o["Increment"] = inc
        add(limit_case("clocks", f"{k:02d}", R0_W, "", o, go))
    for k, (disp, extra, go) in enumerate(DISPLAY_EDGES):
        o = opts(**{"White Rating": "1850", "Black Rating": "2150", "Display": disp, **extra})
        fen = R0_W if k % 2 == 0 else "1r1r4/P1P1P1P1/8/8/8/8/2k5/4K3 w - - 0 1"
        add(limit_case("display", f"{k:02d}", fen, "", o, go))
    for full in (1, 99, 300):
        fen = R0_W.rsplit(" ", 2)[0] + f" 0 {full}"
        add(limit_case("fullmove", f"{full}", fen, "", sample_options(rng, DISPLAYS[full % 4]), ""))
    for case in protocol_cases():
        add(case)
    # Round robin over the families: any prefix of the set (--limit, the committed subset) covers them all.
    order, lists = [], [fams[f] for f in sorted(fams)]
    for i in range(max(len(x) for x in lists)):
        order += [x[i] for x in lists if i < len(x)]
    return order


def protocol_cases():
    """Raw UCI scripts: option aliases and invalid values, malformed positions."""
    def script(name, lines, root=None, moves="", options=None, go="", layers=True, display="Standard"):
        c = limit_case("protocol", name, root or START, moves, options or dict(DEFAULT_OPTIONS), go)
        c["script"] = lines
        c["layers"] = layers and root is not None
        c["tags"]["display"] = display
        return c

    return [
        script("old_rating", ["setoption name Elo value 2000", "position startpos", "go movetime 300"], START, "",
               opts(), "movetime 300"),
        script("french_aliases", ["setoption name Mode de jeu value Rapide", "setoption name Source du Elo value Lichess rapide",
                                  "setoption name Affichage value Full", "setoption name White Rating value 1700",
                                  "position startpos moves e2e4", "go movetime 300"], START, "e2e4",
               opts(**{"Time Control": "Rapid", "Rating Source": "Lichess Rapid", "Display": "Full", "White Rating": "1700"}),
               "movetime 300", display="Full"),
        script("invalid_values", ["setoption name Time Control value Bullet", "setoption name Display value Fancy",
                                  "setoption name Rating Source value ICC", "position startpos", "go movetime 300"],
               START, "", opts(), "movetime 300"),
        script("multipv_zero", ["setoption name MultiPV value 0", "position fen " + R0_W, "go"], R0_W, "",
               opts(MultiPV="0"), ""),
        script("rating_float", ["setoption name White Rating value 1850.7", "setoption name Black Rating value -5",
                                "position fen " + R0_W, "go movetime 300"], R0_W, "",
               opts(**{"White Rating": "1850.7", "Black Rating": "-5"}), "movetime 300"),
        script("illegal_move_in_list", ["position startpos moves e2e4 e7e5 g1f3 e8e7x d2d4", "go movetime 300"], START,
               "e2e4 e7e5 g1f3", opts(), "movetime 300"),
        script("repeated_move", ["position startpos moves e2e4 e2e4", "go movetime 300"], START, "e2e4", opts(), "movetime 300"),
        script("short_fen", ["position fen 4k3/8/8/8/8/8/8/R3K3 w Q -", "go movetime 300"], "4k3/8/8/8/8/8/8/R3K3 w Q - 0 1",
               "", opts(), "movetime 300"),
        script("move_evals_check", ["setoption name Move Evaluations value false", "position fen " + R0_W, "go"], R0_W, "",
               opts(**{"Move Evaluations": "Off"}), ""),
        script("ignored_toby1", ["setoption name Candidates value Maia C", "setoption name Toby 2 Product value Fast",
                                 "setoption name Position Evaluation value Mix", "position fen " + R0_W, "go movetime 300"],
               R0_W, "", opts(), "movetime 300"),
        script("newgame_twice", ["ucinewgame", "position startpos moves d2d4", "ucinewgame", "position startpos moves e2e4",
                                 "go movetime 300"], START, "e2e4", opts(), "movetime 300"),
        script("go_mated", ["position fen 6k1/5ppp/8/8/8/8/5PPP/1r4K1 w - - 0 1", "go infinite"],
               "6k1/5ppp/8/8/8/8/5PPP/1r4K1 w - - 0 1", "", opts(), "infinite"),
    ]


LEVEL_LIMITS = [   # (name, root_fen, moves, command tail): errors, edge values, edge positions
    ("castle", "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1", "", "move e1g1"),
    ("castle_given", "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R b KQkq - 0 1", "", "move e8c8 best 20 played 5 cadence rapid"),
    ("ep", "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3", "", "move e5f6"),
    ("promo_n", "8/4P3/3k1q2/8/8/8/8/4K3 w - - 0 1", "", "move e7e8n dist 1500"),
    ("promo_q_given", "1n6/P7/8/8/8/8/6k1/4K3 w - - 0 1", "", "move a7b8q best 900 played 900 cadence blitz"),
    ("single", "6k1/8/8/8/8/8/6q1/7K w - - 0 1", "", "move h1g2"),
    ("repetition", START, f"{KNIGHTS} {KNIGHTS}", "move g1f3 cadence classical"),
    ("fifty", FIFTY.format(turn="w", h=99), "", "move a1a8 best 1500 played 1450"),   # given: a search here weighs 400 kB
    ("fullmove_300", R0_W.rsplit(" ", 2)[0] + " 0 300", "", "move e1g1 best 30 played 30"),
    ("mates", "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", "", "move d1d8 best 10000 played 10000"),
    ("mated_value", "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", "", "move g1f1 best 10000 played -10000"),
    ("above_best", R0_W, "", "move e1g1 best 10 played 40"),
    ("large_values", R0_W, "", "move d2d3 best 25000 played 9500"),
    ("dist_low", R0_W, "", "move c4f7 dist 0"),
    ("dist_high", R0_W, "", "move c4f7 dist 3600"),
    ("dist_float", R0_W, "", "move f3e5 dist 2000.7 best 0.5 played -3.9"),
    ("keywords_order", R0_W, "", "move b1c3 cadence blitz dist 2200 played -40 best 12"),
    ("best_only", R0_W, "", "move b1c3 best 30"),
    ("err_illegal", R0_W, "", "move e1e3"),
    ("err_format", R0_W, "", "move e2e4x"),
    ("err_no_move_keyword", R0_W, "", "e1g1"),
    ("err_keyword", R0_W, "", "move e1g1 foo 1"),
    ("err_cadence", R0_W, "", "move e1g1 cadence bullet"),
    ("err_value", R0_W, "", "move e1g1 best abc played 10"),
    ("err_missing_value", R0_W, "", "move e1g1 dist"),
    ("err_mated_position", "6k1/5ppp/8/8/8/8/5PPP/1r4K1 w - - 0 1", "", "move g1f1"),
]


def limits_levels():
    out = []
    for name, root, moves, tail in LEVEL_LIMITS:
        o = dict(DEFAULT_OPTIONS)
        out.append({"id": f"limits-level-{name}", "kind": "single", "options": o,
                    "items": [{"root_fen": root, "moves": moves.split(), "command": f"toby level {tail}"}]})
    batch = [LEVEL_LIMITS[i] for i in (0, 2, 18, 5, 21, 7)]
    out.append({"id": "limits-level-batch-errors", "kind": "batch", "options": opts(**{"Time Control": "Blitz"}),
                "items": [{"root_fen": r, "moves": m.split(), "command": f"toby level {t}"} for _, r, m, t in batch]})
    out.append({"id": "limits-level-batch-same", "kind": "batch", "options": dict(DEFAULT_OPTIONS),
                "items": [{"root_fen": R0_W, "moves": [], "command": f"toby level move {u}"} for u in ("e1g1", "d2d3", "b1c3")]})
    return out


def check_case(case):
    """Every hand-made position is legal for python-chess and Stockfish: a valid board, legal moves."""
    b = chess.Board(case["root_fen"])
    if not b.is_valid():
        raise SystemExit(f"{case['id']}: invalid position {case['root_fen']} ({b.status()!r})")
    for u in case["moves"]:
        if chess.Move.from_uci(u) not in b.legal_moves:
            raise SystemExit(f"{case['id']}: illegal move {u} in {b.fen()}")
        b.push_uci(u)


# ------------------------------------------------------------------------------------------------ build
def build(cache, log=print):
    """{"sources": [...], "e2e": {"cases", "level"}, "limits": {"cases", "level"}, "net": {"cases"}}."""
    games = {}
    sources = []
    for src in SOURCES:
        path = fetch(src, cache, log)
        games[src["name"]] = read_games(src, pgn_text(src, path))
        sources.append({k: src[k] for k in ("name", "url", "sha256", "size", "license", "venue")} | {"games_kept": len(games[src["name"]])})
        log(f"{src['name']}: {len(games[src['name']])} games")
    rng = random.Random(SEED)
    e2e = draw_cases(rng, games, N_E2E, "e2e", sample_go)
    levels = draw_levels(rng, games)
    net = draw_cases(rng, games, N_NET, "net", sample_go_any, net=True)
    limits = limits_cases(random.Random(SEED + 1))
    for c in limits:
        check_case(c)
    llev = limits_levels()
    for lv in llev:
        for it in lv["items"]:
            check_case({"id": lv["id"], "root_fen": it["root_fen"], "moves": it["moves"]})
    ids = [c["id"] for c in e2e + net + limits] + [lv["id"] for lv in levels + llev]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate case ids")
    return {"sources": sources, "e2e": {"cases": e2e, "level": levels}, "limits": {"cases": limits, "level": llev},
            "net": {"cases": net, "level": []}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", help="download cache (default: <out>/.sources)")
    a = ap.parse_args()
    out = Path(a.out)
    sets = build(Path(a.cache) if a.cache else out / ".sources", log=lambda s: print(s, file=sys.stderr))
    out.mkdir(parents=True, exist_ok=True)
    (out / "sources.json").write_text(json.dumps(sets["sources"], indent=1) + "\n")
    for name in ("e2e", "limits", "net"):
        d = out / name
        d.mkdir(exist_ok=True)
        with open(d / "cases.jsonl", "w") as fh:
            for c in sets[name]["cases"]:
                fh.write(json.dumps(c) + "\n")
        with open(d / "level_cases.jsonl", "w") as fh:
            for c in sets[name]["level"]:
                fh.write(json.dumps(c) + "\n")


if __name__ == "__main__":
    main()
