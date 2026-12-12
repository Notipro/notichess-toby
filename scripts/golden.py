# Copyright (C) 2026 NotiChess contributors
# Port of Toby 2, Copyright (C) 2026 Yosha Iglesias (toby.tribychess.org)
# SPDX-License-Identifier: AGPL-3.0-only

"""Reference fixtures of docs/CONTRACT.md, produced by the reference itself: Toby 2 at TOBY_SRC
(commit 56ccef2, its key files pinned by sha256), Stockfish 19 at STOCKFISH (binary pinned, its
`id name` checked), network B at TOBY_WEIGHTS.

    python3 scripts/golden.py --out DIR --jobs 3 --threads 2              # the full sets
    python3 scripts/golden.py --out DIR --set math,rating,limits,e2e,net --ci-subset --jobs 1 --threads 2
                                                                           # the committed subset (DIR/ci)

--limit N (or limits=N,e2e=N,net=N) and --ci-subset need an --out other than $TOBY_FIXTURES: a partial
run never overwrites the full sets.

Cases come from positions.build() (seeded, sources pinned). Per case set, two phases, each
resumable within a run (one part file per case under <out>/.work, merged into the set's files at
the end; every run tags its engine processes with its own identifier):

  uci     the reference engine (toby_uci.main, started as macos_entry.py starts it), driven in UCI
          with TOBY2_DUMP on, `jobs` engines in parallel, each started with the same preamble: the
          transcript of each case, its dump lines, every Stockfish exchange of its searches
          (python-chess's engine log, per Stockfish process); the values those give back must be
          the engine's, in its order; the `toby level` commands
  layers  this process imports the reference (toby_uci, toby2, toby2net), `--threads` torch threads
          (2, as the engine's network): board, encoding, vocab, net (the heads on the engine's own
          values), the level curves at full precision

Results are the same for any --jobs, except the Stockfish bookkeeping (which process ran a search,
its `seq`, the option and `ucinewgame` lines python-chess sends only when its state changes): it
follows the order in which cases reach each engine. Every search of every Stockfish process is
written (the merge fails on a hole in a process's `seq`): a failed or retried case closes its engine.

Engines run with TOBY_SF_CACHE_SIZE=0 (every search reaches Stockfish) and TOBY2_SPEC3_MIN_CORES=0
(no third, speculative Stockfish); both are output-identical in the reference. Volatile output is
removed before writing (docs/CONTRACT.md). A case whose answer could depend on the machine's speed
(the time ran out, a Stockfish search printed past three seconds) or that failed is retried once on
a new engine, then listed in <set>/failures.jsonl and left out of every file.
"""

import argparse
import base64
import json
import logging
import os
import queue
import random
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import positions as POS  # noqa: E402

REFERENCE_COMMIT = "56ccef2b36face1c4db493be337b8ed36c546fef"
ENGINE_ENV = {"TOBY_SF_CACHE_SIZE": "0", "TOBY2_SPEC3_MIN_CORES": "0", "PYTHONHASHSEED": "0"}
SETS = ("math", "rating", "limits", "e2e", "net")
DISPLAY_FILES = {d: f"uci_{d.lower()}" for d in POS.DISPLAYS}
CASE_FILES = ("cases", "board", "encoding", "vocab", "net", "stockfish", "dump") + tuple(DISPLAY_FILES.values())
CI_TOTAL_MAX = 5_000_000
# The committed subset: the first case of every limits family, these cases (protocol scripts, and a `go infinite` whose
# Deepening prints its `deepened` block), every limits level command (errors and both batches), the first e2e and net
# cases and the first e2e level commands.
CI_LIMITS_EXTRA = ("limits-display-14", "limits-protocol-french_aliases", "limits-protocol-invalid_values",
                   "limits-protocol-illegal_move_in_list", "limits-protocol-short_fen", "limits-protocol-go_mated")
CI_FIRST = {"e2e": 6, "net": 6, "e2e_level": 4}
UNSTABLE = ("the time ran out before the full answer", "stopped before the full answer", "Toby 2 failed", "Toby ERROR",
            "Toby 2 unavailable", "per-move W/D/L unavailable", "deepening stopped", "dump failed")
SLOW_MS = 2900   # a Stockfish line past this many ms: it may reprint the MultiPV lines of an unfinished iteration
# The pinned environment (docs/CONTRACT.md): Stockfish 19 for Linux, the archive of NotiChess's engine catalogue
# (sha256 9defc0d4...) unpacked; the key files of the reference at REFERENCE_COMMIT.
STOCKFISH_SHA256 = "0f83d24cc46d2c66c60f16001af5444873bc112b7d028594513426894c12da19"
STOCKFISH_ID = "Stockfish 19"
REFERENCE_FILES = {
    "toby_uci.py": "42726797aadd39919386bd297cd68b9c348a470965baab85f04ec27e5a52c376",
    "toby2.py": "489033cf4eaebe729ba236c46fccd3932badf19733773dbbeb8bccb2e2caf307",
    "toby_rating_convert.py": "0b5d3e7853e4bb3afdba6761eeb7f0b13942b0ec7897872d518cb271cb495303",
    "toby2net/encode.py": "8cd98eef2a8f3f510cc11b518a547239445c789743c5dd3884dcbbbafb7e1255",
    "toby2net/leela_feats.py": "87020ee7925900bac52e43346179e2412d11d720949d4db631d2443e6a421b22",
    "toby2net/leela_torch.py": "19f2f438f54e445e1a82102e1ae389dea8a23de7dcbb3afebcfd589468c0b592",
    "toby2net/levelgen.py": "846122eb1d3e62c8594fd07aeec83c756963fee024a6c7235cafc915dee346bc",
    "toby2net/levelhead.py": "1d73150e5bbec4d29bd461af33898b5e49ee59fd86d1821575cd20f0daa64ac4",
    "toby2net/model.py": "4b06ddf6732ca90e49cb1dcc8d3393ee3af9d508b99c583a261c28fb8dcffb91",
    "nets/toby2_accurate.json": "b1b896986eb14f3bfcea20e77be7da1de10df2b3897138a3a62768e4424210be",
    "nets/toby2_level_cal.json": "1a104601c5b093ec021d3eb63c057d1206c8f36fc7f1e040765ef56f2efd1e22",
    "nets/toby2_level_calibration_base.json": "02472f1ae54dc4bb4fe41b18c781a923c53024025a9a6a986d5b602b7cdebb80",
    "nets/toby2_level_ea_display_fields.json": "f238896e432674be827d4984d1bd5a6d476cffc682cba936e6677ab91076721e",
    "nets/toby2_standard.json": "395670f85615c0f638c9284e1115a8579fac979d5d7b477a6257147a2f17a1a4",
    "nets/toby2_level.pt": "6e83ce50c7d688847f5ad8be5c855c2638b6b678004b617ec70e8a639bb7f6ce",
    "nets/toby2_b.pt": "3219cfc6f01bcd218441f67466475f27b05174fd462c40c8a4053d9753a1b281",
    "nn/deepening_params.json": "b47ba6536824ebb06ce82551fe06e987c27399b6b6b965dbe4e8f19e47223380",
    "nn/sf_to_leela.json": "3e9258b14b2eba28bef543caa880f3e7892c22d2dcf5975344a22c9a10320c3c",
    "nn/wdl_sf_constants.json": "1a76bd4aecc44e1b59f5962612d6c17b808dffd9586810de7affa96fca40dd81",
}
VERSIONS = {"torch": "2.4.1", "numpy": "1.26.4", "chess": "1.11.2"}


def jdump(obj):
    return json.dumps(obj, separators=(",", ":"), allow_nan=False)


def write_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(jdump(obj) + "\n")
    tmp.replace(path)


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


class Progress:
    """Where a phase is: done over total, elapsed, time left; on stderr and in <out>/progress.txt."""

    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()

    def say(self, text):
        line = f"{time.strftime('%H:%M:%S')} {text}"
        with self.lock:
            print(line, file=sys.stderr, flush=True)
            with open(self.path, "a") as fh:
                fh.write(line + "\n")

    def start(self, phase, total):
        self.phase, self.total, self.done, self.t0, self.last = phase, total, 0, time.time(), 0.0
        self.say(f"{phase}: start, {total} to do")

    def tick(self, n=1):
        with self.lock:
            self.done += n
            now = time.time()
            if now - self.last < 20 and self.done < self.total:
                return
            self.last = now
        el = now - self.t0
        left = el / self.done * (self.total - self.done) if self.done else 0
        self.say(f"{self.phase}: {self.done}/{self.total} ({100 * self.done / max(1, self.total):.0f} %), "
                 f"{el / 60:.1f} min, about {left / 60:.0f} min left")


# ------------------------------------------------------------------------------------------------ normalization
def drop_pairs(line, keys):
    t = line.split(" ")
    out, i = [], 0
    while i < len(t):
        if t[i] in keys and i + 1 < len(t):
            i += 2
            continue
        out.append(t[i])
        i += 1
    return " ".join(out)


def norm_uci(lines):
    """docs/CONTRACT.md: timing and heartbeat lines out, `time` and `nps` out of the `info` lines, `timings` out of the path."""
    out = []
    for line in lines:
        if line.startswith(("info string toby timing", "info string toby alive")):
            continue
        if line.startswith("info string toby path "):
            p = json.loads(line[len("info string toby path "):])
            p.pop("timings", None)
            line = "info string toby path " + json.dumps(p, separators=(",", ":"))
        elif line.startswith("info ") and not line.startswith("info string"):
            line = drop_pairs(line, ("time", "nps"))
        out.append(line)
    return out


def norm_sf(lines):
    """Stockfish output: `time`, `nps` and `hashfull` out of the `info` lines (hashfull is printed after one second
    only), `currmove` lines out (printed after three seconds only)."""
    out = []
    for line in lines:
        if line.startswith("info ") and not line.startswith("info string"):
            if " currmove " in f" {line} ":
                continue
            line = drop_pairs(line, ("time", "nps", "hashfull"))
        out.append(line)
    return out


def norm_dump(d):
    d.pop("timings", None)
    if isinstance(d.get("path"), dict):
        d["path"].pop("timings", None)
    return d


def b64(t):
    import numpy as np
    return base64.b64encode(np.ascontiguousarray(t.detach().cpu().numpy(), dtype="<f4").tobytes()).decode()


def floats(t):
    return [float(x) for x in t.reshape(-1).tolist()]


# ------------------------------------------------------------------------------------------------ the reference in this process
def sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def check_environment(src, weights, stockfish):
    """Stops unless the environment is the pinned one: the reference's key files, network B, Stockfish 19 (its binary and
    its `id name`), the Python packages. -> what was checked, for run.json."""
    bad = []
    for rel, want in REFERENCE_FILES.items():
        p = Path(weights) if rel == "nets/toby2_b.pt" else Path(src) / rel
        got = sha256(p) if p.exists() else "missing"
        if got != want:
            bad.append(f"{p}: {got}")
    got = sha256(stockfish) if Path(stockfish).exists() else "missing"
    if got != STOCKFISH_SHA256:
        bad.append(f"{stockfish}: {got}")
    r = subprocess.run([stockfish], input="uci\nquit\n", capture_output=True, text=True, timeout=60)
    name = next((ln[len("id name "):] for ln in r.stdout.splitlines() if ln.startswith("id name ")), "")
    if name.split(" ")[:2] != STOCKFISH_ID.split(" "):
        bad.append(f"Stockfish id name {name!r}")
    import chess
    import numpy
    import torch
    found = {"torch": torch.__version__, "numpy": numpy.__version__, "chess": chess.__version__}
    bad += [f"{k} {v} (pinned {VERSIONS[k]})" for k, v in found.items() if v.split("+")[0] != VERSIONS[k]]
    if bad:
        raise SystemExit("environment differs from the pinned one:\n  " + "\n  ".join(bad))
    return {"reference_files": REFERENCE_FILES, "stockfish_sha256": STOCKFISH_SHA256, "stockfish_id": name,
            "python": sys.version.split()[0], **found}


class Reference:
    def __init__(self, a):
        self.src, self.weights, self.stockfish = a.toby_src, a.weights, a.stockfish
        self.environment = check_environment(self.src, self.weights, self.stockfish)
        os.environ.update(ENGINE_ENV)
        os.environ.update(TOBY_STOCKFISH=self.stockfish, TOBY2_WEIGHTS=self.weights)
        os.environ.pop("TOBY2_DUMP", None)
        sys.path.insert(0, self.src)
        keep = sys.stdout
        import toby_uci as TU   # it points sys.stdout at stderr (its UCI stream is REAL_OUT)
        sys.stdout = keep
        TU.REAL_OUT = sys.stderr   # anything the reference prints here is not UCI
        if TU._T2MOD is None:
            raise SystemExit(f"toby2 module: {TU.T2.get('error')}")
        import chess
        import torch
        self.TU, self.T2, self.chess, self.torch = TU, TU._T2MOD, chess, torch
        self.T2._load_mods()
        self.LT = self.T2.LT
        self.threads = a.threads or max(1, int(TU.usable_cores()))
        torch.set_num_threads(self.threads)
        self.cfg = json.loads((Path(self.weights).parent / "toby2_standard.json").read_text())
        self._net = self._svc = None
        self.lock = threading.Lock()

    @property
    def net(self):
        if self._net is None:
            self._net = self.T2.Toby2Net(self.weights, device="cpu", dtype="fp32", runtime="torch", threads=self.threads)
        return self._net

    @property
    def level_service(self):
        if self._svc is None:
            self._svc = self.TU._level_mod().GenService(self.net, str(self.TU.LEVEL_HEAD))
        return self._svc

    def board(self, root_fen, moves):
        b = self.chess.Board(root_fen)
        for u in moves:
            b.push_uci(u)
        return b

    def apply_options(self, options):
        for k, v in options.items():   # the engine's own parser, on the tokens its main loop makes
            self.TU.set_option(f"setoption name {k} value {v}".split())

    def apply_go(self, go, board):
        """What the engine's main loop sets from `go`: the clocks and the mover's increment."""
        t = ("go " + go).split()
        self.TU.CLOCK = self.TU.go_clock(t, board.turn)
        self.TU.T2_GO_INC[0] = go_inc(t, board.turn)
        return t


def go_inc(t, turn):
    """toby_uci.main's T2_GO_INC (inline there)."""
    import chess
    ik = "winc" if turn == chess.WHITE else "binc"
    try:
        return float(t[t.index(ik) + 1]) / 1000 if ik in t else None
    except (ValueError, IndexError):
        return None


# ------------------------------------------------------------------------------------------------ uci phase
class EngineDied(RuntimeError):
    pass


def position_line(root_fen, moves):
    import chess
    s = "position startpos" if root_fen == chess.STARTING_FEN else f"position fen {root_fen}"
    return s + (" moves " + " ".join(moves) if moves else "")


def option_lines(options):
    return [f"setoption name {k} value {v}" for k, v in options.items()]


def is_final(line):
    return (line.startswith("info string Toby: ") or line.startswith("info string Toby 2 unavailable")
            or (line.startswith("info string Toby 2: ") and " answers" in line))


class Engine:
    """One reference engine process; lines read by a thread; every wait bounded. Started with the preamble every case
    then follows (docs/CONTRACT.md): `uci`, `isready`, the default options, `position startpos`, `go movetime 300`."""

    def __init__(self, ref, work, tag, timeout):
        self.timeout = timeout
        self.dump = work / f"dump-{tag}.jsonl"
        cap = work / f"sf-{tag}.jsonl"
        for f in (self.dump, cap):
            if f.exists():
                f.unlink()
        self.sf = SFLog(cap, tag)
        env = os.environ.copy()
        env.update(ENGINE_ENV)
        env.update(TOBY2_DUMP=str(self.dump), TOBY_STOCKFISH=ref.stockfish, TOBY2_WEIGHTS=ref.weights)
        env.pop("TOBY_LOG", None)
        self.err = open(work / f"engine-{tag}.log", "a")
        self.p = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--engine-launcher", str(cap),
                                   "--toby-src", ref.src], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err,
                                  text=True, encoding="utf-8", bufsize=1, env=env, cwd=ref.src)
        try:
            self.q = queue.Queue()
            threading.Thread(target=self._reader, daemon=True).start()
            self.startup = self.converse(["uci", "isready"])
            self.converse(option_lines(POS.DEFAULT_OPTIONS) + ["position startpos", "go movetime 300"])   # once-only messages
            self.pos = self.dump.stat().st_size if self.dump.exists() else 0
            self.boot = self.searches()   # Stockfish's warm-up at the engine's start (toby_uci.preload_lc0), before any case
        except BaseException:
            self.close()
            raise

    def searches(self):
        """The Stockfish searches of the case just answered, once every search it started has ended (a speculative
        search may end after the bestmove)."""
        done, end = [], time.time() + 120
        while True:
            done += self.sf.read()
            if not self.sf.open:
                return done
            if time.time() > end:
                raise TimeoutError(f"Stockfish searches still open: {sorted(self.sf.open)}")
            time.sleep(0.1)

    def _reader(self):
        for line in self.p.stdout:
            self.q.put(line.rstrip("\n"))
        self.q.put(None)

    def _send(self, line):
        try:
            self.p.stdin.write(line + "\n")
            self.p.stdin.flush()
        except OSError as exc:
            raise EngineDied(f"write failed: {exc}") from None

    def _until(self, pred, got):
        end = time.time() + self.timeout
        while True:
            left = end - time.time()
            if left <= 0:
                raise TimeoutError(f"no answer within {self.timeout:.0f}s (last: {got[-1] if got else '-'})")
            try:
                line = self.q.get(timeout=left)
            except queue.Empty:
                continue
            if line is None:
                raise EngineDied(f"engine exited (code {self.p.poll()})")
            got.append(line)
            if pred(line):
                return line

    def converse(self, lines, deepening=False):
        """Sends the lines, waiting where the protocol answers; `go infinite` is stopped after the final block
        (and after the deepened block when Deepening runs). -> (sent, received)."""
        sent, got, batch = [], [], False
        for line in lines:
            self._send(line)
            sent.append(line)
            t = line.split()
            if not t:
                continue
            if t[0] == "uci":
                self._until(lambda s: s == "uciok", got)
            elif t[0] == "isready":
                self._until(lambda s: s == "readyok", got)
            elif t[0] == "go":
                if "infinite" not in t:
                    self._until(lambda s: s.startswith("bestmove"), got)
                    continue
                last = self._until(lambda s: s.startswith("bestmove") or is_final(s), got)
                if last.startswith("bestmove"):
                    continue
                if deepening and last.startswith("info string Toby: "):
                    last = self._until(lambda s: s.startswith(("info string toby deepened", "info string toby deepening stopped",
                                                               "bestmove")), got)
                if not last.startswith("bestmove"):
                    self._send("stop")
                    sent.append("stop")
                    self._until(lambda s: s.startswith("bestmove"), got)
            elif t[:3] == ["toby", "batch", "begin"]:
                batch = True
            elif t[:3] == ["toby", "batch", "end"]:
                batch = False
                self._until(lambda s: s == "info string toby batch end", got)
            elif t[:2] == ["toby", "level"] and not batch:
                self._until(lambda s: s.startswith("info string toby level end"), got)
        return sent, got

    def read_dump(self):
        if not self.dump.exists():
            return []
        with open(self.dump) as fh:
            fh.seek(self.pos)
            text = fh.read()
            self.pos = fh.tell()
        return [json.loads(x) for x in text.splitlines() if x.strip()]

    def close(self):
        try:
            self._send("quit")
            self.p.wait(10)
        except Exception:  # noqa: BLE001
            pass
        if self.p.poll() is None:
            self.p.kill()
            self.p.wait()
        self.err.close()


def case_lines(case):
    if case.get("script"):
        return option_lines(POS.DEFAULT_OPTIONS) + case["script"] + ["isready"]
    go = "go" + (" " + case["go"] if case["go"] else "")
    return option_lines(case["options"]) + ["ucinewgame", "isready", position_line(case["root_fen"], case["moves"]), go]


def level_lines(lv):
    lines = option_lines(lv["options"]) + ["isready"]
    if lv["kind"] == "batch":
        lines.append("toby batch begin")
    for it in lv["items"]:
        lines += [position_line(it["root_fen"], it["moves"]), it["command"]]
    if lv["kind"] == "batch":
        lines.append("toby batch end")
    return lines


def expects_deepening(case):
    o = case["options"]
    return not case.get("script") and o["Deepening"] == "true" and o["Move Evaluations"] == "Toby 2"


def display_of(case):
    return case["tags"].get("display") or case["options"]["Display"]


def run_uci_phase(ref, a, prog, setname, cases, levels, work):
    """Every case and level command through the engines; part files in work/uci. Engine processes are tagged
    `<set>-<run>-<job>-<n>`: unique across the runs that fill one work directory. A case that is not answered cleanly
    closes its engine (its other searches stay a complete sequence) and is retried once on a new one."""
    pdir = work / "uci"
    pdir.mkdir(parents=True, exist_ok=True)
    items = [("case", c) for c in cases] + [("level", lv) for lv in levels]
    items = [it for it in items if not (pdir / f"{it[1]['id']}.json").exists()]
    # expensive first (infinite searches): the engines finish together
    items.sort(key=lambda it: 0 if it[0] == "case" and it[1]["go"] == "infinite" else 1)
    need_handshake = setname == "limits" and not (pdir / "limits-protocol-handshake.json").exists()
    prog.start(f"{setname} uci", len(items))
    if not items and not need_handshake:
        return
    todo = queue.Queue()
    for it in items:
        todo.put(it)
    counter = [0]
    lock = threading.Lock()

    def new_engine(job):
        with lock:
            counter[0] += 1
            tag = f"{setname}-{a.run_id}-{job}-{counter[0]}"
        eng = Engine(ref, work, tag, a.case_timeout)
        write_json(pdir / f"_startup-{tag}.json", {"stockfish": [strip_private(r) for r in eng.boot]})
        if need_handshake:
            p = pdir / "limits-protocol-handshake.json"
            with lock:
                if not p.exists():
                    sent, got = eng.startup
                    write_json(p, {"id": "limits-protocol-handshake", "display": "Standard", "status": "ok",
                                   "sent": sent, "received": norm_uci(got), "dump": []})
        return eng

    def answer(eng, kind, item):
        if kind == "case":
            sent, got = eng.converse(case_lines(item), deepening=expects_deepening(item))
        else:
            sent, got = eng.converse(level_lines(item))
        dump = [norm_dump(d) for d in eng.read_dump()]
        recs = eng.searches()
        slow = sum(1 for r in recs if r["_slow"])
        recs = [strip_private(r) for r in recs]
        bad = [line for line in got if any(u in line for u in UNSTABLE)]
        matched = match_items(item, got, [parses(ref.TU, it["command"]) for it in item["items"]]) if kind == "level" else None
        wrong = check_sf(dump, recs, levels_searched(item, matched) if kind == "level" else [])
        status = (f"unstable: {bad[0]}" if bad else
                  f"unstable: {slow} Stockfish searches ran past {SLOW_MS} ms" if slow else
                  "level answers do not match the commands" if kind == "level" and matched is None else
                  f"Stockfish records do not give the engine's values back (searches {wrong})" if wrong else "ok")
        res = {"id": item["id"], "status": status, "sent": sent, "received": norm_uci(got), "dump": dump, "stockfish": recs}
        if kind == "case":
            res["display"] = display_of(item)
        else:
            res["matched"] = matched
        return res

    def worker(job):
        eng = None
        try:
            while True:
                try:
                    kind, item = todo.get_nowait()
                except queue.Empty:
                    return
                res = None
                for attempt in (1, 2):
                    try:
                        if eng is None:
                            eng = new_engine(job)
                        res = answer(eng, kind, item)
                    except (TimeoutError, EngineDied, OSError) as exc:
                        res = {"id": item["id"], "status": f"error: {type(exc).__name__}: {exc}"}
                    res["attempts"] = attempt
                    if res["status"] == "ok":
                        break
                    if eng is not None:   # its searches end here: no hole in any sequence
                        eng.close()
                    eng = None
                write_json(pdir / f"{item['id']}.json", res)
                prog.tick()
        finally:
            if eng is not None:
                eng.close()

    jobs = max(1, a.jobs)
    if not items:   # only the handshake is missing
        new_engine(0).close()
        return
    with ThreadPoolExecutor(jobs) as ex:
        for f in [ex.submit(worker, j) for j in range(jobs)]:
            f.result()


def strip_private(r):
    return {k: v for k, v in r.items() if not k.startswith("_")}


# ------------------------------------------------------------------------------------------------ layers phase
def board_record(ref, root_fen, moves, b):
    hist = ref.LT.lc0_history(moves, board=ref.chess.Board(root_fen))
    legal = list(b.legal_moves)
    terminal = {}
    for m in legal:   # as toby_uci.T2Children: the child without its move stack
        c = b.copy(stack=False)
        c.push(m)
        if c.is_checkmate():
            terminal[m.uci()] = "checkmate"
        elif c.is_game_over():
            terminal[m.uci()] = "game_over"
    return {"fen": b.fen(), "legal": [m.uci() for m in legal], "san": [b.san(m) for m in legal],
            "halfmove": b.halfmove_clock, "fullmove": b.fullmove_number, "ply": b.ply(), "check": b.is_check(),
            "checkmate": b.is_checkmate(), "stalemate": b.is_stalemate(), "insufficient_material": b.is_insufficient_material(),
            "game_over": b.is_game_over(), "repetitions": [p.reps for p in hist], "ep": [p.ep for p in hist], "terminal": terminal}


def heads_record(ref, enc, bout, feats, summ):
    """The policy graph's inputs and outputs (toby2.heads_math), and the host's answer (Toby2Net.heads)."""
    torch, net = ref.torch, ref.net
    n = net.net
    t = enc["transform"]
    idx = ref.LT.castle_fix(n.vt[t:t + 1].cpu(), enc["planes"])[0, enc["mi"]]
    sq = n.sqt[t].cpu()[enc["mi"]]
    fr = torch.cat([feats, bout["rr"].expand(len(enc["legal"]), -1)], -1)
    with torch.inference_mode():
        logits, wdl = ref.T2.heads_math(n, bout["x"], idx, sq, fr, summ)
    lp, wp = net.heads(enc, bout, feats, summ)
    return {"fr_b64": b64(fr), "summ": floats(summ), "logits": floats(logits), "wdl": floats(wdl),
            "logp": [float(x) for x in lp.tolist()], "wdl_prob": [float(x) for x in wp.tolist()]}, idx, sq


def layers_for(ref, case, root_dump, stats, engine):
    """board, encoding, vocab, net of one case, with the engine's inputs (options, clocks, its values); engine=False:
    the `net` set (synthetic values, the two most probable children computed here)."""
    TU, net, chess = ref.TU, ref.net, ref.chess
    b = ref.board(case["root_fen"], case["moves"])
    out = {"board": board_record(ref, case["root_fen"], case["moves"], b)}
    if not any(b.legal_moves):
        return out
    ref.apply_options(case["options"])
    ref.apply_go(case["go"], b)
    E, opp = TU.side_ratings(b)
    Eo = opp[0] if opp else E
    side, side_c = TU.t2_side(net), TU.t2_side(net, child=True)
    enc = net.encode(b)
    rr, extra = net.extra(E, Eo, side)
    _, extra_c = net.extra(Eo, E, side_c)
    out["encoding"] = {"input_format": net.fmt, "transform": enc["transform"], "planes_b64": b64(enc["planes"][0]),
                       "extra": floats(extra), "extra_child": floats(extra_c), "E": E, "Eo": Eo,
                       "side": floats(side), "side_child": floats(side_c)}
    if root_dump is not None and (root_dump["E"] != E or root_dump["Eo"] != Eo):
        stats["E_mismatch"] = stats.get("E_mismatch", 0) + 1
    bout = net.body(enc, E, Eo, side)
    f0, s0 = net.features(enc, None, E)
    masked, idx, sq = heads_record(ref, enc, bout, f0, s0)
    out["vocab"] = {"moves": [{"uci": u, "vi": int(enc["mi"][j]), "idx": int(idx[j]), "sqf": int(sq[j, 0]), "sqt": int(sq[j, 1])}
                              for j, u in enumerate(enc["legal"])]}
    if engine:   # the engine's own values (a dict in Stockfish's order), else the set's synthetic ones (pairs)
        values = root_dump.get("values") if root_dump is not None else None
    else:
        values = dict(case["values"]) if case.get("values") else None
    valued = None
    if values:
        f, s = net.features(enc, values, E)
        valued, _, _ = heads_record(ref, enc, bout, f, s)
        valued["values"] = [[u, cp] for u, cp in values.items()]
        if root_dump is not None:   # the engine's logp = these heads + the product's blunder penalty
            import numpy as np
            lp = np.asarray(valued["logp"], np.float32)
            cad = ref.T2.TIME_CONTROL_CADENCE[case["options"]["Time Control"]]
            lq, _ = ref.T2.blunder_penalty(lp, enc["legal"], values, E, cad, ref.cfg.get("blunder_penalty"))
            d = float(np.abs(np.asarray(lq, np.float64) - np.asarray(root_dump["logp"], np.float64)).max())
            stats["engine_logp_max_abs"] = max(stats.get("engine_logp_max_abs", 0.0), d)
    term = out["board"]["terminal"]
    if engine:   # the engine's children (T2Children: child_wdl in its batches), in its order, the terminal ones left out
        ev = (root_dump or {}).get("evals2")
        child = [[u, ev["wdl"][u]] for u in ev["moves"] if u not in term] if ev else None
    else:
        import numpy as np
        moves = [u for u in ref.T2.top_moves(enc["legal"], np.asarray(masked["logp"], np.float32), 2) if u not in term]
        child = [[u, list(w)] for u, w in net.child_wdl(b, moves, Eo, E, side_c).items()]
    out["net"] = {"E": E, "Eo": Eo, "masked": masked, "valued": valued, "child_wdl": child}
    return out


def level_detail(ref, lv, uci_part):
    """Per item: `lines`, the received lines that answer it (match_items), and for an answered command its numbers at full
    precision (toby2net.levelgen.GenService.move, as toby_uci.level_move); `error` for a command answered by an error."""
    TU = ref.TU
    out = []
    for k, it in enumerate(lv["items"]):
        m = uci_part["matched"][k]
        d = {"lines": m["lines"]}
        out.append(d)
        if any(ln.startswith("info string toby level error") for ln in m["lines"]):
            d["error"] = True
            continue
        la = TU.parse_level(it["command"].split())
        b = ref.board(it["root_fen"], it["moves"])
        cad = la["cad"] or TU.TC_CADENCE.get(lv["options"]["Time Control"], "classical")
        best, played = la["best"], la["played"]
        if best is None or played is None:   # the engine searched them (or had no Stockfish: none)
            best, played = m["best"], m["played"]
        r = ref.level_service.move(b, la["u"], cad, best, played, la["dist"])
        d.update({"cadence": cad, "best": best, "played": played, "curve": floats(r["curve"]), "move": floats(r["move"]),
                  "loss": None if r["loss"] is None else floats(r["loss"]),
                  "dist": [[u, p] for u, p in r["dist"].items()] if r.get("dist") else None, "p_played": r.get("p_played")})
    return out


def run_layers_phase(ref, prog, setname, cases, levels, work, stats):
    pdir = work / "layers"
    pdir.mkdir(parents=True, exist_ok=True)
    todo = [c for c in cases if c.get("layers", True) and not (pdir / f"{c['id']}.json").exists()]
    ltodo = [lv for lv in levels if not (pdir / f"{lv['id']}.json").exists()]
    prog.start(f"{setname} layers", len(todo) + len(ltodo))
    for c in todo:
        root = None
        if setname != "net":
            part = read_json(work / "uci" / f"{c['id']}.json")
            if not part or part["status"] != "ok":
                prog.tick()
                continue
            searches = [d for d in part["dump"] if "deepened" not in d]
            root = searches[0] if searches else None
        write_json(pdir / f"{c['id']}.json", layers_for(ref, c, root, stats, setname != "net"))
        prog.tick()
    for lv in ltodo:
        part = read_json(work / "uci" / f"{lv['id']}.json")
        if part and part["status"] == "ok":
            write_json(pdir / f"{lv['id']}.json", {"detail": level_detail(ref, lv, part)})
        prog.tick()


# ------------------------------------------------------------------------------------------------ Stockfish exchanges of the engine
def engine_launcher(src, cap_path):
    """This process becomes the reference engine (toby_uci.main, as macos_entry.py runs it), with its Stockfish
    exchanges recorded in cap_path: python-chess's engine log (every line written and read, per process) and,
    around each StockfishCalc search, which engine it is and what it returned. Nothing it answers changes."""
    sys.argv = [str(Path(src) / "toby_uci.py")]
    sys.path.insert(0, src)
    import toby_uci as TU
    fh = open(cap_path, "a", buffering=1)
    lock = threading.Lock()

    def rec(obj):
        with lock:
            fh.write(json.dumps(obj) + "\n")

    class Handler(logging.Handler):
        def emit(self, r):
            if r.msg in ("%s: << %s", "%s: >> %s"):
                try:
                    rec({"pid": r.args[0].transport.get_pid(), "dir": "sent" if "<<" in r.msg else "received", "line": r.args[1]})
                except Exception:  # noqa: BLE001
                    pass

    lg = logging.getLogger("chess.engine")
    lg.setLevel(logging.DEBUG)
    lg.addHandler(Handler(logging.DEBUG))
    lg.propagate = False

    def role(eng):
        if eng is TU.T2.get("eng"):
            return "main"
        if eng is TU._SPEC.get("eng"):
            return "spec"
        if eng is TU.T2.get("spec3"):
            return "spec3"
        if eng is TU.sf_engine:
            return "level"
        if any(eng is e for e in TU.REVIEW_POOL):
            return "review"
        return "other"

    evaluate, extend = TU.StockfishCalc.evaluate, TU.StockfishCalc.extend

    def evaluate_logged(self, b, nodes, on_depth=None):
        pid = self.eng.protocol.transport.get_pid()
        rec({"pid": pid, "begin": 1, "role": role(self), "fen": b.fen(), "nodes": nodes, "legal": b.legal_moves.count(),
             "searchmoves": None})
        r = evaluate(self, b, nodes, on_depth)
        rec({"pid": pid, "end": 1, "values": None if r is None else [[u, cp] for u, cp in r.items()]})
        return r

    def extend_logged(self, b, moves, nodes, cancel=None):
        pid = self.eng.protocol.transport.get_pid()
        rec({"pid": pid, "begin": 2, "role": role(self), "fen": b.fen(), "nodes": nodes, "legal": b.legal_moves.count(),
             "searchmoves": list(moves)})
        r = extend(self, b, moves, nodes, cancel)
        rec({"pid": pid, "end": 2, "values": None if r is None else [[u, cp] for u, cp in r.items()]})
        return r

    TU.StockfishCalc.evaluate, TU.StockfishCalc.extend = evaluate_logged, extend_logged
    TU.main()


class SFLog:
    """The capture file of one engine, read as it grows: one record per finished search, per Stockfish process (its
    role, its order since its launch, every line since its previous search: the launch lines go to its first one)."""

    def __init__(self, path, process):
        self.path, self.process, self.pos = path, process, 0
        self.lines, self.seq, self.names, self.open, self.roles = {}, {}, {}, {}, {}

    def name(self, pid, role):
        if pid not in self.names:
            if role in ("review", "other"):
                k = sum(1 for n in self.names.values() if n.startswith(role))
                self.names[pid] = f"{role}-{k}"
            else:
                self.names[pid] = role
        return self.names[pid]

    def read(self):
        """-> the searches finished since the last call, in the order they finished."""
        if not self.path.exists():
            return []
        with open(self.path) as fh:
            fh.seek(self.pos)
            text = fh.read()
        end = text.rfind("\n") + 1   # a line still being written waits for the next read
        self.pos += len(text[:end].encode())
        done = []
        for raw in text[:end].splitlines():
            r = json.loads(raw)
            pid = r["pid"]
            buf = self.lines.setdefault(pid, {"sent": [], "received": []})
            if "dir" in r:
                buf[r["dir"]].append(r["line"])
            elif "begin" in r:
                self.open[pid] = r
            elif "end" in r:
                b = self.open.pop(pid)
                seq = self.seq.get(pid, 0)
                self.seq[pid] = seq + 1
                name = self.name(pid, b["role"])
                done.append({"engine": f"{self.process}/{name}", "role": name, "process": self.process, "seq": seq, "pass": b["begin"],
                             "fen": b["fen"], "nodes": b["nodes"], "legal": b["legal"], "searchmoves": b["searchmoves"],
                             "sent": buf["sent"], "received": norm_sf(buf["received"]), "values": r["values"],
                             "_slow": slow_search(buf["received"])})
                self.lines[pid] = {"sent": [], "received": []}
        return done


def slow_search(received):
    """A search that ran past three seconds: Stockfish then prints `currmove` lines and may reprint the MultiPV lines
    of an unfinished iteration, which can change the order of the values and the nodes read at a depth."""
    for line in received:
        t = line.split()
        if t[:1] == ["info"] and t[1:2] != ["string"]:
            if "currmove" in t:
                return True
            if "time" in t and t.index("time") + 1 < len(t) and int(t[t.index("time") + 1]) > SLOW_MS:
                return True
    return False


def check_sf(dump, recs, searched):
    """Indices of the engine's searches whose values the recorded Stockfish searches do not give back (pass 1, then
    pass 2 on the candidates in their order, as Toby2Search.run merges them); marks unused speculative searches."""
    bad = []
    used = set()
    searches = [d for d in dump if "deepened" not in d]
    for k, d in enumerate(searches):
        if d.get("values") is None:
            continue
        p1 = [i for i, r in enumerate(recs) if r["pass"] == 1 and r["fen"] == d["fen"] and i not in used]
        if not p1:
            bad.append(k)
            continue
        used.add(p1[0])
        merged = dict(recs[p1[0]]["values"] or [])
        cands = d.get("candidates") or []
        if len(cands) >= 2:
            p2 = [i for i, r in enumerate(recs) if r["pass"] == 2 and r["fen"] == d["fen"] and r["searchmoves"] == cands and i not in used]
            if not p2:
                bad.append(k)
                continue
            used.add(p2[0])
            merged.update({u: cp for u, cp in recs[p2[0]]["values"] or [] if u in merged})
        if list(merged.items()) != list(d["values"].items()):   # the order too: ties break on it
            bad.append(k)
    for fen, best, played, u in searched:
        p1 = [i for i, r in enumerate(recs) if r["pass"] == 1 and r["fen"] == fen and i not in used]
        v = dict(recs[p1[0]]["values"] or []) if p1 else {}
        if not p1 or (max(v.values()), v.get(u)) != (best, played):
            bad.append(f"level {u}")
            continue
        used.add(p1[0])
    for i, r in enumerate(recs):
        r["used"] = i in used
    return bad


def parses(TU, command):
    """Whether toby_uci.parse_level accepts the command (a batch answers the others only at its end)."""
    try:
        TU.parse_level(command.split())
        return True
    except (ValueError, IndexError):
        return False


def match_items(lv, received, ok):
    """Per item of a level case: the lines that answer it (curve, dist and end lines, or error and end lines) and, when
    the engine searched its values, best / played. toby_uci.run_batch answers a command whose syntax is wrong when it
    arrives, before every other answer of the batch, and the others at the batch's end, in command order. ok: what
    `parses` says of each command. None when the lines do not match the commands."""
    blocks, cur = [], []
    for ln in received:
        if ln.startswith(("info string toby level calibration", "info string toby level display")):
            continue
        if ln.startswith(("info string toby level ", "info string toby dist ")):
            cur.append(ln)
            if ln.startswith("info string toby level end"):
                blocks.append(cur)
                cur = []
    order = [k for k, good in enumerate(ok) if not good] + [k for k, good in enumerate(ok) if good]
    if len(blocks) != len(order) or len(order) != len(lv["items"]):
        return None
    out = [None] * len(order)
    for k, blk in zip(order, blocks):
        end = blk[-1].split()
        s = "searched" in end
        out[k] = {"lines": blk, "best": int(end[end.index("best") + 1]) if s else None,
                  "played": int(end[end.index("played") + 1]) if s else None}
    return out


def levels_searched(lv, matched):
    """(fen, best, played, move) of each level command whose values the engine searched itself."""
    import chess
    out = []
    for it, m in zip(lv["items"], matched or []):
        if m is not None and m["best"] is not None:
            b = chess.Board(it["root_fen"])
            for u in it["moves"]:
                b.push_uci(u)
            out.append((b.fen(), m["best"], m["played"], it["command"].split()[3]))
    return out


# ------------------------------------------------------------------------------------------------ merge
def case_record(c):
    r = {"id": c["id"], "root_fen": c["root_fen"], "moves": c["moves"], "options": c["options"], "go": c["go"], "tags": c["tags"]}
    if "values" in c:
        r["values"] = c["values"]
    if c.get("script"):
        r["script"] = c["script"]
    return r


def merge_set(prog, setname, cases, levels, work, out):
    d = out / setname
    d.mkdir(parents=True, exist_ok=True)
    fh = {name: open(d / f"{name}.jsonl", "w") for name in CASE_FILES + ("level", "failures")}
    n_ok, seqs, retried = 0, {}, 0

    def sf_write(cid, recs):
        for r in recs:
            seqs.setdefault(r["engine"], []).append(r["seq"])
            fh["stockfish"].write(jdump({"id": cid, **r}) + "\n")

    try:
        for p in sorted((work / "uci").glob("_startup-*.json")) if setname != "net" else []:   # id "startup": no case
            sf_write("startup", read_json(p)["stockfish"])
        handshake = read_json(work / "uci" / "limits-protocol-handshake.json")
        if handshake:
            fh["uci_standard"].write(jdump({"id": handshake["id"], "sent": handshake["sent"], "received": handshake["received"]}) + "\n")
        for c in cases:
            cid = c["id"]
            u = read_json(work / "uci" / f"{cid}.json") if setname != "net" else {"status": "ok"}
            lay = read_json(work / "layers" / f"{cid}.json") if c.get("layers", True) else {}
            why = None
            if not u or u["status"] != "ok":
                why = (u or {}).get("status", "no engine answer")
            elif lay is None:
                why = "layers missing"
            if why:
                fh["failures"].write(jdump({"id": cid, "reason": why}) + "\n")
                continue
            n_ok += 1
            fh["cases"].write(jdump(case_record(c)) + "\n")
            for name in ("board", "encoding", "vocab", "net"):
                if lay.get(name) is not None:
                    fh[name].write(jdump({"id": cid, **lay[name]}) + "\n")
            if setname != "net":
                sf_write(cid, u["stockfish"])
                retried += u.get("attempts", 1) > 1
                for k, dl in enumerate(u["dump"]):
                    fh["dump"].write(jdump({"id": cid, "seq": k, **dl}) + "\n")
                fh[DISPLAY_FILES[u["display"]]].write(jdump({"id": cid, "sent": u["sent"], "received": u["received"]}) + "\n")
        for lv in levels:
            u = read_json(work / "uci" / f"{lv['id']}.json")
            lay = read_json(work / "layers" / f"{lv['id']}.json")
            if not u or u["status"] != "ok" or lay is None:
                fh["failures"].write(jdump({"id": lv["id"], "reason": (u or {}).get("status", "incomplete")}) + "\n")
                continue
            fh["level"].write(jdump({"id": lv["id"], "kind": lv["kind"], "options": lv["options"], "items": lv["items"],
                                     "sent": u["sent"], "received": u["received"], "detail": lay["detail"]}) + "\n")
            sf_write(lv["id"], u["stockfish"])
    finally:
        for f in fh.values():
            f.close()
    for name in CASE_FILES + ("level", "failures"):   # a set without engine phases has no such file
        p = d / f"{name}.jsonl"
        if p.stat().st_size == 0 and name != "failures":
            p.unlink()
    prog.say(f"{setname}: {n_ok}/{len(cases)} cases written, failures in {d / 'failures.jsonl'}")
    holes = {e: sorted(v) for e, v in seqs.items() if sorted(v) != list(range(len(v)))}
    if holes:   # tests/stockfish.rs replays every engine from its seq 0: a hole breaks it
        raise SystemExit(f"{setname}: Stockfish sequences with holes: {list(holes)[:5]}")
    return {"stockfish_engines": len(seqs), "stockfish_searches": sum(map(len, seqs.values())), "retried": retried}


# ------------------------------------------------------------------------------------------------ math.json, rating.json
def math_fixtures(ref):
    """Dense grids of every formula of src/math.rs, computed by the reference functions themselves."""
    import numpy as np
    TU, T2 = ref.TU, ref.T2
    LG = TU._level_mod()
    LH = LG.LH
    rng = random.Random(7)
    spec = ref.cfg["blunder_penalty"]
    rule = ref.cfg["wdl_correction"]["classical"]
    rule_plain = {"form": "sf_blend", "g0": rule["g0"], "tau": rule["tau"], "deepened_scale": rule["deepened_scale"]}
    rules = {"classical": rule, "sf_blend": rule_plain}   # the product's wdl_correction, and the same with the other form
    edge = [0, 1, 50, 999, 1999, 2000, 2001, 2999, 8999, 9000, 9001, 9999, 10000, 10001, 20000]
    xs = sorted(set([s * e for e in edge for s in (1, -1)] + list(range(-12000, 12001, 250)) + [0.5, -123.25, 1e-9]))
    out = {"reference_commit": REFERENCE_COMMIT, "generated_by": "scripts/golden.py", "y60_rules": rules,
           "blunder_penalty_spec": spec}
    out["expected_score"] = [{"R": R, "x": x, "y": T2.expected_score(R, x)} for R in range(400, 3601, 200) for x in xs]
    knots = [(spec["classical"]["knots_E"], spec["classical"]["knots_beta"], list(range(0, 4001, 5)))]
    for _ in range(10):
        n = rng.randint(2, 7)
        kx = sorted(rng.sample(range(800, 3200, 25), n))
        ky = [rng.choice([0.0, rng.uniform(0, 0.1)]) for _ in range(n)]
        if rng.random() < 0.5:
            ky.sort()
        knots.append((kx, ky, [rng.uniform(0, 4000) for _ in range(100)] + kx))
    out["pchip"] = [{"knots_E": kx, "knots_beta": ky, "slopes": floats(T2._pchip_slopes(np.asarray(kx, float), np.asarray(ky, float))),
                     "E": E, "beta": [T2.pchip_flat(kx, ky, e) for e in E]} for kx, ky, E in knots]
    out["penalty_beta"] = [{"E": e, "cadence": c, "beta": T2.penalty_beta(spec, e, c)}
                           for c in ("classical", "rapid", "blitz", "bullet") for e in range(0, 4001, 100)]
    bp = []
    for k in range(60):
        L = rng.randint(1, 30)
        legal = [f"m{j}" for j in range(L)]
        lg = np.array([rng.gauss(0, 2) for _ in range(L)])
        logp = (lg - lg.max() - np.log(np.exp(lg - lg.max()).sum())).astype(np.float32)
        values = {u: (rng.choice([10000, -10000]) if rng.random() < 0.05 else int(rng.gauss(0, 400))) for u in legal}
        E, cad = rng.uniform(400, 3600), rng.choice(["classical", "classical", "rapid", "blitz"])
        lq, beta = T2.blunder_penalty(logp, legal, values if k % 10 else {}, E, cad, spec)
        bp.append({"E": E, "cadence": cad, "legal": legal, "logp": floats(logp), "values": [[u, v] for u, v in values.items()] if k % 10 else [],
                   "lq": floats(np.asarray(lq)), "beta": beta})
    out["blunder_penalty"] = bp
    vms = sorted(set([0, 1, -1, 100, -100, 2000, -2000, 2001, -2001, 9000, -9000, 10000, -10000] + list(range(-3000, 3001, 100))))
    pairs = [(2000, 2000), (1500, 2400), (2600, 1800), (900, 1400), (3500, 3000)]
    out["y60_share"] = [{"v_m": v, "E_child": ec, "E_opp": eo, "rule": name, "s": TU.y60_share(v, ec, eo, r)}
                        for name, r in rules.items() for ec, eo in pairs for v in vms]
    yc = []
    for _ in range(300):
        w = [rng.random() for _ in range(3)]
        if rng.random() < 0.1:
            w[rng.randrange(3)] = 0.0
        s = sum(w) or 1.0
        c = [x / s for x in w]
        v, ec, eo = int(rng.gauss(0, 600)), rng.uniform(600, 3600), rng.uniform(600, 3600)
        name = rng.choice(["classical", "classical", "sf_blend"])
        r, sc = rules[name], rng.choice([1.0, float(rule["deepened_scale"])])
        yc.append({"c": c, "v_m": v, "E_child": ec, "E_opp": eo, "rule": name, "scale": sc, "out": TU.y60_correct(c, v, ec, eo, r, scale=sc)})
    out["y60_correct"] = yc
    out["deepen"] = deepen_grid(ref, rng, rule)
    qs = sorted(set([k / 1000 for k in range(-1000, 1001)] + [0.99, -0.99, 0.991, -0.991, 1.5, -1.5]))
    out["q_to_cp"] = [{"q": q, "cp": TU.q_to_cp(q)} for q in qs]
    spl = []
    for _ in range(40):
        sf = {f"m{j}": (rng.choice([10000, -10000]) if rng.random() < 0.1 else int(rng.gauss(0, 500))) for j in range(rng.randint(1, 12))}
        lee, root = TU._sf_pseudo_leela(sf)
        spl.append({"sf": [[u, v] for u, v in sf.items()], "lee": [[u, list(v)] for u, v in lee.items()], "root": list(root) if root else None})
    out["sf_pseudo_leela"] = spl
    rounds = sorted(set([k / 2 for k in range(-20, 21)] + [rng.uniform(-2000, 2000) for _ in range(100)] + [0.4999999, 2.5000001, 1000 * 0.0005]))
    out["round"] = [{"x": x, "r": int(round(x))} for x in rounds]
    vals = sorted(set([0.0, 1e-7, 2.5e-5, 5e-5, 0.00005, 0.000049999, 0.12345, 0.125, 0.375, 0.5, 0.99995, 0.999995, 1.0, 2.675,
                       12.345, 99.95, 99.995, 1234.5678, -0.0, -0.00004, -0.125, -0.5, -1.0, -0.99995]
                      + [rng.uniform(-1.5, 1.5) for _ in range(30)] + [rng.uniform(0, 100) for _ in range(20)]))
    specs = (".1f", ".2f", ".3f", ".4f", ".5f", "+.4f", "5.2f", "5.3f", "7.4f", "8.5f", ".6g", ".10g")
    out["format"] = [{"x": x, "spec": s, "text": format(x, s)} for x in vals for s in specs]
    cs = []
    for _ in range(80):
        L = rng.randint(1, 50)
        legal = [f"m{j}" for j in range(L)]
        lg = [round(rng.gauss(0, 2), 1) for _ in range(L)]   # rounded: ties
        a = np.array(lg)
        lp = (a - a.max() - np.log(np.exp(a - a.max()).sum())).astype(np.float32)
        extra = rng.sample(legal, min(L, rng.randint(0, 2))) + (["zz"] if rng.random() < 0.1 else [])
        cs.append({"legal": legal, "logp": floats(lp), "extra": extra, "child_set": T2.child_set(legal, lp, extra=extra),
                   "top_moves": T2.top_moves(legal, lp, 3)})
    out["child_set"] = {"mass": T2.CHILD_MASS, "kmin": T2.CHILD_MIN, "cases": cs}
    vc = []
    for _ in range(100):
        legal = [f"m{j}" for j in range(rng.randint(1, 20))]
        base = {u: int(rng.gauss(0, 300)) for u in legal}
        if rng.random() < 0.3 and len(legal) > 1:
            base[legal[1]] = base[legal[0]]   # tie in Stockfish's top 2
        top3 = rng.sample(legal + ["zz"], min(3, len(legal) + 1))
        vc.append({"top3": top3, "base": [[u, v] for u, v in base.items()], "candidates": T2.v2_candidates(top3, base)})
    out["v2_candidates"] = vc
    out["time_budget"] = time_budget_grid(ref, rng)
    out["level"] = level_math(LG, LH, rng)
    out["deepen_w"] = TU.DEEPEN_W
    return out


def deepen_grid(ref, rng, rule):
    """toby_uci.deepen itself, its searches and its output stubbed: the blend of the next positions' lines."""
    TU, chess = ref.TU, ref.chess
    fens = [chess.STARTING_FEN, POS.R0_W, "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", "7k/5Q2/6K1/8/8/8/8/8 w - - 0 1"]
    saved = (TU.evaluate_position, TU.emit, TU.out, TU.t2_on, TU.y60_spec)
    res = []
    try:
        for k in range(80):
            b = chess.Board(fens[k % len(fens)])
            legal = [m.uci() for m in b.legal_moves]
            w = [rng.random() ** 3 for _ in legal]
            dist = {u: x / sum(w) for u, x in zip(legal, w)}
            listed = rng.sample(legal, rng.randint(1, min(8, len(legal))))
            views = {}
            for u in listed:
                d = rng.random()
                views[u] = (rng.uniform(-(1 - d), 1 - d), d)
            nested = {}
            for u in listed:
                if rng.random() < 0.1:
                    nested[u] = None
                else:
                    d = rng.random()
                    nested[u] = (rng.uniform(-(1 - d), 1 - d), d)
            y60 = k % 2 == 1
            raw = {}
            for u in listed:
                if y60 and rng.random() < 0.8:
                    c = [rng.random() for _ in range(3)]
                    s = sum(c)
                    raw[u] = (tuple(x / s for x in c), None if rng.random() < 0.15 else int(rng.gauss(0, 500)),
                              rng.uniform(800, 3200), rng.uniform(800, 3200))
            got = {}
            TU.EV_LAST.clear()
            TU.EV_LAST.update(views)
            TU.Y60_RAW.clear()
            TU.Y60_RAW.update(raw)
            TU.evaluate_position = lambda c, nested=nested: nested.get(c.peek().uci())
            TU.emit = lambda *a_, **kw: got.update(evals=kw.get("evals"), root_eval=kw.get("root_eval"))
            TU.out = lambda s: None
            TU.t2_on = lambda: False
            TU.y60_spec = (lambda: rule) if y60 else (lambda: None)
            TU.stop_flag.clear()
            TU.deepen(b, dist, 0.0)
            res.append({"fen": b.fen(), "dist": [[u, p] for u, p in dist.items()], "views": {u: list(v) for u, v in views.items()},
                        "nested": {u: (list(v) if v else None) for u, v in nested.items()},
                        "raw": {u: [list(v[0]), v[1], v[2], v[3]] for u, v in raw.items()}, "y60": y60,
                        "upd": {u: list(v) for u, v in (got.get("evals") or {}).items()},
                        "root_eval": list(got["root_eval"]) if got.get("root_eval") else None})
    finally:
        TU.evaluate_position, TU.emit, TU.out, TU.t2_on, TU.y60_spec = saved
        TU.EV_LAST.clear()
        TU.Y60_RAW.clear()
    return res


def time_budget_grid(ref, rng):
    TU, chess = ref.TU, ref.chess
    gos = ["", "infinite", "movetime 0", "movetime 1", "movetime 150", "movetime 549", "movetime 550", "movetime 750",
           "movetime 600000", "wtime 9999 btime 1", "wtime 10000 btime 10000", "wtime 5000", "btime 5000", "wtime 0 btime 0",
           "wtime 300000 btime 5000 movestogo 1", "wtime 300000 btime 5000 movestogo 0", "wtime 3600000 btime 3600000 winc 30000 binc 30000",
           "wtime 1800000 btime 1800000 winc 30000", "wtime abc btime 1000", "wtime 1000 btime", "nodes 1000", "depth 12",
           "wtime 60000 btime 60000 winc 1000 binc 2000 movestogo 40", "winc 2000 binc 3000", "movetime 1000 wtime 5000 btime 5000"]
    for _ in range(80):
        gos.append(POS.clock_go(rng, rng.choice([chess.WHITE, chess.BLACK]), rng.randint(0, 7_200_000), rng.choice([0, 1000, 30000]),
                                movestogo=rng.choice([None, None, 1, 25])))
    out = []
    for g in gos:
        t = ("go " + g).split()
        for turn in (chess.WHITE, chess.BLACK):
            try:
                budget = TU.time_budget(t, turn)
            except (ValueError, IndexError) as exc:
                budget = f"error: {type(exc).__name__}"
            clk = TU.go_clock(t, turn)
            out.append({"go": g, "turn": "w" if turn else "b", "budget": budget, "clock": list(clk) if clk else None,
                        "inc": go_inc(t, turn)})
    return out


def level_math(LG, LH, rng):
    grid = sorted(set([0, 1, -1, 50, -50, 300, -300, 1999, 2000, 2001, -2000, 9999, 10000, -10000, 10001, -10001, 25000]
                      + [int(rng.gauss(0, 600)) for _ in range(20)]))
    lb = [{"best": b, "played": p, "bin": list(LG.loss_bin(b, p))} for b in grid for p in grid]
    lb += [{"best": None, "played": 10, "bin": list(LG.loss_bin(None, 10))}]
    es = [{"R": r, "cp": c, "es": LH.expected_score(r, c)} for r in (1500.0, 2000.0, 2500.0) for c in grid + [-700000.0, 700000.0]]
    sc = [{"v": v, "cp": LH.score_to_cp(v)} for v in grid + [9999.5, -10000.5]]
    cv = []
    for _ in range(50):
        args = (rng.random(), rng.randint(0, 300), rng.choice(LH.CADS), rng.randint(1, 218), rng.uniform(0, 4))
        cv.append({"args": list(args), "ctx": LG.ctx_vec(*args)})
    return {"loss_bins": list(LG.LOSS_BINS), "loss_bin": lb, "expected_score": es, "score_to_cp": sc, "ctx_vec": cv,
            "grid": [float(x) for x in LG.GRID], "level_grid": list(range(1200, 3001, 50))}


def rating_fixtures(ref):
    TU, chess = ref.TU, ref.chess
    sources = ["FIDE"] + list(POS.PLATFORMS)
    out = {"reference_commit": REFERENCE_COMMIT}
    out["to_fide"] = [{"source": s, "rating": r, "E": TU.strength_E(r, s)} for s in sources for r in range(0, 3601, 10)]
    st = []
    for s in sources:
        TU.opts["source"] = s
        for E in [float(x) for x in range(0, 3601, 50)] + [1399.5, 1400.0, 1400.5, 1659.9, 1660.0]:
            st.append({"source": s, "E": E, "text": TU.strength_text(E)})
    out["strength_text"] = st
    rng = random.Random(11)
    combos = [(w, b) for w in (0, 1, 600, 2000, 3600) for b in (0, 1, 600, 2499, 2501, 3600)]
    combos += [(rng.choice([0, rng.randint(1, 3600)]), rng.choice([0, rng.randint(1, 3600)])) for _ in range(20)]
    sr = []
    for w, bl in combos:
        for s in sources:
            for tc in POS.TIME_CONTROLS:
                for turn in (chess.WHITE, chess.BLACK):
                    TU.opts.update(white_rating=w, black_rating=bl, source=s, mode=tc)
                    b = chess.Board()
                    b.turn = turn
                    E, opp = TU.side_ratings(b)
                    sr.append({"white": w, "black": bl, "source": s, "time_control": tc, "turn": "w" if turn else "b",
                               "E": E, "Eo": opp[0] if opp else None, "venue": TU.venue()})
    out["side_ratings"] = sr
    TU.opts.update(white_rating=0, black_rating=0, source="FIDE", mode="Classical")
    return out


# ------------------------------------------------------------------------------------------------ committed subset
def ci_subset(prog, out, ci_dir):
    """tests/fixtures: everything this run wrote (math.json, rating.json, every file of each set) for the cases of
    ci_selection, run whole (--jobs 1: one engine, every Stockfish process with all its searches, in order, as
    tests/stockfish.rs replays them). Stops if a case failed or above CI_TOTAL_MAX."""
    if ci_dir.exists():
        shutil.rmtree(ci_dir)
    ci_dir.mkdir(parents=True)
    for name in ("math.json", "rating.json"):
        if (out / name).exists():
            shutil.copy(out / name, ci_dir / name)
    for setname in ("limits", "e2e", "net"):
        d = out / setname
        if (d / "cases.jsonl").exists():
            if (d / "failures.jsonl").stat().st_size:
                raise SystemExit(f"committed subset: failures in {setname} ({d / 'failures.jsonl'})")
            (ci_dir / setname).mkdir()
            for f in d.glob("*.jsonl"):
                if f.stem != "failures":
                    shutil.copy(f, ci_dir / setname / f.name)
            prog.say(f"ci subset {setname}: {sum(1 for _ in open(d / 'cases.jsonl'))} cases")
    total = sum(f.stat().st_size for f in ci_dir.rglob("*") if f.is_file())
    prog.say(f"ci subset total {total / 1e6:.2f} MB in {ci_dir}")
    if total >= CI_TOTAL_MAX:
        raise SystemExit(f"committed subset {total} bytes, over {CI_TOTAL_MAX}: shorten ci_selection")


def set_limit(spec, setname):
    """--limit: one number for every set, or set=number pairs (a case set not named: no limit; any other name stops)."""
    if "=" not in spec:
        return int(spec)
    pairs = dict(p.split("=", 1) for p in spec.split(",") if p)
    unknown = sorted(set(pairs) - {"limits", "e2e", "net"})
    if unknown:
        raise SystemExit(f"--limit: no case set {unknown}")
    return int(pairs.get(setname, 0))


def ci_selection(setname, cases, levels):
    """The cases of the committed subset: the first case of every limits family, CI_LIMITS_EXTRA (protocol scripts, a
    `go infinite` with its `deepened` block) and every limits level command (errors, both batches); the first e2e and
    net cases and e2e level commands (CI_FIRST)."""
    if setname == "limits":
        keep, seen = set(CI_LIMITS_EXTRA), set()
        missing = keep - {c["id"] for c in cases}
        if missing:
            raise SystemExit(f"committed subset: no case {sorted(missing)}")
        for c in cases:
            if c["tags"]["family"] not in seen:
                seen.add(c["tags"]["family"])
                keep.add(c["id"])
        return [c for c in cases if c["id"] in keep], levels
    if setname == "e2e":
        return cases[:CI_FIRST["e2e"]], levels[:CI_FIRST["e2e_level"]]
    return cases[:CI_FIRST["net"]], levels


# ------------------------------------------------------------------------------------------------ main
def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--engine-launcher":   # how Engine starts the reference
        src = sys.argv[sys.argv.index("--toby-src") + 1] if "--toby-src" in sys.argv else os.environ.get("TOBY_SRC", "/opt/toby")
        engine_launcher(src, sys.argv[2])
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output directory (not $TOBY_FIXTURES for a partial run)")
    ap.add_argument("--set", default="all", help=f"comma list of {', '.join(SETS)}, 'all' or 'none'")
    ap.add_argument("--limit", default="0", help="first N cases and first N level commands of each set, or per set: 'limits=24,e2e=10,net=8' (0: all)")
    ap.add_argument("--jobs", type=int, default=2, help="engines in parallel (each: 2 torch threads, 2 Stockfish)")
    ap.add_argument("--threads", type=int, default=2, help="torch threads of this process (2, as the engine's network)")
    ap.add_argument("--case-timeout", type=float, default=900.0, help="seconds, per wait for the engine")
    ap.add_argument("--ci-subset", action="store_true", help="run the committed subset's cases (ci_selection) and write it")
    ap.add_argument("--ci-dir", help="default: <out>/ci (copied to tests/fixtures by hand)")
    ap.add_argument("--fresh", action="store_true", help="forget the parts of an earlier run")
    ap.add_argument("--keep-work", action="store_true", help="keep <out>/.work (parts, engine logs) after the merge")
    ap.add_argument("--toby-src", default=os.environ.get("TOBY_SRC", "/opt/toby"))
    ap.add_argument("--weights", default=os.environ.get("TOBY_WEIGHTS", "/opt/toby/nets/toby2_b.pt"))
    ap.add_argument("--stockfish", default=os.environ.get("STOCKFISH", "/opt/stockfish/stockfish"))
    a = ap.parse_args()
    a.run_id = time.strftime("%H%M%S")   # tags this run's engine processes (unique across resumed runs)
    sets = list(SETS) if a.set == "all" else [] if a.set == "none" else [s.strip() for s in a.set.split(",") if s.strip()]
    for s in sets:
        if s not in SETS:
            raise SystemExit(f"unknown set {s}")
    for s in ("limits", "e2e", "net"):
        set_limit(a.limit, s)   # stops on a name that is not a case set
    if a.ci_subset and a.limit != "0":
        raise SystemExit("--ci-subset chooses its cases: no --limit with it")
    out = Path(a.out)
    full = os.environ.get("TOBY_FIXTURES")
    if (a.limit != "0" or a.ci_subset or a.set != "all") and full and out.resolve() == Path(full).resolve():
        raise SystemExit(f"a partial run writes elsewhere than $TOBY_FIXTURES ({full}): give another --out")
    out.mkdir(parents=True, exist_ok=True)
    work = out / ".work"
    if a.fresh and work.exists():
        shutil.rmtree(work)
    work.mkdir(exist_ok=True)
    prog = Progress(out / "progress.txt")
    prog.say(f"golden.py {' '.join(sys.argv[1:])}")
    run_path = out / "run.json"
    run = read_json(run_path) or {}
    t_all = time.time()
    ref = Reference(a) if sets else None
    if ref is not None:
        run.update({"reference_commit": REFERENCE_COMMIT, "environment": ref.environment, "threads": ref.threads,
                    "jobs": a.jobs, "limit": a.limit, "ci_subset": a.ci_subset, "run_id": a.run_id})
    data = None
    if any(s in sets for s in ("limits", "e2e", "net")):
        t = time.time()
        data = POS.build(work / "sources", log=prog.say)
        write_json(out / "sources.json", data["sources"])
        run.setdefault("durations_s", {})["positions"] = round(time.time() - t, 1)
    for s in sets:
        t = time.time()
        stats = {}
        if s == "math":
            write_json(out / "math.json", math_fixtures(ref))
        elif s == "rating":
            write_json(out / "rating.json", rating_fixtures(ref))
        else:
            cases, levels = data[s]["cases"], data[s]["level"]
            n = set_limit(a.limit, s)
            if n:
                cases, levels = cases[:n], levels[:n]
            if a.ci_subset:
                cases, levels = ci_selection(s, cases, levels)
            swork = work / s
            if s != "net":
                ts = time.time()
                run_uci_phase(ref, a, prog, s, cases, levels, swork)
                stats["uci_s"] = round(time.time() - ts, 1)
            ts = time.time()
            run_layers_phase(ref, prog, s, cases, levels, swork, stats)
            stats["layers_s"] = round(time.time() - ts, 1)
            stats.update(merge_set(prog, s, cases, levels, swork, out))
            stats["cases"], stats["levels"] = len(cases), len(levels)
            stats["failures"] = sum(1 for _ in open(out / s / "failures.jsonl"))
            if not a.keep_work:
                shutil.rmtree(swork, ignore_errors=True)
        stats["total_s"] = round(time.time() - t, 1)
        run.setdefault("sets", {})[s] = stats
        prog.say(f"{s}: done {stats}")
        write_json(run_path, run)
    if not a.keep_work:
        shutil.rmtree(work / "sources", ignore_errors=True)
    if a.ci_subset:
        ci_subset(prog, out, Path(a.ci_dir) if a.ci_dir else out / "ci")
    prog.say(f"all done in {(time.time() - t_all) / 60:.1f} min")


if __name__ == "__main__":
    main()
