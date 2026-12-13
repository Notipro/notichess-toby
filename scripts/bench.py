# Copyright (C) 2026 NotiChess contributors
# SPDX-License-Identifier: AGPL-3.0-only
"""Speed bench of the port against the reference Toby 2 (docs/CONTRACT.md), standard library only: it also runs on
a machine without the reference (one `--engine rust=...`).

    python3 scripts/bench.py --build --positions 20 \
        --engine python="python3 /opt/toby/toby_uci.py" --engine rust=$CARGO_TARGET_DIR/release/notichess-toby
    python3 scripts/bench.py --self-test

Per engine: load time (`isready` to `readyok`, mean of 3 fresh processes), peak memory of the engine process, and per
position the delay from `go` to the first line of the provisional block, to the end of the answer, and to `bestmove`.
Positions: the `e2e` cases of $TOBY_FIXTURES (or tests/fixtures), seeded, phases mixed. Engines alternate position by
position (A B, then B A, ...) with the same options; the first positions are a warm-up and are dropped.

The `go` is the same for both engines and never cuts the search by the clock: with Deepening off, `go movetime 600000`
(the budget is far above any search, the engine answers when it is done, as the e2e fixtures do for long cases); with
Deepening on, `go infinite`, the only form that runs it, stopped by us right after the answer is complete (the
`deepened` line). The engine's own answer lines are the clock then: `answer_s` is the one to compare, `best_s` also
holds each engine's reaction time to `stop`.
"""

import argparse
import json
import math
import os
import platform
import queue
import random
import shlex
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
# As golden.py starts the reference: every search reaches Stockfish, no third speculative engine.
ENGINE_ENV = {"TOBY_SF_CACHE_SIZE": "0", "TOBY2_SPEC3_MIN_CORES": "0", "PYTHONHASHSEED": "0"}
LONG_MOVETIME_MS = 600000
LOADS = 3
# Same as positions.DEFAULT_OPTIONS, apart from what each position and the command line set.
BASE_OPTIONS = {"Display": "Standard", "MultiPV": "500", "UCI_ShowWDL": "true", "Provisional Lines": "true",
                "Move Evaluations": "Toby 2", "Position Evaluation": "Toby 2", "Base Time": "0", "Increment": "-1"}
CASE_OPTIONS = ("White Rating", "Black Rating", "Rating Source", "Time Control")
START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


class BenchError(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------------ lines and stats
def is_header(line):
    """The rating line printed before any block: not the block's first line."""
    return line.startswith("info string Toby 2: rating")


def is_answer(line):
    """The line that ends the search's answer (golden.is_final): a `Toby: ` final block, or a fallback message."""
    return (line.startswith("info string Toby: ") or line.startswith("info string Toby 2 unavailable")
            or (line.startswith("info string Toby 2: ") and " answers" in line))


def is_deepened(line):
    return line.startswith(("info string toby deepened", "info string toby deepening stopped"))


def device_of_path(line):
    """`device` of an `info string toby path {...}` line (the port says cpu, cuda or metal; the reference, cpu)."""
    try:
        return json.loads(line[len("info string toby path"):]).get("device")
    except ValueError:
        return None


def percentile(values, p):
    """Nearest rank."""
    s = sorted(values)
    return s[max(0, math.ceil(p / 100 * len(s)) - 1)]


def stats(values):
    v = [x for x in values if x is not None]
    if not v:
        return None
    return {"n": len(v), "median": statistics.median(v), "p90": percentile(v, 90), "max": max(v)}


# ------------------------------------------------------------------------------------------------ engine process
class Engine:
    """One engine process: lines read (and stamped) by a thread, every wait bounded."""

    def __init__(self, name, cmd, env, cwd, timeout):
        self.name, self.timeout = name, timeout
        self.q = queue.Queue()
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  text=True, encoding="utf-8", bufsize=1, env=env, cwd=cwd)
        self.peak_sampled = 0
        threading.Thread(target=self._reader, daemon=True).start()
        if not os.path.exists(f"/proc/{self.p.pid}/status"):
            threading.Thread(target=self._sampler, daemon=True).start()
        self.send("uci")
        self.wait(lambda s: s == "uciok")

    def _reader(self):
        for line in self.p.stdout:
            self.q.put((time.perf_counter(), line.rstrip("\n")))
        self.q.put((time.perf_counter(), None))

    def _sampler(self):
        """No /proc (macOS): the peak of the resident size seen every 20 ms, a lower bound of the real peak."""
        while self.p.poll() is None:
            try:
                r = subprocess.run(["ps", "-o", "rss=", "-p", str(self.p.pid)], capture_output=True, text=True)
                self.peak_sampled = max(self.peak_sampled, int(r.stdout.strip() or 0))
            except (ValueError, OSError):
                pass
            time.sleep(0.02)

    def send(self, line):
        try:
            self.p.stdin.write(line + "\n")
            self.p.stdin.flush()
        except OSError as exc:
            raise BenchError(f"{self.name}: write failed: {exc}") from None

    def wait(self, pred):
        """-> (timestamp, line) of the first line satisfying pred; BenchError on timeout or exit."""
        end = time.perf_counter() + self.timeout
        while True:
            left = end - time.perf_counter()
            if left <= 0:
                raise BenchError(f"{self.name}: no answer within {self.timeout:.0f}s")
            try:
                ts, line = self.q.get(timeout=left)
            except queue.Empty:
                continue
            if line is None:
                raise BenchError(f"{self.name}: engine exited (code {self.p.poll()})")
            if pred(line):
                return ts, line

    def setup(self, options):
        """Options, then `isready` to `readyok`. -> seconds."""
        for k, v in options.items():
            self.send(f"setoption name {k} value {v}")
        t0 = time.perf_counter()
        self.send("isready")
        ts, _ = self.wait(lambda s: s == "readyok")
        return ts - t0

    def search(self, case, deepening):
        """One position, from `ucinewgame` to `bestmove`. -> {first_s, answer_s, best_s, move}."""
        for k in CASE_OPTIONS:
            self.send(f"setoption name {k} value {case['options'][k]}")
        self.send("ucinewgame")
        self.send("isready")
        self.wait(lambda s: s == "readyok")
        self.send(case["position"])
        end = time.perf_counter() + self.timeout
        t0 = time.perf_counter()
        self.send("go infinite" if deepening else f"go movetime {LONG_MOVETIME_MS}")
        first = answer = device = None
        stopped = False
        while True:
            left = end - time.perf_counter()
            if left <= 0:
                raise BenchError(f"{self.name}: position {case['id']} not answered within {self.timeout:.0f}s")
            try:
                ts, line = self.q.get(timeout=left)
            except queue.Empty:
                continue
            if line is None:
                raise BenchError(f"{self.name}: engine exited (code {self.p.poll()}) on {case['id']}")
            if line.startswith("info string toby path"):
                device = device_of_path(line)
            if line.startswith("bestmove"):
                if answer is None:
                    answer = ts
                parts = line.split()
                return {"first_s": None if first is None else first - t0, "answer_s": answer - t0,
                        "best_s": ts - t0, "move": parts[1] if len(parts) > 1 else None, "device": device}
            if first is None and not is_header(line) and line.startswith("info"):
                first = ts
            if answer is None and is_answer(line):
                # With Deepening the answer is complete at the `deepened` line, unless the fallback says no block follows.
                if not (deepening and line.startswith("info string Toby: ")):
                    answer = ts
            elif answer is None and is_deepened(line):
                answer = ts
            if answer is not None and deepening and not stopped:
                self.send("stop")
                stopped = True

    def peak_kb(self):
        """VmHWM of the engine process (its own, Stockfish's children apart); sampled resident size without /proc."""
        try:
            for ln in open(f"/proc/{self.p.pid}/status"):
                if ln.startswith("VmHWM:"):
                    return int(ln.split()[1]), "VmHWM"
        except OSError:
            pass
        if self.peak_sampled:
            return self.peak_sampled, "ps-sampled"
        import resource
        div = 1 if sys.platform != "darwin" else 1024
        return resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss // div, "getrusage"

    def close(self):
        try:
            self.send("quit")
            self.p.wait(10)
        except Exception:  # noqa: BLE001
            pass
        if self.p.poll() is None:
            self.p.kill()
            self.p.wait()


# ------------------------------------------------------------------------------------------------ positions
def find_fixtures(arg):
    for c in (arg, os.environ.get("TOBY_FIXTURES"), str(ROOT / "tests" / "fixtures")):
        if c and (Path(c) / "e2e" / "cases.jsonl").exists():
            return Path(c)
    raise BenchError("no e2e cases: set TOBY_FIXTURES or --fixtures")


def position_line(root_fen, moves):
    s = "position startpos" if root_fen == START_FEN else f"position fen {root_fen}"
    return s + (" moves " + " ".join(moves) if moves else "")


def pick_positions(fixtures, n, seed):
    """n e2e cases, seeded, the phases taken in turn (opening, middlegame, endgame...)."""
    groups = {}
    for ln in open(fixtures / "e2e" / "cases.jsonl"):
        c = json.loads(ln)
        if c.get("script"):
            continue
        groups.setdefault(c["tags"].get("phase", "?"), []).append(c)
    rng = random.Random(seed)
    for k in sorted(groups):
        groups[k].sort(key=lambda c: c["id"])
        rng.shuffle(groups[k])
    out = []
    while len(out) < n and any(groups.values()):
        for k in sorted(groups):
            if groups[k] and len(out) < n:
                out.append(groups[k].pop())
    return [{"id": c["id"], "phase": c["tags"].get("phase", "?"), "position": position_line(c["root_fen"], c["moves"]),
             "options": c["options"]} for c in out]


# ------------------------------------------------------------------------------------------------ run
def parse_engines(specs, device="cpu"):
    target = str(Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target"))) + ("-gpu" if device == "gpu" else "")
    default = {"python": "python3 /opt/toby/toby_uci.py", "rust": str(Path(target) / "release" / "notichess-toby")}
    out = {}
    for s in specs or list(default):
        name, _, cmd = s.partition("=")
        if not name or not (cmd or default.get(name)):
            raise BenchError(f"--engine {s!r}: NAME=CMD expected")
        out[name] = shlex.split(cmd or default[name])
    return out


def engine_env():
    env = os.environ.copy()
    env.update(ENGINE_ENV)
    # The reference reads these two names; the port reads STOCKFISH and TOBY_MODELS (inherited).
    if os.environ.get("STOCKFISH"):
        env["TOBY_STOCKFISH"] = os.environ["STOCKFISH"]
    if os.environ.get("TOBY_WEIGHTS"):
        env["TOBY2_WEIGHTS"] = os.environ["TOBY_WEIGHTS"]
    env.pop("TOBY_LOG", None)
    return env


def say(msg):
    print(msg, file=sys.stderr, flush=True)


def run(a):
    cmds = parse_engines(a.engine, a.device)
    notes = []
    if a.device == "gpu" and "python" in cmds:
        del cmds["python"]
        notes.append("device gpu: the reference is not measured (its torch is CPU only); the port alone")
    if a.build:
        cmd, benv = ["cargo", "build", "--release", "--locked"], os.environ.copy()
        if a.device == "gpu":   # a binary without the GPU runtime falls back to the CPU: its own target folder
            cmd += ["--features", "metal" if sys.platform == "darwin" else "cuda"]
            benv["CARGO_TARGET_DIR"] = str(Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target"))) + "-gpu"
            if "rust" in cmds:   # the default binary is the one just built
                notes.append(f"gpu build in {benv['CARGO_TARGET_DIR']}")
        say(" ".join(cmd))
        if subprocess.run(cmd, cwd=ROOT, env=benv).returncode:
            raise BenchError("cargo build failed")
    cases = pick_positions(find_fixtures(a.fixtures), a.positions + a.warmup, a.seed)
    if len(cases) < a.positions + a.warmup:
        notes.append(f"only {len(cases)} positions available for {a.positions} asked (+{a.warmup} warm-up)")
    warm, cases = cases[:a.warmup], cases[a.warmup:]
    options = dict(BASE_OPTIONS, Deepening="true" if a.deepening == "on" else "false",
                   **{"Network Device": "GPU" if a.device == "gpu" else "CPU", "Network Threads": str(a.threads)})
    env = engine_env()
    cwd = os.environ.get("TOBY_SRC") if os.path.isdir(os.environ.get("TOBY_SRC", "")) else None
    res = {"meta": {"date": time.strftime("%Y-%m-%dT%H:%M:%S"), "host": platform.platform(), "cpus": os.cpu_count(),
                    "args": vars(a), "options": options, "notes": notes,
                    "go": "infinite" if a.deepening == "on" else f"movetime {LONG_MOVETIME_MS}"},
           "engines": {}, "positions": [], "error": None}
    engines = {}
    t_start = time.time()
    try:
        for name, cmd in cmds.items():   # LOADS cold starts; the last process is the one measured
            loads = []
            for i in range(LOADS):
                e = Engine(name, cmd, env, cwd, a.timeout)
                loads.append(e.setup(options))
                say(f"load {name} {i + 1}/{LOADS}: {loads[-1]:.2f}s")
                if i < LOADS - 1:
                    e.close()
            engines[name] = e
            res["engines"][name] = {"cmd": cmd, "load_s": loads, "load_mean_s": statistics.mean(loads)}
        for i, c in enumerate(warm):   # discarded; the first answer says what a cold engine costs
            for name in (list(engines) if i % 2 == 0 else list(engines)[::-1]):
                r = engines[name].search(c, a.deepening == "on")
                if i == 0:
                    res["engines"][name]["first_go_s"] = r["best_s"]
                if r["device"]:
                    res["engines"][name]["device"] = r["device"]
        for name, e in res["engines"].items():   # what the engine really ran on, said by its own path line
            say(f"device {name}: {e.get('device')}")
            if a.device == "gpu" and e.get("device") in (None, "cpu"):
                raise BenchError(f"{name}: --device gpu ran on {e.get('device') or 'an unknown device'}: "
                                 "binary without the cuda or metal feature, or no GPU runtime")
        for k, c in enumerate(cases, 1):
            order = list(engines) if (k - 1) % 2 == 0 else list(engines)[::-1]
            row = {"id": c["id"], "phase": c["phase"], "order": order, "results": {}}
            for name in order:
                row["results"][name] = engines[name].search(c, a.deepening == "on")
            res["positions"].append(row)
            moves = {r["move"] for r in row["results"].values()}
            say(f"position {k}/{len(cases)} {time.time() - t_start:.0f}s " + " ".join(
                f"{n}: first {fmt(r['first_s'])} answer {fmt(r['answer_s'])} best {fmt(r['best_s'])} {r['move']}"
                for n, r in row["results"].items()) + (" same" if len(moves) == 1 else " DIFF"))
    except BenchError as exc:
        res["error"] = str(exc)
        say(f"ERROR: {exc}")
    finally:
        for name, e in engines.items():
            try:
                res["engines"][name]["peak_kb"], res["engines"][name]["peak_source"] = e.peak_kb()
            except Exception:  # noqa: BLE001
                pass
            e.close()
    res["summary"] = summarize(res)
    return res


def fmt(x):
    return "-" if x is None else f"{x:.3f}s"


def summarize(res):
    names = list(res["engines"])
    s = {"stats": {n: {m: stats([p["results"][n][m] for p in res["positions"] if n in p["results"]])
                       for m in ("first_s", "answer_s", "best_s")} for n in names}}
    full = [p for p in res["positions"] if len(p["results"]) == len(names)]
    s["same_move_rate"] = (sum(len({r["move"] for r in p["results"].values()}) == 1 for p in full) / len(full)
                           if len(names) > 1 and full else None)
    return s


def table(res):
    s, eng = res["summary"], res["engines"]
    names = list(eng)
    both = "python" in names and "rust" in names

    def ratio(f):
        try:
            return f"{f('python') / f('rust'):.2f}" if both else ""
        except (TypeError, ZeroDivisionError):
            return ""

    head = "| Measure | " + " | ".join(names) + (" | python / rust |" if both else " |")
    lines = [head, "|---|" + "---|" * (len(names) + (1 if both else 0))]

    def row(label, f, unit):
        lines.append(f"| {label} | " + " | ".join(f(n) for n in names) + (f" | {ratio(lambda n: val[n])} |" if both else " |"))

    val = {}
    for label, getter, fmt_ in (
            ("Load, mean of 3 (s)", lambda n: eng[n]["load_mean_s"], "{:.2f}"),
            ("Peak memory (MB)", lambda n: eng[n].get("peak_kb", 0) / 1024, "{:.0f}")):
        val = {n: getter(n) for n in names}
        row(label, lambda n: fmt_.format(val[n]), "")
    for m, label in (("first_s", "First line of the provisional block"), ("answer_s", "End of the answer"),
                     ("best_s", "bestmove")):
        for st in ("median", "p90", "max"):
            val = {n: (s["stats"][n][m] or {}).get(st) for n in names}
            row(f"{label}, {st} (s)", lambda n: "-" if val[n] is None else f"{val[n]:.3f}", "")
    out = "\n".join(lines)
    out += f"\n\nPositions: {len(res['positions'])}; go: {res['meta']['go']}; Deepening {res['meta']['args']['deepening']}; " \
           f"device {res['meta']['args']['device']}; threads {res['meta']['args']['threads']}."
    if s["same_move_rate"] is not None:
        out += f"\nSame move played by all engines (information): {100 * s['same_move_rate']:.1f}%."
    for n in res["meta"]["notes"]:
        out += f"\nNote: {n}"
    if res["error"]:
        out += f"\nERROR (partial results): {res['error']}"
    out += "\nDevice really used: " + ", ".join(f"{n} {eng[n].get('device', '?')}" for n in names) + "."
    src = {eng[n].get("peak_source") for n in names if eng[n].get("peak_source")}
    if src:
        out += f"\nMemory source: {', '.join(sorted(src))} (the engine process alone, Stockfish children not counted)."
    return out


# ------------------------------------------------------------------------------------------------ self test
def self_test():
    assert percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 90) == 9 and percentile([5], 90) == 5
    st = stats([3.0, 1.0, None, 2.0, 10.0])
    assert st == {"n": 4, "median": 2.5, "p90": 10.0, "max": 10.0}, st
    assert stats([None]) is None
    assert is_header("info string Toby 2: rating 1500 (FIDE)") and not is_header("info depth 1 score cp 1")
    assert is_answer("info string Toby: Qb2 31.5%") and not is_answer("info string Toby (provisional): Qb2")
    assert is_answer("info string Toby 2 unavailable (x)") and is_deepened("info string toby deepened")
    assert device_of_path('info string toby path {"device":"cuda","dtype":"fp32"}') == "cuda" and device_of_path("info string toby path x") is None
    assert position_line(START_FEN, ["e2e4"]) == "position startpos moves e2e4"
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "e2e").mkdir()
        with open(Path(d) / "e2e" / "cases.jsonl", "w") as fh:
            for i in range(12):
                fh.write(json.dumps({"id": f"c{i}", "root_fen": START_FEN, "moves": ["e2e4"] * (i % 3), "go": "x",
                                     "tags": {"phase": ("opening", "middlegame", "endgame")[i % 3]},
                                     "options": {k: "0" for k in CASE_OPTIONS}}) + "\n")
        picked = pick_positions(Path(d), 6, 1)
        assert [p["phase"] for p in picked[:3]] == ["endgame", "middlegame", "opening"] or len({p["phase"] for p in picked[:3]}) == 3
        assert picked == pick_positions(Path(d), 6, 1)
        fake = f"{sys.executable} {HERE / 'fake_uci_engine.py'}"
        for deepening in ("off", "on"):
            out = Path(d) / f"out-{deepening}.json"
            a = parse_args(["--fixtures", d, "--positions", "5", "--warmup", "1", "--deepening", deepening, "--timeout", "20",
                            "--engine", f"python={fake} --delay 0.06", "--engine", f"rust={fake} --delay 0.01"])
            res = run(a)
            assert res["error"] is None, res["error"]
            out.write_text(json.dumps(res))
            assert len(res["positions"]) == 5
            assert [p["order"][0] for p in res["positions"]] == ["python", "rust", "python", "rust", "python"]
            assert all(set(p["results"]) == {"python", "rust"} for p in res["positions"])
            s = res["summary"]["stats"]
            assert s["python"]["best_s"]["median"] > s["rust"]["best_s"]["median"] * 1.5, s
            assert 0 < s["rust"]["first_s"]["median"] < s["rust"]["answer_s"]["median"] <= s["rust"]["best_s"]["median"] + 1e-6
            assert res["engines"]["python"]["load_mean_s"] > 0.04 and len(res["engines"]["python"]["load_s"]) == 3
            assert res["engines"]["rust"]["peak_kb"] > 0
            assert res["summary"]["same_move_rate"] == 1.0
            assert json.loads(out.read_text())["meta"]["go"] == ("infinite" if deepening == "on" else f"movetime {LONG_MOVETIME_MS}")
            md = table(res)
            assert "python / rust" in md and "bestmove, p90" in md, md
        # a silent engine: bounded wait, visible error, partial file
        a = parse_args(["--fixtures", d, "--positions", "2", "--warmup", "0", "--timeout", "1", "--engine",
                        f"rust={sys.executable} -c \"import sys\nfor l in sys.stdin:\n  print('uciok' if l.startswith('uci') else '', flush=True)\""])
        assert run(a)["error"], "a silent engine must stop the run with an error"
    print("self-test ok")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--engine", action="append", metavar="NAME=CMD", help="repeatable; python and rust have defaults")
    ap.add_argument("--build", action="store_true", help="cargo build --release --locked first")
    ap.add_argument("--positions", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=2, help="positions run first and dropped")
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    ap.add_argument("--threads", type=int, default=0, help="Network Threads (0: the engine's choice)")
    ap.add_argument("--deepening", choices=("on", "off"), default="on")
    ap.add_argument("--fixtures", help="folder holding e2e/cases.jsonl (default $TOBY_FIXTURES, then tests/fixtures)")
    ap.add_argument("--timeout", type=float, default=600, help="seconds, per wait (load, position)")
    ap.add_argument("--out", help="JSON file")
    ap.add_argument("--print-json", action="store_true", help="also print the raw JSON on the standard output")
    ap.add_argument("--self-test", action="store_true")
    return ap.parse_args(argv)


def main():
    a = parse_args()
    if a.self_test:
        return self_test()
    res = run(a)
    print(table(res), flush=True)
    raw = json.dumps(res, indent=1)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(raw)
    if a.print_json:   # the server's runs bring back their log only: the raw JSON travels in it
        print("\n```json\n" + raw + "\n```")
    return 2 if res["error"] else 0


if __name__ == "__main__":
    sys.exit(main())
