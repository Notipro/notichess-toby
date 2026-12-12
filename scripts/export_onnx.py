# Copyright (C) 2026 NotiChess contributors
# Port of Toby 2, Copyright (C) 2026 Yosha Iglesias (toby.tribychess.org)
# SPDX-License-Identifier: AGPL-3.0-only

"""Exports network B and the level model of Toby 2 to the ONNX graphs of docs/CONTRACT.md.

    python3 scripts/export_onnx.py --weights $TOBY_WEIGHTS --out $TOBY_MODELS [--toby-src $TOBY_SRC]

Both models are loaded by the reference code itself (toby2.Toby2Net, toby2net/levelgen.load_gen).
The graphs compute exactly what the reference computes, cut where its engine cuts:

  toby2_b.body.onnx    planes, extra -> x               net.lc0.body (Toby2Net.body), batch B
  toby2_b.policy.onnx  x, idx, sqf, sqt, fr, summ ->    toby2.heads_math (Toby2Net.heads): logits over
                       logits, wdl                      the L legal moves, W/D/L logits (loss, draw, win)
  toby2_b.value.onnx   x, summ -> wdl                   the W/D/L head of Toby2Net.child_wdl, batch B
  toby2_level.onnx     base, xf, xt, xm, rbf, ctx ->    levelgen LevelGen.move_logits and loss_logits for
                       move_logits, loss_logp           one position (K ratings, L legal moves)

Each graph is checked with onnxruntime against the PyTorch module on real positions (batch 1 and 32,
several L and K); the script fails above 1e-4 absolute (the body's raw tokens: twice PyTorch's own variation
between batch 1 and batch 32, the body then held to the network tolerances through the heads) and prints the
measured maxima, also kept in
the meta files. Opset 17, fp32, TorchScript exporter.
"""

import argparse
import hashlib
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

WEIGHTS_SHA256 = "3219cfc6f01bcd218441f67466475f27b05174fd462c40c8a4053d9753a1b281"
LEVEL_SHA256 = "6e83ce50c7d688847f5ad8be5c855c2638b6b678004b617ec70e8a639bb7f6ce"
REFERENCE_COMMIT = "56ccef2b36face1c4db493be337b8ed36c546fef"
OPSET = 17
TOL = 1e-4

PROBE_FENS = [   # (root FEN, moves): castling, en passant, promotions, Black to move, pawnless transforms, one legal move
    ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", ""),
    ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "e2e4 e7e5 g1f3 b8c6 f1c4 g8f6"),
    ("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R b KQkq - 0 1", ""),
    ("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3", ""),
    ("1r1r4/P1P1P1P1/8/8/8/8/2k5/4K3 w - - 0 1", ""),
    ("4k3/8/8/8/8/8/1p4K1/R7 b - - 0 1", ""),
    ("k7/8/8/8/8/8/8/3KR3 w - - 0 1", ""),
    ("8/8/4k3/8/8/8/4K3/R7 b - - 99 120", ""),
    ("6k1/8/8/8/8/8/6q1/7K w - - 0 1", ""),
    ("R6R/3Q4/1Q4Q1/4Q3/2Q4Q/Q4Q2/pp1Q4/kBNN1KB1 w - - 0 1", ""),
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def write_sha(path):
    digest = sha256(path)
    Path(str(path) + ".sha256").write_text(f"{digest}  {path.name}\n")
    return digest


def max_abs(a, b):
    import numpy as np
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.shape != b.shape:
        raise SystemExit(f"shape mismatch {a.shape} != {b.shape}")
    return float(np.abs(a - b).max()) if a.size else 0.0


class Checks:
    """Measured maxima |onnxruntime - PyTorch| per graph and output; fails above each one's bound at the end (TOL, or the
    bound given with the measure: the body's raw tokens, see main)."""

    def __init__(self):
        self.res = {}
        self.bound = {}
        self.info = {}

    def add(self, graph, what, value, bound=TOL):
        key = f"{graph}.{what}"
        self.res[key] = max(self.res.get(key, 0.0), value)
        self.bound[key] = bound

    def report(self):
        bad = {k: (v, self.bound[k]) for k, v in self.res.items() if v > self.bound[k]}
        for k, v in sorted(self.res.items()):
            print(f"max |onnx - torch| {k}: {v:.3e} (bound {self.bound[k]:.3e})", flush=True)
        for k, v in sorted(self.info.items()):
            print(f"info {k}: {v:.3e}", flush=True)
        if bad:
            raise SystemExit(f"above the bound: {bad}")


def export(module, args, path, inputs, outputs, axes):
    import torch
    kw = {"dynamo": False} if "dynamo" in torch.onnx.export.__code__.co_varnames else {}
    with torch.no_grad():
        torch.onnx.export(module, args, str(path), input_names=inputs, output_names=outputs, dynamic_axes=axes,
                          opset_version=OPSET, do_constant_folding=True, **kw)


def io_spec(path):
    """{name: [dims]} of the graph's inputs and outputs (symbolic dims by name), read back with onnx."""
    import onnx
    m = onnx.load(str(path), load_external_data=False)
    dt = {1: "f32", 7: "i64"}

    def dims(v):
        return [d.dim_param or d.dim_value for d in v.type.tensor_type.shape.dim]
    return ({v.name: {"type": dt.get(v.type.tensor_type.elem_type, v.type.tensor_type.elem_type), "shape": dims(v)} for v in m.graph.input},
            {v.name: {"type": dt.get(v.type.tensor_type.elem_type, v.type.tensor_type.elem_type), "shape": dims(v)} for v in m.graph.output})


def session(path, threads):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC   # constant folding only: the graph's own operations
    if threads:
        so.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def probe_boards(chess):
    """The fixed probe positions, then positions of random games from the start (seeded): 40 boards with history."""
    boards = []
    for fen, moves in PROBE_FENS:
        b = chess.Board(fen)
        for u in moves.split():
            b.push_uci(u)
        boards.append(b)
    rng = random.Random(1)
    while len(boards) < 40:
        b = chess.Board()
        for _ in range(rng.randint(1, 90)):
            legal = list(b.legal_moves)
            if not legal:
                break
            b.push(rng.choice(legal))
        if any(b.legal_moves):
            boards.append(b)
    return boards


def side_of(T2, rng):
    g = lambda: None if rng.random() < 0.4 else rng.uniform(0, 7200)
    return T2.Toby2Net.side_inputs(g(), None if rng.random() < 0.4 else rng.choice([0, 2, 10, 30]), g(), g(),
                                   rng.choice(["classical", "rapid", "blitz"]), rng.choice(["online", "otb"]))


def synth_values(rng, legal):
    return {u: (rng.choice([10000, -10000]) if rng.random() < 0.05 else int(rng.gauss(0, 300))) for u in legal}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=os.environ.get("TOBY_WEIGHTS"))
    ap.add_argument("--toby-src", default=os.environ.get("TOBY_SRC", "/opt/toby"))
    ap.add_argument("--out", default=os.environ.get("TOBY_MODELS", "models"))
    ap.add_argument("--threads", type=int, default=0, help="torch and onnxruntime threads (0: cgroup quota or all cores)")
    ap.add_argument("--skip-level", action="store_true")
    a = ap.parse_args()
    t_start = time.time()

    weights = Path(a.weights)
    digest = sha256(weights)
    if digest != WEIGHTS_SHA256:
        raise SystemExit(f"{weights}: sha256 {digest}, expected {WEIGHTS_SHA256}")
    level_pt = Path(a.toby_src) / "nets" / "toby2_level.pt"
    if not a.skip_level and sha256(level_pt) != LEVEL_SHA256:
        raise SystemExit(f"{level_pt}: sha256 differs from {LEVEL_SHA256}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stage = out / ".export-tmp"   # moved into out only once every check passed
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir()

    sys.path.insert(0, a.toby_src)
    import chess
    import numpy as np
    import torch
    import toby2 as T2

    threads = a.threads or cgroup_threads()
    torch.set_num_threads(threads)
    T2._load_mods()
    LT = T2.LT
    net = T2.Toby2Net(weights, device="cpu", dtype="fp32", runtime="torch", threads=threads)
    n = net.net.float().eval()
    lc0 = n.lc0
    print(f"loaded {weights.name} in {net.load_seconds:.1f}s, torch {torch.__version__}, {threads} threads", flush=True)

    class Body(torch.nn.Module):
        def __init__(self, n):
            super().__init__()
            self.n = n

        def forward(self, planes, extra):
            n = self.n
            return n.lc0.body(planes, extra, n.extra_lin, n.inject(extra) if n.freeze > 0 else None, n.freeze)

    class Policy(torch.nn.Module):
        def __init__(self, n):
            super().__init__()
            self.n = n

        def forward(self, x, idx, sqf, sqt, fr, summ):
            return T2.heads_math(self.n, x, idx, torch.stack([sqf, sqt], 1), fr, summ)

    class Value(torch.nn.Module):   # Toby2Net.child_wdl's W/D/L head
        def __init__(self, n):
            super().__init__()
            self.n = n

        def forward(self, x, summ):
            n = self.n
            return n.lc0.value(x, n.wdl_sf(summ)).float()[:, [2, 1, 0]]

    rng = random.Random(2)
    boards = probe_boards(chess)
    encs = [net.encode(b) for b in boards]
    extras = []
    for _ in boards:
        side = side_of(T2, rng)
        extras.append(net.extra(rng.uniform(400, 3600), rng.uniform(400, 3600), side))
    P = torch.cat([e["planes"] for e in encs], 0)
    X = torch.cat([ex[1] for ex in extras], 0).float()
    body_m, pol_m, val_m = Body(n).eval(), Policy(n).eval(), Value(n).eval()
    with torch.inference_mode():
        xs = torch.cat([body_m(P[i:i + 1], X[i:i + 1]) for i in range(len(boards))], 0)   # batch 1, as the engine
    xs = xs.clone()   # a normal tensor again (inference tensors cannot be traced)
    stem = weights.stem
    files = {"body": stage / f"{stem}.body.onnx", "policy": stage / f"{stem}.policy.onnx", "value": stage / f"{stem}.value.onnx"}
    checks = Checks()

    # ---- body
    t = time.time()
    export(body_m, (P[:2], X[:2]), files["body"], ["planes", "extra"], ["x"],
           {"planes": {0: "B"}, "extra": {0: "B"}, "x": {0: "B"}})
    print(f"body exported in {time.time() - t:.0f}s, {files['body'].stat().st_size / 1e6:.0f} MB", flush=True)
    # The body's raw tokens: fp32 sums of 15 encoder layers, the summation order alone moves them by about 1e-3
    # (PyTorch at batch 32 against PyTorch at batch 1, below). Their bound is twice that variation of the reference
    # itself; the body is then held to the contract's network tolerances through the heads (chain, below).
    with torch.inference_mode():
        x32 = body_m(P[:32], X[:32])
    self_var = max_abs(x32, xs[:32])
    body_bound = max(TOL, 2 * self_var)
    checks.info["torch_body_batch32_vs_batch1"] = self_var
    checks.info["body_x_max_abs"] = float(xs.abs().max())
    s = session(files["body"], threads)
    for i in range(len(boards)):
        checks.add("body", "x.batch1", max_abs(s.run(["x"], {"planes": P[i:i + 1].numpy(), "extra": X[i:i + 1].numpy()})[0],
                                               xs[i:i + 1]), body_bound)
    checks.add("body", "x.batch32", max_abs(s.run(["x"], {"planes": P[:32].numpy(), "extra": X[:32].numpy()})[0], x32), body_bound)
    del s

    # ---- policy: every probe position, value inputs masked and valued (L from 1 to 218)
    def heads_inputs(i, valued):
        enc, rr = encs[i], extras[i][0]
        E = rng.uniform(400, 3600)
        vals = synth_values(rng, enc["legal"]) if valued else None
        f, summ = net.features(enc, vals, E)
        tt = enc["transform"]
        idx = LT.castle_fix(n.vt[tt:tt + 1].cpu(), enc["planes"])[0, enc["mi"]]
        sq = n.sqt[tt].cpu()[enc["mi"]]
        fr = torch.cat([f, rr.expand(len(enc["legal"]), -1)], -1).float()
        return idx, sq, fr, summ.float()

    t = time.time()
    idx, sq, fr, summ = heads_inputs(1, True)
    export(pol_m, (xs[1:2], idx, sq[:, 0].contiguous(), sq[:, 1].contiguous(), fr, summ), files["policy"],
           ["x", "idx", "sqf", "sqt", "fr", "summ"], ["logits", "wdl"],
           {"idx": {0: "L"}, "sqf": {0: "L"}, "sqt": {0: "L"}, "fr": {0: "L"}, "logits": {0: "L"}})
    print(f"policy exported in {time.time() - t:.0f}s", flush=True)
    s = session(files["policy"], threads)
    for i in range(len(boards)):
        for valued in (False, True):
            idx, sq, fr, summ = heads_inputs(i, valued)
            with torch.inference_mode():
                lg, wdl = pol_m(xs[i:i + 1], idx, sq[:, 0].contiguous(), sq[:, 1].contiguous(), fr, summ)
            o = s.run(["logits", "wdl"], {"x": xs[i:i + 1].numpy(), "idx": idx.numpy(), "sqf": sq[:, 0].numpy(), "sqt": sq[:, 1].numpy(),
                                          "fr": fr.numpy(), "summ": summ.numpy()})
            checks.add("policy", "logits", max_abs(o[0], lg))
            checks.add("policy", "wdl", max_abs(o[1], wdl))
            # end to end through both graphs, as the contract's network tolerances: probabilities 1e-4, log 5e-4 above 1e-6
            xo = session_body_cache(files["body"], threads).run(["x"], {"planes": P[i:i + 1].numpy(), "extra": X[i:i + 1].numpy()})[0]
            o2 = s.run(["logits", "wdl"], {"x": xo, "idx": idx.numpy(), "sqf": sq[:, 0].numpy(), "sqt": sq[:, 1].numpy(),
                                           "fr": fr.numpy(), "summ": summ.numpy()})
            lp_t = torch.log_softmax(lg.double(), 0).numpy()
            lp_o = torch.log_softmax(torch.from_numpy(o2[0]).double(), 0).numpy()
            checks.add("chain", "probabilities", max_abs(np.exp(lp_o), np.exp(lp_t)))
            above = np.exp(lp_t) > 1e-6
            checks.add("chain", "log_probabilities_above_1e-6", max_abs(lp_o[above], lp_t[above]), 5e-4)
            checks.add("chain", "wdl_probabilities", max_abs(torch.softmax(torch.from_numpy(o2[1]).double(), 1).numpy(),
                                                             torch.softmax(wdl.double(), 1).numpy()))
            checks.info["chain_logits"] = max(checks.info.get("chain_logits", 0.0), max_abs(o2[0], lg))
    del s
    BODY_CACHE.clear()

    # ---- value head, batch 1 and 32 (the masked summary of child_wdl, and random summaries)
    t = time.time()
    summ_masked = net.masked_summary().float()
    S32 = torch.cat([summ_masked] * 16 + [torch.rand(16, T2.NS)], 0)
    export(val_m, (xs[:2], S32[:2]), files["value"], ["x", "summ"], ["wdl"], {"x": {0: "B"}, "summ": {0: "B"}, "wdl": {0: "B"}})
    print(f"value exported in {time.time() - t:.0f}s", flush=True)
    s = session(files["value"], threads)
    with torch.inference_mode():
        w32 = val_m(xs[:32], S32)
    checks.add("value", "wdl.batch32", max_abs(s.run(["wdl"], {"x": xs[:32].numpy(), "summ": S32.numpy()})[0], w32))
    for i in range(4):
        checks.add("value", "wdl.batch1", max_abs(s.run(["wdl"], {"x": xs[i:i + 1].numpy(), "summ": S32[i:i + 1].numpy()})[0], w32[i:i + 1]))
    del s

    graphs = {}
    for k, f in files.items():
        ins, outs = io_spec(f)
        graphs[k] = {"file": f.name, "sha256": write_sha(f), "bytes": f.stat().st_size, "inputs": ins, "outputs": outs}

    blob = torch.load(weights, map_location="cpu", weights_only=False)
    meta = dict(blob["meta"])
    meta.update({
        "source_file": weights.name, "source_sha256": digest, "reference_commit": REFERENCE_COMMIT,
        "E": lc0.E, "heads": lc0.enc[0].heads, "encoders": lc0.n_enc, "input_format_used": net.fmt,
        "dense_embedding": bool(lc0.dense), "activation": lc0.act, "alpha": lc0.alpha,
        "NV": T2.NV, "NF": T2.NF, "NS": T2.NS, "NSIDE": T2.NSIDE, "NX": int(n.extra_lin.in_features),
        "wdl_order": ["loss", "draw", "win"], "info": blob["info"],
        "onnx": {"opset": OPSET, "exporter": "torchscript", "torch": torch.__version__, "graphs": graphs},
    })
    del blob

    level = None
    if not a.skip_level:
        level = export_level(a, net, n, boards, encs, checks, stage, threads)
    checks.report()
    meta["onnx"]["checks"] = {k: v for k, v in checks.res.items() if not k.startswith("level.")}
    meta["onnx"]["checks_info"] = checks.info
    meta["onnx"]["check_bounds"] = {k: v for k, v in checks.bound.items() if not k.startswith("level.")}
    (stage / f"{stem}.meta.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")
    if level is not None:
        level["onnx"]["checks"] = {k: v for k, v in checks.res.items() if k.startswith("level.")}
        (stage / "toby2_level.meta.json").write_text(json.dumps(level, indent=1, default=str) + "\n")
    for f in sorted(stage.iterdir()):   # graphs, their .sha256 and the meta files, all checked
        f.replace(out / f.name)
    stage.rmdir()
    print(f"done in {time.time() - t_start:.0f}s", flush=True)


BODY_CACHE = {}


def session_body_cache(path, threads):
    if "s" not in BODY_CACHE:
        BODY_CACHE["s"] = session(path, threads)
    return BODY_CACHE["s"]


def cgroup_threads():
    """CPUs this container may use (cgroup v2 cpu.max), else the affinity count: torch's default would oversubscribe a quota."""
    try:
        q, p = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        if q != "max":
            return max(1, int(int(q) / int(p)))
    except (OSError, ValueError):
        pass
    return len(os.sched_getaffinity(0))


def export_level(a, net, n, boards, encs, checks, out, threads):
    """The level model (levelgen, 'bilinear', the anchors of its meta) for one position: the inputs are what
    levelgen.student gives for that position (B's passes at the anchor ratings); the graph is LevelGen.move_logits and
    loss_logits with the batch of one written out (no padding, hence no -inf to mask), checked against them."""
    import torch
    sys.path.insert(0, str(Path(a.toby_src) / "toby2net"))
    import levelgen as LG
    model, lmeta = LG.load_gen(str(Path(a.toby_src) / "nets" / "toby2_level.pt"), "cpu")
    model = model.float().eval()
    if model.arch != "bilinear":
        raise SystemExit(f"level model arch {model.arch}: only bilinear is exported")
    anchors = [float(x) for x in lmeta.get("anchors", [LG.E_BODY])]
    A = len(anchors)

    class Level(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, base, xf, xt, xm, rbf, ctx):
            m = self.m
            L, K = base.shape[0], rbf.shape[0]
            wts = torch.softmax(m.w(rbf), -1)                                   # (K, A)
            mix = wts @ base.transpose(0, 1)                                    # (K, L)
            h = m.u(torch.cat([xf, xt, xm.expand(L, -1)], -1))                  # (L, du + 1)
            v = m.v(rbf)                                                        # (K, du)
            move = mix + h[:, 0].unsqueeze(0) + v @ h[:, 1:].transpose(0, 1)
            c = torch.cat([m.cx(xm), ctx], -1).expand(K, -1)
            loss = torch.log_softmax(m.lm(torch.cat([c, m.v2(rbf)], -1)), -1)
            return move, loss

    base_net = LG.Base(net)
    lev = Level(model).eval()
    rng = random.Random(3)
    probes = []
    for i, b in enumerate(boards[:16]):
        enc = encs[i]
        ix, sq = base_net.indices(enc["planes"], enc["transform"], enc["mi"])
        cad = rng.randrange(3)
        m = torch.ones(1, len(ix), dtype=torch.bool)
        bs, xf, xt, xm, ent = LG.student(base_net, enc["planes"], [cad], ix.view(1, -1), sq.view(1, -1, 2), m, anchors)
        ctx = torch.tensor([LG.ctx_vec(rng.random(), b.ply(), LG.LH.CADS[cad], len(ix), float(ent[0]))], dtype=torch.float32)
        rbf = base_net.rbf_grid if i % 2 else base_net.M.rating_rbf(torch.tensor([rng.uniform(400, 3600)]))   # K = 73 or 1
        probes.append(tuple(t.float().clone() for t in (bs[0], xf[0], xt[0], xm, rbf, ctx)))
    path = out / "toby2_level.onnx"
    t = time.time()
    export(lev, probes[1], path, ["base", "xf", "xt", "xm", "rbf", "ctx"], ["move_logits", "loss_logp"],
           {"base": {0: "L"}, "xf": {0: "L"}, "xt": {0: "L"}, "rbf": {0: "K"}, "move_logits": {0: "K", 1: "L"}, "loss_logp": {0: "K"}})
    print(f"level exported in {time.time() - t:.0f}s", flush=True)
    s = session(path, threads)
    for bs, xf, xt, xm, rbf, ctx in probes:
        with torch.no_grad():
            ref_move = model.move_logits(bs[None], xf[None], xt[None], xm, rbf[None])[0]
            ref_loss = model.loss_logits(xm, ctx, rbf[None])[0]
        o = s.run(["move_logits", "loss_logp"], {"base": bs.numpy(), "xf": xf.numpy(), "xt": xt.numpy(), "xm": xm.numpy(),
                                                 "rbf": rbf.numpy(), "ctx": ctx.numpy()})
        checks.add("level", "move_logits", max_abs(o[0], ref_move))
        checks.add("level", "loss_logp", max_abs(o[1], ref_loss))
        lp_t = torch.log_softmax(ref_move.double(), -1).numpy()
        lp_o = torch.log_softmax(torch.from_numpy(o[0]).double(), -1).numpy()
        checks.add("level", "move_logp", max_abs(lp_o, lp_t))
    ins, outs = io_spec(path)
    meta = {k: v for k, v in lmeta.items() if k != "history"}
    meta.update({"source_file": "toby2_level.pt", "source_sha256": LEVEL_SHA256, "reference_commit": REFERENCE_COMMIT,
                 "anchors": anchors, "n_anchor": A, "loss_bins": list(LG.LOSS_BINS), "n_bins": len(LG.LOSS_BINS) + 1,
                 "n_ctx": LG.N_CTXS, "cadences": list(LG.LH.CADS), "rbf_centres": [float(c) for c in base_net.M.RBF_C.tolist()],
                 "rbf_width": 250.0,
                 "onnx": {"opset": OPSET, "exporter": "torchscript", "file": path.name, "sha256": write_sha(path),
                          "bytes": path.stat().st_size, "inputs": ins, "outputs": outs}})
    return meta


if __name__ == "__main__":
    main()
