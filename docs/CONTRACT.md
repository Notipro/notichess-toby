# Contract between the parts of the port

The port must give the same results as the Python engine of Toby 2 at commit
`56ccef2b36face1c4db493be337b8ed36c546fef` of https://github.com/Yosha87/Toby
("the reference"), product Standard. This file fixes what the parts of the
port exchange and how each one is compared with the reference. A change here
is agreed first, then made everywhere in the same commit.

## Reference environment

A container built on the NotiChess team's server (`pnpm toby:distant --image`
in the NotiChess repository). Inside it:

| Variable | Value |
|---|---|
| `TOBY_SRC` | `/opt/toby`, the reference source |
| `TOBY_WEIGHTS` | `/opt/toby/nets/toby2_b.pt`, sha256 `3219cfc6f01bcd218441f67466475f27b05174fd462c40c8a4053d9753a1b281` (from Toby-linux-light 2.0) |
| `STOCKFISH` | official Stockfish 19 for Linux (same file as NotiChess's engine catalogue) |
| `TOBY_MODELS` | converted models (`/models`) |
| `TOBY_FIXTURES` | reference fixtures (`/fixtures`) |
| `OUT` | output directory of a run (`/out`) |

Python: torch 2.4.1, numpy 1.26.4, chess 1.11.2. The fixtures are computed on
the CPU in fp32 (the speed bench also runs the reference on CUDA). Nothing in
the port ever loads a pickle (`.pt`).

## Layout

| File | Part |
|---|---|
| `scripts/positions.py`, `scripts/golden.py` | case sets and reference fixtures, computed with the reference |
| `scripts/export_onnx.py` | conversion of network B and the level model into ONNX graphs |
| `src/board.rs`, `src/encoding.rs`, `src/vocab.rs`, `src/rating.rs` | board in python-chess order, input planes, move vocabulary, rating conversions |
| `src/net.rs` | the graphs on the processor, CUDA or Metal |
| `src/stockfish.rs` | the Stockfish 19 driver |
| `src/math.rs`, `src/search.rs`, `src/dump.rs` | formulas, search, `TOBY2_DUMP` |
| `src/uci.rs`, `src/display.rs`, `src/main.rs` | UCI front end and the four displays |
| `src/level.rs` | `toby level` |
| `scripts/bench.py` | speed bench, and parity of a built executable (`--reference`) |

Each module has its tests in `tests/`, in a file of the same name.
Dependencies have exact versions, published at least seven days before they
are added; `cargo update -w` keeps the other locked versions.

## Model files (`scripts/export_onnx.py` to `src/net.rs`)

Exported from the reference module with `torch.onnx.export`, opset 17, fp32,
TorchScript exporter (`dynamo=False`). Names of inputs and outputs are fixed:

| File | Inputs | Outputs |
|---|---|---|
| `toby2_b.body.onnx` | `planes` f32 `[B,112,8,8]`, `extra` f32 `[B,36]` | `x` f32 `[B,64,E]` |
| `toby2_b.policy.onnx` | `x` f32 `[1,64,E]`, `idx` i64 `[L]`, `sqf` i64 `[L]`, `sqt` i64 `[L]`, `fr` f32 `[L,31]`, `summ` f32 `[1,6]` | `logits` f32 `[L]`, `wdl` f32 `[1,3]` |
| `toby2_b.value.onnx` | `x` f32 `[B,64,E]`, `summ` f32 `[B,6]` | `wdl` f32 `[B,3]` |

- `B` and `L` are symbolic. `policy` is everything the reference computes from
  the body output for one position: policy grid, `vhead`, `vpath`, value head
  with `wdl_sf`. `value` is the value head alone, for the children.
- Outputs are exactly what the reference `heads` returns, in its order (the
  WDL order included); the host does what the reference does around them
  (`castle_fix` on `idx`, log-softmax over legal moves, ...).
- Each file has `<file>.sha256`. `toby2_b.meta.json` copies the `meta` of the
  `.pt` (format, option, vpath, freeze, lc0_input_format, ...) and the
  architecture numbers (E, heads, encoder count), with the sha256 of the
  source `.pt`.
- The export script checks each graph against the PyTorch module on probe
  inputs, batch 1 and batch 32, and fails above 1e-4 absolute; it prints the
  measured maximum. The body's raw tokens are the exception: the summation
  order alone moves them by about 1e-3 (PyTorch at batch 32 against PyTorch at
  batch 1), so their bound is twice that variation, measured in the same run,
  and the body is held to the network tolerances below through the policy
  graph (body then heads in onnxruntime against PyTorch). The maxima and the
  bounds are in the meta files.
- The level model (`nets/toby2_level.pt` of the reference, sha256
  `6e83ce50c7d688847f5ad8be5c855c2638b6b678004b617ec70e8a639bb7f6ce`,
  `toby2net/levelgen.py`, form `bilinear`) becomes one graph for one position,
  with `toby2_level.onnx.sha256` and `toby2_level.meta.json` (its meta: anchor
  ratings, loss bins, grid, sizes, the measured check maxima):

| File | Inputs | Outputs |
|---|---|---|
| `toby2_level.onnx` | `base` f32 `[L,A]`, `xf` f32 `[L,1024A]`, `xt` f32 `[L,1024A]`, `xm` f32 `[1,1024A]`, `rbf` f32 `[K,12]`, `ctx` f32 `[1,7]` | `move_logits` f32 `[K,L]`, `loss_logp` f32 `[K,8]` |

- `L` (legal moves) and `K` (ratings asked) are symbolic; `A` is the number of
  anchors. The host builds the inputs as `levelgen.Base.run` and
  `levelgen.student` do: for each anchor rating a (1600 and 2400), network B
  at mover = opponent = a, the cadence, over the board, base time, increment
  and both clocks unknown (`side_inputs(None, None, None, None, cadence,
  "otb")`); `base` = B's
  values-masked logits of the legal moves (grid entry + `vhead`; the policy
  graph's `logits` may be used: its `vpath` term is the same for every move of
  a position, which no log-softmax sees), `xf` / `xt` = B's tokens at the
  moves' transformed from / to squares, `xm` = the mean of the 64 tokens,
  anchors concatenated in their order; `rbf` = `model.rating_rbf` of the
  ratings asked (the 73 of the grid, or the `dist` rating); `ctx` =
  `levelgen.ctx_vec` (its entropy: that of B's masked policy at the anchor
  nearest 2000, the first one on a tie). Outputs: `LevelGen.move_logits` (the host takes the
  log-softmax over L) and `LevelGen.loss_logits` (log-probabilities of the
  loss bins). The graph is checked like the others (several L, K 1 and 73).

### `src/net.rs` API (used by `src/search.rs` and `src/level.rs`)

```rust
pub enum Device { Cpu, Metal, Cuda }
pub struct NetMeta { /* fields of toby2_b.meta.json: lc0_input_format, option, vpath, freeze, E, ... */ }
pub struct Tokens { /* body output, [batch, 64, E], opaque */ }
pub struct PolicyOut { pub logits: Vec<f32>, pub wdl: [f32; 3] }

impl Net {
    /// Reads the three graphs and the meta from `dir`, checks their sha256.
    pub fn load(dir: &Path, device: Device, threads: usize) -> Result<Net, NetError>;
    pub fn meta(&self) -> &NetMeta;
    /// `planes`: batch * 112 * 64, `extra`: batch * 36.
    pub fn body(&self, planes: &[f32], extra: &[f32], batch: usize) -> Result<Tokens, NetError>;
    /// Heads of position `index` of `tokens`; `fr`: idx.len() * 31.
    pub fn policy(&self, tokens: &Tokens, index: usize, idx: &[i64], sqf: &[i64],
                  sqt: &[i64], fr: &[f32], summ: &[f32; 6]) -> Result<PolicyOut, NetError>;
    /// Value head on every position of `tokens`; `summ`: batch * 6.
    pub fn value(&self, tokens: &Tokens, summ: &[f32]) -> Result<Vec<[f32; 3]>, NetError>;
    /// B's threads on the processor, the count of every pass above.
    pub fn threads(&self) -> usize;
    /// `body` and `value` on `threads` threads of the processor (the child
    /// batches', `t2_child_threads`); a GPU ignores it.
    pub fn body_on(&self, planes: &[f32], extra: &[f32], batch: usize,
                   threads: usize) -> Result<Tokens, NetError>;
    pub fn value_on(&self, tokens: &Tokens, summ: &[f32], threads: usize)
                    -> Result<Vec<[f32; 3]>, NetError>;
    /// Thread counts of the processor pools made so far.
    pub fn pools(&self) -> Vec<usize>;
    /// Makes the pool of `threads` threads now (the child batches', at load).
    pub fn prepare_pool(&self, threads: usize);
    /// `f` with tract's executor of `threads` threads installed.
    pub fn on_threads<R>(&self, threads: usize, f: impl FnOnce() -> R) -> R;
}
```

`Net` is `Send + Sync`: the search runs the body on one thread while
Stockfish runs on another. Outputs are exactly the graph outputs (same order
as the reference `heads`); everything around them is the caller's.

## Reference fixtures (`scripts/golden.py` to the tests)

Full sets in `$TOBY_FIXTURES` on the server and in `fixtures/` (ignored by
git); a small subset with the same format in `tests/fixtures/` (committed,
under 5 MB), so the CI checks every layer without the server.

Sets: `e2e` (about 2,000 positions from public games, and 1,000 `toby level`
commands), `limits` (about 300 hand-made edge cases, and the `toby level`
errors and edge values), `net` (about 5,000 positions, network only). The
games are the first games of two files pinned by sha256 in
`scripts/positions.py` (Lichess, January 2013, CC0; The Week in Chess 1500);
only positions and moves are kept. Each set is a directory of JSON Lines
files, one object per case, joined on `id`:

| File | One object |
|---|---|
| `cases.jsonl` | `id`, `root_fen`, `moves` (UCI, from the root), `options` (UCI option name to value, exact names), `go` (the `go` arguments) |
| `board.jsonl` | `id`, `fen` (python-chess `board.fen()`), `legal` (UCI, python-chess order), `san` (same order), `halfmove`, `fullmove`, `check`, `checkmate`, `stalemate`, `repetitions` (what the encoder reads, per history step) |
| `encoding.jsonl` | `id`, `input_format`, `transform`, `planes_b64` (f32 little endian, `[112,8,8]` flattened as the reference tensor), `extra` (36 numbers for the root), `extra_child` (36 numbers as the children get them: ratings and clocks swapped) |
| `vocab.jsonl` | `id`, `moves`: list of `{uci, idx, sqf, sqt}` in legal order, after `castle_fix` |
| `net.jsonl` | `id`, `masked` and `valued`: `{fr_b64, summ, logits, wdl}` (inputs given to the heads and their outputs), `child_wdl` (value head on the children, masked) |
| `stockfish.jsonl` | `id`, `engine` (which Stockfish process of the reference run: `<process>/<role>`, role `main`, `spec`, `spec3`, ...), `seq` (order of the search on that engine, from 0 at its launch), `pass` (1 or 2), `sent` (commands exactly as written to Stockfish since the previous search on that engine; the launch lines are in the record with `seq` 0), `received` (raw lines), `nodes`, `legal` (number of legal moves), `searchmoves`, `values` (**list** of `[uci, cp]` pairs in the order the reference holds them, that is Stockfish's MultiPV order: ties are broken by this order; side to move, mate = ±10000) |
| `dump.jsonl` | the reference `TOBY2_DUMP` lines, with `id` added |
| `uci_<display>.jsonl` | `id`, `sent`, `received`, for display `standard`, `full`, `chessbase`, `nibbler` |
| `level.jsonl` | `id`, the `toby level` command sent, `received` |

What `scripts/golden.py` adds to these objects (never removes):

- `cases`: `tags` (how the case was drawn); `net` set: `values` (synthetic
  Stockfish values, pairs, or null); `limits`: `script` (raw UCI lines sent
  instead of options, position and go; `options` and `go` then give the state
  they leave). Every engine process starts with a preamble, before any case
  and identical for all: `uci`, `isready`, every option of
  `positions.DEFAULT_OPTIONS` in its order, `position startpos`,
  `go movetime 300` (once-only messages are said there; a port replays it to
  be in the same state). Before every case the harness then sends every
  option of `options`, `ucinewgame`, `isready`, the position (`position
  startpos` when `root_fen` is the standard start), then `go`; `go infinite`
  gets `stop` after the final block, or after `info string toby deepened`
  when Deepening runs. A `limits` script gets the default options, its lines,
  then `isready`. Clocked cases have a time budget under 0.4 s or of at least
  59.85 s, so the answer never depends on the machine's speed. The reference
  runs on Linux: its output is the Linux one (version `2.0`, not
  `2.0-macos.2`; no `Metal` value of `Network Device`), and the port imitates
  it.
- `board`: `ply`, `insufficient_material`, `game_over`, `ep` (lc0's en passant
  file per history step, or null), `terminal` (legal moves whose child, taken
  without its move stack as `T2Children` does, is `checkmate` or `game_over`).
- `encoding`: `E`, `Eo`, `side`, `side_child` (the 12 side inputs).
- `vocab`: `vi`, the move's index in the 4,352 vocabulary.
- `net`: `E`, `Eo`; `masked` and `valued` also hold `logp` and `wdl_prob`
  (`Toby2Net.heads`, the host's answer); `valued.values` (pairs; `valued` is
  null without values); `child_wdl` is a list of `[uci, [loss, draw, win]]`
  for the child's side to move: in `e2e` and `limits` the engine's own
  (`evals2` of the dump, its batches, terminal moves left out), in `net` the
  two most probable masked moves through `Toby2Net.child_wdl`.
- `stockfish`: `engine` names one Stockfish process across the whole set,
  `<process>/<role>` (several reference engines run in parallel, each with its
  own `main`, `spec`, `level`, `review-<k>`); `role` and `process` (the
  reference engine process) are also given apart; `fen`, `used` (false for a
  speculative search whose moves were not the final candidates). Every search
  of every Stockfish process is in the set, so each `engine` replays from its
  `seq` 0 in order (the merge stops on a hole: a failed case closes its
  engine). The `values` are what `StockfishCalc` returned; the harness checks
  that they give back the dump's values, in its order. A case one of whose
  searches printed past three seconds (a `currmove` line, or `time` above
  2,900: Stockfish may then reprint the MultiPV lines of an unfinished
  iteration, which can change the order and the nodes read) is retried, then
  left out. Records
  with `id` `startup` belong to no case: the search each engine makes at its
  start (`toby_uci.preload_lc0`: Stockfish warmed up on the start position,
  20,000 nodes), the first one of its `level` process; they carry no `used`.
- `dump`: `seq`, the line's order in the case (the root search, then
  Deepening's searches and its `deepened` line).
- `uci_standard`: also `limits-protocol-handshake` (`uci`, `isready` of a new
  engine).
- `level`: `kind` (`single` or `batch`), `options`, `items` (`root_fen`,
  `moves`, `command`), `sent`, `received`, `detail` (per item: `lines`, the
  received lines that answer it; `error: true` when they are an error; else
  `levelgen.GenService.move` at full precision: `cadence`, `best`, `played`,
  `curve`, `move`, `loss`, `dist` as pairs, `p_played`). In a batch,
  `toby_uci` answers a command it cannot parse when it arrives (its error and
  end lines come before every other answer of the batch), and the others at
  the batch's end, in command order, each with its own end line.
- Next to the files: `failures.jsonl` (cases left out, and why), and at the
  root `sources.json`, `run.json` (versions, durations, the harness's own
  checks), `progress.txt`.

The Stockfish bookkeeping follows the order in which cases reached each
engine process: which process ran a search, its `seq`, and the `setoption`,
`ucinewgame` and `isready` lines python-chess sends only when its state
changes. A port's commands compare within the same sequence of searches on
one process; everything else is the same for any number of parallel engines.
The commands (`--out` is a new directory: a partial run, `--limit`, `--set`
or `--ci-subset`, refuses `$TOBY_FIXTURES`):

- full sets: `golden.py --out <dir> --jobs 3 --threads 2` (through
  `pnpm toby:distant --reference --depot <port> -- --jobs 3 --threads 2`,
  which gives `--out` and publishes `full`);
- committed subset: `golden.py --out <dir> --set math,rating,limits,e2e,net
  --ci-subset --jobs 1 --threads 2`, then `<dir>/ci` copied to
  `tests/fixtures/`. It is not cut out of the full set but run whole on one
  engine, so its Stockfish sequences are complete too. Its cases
  (`golden.ci_selection`): the first case of every `limits` family, protocol
  scripts, a `go infinite` with its `deepened` block, every `limits` level
  command (errors and both batches), the first `e2e` and `net` cases and
  `e2e` level commands; under 5 MB, or the run stops.

`run.json` records the pinned environment the run checked before anything
else (it stops on any difference): sha256 of the reference's key files and of
network B, of the Stockfish binary (`0f83d24c…`, from the archive of
NotiChess's engine catalogue) and its `id name`, the torch, numpy and chess
versions.

Plus `math.json` (grids of inputs and outputs for every formula of
`src/math.rs`) and `rating.json` (conversions per source and rating,
`side_ratings` cases). Numbers are written by Python (`repr`, shortest
round trip); tests compare numbers, never text. Wherever the reference relies
on the insertion order of a dict (ties broken by `max`, stable `sorted`), the
fixture writes a list of pairs, never an object, and the port keeps that
order (no `BTreeMap` or `HashMap` for these values).

Volatile output is removed before writing and before comparing, by the same
rule on both sides: lines starting with `info string toby timing` and
`info string toby alive`, and the `timings` key of the dump and of the path
line; in `info` lines that are not `info string`, the `time` and `nps` pairs
(key and value). In Stockfish's `received`: the `time`, `nps` and `hashfull`
pairs (hashfull is printed after one second only) and the lines with
`currmove` (printed after three seconds only).

## Tolerances

| Layer | Rule |
|---|---|
| board, encoding planes (`planes_b64`, `input_format`, `transform`), vocab, rating, Stockfish parsing and commands | identical |
| formulas (`math.json`) | 1e-12 absolute, f64 |
| encoding `extra` and `extra_child` (rating features and side inputs), value features `fr` and `summ`: f32 through transcendental functions | 1e-6 absolute |
| network on CPU | probabilities 3e-4 absolute and 5e-3 in log above 1e-6; WDL and child WDL 2.5e-4 |
| end to end | same candidates, valued moves and best move on at least 99.5 % of the positions, every difference explained by a tie within the network tolerance |
| GPU (Metal, CUDA) | probabilities 1e-3 absolute |
| level curve (`toby level`, values printed with `.4f`) | 1.1e-3 absolute on CPU, 2.1e-3 on GPU; move probabilities 1e-4 on CPU; searched values identical |

The network tolerances were measured once on the full set (7264 positions,
tract 0.23.10) and fixed at about twice the CPU maxima:

| Device | probabilities | log above 1e-6 | WDL | child WDL |
|---|---|---|---|---|
| CPU, 8 threads | 1.52e-4 | 2.60e-3 | 1.10e-4 | 7.97e-5 |
| CUDA (RTX 3090) | 2.99e-5 | 2.51e-4 | 1.16e-5 | 5.83e-6 |

CUDA stays about ten times closer to PyTorch than tract on CPU on the same
graphs, so the graphs and the host code are right; the CPU gap most likely
comes from tract's summation order (not proven). A batch of 32 equals single
passes to the bit on CPU, two threads equal one, and so does a pass on any
thread count.

## Tests

- `cargo test --release --locked`. The NotiChess team runs it on its server
  with the full fixtures, on the processor and on CUDA
  (`pnpm toby:distant --test [--gpu]` in the NotiChess repository).
- A test that needs the models or the full fixtures reads `TOBY_MODELS`,
  `TOBY_FIXTURES`, `STOCKFISH`; without them it is skipped with a message,
  unless `TOBY_REQUIRE_MODEL=1` (then it fails). The full fixtures are
  required only by `TOBY_REQUIRE_FIXTURES=1`, which the server sets; the CI
  sets the model only. The committed subset is always checked.
- A parity test is seen red first (fixtures present, code missing), then
  green.

## Conventions

- Code, comments and messages in English (the port may join the reference
  repository).
- No `unwrap()` or `expect()` outside tests, except a proven invariant with
  its reason. Typed errors. Logs on stderr only; stdout is the UCI channel.
- `cargo fmt`, `cargo clippy --all-targets -- -D warnings`.
- Every file starts with `// SPDX-License-Identifier: AGPL-3.0-only`.
