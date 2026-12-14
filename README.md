# notichess-toby

Rust port of Toby 2 (Toby © Yosha Iglesias, toby.tribychess.org), a UCI engine
that predicts the move a human of a given rating would play, with the win,
draw and loss chances for those players. This is a modified version of Toby,
not Toby: it is not made or approved by Yosha Iglesias (see `NOTICE.md`).

The repository is private until Yosha Iglesias agrees on its publication.

## What is ported

- The Standard product of Toby 2: network B on the processor or a graphics
  card, Stockfish 19 for the values of the candidate moves, Deepening.
- `toby level` and `toby batch`.
- The four displays: ChessBase, Nibbler, Standard, Full.

Not ported (list of `src/search.rs`):

- the Accurate mode (the Leela head) and the other products' modules;
- Toby 1.0 (Maia-3 is left out; use `toby level` instead);
- the `TOBY2_*` development overrides, except `TOBY2_CHILD_THREADS`; their
  defaults are constants;
- the pipelining of Deepening.

## Installation

### Executables

The release of the repository holds five executables, each one tested with the
converted models and Stockfish 19 before it is published.

| File | Target | Graphics card |
|---|---|---|
| `notichess-toby-linux-x86_64` | Linux, static (musl) | none, processor only |
| `notichess-toby-linux-x86_64-cuda` | Linux, glibc | CUDA |
| `notichess-toby-windows-x86_64.exe` | Windows | CUDA |
| `notichess-toby-macos-aarch64` | macOS, Apple Silicon | Metal |
| `notichess-toby-macos-x86_64` | macOS, Intel | none, processor only |

The CUDA builds load the NVIDIA driver at run time (`libcuda`, `nvcuda.dll`)
and run on the processor when there is none.

### Models

The release `model-toby2-b` holds the converted network:

- `toby2_b.body.onnx`, `toby2_b.policy.onnx`, `toby2_b.value.onnx` and
  `toby2_b.meta.json`: network B;
- `toby2_level.onnx` and `toby2_level.meta.json`: the level model of
  `toby level`;
- a `.sha256` per graph, and `SHA256SUMS` for every file.

Download them into one folder and check them:

```
gh release download model-toby2-b --repo Notipro/notichess-toby --dir models
cd models && shasum -a 256 -c SHA256SUMS    # sha256sum -c SHA256SUMS on Linux
```

The format of the files is in `docs/CONTRACT.md`.

### Stockfish

Stockfish 19 is required and is started as a separate program; it is not
included. Without it, the engine answers with network B alone and says so.

## Usage

The program speaks UCI on its standard input and output. Point it at the
models and Stockfish with the options below or the variables `TOBY_MODELS` and
`STOCKFISH`:

```
setoption name WeightsFile value /path/to/models
setoption name Stockfish Path value /path/to/stockfish
setoption name White Rating value 1800
setoption name Black Rating value 2100
position startpos moves e2e4
go movetime 5000
```

### Options

Defaults are those announced at `uci`. An unknown option, or a value an option
does not take, changes nothing.

| Option | Type | Default | Values |
|---|---|---|---|
| `White Rating`, `Black Rating` | spin | 0 (not set) | 0 to 3600 |
| `Rating Source` | combo | FIDE | FIDE, Lichess Classical, Lichess Rapid, Lichess Blitz, Chess.com Rapid, Chess.com Blitz |
| `Time Control` | combo | Classical | Classical, Rapid, Blitz |
| `Display` | combo | Standard (`TOBY_DEFAULT_DISPLAY` changes the default) | ChessBase, Nibbler, Standard, Full |
| `MultiPV` | spin | 500 | 1 to 500 |
| `UCI_ShowWDL` | check | true | |
| `Provisional Lines` | check | true | |
| `Deepening` | check | true | |
| `Toby 2 Product` | combo | Standard | Standard |
| `Network Device` | combo | Auto | Auto, CPU, GPU, and Metal on macOS |
| `Network Threads` | spin | 0 (automatic) | 0 to 64 |
| `Move Evaluations` | combo | Toby 2 | Toby 2, Off |
| `Position Evaluation` | combo | Toby 2 | Toby 2, Network |
| `Human Blunder Check` | check | true | accepted, no effect |
| `Base Time` | spin | 0 | 0 to 36000 (seconds) |
| `Increment` | spin | -1 | -1 to 600 (seconds) |
| `WeightsFile` | string | empty | folder of the models; empty: `TOBY_MODELS` |
| `Stockfish Path` | string | empty | path of Stockfish; empty: `STOCKFISH` |

The old and French names of Toby 2 are kept as aliases (`Elo`, `Source du Elo`,
`Mode de jeu`, `Affichage`, `Temps`, `Coup joue`, `Move Choice`, and the French
values of the rating sources and time controls). The option `Rating` of Toby 2
is removed: it is answered, not stored; use `White Rating` and `Black Rating`.

`Network Device`: `GPU` is CUDA on Linux and Windows and Metal on macOS. `Auto`
(the default) is the processor, for results that do not depend on the
machine; ask for the graphics card with `GPU` (or `Metal`). With `GPU`, when
the GPU runtime does not answer, the network runs on the processor and says
so; an explicit `Metal` that fails is an error.

`Network Threads`: at 0, network B runs on the cores left free by the engines,
the usable cores minus 2 and at most 8 (never fewer than B's own threads: 2
with 4 cores or more, else 1). A value above 0 is used as it is.

### toby level

```
toby level move <uci> [best <cp> played <cp>] [cadence classical|rapid|blitz] [dist <elo>]
```

For the current position and one legal move, prints the likelihood curve of
that move over the ratings 1200 to 3000 by steps of 25, as `info string toby
level ...` lines, the last one being `toby level end ...`. With `best` and
`played`, the Stockfish values are taken as given; without them they are
searched (`values none` without Stockfish). An error gives `toby level error
<reason>`.

### toby batch

```
toby batch begin
toby level move e2e4
toby level move d2d4
toby batch end
```

The `toby level` commands between `begin` and `end` are queued and answered in
order at `end`.

## Parity with Toby 2

The references are computed with the Toby of the commit `56ccef2` (Python,
torch 2.4.1 on the processor, python-chess 1.11.2, Stockfish 19) and compared
with the port. The tolerances are in `docs/CONTRACT.md`.

| Layer | Compared | Result |
|---|---|---|
| Board, move order, SAN | 7,303 positions | identical |
| Encoding of the 112 planes and inputs | 7,296 positions | identical |
| Vocabulary | 7,296 positions | identical |
| Rating conversion | 7,932 cases | identical |
| Stockfish (commands and reading) | 6,364 transcriptions | identical |
| Formulas | dense grid | 1e-12 |

- **Network**, 7,264 positions: on the processor, probabilities within 1.52e-4;
  on CUDA, within 2.99e-5.
- **End to end**: 2,731 searches, 100 % identical (candidates, values, best
  move, path).
- **UCI output of the four displays**: identical, except two ties of
  probability.
- **`toby level`**: 1,054 curves, largest difference 0.00090, and 430 Stockfish
  values identical.

## Speed

Server with 20 shared cores, container of 8 cores, no AVX-512. 200 positions,
medians; the Python engine and the port alternate position by position.

| Measure | Python, CPU | Port, CPU | Python, CUDA (RTX 3090) | Port, CUDA (RTX 3090) |
|---|---|---|---|---|
| First line, no Deepening | 0.134 s | 0.097 s | 0.014 s | 0.009 s |
| Answer, no Deepening | 0.829 s | 0.974 s | 0.389 s | 0.362 s |
| First line, with Deepening | 0.130 s | 0.091 s | 0.015 s | 0.009 s |
| Answer, with Deepening | 2.861 s | 3.526 s | 1.979 s | 1.876 s |
| Peak memory of the process | 2,222 MB | 1,439 MB | 2,228 MB | 1,535 MB |
| Loading | 6.8 s | 6.2 s | 6.1 s, then 4.9 s | 50 s, then 4.2 s |

Each pair of columns comes from runs where its two engines alternate. In every
run the same move is played in 200 positions out of 200.

On the processor the port is a little slower to answer than torch: tract's
matrix products are slower than MKL's. On CUDA both rely on NVIDIA's
libraries for the network, and the port answers 5 to 7 % sooner.

Loading on CUDA: the first launch compiles tract's kernels with NVRTC and
caches them (`~/.cache/tract`); the next launches read the cache. torch ships
its kernels compiled. Peak memory is the process's memory, not the GPU's.

One search of the CUDA run with Deepening took 57 s for the port (the Python
took 6 s on the position just before); replayed 12 times, the same position
takes 1.7 to 2.0 s. A passing load of the shared server is the likely cause.

### macOS Apple Silicon (CPU, Metal)

A Mac with an Apple M4, the release executable (`notichess-toby-macos-aarch64`,
built by the CI), 100 positions, medians. The Python reference does not run
on macOS, so the port is measured alone; its parity is checked by
`scripts/bench.py --reference`, which replays recorded cases against the
reference's answers.

| Measure | CPU | Metal |
|---|---|---|
| Parity with the reference, 100 cases | 100 % identical, same best move | 100 % identical, same best move |
| First line, without Deepening | 0.053 s | 0.030 s |
| Answer, without Deepening | 0.502 s | 0.370 s |
| Peak memory | 1 636 MB | 1 414 MB |
| Load | 1.1 s | 1.1 s |

## Tests and development

```
cargo test --release --locked
```

Tests that need files read the environment; without them they are skipped with
a message.

| Variable | Use |
|---|---|
| `TOBY_MODELS` | folder of the converted models (also the default of `WeightsFile`) |
| `TOBY_FIXTURES` | full reference fixtures |
| `STOCKFISH` | Stockfish 19 executable (also the default of `Stockfish Path`) |
| `TOBY_REQUIRE_MODEL=1` | a missing model fails instead of skipping |
| `TOBY_REQUIRE_FIXTURES=1` | missing full fixtures fail instead of skipping |

The committed subset of the fixtures is always checked. Scripts, in Python,
need the reference source of Toby (`TOBY_SRC`) and its network (`TOBY_WEIGHTS`):

- `scripts/positions.py`: the set of positions;
- `scripts/golden.py`: the reference fixtures, computed with the Python Toby;
- `scripts/export_onnx.py`: the conversion of the network into the files of
  `model-toby2-b`;
- `scripts/bench.py`: the speed bench of the table above, for instance

  ```
  python3 scripts/bench.py --build --positions 20 \
      --engine python="python3 /opt/toby/toby_uci.py" \
      --engine rust=target/release/notichess-toby
  ```

  One `--engine` is enough on a machine without the reference.

What each part must match and how it is tested: `docs/CONTRACT.md`.

## License

AGPL-3.0 (`LICENSE`) with the additional terms of Toby 7(b), 7(c) and 7(e),
and the attribution **Toby © Yosha Iglesias, toby.tribychess.org**: see
`NOTICE.md`.

- Network B is licensed under the GPL-3.0 or later and published separately.
- Stockfish 19 is GPL-3.0 and is started as a separate program.
- The crates built into the executables are listed in `THIRD-PARTY-NOTICES`.
- The order of the moves and the SAN notation reproduce the behavior of
  [python-chess](https://github.com/niklasf/python-chess), on which the
  reference relies.
