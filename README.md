# notichess-toby

A Rust port of **Toby 2**, the human-move engine of Yosha Iglesias.

**Toby © Yosha Iglesias, toby.tribychess.org**

Toby 2 predicts the move a human of a given rating would play, with the win,
draw and loss chances for those players. notichess-toby gives the same answers
as the Python Toby 2, as one executable that speaks UCI, on Linux, Windows and
macOS, on the processor or on a graphics card (CUDA, Metal).

This is a modified version of Toby, not Toby: it is not made or approved by
Yosha Iglesias ([`NOTICE.md`](NOTICE.md)). The repository is private until
Yosha Iglesias agrees on its publication.

## Contents

- [At a glance](#at-a-glance)
- [Quick start](#quick-start)
- [Installation](#installation)
- [Usage](#usage)
- [Performance](#performance)
- [Parity with Toby 2](#parity-with-toby-2)
- [What is ported](#what-is-ported)
- [Building and testing](#building-and-testing)
- [Repository layout](#repository-layout)
- [License](#license)
- [Acknowledgements](#acknowledgements)

## At a glance

| | |
|---|---|
| Same answers as Toby 2 | 2,731 searches out of 2,731 identical; every layer identical or within its tolerance |
| Answer on an NVIDIA RTX 3090 | 0.36 s, 7 % sooner than the Python engine on the same card |
| Answer on an Apple M4 | 0.50 s on the processor, 0.37 s with Metal |
| Memory | 1.4 to 1.5 GB, a third less than the Python engine |
| Systems | Linux, Windows, macOS Apple Silicon, macOS Intel |
| Install | one executable (about 20 MB), the converted network (0.75 GB) and Stockfish 19; no Python |

## Quick start

```sh
# 1. The executable for your system (here macOS Apple Silicon)
gh release download v0.1.0 --repo Notipro/notichess-toby --pattern notichess-toby-macos-aarch64
chmod +x notichess-toby-macos-aarch64

# 2. The converted network, checked
gh release download model-toby2-b --repo Notipro/notichess-toby --dir models
(cd models && shasum -a 256 -c SHA256SUMS)

# 3. Stockfish 19 from https://stockfishchess.org, then start the engine
./notichess-toby-macos-aarch64
```

Then talk to it in UCI:

```
uci
setoption name WeightsFile value models
setoption name Stockfish Path value /path/to/stockfish
setoption name White Rating value 1800
setoption name Black Rating value 2100
isready
position startpos moves e2e4
go movetime 5000
```

In a chess interface, add the executable as a UCI engine, set `WeightsFile`
and `Stockfish Path`, and choose the `Display` that suits the interface.

## Installation

### Executables

Each release holds five executables, each one tested with the converted
network and Stockfish 19 on its own system before it is published, with
`SHA256SUMS`, `LICENSE`, `NOTICE.md` and `THIRD-PARTY-NOTICES`.

| File | System | Graphics card |
|---|---|---|
| `notichess-toby-linux-x86_64` | Linux, static (musl) | none, processor only |
| `notichess-toby-linux-x86_64-cuda` | Linux, glibc | NVIDIA (CUDA) |
| `notichess-toby-windows-x86_64.exe` | Windows | NVIDIA (CUDA) |
| `notichess-toby-macos-aarch64` | macOS, Apple Silicon | Apple (Metal) |
| `notichess-toby-macos-x86_64` | macOS, Intel | none, processor only |

The static Linux executable runs on old distributions and on processors
without AVX. macOS Intel is built and tested but is not a blocking target.

**CUDA.** The CUDA executables load CUDA 12 at run time: the NVIDIA driver,
cudart, NVRTC, cuBLAS and cuDNN on the library path, and the toolkit's headers
(`CUDA_HOME`). On its first launch the engine compiles its kernels and caches
them (`~/.cache/tract`), which takes about a minute; the next launches take a
few seconds. When the CUDA libraries are not found, `Network Device GPU` runs
the network on the processor and says so.

### The converted network

The private release `model-toby2-b` holds network B and the level model,
converted to ONNX:

| File | Content |
|---|---|
| `toby2_b.body.onnx`, `toby2_b.policy.onnx`, `toby2_b.value.onnx`, `toby2_b.meta.json` | network B |
| `toby2_level.onnx`, `toby2_level.meta.json` | the level model of `toby level` |
| `*.sha256`, `SHA256SUMS` | checksums |

```sh
gh release download model-toby2-b --repo Notipro/notichess-toby --dir models
cd models && shasum -a 256 -c SHA256SUMS    # sha256sum -c SHA256SUMS on Linux
```

The engine checks each graph against its checksum when it loads it. The format
is described in [`docs/CONTRACT.md`](docs/CONTRACT.md).

### Stockfish

Stockfish 19 is required and is started as a separate program; it is not
included. Without it, the engine answers with network B alone and says so.

## Usage

The program speaks UCI on its standard input and output; its logs go to the
standard error. Point it at the network and Stockfish with the options
`WeightsFile` and `Stockfish Path`, or with the variables `TOBY_MODELS` and
`STOCKFISH`.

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
| `Human Lines` | check | false | the port's own, see below |
| `Fast Search` | check | false | the port's own, see below |
| `Human Blunder Check` | check | true | accepted, no effect |
| `Base Time` | spin | 0 | 0 to 36000 (seconds) |
| `Increment` | spin | -1 | -1 to 600 (seconds) |
| `WeightsFile` | string | empty | folder of the network; empty: `TOBY_MODELS` |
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
with 4 cores or more, else 1). A value above 0 is used as it is, for the batches
of children too: the numbers do not depend on it.

`Human Lines` (this port's own option, off by default): each line's `pv` is a
sequence of human moves, the move then the most probable reply, and so on. The
final block gives each evaluated move with network B's reply; Deepening gives
its deepened moves the reply it searched with values. In `go infinite`, until
`stop`, each line then grows by network B's own move (value inputs masked),
one move per round up to 10 moves or the end of the game, and each round is
sent again as a block with the same evaluations; then
`info string toby human lines done` says that no line can grow any more. A
`stop` during a round waits for the end of that round (under a second in
general). In a game with a clock, the replies are computed within the move's
time budget. Off, the output and the computations are those of the Python
engine.

`Fast Search` (this port's own option, off by default): the same answer sooner,
with the network on a graphics card (on the processor it changes nothing).
Stockfish's pass 1 is shared by up to 4 engines, pass 2 runs on up to 4 threads,
the children start before pass 1 ends, and on Metal the network's body computes
in half precision (`toby level` then reads that body too: keep the option off
for it). With fewer than 4 cores, Stockfish's passes stay the reference's. The numbers differ a little from the Python engine's; their quality
does not ([docs/PERFORMANCE.md](docs/PERFORMANCE.md)).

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

## Performance

Medians on 200 positions; on the server the port and the Python engine take
turns position by position and play the same move in every position.

| Machine | Python Toby 2 | notichess-toby |
|---|---|---|
| Server, NVIDIA RTX 3090 | 0.389 s | **0.362 s** (7 % sooner) |
| Server, NVIDIA RTX 3090, with Deepening | 1.979 s | **1.876 s** (5 % sooner) |
| Server, processor (x86-64, 8 cores, no AVX-512) | **0.829 s** | 0.974 s (17 % later) |
| Server, processor, with Deepening | **2.861 s** | 3.526 s (23 % later) |
| Apple M4, processor | not measured | 0.502 s |
| Apple M4, Metal | not measured | 0.370 s |
| Peak memory | 2.2 GB | **1.4 to 1.5 GB** |

- On a graphics card, both engines use NVIDIA's libraries for the network and
  the port keeps its lighter work around each call.
- On a processor, the port's matrix products ([tract](https://github.com/sonos/tract))
  are slower than torch's, so it answers later; it shows its first line 28 to
  30 % sooner, because it gives the network the free cores.
- On the M4, Metal and the RTX 3090 land close together: what is left is
  mostly Stockfish, on one thread of the processor.

Method, machines, percentiles, the explanations and the raw results:
[`docs/PERFORMANCE.md`](docs/PERFORMANCE.md).

## Parity with Toby 2

The references are computed with the Python Toby 2 at commit `56ccef2` (torch
2.4.1 on the processor, python-chess 1.11.2, Stockfish 19) and compared with
the port. The tolerances are in [`docs/CONTRACT.md`](docs/CONTRACT.md).

| Layer | Compared | Result |
|---|---|---|
| Board, move order, SAN | 7,303 positions | identical |
| Encoding of the 112 planes and inputs | 7,296 positions | identical |
| Vocabulary | 7,296 positions | identical |
| Rating conversion | 7,932 cases | identical |
| Stockfish (commands and reading) | 6,364 transcriptions | identical |
| Formulas | dense grid | within 1e-12 |
| Network, processor | 7,264 positions | probabilities within 1.52e-4 |
| Network, CUDA | 7,264 positions | probabilities within 2.99e-5 |
| End to end, processor | 2,731 searches | 100 % identical (candidates, values, best move, path) |
| End to end, CUDA | 200 searches | 100 % identical |
| End to end, Apple M4, processor and Metal | 100 cases each | 100 % identical |
| UCI output of the four displays | every case | identical, except two ties of probability |
| `toby level` | 1,054 curves | largest difference 0.00090; 430 Stockfish values identical |

The reference fixtures are in the private release `fixtures-toby2` (35 MB):

```sh
gh release download fixtures-toby2 --repo Notipro/notichess-toby
shasum -a 256 -c SHA256SUMS
zstd -dc toby2-fixtures.tar.zst | tar -xf -    # creates fixtures/
```

## What is ported

- The Standard product of Toby 2: network B on the processor or a graphics
  card, Stockfish 19 for the values of the candidate moves, Deepening.
- `toby level` and `toby batch`.
- The four displays: ChessBase, Nibbler, Standard, Full.

Not ported (also listed in `src/search.rs`):

- the Accurate mode (the Leela head) and the other products' modules;
- Toby 1.0 (Maia-3 is left out; use `toby level` instead);
- the `TOBY2_*` development overrides, except `TOBY2_CHILD_THREADS`; their
  defaults are constants;
- the pipelining of Deepening.

## Building and testing

Rust is pinned by `rust-toolchain.toml`; `rustup` installs it on first use.

```sh
cargo build --release --locked                     # processor
cargo build --release --locked --features cuda     # NVIDIA, Linux and Windows
cargo build --release --locked --features metal    # Apple, macOS
cargo test --release --locked
```

Tests that need files read the environment; without them they are skipped
with a message. The committed subset of the fixtures (`tests/fixtures`) is
always checked.

| Variable | Use |
|---|---|
| `TOBY_MODELS` | folder of the converted network (also the default of `WeightsFile`) |
| `TOBY_FIXTURES` | the full reference fixtures (`fixtures-toby2`) |
| `STOCKFISH` | Stockfish 19 executable (also the default of `Stockfish Path`) |
| `TOBY_REQUIRE_MODEL=1` | a missing network fails instead of skipping |
| `TOBY_REQUIRE_FIXTURES=1` | missing full fixtures fail instead of skipping |

The Python scripts need the reference source of Toby (`TOBY_SRC`) and its
network (`TOBY_WEIGHTS`), except `bench.py` with the port alone:

| Script | Use |
|---|---|
| `scripts/positions.py` | the sets of positions |
| `scripts/golden.py` | the reference fixtures, computed with the Python Toby 2 |
| `scripts/export_onnx.py` | the conversion of the network into the files of `model-toby2-b` |
| `scripts/bench.py` | the speed bench, and the parity of an executable (`--reference`) |

The CI lints and tests every push on Linux, and the full matrix (Windows,
macOS) on demand. A `v*` tag builds the five executables, tests each one with
the network and Stockfish on its own system, and creates a draft release.

What each part must match and how it is tested:
[`docs/CONTRACT.md`](docs/CONTRACT.md).

## Repository layout

```
src/
  board.rs       board, legal moves in python-chess order, SAN
  encoding.rs    history, transforms, the 112 input planes and context inputs
  vocab.rs       the 4,352-move vocabulary
  rating.rs      rating conversions
  net.rs         the network on the processor, CUDA or Metal (tract)
  stockfish.rs   the Stockfish 19 driver
  math.rs        expected score, blunder penalty, display formulas
  search.rs      the Toby 2 search: candidates, heads, child moves, Deepening, time
  level.rs       toby level
  uci.rs         UCI front end, options, provisional block, batch
  display.rs     the four displays
  dump.rs        TOBY2_DUMP, same lines as the Python engine
tests/           one file per module, against the reference fixtures
scripts/         positions, fixtures, conversion, bench (Python)
docs/
  CONTRACT.md    formats, tolerances, fixtures
  PERFORMANCE.md speed, method and results
  benchmarks/    raw results of the bench
```

## License

AGPL-3.0 ([`LICENSE`](LICENSE)) with the additional terms 7(b), 7(c) and 7(e)
of Toby, and the attribution **Toby © Yosha Iglesias, toby.tribychess.org**:
see [`NOTICE.md`](NOTICE.md).

- Network B is licensed under the GPL-3.0 or later and published separately.
- Stockfish 19 is GPL-3.0 and is started as a separate program.
- The crates built into the executables are listed in
  [`THIRD-PARTY-NOTICES`](THIRD-PARTY-NOTICES).
- The order of the moves and the SAN notation reproduce the behavior of
  [python-chess](https://github.com/niklasf/python-chess), on which the
  reference relies.

## Acknowledgements

- **Yosha Iglesias** for Toby, its networks and its reference implementation.
- **Leela Chess Zero**, whose BT4 network network B is fine-tuned from.
- **Stockfish**, for the values of the candidate moves.
- **python-chess**, whose behavior the board reproduces.
- **tract**, which runs the network on every system.
