# Performance

How fast the port answers compared with the Python Toby 2, on a server with an
NVIDIA graphics card and on an Apple M4 Mac. Every number comes from
`scripts/bench.py`; the raw results are in [`benchmarks/`](benchmarks/).

## Summary

- **Same moves.** On the server, the port and the Python engine play the same
  move in every position of the four runs (4 × 200). On the Mac, the port's
  answers match the recorded reference answers in 100 cases out of 100, on the
  processor and with Metal. The full parity checks are in the
  [README](../README.md#parity-with-toby-2).
- **NVIDIA graphics card: the port is faster.** It answers 7 % sooner without
  Deepening and 5 % sooner with it; its first line comes in 9 ms instead of
  14 to 15 ms.
- **Processor: the port is slower to answer, faster to show its first line.**
  The answer comes 17 % later without Deepening and 23 % later with it; the
  first line comes 28 to 30 % sooner.
- **Memory: about a third less.** 1.4 to 1.5 GB instead of 2.2 GB.
- **Apple M4: 0.50 s on the processor, 0.37 s with Metal** (the Python engine
  was not measured on the Mac).

## Machines

| Machine | Processor | Graphics card | Notes |
|---|---|---|---|
| Server | x86-64, 20 cores, AVX2 without AVX-512 | NVIDIA GeForce RTX 3090 (CUDA 12) | Linux; each run in a container limited to 8 cores; shared with other jobs |
| Mac | Apple M4, 10 cores | Apple M4 (Metal) | the release executable built by the CI |

Python engine: Toby 2 at commit `56ccef2`, torch 2.4.1 (CUDA 12.1 build),
python-chess 1.11.2. Both engines start the same Stockfish 19.

## Method

- **Positions**: the `e2e` cases of the reference fixtures, drawn with the seed
  `20261213`, opening, middlegame and endgame in turn; two warm-up positions
  are run first and dropped. 200 positions on the server, 100 on the Mac.
- **Alternation**: on the server the two engines take turns position by
  position (Python then port, then port then Python), with the same options:
  Display Standard, MultiPV 500, win/draw/loss shown, provisional lines on,
  Network Threads 0 (each engine's own choice), and each case's ratings,
  rating source and time control.
- **Stockfish**: no shared cache between searches and no third speculative
  engine, as when the fixtures were computed.
- **Search**: without Deepening, `go movetime 600000`, a budget no search
  reaches, so the engine answers when it is done; with Deepening,
  `go infinite`, stopped right after the answer is complete.
- **Measures**:
  - *first line*: from `go` to the first line of the provisional block;
  - *answer*: from `go` to the end of the answer (with Deepening, the deepened
    answer);
  - *peak memory*: the largest resident size of the engine process (`VmHWM`
    on Linux; sampled every 20 ms on macOS, a lower bound). Stockfish and the
    graphics card's memory are not counted;
  - *load*: from `isready` to `readyok` on a fresh process, three times.

## Results

Medians, with the 90th percentile and the maximum of the answer.

### Server, processor

| Measure | Python | Port | Port vs Python |
|---|---|---|---|
| First line, median (p90) | 0.134 s (0.205) | 0.097 s (0.150) | 28 % sooner |
| Answer, median | 0.829 s | 0.974 s | 17 % later |
| Answer, p90 / max | 1.418 / 2.180 s | 1.800 / 2.995 s | |
| First line with Deepening, median | 0.130 s | 0.091 s | 30 % sooner |
| Answer with Deepening, median | 2.861 s | 3.526 s | 23 % later |
| Answer with Deepening, p90 / max | 4.625 / 7.249 s | 6.097 / 8.949 s | |
| Peak memory | 2,222 MB | 1,439 MB | 35 % less |
| Load, mean of 3 | 6.8 s | 6.2 s | |
| Same move | | | 200 / 200, twice |

### Server, NVIDIA RTX 3090

| Measure | Python | Port | Port vs Python |
|---|---|---|---|
| First line, median (p90) | 0.014 s (0.016) | 0.009 s (0.009) | 36 % sooner |
| Answer, median | 0.389 s | 0.362 s | 7 % sooner |
| Answer, p90 / max | 0.543 / 0.746 s | 0.519 / 0.713 s | |
| First line with Deepening, median | 0.015 s | 0.009 s | 40 % sooner |
| Answer with Deepening, median | 1.979 s | 1.876 s | 5 % sooner |
| Answer with Deepening, p90 / max | 2.924 / 6.105 s | 2.716 / 57.4 s | see below |
| Peak memory | 2,228 MB | 1,535 MB | 31 % less |
| Load, first launch then next ones | 6.1 s, then 4.9 s | 50 s, then 4.2 s | see below |
| Same move | | | 200 / 200, twice |

Against the Python engine on the processor, the port on the graphics card
answers 2.3 times sooner (0.362 s against 0.829 s).

### Apple M4, port alone

| Measure | Processor | Metal |
|---|---|---|
| First line, median (p90) | 0.053 s (0.067) | 0.030 s (0.044) |
| Answer, median | 0.502 s | 0.370 s |
| Answer, p90 / max | 0.798 / 1.193 s | 0.527 / 1.199 s |
| Peak memory | 1,636 MB | 1,414 MB |
| Load, mean of 3 | 1.1 s | 1.1 s |
| Parity with the reference answers, 100 cases | 100 % identical | 100 % identical |

The Mac runs `scripts/bench.py --reference`, which replays recorded cases and
compares each line of the port with the reference's answer, within the
tolerances of [`CONTRACT.md`](CONTRACT.md).

## Why the numbers differ

**On the processor the port answers later.** The answer is mostly network
work: the win/draw/loss of every candidate's replies, in batches of 32, which
is nearly all matrix products. The port runs the network with
[tract](https://github.com/sonos/tract), whose matrix products reach about
37 GFLOP/s per thread on this server, against about 57 for torch, which uses
Intel's libraries. The rest of the work (board, encoding, Stockfish's output)
is faster in Rust but weighs little next to the network. Deepening runs the
network more, so the gap grows from 17 to 23 %.

**On the processor the first line comes sooner.** The computation is not
faster: when `Network Threads` is 0, the port gives network B the cores left
free by the engines (the usable cores minus 2, at most 8), where the Python
gives it 2. With 2 threads the port's first line took 0.20 s against the
Python's 0.14 s (20 positions). The results are identical to the bit whatever
the number of threads.

**On the graphics card the port is faster.** Both engines run the matrix
products with NVIDIA's cuBLAS, so tract's handicap on the processor is gone,
and the port keeps its lighter work around each call. That shows most on the
first line, which runs the network on a single position (9 ms against 14 ms).

**What is left on a graphics card is mostly Stockfish.** Stockfish runs on the
processor, on one thread, with fixed node counts, as in Toby 2; a faster
graphics card does not change it. The RTX 3090 (0.36 s) and the M4 with Metal
(0.37 s) land close together although the cards are very different.

**Memory.** The Python process holds the interpreter and torch's libraries; the
port holds the converted weights (0.75 GB in fp32) and its prepared graphs.

**Loading on CUDA.** On its first launch, tract compiles its CUDA kernels with
NVRTC and caches them in `~/.cache/tract`; the next launches read the cache.
torch ships its kernels compiled. On a player's machine the 50 s are paid once,
and again after an update of tract or of NVRTC. On the server each run starts
in a new container, without the cache.

**The Mac against the server.** The same port answers in 0.50 s on the M4's
processor and in 0.97 s on the server's: the M4's cores are much faster one by
one, and the Mac was not shared.

## Two deliberate differences that change the timing

The numbers of the answer do not change; only when they come.

- The best move does not wait for the win/draw/loss of the child moves to be
  complete; the Python engine waits, only to set torch's thread count back.
- The child moves have no 30 s limit; they stop on `stop` or at the end of the
  time budget. The Python limit made the output depend on the machine's speed.

## One outlier

In the CUDA run with Deepening, one search took 57.4 s for the port; the
Python engine took 6.1 s on the position just before, three times its usual
time. Replayed 12 times alone, the same position takes 1.7 to 2.0 s for the
port and 1.8 to 2.2 s for the Python engine, with the same move. A passing
load of the shared server is the likely cause; it is not proven.

## History

The first bench gave the port 2.4 times slower than the Python engine (1.69 s
on 20 positions of a loaded server). The Python engine computes the child
moves with up to 8 threads, the port did it with 2. tract now takes one pool
of threads per call, without reloading the network: the child moves run on
their own threads, and network B on the free cores.

## Reproduce

On a Linux machine with the reference (`TOBY_SRC`, `TOBY_WEIGHTS`), the models
(`TOBY_MODELS`), the fixtures (`TOBY_FIXTURES`) and Stockfish 19
(`STOCKFISH`):

```sh
# processor, without then with Deepening
python3 scripts/bench.py --build --positions 200 --deepening off --print-json \
    --engine python="python3 $TOBY_SRC/toby_uci.py" --engine rust=target/release/notichess-toby
python3 scripts/bench.py --positions 200 --deepening on --print-json \
    --engine python="python3 $TOBY_SRC/toby_uci.py" --engine rust=target/release/notichess-toby

# NVIDIA card: --build compiles the CUDA executable into target-gpu
python3 scripts/bench.py --build --device gpu --positions 200 --deepening off --print-json \
    --engine python="python3 $TOBY_SRC/toby_uci.py" --engine rust=target-gpu/release/notichess-toby
```

On a machine without the reference, give only `--engine rust=<executable>`.
On a Mac, `--reference` checks the executable's answers against the recorded
ones:

```sh
python3 scripts/bench.py --reference --positions 100 --device gpu \
    --engine rust=./notichess-toby-macos-aarch64
```

The bench stops with an error when an engine asked for the graphics card ran
on the processor.

## Raw results

| File | Run |
|---|---|
| `benchmarks/server-cpu.json` | server, processor, without Deepening |
| `benchmarks/server-cpu-deepening.json` | server, processor, with Deepening |
| `benchmarks/server-cuda.json` | server, RTX 3090, without Deepening |
| `benchmarks/server-cuda-deepening.json` | server, RTX 3090, with Deepening |
| `benchmarks/mac-m4-cpu.json`, `benchmarks/mac-m4-metal.json` | Mac, speed |
| `benchmarks/mac-m4-parity-cpu.json`, `benchmarks/mac-m4-parity-metal.json` | Mac, parity with the reference |

Each file holds the options, the per-position times and moves, and the summary.

## Fast Search

The option `Fast Search` (off by default, graphics card only) changes the
search, so it is judged on quality, not on identity.

**Speed**, MacBook Air M4, Metal, 30 to 50 positions of blitz games, runs
alternated (the machine has no fan: single runs are not comparable).

| Answer, median | Reference search | Fast Search |
|---|---|---|
| Toby alone | 0.29 to 0.31 s | 0.15 s |
| Another Stockfish on 6 threads beside it | 0.57 s | 0.26 s |
| Memory, Toby and its engines | 1,150 MB | 1,275 MB |

**Stockfish's values**, 220 positions, against a search of 4 million nodes on
every move and 3 million on the candidates. Error in expected score (points out
of 100); the gap to the reference search with its 95 % interval.

| | Reference search | Both passes on 4 threads |
|---|---|---|
| Time of both passes | 269 ms | 109 ms |
| Error on the candidates | 1.65 | 1.67 (+0.02 +/- 0.14) |
| Error weighted by the human probability | 1.65 | 1.63 (-0.03 +/- 0.13) |
| Loss of the best valued move | 0.47 | 0.39 (-0.08 +/- 0.17) |

The errors above 10 points stay rare (1.3 % of the candidates against 0.9 %).
Several threads make a search vary a little from one run to the next.

**The prediction of human moves**, 450 positions of blitz games (1500, 1900 and
2200 on Lichess), two runs: the mean surprise on the move played goes from 1.4142
to 1.4138 and 1.4141 (-0.0004 and -0.0001 +/- 0.0028), the most probable move is
the same in 99.3 and 99.1 % of the positions, the probabilities move by 0.9 % on
average.

Tried and dropped: pass 1 shared by four engines (4 ms sooner, the same
quality, 630 MB more), each candidate searched alone (its value is as good, the
order of the candidates less), pass 2 on 6 threads (less accurate), tract's
other matrix kernels on Metal (no faster), Human Lines' replies for the lines
shown only (no faster), and any of this with the network on
the processor (the network is the limit there, and takes the cores).

## The processor beside another engine

On the M4 (10 cores), with another Stockfish on 6 threads, three alternated runs
of 20 positions: the child batches on 6 threads answer in 1.35 s on average,
on 8 (the automatic count) in 1.76 s. An interface in that case sets
`Network Threads`, which the child batches follow.
