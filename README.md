<div align="center">

# XMTCore

**A UCI chess engine in C++17 with AVX2 NNUE evaluation and a compact policy/value network for move ordering.**

[![License: GPL v3](https://img.shields.io/badge/license-GNU%20GPL%20v3.0-blue.svg)](LICENSE)
[![Latest Release](https://img.shields.io/github/v/release/amito12309856/XMTCore?label=release)](https://github.com/amito12309856/XMTCore/releases/latest)
[![CI](https://img.shields.io/github/actions/workflow/status/amito12309856/XMTCore/ci.yml?label=CI)](https://github.com/amito12309856/XMTCore/actions/workflows/ci.yml)
[![Release Build](https://img.shields.io/github/actions/workflow/status/amito12309856/XMTCore/release.yml?label=release%20build)](https://github.com/amito12309856/XMTCore/actions/workflows/release.yml)
[![Language: C++17](https://img.shields.io/badge/language-C%2B%2B17-00599C.svg)](https://isocpp.org/)

[Lichess: @XMTCore](https://lichess.org/@/XMTCore) · [Releases](https://github.com/amito12309856/XMTCore/releases) · [Issues](https://github.com/amito12309856/XMTCore/issues)

</div>

---

## Overview

XMTCore is a UCI chess engine with a clean alpha-beta search, a quantized NNUE evaluator, and a separate
convolutional `PolicyValueNet` for move ordering and root move tiebreaking. Both networks are evaluated by
self-contained C++ implementations; runtime use requires no Python, PyTorch, ONNX Runtime, or extra DLLs.

- **Search:** Negamax / PVS with Lazy SMP (1-64 threads), shared lock-free transposition table.
- **Evaluation:** the SCReLU NNUE (`xmtcore_nnue.bin`) scores search positions; PeSTO is the fallback if NNUE
  weights are unavailable. The separate `xmtcore.nn` PolicyValueNet supplies move-ordering priors and a root tiebreak.
- **Endgames:** Syzygy 3-4-5 piece tablebases via Fathom.
- **Pondering:** full UCI support (`go ponder` / `ponderhit`).
- **Not supported:** Chess960.

---

## Quick Start

1. Download the build that matches your CPU from the [latest release](https://github.com/amito12309856/XMTCore/releases/latest).
2. Keep the release's `weights` folder next to the executable. It contains both `xmtcore_nnue.bin` (NNUE evaluation)
   and `xmtcore.nn` (policy/value network). The engine also checks for either file beside the executable.
3. Add the executable to any UCI GUI (Arena, Cute Chess, En Croissant, Banksia, ...) or use it with a tournament manager.

| Binary | Target | Recommended for |
|---|---|---|
| `XMTCore.exe` | `x86-64-v3` (AVX2) | Modern CPUs (roughly 2015 and newer). Fastest build; use this one by default. |
| `XMTCore-generic.exe` | baseline `x86-64` | Older CPUs without AVX2, or if `XMTCore.exe` fails to start. |

> **Important:** if `xmtcore_nnue.bin` is missing or invalid, the engine falls back to PeSTO evaluation. If
> `xmtcore.nn` is missing, NNUE evaluation still works, but policy move ordering and the root tiebreak are disabled.
> Set `NNUEPath` or `NNPath` to use files in custom locations.

**Suggested settings for testing:** `Threads` = number of physical cores, `Hash` = 64-512 MB per game (see
[UCI options](#uci-options)), `Move Overhead` = 100-150 ms.

---

## Strength & Version History

| Version | Highlights | Lichess (`@XMTCore`) | CCRL 40/15 | CCRL Blitz |
|---|---|---|---|---|
| **v1.0.0** | Bitboard core, Lazy SMP, PeSTO evaluation, `PolicyValueNet` (129,591 training games) | Debut: 1225 -> 1900 Blitz | TBD | TBD |
| **v1.1.0** | Full UCI pondering (`go ponder` / `ponderhit`) | n/a | TBD | TBD |
| **v1.2.0** | Syzygy tablebases, 3-4-5 pieces, via Fathom (`SyzygyPath`) | n/a | TBD | TBD |
| **v1.3.0** | Pin-aware SEE, updated network (132,151 training games, loss 6.38) | **2185 Blitz / 2294 Bullet / 2488 Rapid (prov.)**, wins against bots rated 2200-2541 | TBD | TBD |
| **v1.4.0** | Cross-root repetition fix, 50-move null-move fix, extended Syzygy WDL probing (`halfmove < 90`), adaptive low-time check, thread-local NN buffers & lazy SEE | **2227 Blitz / 2294 Bullet** | TBD | TBD |
| **v1.5.0** | Internal Iterative Reductions (IIR, -22% nodes at fixed depth, +23.2 Elo validated) | **2282 Blitz / 2623 Rapid** | TBD | TBD |
| **v2.0.0** | Initial dual-perspective NNUE (`16 King Buckets`, `(12,288 -> 512) x 2 -> 8 Output Buckets`, SCReLU, AVX2, lazy accumulator) | Active | TBD | TBD |
| **v2.0.1** | Corrected NNUE model metadata and inference scale (`clip=127`, `output_scale=16`); release contains both NNUE and PolicyValueNet weights | **2314 Blitz / Rapid** | TBD | TBD |
| **v2.1.0** (current) | Self-play fine-tuned SCReLU NNUE (`(12,288 -> 512) x 2 -> 8` output buckets, `clip=127`, `output_scale=16`), trained on a 5M-position mixed dataset: 4M Stockfish positions + 1M XMTCore self-play positions from 15,474 games (`score_mix=0.75`). +391.6 ± 97.6 Elo over v2.0.1 (87W - 7D - 6L, 100 paired games, `3s + 0.03s`); vs Stockfish 16 `UCI_Elo` 2500: 1W - 12D - 17L (v2.0.1) -> 13W - 11D - 6L (30 paired games, `3s + 0.03s`) | Active | TBD | TBD |

Lichess profile: <https://lichess.org/@/XMTCore>. Lichess ratings depend on the opponent pool and are not
comparable to CCRL ratings. CCRL columns will be filled in once the lists are published.

### Calibration matches (author's measurements)

| Opponent | Result |
|---|---|
| Stockfish 16, `UCI_Elo` 1500 | 16 / 16 |
| Stockfish 16, `UCI_Elo` 2200 | 15 / 16 |
| Stockfish 16, `UCI_Elo` 2500, v2.0.1 | 1W - 12D - 17L |
| Stockfish 16, `UCI_Elo` 2500, v2.1.0 | 13W - 11D - 6L (13 / 30 wins, 18.5 / 30 points = 61.7%) |
| XMTCore v2.0.1, played by v2.1.0 | 87W - 7D - 6L (+391.6 ± 97.6 Elo) |

The 1500 and 2200 matches use `UCI_LimitStrength` with 0.1 s per Stockfish move (XMTCore on a clock with
increment), colors alternating. `UCI_Elo` is calibrated by Stockfish for longer time controls, so these figures
are relative and the sample is small (16 games per level). Reproduce with:

```
python tools/match.py --engine ./XMTCore --stockfish /path/to/stockfish --elo 1500 --games 8
```

The `UCI_Elo` 2500 rows (30 games) and the v2.0.1 gauntlet (100 games) are paired: every opening is played with
both colors, at `3s + 0.03s`. The same caveats apply: `UCI_Elo` is relative, and 30 games is a small sample.

---

## Technical Overview

### Specifications

| Item | Value |
|---|---|
| Protocol | UCI |
| Language | C++17 (search, move generation, network inference); Python 3 / PyTorch (training, export) |
| Board representation | Bitboards, magic bitboards for sliders |
| Search | Negamax, PVS, iterative deepening, aspiration windows, Lazy SMP (1-64 threads) |
| Transposition table | Shared, lock-free, 16-byte entries, flags EXACT / ALPHA / BETA |
| Evaluation | Dual-perspective SCReLU NNUE; PeSTO fallback |
| NNUE | `(12,288 -> 512) x 2 -> 8` output buckets, 16 king buckets, AVX2 inference |
| Policy/value network | `PolicyValueNet`, input `(12, 8, 8)`, 3 x conv3x3 (32 channels), policy over 4096 from-to pairs, scalar value |
| Network files | `weights/xmtcore_nnue.bin` (NNUE), `weights/xmtcore.nn` (policy/value) |
| Endgame tablebases | Syzygy 3-4-5 pieces (Fathom) |
| Not supported | Chess960 |

### Search

| Component | Details |
|---|---|
| Core | Negamax with Principal Variation Search, iterative deepening, aspiration windows (from depth 5) |
| Parallelism | Lazy SMP. Threads share the transposition table and search the root with staggered depths. Each thread keeps its own history, killers, and network cache. Reported `nodes` and `nps` are summed over all threads |
| Transposition table | Single shared table, bound flags `EXACT`, `ALPHA` (upper), `BETA` (lower), mate-score normalization |
| Pruning | Null-move pruning (NMP), reverse futility pruning, razoring, futility pruning, late-move pruning, SEE-based pruning of losing captures |
| Reductions / extensions | Late move reductions (LMR), check extension |
| Static exchange evaluation | Pin-aware SEE |
| Quiescence | Captures and queen promotions with SEE and delta pruning; full evasion generation when in check |
| Move ordering | Hash move, winning captures (SEE), killers, countermove heuristic, history heuristic, network policy prior |
| Draws | Fifty-move rule, repetition (including game history), insufficient material |
| Tablebases | Syzygy 3-4-5 pieces via Fathom (`SyzygyPath`) |
| Pondering | `go ponder` / `ponderhit` |
| Time management | Soft/hard limits derived from `wtime`/`btime`/`winc`/`binc`/`movestogo`, plus `Move Overhead` |

### NNUE evaluation and policy network

The NNUE is the primary position evaluator throughout search. Its quantized feature transformer uses 12,288
king-relative piece features and 512 hidden units per perspective, followed by one of eight SCReLU output
buckets. The trained model uses `clip=127` and `output_scale=16`. The AVX2 build accelerates inference; the
generic x86-64 build uses the portable implementation. If the NNUE file is absent or rejected, the engine uses
the classical PeSTO evaluation instead.

`xmtcore.nn` is a separate convolutional `PolicyValueNet`. It does not replace NNUE evaluation; it provides:

| Use | Where | Controlled by |
|---|---|---|
| Policy head as move-ordering prior | Root and the first `NNPly` plies, cached by Zobrist key (`NNCache`) | `UseNN`, `NNPly` |
| Value head + policy head as tiebreak | Root moves whose search score is within `NNMargin` cp of the best | `UseNN`, `NNMargin`, `NNValueCp`, `NNPolicyCp` |

The tiebreak never selects a move outside the margin, so material safety is always determined by the search.

### Network: `PolicyValueNet`

| Layer | Shape |
|---|---|
| Input | `(12, 8, 8)`: side to move in planes 0-5, opponent in planes 6-11; squares mirrored (`square ^ 56`) when Black is to move |
| Trunk | 3 x (conv 3x3, 32 channels, ReLU) |
| Policy head | conv 1x1 (32 to 16); source and destination projections (16x16); `src . dst / 4` gives 4096 logits indexed `from * 64 + to`; plus a 5-element `promotion_bias` |
| Value head | global average pool, linear 32 to 64, ReLU, linear 64 to 1, tanh |

Current network: generation 1002, trained on ~132,151 games (self-play, grandmaster PGN, tactical distillation).

<details>
<summary><code>xmtcore.nn</code> binary format</summary>

Little-endian. Header: magic `XMTN`, then eight `uint32`: version (1), input channels (12), channels (32),
embedding (16), value hidden size (64), generation, games trained, reserved. Followed by float32 tensors in
this order: conv1 weights `(3,3,12,32)`, conv1 bias, conv2 weights `(3,3,32,32)`, conv2 bias, conv3 weights,
conv3 bias, policy-feature weights `(16,32)`, bias `(16)`, `from_head` `(16,16)`, `to_head` `(16,16)`, value
layer 1 weights `(64,32)`, bias `(64)`, value layer 2 weights `(64)`, `promotion_bias` `(5)`, value layer 2
bias. Convolution weights are stored as `(ky, kx, in, out)`.

</details>

### Architecture

```
  Training pipeline (Python / PyTorch)                 Engine (C++17, no dependencies)
  ------------------------------------                 -------------------------------
  self-play, GM PGN, distillation
  train_pgn.py, distill_engine.py                      +----------------------------------------+
            |                                          |  UCI loop (main.cpp)                   |
            v                                          |    go / stop / setoption / position    |
     checkpoint.pth                                    +--------------------+-------------------+
            |                                                               |
            | export_model.py                           +-------------------v-------------------+
            v                                           |  Searcher (Lazy SMP manager)          |
  +-------------------+     weights/xmtcore.nn          |    shared TT (lock-free)              |
  | xmtcore.nn        +-------------------------------->|    Worker 0 : time, output, root pick |
  | nn_reference.txt  |                                 |    Worker 1..N-1 : helper searches    |
  +-------------------+                                 +----+-----------------------+----------+
                                                             |                       |
                                                 +-----------v---------+  +----------v----------+
                                                 | NNUE (nnue.cpp)     |  | PolicyValueNet      |
                                                 | primary evaluation  |  | policy: move order  |
                                                 | PeSTO is fallback   |  | value: root tiebreak|
                                                 +---------------------+  +---------------------+
```

---

## UCI Options

| Option | Type | Default | Range | Description |
|---|---|---|---|---|
| `Hash` | spin | 64 | 1-4096 | Transposition table size in MB |
| `Threads` | spin | 1 | 1-64 | Number of search threads (Lazy SMP) |
| `Ponder` | check | false | | Enables pondering (`go ponder` / `ponderhit`) |
| `Move Overhead` | spin | 100 | 0-5000 | Time (ms) reserved per move for communication latency |
| `Clear Hash` | button | | | Clears the transposition table and per-thread heuristics |
| `SyzygyPath` | string | | | Path to Syzygy tablebase files (3-4-5 pieces) |
| `UseNN` | check | true | | Enables the network (move ordering and root tiebreak) |
| `NNPath` | string | empty | | Path to `xmtcore.nn`; by default checks beside the executable, then `weights/xmtcore.nn` |
| `UseNNUE` | check | true | | Enables NNUE position evaluation; if disabled, search uses classical PeSTO evaluation |
| `NNUEPath` | string | empty | | Path to `xmtcore_nnue.bin`; by default checks beside the executable, then `weights/xmtcore_nnue.bin` |
| `NNPly` | spin | 2 | 0-6 | Plies from the root at which the policy is used for move ordering |
| `NNMargin` | spin | 15 | 0-100 | Root tiebreak margin in centipawns; 0 disables the tiebreak |
| `NNValueCp` | spin | 30 | 0-300 | Tiebreak weight of the value head (centipawns at value = 1) |
| `NNPolicyCp` | spin | 20 | 0-300 | Tiebreak weight of the policy head (centipawns at probability = 1) |

Unknown options are ignored.

---

## Building from Source

Keep the `weights` directory beside the executable, or set `NNUEPath` and `NNPath` to custom network paths.
By default, the engine checks for each network beside the executable and then under `weights/`.

### Linux / macOS / MinGW (make)

```
make                       # g++ -O3 -march=native -flto
make ARCH=x86-64-v3        # portable AVX2 build (use x86-64-v2 for older CPUs)
make test                  # perft(5) check
```

Plain `gcc` / `g++` (the Fathom tablebase prober is C, so it is compiled separately and linked in):

```
gcc -O3 -std=c11 -flto -DNDEBUG -Isrc/fathom -c src/fathom/tbprobe.c -o tbprobe.o && g++ -O3 -std=c++17 -march=native -flto -DNDEBUG -Isrc/fathom -o XMTCore src/*.cpp tbprobe.o -pthread
```

### Windows, MSVC

Open "x64 Native Tools Command Prompt for VS 2022" in the repository root:

```
build.bat              # AVX2 build         -> XMTCore.exe
build.bat generic      # baseline x64 build -> XMTCore-generic.exe
```

### Windows, MinGW-w64 (MSYS2)

```
build_mingw.bat              # x86-64-v3 (AVX2) -> XMTCore.exe
build_mingw.bat generic      # baseline x86-64  -> XMTCore-generic.exe
```

---

## Verification

XMTCore ships with deterministic self-checks so that any build can be validated quickly:

```
XMTCore --perft 5
XMTCore --perft 6
XMTCore --nnue-test weights/nnue_reference.txt weights/xmtcore_nnue.bin
XMTCore --nn-test weights/nn_reference.txt weights/xmtcore.nn
XMTCore --bench 12 1 64
XMTCore --bench 20 8 512
XMTCore --version
```

| Command | Expected |
|---|---|
| `--perft 5` | `perft(5) = 4865609` |
| `--perft 6` | `perft(6) = 119060324` |
| `--nnue-test <ref> <weights>` | `errors=0 -> OK` |
| `--nn-test <ref> <nn>` | `max\|dValue\|` below 2e-3, `max\|dLogit\|` below 2e-2, `errors=0`, `OK` |
| `--bench <depth> <threads> <hash_mb>` | Fixed-depth search of six positions; prints total nodes and aggregate nps |
| `--version` | `XMTCore 2.1.0` |

`nn_reference.txt` is generated by `export_model.py` from the PyTorch model. `--nn-test` compares the C++
forward pass against those reference outputs, including positions with Black to move.

### Performance (author's measurements)

Measured on a Windows 11 x64 machine with 16 GB RAM.

| Measurement | Result |
|---|---|
| `perft(5)` | 4,865,609 nodes, 34.1 Mnps |
| `perft(6)` | 119,060,324 nodes |
| Search speed, 1 thread | ~3.5 Mnps |
| Search speed, 8 threads (Lazy SMP, Hash 512 MB) | ~25-26 Mnps aggregate; depth 20-27 in middlegame and endgame positions |
| C++ vs PyTorch parity, 46 reference positions | `max\|dValue\|` = 0.000001, `max\|dLogit\|` = 0.000008, 0 errors |
| Lichess (`@XMTCore`), first run with the C++ search | 19 wins, 0 draws, 0 losses (+426 rating) |

The Lichess result is a rating-pool outcome and depends on the opponent distribution.

---

## Training Pipeline

`PolicyValueNet` is trained in PyTorch (CUDA-capable) from three data sources: **self-play**, **grandmaster PGN
games**, and **tactical distillation** from a teacher engine.

```
cd training
python -m venv .venv && .venv/Scripts/activate        # Linux: source .venv/bin/activate
pip install -r requirements.txt

python train_pgn.py masters.pgn 25000                 # supervised training from PGN
python distill_engine.py /path/to/teacher_engine 50000 masters.pgn
python export_model.py                                # writes ../weights/xmtcore.nn and nn_reference.txt
```

- `train_pgn.py` and `distill_engine.py` update `checkpoint.pth` in the working directory.
- `export_model.py` loads `population[0]` (the individual used for play; `--best-index` selects another) and
  writes the binary weights together with reference outputs computed by the PyTorch model on 40+ positions.
- The exporter assumes the architecture compiled into the engine (`Network::C/E/H` in `src/nn.h`) and aborts
  if the checkpoint differs.
- `export_model.py --onnx model.onnx` additionally writes an ONNX file for use with other tools; the engine
  itself does not use it.

After every export, verify parity:

```
XMTCore --nn-test weights/nn_reference.txt weights/xmtcore.nn
```

### NNUE training

The v2.1.0 NNUE is a fine-tune of the v2.0.1 model on a 5M-position mixed dataset: 4M Stockfish positions and
1M positions from XMTCore self-play (15,474 games), blended with `score_mix=0.75`.

- `generate_selfplay.py` generates the XMTCore self-play positions.
- `train_nnue.py` trains the SCReLU NNUE. `--data` accepts several datasets, and `--resume` continues from an
  existing checkpoint, which is how the self-play fine-tune is run.
- `export_nnue.py` quantizes the checkpoint (`clip=127`, `output_scale=16`) to `weights/xmtcore_nnue.bin`.

After every export, verify the NNUE:

```
XMTCore --nnue-test weights/nnue_reference.txt weights/xmtcore_nnue.bin
```

---

## Repository Layout

```
src/            C++17 engine sources (src/fathom: Fathom tablebase prober, C)
training/       brain.py, train_pgn.py, distill_engine.py, export_model.py, requirements.txt,
                generate_selfplay.py, train_nnue.py, export_nnue.py
weights/        xmtcore_nnue.bin, xmtcore.nn, nnue_reference.txt, nn_reference.txt
tools/          match.py (calibration matches against Stockfish)
Makefile        Linux / MinGW build
build.bat       Windows MSVC build
build_mingw.bat Windows MinGW-w64 build
```

---

## Running on Lichess (lichess-bot)

In `config.yml` of [lichess-bot](https://github.com/lichess-bot-devs/lichess-bot):

```yaml
engine:
  dir: "C:/engines/XMTCore"
  name: "XMTCore.exe"
  protocol: "uci"
  ponder: false
  uci_options:
    Threads: 4
    Hash: 512
    Move Overhead: 150
```

Keep the `weights` directory beside the executable, or set `NNUEPath` and `NNPath` in `uci_options`.
Configure the opening book / explorer in lichess-bot; the engine itself has no opening book.

---

## Originality & Development

XMTCore is an original engine written by **Xamito** (Brazil). The engine architecture, the search design, the
hybrid evaluation strategy, the network design, and the training methodology are the author's own design
decisions. AI assistance was used for code refactoring and validation. All design, training, and testing
decisions remain the author's.

---

## Acknowledgements

- **[Fathom](https://github.com/jdart1/Fathom)**: Syzygy tablebase probing.
- **PeSTO**: piece-square tables and phase weights by Ronald Friederich (Rofchade).
- **[Chessprogramming Wiki](https://www.chessprogramming.org/)**: the reference for search and evaluation techniques.
- **[PyTorch](https://pytorch.org/)**: network training.
- **[python-chess](https://github.com/niklasf/python-chess)**: used in training and testing.
- **[Lichess](https://lichess.org/)** and **[lichess-bot](https://github.com/lichess-bot-devs/lichess-bot)**: public testing and deployment.

---

## License

XMTCore is free software, released under the **GNU General Public License v3.0**. See [`LICENSE`](LICENSE).
## NNUE Evaluation (v2.0.0+)
- **Architecture:** `(12,288 -> 512) x 2 -> 8 Output Buckets` (`16 King Buckets`, `SCReLU` activation) with AVX2 SIMD and Lazy Accumulator updates.
- **Quantization:** `clip=127`, `output_scale=16`, matching the trained `nnue_king16_512.pt` checkpoint.
- **Usage:** Keep `xmtcore_nnue.bin` in `weights/` beside the executable or place it beside the executable root. The default loader checks both locations; `NNUEPath` overrides them.
- **Policy network:** `xmtcore.nn` is a separate file for policy-based move ordering and root tiebreaks. It is loaded from the executable directory or `weights/`, and can be overridden with `NNPath`.
- **Fallback:** If NNUE is missing or invalid, classical PeSTO evaluation is used. Missing `xmtcore.nn` only disables policy-based ordering and tiebreaks.
