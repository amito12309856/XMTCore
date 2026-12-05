#!/usr/bin/env python3
"""Generate XND1 NNUE training records from parallel XMTCore self-play games."""

from __future__ import annotations

import argparse
import concurrent.futures
import multiprocessing.util
import os
import queue
import random
import re
import struct
import subprocess
import threading
import time
from pathlib import Path

import chess


ROOT = Path(__file__).resolve().parents[1]
FEATURES = 16 * 768
DATA_HEADER = struct.Struct("<4sIQ")
RECORD = struct.Struct("<64HhBH128s")
NNUE_HEADER = struct.Struct("<4s8I")
EXPECTED_NNUE = (b"XNNU", 3, FEATURES, 512, 2, 8, 64, 127, 16)
SCORE_CP_RE = re.compile(r"(?:^|\s)score cp (-?\d+)(?:\s|$)")
SCORE_MATE_RE = re.compile(r"(?:^|\s)score mate (-?\d+)(?:\s|$)")


class UCIError(RuntimeError):
    pass


class DatasetWriter:
    """Append fixed-size XND1 records and keep the header count recoverable."""

    def __init__(self, path: Path, append: bool, overwrite: bool) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        exists = path.exists()
        if exists and not append and not overwrite:
            raise ValueError(f"{path} already exists; pass --append or --overwrite")

        if exists and append:
            self.file = path.open("r+b")
            raw = self.file.read(DATA_HEADER.size)
            if len(raw) != DATA_HEADER.size:
                raise ValueError(f"{path} has a truncated XND1 header")
            magic, version, header_count = DATA_HEADER.unpack(raw)
            if magic != b"XND1" or version != 1:
                raise ValueError(f"{path} is not an XND1 v1 dataset")
            size = path.stat().st_size
            payload_size = size - DATA_HEADER.size
            if payload_size < 0:
                raise ValueError(f"{path} is shorter than its XND1 header")
            complete, remainder = divmod(payload_size, RECORD.size)
            if header_count > complete:
                raise ValueError(f"{path} header says {header_count:,} records, but only {complete:,} are present")
            if remainder:
                self.file.truncate(DATA_HEADER.size + complete * RECORD.size)
                print(f"recovered {remainder} trailing partial bytes from {path}")
            self.count = complete
            self._write_header()
            self.file.seek(0, os.SEEK_END)
        else:
            self.file = path.open("w+b")
            self.count = 0
            self._write_header()

    def _write_header(self) -> None:
        end = self.file.tell()
        self.file.seek(0)
        self.file.write(DATA_HEADER.pack(b"XND1", 1, self.count))
        self.file.seek(end)

    def append(self, records: list[bytes]) -> None:
        if not records:
            return
        payload = b"".join(records)
        if len(payload) != len(records) * RECORD.size:
            raise ValueError("self-play worker returned a malformed record")
        self.file.write(payload)
        self.count += len(records)
        self._write_header()
        self.file.flush()

    def close(self) -> None:
        if not self.file.closed:
            self._write_header()
            self.file.flush()
            self.file.close()

    def __enter__(self) -> "DatasetWriter":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


class UCIEngine:
    """Synchronous UCI client with a reader thread and per-command timeout."""

    def __init__(self, exe: Path, weights: Path, hash_mb: int, timeout: float) -> None:
        self.exe = exe
        self.weights = weights
        self.timeout = timeout
        self.lines: queue.Queue[str | None] = queue.Queue()
        self.process = subprocess.Popen(
            [str(exe)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
            bufsize=1,
        )
        self.reader = threading.Thread(target=self._read_stdout, daemon=True)
        self.reader.start()
        self.options: set[str] = set()
        self.nnue_loaded = False
        self.identity = ""
        self._handshake(hash_mb)

    def _read_stdout(self) -> None:
        assert self.process.stdout is not None
        try:
            for line in self.process.stdout:
                self.lines.put(line.rstrip("\r\n"))
        finally:
            self.lines.put(None)

    def _send(self, command: str) -> None:
        if self.process.poll() is not None or self.process.stdin is None:
            raise UCIError(f"engine exited with code {self.process.poll()}")
        self.process.stdin.write(command + "\n")
        self.process.stdin.flush()

    def _readline(self) -> str:
        try:
            line = self.lines.get(timeout=self.timeout)
        except queue.Empty as exc:
            raise UCIError(f"timed out after {self.timeout:g}s waiting for {self.exe.name}") from exc
        if line is None:
            raise UCIError(f"{self.exe.name} closed its UCI output")
        return line

    def _handshake(self, hash_mb: int) -> None:
        self._send("uci")
        startup: list[str] = []
        while True:
            line = self._readline()
            startup.append(line)
            if line.startswith("id name "):
                self.identity = line[8:]
            option = re.match(r"option name (.+?) type ", line)
            if option:
                self.options.add(option.group(1))
            if line == "uciok":
                break

        if not self.identity.startswith("XMTCore 2.0.1"):
            raise UCIError(f"expected XMTCore 2.0.1, got {self.identity or 'no engine identity'}")
        required = {"Threads", "Hash", "UseNN", "UseNNUE", "NNUEPath"}
        missing = required - self.options
        if missing:
            raise UCIError(f"engine is missing required UCI options: {', '.join(sorted(missing))}")

        self._send("setoption name Threads value 1")
        self._send(f"setoption name Hash value {hash_mb}")
        self._send("setoption name UseNNUE value true")
        self._send(f"setoption name NNUEPath value {self.weights}")
        # PolicyValueNet move ordering is independent of NNUE evaluation.
        # Turning it off avoids its early-ply overhead while NNUE remains enabled.
        self._send("setoption name UseNN value false")
        self._send("isready")
        while True:
            line = self._readline()
            startup.append(line)
            if "info string NNUE loaded:" in line:
                self.nnue_loaded = True
            if line == "readyok":
                break
        if not self.nnue_loaded:
            raise UCIError(f"NNUE weights did not load in {self.exe}")

    def new_game(self) -> None:
        self._send("ucinewgame")
        self._send("isready")
        while self._readline() != "readyok":
            pass

    def search(self, board: chess.Board, nodes: int) -> tuple[chess.Move, int | None]:
        # These games all begin at the standard start position. Feeding the move
        # list avoids repeated FEN parsing and preserves the full game history.
        moves = " ".join(move.uci() for move in board.move_stack)
        self._send("position startpos" + (f" moves {moves}" if moves else ""))
        self._send(f"go nodes {nodes}")
        score: int | None = None
        bestmove: chess.Move | None = None
        while True:
            line = self._readline()
            cp_match = SCORE_CP_RE.search(line)
            mate_match = SCORE_MATE_RE.search(line)
            if cp_match:
                score = int(cp_match.group(1))
            elif mate_match:
                score = 30000 if int(mate_match.group(1)) > 0 else -30000
            if line.startswith("bestmove "):
                token = line.split()[1]
                if token != "(none)":
                    bestmove = chess.Move.from_uci(token)
                break
        if bestmove is None:
            raise UCIError(f"search returned no best move for position after {len(board.move_stack)} plies")
        if bestmove not in board.legal_moves:
            raise UCIError(f"engine returned illegal move {bestmove} after {len(board.move_stack)} plies")
        return bestmove, score

    def close(self) -> None:
        if self.process.poll() is None:
            try:
                self._send("quit")
                self.process.wait(timeout=5)
            except Exception:
                self.process.kill()
                self.process.wait()


def _feature_ids(board: chess.Board) -> list[int]:
    """Encode current king-bucketed features in the trainer's two-POV order."""
    pieces = list(board.piece_map().items())
    if len(pieces) > 32:
        raise ValueError("position has more than 32 pieces")
    result = [FEATURES] * 64
    for perspective_index, pov in enumerate((board.turn, not board.turn)):
        king_sq = board.king(pov)
        if king_sq is None:
            raise ValueError("position is missing a king")
        rel_king_sq = king_sq if pov == chess.WHITE else chess.square_mirror(king_sq)
        king_bucket = (rel_king_sq >> 4) * 4 + ((rel_king_sq & 7) >> 1)
        offset = perspective_index * 32
        for i, (square, piece) in enumerate(pieces):
            rel_piece = piece.piece_type - 1 + (0 if piece.color == pov else 6)
            rel_square = square if pov == chess.WHITE else chess.square_mirror(square)
            result[offset + i] = king_bucket * 768 + rel_piece * 64 + rel_square
    return result


def _wdl_for_side(result: str, side_to_move: chess.Color) -> int:
    """Return the training encoding: 0=loss, 1=draw, 2=win for side to move."""
    if result == "1/2-1/2":
        return 1
    white_won = result == "1-0"
    side_won = white_won == side_to_move
    return 2 if side_won else 0


def _pack_position(board: chess.Board, score: int, wdl: int) -> bytes:
    fen = board.fen(en_passant="fen").encode("ascii")
    if len(fen) > 128:
        raise ValueError("FEN exceeds XND1's 128-byte field")
    return RECORD.pack(*_feature_ids(board), score, wdl, len(fen), fen.ljust(128, b"\0"))


_WORKER_ENGINE: UCIEngine | None = None
_WORKER_CONFIG: dict | None = None


def _worker_close() -> None:
    global _WORKER_ENGINE
    if _WORKER_ENGINE is not None:
        _WORKER_ENGINE.close()
        _WORKER_ENGINE = None


def _worker_init(config: dict) -> None:
    global _WORKER_ENGINE, _WORKER_CONFIG
    _WORKER_CONFIG = config
    _WORKER_ENGINE = UCIEngine(
        config["engine"], config["weights"], config["hash_mb"], config["timeout"],
    )
    multiprocessing.util.Finalize(None, _worker_close, exitpriority=10)


def _make_opening(engine: UCIEngine, rng: random.Random, config: dict) -> tuple[chess.Board, int, int]:
    for attempt in range(1, config["opening_attempts"] + 1):
        board = chess.Board()
        plies = rng.randint(config["opening_min"], config["opening_max"])
        for _ in range(plies):
            if board.is_game_over(claim_draw=True):
                break
            board.push(rng.choice(list(board.legal_moves)))
        engine.new_game()
        _move, score = engine.search(board, config["opening_nodes"])
        if score is not None and abs(score) <= config["opening_limit"]:
            engine.new_game()
            return board, score, attempt
    raise UCIError(f"no balanced opening found in {config['opening_attempts']} attempts")


def _play_game(game_id: int, seed: int, config: dict) -> tuple[int, int, str, int, list[bytes]]:
    global _WORKER_ENGINE
    if _WORKER_ENGINE is None:
        _worker_init(config)
    assert _WORKER_ENGINE is not None
    rng = random.Random(seed + game_id * 1_000_003)

    for attempt in range(2):
        try:
            engine = _WORKER_ENGINE
            board, opening_score, opening_attempts = _make_opening(engine, rng, config)
            records: list[tuple[chess.Board, int, chess.Color]] = []
            seen: set[str] = set()
            while not board.is_game_over(claim_draw=True) and board.ply() < config["max_plies"]:
                side_to_move = board.turn
                bestmove, score = engine.search(board, config["nodes"])
                if (
                    score is not None
                    and
                    board.ply() >= 10
                    and not board.is_check()
                    and not board.is_capture(bestmove)
                    and bestmove.promotion is None
                    and abs(score) < 2500
                ):
                    fen = board.fen(en_passant="fen")
                    if fen not in seen:
                        records.append((board.copy(stack=False), score, side_to_move))
                        seen.add(fen)
                board.push(bestmove)

            result = board.result(claim_draw=True)
            if result == "*":
                result = "1/2-1/2"  # maximum-ply adjudication
            packed = [_pack_position(pos, score, _wdl_for_side(result, stm)) for pos, score, stm in records]
            return game_id, len(packed), result, opening_score, packed
        except Exception:
            engine = _WORKER_ENGINE
            if engine is not None:
                engine.close()
            _WORKER_ENGINE = None
            if attempt:
                raise
            _worker_init(config)
    raise RuntimeError("unreachable self-play retry state")


def _validate_weights(path: Path) -> None:
    with path.open("rb") as f:
        raw = f.read(NNUE_HEADER.size)
    if len(raw) != NNUE_HEADER.size:
        raise ValueError(f"truncated NNUE header: {path}")
    actual = NNUE_HEADER.unpack(raw)
    if actual != EXPECTED_NNUE:
        raise ValueError(f"expected XNNU v3 / clip 127 / output scale 16, got {actual}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", default=str(ROOT / "XMTCore.exe"), help="XMTCore v2.0.1 UCI executable")
    parser.add_argument("--weights", default=str(ROOT / "weights" / "xmtcore_nnue.bin"))
    parser.add_argument("--output", default=str(ROOT / "training" / "nnue_selfplay.bin"))
    parser.add_argument("--positions", type=int, default=1_000_000, help="new positions to add this run")
    parser.add_argument("--nodes", type=int, default=12000, help="fixed search nodes per move")
    parser.add_argument("--opening-nodes", type=int, default=4000, help="fixed nodes for opening balance checks")
    parser.add_argument("--opening-min-plies", type=int, default=6)
    parser.add_argument("--opening-max-plies", type=int, default=8)
    parser.add_argument("--opening-limit", type=int, default=250, help="reject openings above this absolute cp score")
    parser.add_argument("--opening-attempts", type=int, default=64)
    parser.add_argument("--max-plies", type=int, default=300)
    parser.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    parser.add_argument("--hash-mb", type=int, default=16, help="hash allocation per worker engine")
    parser.add_argument("--timeout", type=float, default=180.0, help="maximum seconds to wait for a UCI response")
    parser.add_argument("--seed", type=int, default=20261203)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--append", action="store_true", help="resume by appending to an existing XND1 file")
    mode.add_argument("--overwrite", action="store_true", help="replace an existing output file")
    args = parser.parse_args()

    if args.positions <= 0 or args.nodes <= 0 or args.opening_nodes <= 0 or args.workers <= 0:
        parser.error("positions, nodes, opening nodes, and workers must be positive")
    if args.opening_min_plies < 0 or args.opening_max_plies < args.opening_min_plies:
        parser.error("opening ply range is invalid")
    engine_path = Path(args.engine).resolve()
    weights_path = Path(args.weights).resolve()
    output_path = Path(args.output).resolve()
    if not engine_path.is_file():
        parser.error(f"engine not found: {engine_path}")
    if not weights_path.is_file():
        parser.error(f"NNUE weights not found: {weights_path}")
    try:
        _validate_weights(weights_path)
    except ValueError as exc:
        parser.error(str(exc))

    # Check the executable and the network before starting worker processes.
    try:
        probe = UCIEngine(engine_path, weights_path, args.hash_mb, args.timeout)
        probe.close()
    except UCIError as exc:
        parser.error(f"engine preflight failed: {exc}")

    config = {
        "engine": engine_path,
        "weights": weights_path,
        "hash_mb": args.hash_mb,
        "timeout": args.timeout,
        "nodes": args.nodes,
        "opening_nodes": args.opening_nodes,
        "opening_min": args.opening_min_plies,
        "opening_max": args.opening_max_plies,
        "opening_limit": args.opening_limit,
        "opening_attempts": args.opening_attempts,
        "max_plies": args.max_plies,
    }

    start_time = time.monotonic()
    written = 0
    games = 0
    failures = 0
    pending_limit = args.workers
    next_game_id = 0
    target = args.positions
    with DatasetWriter(output_path, args.append, args.overwrite) as dataset:
        start_count = dataset.count
        print(
            f"self-play: target +{target:,} positions; nodes={args.nodes:,}; workers={args.workers}; "
            f"NNUE={weights_path}; output={output_path} (starting count {start_count:,})",
            flush=True,
        )
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers, initializer=_worker_init, initargs=(config,),
        ) as pool:
            pending: dict[concurrent.futures.Future, int] = {}
            while len(pending) < pending_limit:
                future = pool.submit(_play_game, next_game_id, args.seed, config)
                pending[future] = next_game_id
                next_game_id += 1

            while written < target and pending:
                done, _ = concurrent.futures.wait(
                    pending, return_when=concurrent.futures.FIRST_COMPLETED,
                )
                for future in done:
                    pending.pop(future)
                    try:
                        game_id, count, result, opening_score, records = future.result()
                    except Exception as exc:
                        failures += 1
                        print(f"game task failed ({failures}): {exc}", flush=True)
                        if failures >= max(10, args.workers * 2):
                            raise RuntimeError("too many failed self-play tasks") from exc
                    else:
                        games += 1
                        failures = 0
                        remaining = target - written
                        records = records[:remaining]
                        dataset.append(records)
                        written += len(records)
                        elapsed = time.monotonic() - start_time
                        rate = written / max(elapsed, 1e-9)
                        print(
                            f"game {game_id}: {result}, opening eval {opening_score:+d} cp, "
                            f"{count:,} candidates, total {written:,}/{target:,} positions "
                            f"({rate:,.0f}/s; {games} games)",
                            flush=True,
                        )
                    if written < target:
                        future = pool.submit(_play_game, next_game_id, args.seed, config)
                        pending[future] = next_game_id
                        next_game_id += 1
                    else:
                        # Cancel queued games; already-running workers finish before
                        # the executor closes, but no additional games are launched.
                        for outstanding in pending:
                            outstanding.cancel()
        elapsed = time.monotonic() - start_time
        print(
            f"done: added {written:,} positions from {games:,} games in {elapsed / 3600:.2f} hours; "
            f"dataset now has {dataset.count:,} records at {output_path}",
            flush=True,
        )


if __name__ == "__main__":
    main()
