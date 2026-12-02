"""Extract quiet, annotated positions from high-rated CCRL/Lichess PGNs into a compact XND1 file."""

from __future__ import annotations

import argparse
import glob
import io
import re
import struct
import time
from pathlib import Path

import chess
import chess.pgn

MAGIC = b"XND1"
VERSION = 1
HEADER = struct.Struct("<4sIQ")
RECORD = struct.Struct("<64HhBH128s")
EVAL_RE = re.compile(r"(?:\[%eval\s+|^\s*)([+-]?\d+(?:\.\d+)?)(?:/|\s|\])")


def feature_ids(board: chess.Board) -> list[int]:
    result: list[int] = []
    for pov in (board.turn, not board.turn):
        values: list[int] = []
        for square, piece in board.piece_map().items():
            relative_piece = piece.piece_type - 1
            if piece.color != pov:
                relative_piece += 6
            relative_square = square if pov == chess.WHITE else chess.square_mirror(square)
            values.append(relative_piece * 64 + relative_square)
        result.extend(values + [768] * (32 - len(values)))
    return result


def parse_cp(comment: str) -> int | None:
    if not comment or "book" in comment.lower() or "#" in comment:
        return None
    match = EVAL_RE.search(comment)
    if not match:
        return None
    score = round(float(match.group(1)) * 100)
    return max(-32000, min(32000, score))


def result_for_turn(result: str, turn: bool) -> int | None:
    if result == "1/2-1/2":
        return 1
    if result == "1-0":
        return 2 if turn == chess.WHITE else 0
    if result == "0-1":
        return 0 if turn == chess.WHITE else 2
    return None


def iter_filtered_games(path: Path, min_elo: int):
    buf: list[str] = []
    w_elo = b_elo = 0
    bad = False
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("[Event "):
                if buf and not bad and w_elo >= min_elo and b_elo >= min_elo:
                    yield "".join(buf)
                buf = [line]
                w_elo = b_elo = 0
                bad = False
                continue
            buf.append(line)
            if line.startswith("[WhiteElo "):
                try:
                    w_elo = int(line.split('"')[1])
                except Exception:
                    bad = True
            elif line.startswith("[BlackElo "):
                try:
                    b_elo = int(line.split('"')[1])
                except Exception:
                    bad = True
            elif line.startswith("[Termination ") and "time forfeit" in line.lower():
                bad = True
        if buf and not bad and w_elo >= min_elo and b_elo >= min_elo:
            yield "".join(buf)


def expand_inputs(inputs: list[str]) -> list[Path]:
    paths: list[Path] = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            paths.extend(sorted(p.rglob("*.pgn")))
        else:
            matches = [Path(v) for v in glob.glob(item, recursive=True)]
            paths.extend(v for v in matches if v.is_file() and v.suffix.lower() == ".pgn")
    return sorted(set(paths))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--output", default="training/nnue_data.bin")
    parser.add_argument("--min-elo", type=int, default=2800)
    parser.add_argument("--skip-plies", type=int, default=10)
    parser.add_argument("--max-positions", type=int, default=5000000)
    args = parser.parse_args()

    paths = expand_inputs(args.inputs)
    if not paths:
        parser.error("no .pgn files found")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    games_used = 0
    t0 = time.time()
    with output.open("wb") as out:
        out.write(HEADER.pack(MAGIC, VERSION, 0))
        for path in paths:
            for raw_game in iter_filtered_games(path, args.min_elo):
                game = chess.pgn.read_game(io.StringIO(raw_game))
                if not game or game.errors:
                    continue
                res_str = game.headers.get("Result", "*")
                if result_for_turn(res_str, chess.WHITE) is None:
                    continue
                board = game.board()
                seen: set[str] = set()
                games_used += 1
                for ply, node in enumerate(game.mainline()):
                    move = node.move
                    if board.is_check() or board.is_capture(move) or move.promotion:
                        board.push(move)
                        continue
                    board.push(move)
                    if ply + 1 < args.skip_plies or board.is_check():
                        continue
                    cp_white = parse_cp(node.comment)
                    if cp_white is None:
                        continue
                    wdl = result_for_turn(res_str, board.turn)
                    if wdl is None:
                        continue
                    fen = board.fen(en_passant="fen")
                    if fen in seen:
                        continue
                    seen.add(fen)
                    cp = cp_white if board.turn == chess.WHITE else -cp_white
                    fen_bytes = fen.encode("ascii")
                    if len(fen_bytes) > 128:
                        continue
                    out.write(RECORD.pack(*feature_ids(board), cp, wdl, len(fen_bytes), fen_bytes.ljust(128, b"\0")))
                    count += 1
                    if count % 50000 == 0:
                        out.flush()
                        dt = time.time() - t0
                        print(f"[{dt:5.1f}s] {count:,} posicoes extraidas ({games_used:,} partidas >= {args.min_elo} Elo)", flush=True)
                    if args.max_positions and count >= args.max_positions:
                        break
                if args.max_positions and count >= args.max_positions:
                    break
            if args.max_positions and count >= args.max_positions:
                break
        out.seek(0)
        out.write(HEADER.pack(MAGIC, VERSION, count))
    print(f"Concluido: {count:,} posicoes de {games_used:,} partidas salvas em {output}")


if __name__ == "__main__":
    main()
