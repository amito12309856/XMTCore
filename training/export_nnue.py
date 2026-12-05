#!/usr/bin/env python3
"""Export a trained TinyNNUE checkpoint and exact C++ reference positions."""

from __future__ import annotations

import argparse
import random
import struct
from pathlib import Path

import numpy as np
import torch

try:
    import chess
except ImportError:
    chess = None

from nnue_model import BUCKETS, CLIP, FEATURES, HIDDEN, L1_SCALE, OUTPUT_SCALE, TinyNNUE

HEADER = struct.Struct("<4s8I")


def _get_state(checkpoint: Path) -> dict:
    try:
        obj = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except TypeError:
        obj = torch.load(checkpoint, map_location="cpu")
    if not isinstance(obj, dict) or obj.get("format") != "xmtcore-nnue-fp-v3":
        raise ValueError("unsupported checkpoint format")
    expected_config = {
        "features": FEATURES, "hidden": HIDDEN, "buckets": BUCKETS,
        "l1_scale": L1_SCALE, "clip": CLIP, "output_scale": OUTPUT_SCALE,
    }
    config = obj.get("config")
    if not isinstance(config, dict) or any(config.get(key) != value for key, value in expected_config.items()):
        raise ValueError(f"checkpoint architecture/config mismatch; expected {expected_config}")
    state = obj.get("state_dict")
    expected_shapes = {
        "feature_weight.weight": (FEATURES + 1, HIDDEN),
        "feature_bias": (HIDDEN,),
        "output_weight": (BUCKETS, 2 * HIDDEN),
        "output_bias": (BUCKETS,),
    }
    if not isinstance(state, dict) or any(
        name not in state or not hasattr(state[name], "shape") or tuple(state[name].shape) != shape
        for name, shape in expected_shapes.items()
    ):
        raise ValueError("checkpoint tensors do not match 12288 -> 512 x 2 -> 8")
    return state


def quantized_tensors(state: dict):
    feature = state["feature_weight.weight"].cpu().numpy()[:FEATURES]
    bias = state["feature_bias"].cpu().numpy()
    l1w = np.clip(np.rint(feature * L1_SCALE), -32768, 32767).astype(np.int16)
    l1b = np.clip(np.rint(bias * L1_SCALE), -32768, 32767).astype(np.int16)
    # Keep every legal (at most 32 piece) accumulator within signed int16 range.
    largest32 = np.partition(np.abs(l1w.astype(np.int32)), -32, axis=0)[-32:].sum(axis=0)
    bounds = np.abs(l1b.astype(np.int32)) + largest32
    for h in np.flatnonzero(bounds > 32767):
        bound = int(bounds[h])
        scale = 32760.0 / bound
        l1w[:, h] = np.rint(l1w[:, h].astype(np.float64) * scale).astype(np.int16)
        l1b[h] = np.int16(round(int(l1b[h]) * scale))
        while abs(int(l1b[h])) + int(np.partition(np.abs(l1w[:, h].astype(np.int32)), -32)[-32:].sum()) > 32767:
            if l1b[h] != 0:
                l1b[h] = np.int16(int(l1b[h]) - (1 if l1b[h] > 0 else -1))
            else:
                row = int(np.argmax(np.abs(l1w[:, h].astype(np.int32))))
                l1w[row, h] = np.int16(int(l1w[row, h]) - (1 if l1w[row, h] > 0 else -1))

    l2 = np.clip(np.rint(state["output_weight"].cpu().numpy()), -127, 127).astype(np.int8)
    out_bias = np.clip(np.rint(state["output_bias"].cpu().numpy()), -2_000_000_000, 2_000_000_000).astype(np.int32)
    return l1w, l1b, l2, out_bias


def position_features(board: chess.Board) -> list[list[int]]:
    result = []
    for pov in (board.turn, not board.turn):
        features = []
        king_sq = board.king(pov)
        rel_king_sq = king_sq if pov == chess.WHITE else chess.square_mirror(king_sq)
        king_bucket = (rel_king_sq >> 4) * 4 + ((rel_king_sq & 7) >> 1)
        for square, piece in board.piece_map().items():
            rel_piece = piece.piece_type - 1 + (0 if piece.color == pov else 6)
            rel_square = square if pov == chess.WHITE else chess.square_mirror(square)
            features.append(king_bucket * 768 + rel_piece * 64 + rel_square)
        if len(features) > 32:
            raise ValueError("position has more than 32 pieces")
        result.append(features)
    return result


def trunc_div(a: int, b: int) -> int:
    return a // b if a >= 0 else -((-a) // b)


def integer_eval(board: chess.Board, tensors) -> int:
    l1w, l1b, l2, out_bias = tensors
    accs = []
    for features in position_features(board):
        acc = l1b.astype(np.int32).copy()
        for feature in features:
            acc += l1w[feature].astype(np.int32)
        clipped = np.clip(acc, 0, CLIP).astype(np.int32)
        accs.append((clipped * clipped) >> 7)
    joined = np.concatenate(accs)
    piece_count = len(position_features(board)[0])
    bucket = min(max((piece_count - 2) // 4, 0), BUCKETS - 1)
    total = int(np.dot(joined.astype(np.int64), l2[bucket].astype(np.int64))) + int(out_bias[bucket])
    score = trunc_div(total, OUTPUT_SCALE)
    hm = min(int(board.halfmove_clock), 100)
    return trunc_div(score * (200 - hm), 200)


def integer_eval_fen(fen: str, tensors) -> int:
    """Small dependency-free evaluator used only for exporter smoke references."""
    placement, turn, _castling, _ep, halfmove, _fullmove = fen.split()
    piece_ids = {"p": 0, "n": 1, "b": 2, "r": 3, "q": 4, "k": 5}
    pieces = []
    rank = 7
    file = 0
    for char in placement:
        if char == "/":
            rank -= 1
            file = 0
        elif char.isdigit():
            file += int(char)
        else:
            color = 0 if char.isupper() else 1
            square = rank * 8 + file
            pieces.append((piece_ids[char.lower()], color, square))
            file += 1
    l1w, l1b, l2, out_bias = tensors
    kings = {color: square for pt, color, square in pieces if pt == 5}
    perspectives = (0 if turn == "w" else 1, 1 if turn == "w" else 0)
    activations = []
    for pov in perspectives:
        rel_king_sq = kings[pov] ^ 56 if pov == 1 else kings[pov]
        king_bucket = (rel_king_sq >> 4) * 4 + ((rel_king_sq & 7) >> 1)
        acc = l1b.astype(np.int32).copy()
        for pt, color, square in pieces:
            rel_piece = pt + (0 if color == pov else 6)
            rel_square = square if pov == 0 else square ^ 56
            feature = king_bucket * 768 + rel_piece * 64 + rel_square
            acc += l1w[feature].astype(np.int32)
        clipped = np.clip(acc, 0, CLIP).astype(np.int32)
        activations.append((clipped * clipped) >> 7)
    bucket = min(max((len(pieces) - 2) // 4, 0), BUCKETS - 1)
    total = int(np.dot(np.concatenate(activations).astype(np.int64), l2[bucket].astype(np.int64))) + int(out_bias[bucket])
    score = trunc_div(total, OUTPUT_SCALE)
    hm = min(int(halfmove), 100)
    return trunc_div(score * (200 - hm), 200)


def reference_positions() -> list[str]:
    if chess is None:
        # Deterministic valid king placements span king buckets; material counts
        # also cover the eight output buckets when python-chess is unavailable.
        fens = []
        piece_cycle = "PNBRQpnbrq"
        for i in range(48):
            bucket = i % 16
            variant = i // 16
            row_in_pair = variant & 1
            file_in_pair = (variant >> 1) & 1
            wk = ((bucket // 4) * 2 + row_in_pair) * 8 + (bucket % 4) * 2 + file_in_pair
            bk = (wk + 32) % 64
            squares = {wk: "K", bk: "k"}
            target_pieces = 2 + (i % 8) * 4
            for j in range(target_pieces - 2):
                sq = (i * 11 + j * 17 + 5) % 64
                while sq in squares:
                    sq = (sq + 1) % 64
                squares[sq] = piece_cycle[(i + j) % len(piece_cycle)]
            ranks = []
            for rank in range(7, -1, -1):
                row = ""
                empty = 0
                for file in range(8):
                    char = squares.get(rank * 8 + file)
                    if char is None:
                        empty += 1
                    else:
                        if empty:
                            row += str(empty)
                            empty = 0
                        row += char
                if empty:
                    row += str(empty)
                ranks.append(row)
            fens.append(f"{'/'.join(ranks)} {'w' if i & 1 == 0 else 'b'} - - {i} 1")
        return fens
    rng = random.Random(1704)
    fens: list[str] = []
    seen: set[str] = set()
    for game_id in range(16):
        board = chess.Board()
        for _ in range(160):
            fen = board.fen(en_passant="fen")
            if fen not in seen:
                seen.add(fen)
                fens.append(fen)
            if board.is_game_over() or len(fens) >= 48:
                break
            board.push(rng.choice(list(board.legal_moves)))
        if len(fens) >= 48:
            break
    if len(fens) < 40:
        raise RuntimeError("failed to generate 40 deterministic legal test positions")
    return fens[:48]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help=".pt checkpoint from train_nnue.py")
    parser.add_argument("--weights", default="weights/xmtcore_nnue.bin")
    parser.add_argument("--reference", default="weights/nnue_reference.txt")
    args = parser.parse_args()
    model = TinyNNUE()
    try:
        model.load_state_dict(_get_state(Path(args.checkpoint)), strict=True)
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    tensors = quantized_tensors(model.state_dict())
    l1w, l1b, l2, out_bias = tensors

    weights_path = Path(args.weights)
    reference_path = Path(args.reference)
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    reference_path.parent.mkdir(parents=True, exist_ok=True)
    with weights_path.open("wb") as out:
        out.write(HEADER.pack(b"XNNU", 3, FEATURES, HIDDEN, 2, BUCKETS, L1_SCALE, CLIP, OUTPUT_SCALE))
        out.write(l1w.astype("<i2", copy=False).tobytes(order="C"))
        out.write(l1b.astype("<i2", copy=False).tobytes())
        out.write(l2.astype("i1", copy=False).tobytes())
        out.write(out_bias.astype("<i4", copy=False).tobytes())

    with reference_path.open("w", encoding="utf-8", newline="\n") as out:
        for fen in reference_positions():
            if chess is None:
                score = integer_eval_fen(fen, tensors)
            else:
                score = integer_eval(chess.Board(fen), tensors)
            out.write(f"{fen}|{score}\n")
    print(f"exported {weights_path} and {reference_path}; reference count=48")


if __name__ == "__main__":
    main()
