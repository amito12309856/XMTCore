#!/usr/bin/env python3
"""Train XMTCore's quantization-aware dual-perspective NNUE on XND1 data."""

from __future__ import annotations

import argparse
import random
import struct
from pathlib import Path

import numpy as np
import torch

from nnue_model import FEATURES, TinyNNUE

HEADER = struct.Struct("<4sIQ")
RECORD_DTYPE = np.dtype([
    ("features", "<u2", (64,)), ("score", "<i2"), ("wdl", "u1"),
    ("fen_len", "<u2"), ("fen", "S128"),
], align=False)


def shuffled_batches(count: int, batch_size: int, rng: np.random.Generator, block_size: int = 1_000_000):
    blocks = np.arange((count + block_size - 1) // block_size)
    rng.shuffle(blocks)
    for block in blocks:
        start = int(block) * block_size
        indexes = np.arange(start, min(count, start + block_size), dtype=np.int64)
        rng.shuffle(indexes)
        for pos in range(0, len(indexes), batch_size):
            yield indexes[pos : pos + batch_size]


def features_from_fen(fen_value: bytes) -> np.ndarray:
    fen = fen_value.rstrip(b"\0").decode("ascii")
    fields = fen.split()
    if len(fields) < 2:
        raise ValueError(f"invalid FEN in XND1 record: {fen!r}")
    placement, turn = fields[0], fields[1]
    piece_types = {"p": 0, "n": 1, "b": 2, "r": 3, "q": 4, "k": 5}
    pieces: list[tuple[int, int, int]] = []
    kings = [-1, -1]
    rank, file = 7, 0
    for char in placement:
        if char == "/":
            rank -= 1
            file = 0
        elif char.isdigit():
            file += int(char)
        else:
            color = 0 if char.isupper() else 1
            piece_type = piece_types.get(char.lower())
            if piece_type is None or not (0 <= rank < 8 and 0 <= file < 8):
                raise ValueError(f"invalid piece placement in XND1 FEN: {fen!r}")
            square = rank * 8 + file
            pieces.append((piece_type, color, square))
            if piece_type == 5:
                kings[color] = square
            file += 1
    if len(pieces) > 32 or min(kings) < 0:
        raise ValueError(f"XND1 FEN needs two kings and at most 32 pieces: {fen!r}")

    perspectives = (0 if turn == "w" else 1, 1 if turn == "w" else 0)
    result = np.full((2, 32), FEATURES, dtype=np.uint16)
    for p, pov in enumerate(perspectives):
        king_sq = kings[pov]
        rel_king_sq = king_sq ^ 56 if pov == 1 else king_sq
        king_bucket = (rel_king_sq >> 4) * 4 + ((rel_king_sq & 7) >> 1)
        for i, (piece_type, color, square) in enumerate(pieces):
            rel_piece = piece_type + (0 if color == pov else 6)
            rel_square = square ^ 56 if pov == 1 else square
            result[p, i] = king_bucket * 768 + rel_piece * 64 + rel_square
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", help="XND1 .bin created by prepare_nnue_data.py")
    parser.add_argument("--output", default="weights/xmtcore_nnue.pt")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--score-mix", type=float, default=0.7, help="teacher blend: sigmoid(score) vs game result")
    parser.add_argument("--cp-loss", type=float, default=0.7, help="weight of normalized score regression")
    parser.add_argument("--k", type=float, default=400.0, help="centipawn scale for sigmoid WDL loss")
    parser.add_argument("--seed", type=int, default=1704)
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--resume", default="")
    args = parser.parse_args()

    data_path = Path(args.data)
    with data_path.open("rb") as f:
        raw = f.read(HEADER.size)
    magic, version, count = HEADER.unpack(raw)
    if magic != b"XND1" or version != 1 or count == 0:
        parser.error("input is not a non-empty XND1 v1 dataset")
    expected_size = HEADER.size + count * RECORD_DTYPE.itemsize
    if data_path.stat().st_size != expected_size:
        parser.error(f"dataset length mismatch: expected {expected_size} bytes")

    random.seed(args.seed)
    np_rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but torch.cuda.is_available() is false")
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        print(f"training on {torch.cuda.get_device_name(0)}")
    else:
        print("CUDA unavailable or disabled; training on CPU")

    records = np.memmap(data_path, mode="r", dtype=RECORD_DTYPE, offset=HEADER.size, shape=(count,))
    model = TinyNNUE().to(device)
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["state_dict"])
        print(f"resumed weights from {args.resume}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        samples = 0
        for indexes in shuffled_batches(count, args.batch_size, np_rng):
            batch = records[indexes]
            batch_features = batch["features"].reshape(-1, 2, 32).copy()
            old_rows = np.any(batch_features < 768, axis=(1, 2))
            for row in np.flatnonzero(old_rows):
                batch_features[row] = features_from_fen(batch["fen"][row])
            x = torch.from_numpy(batch_features.astype(np.int64, copy=False)).to(device)
            cp = torch.from_numpy(batch["score"].astype(np.float32, copy=False)).to(device)
            wdl_class = torch.from_numpy(batch["wdl"].astype(np.float32, copy=False)).to(device)
            cp = torch.clamp(cp, -1500.0, 1500.0)
            wdl = wdl_class * 0.5

            pred = model(x)
            score_teacher = torch.sigmoid(cp / args.k)
            mixed_teacher = args.score_mix * score_teacher + (1.0 - args.score_mix) * wdl
            wdl_loss = torch.mean((torch.sigmoid(pred / args.k) - mixed_teacher) ** 2)
            cp_loss = torch.mean(((pred - cp) / args.k) ** 2)
            loss = args.cp_loss * cp_loss + (1.0 - args.cp_loss) * wdl_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            with torch.no_grad():
                model.feature_weight.weight[FEATURES].zero_()
            total_loss += float(loss.detach()) * len(indexes)
            samples += len(indexes)

        scheduler.step()
        print(f"epoch {epoch}/{args.epochs}: loss={total_loss / max(samples, 1):.7f}, lr={scheduler.get_last_lr()[0]:.3g}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "format": "xmtcore-nnue-fp-v3",
        "state_dict": model.cpu().state_dict(),
        "config": {"features": FEATURES, "hidden": 512, "buckets": 8, "l1_scale": 64, "clip": 127, "output_scale": 16},
        "training": vars(args),
    }, output)
    print(f"saved checkpoint to {output}")


if __name__ == "__main__":
    main()
