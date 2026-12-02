from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

FEATURES = 16 * 768
HIDDEN = 512
BUCKETS = 8
L1_SCALE = 64
CLIP = 127
OUTPUT_SCALE = 16
PADDING = FEATURES


def ste_round(x: torch.Tensor, scale: float = 1.0, low: int = -32768, high: int = 32767) -> torch.Tensor:
    q = torch.clamp(torch.round(x * scale), low, high) / scale
    return x + (q - x).detach()


class TinyNNUE(nn.Module):
    """King-bucketed feature transformer, two POV accumulators and eight SCReLU heads."""

    def __init__(self) -> None:
        super().__init__()
        self.feature_weight = nn.Embedding(FEATURES + 1, HIDDEN, padding_idx=PADDING)
        self.feature_bias = nn.Parameter(torch.zeros(HIDDEN))
        self.output_weight = nn.Parameter(torch.empty(BUCKETS, 2 * HIDDEN))
        self.output_bias = nn.Parameter(torch.zeros(BUCKETS))
        nn.init.normal_(self.feature_weight.weight[:FEATURES], mean=0.0, std=0.04)
        nn.init.zeros_(self.feature_weight.weight[PADDING])
        nn.init.normal_(self.output_weight, mean=0.0, std=1.0)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        qw = ste_round(self.feature_weight.weight, L1_SCALE)
        qb = ste_round(self.feature_bias, L1_SCALE)
        sums = F.embedding(features, qw, padding_idx=PADDING).sum(dim=2) + qb
        prequant = sums * L1_SCALE
        accum = prequant + (torch.round(prequant) - prequant).detach()
        clipped = torch.clamp(accum, 0, CLIP)
        square = torch.floor(clipped * clipped / 128.0)
        float_square = clipped * clipped / 128.0
        activations = float_square + (square - float_square).detach()

        qout = ste_round(self.output_weight, 1.0, -127, 127)
        output_bias = ste_round(self.output_bias)
        piece_count = features[:, 0, :].lt(FEATURES).sum(dim=1)
        buckets = torch.clamp((piece_count - 2) // 4, 0, BUCKETS - 1)
        output = (activations.reshape(features.shape[0], 2 * HIDDEN) * qout[buckets]).sum(dim=1)
        return (output + output_bias[buckets]) / OUTPUT_SCALE
