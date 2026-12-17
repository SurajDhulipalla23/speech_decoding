"""Per-session input adapter: channel gain and offset, then a linear map to shared space."""

from __future__ import annotations

import zlib

import torch
from torch import nn


class Adapter(nn.Module):
    def __init__(self, n_channels: int, dim: int, participant: str):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(n_channels))
        self.bias = nn.Parameter(torch.zeros(n_channels))
        self.weight = nn.Parameter(_initial_map(n_channels, dim, participant))
        self.offset = nn.Parameter(torch.zeros(dim))

    @property
    def n_channels(self) -> int:
        return len(self.gain)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x[..., : self.n_channels] * self.gain + self.bias
        return nn.functional.softsign(x @ self.weight + self.offset)


def _initial_map(n_channels: int, dim: int, participant: str) -> torch.Tensor:
    """Identity when shapes allow; otherwise a fixed orthogonal map per participant.

    All sessions of one person must start from the same map, or the encoder would see
    unrelated inputs from day to day.
    """
    if n_channels == dim:
        return torch.eye(dim)
    g = torch.Generator().manual_seed(zlib.crc32(participant.encode()))
    q = torch.linalg.qr(torch.randn(max(n_channels, dim), min(n_channels, dim), generator=g))[0]
    return (q if n_channels >= dim else q.T).contiguous()
