"""Causal encoders with an explicit state, so streaming and offline inference agree."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def _rope(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    freq = 10_000 ** (-torch.arange(half, device=x.device, dtype=torch.float32) / half)
    angle = pos[:, None].float() * freq
    cos, sin = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
    a, b = x[..., :half], x[..., half:]
    return torch.cat([a * cos - b * sin, a * sin + b * cos], -1)


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, window: int, dropout: float):
        super().__init__()
        self.heads, self.window, self.p = heads, window, dropout
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.fc1, self.fc2 = nn.Linear(dim, 4 * dim), nn.Linear(4 * dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, start: int, cache):
        b, t, d = x.shape
        q, k, v = (
            self.qkv(self.norm1(x))
            .view(b, t, 3, self.heads, d // self.heads)
            .permute(2, 0, 3, 1, 4)
        )
        pos = torch.arange(start, start + t, device=x.device)
        q, k = _rope(q, pos), _rope(k, pos)
        if cache is not None:
            k, v = torch.cat([cache[0], k], 2), torch.cat([cache[1], v], 2)
        key_pos = torch.arange(start + t - k.shape[2], start + t, device=x.device)
        age = pos[:, None] - key_pos[None]
        mask = (age >= 0) & (age < self.window)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=self.p if self.training else 0.0
        )
        x = x + self.drop(self.proj(y.transpose(1, 2).reshape(b, t, d)))
        x = x + self.drop(self.fc2(self.drop(F.gelu(self.fc1(self.norm2(x))))))
        keep = self.window - 1
        return x, (k[:, :, -keep:], v[:, :, -keep:])


class CausalTransformer(nn.Module):
    """Attends to the last `window` tokens only, which bounds the streaming cache."""

    def __init__(self, in_dim, dim, layers, heads, window, dropout):
        super().__init__()
        self.out_dim = dim
        self.embed = nn.Linear(in_dim, dim)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(Block(dim, heads, window, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, state=None):
        start, caches = state or (0, [None] * len(self.blocks))
        x = self.drop(self.embed(x))
        new = []
        for block, cache in zip(self.blocks, caches):
            x, c = block(x, start, cache)
            new.append(c)
        return self.norm(x), (start + x.shape[1], new)


class GRUEncoder(nn.Module):
    """Same recurrent core as the released Brain-to-Text '25 baseline."""

    def __init__(self, in_dim, dim, layers, dropout):
        super().__init__()
        self.out_dim = dim
        self.gru = nn.GRU(in_dim, dim, layers, batch_first=True, dropout=dropout)
        for name, p in self.gru.named_parameters():
            if "weight_hh" in name:
                nn.init.orthogonal_(p)
            elif "weight_ih" in name:
                nn.init.xavier_uniform_(p)
        self.h0 = nn.Parameter(nn.init.xavier_uniform_(torch.empty(1, 1, dim)))

    def forward(self, x, state=None):
        if state is None:
            state = self.h0.expand(self.gru.num_layers, len(x), -1).contiguous()
        return self.gru(x, state)


def count(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def matched_gru_dim(target: int, in_dim: int, layers: int) -> int:
    """Hidden size whose GRU has the parameter count closest to `target`."""

    def size(h):
        return 3 * (in_dim * h + h * h + 2 * h) + (layers - 1) * 3 * (2 * h * h + 2 * h) + h

    return min(range(8, 2049, 8), key=lambda h: abs(size(h) - target))


def build_encoder(cfg: dict, in_dim: int) -> nn.Module:
    t = cfg["transformer"]
    if cfg["encoder"] == "transformer":
        return CausalTransformer(
            in_dim, t["dim"], t["layers"], t["heads"], t["window"], cfg["dropout"]
        )
    if cfg["encoder"] == "gru":
        g = cfg["gru"]
        dim = g["dim"]
        if dim == "matched":
            ref = CausalTransformer(in_dim, t["dim"], t["layers"], t["heads"], t["window"], 0.0)
            dim = matched_gru_dim(count(ref), in_dim, g["layers"])
        return GRUEncoder(in_dim, dim, g["layers"], cfg["dropout"])
    raise ValueError(f"Unknown encoder {cfg['encoder']}")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base, self.scale = base, alpha / rank
        self.a = nn.Parameter(torch.randn(base.in_features, rank) / rank**0.5)
        self.b = nn.Parameter(torch.zeros(rank, base.out_features))

    def forward(self, x):
        return self.base(x) + self.scale * (x @ self.a @ self.b)


def add_lora(encoder: nn.Module, rank: int, alpha: float) -> list[nn.Parameter]:
    """Wrap the transformer's linear layers in place and return the new parameters."""
    if not isinstance(encoder, CausalTransformer):
        raise ValueError("The low-rank update is defined for the transformer encoder only")
    params = []
    for block in encoder.blocks:
        for name in ("qkv", "proj", "fc1", "fc2"):
            wrapped = LoRALinear(getattr(block, name), rank, alpha)
            setattr(block, name, wrapped)
            params += [wrapped.a, wrapped.b]
    return params
