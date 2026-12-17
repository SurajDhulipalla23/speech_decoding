"""Adapter bank + shared causal encoder + CTC head, and a chunked streaming wrapper."""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..data.batching import Batch
from ..data.phonemes import BLANK, N_CLASSES
from ..data.store import Store
from .adapter import Adapter
from .encoder import add_lora, build_encoder


def _key(session: str) -> str:
    return session.replace(".", "-")  # ModuleDict keys may not contain dots


class Decoder(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        self.patch, self.stride = cfg["patch"], cfg["stride"]
        if self.patch < self.stride:
            raise ValueError("patch must be at least stride")
        self.dim = cfg["shared_dim"]
        self.adapters = nn.ModuleDict()
        self.input_drop = nn.Dropout(cfg["input_dropout"])
        self.encoder = build_encoder(cfg, self.dim * self.patch)
        self.head = nn.Linear(self.encoder.out_dim, N_CLASSES)

    # --- adapters -----------------------------------------------------------------------
    def add_session(self, store: Store, session: str) -> None:
        s = store[session]
        if _key(session) not in self.adapters:
            self.adapters[_key(session)] = Adapter(s.n_channels, self.dim, s.participant)

    def adapter(self, session: str) -> Adapter:
        return self.adapters[_key(session)]

    def for_session(self, store: Store, session: str, init_from: str | None) -> Decoder:
        """Copy with one adapter for `session`.

        It starts from `init_from` when given, else from the default map.
        """
        out = Decoder(self.cfg)
        out.encoder.load_state_dict(self.encoder.state_dict())
        out.head.load_state_dict(self.head.state_dict())
        out.add_session(store, session)
        if init_from is not None:
            src = self.adapter(init_from)
            if src.n_channels != store[session].n_channels:
                raise ValueError(f"{init_from} and {session} have different channel counts")
            out.adapters[_key(session)] = copy.deepcopy(src)
        return out.to(next(self.parameters()).device)

    def add_lora(self, rank: int, alpha: float) -> list[nn.Parameter]:
        params = add_lora(self.encoder, rank, alpha)
        self.encoder.to(next(self.head.parameters()).device)
        return params

    # --- forward ------------------------------------------------------------------------
    def to_shared(self, batch: Batch) -> torch.Tensor:
        out = batch.x.new_empty(*batch.x.shape[:2], self.dim)
        for name in dict.fromkeys(batch.sessions):
            rows = [i for i, s in enumerate(batch.sessions) if s == name]
            out[rows] = self.adapter(name)(batch.x[rows])
        return self.input_drop(out)

    def patches(self, z: torch.Tensor) -> torch.Tensor:
        """Causal patches: token k sees bins up to (k + 1) * stride and nothing later."""
        z = F.pad(z, (0, 0, self.patch - self.stride, 0))
        return z.unfold(1, self.patch, self.stride).flatten(2)

    def out_len(self, x_len: torch.Tensor) -> torch.Tensor:
        return x_len // self.stride

    def forward(self, batch: Batch) -> tuple[torch.Tensor, torch.Tensor]:
        h, _ = self.encoder(self.patches(self.to_shared(batch)))
        return self.head(h), self.out_len(batch.x_len)

    def loss(self, batch: Batch) -> torch.Tensor:
        logits, n = self(batch)
        logp = logits.float().log_softmax(-1).transpose(0, 1)
        if logp.device.type == "mps":
            logp = logp.cpu()  # CTC is not reliable on MPS
        return F.ctc_loss(
            logp, batch.y.to(logp.device), n, batch.y_len, blank=BLANK, zero_infinity=True
        )


class Streamer:
    """Feeds raw bins chunk by chunk. Matches the offline forward pass exactly."""

    def __init__(self, model: Decoder, session: str, smooth_std: float = 0.0):
        self.model, self.session = model.eval(), session
        self.device = next(model.parameters()).device
        r = int(np.ceil(3 * smooth_std)) if smooth_std > 0 else 0
        k = np.exp(-0.5 * (np.arange(r + 1) / max(smooth_std, 1e-9)) ** 2)
        self.kernel = torch.tensor(
            (k / k.sum())[::-1].copy(), dtype=torch.float32, device=self.device
        )
        self.raw = torch.zeros(r, model.adapter(session).n_channels, device=self.device)
        self.shared = torch.zeros(1, model.patch - model.stride, model.dim, device=self.device)
        self.state = None

    @torch.inference_mode()
    def push(self, chunk: np.ndarray) -> torch.Tensor:
        """`chunk` is (bins, channels) with bins a multiple of the stride."""
        m = self.model
        if len(chunk) % m.stride:
            raise ValueError("chunk length must be a multiple of the stride")
        x = torch.cat([self.raw, torch.as_tensor(chunk, dtype=torch.float32, device=self.device)])
        self.raw = x[len(x) - len(self.raw) :]
        x = torch.einsum("tcw,w->tc", x.unfold(0, len(self.kernel), 1), self.kernel)
        z = torch.cat([self.shared, m.adapter(self.session)(x)[None]], 1)
        self.shared = z[:, z.shape[1] - self.shared.shape[1] :]
        h, self.state = m.encoder(z.unfold(1, m.patch, m.stride).flatten(2), self.state)
        return m.head(h)[0]
