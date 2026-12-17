"""Padding, causal smoothing, augmentation and test-time corruptions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .store import Store, Trial


@dataclass
class Batch:
    x: torch.Tensor  # (B, T, C_max), zero padded on the right
    x_len: torch.Tensor
    y: torch.Tensor  # concatenated targets
    y_len: torch.Tensor
    sessions: list[str]  # one per row

    def to(self, device) -> Batch:
        return Batch(self.x.to(device), self.x_len, self.y, self.y_len, self.sessions)


def smooth(x: np.ndarray, std: float, causal: bool = True) -> np.ndarray:
    """Gaussian smoothing over time. The causal form uses only past bins."""
    if std <= 0:
        return x
    r = int(np.ceil(3 * std))
    lags = np.arange(0 if causal else -r, r + 1)
    k = np.exp(-0.5 * (lags / std) ** 2)
    num = np.zeros_like(x)
    for lag, w in zip(lags, k / k.sum()):
        if lag == 0:
            num += w * x
        elif 0 < lag < len(x):
            num[lag:] += w * x[:-lag]
        elif lag < 0 and -lag < len(x):
            num[:lag] += w * x[-lag:]
    return num


class Corruption:
    """Implant-like constraints applied to raw features. Identity by default.

    With `resample`, every call draws a new set of dead electrodes. That is the training-time
    form: which electrodes will fail is not known in advance.
    """

    def __init__(
        self, drop=0.0, bits=None, keep_channels=None, clip=4.0, seed=0, per_electrode=1,
        resample=False,
    ):  # fmt: skip
        self.drop, self.bits, self.keep, self.clip = drop, bits, keep_channels, clip
        self.seed, self.per_electrode = seed, per_electrode
        self.rng = np.random.default_rng(seed)
        self.resample = resample
        self._masks: dict[int, np.ndarray] = {}

    def _mask(self, n_channels: int) -> np.ndarray:
        # Features are stored type-major, so
        # electrode e owns columns e, e + n_elec, ...
        if self.resample or n_channels not in self._masks:
            n_elec = n_channels // self.per_electrode
            rng = self.rng if self.resample else np.random.default_rng(self.seed)
            dead = rng.permutation(n_elec)
            m = np.ones(n_elec, dtype=np.float32)
            m[dead[: round(self.drop * n_elec)]] = 0
            self._masks[n_channels] = np.tile(m, self.per_electrode)
        return self._masks[n_channels]

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self.bits:
            levels = 2**self.bits - 1
            step = 2 * self.clip / levels
            codes = np.round((np.clip(x, -self.clip, self.clip) + self.clip) / step)
            x = (codes * step - self.clip).astype(np.float32)
        if self.drop:
            x = x * self._mask(x.shape[1])
        if self.keep is not None:
            m = np.zeros(x.shape[1], dtype=np.float32)
            m[self.keep] = 1
            x = x * m
        return x


def collate(
    store: Store,
    trials: list[Trial],
    data_cfg: dict,
    corruption: Corruption | None = None,
    rng: np.random.Generator | None = None,
) -> Batch:
    """Build a batch. Passing `rng` switches training augmentation on."""
    xs = []
    for t in trials:
        x = store.features(t)
        if corruption is not None:
            x = corruption(x)
        if rng is not None:
            aug = data_cfg.get("augment", {})
            x = x + aug.get("white_noise", 0) * rng.normal(size=x.shape).astype(np.float32)
            x = x + aug.get("offset", 0) * rng.normal(size=(1, x.shape[1])).astype(np.float32)
            cut = int(rng.integers(0, aug.get("random_cut", 0) + 1))
            x = x[cut:]
            if aug.get("channel_drop", 0):
                x = x * (rng.random((1, x.shape[1])) >= aug["channel_drop"])
        xs.append(smooth(x, data_cfg.get("smooth_std", 0), data_cfg.get("causal", True)))
    out = np.zeros((len(xs), max(map(len, xs)), max(x.shape[1] for x in xs)), dtype=np.float32)
    for i, x in enumerate(xs):
        out[i, : len(x), : x.shape[1]] = x
    return Batch(
        torch.from_numpy(out),
        torch.tensor([len(x) for x in xs]),
        torch.tensor([p for t in trials for p in t.phonemes]),
        torch.tensor([len(t.phonemes) for t in trials]),
        [t.session for t in trials],
    )
