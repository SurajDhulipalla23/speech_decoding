"""Synthetic recordings for tests, CI and pipeline checks. Not evidence for any hypothesis.

Every person shares latent phoneme templates. Each person has their own electrode mixing
matrix, which drifts from session to session.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np

from .phonemes import N_CLASSES, SIL, text_to_ids
from .store import SessionWriter

WORDS = (
    "i you we they he she the a this that my your is was are have want need like see go come "
    "get make know think take give find tell ask work feel try leave call good new first last "
    "long great little own other old right big high small water food help home time people "
    "year way day man thing woman life child world school family house music phone doctor "
    "very now here there just well again always never maybe please thank yes not could would "
    "should about after before with from because joy vision measure church judge fish book"
).split()


def generate(
    out: str | Path,
    participants: int = 2,
    sessions: int = 10,
    trials: int = 60,
    channels: int = 32,
    latent: int = 12,
    noise: float = 2.2,
    drift: float = 0.5,
    seed: int = 0,
) -> list[str]:
    rng = np.random.default_rng(seed)
    templates = rng.normal(size=(N_CLASSES, latent))
    templates[SIL] *= 0.3
    names = []
    for p in range(participants):
        # Different channel counts exercise the per-session adapters.
        n_ch = channels + 8 * p
        mix = rng.normal(size=(latent, n_ch)) / np.sqrt(latent)
        offset = np.zeros(n_ch)
        for s in range(sessions):
            mix = mix + drift * rng.normal(size=mix.shape) / np.sqrt(latent)
            offset = offset + drift * rng.normal(size=n_ch)
            day = date(2024, 1, 1) + timedelta(days=7 * s)
            name = f"syn{p}.{day:%Y.%m.%d}"
            w = SessionWriter(out, name, f"syn{p}", day.isoformat(), 20, features_per_electrode=2)
            for t in range(trials):
                text = " ".join(rng.choice(WORDS, size=rng.integers(3, 8)))
                ids = text_to_ids(text)
                dur = rng.integers(4, 9, size=len(ids))
                z = np.repeat(templates[ids], dur, axis=0)
                z = np.concatenate([np.zeros((6, latent)), z, np.zeros((10, latent))])
                kernel = np.array([0.25, 0.5, 0.25])
                z = np.apply_along_axis(np.convolve, 0, z, kernel, "same")
                x = z @ mix + offset + noise * rng.normal(size=(len(z), n_ch))
                w.add(f"{t // 20}-{t % 20}", text, ids, x, block=t // 20)
            w.close()
            names.append(name)
    return names
