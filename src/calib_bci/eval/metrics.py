"""Edit distance, phoneme/word error rates and per-phoneme error counts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..data.batching import Corruption, collate
from ..data.phonemes import BLANK, N_CLASSES
from ..data.store import Store, Trial
from ..models import Decoder


def edit_distance(ref, hyp) -> int:
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1]


def ref_errors(ref, hyp) -> list[bool]:
    """For each reference label: was it substituted or deleted in one best alignment?"""
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), dtype=int)
    d[:, 0], d[0] = np.arange(n + 1), np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(
                d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1])
            )
    wrong = [True] * n
    i, j = n, m
    while i and j:
        if d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            wrong[i - 1] = ref[i - 1] != hyp[j - 1]
            i, j = i - 1, j - 1
        elif d[i, j] == d[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    return wrong


def greedy(logp: np.ndarray) -> list[int]:
    best = logp.argmax(-1)
    keep = np.append(True, best[1:] != best[:-1]) & (best != BLANK)
    return best[keep].tolist()


@torch.inference_mode()
def log_probs(
    model: Decoder,
    store: Store,
    trials: list[Trial],
    data_cfg: dict,
    corruption: Corruption | None = None,
    batch_size: int = 32,
) -> list[np.ndarray]:
    """Per-trial (tokens, classes) log probabilities, without augmentation."""
    model.eval()
    device = next(model.parameters()).device
    out = []
    for i in range(0, len(trials), batch_size):
        batch = collate(store, trials[i : i + batch_size], data_cfg, corruption).to(device)
        logits, n = model(batch)
        lp = logits.float().log_softmax(-1).cpu().numpy()
        out += [row[:k] for row, k in zip(lp, n.tolist())]
    return out


@dataclass
class Score:
    edits: np.ndarray  # per sentence
    lengths: np.ndarray

    @property
    def rate(self) -> float:
        return float(self.edits.sum() / self.lengths.sum())

    def ci(self, n: int = 1000, seed: int = 0) -> tuple[float, float]:
        """Bootstrap 95% interval over sentences."""
        idx = np.random.default_rng(seed).integers(0, len(self.edits), (n, len(self.edits)))
        r = self.edits[idx].sum(1) / self.lengths[idx].sum(1)
        return float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975))


def score(refs, hyps) -> Score:
    return Score(
        np.array([edit_distance(r, h) for r, h in zip(refs, hyps)]),
        np.array([len(r) for r in refs]),
    )


def per(logps: list[np.ndarray], trials: list[Trial]) -> Score:
    return score([t.phonemes for t in trials], [greedy(lp) for lp in logps])


def phoneme_error_counts(logps, trials) -> tuple[np.ndarray, np.ndarray]:
    """(errors, occurrences) per phoneme class."""
    err, tot = np.zeros(N_CLASSES), np.zeros(N_CLASSES)
    for lp, t in zip(logps, trials):
        for p, wrong in zip(t.phonemes, ref_errors(t.phonemes, greedy(lp))):
            tot[p] += 1
            err[p] += wrong
    return err, tot
