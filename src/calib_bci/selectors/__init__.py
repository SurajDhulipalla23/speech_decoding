"""Prompt selectors.

A selector scores a sentence before any neural data for it exists. That rule is enforced by
the types: selectors receive `Prompt`, which holds text only, and a `SelectorState` built
from sentences that were already revealed.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from ..data.phonemes import N_CLASSES


@dataclass(frozen=True)
class Prompt:
    id: str
    phonemes: tuple[int, ...]


@dataclass
class SelectorState:
    error: np.ndarray = field(default_factory=lambda: np.full(N_CLASSES, 0.5))
    disagreement: np.ndarray = field(default_factory=lambda: np.ones(N_CLASSES))
    phones: Counter = field(default_factory=Counter)  # chosen so far
    pairs: Counter = field(default_factory=Counter)
    since_refit: Counter = field(default_factory=Counter)

    def add(self, prompt: Prompt) -> None:
        self.phones.update(prompt.phonemes)
        self.pairs.update(zip(prompt.phonemes, prompt.phonemes[1:]))
        self.since_refit.update(prompt.phonemes)


def _coverage(prompt: Prompt, state: SelectorState, weight: np.ndarray) -> float:
    """Concave gain, so unseen units count most and repeats count less each time."""
    total = 0.0
    for p, n in Counter(prompt.phonemes).items():
        c = state.phones[p]
        total += weight[p] * np.log((1 + c + n) / (1 + c))
    for (a, b), n in Counter(zip(prompt.phonemes, prompt.phonemes[1:])).items():
        c = state.pairs[a, b]
        total += 0.5 * (weight[a] + weight[b]) * np.log((1 + c + n) / (1 + c))
    return total


def coverage(prompt, state):
    return _coverage(prompt, state, np.ones(N_CLASSES))


def uncertainty(prompt, state):
    return _coverage(prompt, state, state.error)


def info_gain(prompt, state, discount=0.7):
    """Ensemble disagreement summed over phonemes, discounted for each repeat."""
    total = 0.0
    for p, n in Counter(prompt.phonemes).items():
        m = state.since_refit[p]
        total += state.disagreement[p] * discount**m * (1 - discount**n) / (1 - discount)
    return total


def longest(prompt, state):
    """Control: any selector that simply prefers long sentences must beat this one."""
    return float(len(prompt.phonemes))


SCORERS = {
    "coverage": coverage,
    "uncertainty": uncertainty,
    "info_gain": info_gain,
    "longest": longest,
}
NEEDS_ENSEMBLE = {"uncertainty", "info_gain"}
NAMES = ["random", *SCORERS]


def select(
    name: str,
    prompts: list[Prompt],
    state: SelectorState,
    k: int,
    rng: np.random.Generator,
    length_power: float = 0.0,
) -> list[Prompt]:
    """Pick `k` prompts greedily, updating `state` after each pick.

    `length_power=1` scores gain per phoneme instead of per sentence.
    """
    left = [prompts[i] for i in rng.permutation(len(prompts))]  # random tie-breaking
    chosen = []
    for _ in range(min(k, len(left))):
        if name == "random":
            i = 0
        else:
            s = [SCORERS[name](p, state) / len(p.phonemes) ** length_power for p in left]
            i = int(np.argmax(s))
        pick = left.pop(i)
        state.add(pick)
        chosen.append(pick)
    return chosen
