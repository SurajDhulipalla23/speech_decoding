"""Common on-disk format shared by every dataset.

Each session is a directory:

    <root>/<session>/features.npy   float16, (total_bins, channels), trials concatenated
    <root>/<session>/meta.json      participant, bin_ms, date and one record per trial

Features are memory-mapped, so a 20 GB corpus does not need to fit in RAM.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Trial:
    """One sentence. `features` is loaded lazily through the parent session."""

    id: str
    session: str
    participant: str
    text: str
    phonemes: tuple[int, ...]
    start: int
    n_bins: int
    block: int = 0

    def __post_init__(self):
        object.__setattr__(self, "phonemes", tuple(int(p) for p in self.phonemes))


@dataclass
class Session:
    name: str
    participant: str
    date: str  # ISO date; used only for ordering and drift
    bin_ms: float
    n_channels: int
    features_per_electrode: int
    trials: list[Trial]
    path: Path
    _mmap: np.ndarray | None = field(default=None, repr=False)

    def features(self, trial: Trial) -> np.ndarray:
        if self._mmap is None:
            self._mmap = np.load(self.path / "features.npy", mmap_mode="r")
        x = self._mmap[trial.start : trial.start + trial.n_bins]
        return np.asarray(x, dtype=np.float32)

    def minutes(self, trials: list[Trial]) -> float:
        return sum(t.n_bins for t in trials) * self.bin_ms / 60_000


class Store:
    """All sessions under one or more dataset roots."""

    def __init__(self, *roots: str | Path):
        self.sessions: dict[str, Session] = {}
        for root in roots:
            metas = sorted(Path(root).glob("*/meta.json"))
            if not metas:
                raise FileNotFoundError(
                    f"No prepared sessions under {root}. Run scripts/prepare_data.py first."
                )
            for m in metas:
                s = _read_session(m.parent)
                if s.name in self.sessions:
                    raise ValueError(f"Duplicate session name {s.name}")
                self.sessions[s.name] = s

    def __getitem__(self, name: str) -> Session:
        return self.sessions[name]

    def features(self, trial: Trial) -> np.ndarray:
        return self.sessions[trial.session].features(trial)

    def minutes(self, trials: list[Trial]) -> float:
        return sum(t.n_bins * self[t.session].bin_ms for t in trials) / 60_000


def _read_session(path: Path) -> Session:
    meta = json.loads((path / "meta.json").read_text())
    trials = [
        Trial(session=meta["name"], participant=meta["participant"], **t) for t in meta["trials"]
    ]
    return Session(
        name=meta["name"],
        participant=meta["participant"],
        date=meta["date"],
        bin_ms=meta["bin_ms"],
        n_channels=meta["n_channels"],
        features_per_electrode=meta.get("features_per_electrode", 1),
        trials=trials,
        path=path,
    )


class SessionWriter:
    """Append trials in recording order, then `close()` to write the session."""

    def __init__(
        self,
        root: str | Path,
        name: str,
        participant: str,
        date: str,
        bin_ms: float,
        features_per_electrode: int = 1,
    ):
        self.path = Path(root) / name
        self.meta = dict(
            name=name,
            participant=participant,
            date=date,
            bin_ms=bin_ms,
            features_per_electrode=features_per_electrode,
        )
        self.chunks: list[np.ndarray] = []
        self.trials: list[dict] = []
        self.offset = 0

    def add(self, id: str, text: str, phonemes, features: np.ndarray, block: int = 0) -> None:
        if not len(phonemes):
            raise ValueError(f"Trial {id} has no phonemes")
        if not np.isfinite(features).all():
            raise ValueError(f"Trial {id} has non-finite features")
        t = Trial(id, self.meta["name"], self.meta["participant"], text, tuple(phonemes),
                  self.offset, len(features), int(block))  # fmt: skip
        record = asdict(t)
        record.pop("session")
        record.pop("participant")
        self.trials.append(record)
        self.chunks.append(features.astype(np.float16))
        self.offset += len(features)

    def close(self) -> None:
        if not self.trials:
            return
        self.path.mkdir(parents=True, exist_ok=True)
        x = np.concatenate(self.chunks)
        np.save(self.path / "features.npy", x)
        self.meta |= dict(n_channels=x.shape[1], trials=self.trials)
        (self.path / "meta.json").write_text(json.dumps(self.meta))
