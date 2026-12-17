"""Split manifests and the train/calibrate/test plan built from them.

Rules
-----
* The last `heldout_frac` of each participant's sessions by date are held out. The sessions
  just before them are `val`: stand-ins for held-out sessions during development.
* Inside an evaluation session, the first part in recording order is the calibration pool and
  the rest is the test set. Pool sentences whose text also occurs in the test set are dropped.
  The pool gives way, not the test set, because T15 has sessions whose last block repeats an
  earlier one (2025-03-14): dropping from the test set would leave 2 sentences to score.
* Any training sentence whose text occurs in an evaluation test set is removed. For the
  podcast data, where everyone heard the same story, this is what keeps the test part of the
  story out of pretraining.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .phonemes import normalise_text
from .store import Store, Trial

RULE = dict(heldout_frac=0.2, val_frac=0.15, test_frac=0.3, monitor_frac=0.1)


def make_manifest(store: Store, dataset: str, shared_stimulus: bool = False, **rule) -> dict:
    rule = RULE | rule
    by_person: dict[str, list] = {}
    for s in store.sessions.values():
        by_person.setdefault(s.participant, []).append(s)

    people, sessions = {}, {}
    for person, recs in sorted(by_person.items()):
        recs.sort(key=lambda s: (s.date, s.name))
        n = len(recs)
        n_held = max(1, round(rule["heldout_frac"] * n))
        n_val = min(max(1, round(rule["val_frac"] * n)), max(0, n - n_held - 1))
        names = [s.name for s in recs]
        people[person] = {
            "pretrain": names[: n - n_held - n_val],
            "val": names[n - n_held - n_val : n - n_held],
            "heldout": names[n - n_held :],
        }
        for s in recs:
            ids = [t.id for t in s.trials]
            if s.name in people[person]["pretrain"]:
                cut = len(ids) - max(1, round(rule["monitor_frac"] * len(ids)))
                sessions[s.name] = {"train": ids[:cut], "monitor": ids[cut:]}
            else:
                cut = len(ids) - max(1, round(rule["test_frac"] * len(ids)))
                held = {normalise_text(t.text) for t in s.trials[cut:]}
                pool = [t.id for t in s.trials[:cut] if normalise_text(t.text) not in held]
                sessions[s.name] = {
                    "pool": pool,
                    "test": ids[cut:],
                    "dropped_for_overlap": cut - len(pool),
                }
    return {
        "dataset": dataset,
        "rule": rule,
        "shared_stimulus": shared_stimulus,
        "participants": people,
        "sessions": sessions,
    }


def save_manifest(manifest: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(manifest, indent=1) + "\n")


@dataclass
class EvalSession:
    name: str
    participant: str
    pool: list[Trial]
    test: list[Trial]
    previous: str | None  # most recent training session of the same person


@dataclass
class Plan:
    train: list[Trial]
    monitor: list[Trial]
    evals: list[EvalSession]
    own_history: list[Trial]  # the evaluated participants' own training sessions

    @property
    def train_sessions(self) -> list[str]:
        return list(dict.fromkeys(t.session for t in self.train))


def _thin(names: list[str], fraction: float) -> list[str]:
    """Evenly spaced subset that always keeps the latest session."""
    if fraction >= 1 or not names:
        return names
    k = max(1, round(fraction * len(names)))
    idx = np.unique(np.round(np.linspace(len(names) - 1, 0, k)).astype(int))
    return [names[i] for i in idx]


def build_plan(
    store: Store,
    manifests: list[dict],
    stage: str,
    protocol: str = "heldout_session",
    heldout_participant: str | None = None,
    pretrain_fraction: float = 1.0,
) -> Plan:
    if stage not in ("dev", "final"):
        raise ValueError(f"stage must be dev or final, got {stage}")
    if (protocol == "heldout_person") != (heldout_participant is not None):
        raise ValueError("heldout_participant goes with protocol=heldout_person, and only then")

    index = {(s.name, t.id): t for s in store.sessions.values() for t in s.trials}

    def trials(session: str, *parts: str) -> list[Trial]:
        entry = sessions[session]
        return [index[session, i] for p in parts for i in entry.get(p, [])]

    people: dict[str, dict] = {}
    sessions: dict[str, dict] = {}
    shared: set[str] = set()
    for m in manifests:
        people |= m["participants"]
        sessions |= m["sessions"]
        if m["shared_stimulus"]:
            shared |= set(m["participants"])
    if heldout_participant is not None and heldout_participant not in people:
        raise ValueError(f"Unknown participant {heldout_participant}; have {sorted(people)}")

    eval_part = "val" if stage == "dev" else "heldout"

    def history(person: str) -> list[str]:
        p = people[person]
        return p["pretrain"] + (p["val"] if stage == "final" else [])

    targets = [heldout_participant] if heldout_participant else sorted(people)
    evals = []
    for person in targets:
        own = history(person)
        for name in people[person][eval_part]:
            prev = own[-1] if own and protocol == "heldout_session" else None
            evals.append(
                EvalSession(name, person, trials(name, "pool"), trials(name, "test"), prev)
            )
    if not evals:
        raise ValueError(f"No {eval_part} sessions for {targets}")
    banned = {normalise_text(t.text) for e in evals for t in e.test}

    def usable(ts: list[Trial]) -> list[Trial]:
        return [t for t in ts if normalise_text(t.text) not in banned]

    def collect(person: str) -> tuple[list[Trial], list[Trial]]:
        names = _thin(history(person), pretrain_fraction)
        tr = [t for s in names for t in trials(s, "train", "pool", "test")]
        mon = [t for s in names for t in trials(s, "monitor")]
        if person in shared:  # one session per person: others contribute their pool only
            tr += [t for s in people[person]["heldout"] for t in trials(s, "pool")]
        return usable(tr), usable(mon)

    train, monitor = [], []
    for person in sorted(people):
        if person == heldout_participant:
            continue
        tr, mon = collect(person)
        train += tr
        monitor += mon
    own_history = []
    for person in targets:
        own_history += usable(
            [t for s in history(person) for t in trials(s, "train", "monitor", "pool", "test")]
        )
    if not monitor and train:  # shared-stimulus data has no monitor part; carve one out
        cut = max(1, len(train) // 20)
        monitor, train = train[::20][:cut], [t for i, t in enumerate(train) if i % 20]
    return Plan(train, monitor, evals, own_history)


def load_plan(store: Store, paths: list[str], **kw) -> Plan:
    return build_plan(store, [json.loads(Path(p).read_text()) for p in paths], **kw)


def subset_eval(plan: Plan, names: list[str]) -> Plan:
    return replace(plan, evals=[e for e in plan.evals if e.name in names])
