"""Calibration sweep: every condition, every N, every evaluation session and seed.

    python -m calib_bci.calibrate --config configs/synthetic.yaml

Writes results/<name>/<stage>/calibration.csv, one row per fitted decoder.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np

from . import config, prereg, selectors
from .data.batching import Corruption
from .data.phonemes import N_CLASSES, normalise_text
from .data.splits import EvalSession, Plan
from .data.store import Store, Trial
from .eval import metrics
from .eval.lm import BeamDecoder, build_decoder
from .models import Decoder
from .pretrain import load
from .selectors import Prompt, SelectorState
from .training import fit, freeze_encoder, set_calibration_mode, small_batches

FIELDS = [
    "fold", "session", "seed", "condition", "selector", "n", "minutes", "pool_size",
    "per", "per_lo", "per_hi", "edits", "ref_len", "wer", "git_commit",
]  # fmt: skip


def calibrate(
    source: Decoder | None,
    store: Store,
    trials: list[Trial],
    session: str,
    mode: str,
    cfg: dict,
    seed: int,
    init_from: str | None = None,
    corruption: Corruption | None = None,
    steps: int | None = None,
) -> Decoder:
    """Fit a decoder for `session` on `trials`.

    Modes: `adapter` (encoder frozen), `lora` (adapter + low-rank encoder update), `full`
    (all weights) and `scratch` (all weights, no pretraining).
    """
    config.seed_everything(seed)
    c = cfg["calibrate"]
    m = c[mode]
    if mode == "scratch":
        model = Decoder(cfg["model"])
        model.add_session(store, session)
        model.to(config.device(cfg))
    else:
        model = source.for_session(store, session, init_from)
    device = next(model.parameters()).device
    groups = [{"params": list(model.adapters.parameters()), "lr": m["adapter_lr"]}]
    if mode in ("adapter", "lora"):
        freeze_encoder(model)
    if mode == "lora":
        groups.append({"params": model.add_lora(m["rank"], m["alpha"]), "lr": m["lr"]})
    if mode in ("full", "scratch"):
        groups.append(
            {"params": [*model.encoder.parameters(), *model.head.parameters()], "lr": m["lr"]}
        )
    for g in groups:
        g["weight_decay"] = 0.0 if mode != "scratch" else m.get("weight_decay", 0.0)
    set_calibration_mode(model, encoder_dropout=mode in ("full", "scratch"))
    fit(
        model.loss,
        groups,
        small_batches(store, trials, cfg["data"], c["batch_size"], seed, corruption),
        steps or m["steps"],
        device,
        warmup=c["warmup"],
        clip=c["clip"],
        anchor=m.get("anchor", 0.0),
    )
    return model.eval()


# --- active selection -------------------------------------------------------------------


def _disagreement(logps: list[list[np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """BALD mutual information, spread over phonemes by the ensemble's mean posterior.

    Returns (weighted sum, weight) per class.
    """
    num, den = np.zeros(N_CLASSES), np.zeros(N_CLASSES)

    def entropy(p):
        return -(p * np.log(p + 1e-12)).sum(-1)

    for members in zip(*logps):
        p = np.exp(np.stack(members))
        mean = p.mean(0)
        mi = np.maximum(entropy(mean) - entropy(p).mean(0), 0)
        num += (mean * mi[:, None]).sum(0)
        den += mean.sum(0)
    return num, den


def selection_order(
    name: str,
    pretrained: Decoder,
    store: Store,
    ev: EvalSession,
    cfg: dict,
    seed: int,
    max_n: int,
    prior_error: np.ndarray,
) -> list[Trial]:
    """Run the simulation loop and return pool trials in the order they were chosen.

    Neural data is read only through `by_id[...]` after a prompt has been selected.
    """
    a = cfg["active"]
    rng = np.random.default_rng([seed, sum(map(ord, ev.name))])
    by_id = {t.id: t for t in ev.pool}
    left = [Prompt(t.id, t.phonemes) for t in ev.pool]
    state = SelectorState(error=prior_error.copy())
    order: list[Trial] = []
    use_model = name in selectors.NEEDS_ENSEMBLE
    ensemble: list[Decoder] = []
    err, tot = np.zeros(N_CLASSES), np.zeros(N_CLASSES)

    while len(order) < max_n and left:
        picked = selectors.select(
            name, left, state, min(a["round_size"], max_n - len(order)), rng, a["length_power"]
        )
        chosen = {p.id for p in picked}
        left = [p for p in left if p.id not in chosen]
        revealed = [by_id[p.id] for p in picked]
        order += revealed
        if not use_model or len(order) >= max_n or not left:
            continue

        # Score the new sentences before training on them, so the error estimate is honest.
        members = ensemble or [pretrained.for_session(store, ev.name, ev.previous)]
        logps = [metrics.log_probs(m, store, revealed, cfg["data"]) for m in members]
        for lp in logps:
            e, t = metrics.phoneme_error_counts(lp, revealed)
            err += e / len(logps)
            tot += t / len(logps)
        k = a["prior_strength"]
        state.error = (err + k * prior_error) / (tot + k)

        # Refit on everything revealed. Members differ by seed and bootstrap resample.
        ensemble = []
        for j in range(a["ensemble"]):
            boot = rng.integers(0, len(order), len(order))
            ensemble.append(
                calibrate(pretrained, store, [order[i] for i in boot], ev.name, "adapter", cfg,
                          seed=1000 * seed + j, init_from=ev.previous, steps=a["refit_steps"])
            )  # fmt: skip
        num, den = _disagreement(
            [metrics.log_probs(m, store, order, cfg["data"]) for m in ensemble]
        )
        overall = num.sum() / max(den.sum(), 1e-9)
        state.disagreement = (num + k * overall) / (den + k)
        state.since_refit.clear()
    return order


def prior_errors(model: Decoder, store: Store, monitor: list[Trial], cfg: dict) -> np.ndarray:
    """Per-phoneme error on pretraining sessions: all that is known before calibration."""
    known = [t for t in monitor if t.session.replace(".", "-") in model.adapters][:200]
    if not known:
        return np.full(N_CLASSES, 0.5)
    err, tot = metrics.phoneme_error_counts(
        metrics.log_probs(model, store, known, cfg["data"]), known
    )
    return (err + err.sum() / tot.sum()) / (tot + 1)


# --- the sweep --------------------------------------------------------------------------


class ResultWriter:
    """Appends rows and skips ones already present, so an interrupted sweep can resume."""

    def __init__(self, path: Path, fields: list[str], key: list[str]):
        self.path, self.fields, self.key = path, fields, key
        self.done = set()
        if path.exists():
            with open(path, newline="") as f:
                self.done = {tuple(r[k] for k in key) for r in csv.DictReader(f)}
        else:
            with open(path, "w", newline="") as f:
                csv.DictWriter(f, fields).writeheader()

    def has(self, **key) -> bool:
        return tuple(str(key[k]) for k in self.key) in self.done

    def add(self, row: dict) -> None:
        with open(self.path, "a", newline="") as f:
            csv.DictWriter(f, self.fields).writerow(row)
        self.done.add(tuple(str(row[k]) for k in self.key))


def fold_name(cfg: dict) -> str:
    return cfg.get("heldout_participant") or "sessions"


def grid(cfg: dict, ev: EvalSession) -> list[int]:
    return [n for n in cfg["calibrate"]["n"] if n <= len(ev.pool)]


def lm_for(cfg: dict, plan: Plan) -> BeamDecoder | None:
    if not cfg["lm"]["enabled"]:
        return None
    return build_decoder([t.text for t in plan.train], cfg["lm"])


def sweep(cfg: dict) -> None:
    store, plan = config.open_data(cfg)
    out = ResultWriter(
        config.results_dir(cfg) / "calibration.csv",
        FIELDS,
        ["fold", "session", "seed", "condition", "n"],
    )
    lm = lm_for(cfg, plan)
    fold, commit, dev = fold_name(cfg), prereg.git_commit(), config.device(cfg)

    for seed in cfg["seeds"]:
        d = config.run_dir(cfg, seed)
        config.log_run(d, cfg, seed, "calibrate")
        pretrained = load(d / "pretrained.pt", dev)
        ceiling = load(d / "ceiling.pt", dev) if (d / "ceiling.pt").exists() else None
        prior = prior_errors(pretrained, store, plan.monitor, cfg)

        for ev in plan.evals:
            ns = grid(cfg, ev)

            def record(model, condition, selector, trials, ev=ev, seed=seed):
                lp = metrics.log_probs(model, store, ev.test, cfg["data"])
                s = metrics.per(lp, ev.test)
                lo, hi = s.ci()
                wer = ""
                if lm is not None and (len(trials) in cfg["lm"]["at_n"] or not selector):
                    refs = [normalise_text(t.text).split() for t in ev.test]
                    wer = round(metrics.score(refs, [lm.decode(x).split() for x in lp]).rate, 4)
                out.add(dict(
                    fold=fold, session=ev.name, seed=seed, condition=condition, selector=selector,
                    n=len(trials), minutes=round(store.minutes(trials), 3), pool_size=len(ev.pool),
                    per=round(s.rate, 5), per_lo=round(lo, 5), per_hi=round(hi, 5),
                    edits=int(s.edits.sum()), ref_len=int(s.lengths.sum()), wer=wer,
                    git_commit=commit,
                ))  # fmt: skip
                print(f"  {ev.name} seed {seed} {condition:<20} N={len(trials):<4} "
                      f"PER {s.rate:.3f}", flush=True)  # fmt: skip

            def todo(condition, n, ev=ev, seed=seed):
                return not out.has(fold=fold, session=ev.name, seed=seed, condition=condition, n=n)

            if ev.previous and todo("zero_shot", 0):
                record(pretrained.for_session(store, ev.name, ev.previous), "zero_shot", "", [])
            if ceiling is not None and todo("full_history", len(ev.pool)):
                record(ceiling.for_session(store, ev.name, ev.name), "full_history", "", ev.pool)

            started = time.time()
            for sel in ["random", *cfg["active"]["selectors"]]:
                jobs = [(f"adapter_{sel}", "adapter")]
                if sel == "random":
                    jobs += [("from_scratch", "scratch"), ("naive_finetune", "full")]
                    if cfg["calibrate"]["lora"]["enabled"]:
                        jobs.append(("adapter_lora", "lora"))
                jobs = [(c, m, n) for c, m in jobs for n in ns if todo(c, n)]
                if not jobs:
                    continue
                order = selection_order(
                    sel, pretrained, store, ev, cfg, seed, max(n for *_, n in jobs), prior
                )
                for condition, mode, n in jobs:
                    model = calibrate(pretrained, store, order[:n], ev.name, mode, cfg,
                                      seed, ev.previous)  # fmt: skip
                    record(model, condition, sel, order[:n])
            print(f"  {ev.name} seed {seed} done in {time.time() - started:.0f}s", flush=True)


def main() -> None:
    for cfg in config.folds(config.parse(__doc__.splitlines()[0])):
        sweep(cfg)


if __name__ == "__main__":
    main()
