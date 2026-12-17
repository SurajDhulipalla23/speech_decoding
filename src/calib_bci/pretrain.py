"""Pretrain the shared encoder across sessions, or train the full-history ceiling.

python -m calib_bci.pretrain --config configs/synthetic.yaml
"""

from __future__ import annotations

import csv
from pathlib import Path

import torch
from torch import nn

from . import config
from .data.splits import Plan
from .data.store import Store, Trial
from .eval import metrics
from .models import Decoder
from .training import check_ctc_feasible, fit, session_batches


def param_groups(model: Decoder, cfg: dict) -> list[dict]:
    return [
        {"params": [*model.encoder.parameters(), *model.head.parameters()],
         "lr": cfg["lr"], "weight_decay": cfg["weight_decay"]},
        {"params": list(model.adapters.parameters()), "lr": cfg["adapter_lr"], "weight_decay": 0.0},
    ]  # fmt: skip


def _self_supervised(model: Decoder, store: Store, trials: list[Trial], cfg: dict, seed: int):
    """Optional stage: predict masked stretches of the input from the causal context."""
    ssl, device = cfg["pretrain"]["ssl"], next(model.parameters()).device
    c_max = max(store[t.session].n_channels for t in trials)
    readout = nn.Linear(model.encoder.out_dim, c_max).to(device)
    gen = torch.Generator().manual_seed(seed)

    def loss_fn(batch):
        b, t = batch.x.shape[0], batch.x.shape[1] // model.stride
        target = batch.x[:, : t * model.stride].unflatten(1, (t, model.stride)).mean(2)
        span = ssl["span"]
        starts = torch.rand(b, t, generator=gen) < ssl["mask_fraction"] / span
        mask = torch.zeros(b, t, dtype=torch.bool)
        for k in range(span):
            mask[:, k:] |= starts[:, : t - k]
        mask &= torch.arange(t)[None] < (batch.x_len // model.stride)[:, None]
        mask[:, 0] |= ~mask.any(1)
        mask = mask.to(device)
        x = batch.x.clone()
        x[:, : t * model.stride] *= ~mask.repeat_interleave(model.stride, 1)[..., None]
        batch.x = x
        h, _ = model.encoder(model.patches(model.to_shared(batch)))
        chans = torch.tensor([store[s].n_channels for s in batch.sessions], device=device)
        valid = torch.arange(c_max, device=device)[None] < chans[:, None]
        err = (readout(h) - nn.functional.pad(target, (0, c_max - target.shape[-1]))) ** 2
        w = mask[..., None] * valid[:, None]
        return (err * w).sum() / w.sum()

    p = cfg["pretrain"]
    batches = session_batches(
        store, trials, cfg["data"], p["batch_size"], p["sessions_per_batch"], seed + 1
    )
    groups = [*param_groups(model, p), {"params": list(readout.parameters()), "lr": p["lr"]}]
    model.train()
    fit(
        loss_fn,
        groups,
        batches,
        ssl["steps"],
        device,
        p["warmup"],
        p["clip"],
        amp=p.get("amp", False),
    )


class Collapsed(RuntimeError):
    """One participant was not learned although another was."""


def check_collapse(by_person: dict[str, float], rule: dict) -> None:
    worst = max(by_person, key=by_person.get)
    best = min(by_person.values())
    if by_person[worst] > rule["worst"] and best < rule["ratio"] * by_person[worst]:
        raise Collapsed(f"{worst} is at PER {by_person[worst]:.2f} while the best is at {best:.2f}")


def train(
    cfg: dict, store: Store, trials: list[Trial], monitor: list[Trial], seed: int, log: Path,
    ssl: bool = False,
) -> Decoder:  # fmt: skip
    """Train from scratch on many sessions, restarting if a participant collapses.

    With several participants, some initialisations learn one person and leave another stuck
    near chance for good. The pooled error hides that, so it is checked per person, on
    training-session monitor trials only.
    """
    check_ctc_feasible(store, trials, cfg["model"]["stride"])
    retries = cfg["pretrain"]["collapse"]["retries"]
    for attempt in range(retries + 1):
        try:
            return _train_once(cfg, store, trials, monitor, seed + 1000 * attempt, log, ssl)
        except Collapsed as e:
            print(f"  restart {attempt + 1}: {e}", flush=True)
            error = e
    raise RuntimeError(f"Pretraining collapsed {retries + 1} times: {error}")


def _train_once(cfg, store, trials, monitor, seed, log, ssl) -> Decoder:
    config.seed_everything(seed)
    device, p = config.device(cfg), cfg["pretrain"]
    model = Decoder(cfg["model"])
    for name in dict.fromkeys(t.session for t in trials):
        model.add_session(store, name)
    model.to(device)
    if ssl:
        _self_supervised(model, store, trials, cfg, seed)

    monitor = monitor[:: max(1, len(monitor) // p["monitor_max"])]
    people = sorted({t.participant for t in monitor})
    check_at = p["collapse"]["at"] * p["steps"]
    best, best_state, rows = float("inf"), None, []

    def on_step(step, loss):
        nonlocal best, best_state
        last = step == p["steps"] - 1
        if (step + 1) % p["eval_every"] and not last:
            return
        s = metrics.per(metrics.log_probs(model, store, monitor, cfg["data"]), monitor)
        model.train()
        by_person = {}
        for who in people:
            m = [t.participant == who for t in monitor]
            by_person[who] = float(s.edits[m].sum() / s.lengths[m].sum())
        rate = sum(by_person.values()) / len(by_person)  # each person counts equally
        rows.append(
            {
                "init_seed": seed,
                "step": step + 1,
                "loss": round(loss, 4),
                "monitor_per": round(rate, 4),
            }
            | {f"per_{k}": round(v, 4) for k, v in by_person.items()}
        )
        with open(log, "w", newline="") as f:
            w = csv.DictWriter(f, rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        print(f"  step {step + 1:>6}  loss {loss:.3f}  monitor PER {rate:.3f}", flush=True)
        if step + 1 >= check_at:
            check_collapse(by_person, p["collapse"])
        if rate < best:
            best = rate
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    batches = session_batches(
        store, trials, cfg["data"], p["batch_size"], p["sessions_per_batch"], seed
    )
    model.train()
    fit(model.loss, param_groups(model, p), batches, p["steps"], device, p["warmup"], p["clip"],
        amp=p.get("amp", False), eps=p.get("eps", 1e-8), on_step=on_step)  # fmt: skip
    model.load_state_dict(best_state)
    return model


def save(model: Decoder, path: Path) -> None:
    shapes = {k: (a.n_channels, a.weight.shape[1]) for k, a in model.adapters.items()}
    torch.save({"cfg": model.cfg, "adapters": shapes, "state": model.state_dict()}, path)


def load(path: Path, device: torch.device) -> Decoder:
    from .models.adapter import Adapter

    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = Decoder(ck["cfg"])
    for key, (c, d) in ck["adapters"].items():
        model.adapters[key] = Adapter(c, d, "")
    model.load_state_dict(ck["state"])
    return model.to(device)


def ceiling_trials(plan: Plan) -> list[Trial]:
    """Own history plus the whole calibration pool of every evaluation session.

    The pool is needed because a decoder has no adapter for a session it has never seen.
    """
    return plan.own_history + [t for e in plan.evals for t in e.pool]


def main() -> None:
    top = config.parse(__doc__.splitlines()[0])
    for cfg in config.folds(top):
        store, plan = config.open_data(cfg)
        for seed in cfg["seeds"]:
            d = config.run_dir(cfg, seed)
            if not (d / "pretrained.pt").exists():
                print(f"[{d}] pretraining on {len(plan.train)} trials, "
                      f"{len(plan.train_sessions)} sessions")  # fmt: skip
                config.log_run(d, cfg, seed, "pretrain")
                ssl = cfg["pretrain"]["ssl"]["enabled"]
                save(train(cfg, store, plan.train, plan.monitor, seed, d / "pretrain.csv", ssl),
                     d / "pretrained.pt")  # fmt: skip
            if cfg["pretrain"].get("ceiling", True) and not (d / "ceiling.pt").exists():
                trials = ceiling_trials(plan)
                # Early stopping needs a monitor; take every tenth trial, never the test set.
                mon = trials[::10]
                fit_on = [t for i, t in enumerate(trials) if i % 10]
                print(f"[{d}] full-history ceiling on {len(fit_on)} trials")
                config.log_run(d, cfg, seed, "ceiling")
                save(train(cfg, store, fit_on, mon, seed, d / "ceiling.csv"), d / "ceiling.pt")


if __name__ == "__main__":
    main()
