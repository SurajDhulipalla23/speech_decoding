"""One optimisation loop shared by pretraining and calibration."""

from __future__ import annotations

import math
import queue
import threading
from collections.abc import Callable, Iterable, Iterator

import numpy as np
import torch

from .data.batching import Batch, Corruption, collate
from .data.store import Store, Trial
from .models import Decoder


def lr_scale(step: int, steps: int, warmup: int, floor: float = 0.02) -> float:
    if step < warmup:
        return (step + 1) / warmup
    t = (step - warmup) / max(1, steps - warmup)
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * t))


def session_batches(
    store, trials, data_cfg, batch_size, sessions_per_batch, seed
) -> Iterator[Batch]:
    """Endless batches, each drawn from a few sessions (chosen in proportion to their size)."""
    rng = np.random.default_rng(seed)
    by: dict[str, list[Trial]] = {}
    for t in trials:
        by.setdefault(t.session, []).append(t)
    names = list(by)
    p = np.array([len(by[n]) for n in names], float)
    k = min(sessions_per_batch, len(names))
    while True:
        picked = rng.choice(len(names), size=k, replace=False, p=p / p.sum())
        rows = []
        for j in picked:
            ts = by[names[j]]
            rows += [ts[i] for i in rng.integers(0, len(ts), size=max(1, batch_size // k))]
        yield collate(store, rows, data_cfg, rng=rng)


def small_batches(
    store, trials, data_cfg, batch_size, seed, corruption: Corruption | None = None
) -> Iterator[Batch]:
    """Endless shuffled passes over a small calibration set."""
    rng = np.random.default_rng(seed)
    while True:
        order = rng.permutation(len(trials))
        for i in range(0, len(order), batch_size):
            rows = [trials[j] for j in order[i : i + batch_size]]
            yield collate(store, rows, data_cfg, corruption, rng)


def prefetch(it: Iterator, steps: int, depth: int = 4) -> Iterator:
    """Prepare batches on a background thread. Order, and so the result, is unchanged."""
    q: queue.Queue = queue.Queue(depth)
    stop = threading.Event()

    def put(item) -> bool:
        while not stop.is_set():
            try:
                q.put(item, timeout=0.1)
                return True
            except queue.Full:
                pass
        return False

    def work():
        try:
            for _ in range(steps):
                if not put(next(it)):
                    return
        except BaseException as e:  # surfaced in the consumer
            put(e)

    threading.Thread(target=work, daemon=True).start()
    try:
        for _ in range(steps):
            item = q.get()
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        stop.set()


def fit(
    loss_fn: Callable[[Batch], torch.Tensor],
    groups: list[dict],
    batches: Iterable[Batch],
    steps: int,
    device: torch.device,
    warmup: int = 0,
    clip: float = 10.0,
    anchor: float = 0.0,
    amp: bool = False,
    eps: float = 1e-8,
    on_step: Callable[[int, float], None] | None = None,
) -> None:
    """AdamW with warmup + cosine decay.

    `anchor` pulls every trained weight back towards its starting value. It is what keeps a
    512x512 adapter from overfitting five sentences.
    """
    opt = torch.optim.AdamW(groups, eps=eps)
    base = [g["lr"] for g in opt.param_groups]
    params = [p for g in opt.param_groups for p in g["params"]]
    start = [p.detach().clone() for p in params] if anchor else []
    for step, batch in enumerate(prefetch(iter(batches), steps)):
        s = lr_scale(step, steps, warmup)
        for g, lr in zip(opt.param_groups, base):
            g["lr"] = lr * s
        with torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"
        ):
            loss = loss_fn(batch.to(device))
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Loss became {loss.item()} at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, clip)
        opt.step()
        if anchor:
            with torch.no_grad():
                for p, p0 in zip(params, start):
                    p.lerp_(p0, min(1.0, anchor * s))
        if on_step:
            on_step(step, loss.item())


def check_ctc_feasible(store: Store, trials: list[Trial], stride: int, limit: float = 0.02) -> None:
    """CTC needs one output step per label, plus one between repeats. Fail early if not."""
    bad = 0
    for t in trials:
        need = len(t.phonemes) + sum(a == b for a, b in zip(t.phonemes, t.phonemes[1:]))
        bad += t.n_bins // stride < need
    if trials and bad / len(trials) > limit:
        raise ValueError(
            f"{bad}/{len(trials)} sentences have fewer output steps than labels at "
            f"stride {stride}. Lower model.stride."
        )


def freeze_encoder(model: Decoder) -> None:
    for p in [*model.encoder.parameters(), *model.head.parameters()]:
        p.requires_grad_(False)


def set_calibration_mode(model: Decoder, encoder_dropout: bool) -> None:
    """Train mode, but with encoder dropout off when the encoder is frozen.

    cuDNN GRUs refuse a backward pass in eval mode, so dropout is zeroed instead.
    """
    model.train()
    if not encoder_dropout:
        for m in model.encoder.modules():
            if isinstance(m, torch.nn.Dropout):
                m.p = 0.0
            elif isinstance(m, torch.nn.GRU):
                m.dropout = 0.0
            elif hasattr(m, "window"):
                m.p = 0.0
