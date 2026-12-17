"""Device-realism stress tests on the calibrated decoder.

    python -m calib_bci.stress.run --config configs/synthetic.yaml

Corruptions are applied at test time without retraining. With `robust=1` the same corruption
was also present during calibration.
"""

from __future__ import annotations

import time
from datetime import date

import numpy as np
import torch

from .. import config, prereg
from ..calibrate import ResultWriter, calibrate, fold_name, prior_errors, selection_order
from ..data.batching import Corruption
from ..eval import metrics
from ..models import Decoder, Streamer
from ..pretrain import load

FIELDS = ["fold", "session", "seed", "test", "level", "robust", "per", "edits", "ref_len",
          "value", "git_commit"]  # fmt: skip


def rank_electrodes(model: Decoder, session: str, x_std: np.ndarray, per_electrode: int):
    """Electrodes ordered by how much signal the adapter passes on, strongest first."""
    a = model.adapter(session)
    strength = (a.gain.abs() * a.weight.norm(dim=1)).detach().cpu().numpy() * x_std
    n = len(strength) // per_electrode
    return np.argsort(-strength.reshape(per_electrode, n).sum(0), kind="stable")


def quantise_weights(model: Decoder, session: str, store, bits: int = 8) -> tuple[Decoder, int]:
    """Simulated per-row symmetric weight quantisation. Returns (model, bytes).

    Matrices become `bits`-bit integers plus one float32 scale per row; vectors stay float32.
    """
    q = model.for_session(store, session, session)
    size = 0
    with torch.no_grad():
        for p in q.parameters():
            if p.ndim < 2:
                size += 4 * p.numel()
                continue
            flat = p.view(p.shape[0], -1)
            scale = flat.abs().amax(1, keepdim=True).clamp_min(1e-12) / (2 ** (bits - 1) - 1)
            flat.copy_((flat / scale).round() * scale)
            size += p.numel() * bits // 8 + 4 * p.shape[0]
    return q.eval(), size


def streaming(model: Decoder, session: str, store, trials, data_cfg: dict, chunk_ms: float) -> dict:
    """Run causal chunks on one CPU core and time each one."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        cpu = model.for_session(store, session, session).cpu().eval()
        bin_ms = store[session].bin_ms
        chunk = int(chunk_ms / bin_ms)
        times, audio_ms = [], 0.0
        for k, t in enumerate(trials):
            x = store.features(t)
            s = Streamer(cpu, session, data_cfg["smooth_std"])
            for i in range(0, len(x) - chunk + 1, chunk):
                a = time.perf_counter()
                s.push(x[i : i + chunk])
                if k:  # the first sentence is warm-up
                    times.append((time.perf_counter() - a) * 1000)
                    audio_ms += chunk_ms
        ms = np.array(times)
        return {
            "real_time_factor": ms.sum() / audio_ms,
            "compute_ms_p50": np.quantile(ms, 0.5),
            "compute_ms_p95": np.quantile(ms, 0.95),
            # Worst case: a spike at the start of a chunk waits for the whole chunk.
            "input_to_output_ms_p95": chunk_ms + np.quantile(ms, 0.95),
        }
    finally:
        torch.set_num_threads(threads)


def run(cfg: dict) -> None:
    store, plan = config.open_data(cfg)
    out = ResultWriter(
        config.results_dir(cfg) / "stress.csv",
        FIELDS,
        ["fold", "session", "seed", "test", "level", "robust"],
    )
    st, data, commit = cfg["stress"], cfg["data"], prereg.git_commit()
    fold, dev = fold_name(cfg), config.device(cfg)

    for seed in cfg["seeds"]:
        pretrained = load(config.run_dir(cfg, seed) / "pretrained.pt", dev)
        prior = prior_errors(pretrained, store, plan.monitor, cfg)
        for i, ev in enumerate(plan.evals):
            n = min(st["n"], len(ev.pool))
            trials = selection_order(st["selector"], pretrained, store, ev, cfg, seed, n, prior)
            k = store[ev.name].features_per_electrode
            n_elec = store[ev.name].n_channels // k

            def fit(corruption=None, ev=ev, trials=trials, seed=seed, pretrained=pretrained):
                return calibrate(pretrained, store, trials, ev.name, "adapter", cfg, seed,
                                 ev.previous, corruption)  # fmt: skip

            def add(test, level, model=None, corruption=None, robust=0, value="", on=ev,
                    ev=ev, seed=seed):  # fmt: skip
                row = dict(fold=fold, session=ev.name, seed=seed, test=test, level=level,
                           robust=robust, value=value, git_commit=commit)  # fmt: skip
                if out.has(**row):
                    return
                if model is not None:
                    s = metrics.per(
                        metrics.log_probs(model, store, on.test, data, corruption), on.test
                    )
                    row |= dict(per=round(s.rate, 5), edits=int(s.edits.sum()),
                                ref_len=int(s.lengths.sum()))  # fmt: skip
                out.add(row)

            model = fit()
            add("clean", 0, model)
            for frac in st["channel_dropout"]:
                c = Corruption(drop=frac, seed=seed, per_electrode=k)
                add("channel_dropout", frac, model, c)
                if st["robust_rerun"]:
                    other = Corruption(
                        drop=frac, seed=seed + 10_000, per_electrode=k, resample=True
                    )
                    add("channel_dropout", frac, fit(other), c, robust=1)
            for bits in st["feature_bits"]:
                c = Corruption(bits=bits)
                add("feature_bits", bits, model, c)
                if st["robust_rerun"]:
                    add("feature_bits", bits, fit(c), c, robust=1)

            std = np.concatenate([store.features(t) for t in trials]).std(0)
            ranked = rank_electrodes(model, ev.name, std, k)
            for budget in st["channel_budget"]:
                if budget < n_elec:
                    keep = np.concatenate([ranked[:budget] + j * n_elec for j in range(k)])
                    add("channel_budget", budget, model, Corruption(keep_channels=keep))

            small, size = quantise_weights(model, ev.name, store)
            add(
                "model_size", "float32", model, value=4 * sum(p.numel() for p in model.parameters())
            )
            add("model_size", "int8", small, value=size)

            later = [e for e in plan.evals[i + 1 :] if e.participant == ev.participant]
            for e in later[: st["drift_sessions"]]:
                days = date.fromisoformat(store[e.name].date) - date.fromisoformat(
                    store[ev.name].date
                )
                stale = model.for_session(store, e.name, ev.name)
                add("drift", e.name, stale, value=days.days, on=e)

            if not out.has(fold=fold, session=ev.name, seed=seed, test="streaming",
                           level="real_time_factor", robust=0):  # fmt: skip
                timed = streaming(model, ev.name, store, ev.test[:10], data, st["chunk_ms"])
                for name, v in timed.items():
                    add("streaming", name, value=round(float(v), 4))
            print(f"  {ev.name} seed {seed} stress tests done", flush=True)


def main() -> None:
    for cfg in config.folds(config.parse(__doc__.splitlines()[0])):
        run(cfg)


if __name__ == "__main__":
    main()
