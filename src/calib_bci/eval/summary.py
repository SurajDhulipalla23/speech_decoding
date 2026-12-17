"""Turn calibration.csv and stress.csv into curves, paired tests and hypothesis verdicts.

python -m calib_bci.eval.summary --config configs/synthetic.yaml
"""

from __future__ import annotations

import csv
import itertools
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from .. import config, prereg


def read_rows(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("n", "minutes", "per", "edits", "ref_len", "wer", "value"):
            if k in r:
                r[k] = float(r[k]) if r[k] not in ("", None) else math.nan
    return rows


def write_rows(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys() if rows else ["empty"])
        w.writeheader()
        w.writerows(rows)


def pooled(rows: list[dict], n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Error rate with a bootstrap interval that resamples sessions, then seeds within them."""
    by: dict[str, list] = defaultdict(list)
    for r in rows:
        by[r["fold"] + r["session"]].append((r["edits"], r["ref_len"]))
    groups = [np.array(v) for v in by.values()]
    point = sum(g[:, 0].sum() for g in groups) / sum(g[:, 1].sum() for g in groups)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        e = t = 0.0
        for i in rng.integers(0, len(groups), len(groups)):
            g = groups[i][rng.integers(0, len(groups[i]), len(groups[i]))]
            e, t = e + g[:, 0].sum(), t + g[:, 1].sum()
        draws.append(e / t)
    return point, *np.quantile(draws, [0.025, 0.975])


def n_to_target(curve: dict[float, float], target: float) -> float:
    """Sentences needed to reach `target`, interpolated linearly in log N.

    The sweep doubles N at each step, so without interpolation the smallest visible saving
    would be 50% and a 25% threshold could not be tested. Returns inf if never reached.
    """
    pts = sorted(curve.items())
    for i, (n, e) in enumerate(pts):
        if e <= target:
            if i == 0:
                return n
            n0, e0 = pts[i - 1]
            f = (e0 - target) / (e0 - e)
            return math.exp(math.log(n0) + f * (math.log(n) - math.log(n0)))
    return math.inf


def saving(active: dict[float, float], rand: dict[float, float], target: float) -> float | None:
    """Fraction of calibration data saved by `active`, or None if neither reaches the target.

    When only one side reaches it, the other is credited with its largest tested amount. That
    understates the true gap, but dropping such sessions would bias the average.
    """
    a, r = n_to_target(active, target), n_to_target(rand, target)
    if math.isinf(a) and math.isinf(r):
        return None
    return 1 - min(a, max(active)) / min(r, max(rand))


def selector_differences(rows: list[dict]) -> list[dict]:
    """PER minus random at each N, paired by session."""
    by = session_curves(rows)
    out = []
    for cond in sorted(by):
        if not cond.startswith("adapter_") or cond in ("adapter_random", "adapter_lora"):
            continue
        for n in sorted({n for c in by[cond].values() for n in c}):
            d = [c[n] - by["adapter_random"][s][n] for s, c in by[cond].items()
                 if n in c and n in by["adapter_random"].get(s, {})]  # fmt: skip
            if d:
                lo, hi = paired_ci(d)
                out.append(dict(selector=cond.removeprefix("adapter_"), n=int(n),
                                diff=round(float(np.mean(d)), 4), lo=round(lo, 4),
                                hi=round(hi, 4), sessions=len(d)))  # fmt: skip
    return out


def sign_flip_p(diffs: np.ndarray) -> float:
    """Two-sided paired permutation test on the mean. Exact up to 16 pairs."""
    diffs = np.asarray(diffs, float)
    obs = abs(diffs.mean())
    if len(diffs) <= 16:
        signs = np.array(list(itertools.product([1, -1], repeat=len(diffs))))
    else:
        signs = np.random.default_rng(0).choice([1, -1], (20_000, len(diffs)))
    return float((np.abs((signs * diffs).mean(1)) >= obs - 1e-12).mean())


def paired_ci(diffs: np.ndarray, seed: int = 0) -> tuple[float, float]:
    d = np.asarray(diffs, float)
    idx = np.random.default_rng(seed).integers(0, len(d), (5000, len(d)))
    lo, hi = np.quantile(d[idx].mean(1), [0.025, 0.975])
    return float(lo), float(hi)


def curves(rows: list[dict]) -> list[dict]:
    """Pooled curve per condition. Each N uses only sessions whose pool is that large."""
    groups = defaultdict(list)
    for r in rows:
        n = -1 if r["condition"] == "full_history" else r["n"]  # pool sizes differ by session
        groups[r["condition"], n].append(r)
    out = []
    for (cond, n), rs in sorted(groups.items()):
        per, lo, hi = pooled(rs)
        wers = [r["wer"] for r in rs if not math.isnan(r["wer"])]
        out.append(dict(
            condition=cond, n="all" if n < 0 else int(n),
            minutes=round(float(np.mean([r["minutes"] for r in rs])), 3),
            per=round(per, 4), lo=round(lo, 4), hi=round(hi, 4),
            wer=round(float(np.mean(wers)), 4) if wers else "",
            sessions=len({r["fold"] + r["session"] for r in rs}),
            seeds=len({r["seed"] for r in rs}),
        ))  # fmt: skip
    return out


def session_curves(rows: list[dict], x: str = "n") -> dict:
    """{condition: {session: {x: PER}}}, averaged over seeds."""
    acc = defaultdict(list)
    for r in rows:
        acc[r["condition"], r["fold"] + "/" + r["session"], r["n"]].append((r[x], r["per"]))
    out: dict = defaultdict(lambda: defaultdict(dict))
    for (cond, sess, _), v in acc.items():
        mx, mp = np.mean(v, axis=0)
        out[cond][sess][float(mx)] = float(mp)
    return out


def compare_selectors(rows: list[dict], ratio: float) -> list[dict]:
    """Each selector against random, paired by session.

    The last grid point is left out of the area when it uses the whole pool: every selector
    has then chosen the same sentences.
    """
    by_n, by_min = session_curves(rows), session_curves(rows, "minutes")
    pool = {r["fold"] + "/" + r["session"]: float(r["pool_size"]) for r in rows}
    ceiling = by_n["full_history"]
    rand = by_n["adapter_random"]
    out = []
    for cond in sorted(by_n):
        if not cond.startswith("adapter_") or cond in ("adapter_random", "adapter_lora"):
            continue
        sessions = [s for s in by_n[cond] if s in rand]
        auc, saved, saved_min = [], [], []
        for s in sessions:
            ns = [n for n in by_n[cond][s] if n in rand[s] and n < pool[s]]
            if ns:
                auc.append(np.mean([by_n[cond][s][n] - rand[s][n] for n in ns]))
            if s in ceiling:
                target = ratio * next(iter(ceiling[s].values()))
                for c, acc in ((by_n, saved), (by_min, saved_min)):
                    v = saving(c[cond][s], c["adapter_random"][s], target)
                    if v is not None:
                        acc.append(v)
        row = dict(selector=cond.removeprefix("adapter_"), sessions=len(auc))
        if auc:
            lo, hi = paired_ci(auc)
            row |= dict(auc_diff=round(float(np.mean(auc)), 4), auc_lo=round(lo, 4),
                        auc_hi=round(hi, 4), p=round(sign_flip_p(auc), 4))  # fmt: skip
        else:
            row |= dict(auc_diff="", auc_lo="", auc_hi="", p="")
        for name, v in (("sentences", saved), ("minutes", saved_min)):
            lo, hi = paired_ci(v) if v else (math.nan, math.nan)
            row |= {f"{name}_saved": round(float(np.mean(v)), 4) if v else "",
                    f"{name}_saved_lo": round(lo, 4) if v else "",
                    f"{name}_saved_hi": round(hi, 4) if v else ""}  # fmt: skip
        row["sessions_reaching_target"] = len(saved)
        out.append(row)
    return out


def _verdict(lo: float, hi: float, threshold: float, smaller_is_better: bool) -> str:
    """Supported or not only when the whole interval falls on one side of the threshold."""
    if math.isnan(lo) or math.isnan(hi):
        return "inconclusive"
    if not smaller_is_better:
        lo, hi, threshold = -hi, -lo, -threshold
    if hi <= threshold:
        return "supported"
    return "not supported" if lo > threshold else "inconclusive"


def verdicts(rows: list[dict], stress: list[dict], selectors: list[dict], t: dict) -> list[dict]:
    out = []
    # RQ1: error at `rq1_minutes`, interpolated per session, relative to the ceiling.
    by_min, ceiling = session_curves(rows, "minutes"), session_curves(rows)["full_history"]
    ratios = []
    for s, curve in by_min["adapter_random"].items():
        xs = sorted(curve)
        top = next(iter(ceiling[s].values()), 0) if s in ceiling else 0
        if top > 0 and xs[0] <= t["rq1_minutes"] <= xs[-1]:
            per = np.interp(math.log(t["rq1_minutes"]), np.log(xs), [curve[x] for x in xs])
            ratios.append(per / top)
    lo, hi = paired_ci(ratios) if ratios else (math.nan, math.nan)
    out.append(dict(
        id="RQ1", measure=f"PER at {t['rq1_minutes']} min / full-history PER",
        estimate=round(float(np.mean(ratios)), 4) if ratios else "", lo=lo, hi=hi,
        threshold=t["rq1_max_ratio"], sessions=len(ratios),
        verdict=_verdict(lo, hi, t["rq1_max_ratio"], True),
    ))  # fmt: skip

    # RQ2: the one selector named in the preregistration, so there is no picking afterwards.
    row = next((r for r in selectors if r["selector"] == t["rq2_selector"]), None)
    ok = row and row["sentences_saved"] != ""
    lo, hi = (row["sentences_saved_lo"], row["sentences_saved_hi"]) if ok else (math.nan, math.nan)
    out.append(dict(
        id="RQ2", measure=f"sentences saved by {t['rq2_selector']} vs random",
        estimate=row["sentences_saved"] if ok else "", lo=lo, hi=hi,
        threshold=t["rq2_min_saving"], sessions=row["sessions_reaching_target"] if row else 0,
        verdict=_verdict(lo, hi, t["rq2_min_saving"], False),
    ))  # fmt: skip

    # RQ3: both stressors must stay under the limit.
    clean = {(r["fold"], r["session"], r["seed"]): r["per"] for r in stress if r["test"] == "clean"}
    for test, level in (
        ("channel_dropout", t["rq3_channel_dropout"]),
        ("feature_bits", t["rq3_bits"]),
    ):
        inc = defaultdict(list)
        for r in stress:
            if r["test"] == test and float(r["level"]) == level and r["robust"] == "0":
                base = clean[r["fold"], r["session"], r["seed"]]
                if base > 0:
                    inc[r["fold"], r["session"]].append(r["per"] / base - 1)
        v = [np.mean(x) for x in inc.values()]
        lo, hi = paired_ci(v) if v else (math.nan, math.nan)
        out.append(dict(
            id="RQ3", measure=f"relative PER increase, {test}={level}",
            estimate=round(float(np.mean(v)), 4) if v else "", lo=lo, hi=hi,
            threshold=t["rq3_max_increase"], sessions=len(v),
            verdict=_verdict(lo, hi, t["rq3_max_increase"], True),
        ))  # fmt: skip
    for r in out:
        r["lo"], r["hi"] = (("" if math.isnan(x) else round(x, 4)) for x in (r["lo"], r["hi"]))
    return out


def stress_table(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for r in rows:
        if r["test"] == "drift":
            days = r["value"]
            level = next(b for b in ("<=7", "8-30", "31-120", ">120")
                         if days <= {"<=7": 7, "8-30": 30, "31-120": 120}.get(b, math.inf))  # fmt: skip
        else:
            level = r["level"]
        groups[r["test"], level, r["robust"]].append(r)
    out = []
    for (test, level, robust), rs in groups.items():
        row = dict(test=test, level=level, robust=robust, per="", lo="", hi="", value="",
                   rows=len(rs))  # fmt: skip
        scored = [r for r in rs if not math.isnan(r["per"])]
        if scored:
            row["per"], row["lo"], row["hi"] = (round(x, 4) for x in pooled(scored))
        vals = [r["value"] for r in rs if not math.isnan(r["value"])]
        if vals:
            row["value"] = round(float(np.mean(vals)), 4)
        out.append(row)
    return out


def main() -> None:
    cfg = config.parse(__doc__.splitlines()[0])
    d, t = config.results_dir(cfg), prereg.read()["thresholds"]
    rows = read_rows(d / "calibration.csv")
    stress = read_rows(d / "stress.csv") if (d / "stress.csv").exists() else []
    sel = compare_selectors(rows, t["rq1_max_ratio"])
    write_rows(d / "curves.csv", curves(rows))
    write_rows(d / "selectors.csv", sel)
    write_rows(d / "selector_curves.csv", selector_differences(rows))
    write_rows(d / "stress_summary.csv", stress_table(stress))
    v = verdicts(rows, stress, sel, t)
    for r in v:
        r["evidence"] = "none (synthetic data)" if cfg.get("synthetic") else cfg["stage"]
    write_rows(d / "verdicts.csv", v)
    for r in v:
        print(f"{r['id']}: {r['measure']} = {r['estimate']} [{r['lo']}, {r['hi']}], "
              f"threshold {r['threshold']} -> {r['verdict']} (evidence: {r['evidence']})")  # fmt: skip


if __name__ == "__main__":
    main()
