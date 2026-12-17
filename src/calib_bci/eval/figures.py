"""Every figure, drawn only from CSVs under results/.

python -m calib_bci.eval.figures            # all results found
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
# Fixed colour per condition, so a condition looks the same in every figure.
STYLE = {
    "adapter_random": ("#257de0", "Pretrained, random"),
    "from_scratch": ("#f47230", "From scratch"),
    "naive_finetune": ("#00b894", "Naive fine-tune"),
    "active": ("#6a4ce2", "Pretrained, active"),
}
SELECTOR_STYLE = {
    "random": ("#257de0", "Random"),
    "coverage": ("#f47230", "Phoneme coverage"),
    "uncertainty": ("#6a4ce2", "Uncertainty-weighted"),
    "info_gain": ("#00b894", "Information gain"),
    "longest": ("#ee7fac", "Longest first (control)"),
}


def rows(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def axes(xlabel: str, ylabel: str, title: str, size=(7.2, 4.4)):
    fig, ax = plt.subplots(figsize=size, facecolor="white")
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.set_title(title, loc="left", color=INK, fontsize=11, pad=12)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    return fig, ax


def finish(fig, ax, out: Path, synthetic: bool) -> None:
    if synthetic:
        ax.text(0.5, 0.5, "SYNTHETIC DATA", transform=ax.transAxes, ha="center", va="center",
                fontsize=30, color="#000000", alpha=0.07, rotation=20, weight="bold")  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(out)


def _line(ax, rs, color, label):
    rs = sorted(rs, key=lambda r: float(r["minutes"]))
    x = [float(r["minutes"]) for r in rs]
    ax.fill_between(x, [100 * float(r["lo"]) for r in rs], [100 * float(r["hi"]) for r in rs],
                    color=color, alpha=0.12, lw=0)  # fmt: skip
    ax.plot(x, [100 * float(r["per"]) for r in rs], color=color, lw=2, marker="o", ms=6,
            mec="white", mew=1.2, label=label)  # fmt: skip


def _log_minutes(ax, rs):
    """Log x axis labelled in minutes."""
    ax.set_xscale("log")
    lo, hi = min(float(r["minutes"]) for r in rs), max(float(r["minutes"]) for r in rs)
    ticks = [t for t in (0.2, 0.5, 1, 2, 5, 10, 20, 40) if lo * 0.8 <= t <= hi * 1.2]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()


def _references(ax, curves):
    for cond, label in (("full_history", "Full history (ceiling)"), ("zero_shot", "Zero-shot")):
        r = next((c for c in curves if c["condition"] == cond), None)
        if r:
            y = 100 * float(r["per"])
            style = "--" if cond == "full_history" else ":"
            ax.axhline(y, color=INK, lw=1.2, ls=style, label=label)


def calibration(d: Path, out: Path, synthetic: bool, selector: str) -> None:
    curves = rows(d / "curves.csv")
    fig, ax = axes("Minutes of calibration data", "Phoneme error rate (%)",
                   "Error rate against calibration time")  # fmt: skip
    used = []
    for cond in ("from_scratch", "naive_finetune", "adapter_random", f"adapter_{selector}"):
        rs = [r for r in curves if r["condition"] == cond]
        if rs:
            _line(ax, rs, *STYLE["active" if cond == f"adapter_{selector}" else cond])
            used += rs
    _references(ax, curves)
    _log_minutes(ax, used)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, labelcolor=INK, fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1))
    finish(fig, ax, out / "calibration_curve.png", synthetic)


def selectors(d: Path, out: Path, synthetic: bool) -> None:
    table = [r for r in rows(d / "selector_curves.csv") if r.get("selector")]
    if not table:
        return
    fig, ax = axes("Sentences of calibration data", "PER minus random selection (points)",
                   "Effect of sentence choice, with 95% paired intervals")  # fmt: skip
    ns = sorted({int(r["n"]) for r in table})
    names = [k for k in SELECTOR_STYLE if any(r["selector"] == k for r in table)]
    for j, name in enumerate(names):
        color, label = SELECTOR_STYLE[name]
        rs = sorted((r for r in table if r["selector"] == name), key=lambda r: int(r["n"]))
        x = [ns.index(int(r["n"])) + 0.13 * (j - (len(names) - 1) / 2) for r in rs]
        y = [100 * float(r["diff"]) for r in rs]
        err = [[v - 100 * float(r["lo"]) for v, r in zip(y, rs)],
               [100 * float(r["hi"]) - v for v, r in zip(y, rs)]]  # fmt: skip
        ax.errorbar(x, y, yerr=err, color=color, ls="none", elinewidth=1.4, marker="o", ms=7,
                    mec="white", label=label)  # fmt: skip
    ax.axhline(0, color=SELECTOR_STYLE["random"][0], lw=1.5, ls="--", label="Random (reference)")
    ax.set_xticks(range(len(ns)), [str(n) for n in ns])
    ax.legend(frameon=False, labelcolor=INK, fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1))
    finish(fig, ax, out / "selectors.png", synthetic)


def stress(d: Path, out: Path, synthetic: bool) -> None:
    table = [r for r in rows(d / "stress_summary.csv") if r.get("per")]
    clean = next((float(r["per"]) for r in table if r["test"] == "clean"), None)
    panels = {
        "channel_dropout": ("Channels dropped (%)", lambda v: f"{100 * float(v):g}", False),
        "feature_bits": ("Bits per input sample", lambda v: v, True),
        "channel_budget": ("Electrodes kept", lambda v: v, True),
        "drift": ("Days since calibration", lambda v: v, False),
    }
    for test, (xlabel, fmt, descending) in panels.items():
        rs = [r for r in table if r["test"] == test]
        if not rs or clean is None:
            continue
        if test == "drift":
            levels = [
                b for b in ("<=7", "8-30", "31-120", ">120") if any(r["level"] == b for r in rs)
            ]
        else:
            levels = sorted({r["level"] for r in rs}, key=float, reverse=descending)
        fig, ax = axes(xlabel, "Phoneme error rate (%)", f"Stress test: {test.replace('_', ' ')}",
                       (5.6, 3.6))  # fmt: skip
        for robust, color, label in (("0", "#257de0", "Calibrated on clean data"),
                                     ("1", "#f47230", "Corruption also in calibration")):  # fmt: skip
            pts = {r["level"]: r for r in rs if r["robust"] == robust}
            xs = [i for i, v in enumerate(levels) if v in pts]
            if not xs:
                continue
            y = [100 * float(pts[levels[i]]["per"]) for i in xs]
            lo = [a - 100 * float(pts[levels[i]]["lo"]) for a, i in zip(y, xs)]
            hi = [100 * float(pts[levels[i]]["hi"]) - a for a, i in zip(y, xs)]
            ax.errorbar([x + (0.06 if robust == "1" else -0.06) for x in xs], y, yerr=[lo, hi],
                        color=color, lw=2, elinewidth=1.2, marker="o", ms=7, mec="white",
                        label=label)  # fmt: skip
        ax.axhline(100 * clean, color=INK, lw=1.2, ls="--", label="No corruption")
        ax.set_xticks(range(len(levels)), [fmt(v) for v in levels])
        ax.set_ylim(bottom=0)
        ax.legend(
            frameon=False, labelcolor=INK, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1)
        )
        finish(fig, ax, out / f"stress_{test}.png", synthetic)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default="results", type=Path)
    ap.add_argument("--out", default="paper/figures", type=Path)
    ap.add_argument("--selector", default="uncertainty", help="active selector to plot")
    args = ap.parse_args()
    found = sorted(args.results.glob("*/*/curves.csv"))
    if not found:
        raise SystemExit(f"No curves.csv under {args.results}. Run `make summary` first.")
    for f in found:
        d = f.parent
        out = args.out / d.parent.name / d.name
        synthetic = any("synthetic" in r["evidence"] for r in rows(d / "verdicts.csv"))
        calibration(d, out, synthetic, args.selector)
        selectors(d, out, synthetic)
        if (d / "stress_summary.csv").exists():
            stress(d, out, synthetic)


if __name__ == "__main__":
    main()
