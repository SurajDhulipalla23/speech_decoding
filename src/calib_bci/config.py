"""YAML configs with single inheritance through a `base:` key, and run bookkeeping."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml

from . import prereg
from .data.splits import Plan, load_plan
from .data.store import Store


def _merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load(path: str | Path) -> dict:
    path = Path(path)
    cfg = yaml.safe_load(path.read_text()) or {}
    if base := cfg.pop("base", None):
        cfg = _merge(load(path.parent / base), cfg)
    return cfg


def parse(description: str) -> dict:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", help="override the config's seed list")
    ap.add_argument("--heldout-participant")
    args = ap.parse_args()
    cfg = load(args.config)
    if args.seeds:
        cfg["seeds"] = args.seeds
    if args.heldout_participant:
        cfg["heldout_participant"] = args.heldout_participant
    return cfg


def folds(cfg: dict) -> list[dict]:
    """One config per held-out person, or the config itself for held-out sessions."""
    who = cfg.get("heldout_participant")
    if cfg.get("protocol") != "heldout_person":
        return [cfg]
    if who == "all":
        people = [p for m in cfg["data"]["manifests"]
                  for p in json.loads(Path(m).read_text())["participants"]]  # fmt: skip
    else:
        people = who if isinstance(who, list) else [who]
    return [cfg | {"heldout_participant": p} for p in people]


def open_data(cfg: dict) -> tuple[Store, Plan]:
    """Load data. Final-stage plans are refused until the preregistration is frozen.

    Synthetic data is exempt: it carries no evidence, and CI needs to exercise this path.
    """
    if cfg["stage"] == "final" and not cfg.get("synthetic"):
        prereg.require_frozen()
    store = Store(*cfg["data"]["roots"])
    plan = load_plan(
        store,
        cfg["data"]["manifests"],
        stage=cfg["stage"],
        protocol=cfg.get("protocol", "heldout_session"),
        heldout_participant=cfg.get("heldout_participant"),
        pretrain_fraction=cfg["pretrain"].get("session_fraction", 1.0),
    )
    return store, plan


def run_dir(cfg: dict, seed: int) -> Path:
    fold = cfg.get("heldout_participant") or "sessions"
    d = Path(cfg.get("runs_dir", "runs")) / cfg["name"] / cfg["stage"] / fold / f"seed{seed}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def log_run(d: Path, cfg: dict, seed: int, step: str) -> None:
    (d / f"{step}.json").write_text(
        json.dumps({"seed": seed, "git_commit": prereg.git_commit(), "config": cfg}, indent=1)
    )


def results_dir(cfg: dict) -> Path:
    d = Path(cfg.get("results_dir", "results")) / cfg["name"] / cfg["stage"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002
    torch.manual_seed(seed)


def device(cfg: dict) -> torch.device:
    want = cfg.get("device", "auto")
    if want != "auto":
        return torch.device(want)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
