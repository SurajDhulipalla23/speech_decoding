"""Convert raw downloads in data/raw/<dataset> to the common format in data/processed."""

from __future__ import annotations

import argparse
from pathlib import Path

from calib_bci.data import CONVERTERS, convert
from calib_bci.data.synthetic import generate

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("dataset", choices=[*CONVERTERS, "inner_speech", "synthetic"])
name = ap.parse_args().dataset
out = Path("data/processed") / name
sessions = generate(out) if name == "synthetic" else convert(name, Path("data/raw") / name, out)
print(f"{name}: {len(sessions)} sessions -> {out}")
