"""Write splits/<dataset>.json. Refuses to change a committed manifest unless --force."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from calib_bci.data import Store
from calib_bci.data.splits import make_manifest, save_manifest

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("dataset")
ap.add_argument("--force", action="store_true")
args = ap.parse_args()

path = Path("splits") / f"{args.dataset}.json"
manifest = make_manifest(
    Store(Path("data/processed") / args.dataset), args.dataset, args.dataset == "podcast"
)
if path.exists() and not args.force and json.loads(path.read_text()) != manifest:
    sys.exit(f"{path} exists and differs from the data on disk. Use --force to overwrite it.")
save_manifest(manifest, path)
for person, parts in manifest["participants"].items():
    print(person, {k: len(v) for k, v in parts.items()})
for name, s in manifest["sessions"].items():
    if "pool" in s:
        print(f"  {name}: pool {len(s['pool'])}, test {len(s['test'])}, "
              f"dropped for overlap {s['dropped_for_overlap']}")  # fmt: skip
