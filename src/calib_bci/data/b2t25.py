"""Brain-to-Text '25 (participant T15): hdf5 files, 512 features in 20 ms bins.

Field names follow the loader released with the dataset
(Neuroprosthetics-Lab/nejm-brain-to-text, model_training/evaluate_model_helpers.py).
The official test split has no labels and is skipped.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from .store import SessionWriter


def convert(raw: Path, out: Path) -> list[str]:
    root = next((p for p in [raw / "hdf5_data_final", raw] if any(p.glob("t15.*"))), None)
    if root is None:
        raise FileNotFoundError(f"No t15.* session folders under {raw}")
    done = []
    for folder in sorted(root.glob("t15.*")):
        rows = []
        for split in ("train", "val"):
            file = folder / f"data_{split}.hdf5"
            if not file.exists():
                continue
            with h5py.File(file, "r") as f:
                for key in f:
                    g = f[key]
                    n = int(g.attrs["n_time_steps"])
                    ids = g["seq_class_ids"][: int(g.attrs["seq_len"])]
                    text = g.attrs["sentence_label"]
                    text = text.decode() if isinstance(text, bytes) else str(text)
                    rows.append((int(g.attrs["block_num"]), int(g.attrs["trial_num"]), split,
                                 text, ids.astype(int), g["input_features"][:n]))  # fmt: skip
        if not rows:
            continue
        rows.sort(key=lambda r: r[:2])
        date = folder.name.split(".", 1)[1].replace(".", "-")
        # The released features are already z-scored, and the released baseline applies no
        # further normalisation, so neither do we.
        w = SessionWriter(out, folder.name, "t15", date, bin_ms=20, features_per_electrode=2)
        for block, trial, split, text, ids, x in rows:
            w.add(f"{split}-{block}-{trial}", text, ids, np.asarray(x), block)
        w.close()
        done.append(folder.name)
    return done
