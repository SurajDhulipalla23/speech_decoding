"""Brain-to-Text '24 (participant T12): .mat files, area 6v, 256 features in 20 ms bins.

Feature choice and block-wise z-scoring follow the released preprocessing notebook
(cffan/neural_seq_decoder, notebooks/formatCompetitionData.ipynb). `train` and `test` are
labelled; `competitionHoldOut` is not and is skipped.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.io

from .phonemes import text_to_ids
from .store import SessionWriter


def convert(raw: Path, out: Path) -> list[str]:
    root = next((p for p in [raw / "competitionData", raw] if (p / "train").is_dir()), None)
    if root is None:
        raise FileNotFoundError(f"No competitionData/train folder under {raw}")
    done = []
    for train_file in sorted((root / "train").glob("t12.*.mat")):
        rows = []
        for split in ("train", "test"):
            file = root / split / train_file.name
            if not file.exists():
                continue
            mat = scipy.io.loadmat(file)
            blocks = np.atleast_1d(np.squeeze(mat["blockIdx"])).astype(int)
            feats = [
                np.concatenate([mat["tx1"][0, i][:, :128], mat["spikePow"][0, i][:, :128]], 1)
                for i in range(len(blocks))
            ]
            for b in np.unique(blocks):
                idx = np.flatnonzero(blocks == b)
                joined = np.concatenate([feats[i] for i in idx])
                mean, std = joined.mean(0), joined.std(0)
                for i in idx:
                    feats[i] = (feats[i] - mean) / (std + 1e-8)
            for i, b in enumerate(blocks):
                rows.append((int(b), i, split, str(mat["sentenceText"][i]).strip(), feats[i]))
        rows.sort(key=lambda r: r[:2])
        name = train_file.stem
        date = name.split(".", 1)[1].replace(".", "-")
        w = SessionWriter(out, name, "t12", date, bin_ms=20, features_per_electrode=2)
        for block, i, split, text, x in rows:
            w.add(f"{split}-{block}-{i}", text, text_to_ids(text), x, block)
        w.close()
        done.append(name)
    return done
