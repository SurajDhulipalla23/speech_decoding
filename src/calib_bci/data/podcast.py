"""Podcast ECoG (ds005574): nine people listening to the same 30 minute story.

High-gamma power from the published derivatives is averaged into 20 ms bins. The word-timed
transcript is cut into sentence-like segments. Segment ids are shared across people because
they all heard the same audio; the split logic relies on that to keep the test part of the
story out of pretraining.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .phonemes import text_to_ids
from .store import SessionWriter

BIN_MS = 20
MAX_WORDS = 12
MIN_WORDS = 3
TAIL_S = 0.3  # keep the cortical response that follows the last word
NORM_FRACTION = 0.7  # z-score with the calibration part only, never the test part


def segment_transcript(rows: list[dict]) -> list[tuple[str, float, float]]:
    """Split at sentence punctuation, pauses over 0.7 s, or MAX_WORDS."""
    segments, cur = [], []

    def flush():
        if len(cur) >= MIN_WORDS:
            segments.append((" ".join(w["word"] for w in cur), cur[0]["start"], cur[-1]["end"]))
        cur.clear()

    for row in rows:
        w = dict(word=row["word"], start=float(row["start"]), end=float(row["end"]))
        if cur and w["start"] - cur[-1]["end"] > 0.7:
            flush()
        cur.append(w)
        if w["word"].rstrip("\"'").endswith((".", "?", "!")) or len(cur) >= MAX_WORDS:
            flush()
    flush()
    return segments


def convert(raw: Path, out: Path) -> list[str]:
    import mne

    with open(raw / "stimuli" / "podcast_transcript.csv", newline="") as f:
        segments = segment_transcript(list(csv.DictReader(f)))
    files = sorted(raw.glob("derivatives/ecogprep/sub-*/ieeg/*desc-highgamma_ieeg.fif"))
    if not files:
        raise FileNotFoundError(f"No high-gamma .fif files under {raw}")
    done = []
    for file in files:
        sub = file.name.split("_")[0]
        rec = mne.io.read_raw_fif(file, verbose="error")
        x, fs = rec.get_data(picks="data", reject_by_annotation=None).T, rec.info["sfreq"]
        n_bins = int(len(x) / fs * 1000 / BIN_MS)
        edges = np.round(np.arange(n_bins) * BIN_MS / 1000 * fs).astype(int)
        counts = np.diff(np.append(edges, len(x)))[:, None]
        x = np.add.reduceat(np.nan_to_num(x), edges) / counts
        ref = x[: int(NORM_FRACTION * len(x))]
        x = np.clip((x - ref.mean(0)) / (ref.std(0) + 1e-12), -10, 10)
        w = SessionWriter(out, f"podcast.{sub}", sub, "1970-01-01", bin_ms=BIN_MS)
        for i, (text, start, end) in enumerate(segments):
            a, b = int(start * 1000 / BIN_MS), int((end + TAIL_S) * 1000 / BIN_MS)
            if b <= len(x) and text_to_ids(text):
                w.add(f"seg-{i:04d}", text, text_to_ids(text), x[a:b])
        w.close()
        done.append(f"podcast.{sub}")
    return done
