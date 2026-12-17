"""Dataset converters. Each turns a raw download into the common session store."""

from pathlib import Path

from . import b2t24, b2t25, podcast
from .store import Session, SessionWriter, Store, Trial

CONVERTERS = {"b2t24": b2t24.convert, "b2t25": b2t25.convert, "podcast": podcast.convert}


def convert(dataset: str, raw: Path, out: Path) -> list[str]:
    if dataset == "inner_speech":
        raise NotImplementedError(
            "The inner-speech loader is not written: the field layout of sentenceData.zip is "
            "documented only in the Dryad README, which needs a signed-in download. Read that "
            "README, then add src/calib_bci/data/inner_speech.py."
        )
    return CONVERTERS[dataset](raw, out)


__all__ = ["Session", "SessionWriter", "Store", "Trial", "convert"]
