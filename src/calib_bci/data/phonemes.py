"""Phoneme inventory, text normalisation and text-to-phoneme conversion.

Class ids match the released Brain-to-Text '25 labels: 0 = CTC blank, 1-39 = ARPABET
phonemes, 40 = word boundary (SIL). Every word is followed by one SIL.
"""

from __future__ import annotations

import re
from functools import lru_cache

PHONES = [
    "AA", "AE", "AH", "AO", "AW", "AY", "B", "CH", "D", "DH", "EH", "ER", "EY", "F", "G",
    "HH", "IH", "IY", "JH", "K", "L", "M", "N", "NG", "OW", "OY", "P", "R", "S", "SH",
    "T", "TH", "UH", "UW", "V", "W", "Y", "Z", "ZH",
]  # fmt: skip
BLANK = 0
PHONE_TO_ID = {p: i + 1 for i, p in enumerate(PHONES)}
SIL = len(PHONES) + 1
N_CLASSES = SIL + 1
ID_TO_PHONE = {BLANK: "_", SIL: "|", **{i: p for p, i in PHONE_TO_ID.items()}}

# Fallback letter-to-sound rules for words missing from CMUdict (names, typos).
_LETTER_RULES = [
    ("tch", "CH"), ("sch", "SH"), ("igh", "AY"), ("ch", "CH"), ("sh", "SH"), ("th", "TH"),
    ("ph", "F"), ("ng", "NG"), ("ck", "K"), ("qu", "K W"), ("wh", "W"), ("ee", "IY"),
    ("ea", "IY"), ("oo", "UW"), ("ou", "AW"), ("ow", "OW"), ("ai", "EY"), ("ay", "EY"),
    ("oy", "OY"), ("oi", "OY"), ("a", "AE"), ("b", "B"), ("c", "K"), ("d", "D"), ("e", "EH"),
    ("f", "F"), ("g", "G"), ("h", "HH"), ("i", "IH"), ("j", "JH"), ("k", "K"), ("l", "L"),
    ("m", "M"), ("n", "N"), ("o", "AA"), ("p", "P"), ("q", "K"), ("r", "R"), ("s", "S"),
    ("t", "T"), ("u", "AH"), ("v", "V"), ("w", "W"), ("x", "K S"), ("y", "IY"), ("z", "Z"),
]  # fmt: skip


def normalise_text(text: str) -> str:
    """Lowercase, keep letters and apostrophes. This is the key used for overlap checks."""
    text = text.lower().replace("’", "'").replace("-", " ")
    return " ".join(re.sub(r"[^a-z' ]", "", text).split())


@lru_cache(maxsize=1)
def _cmu() -> dict[str, list[list[str]]]:
    import cmudict

    return cmudict.dict()


@lru_cache(maxsize=200_000)
def word_to_phones(word: str) -> tuple[str, ...]:
    cmu = _cmu()
    entry = cmu.get(word) or cmu.get(word.strip("'"))
    if entry:
        return tuple(re.sub(r"\d", "", p) for p in entry[0])
    if word.endswith("'s") and cmu.get(word[:-2]):
        return (*word_to_phones(word[:-2]), "Z")
    phones: list[str] = []
    rest = word.replace("'", "")
    while rest:
        for letters, sound in _LETTER_RULES:
            if rest.startswith(letters):
                phones += sound.split()
                rest = rest[len(letters) :]
                break
        else:
            rest = rest[1:]
    return tuple(phones)


def word_to_ids(word: str) -> tuple[int, ...]:
    return tuple(PHONE_TO_ID[p] for p in word_to_phones(word))


def text_to_ids(text: str) -> list[int]:
    ids: list[int] = []
    for word in normalise_text(text).split():
        ids += [*word_to_ids(word), SIL]
    return ids


def lexicon_words() -> list[str]:
    """CMUdict words usable as a decoding lexicon (independent of any dataset)."""
    return [w for w in _cmu() if re.fullmatch(r"[a-z']+", w)]
