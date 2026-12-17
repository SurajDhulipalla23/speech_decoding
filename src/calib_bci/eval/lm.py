"""A fixed word trigram model and a lexicon-constrained CTC beam search.

The model is trained once on training-session text and used unchanged in every condition.
It is far smaller than the OpenWebText models behind published word error rates, so WER from
this module compares conditions with each other, not with the literature.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np

from ..data.phonemes import BLANK, SIL, lexicon_words, normalise_text, word_to_ids

BOS = "<s>"


class TrigramLM:
    """Interpolated Witten-Bell trigram over a closed vocabulary."""

    def __init__(self, sentences: list[str], extra_vocab: list[str] = ()):
        self.counts = [Counter(), Counter(), Counter()]
        self.context = [Counter(), Counter(), Counter()]
        self.types = [defaultdict(set), defaultdict(set), defaultdict(set)]
        seen = set()
        for s in sentences:
            words = [BOS, BOS, *normalise_text(s).split()]
            for i in range(2, len(words)):
                seen.add(words[i])
                for n in range(3):
                    ctx = tuple(words[i - n : i])
                    self.counts[n][(*ctx, words[i])] += 1
                    self.context[n][ctx] += 1
                    self.types[n][ctx].add(words[i])
        self.vocab = sorted(seen | set(extra_vocab))
        self.logp = lru_cache(maxsize=1_000_000)(self._logp)

    def prob(self, word: str, ctx: tuple[str, ...]) -> float:
        p = 1 / len(self.vocab)
        for n in range(len(ctx) + 1):
            c = ctx[len(ctx) - n :]
            total, types = self.context[n][c], len(self.types[n].get(c, ()))
            if total:
                p = (self.counts[n][(*c, word)] + types * p) / (total + types)
        return p

    def _logp(self, word: str, ctx: tuple[str, ...]) -> float:
        return math.log(self.prob(word, ctx))


class Lexicon:
    def __init__(self, words: list[str]):
        self.children: list[dict[int, int]] = [{}]
        self.words: list[list[str]] = [[]]
        for w in words:
            ids = word_to_ids(w)
            if not ids:
                continue
            node = 0
            for p in ids:
                if p not in self.children[node]:
                    self.children[node][p] = len(self.children)
                    self.children.append({})
                    self.words.append([])
                node = self.children[node][p]
            self.words[node].append(w)


def _add(a: float, b: float) -> float:
    if a < b:
        a, b = b, a
    return a if b == -math.inf else a + math.log1p(math.exp(b - a))


class BeamDecoder:
    """Each word is its phonemes followed by SIL. The LM score is added when SIL is emitted."""

    def __init__(self, lm: TrigramLM, beam=40, lm_weight=0.8, word_bonus=0.5, token_floor=-9.0):
        self.lm, self.lex = lm, Lexicon(lm.vocab)
        self.beam, self.lm_weight, self.bonus, self.floor = beam, lm_weight, word_bonus, token_floor

    def decode(self, logp: np.ndarray) -> str:
        inf = -math.inf
        # key: (words, trie node, last emitted label); value: [log P blank, log P label, LM]
        beams = {((), 0, BLANK): [0.0, inf, 0.0]}
        for row in logp:
            new: dict[tuple, list[float]] = {}
            row = row.tolist()

            def push(key, slot, val, lm, new=new):
                e = new.setdefault(key, [inf, inf, lm])
                e[slot] = _add(e[slot], val)

            for (words, node, last), (pb, pl, lm) in beams.items():
                total = _add(pb, pl)
                push((words, node, last), 0, total + row[BLANK], lm)
                if last != BLANK:
                    push((words, node, last), 1, pl + row[last], lm)
                for p, child in self.lex.children[node].items():
                    if row[p] > self.floor:
                        src = pb if p == last else total
                        push((words, child, p), 1, src + row[p], lm)
                if row[SIL] > self.floor and self.lex.words[node]:
                    for w in self.lex.words[node]:
                        ctx = (BOS, BOS, *words)[-2:]
                        gain = self.lm_weight * self.lm.logp(w, ctx) + self.bonus
                        push(((*words, w), 0, SIL), 1, total + row[SIL], lm + gain)
            ranked = sorted(new.items(), key=lambda kv: -(_add(kv[1][0], kv[1][1]) + kv[1][2]))
            beams = dict(ranked[: self.beam])
        done = [(k, v) for k, v in beams.items() if k[1] == 0] or list(beams.items())
        best = max(done, key=lambda kv: _add(kv[1][0], kv[1][1]) + kv[1][2])
        return " ".join(best[0][0])


def build_decoder(train_text: list[str], cfg: dict) -> BeamDecoder:
    extra = lexicon_words() if cfg.get("lexicon", "cmudict") == "cmudict" else []
    keys = ("beam", "lm_weight", "word_bonus", "token_floor")
    return BeamDecoder(TrigramLM(train_text, extra), **{k: cfg[k] for k in keys if k in cfg})
