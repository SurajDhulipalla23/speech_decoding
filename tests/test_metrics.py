import math

import numpy as np
import pytest

from calib_bci.data.batching import Corruption
from calib_bci.data.phonemes import BLANK, N_CLASSES, SIL, text_to_ids, word_to_ids
from calib_bci.eval import metrics
from calib_bci.eval.lm import BeamDecoder, TrigramLM
from calib_bci.eval.summary import _verdict, n_to_target, saving, sign_flip_p


def test_edit_distance():
    assert metrics.edit_distance("kitten", "sitting") == 3
    assert metrics.edit_distance("", "ab") == 2
    assert metrics.edit_distance("ab", "") == 2


def test_ref_errors_are_consistent_with_edit_distance():
    rng = np.random.default_rng(0)
    for _ in range(100):
        a, b = (rng.integers(1, 5, rng.integers(0, 9)).tolist() for _ in range(2))
        assert sum(metrics.ref_errors(a, b)) <= metrics.edit_distance(a, b)
        assert metrics.ref_errors(a, a) == [False] * len(a)


def test_greedy_collapses_repeats_around_blanks():
    path = [3, 3, BLANK, 3, 5, 5, BLANK]
    assert metrics.greedy(np.log(np.eye(N_CLASSES)[path] + 1e-9)) == [3, 3, 5]


def test_score_rate_and_interval():
    s = metrics.score([[1, 2, 3, 4]] * 20, [[1, 2, 3, 4]] * 10 + [[1, 2]] * 10)
    lo, hi = s.ci()
    assert s.rate == 0.25 and lo < 0.25 < hi


def test_text_to_phonemes():
    assert text_to_ids("Hi, you!") == [*word_to_ids("hi"), SIL, *word_to_ids("you"), SIL]
    assert word_to_ids("blorptastic")  # out-of-vocabulary words still get phonemes


def test_trigram_is_a_distribution():
    lm = TrigramLM(["i need water", "i need help", "you need water"], ["cat"])
    for ctx in [(), ("need",), ("i", "need"), ("cat", "cat")]:
        assert math.isclose(sum(lm.prob(w, ctx) for w in lm.vocab), 1, rel_tol=1e-9)
    assert lm.prob("water", ("i", "need")) > lm.prob("cat", ("i", "need"))


def emissions(ids, noise=0.02):
    path = [x for i in ids for x in (i, BLANK)]
    p = np.full((len(path), N_CLASSES), noise / N_CLASSES)
    p[np.arange(len(path)), path] += 1 - noise
    return np.log(p)


def test_beam_decoder_reads_clean_input_and_uses_the_lm_for_homophones():
    lm = TrigramLM(["they went to the store", "two dogs", "to the house"], ["too"])
    dec = BeamDecoder(lm, beam=30)
    assert dec.decode(emissions(text_to_ids("they went to the store"))) == "they went to the store"
    assert dec.decode(emissions(text_to_ids("two dogs"))) == "two dogs"


def test_corruption():
    x = np.random.default_rng(0).normal(size=(50, 20)).astype(np.float32)
    dropped = Corruption(drop=0.5, per_electrode=2)(x)
    dead = (dropped == 0).all(0)
    assert dead.sum() == 10 and (dead[:10] == dead[10:]).all()  # both features of an electrode
    c = Corruption(drop=0.5, per_electrode=2, resample=True)
    assert len({tuple((c(x) == 0).all(0)) for _ in range(5)}) > 1
    assert len(np.unique(Corruption(bits=4)(x))) <= 16
    assert np.abs(Corruption(bits=8)(x) - np.clip(x, -4, 4)).max() < 0.02


def test_n_to_target():
    assert n_to_target({5: 0.5, 10: 0.3, 20: 0.1}, 0.3) == pytest.approx(10)
    assert 10 < n_to_target({5: 0.5, 10: 0.3, 20: 0.1}, 0.2) < 20
    assert n_to_target({5: 0.5, 10: 0.3}, 0.1) == math.inf


def test_saving_counts_sessions_where_only_one_side_reaches_the_target():
    fast, slow = {5: 0.1, 10: 0.1}, {5: 0.5, 10: 0.4}
    assert saving(fast, slow, 0.2) == 0.5
    assert saving(slow, fast, 0.2) == -1
    assert saving(slow, slow, 0.2) is None


def test_sign_flip():
    assert sign_flip_p(np.ones(8)) == pytest.approx(2 / 2**8)
    assert sign_flip_p(np.array([1, -1, 1, -1.0])) == 1


def test_verdict_needs_the_whole_interval():
    assert _verdict(1.0, 1.1, 1.2, True) == "supported"
    assert _verdict(1.0, 1.3, 1.2, True) == "inconclusive"
    assert _verdict(1.3, 1.4, 1.2, True) == "not supported"
    assert _verdict(0.3, 0.5, 0.25, False) == "supported"
    assert _verdict(-0.1, 0.1, 0.25, False) == "not supported"
    assert _verdict(math.nan, math.nan, 1, True) == "inconclusive"
