import dataclasses

import numpy as np
import pytest

from calib_bci import calibrate, selectors
from calib_bci.data.splits import build_plan
from calib_bci.models import Decoder
from calib_bci.selectors import Prompt, SelectorState, select


def rng():
    return np.random.default_rng(0)


def test_prompt_exposes_text_only():
    assert {f.name for f in dataclasses.fields(Prompt)} == {"id", "phonemes"}


def test_coverage_prefers_unseen_units():
    state = SelectorState()
    state.add(Prompt("seen", (1, 2, 3)))
    assert (
        select("coverage", [Prompt("a", (1, 2, 3)), Prompt("b", (7, 8, 9))], state, 1, rng())[0].id
        == "b"
    )


def test_uncertainty_follows_the_error_estimate():
    state = SelectorState()
    state.error[:] = 0.01
    state.error[5] = 0.9
    prompts = [Prompt("easy", (1, 2, 3)), Prompt("hard", (5, 2, 3))]
    assert select("uncertainty", prompts, state, 1, rng())[0].id == "hard"


def test_info_gain_discounts_repeats():
    state = SelectorState()
    one = selectors.info_gain(Prompt("a", (4,)), state)
    state.add(Prompt("a", (4,)))
    assert selectors.info_gain(Prompt("a", (4,)), state) < one


def test_length_power_removes_the_length_advantage():
    prompts = [Prompt("long", (1, 1, 1, 1, 1, 1)), Prompt("short", (1, 2))]
    assert select("coverage", prompts, SelectorState(), 1, rng(), 0)[0].id == "long"
    assert select("coverage", prompts, SelectorState(), 1, rng(), 1)[0].id == "short"


@pytest.mark.parametrize("name", selectors.NAMES)
def test_loop_never_reads_a_recording_before_choosing_it(tiny, name, monkeypatch):
    store, manifest, cfg = tiny
    plan = build_plan(store, [manifest], "final")
    ev = plan.evals[0]
    model = Decoder(cfg["model"])
    for s in plan.train_sessions:
        model.add_session(store, s)

    chosen, read = set(), set()
    real_select, real_features = selectors.select, type(store).features

    def spy_select(*a, **k):
        assert all(isinstance(p, Prompt) for p in a[1])
        out = real_select(*a, **k)
        chosen.update(p.id for p in out)
        return out

    def spy_features(self, trial):
        if trial.session == ev.name:
            assert trial.id in chosen, "read before selection"
            read.add(trial.id)
        return real_features(self, trial)

    monkeypatch.setattr(selectors, "select", spy_select)
    monkeypatch.setattr(type(store), "features", spy_features)
    order = calibrate.selection_order(name, model, store, ev, cfg, 0, 12, np.full(41, 0.5))
    assert len(order) == 12 and len({t.id for t in order}) == 12
    assert {t.id for t in order} <= {t.id for t in ev.pool}
    assert bool(read) == (name in selectors.NEEDS_ENSEMBLE)
