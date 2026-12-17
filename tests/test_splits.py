import pytest

from calib_bci.data import Store
from calib_bci.data.phonemes import normalise_text
from calib_bci.data.splits import build_plan, make_manifest
from calib_bci.data.synthetic import generate


def texts(trials):
    return {normalise_text(t.text) for t in trials}


@pytest.mark.parametrize("stage", ["dev", "final"])
def test_calibration_and_test_never_share_a_sentence(tiny, stage):
    store, manifest, _ = tiny
    plan = build_plan(store, [manifest], stage=stage)
    assert plan.evals
    for e in plan.evals:
        assert e.pool and e.test
        assert not texts(e.pool) & texts(e.test)
        assert not texts(plan.train + plan.monitor + plan.own_history) & texts(e.test)


def test_repeated_sentence_is_dropped_from_pool(tmp_path):
    generate(tmp_path, participants=1, sessions=3, trials=20, channels=8, latent=4)
    store = Store(tmp_path)
    last = store[sorted(store.sessions)[-1]]
    object.__setattr__(last.trials[-1], "text", last.trials[0].text.upper() + "!")
    entry = make_manifest(store, "x")["sessions"][last.name]
    assert entry["dropped_for_overlap"] == 1
    assert last.trials[-1].id in entry["test"]
    assert last.trials[0].id not in entry["pool"]


def test_heldout_sessions_are_latest_and_unused_in_training(tiny):
    store, manifest, _ = tiny
    for parts in manifest["participants"].values():
        dates = [[store[s].date for s in parts[k]] for k in ("pretrain", "val", "heldout")]
        assert max(dates[0]) < min(dates[1]) <= max(dates[1]) < min(dates[2])
    held = {s for p in manifest["participants"].values() for s in p["heldout"]}
    for stage in ("dev", "final"):
        plan = build_plan(store, [manifest], stage=stage)
        used = {t.session for t in plan.train + plan.monitor + plan.own_history}
        assert not used & held
    assert not {e.name for e in build_plan(store, [manifest], stage="dev").evals} & held


def test_heldout_person_is_absent_from_pretraining(tiny):
    store, manifest, _ = tiny
    plan = build_plan(
        store, [manifest], "final", protocol="heldout_person", heldout_participant="syn0"
    )
    assert {t.participant for t in plan.train + plan.monitor} == {"syn1"}
    assert {e.participant for e in plan.evals} == {"syn0"}
    assert all(e.previous is None for e in plan.evals)


def test_shared_story_test_part_never_reaches_pretraining(tmp_path):
    """Podcast case: everyone hears the same sentences in one session each."""
    generate(tmp_path, participants=3, sessions=1, trials=20, channels=8, latent=4)
    store = Store(tmp_path)
    sessions = list(store.sessions.values())
    for s in sessions[1:]:
        for a, b in zip(s.trials, sessions[0].trials):
            object.__setattr__(a, "text", b.text)
    plan = build_plan(
        store, [make_manifest(store, "p", shared_stimulus=True)], "final",
        protocol="heldout_person", heldout_participant="syn0",
    )  # fmt: skip
    assert {t.participant for t in plan.train} == {"syn1", "syn2"}
    assert not texts(plan.train + plan.monitor) & texts(plan.evals[0].test)


def test_session_fraction_keeps_the_latest(tiny):
    store, manifest, _ = tiny
    full = build_plan(store, [manifest], "final")
    thin = build_plan(store, [manifest], "final", pretrain_fraction=0.5)
    assert len(thin.train_sessions) < len(full.train_sessions)
    assert {e.previous for e in thin.evals} <= set(thin.train_sessions)
