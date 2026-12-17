import pytest

from calib_bci import pretrain

RULE = {"worst": 0.6, "ratio": 0.5, "retries": 2}


def test_collapse_needs_one_person_stuck_and_another_learned():
    with pytest.raises(pretrain.Collapsed, match="b is at"):
        pretrain.check_collapse({"a": 0.1, "b": 0.76}, RULE)
    pretrain.check_collapse({"a": 0.9, "b": 0.95}, RULE)  # both early in training
    pretrain.check_collapse({"a": 0.9}, RULE)  # a single participant cannot trigger it
    pretrain.check_collapse({"a": 0.1, "b": 0.3}, RULE)


def test_restart_uses_a_new_seed_and_gives_up_loudly(tiny, tmp_path, monkeypatch):
    store, _, cfg = tiny
    cfg = cfg | {"pretrain": cfg["pretrain"] | {"collapse": RULE}}
    trials = next(iter(store.sessions.values())).trials
    seeds = []

    def fails(until):
        def once(cfg, store, trials, monitor, seed, log, ssl):
            seeds.append(seed)
            if len(seeds) < until:
                raise pretrain.Collapsed("stuck")
            return "model"

        return once

    monkeypatch.setattr(pretrain, "_train_once", fails(2))
    assert pretrain.train(cfg, store, trials, trials, 7, tmp_path / "x.csv") == "model"
    assert seeds == [7, 1007]
    seeds.clear()
    monkeypatch.setattr(pretrain, "_train_once", fails(99))
    with pytest.raises(RuntimeError, match="3 times"):
        pretrain.train(cfg, store, trials, trials, 7, tmp_path / "x.csv")
