"""The whole pipeline on a tiny synthetic corpus, including resume."""

import sys

import pytest

from calib_bci import calibrate, config, pretrain
from calib_bci.eval import figures, summary
from calib_bci.stress import run as stress


def test_end_to_end(tiny, tmp_path, monkeypatch):
    _, _, cfg = tiny
    monkeypatch.setattr(config, "parse", lambda _: cfg)
    pretrain.main()
    calibrate.main()
    stress.main()
    summary.main()
    d = config.results_dir(cfg)

    rows = summary.read_rows(d / "calibration.csv")
    sessions = {r["session"] for r in rows}
    conditions = {r["condition"] for r in rows}
    assert len(sessions) == 4
    assert conditions == {
        "zero_shot", "full_history", "from_scratch", "naive_finetune", "adapter_random",
        "adapter_lora", "adapter_coverage", "adapter_uncertainty", "adapter_info_gain",
        "adapter_longest",
    }  # fmt: skip
    assert len(rows) == len(sessions) * (2 + 8 * 2)
    assert {r["test"] for r in summary.read_rows(d / "stress.csv")} == {
        "clean", "channel_dropout", "feature_bits", "channel_budget", "model_size", "drift",
        "streaming",
    }  # fmt: skip
    verdicts = figures.rows(d / "verdicts.csv")
    assert [v["id"] for v in verdicts] == ["RQ1", "RQ2", "RQ3", "RQ3"]
    assert all("synthetic" in v["evidence"] for v in verdicts)

    before = (d / "calibration.csv").read_text()
    calibrate.main()  # a rerun finds nothing left to do
    assert (d / "calibration.csv").read_text() == before

    monkeypatch.setattr(
        sys, "argv", ["figures", "--results", str(d.parents[1]), "--out", str(tmp_path)]
    )
    figures.main()
    assert len(list(tmp_path.rglob("*.png"))) == 6


@pytest.mark.parametrize("change", [
    {"model": {"encoder": "gru"}, "calibrate": {"lora": {"enabled": False}}},
    {"pretrain": {"ssl": {"enabled": True, "steps": 3}}},
    {"protocol": "heldout_person", "heldout_participant": "all"},
])  # fmt: skip
def test_variants_run(tiny, tmp_path, monkeypatch, change):
    _, _, cfg = tiny
    cfg = config._merge(cfg, change) | {
        "runs_dir": str(tmp_path / "runs"), "results_dir": str(tmp_path / "results")
    }  # fmt: skip
    cfg = config._merge(cfg, {"active": {"selectors": ["uncertainty"]}, "calibrate": {"n": [5]}})
    monkeypatch.setattr(config, "parse", lambda _: cfg)
    pretrain.main()
    calibrate.main()
    rows = summary.read_rows(config.results_dir(cfg) / "calibration.csv")
    person = cfg["protocol"] == "heldout_person"
    assert ("zero_shot" in {r["condition"] for r in rows}) != person
    assert {r["fold"] for r in rows} == ({"syn0", "syn1"} if person else {"sessions"})


def test_every_config_resolves():
    for path in (config.prereg.ROOT / "configs").glob("*.yaml"):
        cfg = config.load(path)
        assert cfg["stage"] in ("dev", "final")
        if path.name not in ("synthetic.yaml",):
            assert cfg["stage"] == "dev" and not cfg.get("synthetic")
