import subprocess

import pytest

from calib_bci import config, prereg


def repo(tmp_path, status):
    f = tmp_path / "PREREGISTRATION.md"
    f.write_text(f"```yaml\nstatus: {status}\nthresholds: {{}}\n```\n")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    return f


def commit(path):
    for args in (
        ["add", "."],
        ["-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "x"],
    ):
        subprocess.run(["git", *args], cwd=path, check=True)


def test_draft_is_refused(tmp_path):
    f = repo(tmp_path, "draft")
    commit(tmp_path)
    with pytest.raises(prereg.NotFrozenError, match="draft"):
        prereg.require_frozen(f)


def test_frozen_must_be_committed_and_clean(tmp_path):
    f = repo(tmp_path, "frozen")
    with pytest.raises(prereg.NotFrozenError, match="uncommitted"):
        prereg.require_frozen(f)
    commit(tmp_path)
    assert len(prereg.require_frozen(f)) == 40
    f.write_text(f.read_text() + "edit")
    with pytest.raises(prereg.NotFrozenError, match="uncommitted"):
        prereg.require_frozen(f)


def test_real_final_run_checks_the_gate(tiny, monkeypatch):
    _, _, cfg = tiny

    def refuse():
        raise prereg.NotFrozenError("locked")

    monkeypatch.setattr(prereg, "require_frozen", refuse)
    config.open_data(cfg)  # synthetic data is exempt
    with pytest.raises(prereg.NotFrozenError):
        config.open_data(cfg | {"synthetic": False})
    config.open_data(cfg | {"synthetic": False, "stage": "dev"})


def test_shipped_thresholds_are_complete():
    t = prereg.read()["thresholds"]
    assert {"rq1_minutes", "rq1_max_ratio", "rq2_selector", "rq2_min_saving",
            "rq3_channel_dropout", "rq3_bits", "rq3_max_increase"} <= set(t)  # fmt: skip
