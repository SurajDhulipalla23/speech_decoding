"""Loaders run on small files written in each dataset's published layout."""

import h5py
import numpy as np
import pytest
import scipy.io

from calib_bci.data import Store, convert
from calib_bci.data.phonemes import text_to_ids
from calib_bci.data.podcast import segment_transcript


def test_b2t25(tmp_path):
    rng = np.random.default_rng(0)
    folder = tmp_path / "raw/hdf5_data_final/t15.2023.08.13"
    folder.mkdir(parents=True)
    ids = text_to_ids("bring it closer")
    for split, block in (("train", 3), ("val", 2), ("test", 4)):
        with h5py.File(folder / f"data_{split}.hdf5", "w") as f:
            g = f.create_group("trial_0000")
            g["input_features"] = rng.normal(size=(60, 512)).astype("f4")
            g.attrs.update(n_time_steps=50, session=folder.name, block_num=block, trial_num=1)
            if split != "test":
                g["seq_class_ids"] = np.pad(ids, (0, 500 - len(ids)))
                g.attrs.update(seq_len=len(ids), sentence_label="Bring it closer.")
    assert convert("b2t25", tmp_path / "raw", tmp_path / "out") == [folder.name]
    s = Store(tmp_path / "out")[folder.name]
    assert [t.id for t in s.trials] == ["val-2-1", "train-3-1"]  # recording order, no test split
    assert s.trials[0].phonemes == tuple(ids)
    assert s.features(s.trials[1]).shape == (50, 512)
    assert (s.date, s.participant, s.features_per_electrode) == ("2023-08-13", "t15", 2)


def test_b2t24(tmp_path):
    rng = np.random.default_rng(0)
    for split, n in (("train", 4), ("test", 2)):
        d = tmp_path / "raw/competitionData" / split
        d.mkdir(parents=True)
        cells = {k: np.empty((1, n), dtype=object) for k in ("tx1", "spikePow")}
        for k in cells:
            for i in range(n):
                cells[k][0, i] = rng.normal(5, 3, size=(30 + i, 256))
        text = np.array(["we need water"] * n)
        scipy.io.savemat(
            d / "t12.2022.05.05.mat", {**cells, "sentenceText": text, "blockIdx": np.ones((n, 1))}
        )
    convert("b2t24", tmp_path / "raw", tmp_path / "out")
    s = Store(tmp_path / "out")["t12.2022.05.05"]
    assert len(s.trials) == 6 and s.n_channels == 256
    x = np.concatenate([s.features(t) for t in s.trials if t.id.startswith("train")])
    np.testing.assert_allclose(x.mean(0), 0, atol=1e-2)
    np.testing.assert_allclose(x.std(0), 1, atol=1e-2)


def test_podcast(tmp_path):
    mne = pytest.importorskip("mne")
    words = "So there's some places where animals never go. They really never do go there.".split()
    lines = [f'"{w}",{1 + 0.4 * i},{1.3 + 0.4 * i}' for i, w in enumerate(words)]
    (tmp_path / "raw/stimuli").mkdir(parents=True)
    (tmp_path / "raw/stimuli/podcast_transcript.csv").write_text(
        "word,start,end\n" + "\n".join(lines)
    )
    d = tmp_path / "raw/derivatives/ecogprep/sub-01/ieeg"
    d.mkdir(parents=True)
    data = np.random.default_rng(0).normal(size=(6, 512 * 10))
    raw = mne.io.RawArray(data, mne.create_info(6, 512, "ecog"), verbose="error")
    raw.save(d / "sub-01_task-podcast_desc-highgamma_ieeg.fif", verbose="error")
    convert("podcast", tmp_path / "raw", tmp_path / "out")
    s = Store(tmp_path / "out")["podcast.sub-01"]
    assert [len(t.text.split()) for t in s.trials] == [8, 6] and s.n_channels == 6


def test_transcript_splits_on_pauses():
    rows = [dict(word=w, start=s, end=s + 0.1) for w, s in
            [("a", 0), ("b", 0.2), ("c", 0.4), ("d", 3), ("e", 3.2), ("f", 3.4)]]  # fmt: skip
    assert [x[0] for x in segment_transcript(rows)] == ["a b c", "d e f"]


def test_inner_speech_says_why_it_is_missing(tmp_path):
    with pytest.raises(NotImplementedError, match="README"):
        convert("inner_speech", tmp_path, tmp_path)
