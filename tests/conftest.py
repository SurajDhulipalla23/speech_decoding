import pytest
import yaml

from calib_bci import config
from calib_bci.data import Store
from calib_bci.data.splits import make_manifest, save_manifest
from calib_bci.data.synthetic import generate


@pytest.fixture(scope="session")
def tiny(tmp_path_factory):
    """(store, manifest, cfg) for a very small synthetic corpus."""
    root = tmp_path_factory.mktemp("tiny")
    generate(root / "data", participants=2, sessions=6, trials=24, channels=16, latent=8)
    store = Store(root / "data")
    manifest = make_manifest(store, "tiny", heldout_frac=0.34)
    save_manifest(manifest, root / "splits.json")
    override = {
        "base": str(config.prereg.ROOT / "configs/synthetic.yaml"),
        "name": "tiny",
        "seeds": [0],
        "runs_dir": str(root / "runs"),
        "results_dir": str(root / "results"),
        "data": {"roots": [str(root / "data")], "manifests": [str(root / "splits.json")]},
        "model": {"shared_dim": 16, "transformer": {"dim": 16, "layers": 1, "heads": 2}},
        "pretrain": {"steps": 6, "eval_every": 3, "batch_size": 8, "warmup": 2},
        "calibrate": {
            "n": [5, 10],
            **{k: {"steps": 2} for k in ("adapter", "lora", "full", "scratch")},
        },
        "active": {"ensemble": 2, "refit_steps": 2},
        "lm": {"at_n": [10], "beam": 5},
        "stress": {"n": 5, "channel_budget": [4]},
    }
    (root / "tiny.yaml").write_text(yaml.safe_dump(override))
    return store, manifest, config.load(root / "tiny.yaml")
