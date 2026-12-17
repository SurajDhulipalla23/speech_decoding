PY ?= .venv/bin/python
CONFIG ?= configs/synthetic.yaml
DATASET ?= synthetic

.PHONY: setup data splits train calibrate stress summary figures all synthetic test lint

setup:
	uv venv --python 3.12 .venv
	uv pip install --python .venv/bin/python -e '.[dev,podcast]'

data:            ## download (if needed), convert and split one dataset
	@if [ "$(DATASET)" != synthetic ]; then $(PY) scripts/download_data.py $(DATASET); fi
	$(PY) scripts/prepare_data.py $(DATASET)
	$(PY) scripts/make_splits.py $(DATASET)

train:           ## pretrain the encoder and the full-history ceiling
	$(PY) -m calib_bci.pretrain --config $(CONFIG)

calibrate:       ## calibration sweep with every selector
	$(PY) -m calib_bci.calibrate --config $(CONFIG)

stress:
	$(PY) -m calib_bci.stress.run --config $(CONFIG)

summary:         ## curves, paired tests and verdicts from the raw result CSVs
	$(PY) -m calib_bci.eval.summary --config $(CONFIG)

figures:         ## redraw every figure from results/*.csv
	$(PY) -m calib_bci.eval.figures

all: train calibrate stress summary figures

synthetic:       ## full pipeline on generated data
	$(MAKE) data DATASET=synthetic
	$(MAKE) all CONFIG=configs/synthetic.yaml

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .
