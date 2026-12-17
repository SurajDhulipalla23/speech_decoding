# Calibration-efficient speech decoding

How many minutes of new recordings does a pretrained speech decoder need before it works in a new
session, and does choosing the calibration sentences by model uncertainty shorten that?

**Status: the pipeline is built and tested on synthetic data. No result on real recordings exists
yet.** The headline number and figure go here once the held-out evaluation has run. The full plan
is in [SPEC.md](SPEC.md).

## Quickstart

```bash
make setup       # needs uv
make test
make synthetic   # generate data, pretrain, calibrate, stress-test, draw figures
```

`make synthetic` writes figures to `paper/figures/synthetic/`, each marked SYNTHETIC DATA. They
show that the code runs end to end, and nothing about brains.

## Running on real data

| Step | Command |
| --- | --- |
| Download, convert, split | `make data DATASET=b2t25` |
| Reproduce the released baseline | `make train CONFIG=configs/b2t25_baseline.yaml` |
| Pretrain and train the ceiling | `make train CONFIG=configs/b2t25.yaml` |
| Calibration sweep | `make calibrate CONFIG=configs/b2t25.yaml` |
| Stress tests | `make stress CONFIG=configs/b2t25.yaml` |
| Verdicts and figures | `make summary figures CONFIG=configs/b2t25.yaml` |

These run on validation sessions. Held-out sessions need `stage: final`, which the code refuses
until [PREREGISTRATION.md](PREREGISTRATION.md) says `status: frozen` and is committed.

Dryad only serves files to signed-in users. Set `DRYAD_TOKEN`, or download the files the script
names in a browser and run it again. Checksums are verified either way. Podcast ECoG needs no
account. A CUDA GPU is needed for the real runs.

Interrupted sweeps resume: rows already in `results/` are skipped.

## Datasets

| Name | Source | Licence | Loader |
| --- | --- | --- | --- |
| `b2t25` | [Brain-to-Text '25](https://datadryad.org/dataset/doi:10.5061/dryad.dncjsxm85) | CC0 1.0 | yes |
| `b2t24` | [Brain-to-Text '24](https://datadryad.org/dataset/doi:10.5061/dryad.x69p8czpq) | CC0 1.0 | yes |
| `podcast` | [Podcast ECoG, ds005574](https://openneuro.org/datasets/ds005574) | CC0 | yes |
| `inner_speech` | [Inner speech](https://datadryad.org/dataset/doi:10.5061/dryad.gf1vhhn1j) | CC0 1.0 | no, see below |

Licences were read from the Dryad API and the OpenNeuro dataset description on 16 December 2026.
No neural data is stored in this repository. The loaders are tested on small files written in each
published layout, not yet on the real downloads.

## Where this differs from the spec

- **Podcast split.** All nine people heard the same story, so leaving one person out would still put
  the test sentences in pretraining. The last 30% of the story is removed from everyone's
  pretraining data.
- **N = 160 is mostly out of reach on T15.** Its nine held-out sessions have 59 to 170 training
  trials each, before the test split. Each point on the curve uses only sessions with a large
  enough pool, and `curves.csv` says how many.
- **Sentences to target** is interpolated between sweep points. The sweep doubles N each time, so
  without this a 25% saving could not be seen.
- **The ceiling also trains on the calibration pools.** Without them it would have no adapter for a
  new session.
- **An extra selector, `longest`,** picks the longest sentences. Active selectors tend to favour
  long sentences, so savings are reported in minutes as well as sentences.
- **Word error rate** uses a small trigram model trained on training-session text. It compares
  conditions here and is not comparable with published numbers, which use far larger models.
- **Pretraining can restart.** On synthetic data, one initialisation learned one person and left the
  other stuck at 77% error. Error is now tracked per person, and a run like that restarts from a new
  seed. The rule uses training sessions only.
- **8-bit weights** are simulated: weights are rounded and the size is computed, but inference still
  runs in floating point.

Not built: the inner-speech loader (its field layout is in a README that needs a Dryad sign-in), the
functional ultrasound stretch goal, and a Brain-to-Text submission file.

## Layout

```
configs/         one YAML per experiment, inheriting from default.yaml
scripts/         download, convert, split
splits/          committed split manifests
src/calib_bci/   data, models, pretrain, calibrate, selectors, eval, stress
results/         CSVs that every figure and verdict is computed from
paper/           write-up and figures
```

Code is under the [MIT licence](LICENSE). See [MODEL_CARD.md](MODEL_CARD.md) for intended use.
