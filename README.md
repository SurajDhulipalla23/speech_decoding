# Calibration-efficient speech decoding

How many minutes of new recordings does a pretrained speech decoder need before it works in a new
session, and does choosing the calibration sentences by model uncertainty shorten that?

**Status: the pipeline is built and tested on synthetic data. The T15 recordings are converted and
split, and the splits are checked for leakage. No result on real recordings exists yet.** The headline number and figure go here once the held-out evaluation has run. The full plan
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

Dryad only serves files to signed-in users, and since 17 December 2026 it blocks downloads on new
accounts for up to three weeks. Set `DRYAD_TOKEN`, or put the files the script names into
`data/raw/<dataset>/` and run it again. The script checks every file against the SHA-256 that Dryad
publishes, so a copy from elsewhere is accepted only if it is byte-identical. Podcast ECoG needs no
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
No neural data is stored in this repository. The `b2t25` loader has run on the real download: 45
sessions and 9,498 labelled trials, with labels and sampled features identical to the raw files.
The 1,450 unlabelled competition test trials are skipped. The other loaders are tested only on
small files written in each published layout.

## Where this differs from the spec

- **Podcast split.** All nine people heard the same story, so leaving one person out would still put
  the test sentences in pretraining. The last 30% of the story is removed from everyone's
  pretraining data.
- **N = 160 is mostly out of reach on T15.** The nine held-out sessions have calibration pools of
  35 to 152 sentences, so none reaches 160 and seven reach 80. Three of the seven validation
  sessions reach 160. Each point on the curve uses only sessions with a large enough pool, and
  `curves.csv` says how many.
- **Repeated sentences leave the pool, not the test set.** In session 2025-03-14 the last block
  repeats an earlier one. Dropping the repeats from the test set would leave 2 sentences to score,
  so the 23 pool copies are dropped and the test set keeps 25. That pool is under 10 minutes, so
  the session is left out of RQ1.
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
