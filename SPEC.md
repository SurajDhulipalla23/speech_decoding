# Project spec: calibration-efficient cross-subject speech decoding

Dec 16, 2026 · @Suraj Dhulipalla

## Summary

This project measures how little calibration data a pretrained speech decoder needs to work on a new recording session or a new person. It then tests whether choosing the calibration sentences by model uncertainty reduces that amount further.

**Headline claim to test:** a pretrained decoder given K minutes of actively chosen calibration data matches a decoder trained from scratch on the full history. K is the result. The target is K of 10 minutes or less.

**Scope:** offline analysis on public datasets. No new data collection and no human-subjects work.

**Primary output:** one figure, the calibration curve (error rate against minutes of calibration data), for four conditions: from scratch, naive fine-tuning, pretrained with random calibration, pretrained with active calibration.

## Motivation

Calibration time is a main cost of a speech neural interface. Published intracortical decoders reach word error rates under 10%, but they rely on roughly 10,000 sentences per participant and lose accuracy as recordings drift ([BrainWhisperer](https://arxiv.org/abs/2603.13321)).

Cross-dataset pretraining already exists: [BIT](https://arxiv.org/abs/2511.21740) and BrainWhisperer both train across participants. Two things are not reported as primary results:

- The full calibration curve under one fixed protocol, with held-out sessions and held-out people.
- Whether the choice of calibration sentences changes how much data is needed.

This project targets those two gaps. It does not try to top the Brain-to-Text leaderboard.

## Research questions and hypotheses

Each hypothesis has a numeric threshold fixed before any held-out session is evaluated. The thresholds below are starting values; revise them once the baseline is reproduced, then freeze them in `PREREGISTRATION.md`.

| ID | Question | Hypothesis and pass threshold |
| --- | --- | --- |
| RQ1 | How much calibration data does a pretrained decoder need on a new session or person? | With 10 minutes of data, phoneme error rate is within 1.2x of a decoder trained on the full history. |
| RQ2 | Does choosing calibration sentences by model uncertainty beat random choice? | Active selection reaches the RQ1 error rate with at least 25% fewer sentences. |
| RQ3 | Does the calibrated decoder hold up under implant-like constraints? | Under 20% relative error increase with 25% of channels dropped and with 6-bit features. |
| RQ4 (stretch) | Does the same recipe transfer to a different recording modality? | The calibration curve on functional ultrasound data has the same ordering of conditions. |

A null result on RQ2 is reportable. The write-up states it with confidence intervals and the pool constraints that may explain it.

## Datasets

Public attempted-speech data with sentence labels covers only a handful of participants. The main experiment therefore uses held-out sessions, and a nine-person ECoG dataset provides the held-out-person test.

| Dataset | Signal | People | Size | Role in this project |
| --- | --- | --- | --- | --- |
| Brain-to-Text ‘24 (Willett et al., 2023), on Dryad | Intracortical arrays | 1 (T12) | 12,100 sentences, 25 sessions ([details](https://arxiv.org/abs/2610.23175)) | Pretraining and held-out sessions |
| [Brain-to-Text ‘25](https://datadryad.org/dataset/doi:10.5061/dryad.dncjsxm85) (Card et al., 2024) | Intracortical arrays, 256 electrodes | 1 (T15) | 11,000+ copy-task trials, 45 sessions over 20 months, 11.6 GB | Pretraining, held-out sessions, drift tests |
| [Inner speech](https://datadryad.org/dataset/doi:10.5061/dryad.gf1vhhn1j) (Kunz et al., 2025) | Intracortical multi-unit | 4 | 10.8 GB | Extra participants for leave-one-person-out |
| [Podcast ECoG](https://openneuro.org/datasets/ds005574) (Zada et al., 2025) | Surface and depth electrodes, 1,330 total | 9 | 30 minutes of listening per person | Held-out-person test on surface recordings |
| [fUS closed-loop BMI](https://data.caltech.edu/records/pa710-cdn95) (Griggs et al., 2023) | Functional ultrasound, 2 Hz | 2 macaques | 34.3 GB, CC BY-NC 4.0 | Stretch goal only |

### Split rules

- **Held-out sessions:** the last 20% of each participant’s sessions by date are never used for pretraining or model selection.
- **Held-out person:** leave one participant out of pretraining, then calibrate on that participant. On Podcast ECoG this gives nine folds.
- **Within a held-out session:** the first part is the calibration pool and the rest is the test set. The two never overlap in sentence text.
- The official Brain-to-Text test labels are withheld, so internal numbers come from these splits. A benchmark submission is a separate external check.

### Limits to state in the write-up

- Podcast ECoG is a listening task, not attempted speech. It tests cross-person transfer on surface electrodes, not speech production.
- A handful of participants is too few to claim generalisation to new people. The held-out-session result is the primary claim.

### Open questions

- Does the Brain-to-Text ‘25 competition still accept late submissions?
- What are the exact reuse terms for the Dryad and OpenNeuro datasets? Confirm before publishing derived features.

## Method

### Model

1. **Input adapter, one per session or person.** A linear layer plus a per-day affine correction maps that recording’s channels into a shared feature space. This is the only part that must be fit for a new session.
2. **Shared encoder.** A causal transformer over binned neural features. A GRU of matched size is the reference baseline.
3. **Output head.** Phoneme logits trained with CTC loss.
4. **Language model.** One fixed n-gram model converts phonemes to words. It is identical in every condition so it cannot explain differences.

### Pretraining

- Supervised CTC training on all pretraining sessions, with one adapter per session.
- Optional self-supervised stage: masked reconstruction of neural features. Treated as an ablation, not a requirement.

### Calibration

For a held-out session, freeze the encoder and fit the adapter on N calibration sentences. A low-rank update to the encoder is a second variant. N sweeps over roughly 5, 10, 20, 40, 80 and 160 sentences, reported in both sentences and minutes.

### Active calibration

The selector must pick a prompt before any neural data for it exists, so it can only score the sentence text and the current state of the model.

- **Simulation protocol:** the sentences recorded in the held-out session form the pool. The selector sees only their text. Neural data for a sentence is revealed when it is selected.
- **Loop:** select 5 sentences, reveal their recordings, refit the adapter, update per-phoneme error estimates, repeat.

| Selector | How it scores a candidate sentence |
| --- | --- |
| Random | Uniform over the pool. The control. |
| Phoneme coverage | Greedy coverage of phonemes and phoneme pairs not yet seen. Uses text only. |
| Uncertainty-weighted coverage | Coverage weighted by the current per-phoneme error estimate from an ensemble. |
| Expected information gain | Ensemble disagreement expected on the sentence’s phonemes. A BALD-style approximation. |

Because the pool is limited to what the participant actually said that day, gains are a lower bound on what free prompt choice could give.

## Evaluation

### Metrics

| Metric | Definition | Why |
| --- | --- | --- |
| Phoneme error rate (primary) | Edit distance on greedy CTC output | Independent of the language model |
| Word error rate | After the fixed language model | Comparable with published numbers |
| Sentences to target | Smallest N reaching the RQ1 threshold | The single number for the headline claim |
| Area under the calibration curve | Mean error across the N sweep | Summarises the whole curve for significance tests |

### Conditions compared

| Condition | Pretrained | Calibration data | Selector |
| --- | --- | --- | --- |
| From scratch | No | N sentences | Random |
| Full history (ceiling) | No | All of that participant’s training sessions | None |
| Zero-shot | Yes | None, previous session’s adapter reused | None |
| Naive fine-tune | Yes | N sentences, all weights | Random |
| Adapter, random | Yes | N sentences, adapter only | Random |
| Adapter, active | Yes | N sentences, adapter only | Each active selector |

### Ablations

- Transformer against GRU encoder.
- Adapter only against adapter plus low-rank encoder update.
- With and without the self-supervised stage.
- Number of pretraining sessions: 25%, 50%, 100%.

### Statistics

- At least 5 seeds per condition.
- Bootstrap 95% confidence intervals over test sentences.
- Paired comparison across held-out sessions for random against active.
- Thresholds, splits and the primary metric are frozen in `PREREGISTRATION.md` and committed before the first held-out evaluation.

## Device-realism stress tests

Each test is run on the best calibrated model from the main experiment, with no retraining unless stated.

| Test | Manipulation | Reported as |
| --- | --- | --- |
| Streaming | Causal inference in 80 ms chunks on one CPU core | Real-time factor and delay from neural input to phoneme output |
| Channel dropout | Zero 10%, 25% and 50% of channels at test time | Error rate against fraction dropped |
| Drift | Calibrate on session d, test on sessions d+1 to d+5 with no recalibration | Error rate against days since calibration |
| Feature bit depth | Quantise input features to 8, 6 and 4 bits | Error rate against bits per sample |
| Channel budget | Keep the best 128, 64 and 32 channels | Error rate against channel count |
| Model size | 8-bit weight quantisation | Error rate and memory footprint |

A second run repeats channel dropout and bit depth with those corruptions also applied during calibration, to show how much robustness training recovers.

## Stretch goal: second modality

The same calibration recipe is rerun on functional ultrasound recordings to test whether it depends on the signal type. This is the first item to cut if time runs short.

- **Data:** the [fUS closed-loop BMI dataset](https://data.caltech.edu/records/pa710-cdn95): two macaques, 2 Hz power Doppler images of posterior parietal cortex, up to eight movement directions.
- **Task:** classify intended movement direction per trial.
- **Changes to the model:** a small convolutional adapter replaces the linear one, and a classification head replaces CTC. The shared encoder and the calibration loop stay the same.
- **Experiment:** pretrain on one animal’s early sessions, then calibrate on held-out sessions and on the other animal. Report accuracy against number of calibration trials.
- **Licence:** CC BY-NC 4.0. Do not redistribute derived data, and note the non-commercial term in the README.

## Repository layout and engineering standards

Suggested repository name: `calib-speech-bci`.

```
calib-speech-bci/
  README.md              # claim, headline figure, quickstart
  SPEC.md                # this document
  PREREGISTRATION.md     # frozen thresholds, splits, primary metric
  pyproject.toml
  Makefile               # make data | train | calibrate | figures
  configs/               # one YAML per experiment
  scripts/
    download_data.py     # fetches each dataset, verifies checksums
    make_splits.py       # writes split manifests to splits/
  splits/                # committed JSON manifests, no neural data
  src/calib_bci/
    data/                # loaders per dataset, common batch format
    models/              # adapter, encoder, heads
    pretrain.py
    calibrate.py
    selectors/           # random, coverage, uncertainty, info gain
    eval/                # PER, WER, calibration curves, bootstrap
    stress/              # streaming, dropout, drift, quantisation
  tests/
  notebooks/             # figure generation only
  paper/                 # write-up source and figures
  results/               # small CSVs of final metrics
```

Standards:

- Every figure in the write-up is regenerated by `make figures` from CSVs in `results/`.
- No neural data in the repository. Download scripts and split manifests only.
- Seeds, config and git commit are logged with every run.
- Unit tests cover the split logic, the selectors and the metrics. A test asserts that calibration and test sentences never overlap.
- CI runs lint and tests on a tiny synthetic dataset.
- Code under the MIT licence. Each dataset’s licence is listed in the README.

## Milestones

The plan assumes 8 weeks of part-time work and one GPU. Each milestone has an exit criterion; do not start the next one until it is met.

| Week | Work | Exit criterion |
| --- | --- | --- |
| 1 | Data download, loaders, split manifests, synthetic-data CI | Tests pass; split manifests committed |
| 2 | Reproduce a published baseline on Brain-to-Text ‘25 | Validation error within 10% relative of the released RNN baseline |
| 3 | Multi-session pretraining with per-session adapters | Pretrained model beats the single-session baseline on validation sessions |
| 4 | Calibration sweep with random selection; freeze `PREREGISTRATION.md` | Calibration curve for every non-active condition on validation sessions |
| 5 | Active selectors and the simulation loop | All four selectors run end to end with 5 seeds |
| 6 | Held-out-session and held-out-person evaluation, including Podcast ECoG | Final numbers with confidence intervals in `results/` |
| 7 | Stress tests | All six stress tables filled |
| 8 | Write-up, README, benchmark submission | `make figures` reproduces every figure from a clean clone |

The stretch goal adds about 2 weeks after week 8.

## Risks and fallbacks

| Risk | How it shows up | Fallback |
| --- | --- | --- |
| Too few participants for a cross-person claim | Leave-one-person-out has very few folds | Make held-out sessions the primary claim; report cross-person as exploratory |
| Baseline does not reproduce | Week 2 exit criterion missed | Start from the pretrained RNN baseline released with the Brain-to-Text ‘25 data |
| Active selection shows no gain | Random and active curves overlap | Report the null with confidence intervals; analyse whether the pool was too small or too uniform |
| Prior work already covers the result | A new paper reports the same calibration curve | Reposition on active selection and the stress tests, and cite the paper as a baseline |
| Compute runs out | Pretraining sweep exceeds budget | Cap encoder size; drop the self-supervised ablation first |
| Dataset terms restrict reuse | Licence forbids sharing derived features | Ship download and preprocessing scripts only |

## Deliverables and definition of done

- A public repository matching the layout above.
- The headline calibration-curve figure at the top of the README, with the one-sentence claim and its number.
- A 4 to 6 page write-up in `paper/`, including a section on what did not work.
- `PREREGISTRATION.md`, with a commit date earlier than the first held-out evaluation.
- A Brain-to-Text benchmark submission, if late entries are accepted.
- A model card stating data sources, intended use (research only) and known limits.

Done means:

- [ ] A clean clone plus `make data && make figures` reproduces every figure.
- [ ] Every number in the write-up traces to a CSV in `results/`.
- [ ] Each hypothesis is marked supported, not supported or inconclusive against its frozen threshold.
- [ ] CI is green.
- [ ] Dataset licences are listed and respected.

## Sources

- [Data for: An accurate and rapidly calibrating speech neuroprosthesis](https://datadryad.org/dataset/doi:10.5061/dryad.dncjsxm85) (Dryad)
- [Inner speech in motor cortex and implications for speech neuroprostheses](https://datadryad.org/dataset/doi:10.5061/dryad.gf1vhhn1j) (Dryad)
- [The “Podcast” ECoG dataset](https://pmc.ncbi.nlm.nih.gov/articles/PMC11844552) (preprint) and its [OpenNeuro record](https://openneuro.org/datasets/ds005574)
- [Dataset for: Decoding Motor Plans Using a Closed-Loop Ultrasonic Brain-Machine Interface](https://data.caltech.edu/records/pa710-cdn95) (CaltechDATA)
- [Brain-to-Text ‘25 competition](https://www.kaggle.com/competitions/brain-to-text-25) (Kaggle)
- [A cross-species neural foundation model for end-to-end speech decoding](https://arxiv.org/abs/2511.21740) (BIT)
- [BrainWhisperer](https://arxiv.org/abs/2603.13321)
- [Do Speech BCIs Need Larger Models?](https://arxiv.org/abs/2610.23175)
