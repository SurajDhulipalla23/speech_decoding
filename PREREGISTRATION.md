# Preregistration

**This is a draft.** Nothing here is frozen yet. While `status` is `draft`, the code refuses to
open held-out sessions (`src/calib_bci/prereg.py`).

To freeze: reproduce the baseline, run the validation sweep (`stage: dev`), revise the values
below, set `status: frozen`, and commit. The commit must come before the first run with
`stage: final`.

```yaml
status: draft
primary_metric: phoneme error rate, greedy CTC, word-boundary token included
thresholds:
  rq1_minutes: 10            # calibration budget
  rq1_max_ratio: 1.2         # calibrated PER / full-history PER
  rq2_selector: uncertainty  # the single selector that decides RQ2
  rq2_min_saving: 0.25       # fraction of sentences saved against random
  rq3_channel_dropout: 0.25
  rq3_bits: 6
  rq3_max_increase: 0.20     # relative PER increase under each stressor
```

## Splits

Created by `scripts/make_splits.py` and committed under `splits/` before any training.

- Held out: the last 20% of each participant's sessions by date.
- Validation: the 15% of sessions just before those.
- Within an evaluation session: first 70% of trials are the pool, last 30% the test set. Pool
  sentences whose text appears in the test set are dropped. This was changed from dropping the
  test copies on 17 December 2026, from sentence text alone and before any model had seen an
  evaluation session: session 2025-03-14 would otherwise have kept 2 test sentences.
- Training sentences whose text appears in any evaluation test set are dropped.

For T15 the held-out sessions are 2024-07-19, 2024-07-21, 2024-07-28, 2025-01-10, 2025-01-12,
2025-03-14, 2025-03-16, 2025-03-30 and 2025-04-13 (from the published block log).

## Decisions

- **Verdicts.** A hypothesis is supported only if the whole 95% interval is on the passing side
  of its threshold, not supported if the whole interval is on the failing side, and
  inconclusive otherwise.
- **RQ1** uses random selection. PER at 10 minutes is interpolated in log minutes within each
  session. Sessions whose pool is shorter than 10 minutes are left out and counted.
- **RQ2** is decided by one named selector. The others are exploratory. Sentences-to-target is
  interpolated in log N, because the sweep doubles N at each step and could not otherwise
  resolve a 25% saving. If only one side reaches the target, the
  other is credited with its largest tested N. The saving in minutes is reported next to it.
- **RQ3** needs both stressors to pass.
- **Intervals** resample sessions, then seeds within sessions. Selector comparisons are paired
  by session and tested with an exact sign-flip test.
- **Full-history ceiling** trains from scratch on all of the participant's training sessions
  plus the calibration pools of the evaluation sessions.
- **Restarts.** If pretraining leaves one participant near chance while another is learned, it
  restarts from a new initialisation (`pretrain.collapse` in `configs/default.yaml`). The check
  uses training-session monitor trials only. Restarts are logged in the run's `pretrain.csv`.
