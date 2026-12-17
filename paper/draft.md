# How much calibration does a pretrained speech decoder need?

Draft skeleton. Sections marked *pending* need real-data results. Every number must trace to a CSV in
`results/`.

## Summary

*Pending.* One sentence with the claim, its number and its interval.

## Background

Published intracortical decoders reach low word error rates using many hours of recordings per
person, and they degrade as recordings drift. Training across participants has been shown to help
([BIT](https://arxiv.org/abs/2511.21740), [BrainWhisperer](https://arxiv.org/abs/2603.13321)). This
work measures the calibration curve under one fixed protocol and asks whether the choice of
calibration sentences changes it.

## Methods

- **Splits and leakage rules:** `PREREGISTRATION.md` and `src/calib_bci/data/splits.py`.
- **Model:** per-session adapter, causal encoder, CTC head. The GRU comparison has the same number of
  parameters.
- **Conditions:** from scratch, naive fine-tune, adapter with random selection, adapter with active
  selection, zero-shot, full-history ceiling.
- **Active selection:** the selector sees sentence text only. A recording is revealed after its
  sentence is chosen, and the new sentences are scored before the model trains on them.
- **Statistics:** session-level bootstrap intervals and an exact paired sign-flip test.

## Results

*Pending:* calibration curve, selector comparison, stress tests, verdict per hypothesis.

## What did not work

*Pending.* Include null results and abandoned settings.

## Limits

- Few participants. The held-out-session result is the primary claim.
- Held-out T15 sessions are short, so the right end of the curve rests on fewer sessions.
- Selection is limited to sentences that were actually recorded that day. That makes any gain a lower
  bound on free prompt choice.
- Podcast ECoG is a listening task.
