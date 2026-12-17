# Model card

**Status:** no model has been trained on real recordings yet. Fill in the results section after the
held-out evaluation.

**Model.** One linear input adapter per session, a causal transformer (or GRU) shared across
sessions, and a phoneme output layer trained with CTC. Input is binned neural features; output is
phoneme probabilities every 80 ms (40 ms for Podcast ECoG).

**Data sources.** Brain-to-Text '24 (participant T12), Brain-to-Text '25 (participant T15) and
Podcast ECoG (nine people). All are public, de-identified and released under CC0.

**Intended use.** Offline research on calibration. Not a medical device, and not for clinical or
real-time use with a person.

**Known limits.**

- Two intracortical participants cannot support a claim about new people in general. The
  held-out-session result is the primary one.
- Podcast ECoG is listening, not attempted speech.
- T12 features are z-scored per block, which uses the whole block. A live system would need a running
  estimate.
- All data is English.

**Results.** Pending.
