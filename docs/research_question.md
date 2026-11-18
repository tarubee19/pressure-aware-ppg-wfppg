# Research question

> How does contact pressure change PPG waveform morphology, and does adding pressure improve participant-independent judgment of whether a PPG heart-rate estimate is reliable?

| | Question | Status |
|---|---|---|
| RQ1 | Within participants, how do morphology features relate to wrist contact pressure? | Pre-specified, inferential |
| RQ2 | Does the fingertip channel, not under the clamp, show the same relationship? | Pre-specified control |
| RQ3 | Does adding pressure features improve held-out prediction of PPG heart-rate reliability? | Pre-specified; contains the primary endpoint |
| RQ4 | Can session blood pressure be estimated from PPG and pressure features? | Pre-specified as exploratory |

**Primary endpoint:** mean over participants of AUROC(model B) − AUROC(model A), gradient boosting, 8 s windows, 5 bpm threshold, leave-one-participant-out.

The [analysis plan](analysis_plan.md) was written after a descriptive data audit and before any pressure–morphology statistics, reliability labels or models. Its SHA-256 (`f5c7f2478726f1172a63db97539735d29f6c65ae1218f022d8f25f23d20b51a6`) is recorded in [`research_question_registry.json`](research_question_registry.json). This is a self-recorded freeze, not a registration with an external registry.
