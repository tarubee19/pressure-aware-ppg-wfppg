# Limitations

## Data
- 27 young healthy participants; small for between-person generalisation.
- One device, one wrist site, one acquisition protocol.
- Pressure is uncalibrated, differs in scale between sessions, and is measured at the clamp rather than at the skin.
- No earlobe data and no pressure-cuff waveform.

## Design
- Pressure was not randomised. It is entangled with time, session, settling of the sensor and tissue, and possibly movement or posture. All pressure effects are **associations**, not causal effects.
- Within a session, pressure itself drifts with time (median |Spearman ρ| 0.48 across 161 sessions; median signed ρ −0.27). Removing time trends reduces the effect sizes but cannot remove every time-varying cause.
- Session numbering does not track mean pressure consistently (see [dataset notes](dataset_and_ethics.md)).

## Effects
- Correlations are small to modest, and every 95% prediction interval crosses zero: a new person may show no effect or the opposite one.
- Session-level analyses have 6–7 points per person; none survived correction, which reflects low power as much as anything.

## Reliability modelling
- Classes are imbalanced (12.4% unreliable); only 22 participants have enough of both classes for participant-level AUROC.
- 209 of 1,133 unreliable windows have no PPG heart rate at all and are easy to detect.
- Sensitivity and specificity at a fixed threshold vary greatly between participants.
- Overlapping windows are correlated; the participant is therefore the unit of inference.
- Beat detection is a simple peak-and-foot method; secondary-peak features are noisy.
- A null result for these features and models does not show pressure can never help.

## Statistics
- Only one endpoint is primary. Many other analyses were run and are secondary, sensitivity or exploratory.
- Several mixed-model fits had convergence warnings; participant-level summaries are the main evidence.
- Time adjustment and the no-heart-rate evaluation check were added after the results were known (post hoc).

## Clinical and device claims
- Blood-pressure analysis: one arm-cuff reading per session, confounded with session, no gain over a constant. **Exploratory only.**
- This work does not validate any blood-pressure measurement, any device, or any clinical use.

## Reproducibility
- Exact library versions of the original Colab run were not recorded. Refits with other versions differ slightly.
- Feature extraction from the raw files was not re-run during final QA; checks started from the saved feature tables and predictions.
