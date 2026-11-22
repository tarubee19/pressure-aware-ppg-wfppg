# Methodology

## Signal processing
- Input: wrist green-channel PPG (`PPG_Wrist_G`) at 100 Hz, zero-phase 3rd-order Butterworth band-pass, 0.5–8 Hz. The dataset's own AC signal is used as a sensitivity analysis.
- Beats: systolic peaks at least 0.4 s apart with prominence ≥ 0.3 SD; the foot is the minimum before each peak; beats outside 0.4–1.5 s are invalid.
- Pressure artefacts (transient spikes, negative excursions) are masked. Sessions with flat pressure (SD < 0.5 units) are excluded from every pressure analysis.
- ECG: R-peaks on a 5–25 Hz band-passed signal. A window has a reference heart rate only with ≥ 5 R-peaks, no gap > 2 s, 40–160 bpm and RR coefficient of variation ≤ 0.25.

## Features
11 morphology, 12 signal-quality and 9 pressure features. Exact definitions: [feature_definitions.md](feature_definitions.md). Code: [`src/wf_signal.py`](../src/wf_signal.py).

## Labels
PPG heart rate is 60 / median inter-beat interval in the window (needs ≥ 3 peaks). A window is *reliable* if it is within 5 bpm of the ECG heart rate. Windows without a PPG heart rate count as unreliable.

## RQ1 and RQ2: statistics
- One Spearman correlation per participant between per-beat pressure and each feature (47,543 beats in RQ1).
- Across participants: one-sample t-test on Fisher-z values, 95% confidence interval, 95% prediction interval, Wilcoxon and sign tests, Holm correction across the 11 features (Benjamini–Hochberg also reported).
- Variants: all beats pooled; within session (session means removed); session level (6–7 points per participant).
- Sensitivity: quadratic pressure terms; random-slope mixed model.
- RQ2 repeats the analysis on fingertip features against wrist pressure, in sessions with valid wrist–finger alignment.
- **Added at final QA (post hoc):** rank-based partial correlations that remove session offsets and linear or quadratic time trends ([`scripts/time_confounding.py`](../scripts/time_confounding.py)).

## RQ3: reliability models
| Model | Inputs |
|---|---|
| A | morphology + quality |
| B | A + pressure |
| B_norm | B + pressure normalised to the participant's own distribution (needs the held-out participant's unlabelled pressure) |
| C | pressure only |
| D | template correlation only (logistic regression) |

- Learners: histogram gradient boosting (primary) and L2 logistic regression (secondary).
- Leave one participant out. Hyperparameters are chosen by grouped 5-fold cross-validation, and the decision threshold (Youden's J) from the inner out-of-fold predictions, both on training participants only. Imputation and scaling are fitted inside the training fold.
- ECG-derived and label-derived columns are blocked by a feature-name check.

## Evaluation
- **Primary:** per-participant AUROC(B) − AUROC(A), for participants with ≥ 5 windows of each class (22 of 27); participant bootstrap (5,000 draws) 95% CI and Wilcoxon signed-rank test.
- **Secondary:** pooled AUROC, AUPRC for each class, Brier score, sensitivity, specificity, balanced accuracy, confusion matrices. Pooled values weight participants by window count and are not the same quantity as the participant mean.
- **Leakage checks:** disjoint participants in every fold, shuffled labels (AUROC 0.48 and 0.49), and a deliberately leaky random window split (AUROC 0.87, not a valid estimate).

## RQ4: blood pressure (exploratory)
One row per session. Ridge regression with leave one participant out, compared with the mean of the training participants. Also within-participant mixed models with session order.
