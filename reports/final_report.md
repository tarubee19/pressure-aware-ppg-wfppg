# Pressure-aware PPG analysis on WF-PPG: final report

Updated 2026-11-23 after final QA. Numbers come from the files in [`results/`](../results/). Contact pressure is the uncalibrated load-cell reading of a wrist clamp. It is not arterial or earlobe-cuff pressure, and nothing here validates a blood-pressure device or supports a clinical claim.

## 1. Question
How does contact pressure change PPG waveform morphology, and does adding pressure improve participant-independent judgment of whether a PPG heart-rate estimate is reliable?

## 2. Data
WF-PPG (Ho et al., 2025; CC BY 4.0): 27 participants, 165 sessions, 100 Hz. Exclusions: 3 flat-pressure sessions (all pressure analyses), 2 sessions with unusable ECG (reliability), pressure artefacts, windows without a valid ECG reference, and 14 sessions failing wrist–finger synchrony (finger comparison only). Reliability analysis: 9,150 of 9,498 windows; 87.6% reliable.

## 3. Methods in brief
See [methodology](../docs/methodology.md). Participants are the unit of inference. Reliability models are tested on participants never seen in training.

## 4. Confirmatory (pre-specified) results

### 4.1 Primary endpoint
Gradient boosting, mean per-participant AUROC(B) − AUROC(A) = **−0.0001** (95% CI −0.0067 to +0.0064; Wilcoxon p = 0.87; n = 22; B higher in 13). **Adding pressure did not demonstrate an improvement.**

### 4.2 RQ1: pressure and morphology (27 participants, 47,543 beats)
Mean participant Spearman correlation. The "linear time removed" columns are a post hoc check.

| Feature | All beats ρ [95% CI] | Holm p | Within session ρ [95% CI] | Holm p | Linear time removed ρ | Holm p |
|---|---|---|---|---|---|---|
| Pulse amplitude | -0.136 [-0.261, -0.007] | 0.196 | -0.232 [-0.302, -0.161] | <0.001 | -0.153 | <0.001 |
| Rise time | +0.218 [+0.114, +0.317] | 0.002 | +0.046 [+0.004, +0.089] | 0.101 | +0.027 | 0.116 |
| Width at 50% | +0.133 [+0.052, +0.212] | 0.018 | +0.086 [+0.044, +0.128] | 0.002 | +0.036 | 0.033 |
| Normalised area | +0.110 [+0.043, +0.175] | 0.018 | +0.072 [+0.041, +0.103] | <0.001 | +0.036 | 0.016 |
| Max upslope | -0.050 [-0.145, +0.047] | 0.600 | +0.064 [+0.010, +0.117] | 0.101 | +0.042 | 0.103 |
| Max downslope | -0.258 [-0.352, -0.160] | <0.001 | -0.058 [-0.088, -0.028] | 0.003 | -0.036 | 0.004 |
| Peak position | +0.262 [+0.138, +0.378] | 0.002 | +0.059 [+0.010, +0.107] | 0.101 | +0.037 | 0.103 |
| Diastolic peak ratio | +0.024 [-0.010, +0.058] | 0.456 | +0.057 [+0.024, +0.089] | 0.008 | +0.032 | 0.034 |
| Diastolic peak prominence | +0.021 [-0.020, +0.062] | 0.600 | +0.046 [+0.006, +0.087] | 0.101 | +0.027 | 0.103 |
| Skewness | -0.085 [-0.168, -0.001] | 0.196 | -0.087 [-0.128, -0.045] | 0.002 | -0.043 | 0.018 |
| Kurtosis | -0.074 [-0.138, -0.010] | 0.152 | +0.004 [-0.021, +0.030] | 0.727 | +0.012 | 0.174 |

- All beats: five effects survive Holm correction (rise time, width, area, downslope, peak position).
- Within session: six survive (amplitude, width, area, downslope, diastolic peak ratio, skewness). They also survive removal of linear time, with smaller sizes.
- Session level (6–7 points per person): none survive.
- Every 95% prediction interval crosses zero in the all-beat analysis, so direction differs between people.
- Controlling session number in the pooled data, rise time (0.22 → 0.12), peak position (0.26 → 0.17) and downslope (−0.26 → −0.19) remain significant; width and area do not.

### 4.3 RQ2: finger control
Sessions with valid wrist–finger alignment.

| Feature | Wrist ρ | Finger ρ | Wrist − finger [95% CI] | Holm p (difference) |
|---|---|---|---|---|
| Pulse amplitude | -0.133 | -0.051 | +0.025 [-0.105, +0.154] | 1.000 |
| Rise time | +0.195 | -0.066 | +0.211 [+0.107, +0.310] | 0.004 |
| Width at 50% | +0.116 | -0.082 | +0.157 [+0.079, +0.234] | 0.004 |
| Normalised area | +0.096 | -0.109 | +0.134 [+0.057, +0.209] | 0.011 |
| Max upslope | -0.027 | +0.083 | -0.084 [-0.164, -0.003] | 0.175 |
| Max downslope | -0.237 | -0.095 | -0.178 [-0.275, -0.076] | 0.011 |
| Peak position | +0.237 | -0.055 | +0.253 [+0.129, +0.370] | 0.004 |
| Diastolic peak ratio | +0.031 | -0.011 | +0.017 [-0.045, +0.079] | 1.000 |
| Diastolic peak prominence | +0.027 | +0.016 | +0.004 [-0.062, +0.071] | 1.000 |
| Skewness | -0.069 | +0.114 | -0.121 [-0.204, -0.036] | 0.035 |
| Kurtosis | -0.051 | +0.086 | -0.106 [-0.174, -0.038] | 0.023 |

No fingertip association survives correction. The wrist–finger difference is significant for rise time, width, area, downslope, peak position, skewness and kurtosis, but **not amplitude**. The finger is a different site with a different waveform, so this is a control, not proof of mechanism.

## 5. Secondary results

### 5.1 Reliability metrics, pooled held-out windows
Positive class: reliable. GB = gradient boosting, LR = logistic regression. Sens. = reliable windows accepted, Spec. = unreliable windows rejected, at training-derived thresholds. Chance AUPRC is 0.876 (reliable) and 0.124 (unreliable).

| Model | Learner | AUROC | AUPRC reliable | AUPRC unreliable | Sens. | Spec. | Bal. acc. | TN / FP / FN / TP | Participant mean AUROC |
|---|---|---|---|---|---|---|---|---|---|
| A: morphology + quality | GB | 0.780 | 0.947 | 0.535 | 0.764 | 0.645 | 0.705 | 731 / 402 / 1892 / 6125 | 0.820 |
| B: A + pressure | GB | 0.771 | 0.942 | 0.532 | 0.782 | 0.650 | 0.716 | 736 / 397 / 1745 / 6272 | 0.820 |
| B_norm: B + session-normalised pressure | GB | 0.772 | 0.943 | 0.533 | 0.791 | 0.616 | 0.703 | 698 / 435 / 1678 / 6339 | 0.818 |
| C: pressure only | GB | 0.531 | 0.880 | 0.160 | 0.817 | 0.291 | 0.554 | 330 / 803 / 1470 / 6547 | 0.572 |
| A: morphology + quality | LR | 0.789 | 0.951 | 0.544 | 0.825 | 0.597 | 0.711 | 676 / 457 / 1402 / 6615 | 0.827 |
| B: A + pressure | LR | 0.780 | 0.946 | 0.537 | 0.845 | 0.607 | 0.726 | 688 / 445 / 1243 / 6774 | 0.826 |
| B_norm: B + session-normalised pressure | LR | 0.774 | 0.944 | 0.538 | 0.859 | 0.599 | 0.729 | 679 / 454 / 1134 / 6883 | 0.825 |
| C: pressure only | LR | 0.527 | 0.880 | 0.163 | 0.861 | 0.280 | 0.570 | 317 / 816 / 1117 / 6900 | 0.596 |
| D: single template-correlation heuristic | LR | 0.738 | 0.926 | 0.482 | 0.794 | 0.587 | 0.690 | 665 / 468 / 1653 / 6364 | 0.757 |

Participant-level values differ from pooled values and are the basis of the primary test. Per-participant sensitivity and specificity vary widely, so one threshold should not be assumed to transfer.

## 6. Sensitivity analyses
B − A under other definitions (gradient boosting except the last row). The last two rows were added at final QA.

| Analysis | n windows | Participant ΔAUROC [95% CI] | p | n | Pooled ΔAUROC [95% CI] |
|---|---|---|---|---|---|
| primary: 5 bpm threshold | 9150 | -0.0001 [-0.0067, +0.0064] | 0.87 | 22 | -0.0097 [-0.0237, +0.0018] |
| 3 bpm threshold | 9150 | +0.0004 [-0.0076, +0.0080] | 0.52 | 26 | -0.0107 [-0.0215, -0.0001] |
| 10 bpm threshold | 9150 | +0.0051 [-0.0057, +0.0185] | 0.71 | 16 | -0.0039 [-0.0171, +0.0048] |
| spectral HR label (5 bpm) | 9150 | -0.0007 [-0.0046, +0.0031] | 0.96 | 23 | -0.0078 [-0.0169, +0.0010] |
| dataset-provided AC signal | 9150 | -0.0008 [-0.0046, +0.0040] | 0.13 | 27 | -0.0021 [-0.0062, +0.0016] |
| low within-window pressure variation | 4575 | -0.0101 [-0.0219, +0.0028] | 0.09 | 16 | -0.0215 [-0.0369, -0.0080] |
| post hoc: windows without a PPG HR removed from evaluation | 8941 | +0.0001 [-0.0066, +0.0068] | 0.87 | 22 | -0.0118 [-0.0280, +0.0023] |
| secondary: logistic regression | 9150 | -0.0014 [-0.0081, +0.0046] | 0.90 | 22 | -0.0093 [-0.0189, -0.0006] |

- No analysis shows a participant-level gain.
- Pooled differences are slightly negative, with intervals excluding zero for the 3 bpm threshold, the low-pressure-variation subset and logistic regression.
- 209 unreliable windows (18.4%) have no PPG heart rate. Without them in the evaluation, model A's pooled AUROC is 0.731 instead of 0.780.
- Shuffled labels give AUROC 0.48–0.49. A leaky random window split gives 0.87, showing how optimistic non-participant-independent testing would be; it is not a result.
- Ablations (untuned): morphology only 0.71, quality only 0.76, morphology + quality 0.78.

## 7. Exploratory: blood pressure
162 sessions, 27 participants. Systolic MAE averaged per participant: constant baseline 8.36, PPG 8.53, PPG + pressure 8.63 mmHg (pooled over sessions: 8.22, 8.40, 8.51). Neither model beats the constant. The pressure model is worse than the PPG model (difference +0.11 mmHg, 95% CI +0.05 to +0.18). Blood pressure also tends to change with session order, which cannot be separated from the protocol. No conclusion about blood-pressure prediction is drawn.

## 8. Null findings
- Pressure did not improve reliability classification.
- Pressure alone was weak (pooled AUROC 0.53).
- Session-level morphology effects did not survive correction.
- Blood-pressure models did not beat a constant.

## 9. Limitations
See [limitations](../docs/limitations.md). The most important: 27 young healthy people, one device, uncalibrated pressure, and pressure entangled with time and session.

## 10. Relevance to pressure-based optical sensing
Contact pressure is associated with PPG shape, mostly amplitude within a session, so a pressure-applying sensor should record or control it. The effect differs between people, so a single pressure–waveform map should not be assumed. In this dataset, pressure telemetry added nothing to reliability classification beyond the PPG itself.

## 11. What this study does not show
- That pressure **causes** the observed changes.
- That pressure is never useful for quality assessment.
- Anything about earlobe sensing, cuff pressure or arterial pressure.
- That blood pressure can be estimated from these signals.
- Any performance in patients, older people or moving users.
- Novelty of the pressure–morphology relationship, which earlier work had established.
