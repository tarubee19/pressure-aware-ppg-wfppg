# Final QA audit (November 2026)

Scope: the saved code, notebook, feature tables and held-out predictions. The full study was not re-run and feature extraction from raw files was not repeated.

## Passed
| Check | Result |
|---|---|
| Fold assignment | Test fold equals participant in all prediction files; all have identical window order and labels |
| No window-level splits in primary analysis | Leave one participant out, nested grouped tuning, threshold from training data |
| Inputs | No ECG or label-derived columns among features |
| Shuffled labels | Pooled AUROC 0.478 (A), 0.489 (B) |
| Pooled metrics | Recomputed from predictions, identical to saved values |
| Primary endpoint | Recomputed: −0.000147, CI −0.0067 to +0.0064, p = 0.874, n = 22 |
| RQ1 correlations | Recomputed from beat features, identical |
| Blood-pressure baseline | Equals the training-participant mean |
| Analysis plan | SHA-256 matches the registry |
| Unit tests | 15 passed |
| Refit of models A and B | AUROC 0.7789 / 0.7688 versus saved 0.7803 / 0.7706; probability correlation 0.997, individual probabilities differ by up to 0.20 (different library versions) |
| Ablations, leaky split | Re-run; agree with saved values to within about 0.004 |

## Corrected or added in this version
1. The earlier sensitivity table reported **pooled** AUROC differences while the primary endpoint is a **participant mean**. Both are now shown.
2. The earlier text said RQ1 used window pressure; it used per-beat pressure.
3. "Pressure reshapes wrist PPG timing" was too strong: the pooled timing associations shrink sharply within session, and every prediction interval crosses zero. Wording is now associational.
4. "The finger shows no comparable association" now states exactly which differences are significant (not amplitude).
5. A time-confounding check was added (post hoc).
6. The effect of windows with no PPG heart rate is now reported.
7. Blood-pressure errors are labelled by how they are averaged (participant mean 8.36 / 8.53 / 8.63; pooled sessions 8.22 / 8.40 / 8.51 mmHg).
8. The notebook copy missing from the project folder is included here.

## Not resolved
- Mean pressure does not rise with session number as the paper's protocol description would suggest.
- Original library versions are unknown.
- Feature rebuilding from raw data was not re-verified.
- The literature search was not systematic.
