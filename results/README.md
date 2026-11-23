# Results

Positive class in all classification metrics: **reliable** PPG heart rate (within 5 bpm of ECG).

| File in `tables/` | Content | Status |
|---|---|---|
| `dataset_audit.csv` | One row per session: duration, pressure, ECG and sync checks | descriptive |
| `exclusions.csv`, `window_flow.csv` | What was excluded and why | descriptive |
| `fold_assignments.csv` | Participant held out in each fold | |
| `rq1_pressure_morphology.csv` | Pooled, within-session and session-level correlations | pre-specified |
| `rq1_time_adjusted.csv` | Session and time adjustment | post hoc sensitivity |
| `rq1_per_participant_rho.csv`, `rq1_quadratic_effects.csv`, `rq1_mixed_model.csv` | Heterogeneity and alternative models | sensitivity |
| `pressure_structure_by_participant.csv` | How pressure varies within and between sessions | descriptive |
| `rq2_finger_control.csv` | Wrist, finger and difference | pre-specified control |
| `rq3_model_comparison.csv` | Paired model comparisons, including the primary endpoint (`hgb:B_minus_A`) | **primary** / secondary |
| `rq3_metrics.csv`, `rq3_participant_metrics.csv` | Full metrics and confusion matrices | secondary |
| `sensitivity_analysis.csv` | B − A under alternative definitions | sensitivity |
| `ablation_and_leakage.csv` | Feature ablations, shuffled labels, leaky split (saved from the original run) | sensitivity |
| `rq4_exploratory_bp.csv`, `rq4_bp_mixed_model.csv` | Blood pressure | **exploratory** |

`predictions/` holds held-out predictions (`win_id`, `subject`, `fold`, `y`, `p`, `thr`). `figures/` is drawn from the tables by `scripts/make_figures.py`. The `.json` files are summaries saved by the original run.
