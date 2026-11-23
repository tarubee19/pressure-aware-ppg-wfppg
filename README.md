# Pressure-aware PPG analysis on WF-PPG

How does wrist contact pressure change the shape of a photoplethysmogram (PPG), and does knowing the pressure help decide whether a PPG heart-rate estimate can be trusted?

A student research project on the public WF-PPG dataset, with participant-level statistics and leave-one-participant-out evaluation.

> **Scope.** The pressure here is the reading of a load cell in a wrist clamp, in uncalibrated units. It is not arterial pressure and not earlobe-cuff pressure. This project does not validate any blood-pressure device and makes no clinical claim.

## Motivation

Optical sensors press against the skin, and that pressure changes the signal. A wearable that applies or measures pressure needs to know whether the waveform depends on pressure in a consistent way across people, and whether the pressure reading adds anything to what the waveform already shows.

## Research question

> How does contact pressure change PPG waveform morphology, and does adding pressure improve participant-independent judgment of whether a PPG heart-rate estimate is reliable?

## Key findings

1. **Pressure is associated with waveform shape, with large differences between people.** Across all beats, higher pressure went with a longer rise time (mean participant Spearman ρ = +0.22), a later systolic peak (+0.26) and a more negative downslope (−0.26). Within a session those timing effects were much weaker (about 0.05), and the clearest effect was that pulse amplitude fell as pressure rose (−0.23).
2. **Part of the within-session association follows time.** Pressure drifts during a session. Removing a linear time trend shrank the amplitude effect from about −0.23 to −0.15; it stayed significant.
3. **Adding pressure did not improve reliability classification.** Primary endpoint, mean per-participant AUROC(B) − AUROC(A): **−0.0001** (95% CI −0.0067 to +0.0064, Wilcoxon p = 0.87, 22 participants).
4. **Pressure alone was weak.** Pooled AUROC 0.53, against 0.78 for PPG morphology and quality features.
5. **Exploratory blood-pressure models did not beat a constant guess.**

Finding 1 agrees with earlier work and is not a new discovery. See [literature and novelty](docs/literature_and_novelty.md).

![Research pipeline](docs/figures/research_pipeline.png)

## Dataset

[WF-PPG](https://doi.org/10.6084/m9.figshare.27011998) (Ho et al., *Scientific Data*, 2025; CC BY 4.0): simultaneous wrist and fingertip PPG, clamp pressure, chest ECG, SpO2 and one cuff blood-pressure reading per session, from 27 young healthy adults (165 sessions, 100 Hz). Raw data are **not** included here. See [dataset and ethics](docs/dataset_and_ethics.md).

## Methodology

- Wrist green PPG, zero-phase 0.5–8 Hz band-pass, beat-by-beat foot and peak detection.
- 11 morphology, 12 signal-quality and 9 pressure features. RQ1 uses single beats; reliability models use 8 s windows with a 4 s step.
- A window is **reliable** if PPG heart rate is within 5 bpm of ECG heart rate. ECG is used only for this label.
- The participant, not the window, is the unit of inference.

Details: [methodology](docs/methodology.md) and the [analysis plan](docs/analysis_plan.md), written before the confirmatory analyses.

## Experimental design

![Experimental design](docs/figures/experimental_design.png)

9,498 windows were created; 348 were excluded (flat pressure 174, pressure artefact 57, unusable ECG session 75, invalid ECG window 42), leaving **9,150** windows, of which 1,133 (12.4%) are unreliable.

## Results

### Reliability classification (held-out participants)

The positive class is **reliable**. "AUPRC unreliable" scores detection of the minority class (chance level 0.124). Thresholds are chosen on training participants only.

| Model (gradient boosting unless noted) | Pooled AUROC | AUPRC unreliable | Sensitivity | Specificity | Balanced accuracy | Mean participant AUROC |
|---|---|---|---|---|---|---|
| A: morphology + quality | 0.780 | 0.535 | 0.764 | 0.645 | 0.705 | 0.820 |
| B: A + pressure | 0.771 | 0.532 | 0.782 | 0.650 | 0.716 | 0.820 |
| C: pressure only | 0.531 | 0.160 | 0.817 | 0.291 | 0.554 | 0.572 |
| D: template correlation (logistic) | 0.738 | 0.482 | 0.794 | 0.587 | 0.690 | 0.757 |

*Sensitivity* = reliable windows accepted; *specificity* = unreliable windows rejected. Confusion matrices and logistic-regression results are in [`rq3_metrics.csv`](results/tables/rq3_metrics.csv).

![Model comparison](results/figures/reliability_model_comparison.png)

Model B has a slightly higher balanced accuracy and a slightly lower AUROC than A. Neither difference is evidence that pressure helps; the pre-specified test is the paired AUROC difference.

![Participant heterogeneity](results/figures/participant_heterogeneity.png)

### Pressure and morphology

![Pressure and morphology](results/figures/pressure_morphology.png)

The fingertip channel, which is not under the wrist clamp, showed no association that survived multiple-comparison correction. The wrist–finger difference was significant for seven of 11 features, not including amplitude.

![Wrist versus finger](results/figures/wrist_vs_finger.png)

### Sensitivity analyses

![Sensitivity analyses](results/figures/sensitivity_analysis.png)

No alternative definition gave a reliable gain from pressure. Some pooled comparisons were slightly *worse* with pressure.

About 18% of unreliable windows (209 of 1,133) have no detectable PPG heart rate at all. Removing them from the evaluation lowers model A's pooled AUROC from 0.780 to 0.731, so part of the discrimination comes from these easy cases. The primary result is unchanged.

### Exploratory blood-pressure analysis

| Model (162 sessions, 27 participants) | Systolic MAE, mmHg |
|---|---|
| Constant: mean of the training participants | 8.36 |
| Ridge on PPG features | 8.53 |
| Ridge on PPG + pressure features | 8.63 |

MAE is averaged per participant first. This analysis is not a blood-pressure estimator.

## Interpretation

Contact pressure is worth controlling or recording when waveform shape matters. In this dataset, at this sample size, the pressure reading did not add reliability information beyond what PPG-derived features already carried. That is a null result for this setup, not proof that pressure is never useful.

## Limitations

Small healthy cohort, one device and one wrist site, uncalibrated pressure, pressure entangled with time and session, imbalanced labels, simple beat detection, no earlobe data and no blood-pressure device validation. Full list: [limitations](docs/limitations.md).

## Reproducibility

```bash
git clone https://github.com/tarubee19/pressure-aware-ppg-wfppg.git
cd pressure-aware-ppg-wfppg
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

pytest -q tests                    # 15 tests on synthetic signals
python scripts/verify_results.py   # recompute metric tables from saved held-out predictions
python scripts/make_figures.py     # redraw result figures
python scripts/make_diagrams.py    # redraw method diagrams
python scripts/rerun_primary.py    # refit models A and B (about 10-15 min on 2 CPUs)
```

None of these need the raw data. To rebuild features from scratch, download the WF-PPG archive from Figshare and either

- open [`notebooks/WFPPG_analysis.ipynb`](notebooks/WFPPG_analysis.ipynb) in Google Colab and run the cells in order (it downloads the data and writes to your Google Drive), or
- set `WFPPG_DATA_DIR` to the extracted `WF-PPG (3rd)` folder and run `python scripts/time_confounding.py`, which builds the feature tables first.

The notebook is the record of the original run and keeps its outputs. Its report cell contains earlier wording; [`reports/final_report.md`](reports/final_report.md) is the current version. Refitting gradient boosting with other library versions gives close but not identical probabilities (correlation 0.997 in our check; pooled AUROC within 0.002).

## Repository structure

```
docs/          question, plan, methods, data and ethics, literature, limitations, QA audit
notebooks/     original Colab analysis notebook, with outputs
src/           signal processing, features, models and statistics used by the analysis
scripts/       verification, sensitivity check and figure code
tests/         unit and leakage tests
data_derived/  per-window features (derived from WF-PPG, CC BY 4.0)
results/       tables, figures and held-out predictions
reports/       final report and short summary
```

`src/` keeps the module names the notebook uses: `wf_signal` (preprocessing and features), `wf_stats` (statistics), `wf_models` (models and evaluation), `wf_pipeline`, `wf_io`, `wf_audit`, `wf_config`.

## Data access and licensing

Code is under the [MIT License](LICENSE). The files in `data_derived/` and `results/` are derived from WF-PPG, which is licensed CC BY 4.0 by its authors; reuse them with attribution to the dataset.

## Citation

Please cite the dataset:

> Ho, M. Y., Pham, H. M., Saeed, A., & Ma, D. (2025). WF-PPG: A wrist-finger dual-channel dataset for studying the impact of contact pressure on PPG morphology. *Scientific Data*, 12, 200. https://doi.org/10.1038/s41597-025-04453-7

For this repository, see [`CITATION.cff`](CITATION.cff). Thanks to the WF-PPG authors for releasing their data.
