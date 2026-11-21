"""Recompute the reported reliability / BP metrics from the saved held-out predictions.

No model is refitted. Run from anywhere:  python scripts/verify_results.py
Positive class for every classification metric: 1 = reliable PPG heart-rate estimate
(|HR_PPG - HR_ECG| <= 5 bpm). "Unreliable" metrics treat class 0 as the detection target.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats as st
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / 'results' / 'predictions'
TAB = ROOT / 'results' / 'tables'
MIN_EACH = 5      # participant is eligible with >= 5 windows of each class
N_BOOT = 5000


def load(name):
    return pd.read_csv(PRED / f'heldout_predictions_{name}.csv.gz', dtype={'subject': str, 'fold': str})


def eligible(d):
    for s, g in d.groupby('subject'):
        if (g.y == 1).sum() >= MIN_EACH and (g.y == 0).sum() >= MIN_EACH:
            yield s, g


def pooled_row(d):
    y, p = d.y.values, d.p.values
    yh = (p >= d.thr.values).astype(int)          # threshold chosen inside each training fold
    tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    sens, spec = tp / (tp + fn), tn / (tn + fp)
    return dict(n_windows=len(y), n_unreliable=int((y == 0).sum()), prevalence_reliable=y.mean(),
                auroc=roc_auc_score(y, p), auprc_reliable=average_precision_score(y, p),
                auprc_unreliable=average_precision_score(1 - y, 1 - p),
                sensitivity_reliable=sens, specificity_unreliable_rejected=spec,
                balanced_accuracy=(sens + spec) / 2, tn=tn, fp=fp, fn=fn, tp=tp)


def participant_rows(d):
    rows = []
    for s, g in eligible(d):
        r = pooled_row(g)
        r['subject'] = s
        rows.append(r)
    return pd.DataFrame(rows)


def paired(dA, dB, seed=0):
    """Mean within-participant AUROC(B) - AUROC(A), participant bootstrap CI, Wilcoxon p."""
    a = {s: roc_auc_score(g.y, g.p) for s, g in eligible(dA)}
    b = {s: roc_auc_score(g.y, g.p) for s, g in eligible(dB)}
    diff = np.array([b[s] - a[s] for s in a])
    rng = np.random.default_rng(seed)
    bs = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(N_BOOT)]
    lo, hi = np.quantile(bs, [.025, .975])
    return dict(mean_participant_dAUROC=diff.mean(), ci_lo=lo, ci_hi=hi,
                p_wilcoxon=st.wilcoxon(diff).pvalue, n_participants=len(diff),
                n_B_better=int((diff > 0).sum()))


def pooled_delta(dA, dB, seed=0, n_boot=2000):
    """Pooled-window AUROC(B) - AUROC(A) with a participant-cluster bootstrap CI."""
    assert (dA.win_id.values == dB.win_id.values).all()
    subs = dA.subject.unique()
    idx = {s: np.flatnonzero(dA.subject.values == s) for s in subs}
    y, pa, pb = dA.y.values, dA.p.values, dB.p.values
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        i = np.concatenate([idx[s] for s in rng.choice(subs, len(subs))])
        if len(np.unique(y[i])) == 2:
            out.append(roc_auc_score(y[i], pb[i]) - roc_auc_score(y[i], pa[i]))
    lo, hi = np.quantile(out, [.025, .975])
    return dict(pooled_dAUROC=roc_auc_score(y, pb) - roc_auc_score(y, pa), pooled_ci_lo=lo, pooled_ci_hi=hi)


MODELS = [('hgb_A', 'A: morphology + quality', 'gradient boosting'),
          ('hgb_B', 'B: A + pressure', 'gradient boosting'),
          ('hgb_B_norm', 'B_norm: B + session-normalised pressure', 'gradient boosting'),
          ('hgb_C', 'C: pressure only', 'gradient boosting'),
          ('lr_A', 'A: morphology + quality', 'logistic regression'),
          ('lr_B', 'B: A + pressure', 'logistic regression'),
          ('lr_B_norm', 'B_norm: B + session-normalised pressure', 'logistic regression'),
          ('lr_C', 'C: pressure only', 'logistic regression'),
          ('lr_D', 'D: single template-correlation heuristic', 'logistic regression')]


def main():
    P = {m: load(f'primary_{m}') for m, _, _ in MODELS}
    ref = P['hgb_A']
    for d in P.values():                          # leakage / alignment checks
        assert (d.win_id.values == ref.win_id.values).all()
        assert (d.y.values == ref.y.values).all()
        assert (d.fold.astype(int) == d.subject.astype(int)).all()

    metrics, per = [], []
    for m, label, algo in MODELS:
        pp = participant_rows(P[m])
        pp.insert(0, 'algorithm', algo)
        pp.insert(0, 'model', label)
        per.append(pp)
        metrics.append(dict(model=label, algorithm=algo, **pooled_row(P[m]),
                            participant_mean_auroc=pp.auroc.mean(), participant_median_auroc=pp.auroc.median(),
                            participant_mean_auprc_unreliable=pp.auprc_unreliable.mean(),
                            participant_mean_balanced_accuracy=pp.balanced_accuracy.mean(), n_eligible_participants=len(pp)))
    pd.DataFrame(metrics).to_csv(TAB / 'rq3_metrics.csv', index=False, float_format='%.5f')
    pd.concat(per).to_csv(TAB / 'rq3_participant_metrics.csv', index=False, float_format='%.5f')

    # Sensitivity analyses: same A-vs-B contrast, participant-level and pooled
    W = pd.read_csv(ROOT / 'data_derived' / 'windows_raw_bandpass.csv.gz', usecols=['win_id', 'no_ppg_hr'])
    has_hr = set(W.win_id[W.no_ppg_hr == 0])
    sets = [('primary: 5 bpm threshold', P['hgb_A'], P['hgb_B'], 'gradient boosting')]
    for tag, name in [('thr3', '3 bpm threshold'), ('thr10', '10 bpm threshold'), ('spec5', 'spectral HR label (5 bpm)'),
                      ('providedAC', 'dataset-provided AC signal'), ('lowpvar', 'low within-window pressure variation')]:
        sets.append((name, load(f'sens_{tag}_A'), load(f'sens_{tag}_B'), 'gradient boosting'))
    sets.append(('post hoc: windows without a PPG HR removed from evaluation',
                 P['hgb_A'][P['hgb_A'].win_id.isin(has_hr)], P['hgb_B'][P['hgb_B'].win_id.isin(has_hr)], 'gradient boosting'))
    sets.append(('secondary: logistic regression', P['lr_A'], P['lr_B'], 'logistic regression'))
    rows = []
    for name, a, b, algo in sets:
        a, b = a.reset_index(drop=True), b.reset_index(drop=True)
        rows.append(dict(analysis=name, algorithm=algo, n_windows=len(a), n_unreliable=int((a.y == 0).sum()),
                         pooled_auroc_A=roc_auc_score(a.y, a.p), pooled_auroc_B=roc_auc_score(b.y, b.p),
                         **paired(a, b), **pooled_delta(a, b)))
    pd.DataFrame(rows).to_csv(TAB / 'sensitivity_analysis.csv', index=False, float_format='%.5f')

    # Leakage control: shuffled labels
    for k in 'AB':
        d = load(f'leak_permuted_{k}')
        print(f'shuffled-label pooled AUROC, model {k}: {roc_auc_score(d.y, d.p):.3f}')

    # RQ4, exploratory blood pressure (one row per session)
    bA = pd.read_csv(PRED / 'heldout_predictions_bp_ridge_A.csv', dtype={'subject': str})
    bB = pd.read_csv(PRED / 'heldout_predictions_bp_ridge_B.csv', dtype={'subject': str})
    assert (bA[['subject', 'session', 'y']] == bB[['subject', 'session', 'y']]).all().all()
    bp = []
    for name, pred in [('constant baseline (training-participant mean)', bA.base), ('ridge A: PPG features', bA.p),
                       ('ridge B: PPG + pressure features', bB.p)]:
        err = (bA.y - pred).abs()
        bp.append(dict(model=name, status='exploratory', n_sessions=len(bA), n_participants=bA.subject.nunique(),
                       mae_mmHg_mean_of_participants=err.groupby(bA.subject).mean().mean(), mae_mmHg_pooled_sessions=err.mean(),
                       rmse_mmHg_pooled_sessions=np.sqrt((err ** 2).mean())))
    pd.DataFrame(bp).to_csv(TAB / 'rq4_exploratory_bp.csv', index=False, float_format='%.3f')

    print(pd.DataFrame(metrics)[['model', 'algorithm', 'auroc', 'auprc_unreliable', 'balanced_accuracy']].round(3).to_string(index=False))
    print(pd.DataFrame(rows).drop(columns='algorithm').round(4).to_string(index=False))
    print(pd.DataFrame(bp).round(3).to_string(index=False))


if __name__ == '__main__':
    main()
