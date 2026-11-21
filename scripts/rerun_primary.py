"""Refit the primary models A and B (leave-one-participant-out, nested tuning) from the saved window features.

Takes about 10-15 minutes on two CPU cores. Fitted folds are cached in logs/checkpoints/.
Gradient-boosting results can differ slightly between library versions, so this script reports
the agreement with the saved predictions and does not overwrite them.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import wf_models as M  # noqa: E402


def analysed_windows():
    ex = pd.read_csv(ROOT / 'results' / 'tables' / 'exclusions.csv', dtype={'subject': str})
    ex = ex[ex.scope == 'reliability']
    bad = set(zip(ex.subject.str.zfill(2), ex.session))
    W = pd.read_csv(ROOT / 'data_derived' / 'windows_raw_bandpass.csv.gz', dtype={'subject': str})
    W['subject'] = W.subject.str.zfill(2)
    in_bad = pd.Series([k in bad for k in zip(W.subject, W.session)], index=W.index)
    keep = (W.ecg_valid == 1) & (W.p_artifact == 0) & (W.p_flat_sess == 0) & ~in_bad & W.rel_5.notna()
    return W[keep].reset_index(drop=True)


def main():
    W = analysed_windows()
    print(f'{len(W)} windows, {W.subject.nunique()} participants, prevalence reliable {W.rel_5.mean():.4f}')
    for k in 'AB':
        new = M.run_loso(W, M.FEATURE_SETS[k], 'rel_5', 'hgb', k, str(ROOT / "logs" / "checkpoints"), tune=True)
        old = pd.read_csv(ROOT / 'results' / 'predictions' / f'heldout_predictions_primary_hgb_{k}.csv.gz')
        assert (old.win_id.values == new.win_id.values).all()
        print(f"model {k}: saved AUROC {M.block(old.y, old.p)['auroc']:.4f}, refit AUROC {M.block(new.y, new.p)['auroc']:.4f}, "
              f"correlation of probabilities {np.corrcoef(old.p, new.p)[0, 1]:.4f}, max |difference| {np.abs(old.p - new.p).max():.3f}")


if __name__ == '__main__':
    main()
