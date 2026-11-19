import os, pickle, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, KFold
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, roc_curve
from wf_signal import MORPH, QUALITY, PRESS, PRESS_NORM

P_LEVEL = ['p_mean', 'p_median', 'p_min', 'p_max', 'p_mean_sq']
P_DYN = ['p_std', 'p_range', 'p_slope', 'p_cv']
FEATURE_SETS = {'A': MORPH + QUALITY, 'B': MORPH + QUALITY + PRESS, 'B_norm': MORPH + QUALITY + PRESS + PRESS_NORM, 'C': PRESS,
                'D': ['tmpl_corr_mean'], 'M_only': MORPH, 'Q_only': QUALITY, 'A_plvl': MORPH + QUALITY + P_LEVEL, 'A_pdyn': MORPH + QUALITY + P_DYN}
FORBIDDEN_SUBSTR = ('ecg', 'hr_err', 'rel_', 'hr_ppg', 'hr_spec', 'no_ppg_hr', 'label', 'session', 'subject', 'w0', 't_s')
GRIDS = {'hgb': [dict(leaves=8), dict(leaves=24)], 'lr': [dict(C=c) for c in (0.01, 0.1, 1.0, 10.0)]}
FAST = {'hgb': dict(leaves=8), 'lr': dict(C=0.1)}

def assert_no_leak_features(cols):
    bad = [c for c in cols if any(s in c.lower() for s in FORBIDDEN_SUBSTR)]
    assert not bad, f'forbidden feature columns: {bad}'

def make_est(algo, prm, seed=0):
    if algo == 'hgb':
        return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=150, l2_regularization=1.0, min_samples_leaf=50, max_leaf_nodes=prm['leaves'], random_state=seed)
    return make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler(), LogisticRegression(C=prm['C'], max_iter=3000))

def youden_thr(y, p):
    fpr, tpr, thr = roc_curve(y, p); j = tpr - fpr; t = thr[int(np.argmax(j))]
    return float(min(t, 1.0)) if np.isfinite(t) else 1.0

def fit_select(algo, X, y, g, seed=0, n_inner=5, tune=True):
    if not tune:
        return make_est(algo, FAST[algo], seed).fit(X, y), FAST[algo], np.nan
    gkf = GroupKFold(n_splits=min(n_inner, len(np.unique(g)))); best = None
    for prm in GRIDS[algo]:
        oof = np.zeros(len(y))
        for tr, va in gkf.split(X, y, g):
            if len(np.unique(y[tr])) < 2:
                oof[va] = y[tr].mean(); continue
            oof[va] = make_est(algo, prm, seed).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[va])[:, 1]
        auc = roc_auc_score(y, oof)
        if best is None or auc > best[0]:
            best = (auc, prm, oof)
    return make_est(algo, best[1], seed).fit(X, y), best[1], youden_thr(y, best[2])

def run_loso(df, feats, label, algo, tag, ckpt_dir, seed=0, tune=True, n_inner=5):
    assert_no_leak_features(feats)
    os.makedirs(ckpt_dir, exist_ok=True)
    X = df[feats].reset_index(drop=True); y = df[label].values.astype(int); g = df['subject'].values; wid = df['win_id'].values
    out = []
    for s in sorted(np.unique(g)):
        fn = f'{ckpt_dir}/{tag}__{algo}__{s}.pkl'
        if os.path.exists(fn):
            out.append(pickle.load(open(fn, 'rb'))); continue
        te = g == s; tr = ~te
        assert set(g[tr]).isdisjoint(set(g[te])), 'participant leakage'
        if y[tr].min() == y[tr].max():
            continue
        final, prm, thr = fit_select(algo, X.loc[tr].reset_index(drop=True), y[tr], g[tr], seed, n_inner, tune)
        p = final.predict_proba(X.loc[te])[:, 1]
        res = pd.DataFrame(dict(win_id=wid[te], subject=s, fold=s, y=y[te], p=p, thr=thr, algo=algo, model=tag, params=str(prm)))
        pickle.dump(res, open(fn, 'wb')); out.append(res)
    return pd.concat(out, ignore_index=True)

def run_random_cv(df, feats, label, algo='hgb', k=5, seed=0):
    """Deliberately LEAKY window-level random K-fold (same participants in train and test) - only to quantify optimism."""
    X = df[feats].reset_index(drop=True); y = df[label].values.astype(int); oof = np.zeros(len(y))
    for tr, te in KFold(k, shuffle=True, random_state=seed).split(X):
        oof[te] = make_est(algo, FAST[algo], seed).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
    return pd.DataFrame(dict(win_id=df['win_id'].values, subject=df['subject'].values, y=y, p=oof, thr=np.nan, algo=algo, model='leaky_random_cv'))

def block(y, p, thr=None):
    y = np.asarray(y); p = np.asarray(p); o = dict(n=int(len(y)), prev=float(y.mean()), auroc=np.nan, auprc=np.nan, brier=np.nan, sens=np.nan, spec=np.nan)
    if len(np.unique(y)) == 2:
        o.update(auroc=float(roc_auc_score(y, p)), auprc=float(average_precision_score(y, p)), brier=float(brier_score_loss(y, p)))
    if thr is not None and np.all(np.isfinite(thr)):
        yh = p >= thr; o['sens'] = float(yh[y == 1].mean()) if (y == 1).any() else np.nan; o['spec'] = float((~yh)[y == 0].mean()) if (y == 0).any() else np.nan
    return o

def per_participant(pr, min_each=5):
    rows = []
    for s, g in pr.groupby('subject'):
        ok = (g.y == 1).sum() >= min_each and (g.y == 0).sum() >= min_each
        b = block(g.y.values, g.p.values, g.thr.values) if ok else dict(n=len(g), prev=g.y.mean(), auroc=np.nan, auprc=np.nan, brier=np.nan, sens=np.nan, spec=np.nan)
        b['subject'] = s; b['eligible'] = bool(ok); rows.append(b)
    return pd.DataFrame(rows)

def paired_boot(prA, prB, n_boot=2000, seed=0):
    """Participant-cluster bootstrap of pooled AUROC(B)-AUROC(A) using the same windows."""
    m = prA.merge(prB[['win_id', 'p']], on='win_id', suffixes=('_A', '_B'))
    subs = m.subject.unique(); parts = {s: (m.y.values[m.subject.values == s], m.p_A.values[m.subject.values == s], m.p_B.values[m.subject.values == s]) for s in subs}
    rng = np.random.default_rng(seed); d = []
    for _ in range(n_boot):
        pick = rng.choice(subs, len(subs)); y = np.concatenate([parts[s][0] for s in pick])
        if len(np.unique(y)) < 2:
            continue
        d.append(roc_auc_score(y, np.concatenate([parts[s][2] for s in pick])) - roc_auc_score(y, np.concatenate([parts[s][1] for s in pick])))
    est = roc_auc_score(m.y, m.p_B) - roc_auc_score(m.y, m.p_A)
    return float(est), float(np.quantile(d, .025)), float(np.quantile(d, .975))
