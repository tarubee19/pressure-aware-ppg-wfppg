import numpy as np, pandas as pd
from scipy import stats as st

def fisher_z(r):
    return np.arctanh(np.clip(np.asarray(r, float), -0.999999, 0.999999))

def spearman_safe(x, y, min_n=8):
    x = np.asarray(x, float); y = np.asarray(y, float); m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < min_n or np.ptp(x[m]) == 0 or np.ptp(y[m]) == 0:
        return np.nan
    return float(st.spearmanr(x[m], y[m])[0])

def summarize_effects(r, alpha=0.05):
    """Participants are the unit of analysis: one correlation each; one-sample t on Fisher z (+ Wilcoxon, sign test)."""
    r = np.asarray(r, float); r = r[np.isfinite(r)]; k = len(r); out = dict(k=k)
    if k < 3:
        return out
    z = fisher_z(r); m = z.mean(); sd = z.std(ddof=1); se = sd / np.sqrt(k)
    tc = st.t.ppf(1 - alpha / 2, k - 1); pi = tc * sd * np.sqrt(1 + 1.0 / k)
    out.update(mean_rho=float(np.tanh(m)), ci_lo=float(np.tanh(m - tc * se)), ci_hi=float(np.tanh(m + tc * se)),
               p_t=float(2 * st.t.sf(abs(m / se), k - 1)) if se > 0 else np.nan, sd_z=float(sd), median_rho=float(np.median(r)),
               pi_lo=float(np.tanh(m - pi)), pi_hi=float(np.tanh(m + pi)),
               n_pos=int(np.sum(r > 0)), n_neg=int(np.sum(r < 0)))
    try:
        out['p_wilcoxon'] = float(st.wilcoxon(z).pvalue)
    except Exception:
        out['p_wilcoxon'] = np.nan
    nn = int(np.sum(r != 0))
    out['p_sign'] = float(st.binomtest(int(np.sum(r > 0)), nn, 0.5).pvalue) if nn > 0 else np.nan
    return out

def holm(p):
    p = np.asarray(p, float); adj = np.full(len(p), np.nan); ok = np.where(np.isfinite(p))[0]
    o = ok[np.argsort(p[ok])]; n = len(o); run = 0.0
    for rank, i in enumerate(o):
        run = max(run, (n - rank) * p[i]); adj[i] = min(1.0, run)
    return adj

def bh(p):
    p = np.asarray(p, float); adj = np.full(len(p), np.nan); ok = np.where(np.isfinite(p))[0]
    o = ok[np.argsort(p[ok])]; n = len(o); prev = 1.0
    for rank in range(n - 1, -1, -1):
        i = o[rank]; prev = min(prev, p[i] * n / (rank + 1)); adj[i] = prev
    return adj

def participant_rhos(df, feat, pcol, mode='pooled', min_n=8):
    """One Spearman rho per participant between pressure and feature.
    pooled: all beats/windows; within_session: both demeaned per session; session_level: session medians."""
    out = {}
    for s, g in df.groupby('subject'):
        g = g[[feat, pcol, 'session']].dropna()
        if mode == 'pooled':
            out[s] = spearman_safe(g[pcol], g[feat], min_n)
        elif mode == 'within_session':
            a = g[pcol] - g.groupby('session')[pcol].transform('mean')
            b = g[feat] - g.groupby('session')[feat].transform('mean')
            out[s] = spearman_safe(a, b, min_n)
        elif mode == 'session_level':
            h = g.groupby('session')[[feat, pcol]].median()
            out[s] = spearman_safe(h[pcol], h[feat], 4)
    return pd.Series(out)

def quad_coefs(df, feat, pcol, min_n=30):
    """Per-participant standardised OLS: z(feature) ~ b1*z(p) + b2*z(p)^2."""
    rows = {}
    for s, g in df.groupby('subject'):
        g = g[[feat, pcol]].dropna()
        if len(g) < min_n or g[pcol].std() == 0 or g[feat].std() == 0:
            continue
        pz = (g[pcol] - g[pcol].mean()) / g[pcol].std(); yz = (g[feat] - g[feat].mean()) / g[feat].std()
        X = np.c_[np.ones(len(pz)), pz, pz ** 2]
        b = np.linalg.lstsq(X, yz.values, rcond=None)[0]
        rows[s] = (b[1], b[2])
    return pd.DataFrame(rows, index=['b_lin', 'b_quad']).T

def cluster_boot_ci(values, n_boot=5000, seed=0, stat=np.mean, alpha=0.05):
    v = np.asarray(values, float); v = v[np.isfinite(v)]; rng = np.random.default_rng(seed)
    bs = np.array([stat(v[rng.integers(0, len(v), len(v))]) for _ in range(n_boot)])
    return float(stat(v)), float(np.quantile(bs, alpha / 2)), float(np.quantile(bs, 1 - alpha / 2))
