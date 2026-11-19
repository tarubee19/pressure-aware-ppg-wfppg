import sys, pathlib, numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src'))
from wf_config import CFG
from wf_signal import process_session, pressure_artifact_mask, detect_beats, bandpass, MORPH, QUALITY, PRESS
from wf_stats import holm, bh, summarize_effects
import wf_models as M

FS = 100.0

def synth_ppg(dur=60.0, hr=72.0, amp=1.0, noise=0.0, seed=0):
    rng = np.random.default_rng(seed); t = np.arange(int(dur * FS)) / FS; T = 60.0 / hr; u = (t % T) / T
    w = amp * (np.exp(-((u - 0.2) / 0.07) ** 2) + 0.4 * np.exp(-((u - 0.5) / 0.10) ** 2))
    w = w + 0.05 * amp * np.sin(2 * np.pi * 0.05 * t) + noise * rng.standard_normal(len(t))
    beat_t = np.arange(0.0, dur, T) + 0.2 * T
    ecg = np.zeros(len(t)); ecg[(beat_t * FS).astype(int).clip(0, len(t) - 1)] = 1.0
    ecg = np.convolve(ecg, np.hanning(5), mode='same') + 0.01 * rng.standard_normal(len(t))
    return t, w, ecg

def make_df(w, ecg, p):
    raw = 100000.0 + 1000.0 * w
    return pd.DataFrame(dict(PPG_Wrist_G=raw, PPG_Wrist_G_AC=1000.0 * (w - w.mean()), Pressure=p, ECG=ecg))

def run(w, ecg, p):
    W, B, _ = process_session(make_df(w, ecg, p), CFG, '99', 0)
    return W, B

def test_hr_recovered_and_labelled_reliable():
    t, w, ecg = synth_ppg(hr=72.0); W, B = run(w, ecg, np.full(len(t), 50.0))
    assert abs(W.hr_ppg.median() - 72.0) < 1.0
    assert abs(W.hr_ecg.median() - 72.0) < 1.5
    assert W.loc[W.ecg_valid == 1, 'rel_5'].mean() > 0.9

def test_amplitude_scaling_and_shape_invariance():
    t, w, ecg = synth_ppg(amp=1.0); W1, _ = run(w, ecg, np.full(len(t), 50.0)); W2, _ = run(2.0 * w, ecg, np.full(len(t), 50.0))
    assert abs(W2.amp.median() / W1.amp.median() - 2.0) < 0.05
    assert abs(W2.rise.median() - W1.rise.median()) < 0.02 and abs(W2.pw50.median() - W1.pw50.median()) < 0.03

def test_rise_time_close_to_ground_truth():
    t, w, ecg = synth_ppg(hr=60.0); W, _ = run(w, ecg, np.full(len(t), 50.0))
    assert 0.10 < W.rise.median() < 0.30   # systolic peak at 0.2*T = 0.2 s from onset

def test_noise_lowers_template_correlation():
    t, w, ecg = synth_ppg(noise=0.0); Wc, _ = run(w, ecg, np.full(len(t), 50.0)); t, wn, ecg = synth_ppg(noise=0.35); Wn, _ = run(wn, ecg, np.full(len(t), 50.0))
    assert Wc.tmpl_corr_mean.median() > Wn.tmpl_corr_mean.median() + 0.02

def test_clipping_detected():
    t, w, ecg = synth_ppg(); df = make_df(w, ecg, np.full(len(t), 50.0)); mx = df.PPG_Wrist_G.max(); df.loc[3000:3400, 'PPG_Wrist_G'] = mx
    W, _, _ = process_session(df, CFG, '99', 0); assert W.clip_frac.max() > 0.01

def test_pressure_features_on_ramp():
    t, w, ecg = synth_ppg(); p = 10.0 + 2.0 * t; W, _ = run(w, ecg, p); r = W.iloc[3]
    assert abs(r.p_slope - 2.0) < 1e-6 and abs(r.p_range - 2.0 * (CFG['WIN_S'] - 0.01)) < 0.05 and r.p_mean > r.p_min

def test_pressure_artifact_mask_flags_spike_only():
    p = 50.0 + 5.0 * np.sin(np.linspace(0, 20, 20000)); p[500:511] = 9000.0; p[5000:5003] = -1200.0
    m = pressure_artifact_mask(p, FS); assert m[500:511].all() and m[5000:5003].all() and m.mean() < 0.02 and not m[10000]

def test_flat_signal_gives_no_beats_and_unreliable_label():
    t, w, ecg = synth_ppg(); W, B = run(np.zeros(len(t)), ecg, np.full(len(t), 50.0)); assert (W.n_beats == 0).all() and W.hr_ppg.isna().all()
    assert (W.loc[W.ecg_valid == 1, 'rel_5'] == 0).all()

def test_multiple_comparison_known_values():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06]); assert np.allclose(bh([0.01, 0.04, 0.03]), [0.03, 0.04, 0.04])

def test_participant_summary_known_values():
    s = summarize_effects(np.full(10, 0.5) + np.linspace(-0.01, 0.01, 10)); assert abs(s['mean_rho'] - 0.5) < 0.01 and s['n_neg'] == 0 and s['k'] == 10

def test_feature_sets_contain_no_ecg_or_label_columns():
    for k, v in M.FEATURE_SETS.items(): M.assert_no_leak_features(v)

def _synth_windows(n_sub=12, n_win=150, signal='pressure', seed=0):
    rng = np.random.default_rng(seed); rows = []
    for s in range(n_sub):
        pm = rng.uniform(20, 120) + rng.normal(0, 25, n_win); q = rng.normal(0, 1, n_win); x = rng.normal(0, 1, (n_win, len(M.MORPH) + len(M.QUALITY)))
        logit = {'pressure': 0.06 * (pm - pm.mean()) / 1.0 * 1.0, 'ppg': 1.5 * x[:, 0], 'none': np.zeros(n_win)}[signal] if signal != 'pressure' else 2.0 * (1.0 - np.abs((pm - 70.0) / 40.0))
        y = (rng.uniform(size=n_win) < 1 / (1 + np.exp(-logit))).astype(int)
        d = pd.DataFrame(x, columns=M.MORPH + M.QUALITY); d['subject'] = f'{s:02d}'; d['win_id'] = [f'{s}_{i}' for i in range(n_win)]; d['y'] = y
        for c in M.PRESS: d[c] = 0.0
        d['p_mean'] = pm; d['p_median'] = pm; d['p_min'] = pm - 3; d['p_max'] = pm + 3; d['p_mean_sq'] = pm ** 2; d['p_std'] = 1.0; d['p_range'] = 6.0; d['p_slope'] = 0.0; d['p_cv'] = 1.0 / np.abs(pm)
        rows.append(d)
    return pd.concat(rows, ignore_index=True)

def test_loso_folds_are_participant_disjoint_and_complete(tmp_path):
    d = _synth_windows(signal='ppg', n_sub=6, n_win=80); pr = M.run_loso(d, M.FEATURE_SETS['A'], 'y', 'lr', 'A', str(tmp_path), tune=False)
    assert set(pr.subject) == set(d.subject) and (pr.fold == pr.subject).all() and len(pr) == len(d)

def test_permuted_labels_give_chance_performance(tmp_path):
    d = _synth_windows(signal='ppg', n_sub=12, n_win=120); real = M.run_loso(d, M.FEATURE_SETS['A'], 'y', 'lr', 'A', str(tmp_path / 'r'), tune=False)
    d['yperm'] = np.random.default_rng(1).permutation(d.y.values); perm = M.run_loso(d, M.FEATURE_SETS['A'], 'yperm', 'lr', 'A', str(tmp_path / 'p'), tune=False)
    assert M.block(real.y, real.p)['auroc'] > 0.65 and abs(M.block(perm.y, perm.p)['auroc'] - 0.5) < 0.06

def test_pressure_information_detected_only_when_present(tmp_path):
    d = _synth_windows(signal='pressure', n_sub=12, n_win=200)
    A = M.run_loso(d, M.FEATURE_SETS['A'], 'y', 'hgb', 'A', str(tmp_path / 'a'), tune=False); Bm = M.run_loso(d, M.FEATURE_SETS['B'], 'y', 'hgb', 'B', str(tmp_path / 'b'), tune=False)
    assert M.block(Bm.y, Bm.p)['auroc'] > M.block(A.y, A.p)['auroc'] + 0.05
    d0 = _synth_windows(signal='none', n_sub=12, n_win=200, seed=3)
    A0 = M.run_loso(d0, M.FEATURE_SETS['A'], 'y', 'hgb', 'A', str(tmp_path / 'a0'), tune=False); B0 = M.run_loso(d0, M.FEATURE_SETS['B'], 'y', 'hgb', 'B', str(tmp_path / 'b0'), tune=False)
    assert abs(M.block(B0.y, B0.p)['auroc'] - M.block(A0.y, A0.p)['auroc']) < 0.06

def test_scaler_fitted_on_training_participants_only():
    d = _synth_windows(signal='ppg', n_sub=6, n_win=100); d.loc[d.subject == '05', M.MORPH[0]] += 50.0
    tr = d.subject != '05'; X = d.loc[tr, M.FEATURE_SETS['A']].reset_index(drop=True)
    est, prm, thr = M.fit_select('lr', X, d.loc[tr, 'y'].values, d.loc[tr, 'subject'].values, tune=False)
    mu = est.named_steps['standardscaler'].mean_[0]; assert abs(mu - X[M.MORPH[0]].mean()) < 1e-6 and abs(mu - d[M.MORPH[0]].mean()) > 1.0
