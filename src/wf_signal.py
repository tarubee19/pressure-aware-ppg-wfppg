"""PPG / ECG processing and feature extraction for WF-PPG.
Units: time in s; amplitudes in raw ADC counts after band-pass (a.u.); normalised-beat quantities dimensionless;
pressure in uncalibrated load-cell units (the dataset README gives no physical unit)."""
import numpy as np, pandas as pd
from scipy import signal as sp
from scipy import stats as st

MORPH = ['amp', 'rise', 'pw50', 'area_norm', 'upslope', 'downslope', 'peak_pos', 'dp_ratio', 'dp_prom', 'skew', 'kurt']
QUALITY = ['tmpl_corr_mean', 'tmpl_corr_min', 'ibi_cv', 'amp_cv', 'spec_conc', 'inband_ratio',
           'baseline_drift', 'clip_frac', 'flat_frac', 'ac_rms', 'perf_index', 'n_beats']
PRESS = ['p_mean', 'p_median', 'p_std', 'p_min', 'p_max', 'p_range', 'p_slope', 'p_cv', 'p_mean_sq']
PRESS_NORM = ['p_mean_z', 'p_mean_pct']

def bandpass(x, fs, lo, hi, order=3):
    sos = sp.butter(order, [lo, hi], btype='bandpass', fs=fs, output='sos')
    return sp.sosfiltfilt(sos, np.asarray(x, float))

def lowpass(x, fs, hi, order=2):
    sos = sp.butter(order, hi, btype='lowpass', fs=fs, output='sos')
    return sp.sosfiltfilt(sos, np.asarray(x, float))

def detect_beats(x, fs, hr_max=150.0, prom_frac=0.3):
    """Systolic peaks and the foot (minimum) preceding each peak, on a band-passed PPG."""
    e = np.array([], dtype=int)
    x = np.asarray(x, float)
    if len(x) < int(3 * fs) or not np.all(np.isfinite(x)):
        return e, e
    sd = np.std(x)
    if sd <= 0:
        return e, e
    peaks, _ = sp.find_peaks(x, distance=int(fs * 60.0 / hr_max), prominence=prom_frac * sd)
    if len(peaks) < 2:
        return e, e
    feet = np.empty(len(peaks), dtype=int)
    for k, p in enumerate(peaks):
        lo = peaks[k - 1] if k > 0 else max(0, p - int(1.0 * fs))
        feet[k] = lo + int(np.argmin(x[lo:p + 1]))
    return peaks, feet

def beat_table(x, peaks, feet, fs, pressure=None, dur_min=0.4, dur_max=1.5, nshape=100):
    """Per-beat morphology. Beat k spans feet[k]..feet[k+1] and contains peak k."""
    rows, shapes = [], []
    grid = np.linspace(0, 1, nshape)
    for k in range(len(peaks) - 1):
        f0, f1, p = int(feet[k]), int(feet[k + 1]), int(peaks[k])
        if not (f0 < p < f1):
            continue
        seg = x[f0:f1 + 1]
        base = x[f0]
        amp = x[p] - base
        dur = (f1 - f0) / fs
        if amp <= 0 or dur <= 0:
            continue
        y = (seg - base) / amp
        above = np.where(y >= 0.5)[0]
        pw50 = (above[-1] - above[0] + 1) / fs
        d = np.diff(seg) * fs / amp
        tail = y[p - f0:]
        dp_ratio = dp_prom = 0.0
        if len(tail) > int(0.1 * fs):
            pk, pr = sp.find_peaks(tail, prominence=0.03)
            m = pk > int(0.05 * fs)
            if m.any():
                dp_ratio = float(tail[pk[m][0]])
                dp_prom = float(pr['prominences'][m][0])
        rows.append(dict(peak_idx=p, foot_idx=f0, end_idx=f1, t_s=f0 / fs, dur=dur, amp=float(amp),
                         rise=(p - f0) / fs, pw50=float(pw50), area_norm=float(np.mean(y)),
                         upslope=float(d.max()), downslope=float(d.min()), peak_pos=(p - f0) / (f1 - f0),
                         dp_ratio=dp_ratio, dp_prom=dp_prom, skew=float(st.skew(y)), kurt=float(st.kurtosis(y)),
                         press=float(np.mean(pressure[f0:f1 + 1])) if pressure is not None else np.nan,
                         valid=bool(dur_min <= dur <= dur_max)))
        shapes.append(np.interp(grid, np.linspace(0, 1, len(y)), y))
    bt = pd.DataFrame(rows)
    return bt, (np.array(shapes) if shapes else np.zeros((0, nshape)))

def detect_r_peaks(ecg, fs):
    ecg = np.nan_to_num(np.asarray(ecg, float))
    if np.std(ecg) < 1e-9:
        return np.array([], dtype=int)
    y = bandpass(ecg, fs, 5.0, 25.0, 2)
    n = max(1, int(0.08 * fs))
    e = np.convolve(y ** 2, np.ones(n) / n, mode='same')
    pk, _ = sp.find_peaks(e, distance=int(0.33 * fs), height=0.3 * np.percentile(e, 99))
    w = int(0.06 * fs)
    ref = [max(0, i - w) + int(np.argmax(np.abs(y[max(0, i - w):min(len(y), i + w + 1)]))) for i in pk]
    return np.unique(np.array(ref, dtype=int))

def ecg_window_hr(r_in_win, fs, cfg):
    if len(r_in_win) < cfg['ECG_MIN_R']:
        return np.nan
    rr = np.diff(r_in_win) / fs
    if rr.max() > cfg['ECG_MAX_GAP_S']:
        return np.nan
    hr = 60.0 / np.median(rr)
    if not (cfg['ECG_HR_RANGE'][0] <= hr <= cfg['ECG_HR_RANGE'][1]):
        return np.nan
    if np.std(rr) / np.mean(rr) > cfg['ECG_RR_CV_MAX']:
        return np.nan
    return float(hr)

def spectral_features(xw, fs):
    f, P = sp.periodogram(xw - np.mean(xw), fs=fs, window='hann', nfft=4096)
    band = (f >= 0.5) & (f <= 8.0)
    tot = P[band].sum()
    if not np.isfinite(tot) or tot <= 0:
        return np.nan, np.nan, np.nan
    card = (f >= 0.7) & (f <= 3.0)
    f0 = f[card][np.argmax(P[card])]
    near = (np.abs(f - f0) <= 0.15) | (np.abs(f - 2 * f0) <= 0.15)
    return float(P[near & band].sum() / tot), float(P[(f >= 0.5) & (f <= 4.0)].sum() / tot), float(60.0 * f0)

def sync_check(a, b, fs, max_lag_s):
    """Lag (s) maximising normalised cross-correlation within +/-max_lag_s; positive lag = a lags b."""
    a = bandpass(np.nan_to_num(np.asarray(a, float)), fs, 0.5, 8.0)
    b = bandpass(np.nan_to_num(np.asarray(b, float)), fs, 0.5, 8.0)
    a = (a - a.mean()) / (a.std() + 1e-12); b = (b - b.mean()) / (b.std() + 1e-12)
    n = len(a); L = int(round(max_lag_s * fs)); best = (-np.inf, 0)
    for l in range(-L, L + 1):
        r = np.mean(a[l:] * b[:n - l]) if l >= 0 else np.mean(a[:n + l] * b[-l:])
        if r > best[0]:
            best = (r, l)
    return best[1] / fs, float(best[0])

def pressure_artifact_mask(p, fs, k=3.0, pad_s=0.3):
    """Flag transient load-cell artefacts (sync squeeze spikes, negative excursions): samples further than k x (p99-p1)
    outside the session [p1, p99] envelope, dilated by pad_s on each side."""
    p = np.asarray(p, float)
    q1, q99 = np.percentile(p, [1, 99]); w = max(q99 - q1, 1.0)
    m = (p > q99 + k * w) | (p < q1 - k * w)
    pad = int(pad_s * fs)
    if m.any():
        m = np.convolve(m.astype(float), np.ones(2 * pad + 1), mode='same') > 0
    return m

def process_session(df, cfg, subject, session, ppg_source='raw_bandpass', thr_list=None):
    fs = cfg['FS']
    d = df[['PPG_Wrist_G', 'PPG_Wrist_G_AC', 'Pressure', 'ECG']].astype(float).interpolate(limit_direction='both')
    raw = d['PPG_Wrist_G'].values; p = d['Pressure'].values; ecg = d['ECG'].values
    if ppg_source == 'raw_bandpass':
        x = bandpass(raw, fs, cfg['BP_LO'], cfg['BP_HI'], cfg['BP_ORDER'])
    elif ppg_source == 'provided_ac':
        x = d['PPG_Wrist_G_AC'].values
    else:
        raise ValueError(ppg_source)
    base_lp = lowpass(raw, fs, 0.4)
    peaks, feet = detect_beats(x, fs, cfg['HR_MAX'], cfg['PROM_FRAC'])
    bt, shapes = beat_table(x, peaks, feet, fs, p, cfg['BEAT_DUR_MIN'], cfg['BEAT_DUR_MAX'])
    bt['subject'] = subject; bt['session'] = session
    amask = pressure_artifact_mask(p, fs)
    cs_ = np.r_[0, np.cumsum(amask)]
    p_flat = bool(np.std(p) < cfg['PRESSURE_FLAT_STD'])
    if len(bt):
        bt['p_artifact'] = (cs_[bt['end_idx'].values + 1] - cs_[bt['foot_idx'].values]) > 0
        bt['p_flat_sess'] = p_flat
    rpk = detect_r_peaks(ecg, fs)
    rmax, rmin = raw.max(), raw.min()
    bpk = bt['peak_idx'].values if len(bt) else np.array([], int)
    bval = bt['valid'].values if len(bt) else np.array([], bool)
    W, S = int(cfg['WIN_S'] * fs), int(cfg['STRIDE_S'] * fs)
    thr_list = sorted(set([cfg['HR_ERR_THR']] + list(cfg['HR_ERR_SENS'])))
    wrows = []
    for w0 in range(0, len(x) - W + 1, S):
        w1 = w0 + W
        row = dict(subject=subject, session=session, w0=w0, t_s=w0 / fs, win_id=f'{subject}_{session}_{w0}')
        row['p_artifact'] = int(amask[w0:w1].any()); row['p_flat_sess'] = int(p_flat)
        in_pk = peaks[(peaks >= w0) & (peaks < w1)]
        ibi = np.diff(in_pk) / fs
        row['n_beats'] = len(in_pk)
        row['hr_ppg'] = 60.0 / np.median(ibi) if len(in_pk) >= cfg['MIN_BEATS_WIN'] else np.nan
        row['ibi_cv'] = float(np.std(ibi) / np.mean(ibi)) if len(ibi) >= 2 else np.nan
        sel = np.where((bpk >= w0) & (bpk < w1) & bval)[0]
        for m in MORPH:
            row[m] = float(np.median(bt[m].values[sel])) if len(sel) >= 1 else np.nan
        row['amp_cv'] = float(bt['amp'].values[sel].std() / bt['amp'].values[sel].mean()) if len(sel) >= 2 else np.nan
        row['tmpl_corr_mean'] = row['tmpl_corr_min'] = np.nan
        if len(sel) >= 3:
            sh = shapes[sel]; tpl = np.median(sh, axis=0)
            with np.errstate(all='ignore'):
                cs = np.array([np.corrcoef(s_, tpl)[0, 1] for s_ in sh])
            if np.isfinite(cs).any():
                row['tmpl_corr_mean'] = float(np.nanmean(cs)); row['tmpl_corr_min'] = float(np.nanmin(cs))
        xw, rw = x[w0:w1], raw[w0:w1]
        conc, inb, hr_spec = spectral_features(xw, fs)
        row.update(spec_conc=conc, inband_ratio=inb, hr_spec=hr_spec)
        rms = float(np.sqrt(np.mean(xw ** 2)))
        row['ac_rms'] = rms
        row['perf_index'] = float(100.0 * rms / np.mean(rw)) if np.mean(rw) != 0 else np.nan
        row['baseline_drift'] = float(np.std(base_lp[w0:w1]) / rms) if rms > 0 else np.nan
        row['clip_frac'] = float(np.mean((rw >= rmax - 1e-9) | (rw <= rmin + 1e-9)))
        row['flat_frac'] = float(np.mean(np.diff(rw) == 0))
        pw = p[w0:w1]; tt = np.arange(len(pw)) / fs; pm = float(pw.mean())
        row.update(p_mean=pm, p_median=float(np.median(pw)), p_std=float(pw.std()), p_min=float(pw.min()), p_max=float(pw.max()),
                   p_range=float(pw.max() - pw.min()), p_slope=float(np.polyfit(tt, pw, 1)[0]),
                   p_cv=float(pw.std() / pm) if pm != 0 else np.nan, p_mean_sq=pm ** 2)
        hr_ecg = ecg_window_hr(rpk[(rpk >= w0) & (rpk < w1)], fs, cfg)
        row['hr_ecg'] = hr_ecg
        row['ecg_valid'] = int(np.isfinite(hr_ecg))
        row['no_ppg_hr'] = int(not np.isfinite(row['hr_ppg']))
        if np.isfinite(hr_ecg):
            err = abs(row['hr_ppg'] - hr_ecg) if np.isfinite(row['hr_ppg']) else 999.0
            errs = abs(hr_spec - hr_ecg) if np.isfinite(hr_spec) else 999.0
        else:
            err = errs = np.nan
        row['hr_err'] = err; row['hr_err_spec'] = errs
        for thr in thr_list:
            row[f'rel_{thr:g}'] = (float(err <= thr) if np.isfinite(err) else np.nan)
            row[f'rel_spec_{thr:g}'] = (float(errs <= thr) if np.isfinite(errs) else np.nan)
        wrows.append(row)
    return pd.DataFrame(wrows), bt, rpk

def add_subject_norm(df, col, zcol, pctcol):
    g = df.groupby('subject')[col]
    df[zcol] = (df[col] - g.transform('mean')) / g.transform('std').replace(0, np.nan)
    df[pctcol] = g.rank(pct=True)
    return df

def match_beats(wb, fb, lag, tol):
    """For each wrist beat find the nearest finger beat whose peak (shifted by lag samples) is within tol samples."""
    if len(wb) == 0 or len(fb) == 0:
        return pd.DataFrame(index=wb.index, columns=['f_' + m for m in MORPH], dtype=float)
    fp = fb['peak_idx'].values + lag
    o = np.argsort(fp); fps = fp[o]; fb_s = fb.iloc[o].reset_index(drop=True)
    wp = wb['peak_idx'].values
    pos = np.searchsorted(fps, wp)
    cl = np.clip(pos - 1, 0, len(fps) - 1); cr = np.clip(pos, 0, len(fps) - 1)
    dl = np.abs(fps[cl] - wp); dr = np.abs(fps[cr] - wp)
    use_r = dr < dl; j = np.where(use_r, cr, cl); dd = np.where(use_r, dr, dl)
    out = fb_s.iloc[j][MORPH].reset_index(drop=True)
    out.columns = ['f_' + m for m in MORPH]
    out.loc[dd > tol, :] = np.nan
    out.index = wb.index
    return out
