import numpy as np, pandas as pd
from wf_io import list_sessions, load_session, load_indices
from wf_signal import detect_r_peaks, sync_check

REQUIRED = ['Time', 'PPG_Wrist_G', 'PPG_Wrist_G_AC', 'PPG_Finger_G_AC', 'Pressure', 'ECG', 'BP_Sys', 'BP_Dia', 'SpO2']

def audit_sessions(cfg):
    fs = cfg['FS']; rows = []
    for _, r in list_sessions(cfg['DATA_DIR']).iterrows():
        d = load_session(r.sig_path)
        row = dict(subject=r.subject, session=r.session, n=len(d), dur_s=len(d) / fs)
        miss = [c for c in REQUIRED if c not in d.columns]
        row['missing_cols'] = ','.join(miss)
        if miss:
            rows.append(row); continue
        t = d['Time'].values; dt = np.diff(t)
        row.update(time_span_s=float(t[-1] - t[0]), dt_med=float(np.median(dt)), dt_max=float(dt.max()), n_nonmono=int((dt <= 0).sum()))
        row['nan_frac_max'] = float(d[REQUIRED].isna().mean().max())
        p = d['Pressure'].values.astype(float)
        row.update(p_mean=float(np.nanmean(p)), p_std=float(np.nanstd(p)), p_min=float(np.nanmin(p)), p_max=float(np.nanmax(p)), p_nuniq=int(pd.Series(p).nunique()))
        row['pressure_flat'] = bool(row['p_std'] < cfg['PRESSURE_FLAT_STD'])
        row.update(bp_sys_nuniq=int(d['BP_Sys'].nunique()), bp_dia_nuniq=int(d['BP_Dia'].nunique()),
                   bp_sys=float(d['BP_Sys'].iloc[0]), bp_dia=float(d['BP_Dia'].iloc[0]), spo2_mean=float(d['SpO2'].mean()))
        ecg = d['ECG'].values.astype(float)
        row['ecg_std'] = float(np.nanstd(ecg))
        rp = detect_r_peaks(ecg, fs); rr = np.diff(rp) / fs
        row.update(n_r=len(rp), ecg_hr_med=float(60.0 / np.median(rr)) if len(rr) else np.nan,
                   ecg_rr_cv=float(np.std(rr) / np.mean(rr)) if len(rr) > 1 else np.nan)
        raw = d['PPG_Wrist_G'].values.astype(float)
        row['raw_extreme_frac'] = float(np.mean((raw >= np.nanmax(raw) - 1e-9) | (raw <= np.nanmin(raw) + 1e-9)))
        lag, rv = sync_check(d['PPG_Wrist_G_AC'].values, d['PPG_Finger_G_AC'].values, fs, cfg['SYNC_MAX_LAG_S'])
        row.update(sync_lag_s=lag, sync_r=rv, sync_valid=bool(abs(lag) <= cfg['SYNC_MAX_LAG_S'] and rv >= cfg['SYNC_MIN_R']))
        ind = load_indices(r.idx_path)
        if ind is not None:
            row.update(n_pairs=len(ind),
                       ind_bad_order=int(((ind.wrist_e <= ind.wrist_s) | (ind.finger_e <= ind.finger_s)).sum()),
                       ind_oob=int(((ind.wrist_e > len(d)) | (ind.finger_e > len(d)) | (ind.wrist_s < 0) | (ind.finger_s < 0)).sum()),
                       ind_overlap_w=int((ind.wrist_s.values[1:] < ind.wrist_e.values[:-1]).sum()))
            for k, v in ind.wrist_t.astype(str).value_counts().items():
                row[f'wt_{k}'] = int(v)
            for k, v in ind.finger_t.astype(str).value_counts().items():
                row[f'ft_{k}'] = int(v)
        rows.append(row)
    a = pd.DataFrame(rows)
    for c in [c for c in a.columns if c.startswith('wt_') or c.startswith('ft_')]:
        a[c] = a[c].fillna(0).astype(int)
    return a

def exclusion_log(a, cfg):
    ex = []
    for _, r in a.iterrows():
        def add(scope, reason):
            ex.append(dict(subject=r.subject, session=r.session, scope=scope, reason=reason))
        if r.missing_cols:
            add('all', 'missing columns: ' + r.missing_cols); continue
        if r.dur_s < cfg['MIN_SESSION_S']: add('all', f'session shorter than {cfg["MIN_SESSION_S"]:g} s')
        if r.nan_frac_max > cfg['NAN_FRAC_MAX']: add('all', f'NaN fraction {r.nan_frac_max:.3f} > {cfg["NAN_FRAC_MAX"]}')
        if r.n_nonmono > 0: add('flag', f'{int(r.n_nonmono)} non-monotonic Time steps')
        if r.pressure_flat: add('pressure', f'flat pressure (std {r.p_std:.3f} < {cfg["PRESSURE_FLAT_STD"]})')
        if r.ecg_std < 1e-6 or r.n_r < 0.5 * (r.dur_s * 50.0 / 60.0):
            add('reliability', f'ECG unusable (std {r.ecg_std:.4f}, {int(r.n_r)} R-peaks in {r.dur_s:.0f} s)')
        elif not (cfg['ECG_HR_RANGE'][0] <= r.ecg_hr_med <= cfg['ECG_HR_RANGE'][1]):
            add('reliability', f'ECG median HR {r.ecg_hr_med:.1f} outside plausible range')
        if not r.sync_valid: add('finger', f'wrist-finger sync invalid (lag {r.sync_lag_s:.2f} s, r {r.sync_r:.2f})')
    return pd.DataFrame(ex, columns=['subject', 'session', 'scope', 'reason'])

def audit_bp(a):
    g = a.groupby('subject')
    t = pd.DataFrame(dict(n_sessions=g.size(), sbp_nuniq=g['bp_sys'].nunique(), dbp_nuniq=g['bp_dia'].nunique(),
                          sbp_range=g['bp_sys'].agg(lambda s: s.max() - s.min()), sbp_sd=g['bp_sys'].std(),
                          dbp_range=g['bp_dia'].agg(lambda s: s.max() - s.min()), sbp_mean=g['bp_sys'].mean()))
    pairs = a.groupby(['subject', 'bp_sys', 'bp_dia']).size().reset_index(name='n')
    t['n_sessions_sharing_identical_pair'] = pairs[pairs.n > 1].groupby('subject')['n'].sum().reindex(t.index).fillna(0).astype(int)
    summ = dict(n_subjects=int(len(t)), median_sbp_range_within=float(t.sbp_range.median()), median_sbp_sd_within=float(t.sbp_sd.median()),
                frac_subjects_ge3_distinct_sbp=float((t.sbp_nuniq >= 3).mean()), frac_sessions_in_identical_pair=float(t.n_sessions_sharing_identical_pair.sum() / t.n_sessions.sum()),
                between_subject_sd_sbp=float(t.sbp_mean.std()))
    summ['bp_feasible'] = bool(summ['median_sbp_range_within'] >= 5.0 and summ['frac_subjects_ge3_distinct_sbp'] >= 0.8)
    return t, summ
