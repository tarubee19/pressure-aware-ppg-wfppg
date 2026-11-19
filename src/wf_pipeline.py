import os
import numpy as np, pandas as pd
from wf_io import list_sessions, load_session
from wf_signal import (process_session, add_subject_norm, sync_check, bandpass, detect_beats, beat_table, match_beats)

def build_dataset(cfg, ppg_source='raw_bandpass', out_dir=None, tag=None, force=False):
    tag = tag or ppg_source
    wp, bp = f'{out_dir}/windows_{tag}.csv.gz', f'{out_dir}/beats_{tag}.csv.gz'
    if out_dir and not force and os.path.exists(wp) and os.path.exists(bp):
        return pd.read_csv(wp), pd.read_csv(bp)
    fs = cfg['FS']; sess = list_sessions(cfg['DATA_DIR']); W, B = [], []
    for _, r in sess.iterrows():
        df = load_session(r.sig_path)
        if len(df) / fs < cfg['MIN_SESSION_S']:
            continue
        w, b, _ = process_session(df, cfg, r.subject, r.session, ppg_source)
        lag, rr = sync_check(df['PPG_Wrist_G_AC'].values, df['PPG_Finger_G_AC'].values, fs, cfg['SYNC_MAX_LAG_S'])
        sync_ok = bool(abs(lag) <= cfg['SYNC_MAX_LAG_S'] and rr >= cfg['SYNC_MIN_R'])
        b['sync_ok'] = sync_ok; b['sync_lag_s'] = lag; b['sync_r'] = rr
        if sync_ok and len(b):
            xf = bandpass(df['PPG_Finger_G_AC'].astype(float).interpolate(limit_direction='both').values, fs, cfg['BP_LO'], cfg['BP_HI'], cfg['BP_ORDER'])
            fpk, ffeet = detect_beats(xf, fs, cfg['HR_MAX'], cfg['PROM_FRAC'])
            fb, _ = beat_table(xf, fpk, ffeet, fs, None, cfg['BEAT_DUR_MIN'], cfg['BEAT_DUR_MAX'])
            b = pd.concat([b, match_beats(b, fb, int(round(lag * fs)), int(0.25 * fs))], axis=1)
        W.append(w); B.append(b)
    windows = pd.concat(W, ignore_index=True); beats = pd.concat(B, ignore_index=True)
    windows = add_subject_norm(windows, 'p_mean', 'p_mean_z', 'p_mean_pct')
    beats = add_subject_norm(beats, 'press', 'press_z', 'press_pct')
    if out_dir:
        windows.to_csv(wp, index=False); beats.to_csv(bp, index=False)
    return windows, beats
