import os, glob
import numpy as np, pandas as pd

def list_sessions(data_dir):
    rows = []
    for sd in sorted(os.listdir(data_dir)):
        p = os.path.join(data_dir, sd)
        if not os.path.isdir(p) or sd.startswith('.') or sd.startswith('_'):
            continue
        for f in sorted(glob.glob(os.path.join(p, '*_preprocessed_*.csv'))):
            sess = int(os.path.basename(f).split('_')[0])
            idx = f.replace('_preprocessed_', '_indices_')
            rows.append(dict(subject=sd, session=sess, sig_path=f, idx_path=idx if os.path.exists(idx) else None))
    return pd.DataFrame(rows)

def load_session(path):
    df = pd.read_csv(path)
    return df.drop(columns=[c for c in df.columns if c.startswith('Unnamed')])

def load_indices(path):
    if path is None:
        return None
    df = pd.read_csv(path)
    return df.drop(columns=[c for c in df.columns if c.startswith('Unnamed')])

def load_demographics(data_dir):
    d = pd.read_csv(os.path.join(data_dir, 'additional_info.csv'))
    d['subject'] = d['ID'].astype(int).map(lambda i: f'{i:02d}')
    return d
