"""Post hoc check (added at final QA): is the pressure-morphology association explained by time?

Pressure drifts with time inside a session, so this re-estimates the participant-level
associations while removing session offsets and linear / quadratic time trends.

Needs the beat-level feature table (8 MB, not committed). It is built from the dataset on first run:
    WFPPG_DATA_DIR="/path/to/WF-PPG (3rd)" python scripts/time_confounding.py
Output: results/tables/rq1_time_adjusted.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from wf_config import CFG  # noqa: E402
from wf_pipeline import build_dataset  # noqa: E402
from wf_stats import summarize_effects, holm, participant_rhos  # noqa: E402

OUT = ROOT / 'data_derived' / 'rebuilt'   # git-ignored, so committed files are never overwritten
BEATS = OUT / 'beats_raw_bandpass.csv.gz'
if BEATS.exists():
    B = pd.read_csv(BEATS, dtype={'subject': str})
else:
    OUT.mkdir(parents=True, exist_ok=True)
    _, B = build_dataset(CFG, out_dir=str(OUT), force=True)
for c in ['p_artifact', 'p_flat_sess', 'valid']:
    B[c] = B[c].fillna(False).astype(bool)
U = B[B.valid & ~B.p_artifact & ~B.p_flat_sess & B.press.notna()].copy()
print('beats analysed:', len(U))

MORPH='amp rise pw50 area_norm upslope downslope peak_pos dp_ratio dp_prom skew kurt'.split()
# pressure vs time within session
t=np.array([st.spearmanr(g.t_s,g.press)[0] for _,g in U.groupby(['subject','session']) if len(g)>10]);t=t[np.isfinite(t)]
print('within-session rho(time,pressure): n',len(t),'median',np.median(t),'median |rho|',np.median(abs(t)),'frac>0.5',(t>.5).mean(),'frac<-0.5',(t<-.5).mean())
def resid(y,X):
    return y-X@np.linalg.lstsq(X,y,rcond=None)[0]
def partial(df,feat,mode):
    out={}
    for s,g in df.groupby('subject'):
        g=g[[feat,'press','session','t_s']].dropna()
        x=st.rankdata(g.press);y=st.rankdata(g[feat]);ses=g.session.values
        if mode=='pooled_ctrl_session': X=np.c_[np.ones(len(g)),st.rankdata(ses)]
        elif mode=='pooled_ctrl_session_time': X=np.c_[np.ones(len(g)),st.rankdata(ses),st.rankdata(g.t_s)]
        else:  # within session, linear+quadratic time per session
            cols=[]
            for k in np.unique(ses):
                m=(ses==k).astype(float);tt=g.t_s.values*m;tt=tt-m*tt.sum()/m.sum();tt=tt/(np.abs(tt).max()+1e-9)
                cols+=[m] if mode=='within_rank_no_time' else [m,tt]
                if mode=='within_ctrl_time_quad': cols.append(m*(tt**2-(tt[m>0]**2).mean()))
            X=np.array(cols).T
        a=resid(x,X);b=resid(y,X)
        out[s]=np.corrcoef(a,b)[0,1] if a.std()>1e-9 and b.std()>1e-9 else np.nan
    return pd.Series(out)
rows=[]
for mode in ['pooled','within_session','pooled_ctrl_session','pooled_ctrl_session_time','within_rank_no_time','within_ctrl_time_linear','within_ctrl_time_quad','time_only_within']:
    res=[]
    for f in MORPH:
        if mode in('pooled','within_session'): r=participant_rhos(U,f,'press',mode)
        elif mode=='time_only_within':
            r=participant_rhos(U,f,'t_s','within_session')
        else: r=partial(U,f,mode)
        s=summarize_effects(r.values);s.update(feature=f,analysis=mode);res.append(s)
    res=pd.DataFrame(res);res['p_holm']=holm(res.p_t.values);rows.append(res)
R=pd.concat(rows)
R.to_csv(ROOT / 'results' / 'tables' / 'rq1_time_adjusted.csv', index=False)
print(R.pivot(index='feature',columns='analysis',values='mean_rho').loc[MORPH].round(3).to_string())
print(R.pivot(index='feature',columns='analysis',values='p_holm').loc[MORPH].map(lambda v:f'{v:.1g}').to_string())
