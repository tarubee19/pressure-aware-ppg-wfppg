import os

## Set WFPPG_DATA_DIR to point at a local copy of the dataset.
CFG = dict(
    DATA_DIR=os.environ.get('WFPPG_DATA_DIR', '/content/wfppg/WF-PPG (3rd)'),
    FS=100.0,
    BP_LO=0.5, BP_HI=8.0, BP_ORDER=3,
    HR_MAX=150.0, PROM_FRAC=0.3,
    BEAT_DUR_MIN=0.4, BEAT_DUR_MAX=1.5,
    WIN_S=8.0, STRIDE_S=4.0, MIN_BEATS_WIN=3,
    HR_ERR_THR=5.0, HR_ERR_SENS=(3.0, 10.0),
    ECG_HR_RANGE=(40.0, 160.0), ECG_RR_CV_MAX=0.25, ECG_MIN_R=5, ECG_MAX_GAP_S=2.0,
    SYNC_MAX_LAG_S=0.30, SYNC_MIN_R=0.40,
    MIN_SESSION_S=30.0, PRESSURE_FLAT_STD=0.5, NAN_FRAC_MAX=0.01,
    N_BOOT=5000, SEED=0,
)
