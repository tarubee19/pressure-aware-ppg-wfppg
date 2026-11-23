# Feature definitions
All features are computed on the wrist green-channel PPG (PPG_Wrist_G) after a zero-phase 3rd-order Butterworth band-pass 0.5-8 Hz (primary), or on the dataset-provided PPG_Wrist_G_AC signal (sensitivity). Sampling rate 100 Hz (dataset-resampled; index-based timing). Amplitudes are in raw ADC counts after band-pass (a.u.). Pressure is the load-cell reading in UNCALIBRATED units (the dataset README gives no physical unit).

## Beat segmentation
Systolic peaks: scipy find_peaks, min distance 0.4 s (max 150 bpm), prominence >= 0.3 x SD of the filtered signal. Foot of beat k = minimum between peak k-1 and peak k. Beat k spans foot k to foot k+1. Beats with duration outside 0.4-1.5 s are flagged invalid. Beats overlapping pressure artefacts or flat-pressure sessions are excluded from analyses.

## Morphology (per beat; per-window median over valid beats whose systolic peak lies in the window)
- amp [a.u.]: systolic peak height above the foot.
- rise [s]: foot to systolic peak.
- pw50 [s]: duration the normalised beat stays >= 50% of peak height.
- area_norm [-]: mean of the foot-referenced, amplitude-normalised beat (area per unit amplitude and duration).
- upslope / downslope [1/s]: max / min first difference of the normalised beat x fs.
- peak_pos [-]: rise / beat duration.
- dp_ratio [-]: height (normalised) of the first secondary peak after the systolic peak (prominence >= 0.03, > 50 ms after systole); 0 if absent. dp_prom [-]: its prominence.
- skew, kurt [-]: skewness and excess kurtosis of the normalised beat samples.

## Signal quality (per 8 s window)
- tmpl_corr_mean / tmpl_corr_min [-]: Pearson correlation of each valid beat (resampled to 100 points, normalised) with the window median template (needs >= 3 beats).
- ibi_cv [-]: SD/mean of inter-beat intervals between detected systolic peaks.
- amp_cv [-]: SD/mean of beat amplitudes.
- spec_conc [-]: fraction of 0.5-8 Hz periodogram power within +/-0.15 Hz of the cardiac fundamental and its 2nd harmonic.
- inband_ratio [-]: power 0.5-4 Hz / power 0.5-8 Hz.
- baseline_drift [-]: SD of the <0.4 Hz low-passed raw signal / RMS of the band-passed signal.
- clip_frac [-]: fraction of samples equal to the session-wide raw min or max (ADC saturation).
- flat_frac [-]: fraction of zero first-differences in the raw signal.
- ac_rms [a.u.]: RMS of the band-passed signal. perf_index [%]: 100 x ac_rms / mean raw.
- n_beats: number of detected systolic peaks in the window.

## Contact pressure (per 8 s window; uncalibrated units)
p_mean, p_median, p_std, p_min, p_max, p_range, p_cv (= p_std/p_mean), p_slope (linear trend per second), p_mean_sq (p_mean squared, lets linear models represent an optimal range). Normalised variants (secondary, need per-user calibration and use the participant's unlabelled pressure distribution): p_mean_z (within-participant z-score) and p_mean_pct (within-participant percentile).
Per-beat pressure = mean load-cell reading from foot to next foot.

## Reference and labels
ECG R-peaks: band-pass 5-25 Hz, squared, 80 ms moving average, find_peaks, refined to local maximum of |filtered ECG|. ECG HR = 60/median RR in window; valid only if >= 5 R-peaks, no RR gap > 2 s, HR 40-160 bpm and RR CV <= 0.25. PPG-HR = 60/median inter-beat interval (>= 3 peaks, else undefined). hr_err = |PPG-HR - ECG-HR| (999 if PPG-HR undefined). Reliable (rel_5) = hr_err <= 5 bpm; rel_3, rel_10 sensitivity; rel_spec_* use the spectral-peak PPG-HR. ECG is never a model input.
