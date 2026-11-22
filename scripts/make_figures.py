"""Regenerate the result figures from the tables in results/tables/.  python scripts/make_figures.py"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAB, FIG = ROOT / 'results' / 'tables', ROOT / 'results' / 'figures'
BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
INK, MUTED, GRID = '#1a1a19', '#62615b', '#e4e3dd'
plt.rcParams.update({'font.size': 11, 'axes.edgecolor': '#b5b4ad', 'axes.labelcolor': INK, 'text.color': INK,
                     'xtick.color': MUTED, 'ytick.color': INK, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True,
                     'figure.facecolor': 'white', 'savefig.facecolor': 'white', 'legend.frameon': False})

NAMES = {'amp': 'Pulse amplitude', 'rise': 'Rise time', 'pw50': 'Pulse width at 50%', 'area_norm': 'Normalised area',
         'upslope': 'Maximum upslope', 'downslope': 'Maximum downslope', 'peak_pos': 'Relative peak position',
         'dp_ratio': 'Diastolic peak ratio', 'dp_prom': 'Diastolic peak prominence', 'skew': 'Skewness', 'kurt': 'Kurtosis'}
ORDER = list(NAMES)


def save(fig, name):
    fig.savefig(FIG / name, dpi=160, bbox_inches='tight')
    plt.close(fig)


def forest(ax, series, ylabels, offset=0.22):
    """series: list of (label, est, lo, hi, colour, marker)."""
    y = np.arange(len(ylabels))[::-1]
    n = len(series)
    for i, (label, est, lo, hi, col, mk) in enumerate(series):
        yy = y + offset * ((n - 1) / 2 - i)
        ax.errorbar(est, yy, xerr=[est - lo, hi - est], fmt=mk, color=col, ms=6.5, lw=1.8, capsize=0, label=label)
    ax.set_yticks(y, ylabels)
    ax.axvline(0, color=INK, lw=1)
    ax.grid(axis='y', visible=False)
    ax.tick_params(axis='y', length=0)


def legend_top(ax, ncol):
    ax.legend(loc='lower left', bbox_to_anchor=(-0.02, 1.0), ncol=ncol, handletextpad=0.4, columnspacing=1.4, fontsize=10)


def pressure_morphology():
    d = pd.read_csv(TAB / 'rq1_pressure_morphology.csv')
    t = pd.read_csv(TAB / 'rq1_time_adjusted.csv')
    rows = [('All beats', d[d['mode'] == 'pooled'], BLUE, 'o'),
            ('Within session', d[d['mode'] == 'within_session'], ORANGE, 's'),
            ('Within session, linear time removed', t[t.analysis == 'within_ctrl_time_linear'], AQUA, 'D')]
    series = []
    for label, x, col, mk in rows:
        x = x.set_index('feature').loc[ORDER]
        series.append((label, x.mean_rho.values, x.ci_lo.values, x.ci_hi.values, col, mk))
    fig, ax = plt.subplots(figsize=(8.6, 7.2))
    forest(ax, series, [NAMES[f] for f in ORDER])
    ax.set_xlabel('Mean participant Spearman correlation with contact pressure (95% CI)')
    legend_top(ax, 3)
    ax.set_title('Pressure and wrist PPG shape, 27 participants', loc='left', pad=32, fontsize=13)
    save(fig, 'pressure_morphology.png')


def wrist_vs_finger():
    d = pd.read_csv(TAB / 'rq2_finger_control.csv')
    series = []
    for label, ch, col, mk in [('Wrist (under the clamp)', 'wrist', BLUE, 'o'), ('Fingertip (not under the clamp)', 'finger', ORANGE, 's')]:
        x = d[d.channel == ch].set_index('feature').loc[ORDER]
        series.append((label, x.mean_rho.values, x.ci_lo.values, x.ci_hi.values, col, mk))
    diff = d[d.channel == 'wrist_minus_finger'].set_index('feature').loc[ORDER]
    labels = [NAMES[f] + (' *' if diff.p_holm[f] < 0.05 else '') for f in ORDER]
    fig, ax = plt.subplots(figsize=(8.6, 6.8))
    forest(ax, series, labels, offset=0.3)
    ax.set_xlabel('Mean participant Spearman correlation with wrist pressure (95% CI)')
    legend_top(ax, 2)
    ax.set_title('Wrist versus simultaneous fingertip PPG (session-matched)', loc='left', pad=32, fontsize=13)
    fig.text(0.01, -0.01, '* wrist-minus-finger difference significant after Holm correction', color=MUTED, fontsize=9.5)
    save(fig, 'wrist_vs_finger.png')


def model_comparison():
    pp = pd.read_csv(TAB / 'rq3_participant_metrics.csv', dtype={'subject': str})
    m = pd.read_csv(TAB / 'rq3_metrics.csv')
    rng = np.random.default_rng(0)
    labels = ['A: morphology + quality', 'B: A + pressure', 'B_norm: B + session-normalised pressure',
              'C: pressure only', 'D: single template-correlation heuristic']
    short = ['A: morphology + quality', 'B: A + pressure', 'B_norm: + normalised pressure', 'C: pressure only', 'D: template correlation']
    series = []
    for label, algo, col, mk in [('Gradient boosting (primary)', 'gradient boosting', BLUE, 'o'), ('Logistic regression', 'logistic regression', ORANGE, 's')]:
        est, lo, hi = [], [], []
        for name in labels:
            v = pp[(pp.model == name) & (pp.algorithm == algo)].auroc.values
            if len(v) == 0:
                est.append(np.nan); lo.append(np.nan); hi.append(np.nan); continue
            bs = v[rng.integers(0, len(v), (5000, len(v)))].mean(1)
            est.append(v.mean()); lo.append(np.quantile(bs, .025)); hi.append(np.quantile(bs, .975))
        series.append((label, np.array(est), np.array(lo), np.array(hi), col, mk))
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    forest(ax, series, short, offset=0.28)
    for yy, e in zip(np.arange(len(short))[::-1], series[0][1]):
        if np.isfinite(e):
            ax.annotate(f'{e:.3f}', (e, yy + 0.14), textcoords='offset points', xytext=(0, 5), ha='center', fontsize=9, color=INK)
    ax.axvline(0.5, color=MUTED, lw=1, ls='--')
    ax.set_xlim(0.45, 0.95)
    ax.set_ylim(-0.5, 4.65)
    ax.set_xlabel('Mean participant AUROC (95% CI, 22 participants); 0.5 = chance')
    legend_top(ax, 2)
    ax.set_title('Adding pressure to PPG features did not improve AUROC', loc='left', pad=32, fontsize=13)
    s = pd.read_csv(TAB / 'sensitivity_analysis.csv').iloc[0]
    fig.text(0.01, -0.03, f'Primary paired difference B minus A (gradient boosting): {s.mean_participant_dAUROC:+.4f}, '
             f'95% CI {s.ci_lo:+.4f} to {s.ci_hi:+.4f}, Wilcoxon p = {s.p_wilcoxon:.2f}', color=INK, fontsize=10)
    save(fig, 'reliability_model_comparison.png')


def heterogeneity():
    pp = pd.read_csv(TAB / 'rq3_participant_metrics.csv', dtype={'subject': str})
    g = pp[pp.algorithm == 'gradient boosting'].pivot(index='subject', columns='model', values='auroc')
    a, b = g['A: morphology + quality'], g['B: A + pressure']
    d = (b - a).sort_values()
    fig, (l, r) = plt.subplots(1, 2, figsize=(9.2, 4.4), gridspec_kw={'width_ratios': [1, 1.35], 'wspace': 0.28})
    l.plot([0.4, 1], [0.4, 1], color=MUTED, lw=1, ls='--')
    l.scatter(a, b, s=48, color=BLUE, edgecolor='white', linewidth=1.2, zorder=3)
    l.set(xlim=(0.5, 1.0), ylim=(0.5, 1.0), xlabel='AUROC, model A', ylabel='AUROC, model B (A + pressure)')
    l.set_aspect('equal')
    l.set_title('Each dot is a participant', loc='left', fontsize=11)
    x = np.arange(len(d))
    r.vlines(x, 0, d.values, color=BLUE, lw=2)
    r.plot(x, d.values, 'o', color=BLUE, ms=6)
    r.axhline(0, color=INK, lw=1)
    r.set_xticks([])
    r.set_xlabel('Participants, sorted')
    r.set_ylabel('AUROC(B) minus AUROC(A)')
    r.grid(axis='x', visible=False)
    r.set_title(f'{(d > 0).sum()} of {len(d)} higher with pressure', loc='left', fontsize=11)
    fig.suptitle('Effect of adding pressure differs between participants', x=0.08, ha='left', fontsize=13)
    save(fig, 'participant_heterogeneity.png')


def sensitivity():
    s = pd.read_csv(TAB / 'sensitivity_analysis.csv')
    labels = ['Primary (5 bpm)', '3 bpm threshold', '10 bpm threshold', 'Spectral HR label', 'Dataset AC signal',
              'Low pressure variation', 'No-HR windows removed*', 'Logistic regression']
    series = [('Mean within participant', s.mean_participant_dAUROC.values, s.ci_lo.values, s.ci_hi.values, BLUE, 'o'),
              ('All windows pooled', s.pooled_dAUROC.values, s.pooled_ci_lo.values, s.pooled_ci_hi.values, ORANGE, 's')]
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    forest(ax, series, labels, offset=0.3)
    ax.set_xlabel('AUROC(B) minus AUROC(A), 95% CI;  above zero favours adding pressure')
    legend_top(ax, 2)
    ax.set_title('No sensitivity analysis shows a reliable gain from pressure', loc='left', pad=32, fontsize=13)
    fig.text(0.01, -0.02, '* post hoc check added at final QA; models were not refitted', color=MUTED, fontsize=9.5)
    save(fig, 'sensitivity_analysis.png')


if __name__ == '__main__':
    FIG.mkdir(parents=True, exist_ok=True)
    for f in (pressure_morphology, wrist_vs_finger, model_comparison, heterogeneity, sensitivity):
        f()
    print('figures written to', FIG.relative_to(ROOT))
