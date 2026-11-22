"""Draw the two method diagrams in docs/figures/.  python scripts/make_diagrams.py"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / 'docs' / 'figures'
INK, MUTED, LINE, FILL = '#1a1a19', '#62615b', '#2a78d6', '#eef4fc'


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w / 100, h / 100))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, w), ylim=(h, 0))
    ax.axis('off')
    return fig, ax


def box(ax, x, y, w, h, title, sub=None, fill=FILL, edge=LINE):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=8', fc=fill, ec=edge, lw=1.3))
    if sub:
        ax.text(x + w / 2, y + h * 0.33, title, ha='center', va='center', fontsize=10.5, color=INK, fontweight='bold')
        ax.text(x + w / 2, y + h * 0.69, sub, ha='center', va='center', fontsize=9, color=MUTED)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha='center', va='center', fontsize=10.5, color=INK, fontweight='bold')


def arrow(ax, x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='-|>', color=MUTED, lw=1.3, shrinkA=0, shrinkB=0))


def pipeline():
    steps = [('WF-PPG dataset', '27 participants, 165 sessions, wrist + finger PPG, pressure, ECG'),
             ('Dataset audit and exclusions', 'flat pressure, pressure artefacts, unusable ECG, finger sync'),
             ('Signal preprocessing', '0.5-8 Hz band-pass, beat detection, 8 s windows'),
             ('Morphology, quality and pressure features', 'ECG is used only to make the reliability label'),
             ('RQ1: pressure and morphology', 'participant-level correlations, confidence intervals'),
             ('RQ2: wrist versus finger control', 'fingertip channel outside the wrist clamp'),
             ('RQ3: participant-independent reliability models', 'leave-one-participant-out, A versus B is the primary test'),
             ('RQ4: exploratory blood-pressure analysis', 'one cuff reading per session, not a device validation'),
             ('Statistical evaluation and sensitivity analyses', 'bootstrap, multiplicity correction, alternative definitions'),
             ('Findings and limitations', None)]
    w, h, bh, gap = 620, 0, 56, 22
    h = len(steps) * (bh + gap) - gap + 20
    fig, ax = canvas(w, h)
    for i, (t, s) in enumerate(steps):
        y = 10 + i * (bh + gap)
        box(ax, 40, y, w - 80, bh, t, s)
        if i:
            arrow(ax, w / 2, y - gap + 1, w / 2, y - 1)
    fig.savefig(OUT / 'research_pipeline.png', dpi=170)
    plt.close(fig)


def design():
    fig, ax = canvas(760, 520)
    box(ax, 170, 14, 420, 56, '9,150 eight-second windows, 27 participants', 'label: PPG heart rate within 5 bpm of ECG (reliable) or not')
    box(ax, 170, 96, 420, 56, 'Leave one participant out', '27 folds; the test participant is never seen in training')
    arrow(ax, 380, 70, 380, 95)
    ax.add_patch(FancyBboxPatch((20, 180), 720, 232, boxstyle='round,pad=0,rounding_size=10', fc='none', ec=MUTED, lw=1, ls=(0, (5, 4))))
    ax.text(36, 200, 'Inside each training fold only: imputation, scaling, hyperparameter choice (grouped inner CV), decision threshold', fontsize=9.3, color=INK, va='center')
    arrow(ax, 380, 152, 380, 179)
    box(ax, 40, 222, 330, 80, 'Model A', 'PPG morphology + signal quality')
    box(ax, 390, 222, 330, 80, 'Model B', 'Model A + contact-pressure features', fill='#fdeee7', edge='#eb6834')
    box(ax, 40, 318, 330, 78, 'Model C', 'pressure features only')
    box(ax, 390, 318, 330, 78, 'Model D', 'one feature: template correlation')
    box(ax, 100, 444, 560, 62, 'Primary endpoint', 'mean over participants of AUROC(B) minus AUROC(A), on held-out windows')
    arrow(ax, 380, 412, 380, 443)
    fig.savefig(OUT / 'experimental_design.png', dpi=170)
    plt.close(fig)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    pipeline()
    design()
