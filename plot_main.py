"""
Main-analysis figure (after merge_results.py):

    python plot_main.py --results results/all --out paper/images/main_results

A  mean reconstruction correlation (past-only context) per feature level and framework, mean +- 95% within-participant
   CI (Cousineau-Morey: participant means removed across all plotted configurations, Morey's correction);
B  paired differences (r) for the key contrasts, one dot per participant, mean +- 95% CI;
C  effect of temporal context for the offline pipeline: past-only minus +-200 ms (the context of the original
   framework of Verwoert et al.), same layout as B. The causal pipelines use past-only context throughout.
Style: figstyle.py (SSR blue, buffered bandpass orange, matched bandpass aqua, offline reference grey; markers carry
identity as well). Analysis details are given in the figure caption.
"""
import argparse
import os

import numpy as np
from scipy import stats

import figstyle as fs
import matplotlib.pyplot as plt

fs.apply()
FRAMEWORKS = [  # (label, colour, marker, {level: (SET, context)}); colour follows the framework throughout the paper
    ('SSR', fs.BLUE, 'o',
     {'Amplitude': ('SSR_amp', 'past'), '+ LF phase': ('SSR_phase', 'past'), '+ PAC': ('SSR_pac', 'past')}),
    ('Buffered bandpass', fs.ORANGE, 's',
     {'HG': ('HG_buf', 'past'), 'Amplitude': ('HG_LPamp_buf', 'past'), '+ LF phase': ('HG_LP_buf', 'past'),
      '+ PAC': ('HG_LP_PAC_buf', 'past')}),
    ('Matched bandpass', fs.AQUA, '^',
     {'Amplitude': ('BPm_amp_buf', 'past'), '+ LF phase': ('BPm_phase_buf', 'past'), '+ PAC': ('BPm_pac_buf', 'past')}),
    ('Offline bandpass', fs.OFFLINE, 'D',
     {'HG': ('HG_vw', 'past'), '+ LF phase': ('HG_LP_vw', 'past'), '+ PAC': ('HG_LP_PAC_vw', 'past')}),
]
LEVELS = ['HG', 'Amplitude', '+ LF phase', '+ PAC']
CONTRASTS = [  # (label, a, b): a - b
    ('SSR − buffered, amplitude', ('SSR_amp', 'past'), ('HG_LPamp_buf', 'past')),
    ('SSR − buffered, + LF phase', ('SSR_phase', 'past'), ('HG_LP_buf', 'past')),
    ('SSR − buffered, + PAC', ('SSR_pac', 'past'), ('HG_LP_PAC_buf', 'past')),
    ('SSR − matched, + PAC', ('SSR_pac', 'past'), ('BPm_pac_buf', 'past')),
    ('SSR − offline, + PAC', ('SSR_pac', 'past'), ('HG_LP_PAC_vw', 'past')),
    ('Buffered − offline, + LF phase', ('HG_LP_buf', 'past'), ('HG_LP_vw', 'past')),
    ('SSR: LF phase − amplitude', ('SSR_phase', 'past'), ('SSR_amp', 'past')),
    ('Buffered: LF phase − HG', ('HG_LP_buf', 'past'), ('HG_buf', 'past')),
]
CONTEXT = [  # offline pipeline only: past-only versus the +-200 ms context of the original framework
    ('Offline, HG', 'HG_vw'), ('Offline, + LF phase', 'HG_LP_vw'), ('Offline, + PAC', 'HG_LP_PAC_vw'),
]


def load(results, name, ctx):
    f = os.path.join(results, f"cmp_{name}{'_causal' if ctx == 'past' else ''}_nestedlinearResults.npy")
    if not os.path.exists(f):
        return None
    a = np.load(f)
    return a.reshape(a.shape[0], -1).mean(axis=1)   # participant means over folds and Mel bins


def ci95(x):
    return stats.t.ppf(0.975, len(x) - 1) * np.std(x, ddof=1) / np.sqrt(len(x))


def diff_panel(ax, items, results):
    """Horizontal dot plot: one row per contrast, dots = participants, dark = mean +- 95% CI."""
    rng = np.random.default_rng(0)
    for i, (label, a, b) in enumerate(items):
        xa, xb = load(results, *a), load(results, *b)
        if xa is None or xb is None:
            continue
        d = xa - xb
        ax.scatter(d, i + rng.uniform(-0.16, 0.16, len(d)), s=26, color=fs.LGREY, zorder=2, lw=0)
        ax.errorbar(d.mean(), i, xerr=ci95(d), fmt='o', ms=8, color=fs.INK, capsize=0, lw=2.4, zorder=3)
    ax.axvline(0, color=fs.INK2, lw=0.9)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([it[0] for it in items], color=fs.INK)
    ax.set_ylim(len(items) - 0.5, -0.5)
    ax.set_xlabel(r'Difference in correlation ($\Delta r$)')
    ax.tick_params(axis='y', length=0)
    ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    ax.spines['left'].set_visible(False)
    ax.xaxis.grid(True, color=fs.GRID, lw=0.8)
    ax.set_axisbelow(True)


def within_ci(table):
    """Cousineau-Morey within-participant 95% CI per column of a participants x conditions table."""
    k = table.shape[1]
    norm = table - table.mean(axis=1, keepdims=True) + table.mean()
    sd = norm.std(axis=0, ddof=1) * np.sqrt(k / (k - 1))
    return stats.t.ppf(0.975, table.shape[0] - 1) * sd / np.sqrt(table.shape[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--results', default='results/all')
    ap.add_argument('--out', default='paper/images/main_results')
    args = ap.parse_args()

    fig = plt.figure(figsize=(fs.W, 8.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 0.82], height_ratios=[1.75, 0.75], hspace=0.62, wspace=0.95,
                          left=0.08, right=0.985, top=0.94, bottom=0.2)
    ax = fig.add_subplot(gs[:, 0])
    # all plotted configurations as one participants x conditions table (for the within-participant CI)
    cells = [(fi, lev, load(args.results, *sets[lev])) for fi, (_, _, _, sets) in enumerate(FRAMEWORKS)
             for lev in LEVELS if lev in sets]
    cells = [c for c in cells if c[2] is not None]
    table = np.column_stack([c[2] for c in cells])
    wci = dict(((c[0], c[1]), w) for c, w in zip(cells, within_ci(table)))
    offs = np.linspace(-0.21, 0.21, len(FRAMEWORKS))
    for fi, ((label, col, mk, sets), o) in enumerate(zip(FRAMEWORKS, offs)):
        xs, ms, cs = [], [], []
        for j, lev in enumerate(LEVELS):
            if (fi, lev) in wci:
                x = load(args.results, *sets[lev])
                xs.append(j + o); ms.append(x.mean()); cs.append(wci[(fi, lev)])
        ax.errorbar(xs, ms, yerr=cs, fmt=mk, color=col, ms=10, lw=2, capsize=0, label=label,
                    mec=fs.SURF, mew=1.2, zorder=3)
        for k in range(len(xs) - 1):        # connect only adjacent feature levels (no line across a missing level)
            if round(xs[k + 1] - xs[k]) == 1:
                ax.plot(xs[k:k + 2], ms[k:k + 2], color=col, lw=2, zorder=2)
    ax.set_xticks(range(len(LEVELS)))
    ax.set_xticklabels(['High gamma\nonly', 'Amplitude', '+ LF phase', '+ PAC'], color=fs.INK)
    ax.set_ylabel('Reconstruction correlation')
    ax.yaxis.grid(True, color=fs.GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=2, columnspacing=1.5, handletextpad=0.4)

    axb = fig.add_subplot(gs[0, 1])
    diff_panel(axb, CONTRASTS, args.results)
    axc = fig.add_subplot(gs[1, 1])
    diff_panel(axc, [(lab, (s, 'past'), (s, 'sym')) for lab, s in CONTEXT], args.results)
    fig.canvas.draw()
    left = lambda a: a.get_tightbbox(fig.canvas.get_renderer()).x0 / (fig.get_figwidth() * fig.dpi)
    xr = min(left(axb), left(axc))
    fs.panel(ax, 'A', 'Reconstruction accuracy', x_fig=left(ax))
    fs.panel(axb, 'B', 'Paired differences', x_fig=xr, y_ref=ax)
    fs.panel(axc, 'C', 'Past-only minus ±200 ms context, offline', x_fig=xr)
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    fs.save(fig, args.out)
    print(f'wrote {args.out}.svg/.pdf/.png')


if __name__ == '__main__':
    main()
