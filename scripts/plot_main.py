"""
Main-analysis figure (after merge_results.py):

    python scripts/plot_main.py --results results/all --out paper/images/main_results

A  mean reconstruction correlation (past-only context) per feature level and framework, mean +- 95% within-participant
   CI (Cousineau-Morey: participant means removed across all plotted configurations, Morey's correction);
B  paired differences (r) for the key contrasts, one dot per participant, mean +- 95% CI;
C  effect of temporal context: past-only minus +-200 ms, same layout as B.
Colours and markers identify the four pipelines in all figures of the paper (ssr_decoding.plotting).
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from ssr_decoding import config
from ssr_decoding.experiments import load_group_result, participant_means
from ssr_decoding.plotting import (
    COLOR_BUFFERED,
    COLOR_MATCHED,
    COLOR_OFFLINE,
    COLOR_SSR,
    INK,
    MARKER_BUFFERED,
    MARKER_MATCHED,
    MARKER_OFFLINE,
    MARKER_SSR,
    MUTED,
    PARTICIPANT_GREY,
    style_axes,
)

FRAMEWORKS = [  # (label, colour, marker, {level: (SET, context)})
    (
        'SSR (causal)',
        COLOR_SSR,
        MARKER_SSR,
        {'Amplitude': ('SSR_amp', 'past'), '+ LF phase': ('SSR_phase', 'past'), '+ PAC': ('SSR_pac', 'past')},
    ),
    (
        'Bandpass, buffered (causal)',
        COLOR_BUFFERED,
        MARKER_BUFFERED,
        {
            'HG': ('HG_buf', 'past'),
            'Amplitude': ('HG_LPamp_buf', 'past'),
            '+ LF phase': ('HG_LP_buf', 'past'),
            '+ PAC': ('HG_LP_PAC_buf', 'past'),
        },
    ),
    (
        'Matched bandpass (causal)',
        COLOR_MATCHED,
        MARKER_MATCHED,
        {
            'Amplitude': ('BPm_amp_buf', 'past'),
            '+ LF phase': ('BPm_phase_buf', 'past'),
            '+ PAC': ('BPm_pac_buf', 'past'),
        },
    ),
    (
        'Bandpass, offline (Verwoert et al.)',
        COLOR_OFFLINE,
        MARKER_OFFLINE,
        {'HG': ('HG_vw', 'past'), '+ LF phase': ('HG_LP_vw', 'past'), '+ PAC': ('HG_LP_PAC_vw', 'past')},
    ),
]
LEVELS = ['HG', 'Amplitude', '+ LF phase', '+ PAC']
CONTRASTS = [  # (label, a, b): a - b
    ('SSR − buffered BP, amplitude', ('SSR_amp', 'past'), ('HG_LPamp_buf', 'past')),
    ('SSR − buffered BP, + LF phase', ('SSR_phase', 'past'), ('HG_LP_buf', 'past')),
    ('SSR − buffered BP, + PAC', ('SSR_pac', 'past'), ('HG_LP_PAC_buf', 'past')),
    ('SSR − matched BP, + PAC', ('SSR_pac', 'past'), ('BPm_pac_buf', 'past')),
    ('SSR − offline BP, + PAC', ('SSR_pac', 'past'), ('HG_LP_PAC_vw', 'past')),
    ('buffered − offline BP, + LF phase', ('HG_LP_buf', 'past'), ('HG_LP_vw', 'past')),
    ('SSR: + LF phase − amplitude', ('SSR_phase', 'past'), ('SSR_amp', 'past')),
    ('buffered BP: + LF phase − HG', ('HG_LP_buf', 'past'), ('HG_buf', 'past')),
]
CONTEXT = [
    ('Offline BP, HG', 'HG_vw'),
    ('Offline BP, + LF phase', 'HG_LP_vw'),
    ('Offline BP, + PAC', 'HG_LP_PAC_vw'),
    ('SSR, amplitude', 'SSR_amp'),
    ('SSR, + LF phase', 'SSR_phase'),
    ('SSR, + PAC', 'SSR_pac'),
]


def load(results, name, ctx):
    """Reconstruction correlation of every participant (mean over folds and Mel bins), None if not available."""
    result = load_group_result(results, name, causal_stack=ctx == 'past')
    return None if result is None else participant_means(result)


def ci95(x):
    """Half-width of the 95% confidence interval of the mean."""
    return stats.t.ppf(0.975, len(x) - 1) * np.std(x, ddof=1) / np.sqrt(len(x))


def diff_panel(ax, items, results, title, xlabel):
    """Horizontal dot plot: one row per contrast, dots = participants, black = mean +- 95% CI."""
    rng = np.random.default_rng(0)
    for i, (_, a, b) in enumerate(items):
        xa, xb = load(results, *a), load(results, *b)
        if xa is None or xb is None:
            continue
        d = xa - xb
        ax.scatter(d, i + rng.uniform(-0.15, 0.15, len(d)), s=14, color=PARTICIPANT_GREY, zorder=2, lw=0)
        ax.errorbar(d.mean(), i, xerr=ci95(d), fmt='o', ms=6, color=INK, capsize=0, lw=2, zorder=3)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([item[0] for item in items], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel, fontsize=9, color=INK)
    ax.set_title(title, loc='left', fontsize=10, color=INK)
    style_axes(ax, grid='x', labelsize=8)


def within_ci(table):
    """Cousineau-Morey within-participant 95% CI per column of a participants x conditions table."""
    k = table.shape[1]
    norm = table - table.mean(axis=1, keepdims=True) + table.mean()
    sd = norm.std(axis=0, ddof=1) * np.sqrt(k / (k - 1))
    return stats.t.ppf(0.975, table.shape[0] - 1) * sd / np.sqrt(table.shape[0])


def accuracy_panel(ax, results):
    """Mean reconstruction correlation per feature level, one series per framework."""
    # all plotted configurations as one participants x conditions table (for the within-participant CI)
    means = {
        (framework, level): load(results, *sets[level])
        for framework, _, _, sets in FRAMEWORKS
        for level in LEVELS
        if level in sets
    }
    means = {key: values for key, values in means.items() if values is not None}
    ci = dict(zip(means, within_ci(np.column_stack(list(means.values())))))

    offsets = np.linspace(-0.21, 0.21, len(FRAMEWORKS))
    for (framework, color, marker, _), offset in zip(FRAMEWORKS, offsets):
        levels = [j for j, level in enumerate(LEVELS) if (framework, level) in means]
        x = [j + offset for j in levels]
        y = [means[framework, LEVELS[j]].mean() for j in levels]
        yerr = [ci[framework, LEVELS[j]] for j in levels]
        ax.errorbar(
            x,
            y,
            yerr=yerr,
            fmt=marker,
            color=color,
            ms=7,
            lw=1.5,
            capsize=0,
            label=framework,
            mec='white',
            mew=1.0,
            zorder=3,
        )
        for k in range(len(levels) - 1):  # connect only adjacent feature levels (no line across a missing level)
            if levels[k + 1] - levels[k] == 1:
                ax.plot(x[k : k + 2], y[k : k + 2], color=color, lw=1.5, zorder=2)
    ax.set_xticks(range(len(LEVELS)))
    ax.set_xticklabels(['High gamma\nonly', 'Amplitude', '+ LF phase', '+ PAC'], fontsize=8)
    ax.set_ylabel('Mean reconstruction r (past-only context)', fontsize=9, color=INK)
    ax.set_title('A  Reconstruction accuracy', loc='left', fontsize=10, color=INK)
    style_axes(ax, labelsize=8)
    ax.legend(fontsize=7.5, frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--results', type=Path, default=config.PROJECT_ROOT / 'results/all')
    parser.add_argument(
        '--out',
        type=Path,
        default=config.PROJECT_ROOT / 'paper/images/main_results',
        help='output file without extension; .png and .pdf are written',
    )
    args = parser.parse_args()
    plt.switch_backend('Agg')

    fig = plt.figure(figsize=(12, 7.2))
    grid = fig.add_gridspec(2, 2, width_ratios=[1, 1.15], height_ratios=[1.25, 1], hspace=0.42, wspace=0.55)
    accuracy_panel(fig.add_subplot(grid[:, 0]), args.results)
    diff_panel(fig.add_subplot(grid[0, 1]), CONTRASTS, args.results, 'B  Paired differences (past-only context)', 'Δr')
    diff_panel(
        fig.add_subplot(grid[1, 1]),
        [(label, (name, 'past'), (name, 'sym')) for label, name in CONTEXT],
        args.results,
        'C  Past-only (−400…0 ms) minus ±200 ms context',
        'Δr',
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for extension in ('png', 'pdf'):
        fig.savefig(f'{args.out}.{extension}', dpi=200, bbox_inches='tight')
    print(f'wrote {args.out}.png/.pdf')


if __name__ == '__main__':
    main()
