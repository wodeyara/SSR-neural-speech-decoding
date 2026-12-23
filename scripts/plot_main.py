"""
Main-analysis figure (after merge_results.py):

    python scripts/plot_main.py --results results/all --out paper/images/main_results

A  mean reconstruction correlation (past-only context) per feature level and framework, mean +- 95% within-participant
   CI (Cousineau-Morey: participant means removed across all plotted configurations, Morey's correction);
B  paired differences (r) for the key contrasts, one dot per participant, mean +- 95% CI;
C  effect of temporal context for the offline pipeline: past-only minus +-200 ms (the context of the original
   framework of Verwoert et al.), same layout as B. The causal pipelines use past-only context throughout.
Style: ssr_decoding.figstyle (SSR blue, buffered bandpass orange, matched bandpass aqua, offline reference grey; markers
carry identity as well). Analysis details are given in the figure caption.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from ssr_decoding import config
from ssr_decoding import figstyle as fs
from ssr_decoding.experiments import load_group_result, participant_means

FRAMEWORKS = [  # (label, colour, marker, {level: (SET, context)}); colour follows the framework throughout the paper
    (
        'SSR',
        fs.BLUE,
        'o',
        {'Amplitude': ('SSR_amp', 'past'), '+ LF phase': ('SSR_phase', 'past'), '+ PAC': ('SSR_pac', 'past')},
    ),
    (
        'Buffered bandpass',
        fs.ORANGE,
        's',
        {
            'HG': ('HG_buf', 'past'),
            'Amplitude': ('HG_LPamp_buf', 'past'),
            '+ LF phase': ('HG_LP_buf', 'past'),
            '+ PAC': ('HG_LP_PAC_buf', 'past'),
        },
    ),
    (
        'Matched bandpass',
        fs.AQUA,
        '^',
        {
            'Amplitude': ('BPm_amp_buf', 'past'),
            '+ LF phase': ('BPm_phase_buf', 'past'),
            '+ PAC': ('BPm_pac_buf', 'past'),
        },
    ),
    (
        'Offline bandpass',
        fs.OFFLINE,
        'D',
        {'HG': ('HG_vw', 'past'), '+ LF phase': ('HG_LP_vw', 'past'), '+ PAC': ('HG_LP_PAC_vw', 'past')},
    ),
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
    ('Offline, HG', ('HG_vw', 'past'), ('HG_vw', 'sym')),
    ('Offline, + LF phase', ('HG_LP_vw', 'past'), ('HG_LP_vw', 'sym')),
    ('Offline, + PAC', ('HG_LP_PAC_vw', 'past'), ('HG_LP_PAC_vw', 'sym')),
]


def load(results, name, ctx):
    """Reconstruction correlation of every participant (mean over folds and Mel bins), None if not available."""
    result = load_group_result(results, name, causal_stack=ctx == 'past')
    return None if result is None else participant_means(result)


def ci95(x):
    """Half-width of the 95% confidence interval of the mean."""
    return stats.t.ppf(0.975, len(x) - 1) * np.std(x, ddof=1) / np.sqrt(len(x))


def diff_panel(ax, items, results):
    """Horizontal dot plot: one row per contrast, dots = participants, dark = mean +- 95% CI."""
    rng = np.random.default_rng(0)
    for i, (_, a, b) in enumerate(items):
        xa, xb = load(results, *a), load(results, *b)
        if xa is None or xb is None:
            continue
        d = xa - xb
        ax.scatter(d, i + rng.uniform(-0.16, 0.16, len(d)), s=26, color=fs.LGREY, zorder=2, lw=0)
        ax.errorbar(d.mean(), i, xerr=ci95(d), fmt='o', ms=8, color=fs.INK, capsize=0, lw=2.4, zorder=3)
    ax.axvline(0, color=fs.INK2, lw=0.9)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([item[0] for item in items], color=fs.INK)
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
            ms=10,
            lw=2,
            capsize=0,
            label=framework,
            mec=fs.SURF,
            mew=1.2,
            zorder=3,
        )
        for k in range(len(levels) - 1):  # connect only adjacent feature levels (no line across a missing level)
            if levels[k + 1] - levels[k] == 1:
                ax.plot(x[k : k + 2], y[k : k + 2], color=color, lw=2, zorder=2)
    ax.set_xticks(range(len(LEVELS)))
    ax.set_xticklabels(['High gamma\nonly', 'Amplitude', '+ LF phase', '+ PAC'], color=fs.INK)
    ax.set_ylabel('Reconstruction correlation')
    ax.yaxis.grid(True, color=fs.GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=2, columnspacing=1.5, handletextpad=0.4)


def left_edge(ax):
    """Left edge of the axes including its labels, in figure coordinates."""
    fig = ax.figure
    return ax.get_tightbbox(fig.canvas.get_renderer()).x0 / (fig.get_figwidth() * fig.dpi)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--results', type=Path, default=config.PROJECT_ROOT / 'results/all')
    parser.add_argument(
        '--out',
        type=Path,
        default=config.PROJECT_ROOT / 'paper/images/main_results',
        help='output file without extension; .svg, .pdf and .png are written',
    )
    args = parser.parse_args()
    fs.apply()

    fig = plt.figure(figsize=(fs.W, 8.4))
    grid = fig.add_gridspec(
        2,
        2,
        width_ratios=[1, 0.82],
        height_ratios=[1.75, 0.75],
        hspace=0.62,
        wspace=0.95,
        left=0.08,
        right=0.985,
        top=0.94,
        bottom=0.2,
    )
    ax_a, ax_b, ax_c = (fig.add_subplot(cell) for cell in (grid[:, 0], grid[0, 1], grid[1, 1]))
    accuracy_panel(ax_a, args.results)
    diff_panel(ax_b, CONTRASTS, args.results)
    diff_panel(ax_c, CONTEXT, args.results)
    fig.canvas.draw()  # the label widths set the position of the panel letters
    right_column = min(left_edge(ax_b), left_edge(ax_c))
    fs.panel(ax_a, 'A', 'Reconstruction accuracy', x_fig=left_edge(ax_a))
    fs.panel(ax_b, 'B', 'Paired differences', x_fig=right_column, y_ref=ax_a)
    fs.panel(ax_c, 'C', 'Past-only minus ±200 ms context, offline', x_fig=right_column)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fs.save(fig, args.out)
    print(f'wrote {args.out}.svg/.pdf/.png')


if __name__ == '__main__':
    main()
