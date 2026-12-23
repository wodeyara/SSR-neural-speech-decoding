"""
Schematic of the decoding pipeline and of the four feature extractors compared in the paper (figure 1).

    python scripts/plot_pipeline_schematic.py [--out paper/images/pipeline_schematic]

A  decoding pipeline: sEEG -> features in 50 ms windows -> past-only context -> PLS -> log-mel spectrogram,
   evaluated against the recorded spectrogram;
B  feature extractors: SSR, buffered (causal) bandpass, matched bandpass and offline bandpass.
Drawn in the shared style (ssr_decoding.figstyle); no data are needed.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.patches import FancyBboxPatch

from ssr_decoding import config
from ssr_decoding import figstyle as fs


def box(ax, x, y, w, h, text, ec, lw=1.4, fill=0.08):
    """Rounded box with centred text; the edge colour also tints the background."""
    ax.add_patch(
        FancyBboxPatch(
            (x - w / 2, y - h / 2), w, h, boxstyle='round,pad=0,rounding_size=0.08', ec=ec, fc=to_rgba(ec, fill), lw=lw
        )
    )
    ax.text(x, y, text, ha='center', va='center', fontsize=fs.ANNOT, color=fs.INK, linespacing=1.3)


def arrow(ax, p0, p1, color=fs.INK2):
    """Arrow from p0 to p1."""
    ax.annotate(
        '',
        xy=p1,
        xytext=p0,
        arrowprops=dict(arrowstyle='-|>', color=color, lw=1.4, shrinkA=0, shrinkB=0, mutation_scale=14),
    )


def canvas(fig, rect, height_in):
    """Axes without frame whose data units are inches."""
    ax = fig.add_axes(rect)
    ax.set_xlim(0, fs.W)
    ax.set_ylim(0, height_in)
    ax.axis('off')
    return ax


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        '--out',
        type=Path,
        default=config.PROJECT_ROOT / 'paper/images/pipeline_schematic',
        help='output file without extension; .svg, .pdf and .png are written',
    )
    args = parser.parse_args()
    fs.apply()
    H, hA, hB = 8.15, 2.55, 4.5  # figure, panel A and panel B heights (in)
    fig = plt.figure(figsize=(fs.W, H))
    axA = canvas(fig, [0, (H - 0.45 - hA) / H, 1, hA / H], hA)
    axB = canvas(fig, [0, 0.1 / H, 1, hB / H], hB)

    # ---- A: decoding pipeline -------------------------------------------------------------------------------
    w, h, gap, x0 = 1.7, 0.86, 0.28, 0.2
    xs = [x0 + w / 2 + i * (w + gap) for i in range(6)]
    y1, y2 = hA - 0.55, 0.55
    texts = [
        'sEEG\n1024 Hz',
        'Feature\nextraction (B)',
        '50 ms windows,\n10 ms step',
        'Past-only context,\n−400 to 0 ms',
        'PLS regression\n(nested CV)',
        'Reconstructed\nspectrogram',
    ]
    for i, (x, t) in enumerate(zip(xs, texts)):
        box(axA, x, y1, w, h, t, fs.INK if i == 1 else fs.INK2, lw=2.0 if i == 1 else 1.4, fill=0.0 if i else 0.05)
        if i:
            arrow(axA, (xs[i - 1] + w / 2, y1), (x - w / 2, y1))
    # audio branch: recorded spectrogram as training target and for evaluation
    box(axA, xs[0], y2, w, h, 'Audio\n48 kHz', fs.INK2, fill=0.0)
    xm, wm = (xs[2] + xs[3]) / 2, 2.2
    box(axA, xm, y2, wm, h, 'Log-mel spectrogram,\n23 bins', fs.INK2, fill=0.0)
    arrow(axA, (xs[0] + w / 2, y2), (xm - wm / 2, y2))
    box(axA, xs[5], y2, w, h, 'Correlation $r$\n(10-fold CV)', fs.INK2, fill=0.0)
    arrow(axA, (xm + wm / 2, y2), (xs[5] - w / 2, y2))
    arrow(axA, (xs[4], y2), (xs[4], y1 - h / 2))
    axA.plot([xs[4]], [y2], 'o', ms=5, color=fs.INK2)
    axA.text(
        xs[4] + 0.08,
        (y1 - h / 2 + y2) / 2,
        'Training\ntarget',
        ha='left',
        va='center',
        fontsize=fs.ANNOT,
        color=fs.INK2,
        linespacing=1.2,
    )
    arrow(axA, (xs[5], y1 - h / 2), (xs[5], y2 + h / 2))

    # ---- B: feature extractors ------------------------------------------------------------------------------
    rows = [
        (
            'SSR',
            fs.BLUE,
            'Each new sample\n(state carried over)',
            'Kalman filter with\nSOMATA parameters',
            'Oscillator amplitude,\nLF phase, PAC',
            'Causal',
        ),
        (
            'Buffered\nbandpass',
            fs.ORANGE,
            'Last 400 ms',
            'Zero-phase Butterworth,\n70–170 Hz and < 20 Hz',
            'Hilbert amplitude,\nLF phase, PAC',
            'Causal',
        ),
        (
            'Matched\nbandpass',
            fs.AQUA,
            'Last 400 ms',
            'Zero-phase Butterworth\nat each SSR band',
            'Hilbert amplitude,\nLF phase, PAC',
            'Causal',
        ),
        (
            'Offline\nbandpass',
            fs.OFFLINE,
            'Whole recording',
            'Zero-phase Butterworth,\n70–170 Hz and < 20 Hz',
            'Hilbert amplitude,\nLF phase, PAC',
            'Uses future\nsamples',
        ),
    ]
    wb, hb, gb = 2.5, 0.76, 0.22
    cx = [3.4, 6.2, 9.0]
    heads = ['Data used for each window', 'Filter', 'Features (50 ms means)']
    ytop = hB - 0.3
    for x, t in zip(cx, heads):
        axB.text(x, ytop, t, ha='center', va='center', fontsize=fs.ANNOT, color=fs.INK2)
    for r, (name, col, c1, c2, c3, tag) in enumerate(rows):
        y = ytop - 0.3 - hb / 2 - r * (hb + gb)
        axB.text(
            0.35, y, name, ha='left', va='center', fontsize=fs.LABEL, color=col, fontweight='bold', linespacing=1.2
        )
        for i, (x, t) in enumerate(zip(cx, (c1, c2, c3))):
            box(axB, x, y, wb, hb, t, col)
            if i:
                arrow(axB, (cx[i - 1] + wb / 2, y), (x - wb / 2, y), color=col)
        axB.text(
            cx[-1] + wb / 2 + 0.3,
            y,
            tag,
            ha='left',
            va='center',
            fontsize=fs.ANNOT,
            color=fs.INK if tag == 'Causal' else fs.INK2,
            linespacing=1.2,
        )

    fs.panel(axA, 'A', 'Decoding pipeline', dx=12, dy=-4)
    fs.panel(axB, 'B', 'Feature extraction', dx=12, dy=-4)
    fs.save(fig, args.out)
    plt.close(fig)
    print(f'wrote {args.out}.svg/.pdf/.png')


if __name__ == '__main__':
    main()
