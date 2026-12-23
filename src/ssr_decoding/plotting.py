"""
Common look of all figures of the paper.

The four series colours are fixed to the pipeline they stand for, in every figure. Because colour alone is not enough
for all readers, each pipeline also has its own marker.
"""

#: Text and axes, secondary text, grid lines, single participants, and the light companion of COLOR_SSR.
INK, MUTED, GRID = '#1f1f1e', '#6b6a64', '#e4e3df'
PARTICIPANT_GREY = '#9a9992'
SSR_LIGHT = '#86b6ef'

COLOR_SSR = '#2a78d6'  # state-space rhythms (causal)
COLOR_BUFFERED = '#eb6834'  # fixed-band bandpass, buffered (causal)
COLOR_MATCHED = '#1baf7a'  # bandpass matched to the SSR oscillators (causal)
COLOR_OFFLINE = '#eda100'  # fixed-band bandpass, offline (Verwoert et al.)
COLOR_DRAFT = '#7a7f8a'  # causal FIR bandpass of the original draft (comparisons only)

MARKER_SSR, MARKER_BUFFERED, MARKER_MATCHED, MARKER_OFFLINE = 'o', 's', '^', 'D'


def style_axes(ax, grid='y', labelsize=9):
    """Remove the top and right spines, mute the axes and draw recessive grid lines ('x', 'y' or None)."""
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=labelsize)
    if grid:
        getattr(ax, f'{grid}axis').grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
