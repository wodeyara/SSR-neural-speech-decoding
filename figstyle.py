# Copied from mssr_burstiness/scripts/figstyle.py (author style file, 7 Oct 2026). Keep in sync.
"""Shared style for the paper's figures (7 Oct 2026).

Design rules (agreed with the author):
  1. Sizes: tick labels 12 pt; axis labels, panel titles and legends 14 pt; panel letters 16 pt bold. Figures are drawn on
     a ~12-in-wide canvas (W), so that at the journal's 7.5-in width the text prints at ~7.5-9 pt.
  2. Capitalise the first word of every panel title, axis label and legend entry; keep method names as spelled.
  3. Notation: $f_0$, $\\rho$, $\\psi$, $R^2$ in mathtext.
  4. Panels show results; analysis details (data sources, splits, n, CI definitions) go in captions and Methods.
  5. Panels fill their grid cell; legends never cover data; panel letters aligned.
  6. Colour follows the entity: bank = blue, offline references = grey, each comparison method its own hue.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

W = 12.0                                  # canvas width (in)
TICK, LABEL, TITLE, LEGEND, ANNOT, LETTER = 12, 14, 14, 13, 12, 16
INK, INK2, GRID, SURF = "#1f1f1e", "#52514e", "#dcdbd5", "#ffffff"
# categorical palette (validated: dataviz reference palette, fixed order)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"
LBLUE, GREY, LGREY = "#86b6ef", "#7d7c75", "#b9b8b0"
BANK, BANK_LIGHT, OFFLINE = BLUE, LBLUE, GREY

def apply():
    plt.rcParams.update({
        "svg.fonttype": "none", "pdf.fonttype": 42, "font.family": "DejaVu Sans", "font.size": LABEL,
        "axes.labelsize": LABEL, "axes.titlesize": TITLE, "xtick.labelsize": TICK, "ytick.labelsize": TICK,
        "legend.fontsize": LEGEND, "legend.frameon": False, "legend.handlelength": 1.4, "legend.borderaxespad": 0.2,
        "axes.linewidth": 0.9, "xtick.major.width": 0.9, "ytick.major.width": 0.9, "xtick.major.size": 4,
        "ytick.major.size": 4, "axes.spines.top": False, "axes.spines.right": False, "axes.labelcolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": INK2, "text.color": INK, "lines.linewidth": 1.6,
        "mathtext.fontset": "dejavusans", "axes.titlepad": 8, "figure.dpi": 100})

def panel(ax, letter, text="", dx=-0.0, dy=8, gap=22, x_fig=None, fig=None, y_ref=None):
    """Bold panel letter (16 pt) and capitalised title (14 pt) above the top-left corner of ax.
    dx: letter offset from the axes' left edge in points (negative = left); x_fig: put the letter at this figure x
    instead (to align letters across panels whose axes start at different x); y_ref: an axes whose top sets the
    baseline (to align letters in a row). Returns (letter, title) artists."""
    fig = fig or ax.figure; bb = ax.get_position()
    if x_fig is not None: dx = (x_fig - bb.x0)*fig.get_figwidth()*72
    if y_ref is not None: dy = dy + (y_ref.get_position().y1 - bb.y1)*fig.get_figheight()*72   # same baseline as y_ref
    a = ax.annotate(letter, xy=(0, 1), xycoords="axes fraction", xytext=(dx, dy), textcoords="offset points",
                    fontsize=LETTER, fontweight="bold", color=INK, ha="left", va="bottom", annotation_clip=False)
    b = ax.annotate(text, xy=(0, 1), xycoords="axes fraction", xytext=(dx + gap, dy + 0.5), textcoords="offset points",
                    fontsize=TITLE, color=INK, ha="left", va="bottom", annotation_clip=False) if text else None
    return a, b

def save(fig, path_noext, dpi=300):
    for ext in ("svg", "pdf", "png"):
        fig.savefig(f"{path_noext}.{ext}", dpi=dpi if ext == "png" else None, bbox_inches="tight")
