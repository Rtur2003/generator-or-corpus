"""Sizes, fonts and system colors of the figures (IEEE column widths)."""
import matplotlib as mpl

MM = 1 / 25.4
COL = 88.9 * MM  # IEEE single column

# The five colors stay distinct under color-vision deficiency, and the markers repeat the identity in grayscale.
SYSTEMS = ["S1", "S5", "S6", "S8", "S9"]
NAME = {"S1": "AURIS-47", "S5": "wav2vec 2.0", "S6": "XLS-R", "S8": "MERT", "S9": "CLAP"}
COLOR = {"S1": "#b07d2b", "S5": "#2c5aa0", "S6": "#2a9d8f", "S8": "#c2185b", "S9": "#a070c8"}
MARKER = {"S1": "o", "S5": "s", "S6": "^", "S8": "D", "S9": "v"}
INK = "#222222"
GRID_ALPHA = 0.15


def use():
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "lines.linewidth": 1.0,
        "lines.markersize": 5,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.transparent": True,
        "figure.facecolor": "none",
        "axes.facecolor": "none",
    })


def save(fig, path):
    """Vector PDF (fonts embedded) plus a 600-dpi PNG, both at final size, transparent."""
    fig.savefig(path.with_suffix(".pdf"), transparent=True)
    fig.savefig(path.with_suffix(".png"), dpi=600, transparent=True)
