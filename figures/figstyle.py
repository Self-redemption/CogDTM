"""Shared styling for all figures: conference-grade typography and palette.

Imports must remain side-effect-free at module load; only `apply()` mutates
matplotlib rcParams. Every figure script should call `apply()` once at the top
of its `__main__` block, then construct figures with the helpers below.
"""
from __future__ import annotations

from typing import Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt

# Paul Tol "bright" qualitative palette (color-blind friendly).
PALETTE = {
    "ours":   "#EE6677",  # rose -- always our method
    "base1":  "#4477AA",  # blue
    "base2":  "#228833",  # green
    "base3":  "#CCBB44",  # mustard
    "base4":  "#66CCEE",  # cyan
    "base5":  "#AA3377",  # purple
    "grey":   "#BBBBBB",
    "dark":   "#222222",
    "light":  "#DDDDDD",
}

# Categorical cycle used when many series share a panel (e.g. K topics).
CATEGORICAL = [
    "#4477AA", "#EE6677", "#228833", "#CCBB44", "#66CCEE", "#AA3377",
    "#117733", "#882255", "#88CCEE", "#DDCC77", "#999933", "#332288",
]

# Sequential / divergent colormaps used by all heatmaps in the paper.
CMAP_SEQ = "viridis"
CMAP_DIV = "RdBu_r"
CMAP_HEAT = "magma"

# Page geometry (IEEE/ACM two-column).
COL_WIDTH = 3.3   # inches, single column
DBL_WIDTH = 6.9   # inches, full text width


def apply() -> None:
    """Set rcParams once per figure script."""
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Nimbus Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9.0,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 7.0,
        "legend.frameon": False,
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.visible": False,
        "ytick.minor.visible": False,
        "grid.color": "#DDDDDD",
        "grid.linestyle": "--",
        "grid.linewidth": 0.4,
        "lines.linewidth": 1.2,
        "lines.markersize": 3.5,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": False,
    })


def enable_cjk() -> None:
    """Switch to a CJK-capable serif font without losing the math/Latin look.

    Tries common Chinese/Japanese serif faces in order. Call this in figure
    scripts that render vocabulary tokens (Fig 3 / 5 / 7 / 8 for CHNCI)."""
    cjk_candidates = [
        "AR PL UMing CN", "Noto Serif CJK SC", "Noto Serif CJK JP",
        "Source Han Serif SC", "Source Han Serif CN", "Songti SC", "STSong",
        "SimSun", "FangSong", "AR PL UKai CN", "Droid Sans Fallback",
        "Noto Sans CJK SC", "Noto Sans CJK JP", "Microsoft YaHei",
    ]
    mpl.rcParams["font.family"] = "serif"
    mpl.rcParams["font.serif"] = cjk_candidates + ["Times New Roman", "Times", "DejaVu Serif"]
    mpl.rcParams["font.sans-serif"] = cjk_candidates + ["DejaVu Sans"]
    mpl.rcParams["axes.unicode_minus"] = False


def figure_single(height: float = 2.2) -> Tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=(COL_WIDTH, height))
    return fig, ax


def figure_double(height: float = 2.6, ncols: int = 2, nrows: int = 1):
    fig, axes = plt.subplots(nrows, ncols, figsize=(DBL_WIDTH, height))
    return fig, axes


def light_grid(ax: plt.Axes) -> None:
    ax.grid(True, which="major", axis="both", alpha=0.6)
    ax.set_axisbelow(True)


def annotate_corner(ax: plt.Axes, text: str, corner: str = "upper right", pad: float = 0.04) -> None:
    """Place a small annotation block inside the axes."""
    ha = "right" if "right" in corner else "left"
    va = "top" if "upper" in corner else "bottom"
    x = 1.0 - pad if ha == "right" else pad
    y = 1.0 - pad if va == "top" else pad
    ax.text(
        x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=7,
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#BBBBBB", "lw": 0.4, "alpha": 0.85},
    )


def save(fig: plt.Figure, out_path: str) -> None:
    import os
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    fig.savefig(out_path)
    if out_path.endswith(".pdf"):
        png_path = out_path[:-4] + ".png"
        fig.savefig(png_path, dpi=300)
    plt.close(fig)
