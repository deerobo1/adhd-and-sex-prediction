"""
Figures for the slides and report, saved as static PNGs.

Colour rules: one blue accent for the model a figure is about, neutral grey
for every other mark; text stays in near-black or grey ink and never takes
a data colour; gridlines are thin and recessive. The final model is also
named in its label, so colour is never the only cue.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ACCENT = "#2a78d6"   # the model the figure is about
NEUTRAL = "#898781"  # every other mark
INK = "#0b0b0b"      # primary text
INK_2 = "#52514e"    # axis labels and ticks
GRID = "#e1e0d9"     # hairline gridlines
AXIS = "#c3c2b7"     # baseline


def _style(ax) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(axis="x", colors=INK_2, labelsize=9, length=0)
    ax.tick_params(axis="y", colors=INK, labelsize=9, length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def project_score_bars(table_numeric: pd.DataFrame, highlight: str, path: Path):
    """Fig 1: the project score of every Table 1 row (mean, with SD over the
    folds as error bars), in Table 1 order, final model highlighted."""
    names = table_numeric["model"].tolist()
    means = table_numeric["project_score_mean"].to_numpy()
    sds = table_numeric["project_score_sd"].to_numpy()
    y = np.arange(len(names))[::-1]  # first Table 1 row at the top

    fig, ax = plt.subplots(figsize=(8.5, 1.5 + 0.40 * len(names)))
    ax.barh(y, means, height=0.36, color=[ACCENT if n == highlight else NEUTRAL for n in names], zorder=2)
    ax.errorbar(means, y, xerr=sds, fmt="none", ecolor=INK, elinewidth=1.0, capsize=3, capthick=1.0, zorder=3)
    ax.set_yticks(y, [f"{n}  (final)" if n == highlight else n for n in names])
    ax.set_xlim(0, 1)
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.set_xlabel("Project score (mean of the weighted F1 for ADHD and for sex)", color=INK_2, fontsize=9.5)
    ax.set_ylabel("Model (Table 1 row)", color=INK_2, fontsize=9.5)
    _style(ax)
    if highlight in names:  # label only the bar the figure is about
        i = names.index(highlight)
        ax.text(means[i] + sds[i] + 0.012, y[i], f"{means[i]:.3f}", va="center", ha="left", color=INK, fontsize=9)
    # Figure-level title aligned to the left edge, so long model names can't push it off the canvas.
    fig.suptitle("Cross-validated project score by model (mean ± SD over the same 5 folds)",
                 x=0.01, ha="left", color=INK, fontsize=10.5)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor="white")
    return fig
