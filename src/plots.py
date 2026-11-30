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
from matplotlib.colors import LinearSegmentedColormap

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


def confusion_matrices(confusion: dict, path: Path):
    """Fig 2: confusion matrices for both targets, with counts. One blue scale
    from light to dark; numbers turn white on dark cells."""
    titles = {"ADHD_Outcome": ("ADHD diagnosis", ["No ADHD", "ADHD"]), "Sex_F": ("Sex", ["Male", "Female"])}
    cmap = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cde2fb", "#6da7ec", "#256abf", "#0d366b"])
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.6))
    for ax, (target, counts) in zip(axes, confusion.items()):
        title, names = titles[target]
        ax.imshow(counts, cmap=cmap, vmin=0, vmax=counts.max())
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{counts[i, j]}", ha="center", va="center", fontsize=15,
                        color="white" if counts[i, j] > 0.55 * counts.max() else INK)
        ax.set_xticks([0, 1], names)
        ax.set_yticks([0, 1], names)
        ax.set_xticks([0.5], minor=True)
        ax.set_yticks([0.5], minor=True)
        ax.grid(which="minor", color="white", linewidth=2)  # gap between cells
        ax.tick_params(which="both", length=0, colors=INK)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_xlabel("Predicted", color=INK_2)
        ax.set_ylabel("Actual", color=INK_2)
        ax.set_title(title, color=INK, fontsize=11)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor="white")
    return fig


def slide_scores_chart(table_numeric: pd.DataFrame, labels: dict, highlight: str, path: Path,
                       width_in: float = 7.1, height_in: float = 2.75, fontsize: int = 18):
    """The bar chart for slide 4: only the rows shown on the slide, with short
    labels, drawn at exactly the size it is placed at, so its text is 18 pt on
    the slide. `labels` maps Table 1 model names to the short names."""
    rows = table_numeric[table_numeric["model"].isin(labels)]
    names = [labels[m] + (" (final)" if m == highlight else "") for m in rows["model"]]
    means, sds = rows["project_score_mean"].to_numpy(), rows["project_score_sd"].to_numpy()
    y = np.arange(len(names))[::-1]
    colors = [ACCENT if m == highlight else NEUTRAL for m in rows["model"]]

    with plt.rc_context({"font.size": fontsize}):
        fig, ax = plt.subplots(figsize=(width_in, height_in))
        ax.barh(y, means, height=0.55, color=colors, zorder=2)
        ax.errorbar(means, y, xerr=sds, fmt="none", ecolor=INK, elinewidth=1.2, capsize=3, zorder=3)
        ax.set_yticks(y, names)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
        ax.set_xlabel("Project score (mean ± SD)", color=INK_2, fontsize=fontsize)  # short, so it fits
        ax.set_ylabel("Model", color=INK_2, fontsize=fontsize)
        _style(ax)
        ax.tick_params(labelsize=fontsize)
        fig.tight_layout(pad=0.2)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200, facecolor="white")  # no bbox trimming: keeps the exact size
    return fig


def project_score_bars(table_numeric: pd.DataFrame, highlight: str, path: Path):
    """Fig 1: the project score of every Table 1 row (mean, with SD over the
    folds as error bars), in Table 1 order, final model highlighted."""
    names = table_numeric["model"].tolist()
    means = table_numeric["project_score_mean"].to_numpy()
    sds = table_numeric["project_score_sd"].to_numpy()
    y = np.arange(len(names))[::-1]  # first Table 1 row at the top

    fig, ax = plt.subplots(figsize=(8.5, 1.5 + 0.28 * len(names)))  # compact: Table 1 is long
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


def feature_block_comparison(fold_scores: dict[str, pd.DataFrame], path: Path):
    """Fig 3: compare logistic-regression input blocks on the same CV folds."""
    labels = {
        "Logistic regression, metadata, tuned thresholds": "Metadata",
        "LR, connectome only": "Connectome",
        "LR, metadata + connectome": "Metadata + connectome",
        "LR, tangent-space connectome": "Tangent space",
    }
    missing = set(labels) - set(fold_scores)
    if missing:
        raise KeyError(f"Missing CV results for Fig 3: {sorted(missing)}")

    reference_folds = fold_scores[next(iter(labels))]["fold"].tolist()
    for name in labels:
        if fold_scores[name]["fold"].tolist() != reference_folds:
            raise ValueError("Fig 3 model rows must use the same ordered CV folds")

    metrics = [
        ("adhd_f1", "ADHD weighted F1"),
        ("sex_f1", "Sex weighted F1"),
        ("project_score", "Project score"),
    ]
    y = np.arange(len(labels))[::-1]
    fig, axes = plt.subplots(1, len(metrics), figsize=(9.4, 3.2), sharey=True)
    reference_name = "LR, metadata + connectome"
    for ax, (metric, title) in zip(axes, metrics):
        means = np.asarray([fold_scores[name][metric].mean() for name in labels])
        sds = np.asarray([fold_scores[name][metric].std(ddof=1) for name in labels])
        colors = [ACCENT if name == reference_name else NEUTRAL for name in labels]
        ax.barh(y, means, height=0.56, color=colors, zorder=2)
        ax.errorbar(means, y, xerr=sds, fmt="none", ecolor=INK, capsize=3, zorder=3)
        ax.set_xlim(0, 1)
        ax.set_xticks(np.linspace(0, 1, 5))
        ax.set_title(title, color=INK, fontsize=9)
        ax.set_xlabel("Mean ± SD", color=INK_2, fontsize=8)
        _style(ax)
    axes[0].set_yticks(y, [labels[name] for name in labels])
    axes[0].set_ylabel("Input block (logistic regression)", color=INK_2, fontsize=8)
    for ax in axes[1:]:
        ax.tick_params(axis="y", left=False, labelleft=False)
    fig.suptitle("Development-set CV comparison of connectome input blocks", x=0.01,
                 ha="left", color=INK, fontsize=10)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor="white")
    return fig
