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
from matplotlib.ticker import FormatStrFormatter

ACCENT = "#2a78d6"   # the model the figure is about
NEUTRAL = "#898781"  # every other mark
INK = "#0b0b0b"      # primary text
INK_2 = "#52514e"    # axis labels and ticks
GRID = "#e1e0d9"     # hairline gridlines
AXIS = "#c3c2b7"     # baseline
FLOOR = "Dummy: always positive"  # the score any real model must beat


def _style(ax) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(axis="x", colors=INK_2, labelsize=9, length=0)
    ax.tick_params(axis="y", colors=INK, labelsize=9, length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _score_limits(means: np.ndarray, sds: np.ndarray, pad: float, keep_above: float = 0.6) -> tuple[float, float]:
    """x limits on a 0.02 grid, from just below the lowest whisker of the rows scoring above `keep_above` to just
    past the highest whisker, plus `pad` for the one value label. Rows below the left limit are drawn off-scale."""
    shown = means >= keep_above
    lo = np.floor(np.min(means[shown] - sds[shown]) / 0.02 + 1e-9) * 0.02
    hi = np.ceil(np.max(means + sds) / 0.02 - 1e-9) * 0.02
    return float(lo), float(hi + pad)


def _score_dots(ax, y, means, sds, colors, lo: float, hi: float, dot: float, line: float, fontsize: float) -> None:
    """A dot at each row's mean with a ± 1 SD whisker in the same colour. The axis is zoomed to where the rows
    differ, so a row below it gets a left-pointing marker at the edge and its value instead."""
    for yi, m, s, c in zip(y, means, sds, colors):
        if m < lo:
            ax.plot(lo + 0.03 * (hi - lo), yi, marker="<", color=c, markersize=dot, zorder=3)
            ax.text(lo + 0.055 * (hi - lo), yi, f"{m:.3f}, off the scale", va="center", ha="left", color=INK_2,
                    fontsize=fontsize)
            continue
        ax.plot([m - s, m + s], [yi, yi], color=c, linewidth=line, solid_capstyle="round", zorder=2)
        ax.plot(m, yi, marker="o", color=c, markersize=dot, markeredgecolor="white", markeredgewidth=dot / 4,
                zorder=3)


def _score_bars(ax, y, means, sds, colors, height: float, capsize: float, line: float) -> None:
    """Horizontal bars from zero to each row's mean, with a ± 1 SD error bar over the folds. The axis starts at
    zero so bar lengths compare honestly; the value labels carry the small differences."""
    ax.barh(y, means, height=height, color=colors, zorder=2)
    ax.errorbar(means, y, xerr=sds, fmt="none", ecolor=INK, elinewidth=line, capsize=capsize, capthick=line,
                zorder=3)


def _floor_line(ax, value: float, label: str | None, fontsize: float) -> None:
    """The always-positive score as a dashed reference line: a threshold, not a gridline."""
    ax.axvline(value, color=INK_2, linewidth=0.9, linestyle=(0, (4, 3)), zorder=1)
    if label:
        ax.text(value, 1.0, f" {label} ({value:.3f})", transform=ax.get_xaxis_transform(), va="bottom", ha="left",
                color=INK_2, fontsize=fontsize)


def _save(fig, path: Path, **kwargs) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor="white", **kwargs)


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
    """The score chart for slide 4: only the rows shown on the slide, with short labels, drawn at exactly the
    size it is placed at, so its text is 18 pt on the slide. `labels` maps Table 1 model names to the short
    names. Bars from zero with ± SD error bars; the dashed line is always-positive."""
    rows = table_numeric[table_numeric["model"].isin(labels)]
    models = rows["model"].tolist()
    names = [labels[m] + (" (final)" if m == highlight else "") for m in models]
    means, sds = rows["project_score_mean"].to_numpy(), rows["project_score_sd"].to_numpy()
    y = np.arange(len(names))[::-1]

    with plt.rc_context({"font.size": fontsize}):
        fig, ax = plt.subplots(figsize=(width_in, height_in))
        if FLOOR in models:
            _floor_line(ax, means[models.index(FLOOR)], None, fontsize)
        _score_bars(ax, y, means, sds, [ACCENT if m == highlight else NEUTRAL for m in models],
                    height=0.62, capsize=4, line=1.6)
        if highlight in models:  # label only the model the slide is about
            i = models.index(highlight)
            ax.text(0.845, y[i], f"{means[i]:.3f}", va="center", ha="left", color=INK, fontsize=fontsize)
        ax.set_yticks(y, names)
        ax.set_ylim(-0.6, len(names) - 0.4)
        ax.set_xlim(0, 1.03)
        ax.set_xticks([0, 0.25, 0.5, 0.75])
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.set_xlabel("Score (mean ± SD)", color=INK_2, fontsize=fontsize)  # short, so it fits
        ax.set_ylabel("Model", color=INK_2, fontsize=fontsize)
        _style(ax)
        ax.tick_params(labelsize=fontsize)
        fig.tight_layout(pad=0.2)
        _save(fig, path)  # no bbox trimming: keeps the exact size
    return fig


def project_score_chart(table_numeric: pd.DataFrame, highlight: str, path: Path):
    """Fig 1: a bar chart of the project score of every Table 1 row, in Table 1 order: each bar is the mean over
    the folds, with a ± 1 SD error bar, and the final model is highlighted. Bars start at zero; each mean is
    written at the end of its bar. The dashed line is always-positive, the floor any real model must beat."""
    models = table_numeric["model"].tolist()
    means = table_numeric["project_score_mean"].to_numpy()
    sds = table_numeric["project_score_sd"].to_numpy()
    y = np.arange(len(models))[::-1]  # first Table 1 row at the top

    fig, ax = plt.subplots(figsize=(6.3, 0.85 + 0.155 * len(models)))  # drawn at its printed size: 8 pt text
    if FLOOR in models:
        _floor_line(ax, means[models.index(FLOOR)], None, 8)
        ax.text(means[models.index(FLOOR)], 1.0, f"always positive ({means[models.index(FLOOR)]:.3f}) ",
                transform=ax.get_xaxis_transform(), va="bottom", ha="right", color=INK_2, fontsize=8)
    _score_bars(ax, y, means, sds, [ACCENT if m == highlight else NEUTRAL for m in models],
                height=0.7, capsize=1.8, line=0.8)
    for yi, m, s, model in zip(y, means, sds, models):
        ax.text(0.84, yi, f"{m:.3f}", va="center", ha="left", fontsize=7,  # one column, clear of the bars
                color=INK if model == highlight else INK_2, fontweight="bold" if model == highlight else "normal")
    ax.set_yticks(y, [f"{m}  (final)" if m == highlight else m for m in models])
    ax.set_ylim(-0.6, len(models) - 0.4)
    ax.set_xlim(0, 0.96)
    ax.set_xticks(np.arange(0, 0.81, 0.2))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.set_xlabel("Project score: mean ± SD over the same 5 folds", color=INK_2, fontsize=8,
                  loc="right")  # the long row names leave the plot narrow: align the title to its right end
    ax.set_ylabel("Model (Table 1 row)", color=INK_2, fontsize=8)
    _style(ax)
    ax.tick_params(labelsize=8)
    fig.tight_layout(pad=0.3)
    _save(fig, path)
    return fig


def feature_block_comparison(fold_scores: dict[str, pd.DataFrame], path: Path):
    """Fig 3: compare logistic-regression input blocks on the same CV folds: a dot at the mean and a
    ± 1 SD whisker over the folds, each panel on its own axis zoomed to where the blocks differ."""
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
    fig, axes = plt.subplots(1, len(metrics), figsize=(6.3, 2.5), sharey=True)  # printed size: 8 pt text
    reference_name = "LR, metadata + connectome"
    colors = [ACCENT if name == reference_name else NEUTRAL for name in labels]
    for ax, (metric, title) in zip(axes, metrics):
        means = np.asarray([fold_scores[name][metric].mean() for name in labels])
        sds = np.asarray([fold_scores[name][metric].std(ddof=1) for name in labels])
        # Each panel is zoomed to where the blocks differ (its own scale), so gaps of 0.01-0.04 are visible.
        lo, hi = _score_limits(means, sds, pad=0.004, keep_above=0.0)
        _score_dots(ax, y, means, sds, colors, lo, hi, dot=6, line=1.6, fontsize=8)
        ax.set_xlim(lo, hi)
        step = 0.02 if hi - lo <= 0.09 else 0.04  # at most about four ticks in a narrow panel
        ax.set_xticks(np.arange(np.ceil(lo / step - 1e-9) * step, hi, step))
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.set_ylim(-0.6, len(labels) - 0.4)
        ax.set_title(title, color=INK, fontsize=9)
        ax.set_xlabel("Mean ± SD", color=INK_2, fontsize=8)
        _style(ax)
        ax.tick_params(labelsize=8)
    axes[0].set_yticks(y, [labels[name] for name in labels])
    axes[0].set_ylabel("Input block (logistic regression)", color=INK_2, fontsize=8)
    for ax in axes[1:]:
        ax.tick_params(axis="y", left=False, labelleft=False)
    fig.suptitle("Development-set CV comparison of connectome input blocks", x=0.01,
                 ha="left", color=INK, fontsize=9)
    fig.tight_layout()
    _save(fig, path)
    return fig
