"""
The project metric, implemented once and used everywhere: in validation,
threshold tuning, Table 1, Table 2 and the slides.

Brief: the F1 score of each target, averaged over the two targets, with
children who are both female and diagnosed with ADHD weighted 2x when F1 is
computed. Plain accuracy is reported for context only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_sample_weight

ADHD = "ADHD_Outcome"
SEX = "Sex_F"
TARGETS = (ADHD, SEX)


def metric_weights(y_adhd, y_sex) -> np.ndarray:
    """Weight of each child in the metric: 2 for a girl with ADHD, otherwise 1."""
    y_adhd, y_sex = np.asarray(y_adhd), np.asarray(y_sex)
    return 1 + ((y_adhd == 1) & (y_sex == 1)).astype(int)


def weighted_f1(y_true, y_pred, weights) -> float:
    """F1 of the positive class with the metric's weights. zero_division=0
    gives the same value as sklearn's default (0.0), without the warning."""
    return float(f1_score(np.asarray(y_true), np.asarray(y_pred), sample_weight=weights, zero_division=0))


def project_score(y_adhd, y_sex, p_adhd, p_sex) -> float:
    """The project metric, as in the brief's sketch:

        w = 1 + ((y_adhd == 1) & (y_sex == 1))   # 2 for female ADHD, else 1
        f1_adhd = f1_score(y_adhd, p_adhd, sample_weight=w)
        f1_sex  = f1_score(y_sex,  p_sex,  sample_weight=w)
        return (f1_adhd + f1_sex) / 2
    """
    w = metric_weights(y_adhd, y_sex)
    f1_adhd = weighted_f1(y_adhd, p_adhd, w)
    f1_sex = weighted_f1(y_sex, p_sex, w)
    return (f1_adhd + f1_sex) / 2


def adhd_by_sex(y_adhd, y_sex, p_adhd) -> dict[str, float]:
    """How the ADHD predictions treat girls and boys separately (not part of
    the project score):
    recall              share of children WITH ADHD that are found
    false-positive rate share of children WITHOUT ADHD that are flagged
    """
    y_adhd, y_sex, p_adhd = np.asarray(y_adhd), np.asarray(y_sex), np.asarray(p_adhd)
    out = {}
    for name, sex in (("girls", 1), ("boys", 0)):
        with_adhd = (y_sex == sex) & (y_adhd == 1)
        without = (y_sex == sex) & (y_adhd == 0)
        out[f"adhd_recall_{name}"] = float(p_adhd[with_adhd].mean()) if with_adhd.any() else float("nan")
        out[f"adhd_fpr_{name}"] = float(p_adhd[without].mean()) if without.any() else float("nan")
    return out


def score_row(y_adhd, y_sex, p_adhd, p_sex) -> dict[str, float]:
    """Every number Table 1 and Table 2 report for one set of 0/1 predictions,
    plus how ADHD predictions split between girls and boys."""
    w = metric_weights(y_adhd, y_sex)
    row = {
        "adhd_f1": weighted_f1(y_adhd, p_adhd, w),
        "sex_f1": weighted_f1(y_sex, p_sex, w),
        "project_score": project_score(y_adhd, y_sex, p_adhd, p_sex),
        "adhd_accuracy": float(accuracy_score(np.asarray(y_adhd), np.asarray(p_adhd))),
        "sex_accuracy": float(accuracy_score(np.asarray(y_sex), np.asarray(p_sex))),
    }
    assert abs(row["project_score"] - (row["adhd_f1"] + row["sex_f1"]) / 2) < 1e-12
    row.update(adhd_by_sex(y_adhd, y_sex, p_adhd))
    return row


# ---------------------------------------------------------------------------
# The decision rule the weighted metric implies
# ---------------------------------------------------------------------------
def metric_scores(p_adhd, p_female, p_both) -> dict[str, np.ndarray]:
    """Scores whose cut-off maximises the metric's weighted F1.

    For calibrated probabilities, F1-optimal predictions threshold
    s_T = E[w * y_T | x] / E[w | x] (the plug-in argument, here with weights).
    With w = 1 + y_adhd * y_female this gives
        ADHD:   (p_adhd + p_both)   / (1 + p_both)
        female: (p_female + p_both) / (1 + p_both)
    where p_both = P(ADHD and female | x). So a child who looks female needs
    less evidence to be flagged with ADHD, and vice versa.
    """
    p_adhd, p_female, p_both = map(np.asarray, (p_adhd, p_female, p_both))
    return {ADHD: (p_adhd + p_both) / (1 + p_both), SEX: (p_female + p_both) / (1 + p_both)}


# ---------------------------------------------------------------------------
# Decision thresholds
# ---------------------------------------------------------------------------
THRESHOLD_GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)


def best_threshold(y_true, proba, weights, grid: np.ndarray = THRESHOLD_GRID) -> float:
    """Probability cut-off that maximises weighted F1 for one target.

    Only ever called on out-of-fold probabilities from training data, never
    on the fold being scored. When several cut-offs tie, the middle one is
    returned, which is more stable than the edge of the plateau.
    """
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    scores = np.array([weighted_f1(y_true, (proba >= t).astype(int), weights) for t in grid])
    best = grid[scores >= scores.max() - 1e-12]
    return float(best[len(best) // 2])


# ---------------------------------------------------------------------------
# Sample weights for training (the imbalance options compared in Section 6)
# ---------------------------------------------------------------------------
WEIGHT_SCHEMES = ("none", "balanced", "metric", "balanced_metric")


def sample_weights(Y: pd.DataFrame, target: str, scheme: str) -> np.ndarray | None:
    """Training weights for one target, rescaled to mean 1 so the strength of
    regularisation stays comparable across schemes.

    none             no weights
    balanced         each class of this target carries equal total weight
    metric           the metric's own weights: 2x for girls with ADHD
    balanced_metric  balanced x metric
    """
    if scheme == "none":
        return None
    if scheme not in WEIGHT_SCHEMES:
        raise ValueError(f"Unknown weight scheme {scheme!r}; use one of {WEIGHT_SCHEMES}")
    metric = metric_weights(Y[ADHD], Y[SEX]).astype(float)
    balanced = compute_sample_weight("balanced", Y[target].to_numpy())
    weights = {"balanced": balanced, "metric": metric, "balanced_metric": balanced * metric}[scheme]
    return weights / weights.mean()
