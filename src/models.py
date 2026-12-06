"""
The cross-validation harness shared by every Table 1 row.

A model is a Spec: one unfitted scikit-learn estimator per target, a
threshold rule and a sample-weight scheme. evaluate() runs a Spec on the
fixed folds, so every row comes from the same code, the same folds and the
same metric function. Everything an estimator learns (imputation, scaling,
encoding, PCA, ...) lives inside the estimator, so it is re-fitted on the
training folds of every split and never sees the fold being scored.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from src.data import ID, stratum
from src.metrics import ADHD, SEX, TARGETS, best_threshold, metric_scores, metric_weights, sample_weights, score_row

METRICS = ["adhd_f1", "sex_f1", "project_score", "adhd_accuracy", "sex_accuracy"]
TABLE1_COLUMNS = {
    "adhd_f1": "ADHD F1 (weighted)",
    "sex_f1": "Sex F1 (weighted)",
    "project_score": "Project score (mean of the two)",
    "adhd_accuracy": "ADHD accuracy",
    "sex_accuracy": "Sex accuracy",
}


@dataclass
class Spec:
    """One Table 1 row.

    models     {target: unfitted estimator}. Cloned before every fit, so the
               same object can be shared between targets and rows.
    threshold  probability cut-off: a number, "tuned" (chosen by CV inside
               the training data, never on the fold being scored), or a
               dict with one of those per target.
    weights    sample-weight scheme passed to fit(); see metrics.sample_weights.
    """

    name: str
    models: dict
    threshold: float | str | dict = 0.5
    weights: str = "none"
    note: str = ""

    def threshold_rule(self, target: str):
        return self.threshold[target] if isinstance(self.threshold, dict) else self.threshold

    def tunes_threshold(self) -> bool:
        return any(self.threshold_rule(t) == "tuned" for t in TARGETS)


@dataclass
class Result:
    spec: Spec
    fold_scores: pd.DataFrame  # one row per fold
    oof_proba: pd.DataFrame    # out-of-fold probability for every development child
    seconds: float

    def mean(self, metric: str) -> float:
        return float(self.fold_scores[metric].mean())

    def sd(self, metric: str) -> float:
        """Standard deviation over the folds (sample SD, ddof=1)."""
        return float(self.fold_scores[metric].std(ddof=1))


# ---------------------------------------------------------------------------
# Folds
# ---------------------------------------------------------------------------
def make_folds(Y: pd.DataFrame, n_folds: int, seed: int) -> np.ndarray:
    """Fold number (0 .. n_folds-1) for every row of Y, stratified by the
    four ADHD x sex groups."""
    folds = np.full(len(Y), -1)
    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (_, val) in enumerate(splitter.split(np.zeros(len(Y)), stratum(Y))):
        folds[val] = k
    assert (folds >= 0).all()
    return folds


def fold_splits(folds: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    return [(np.flatnonzero(folds != k), np.flatnonzero(folds == k)) for k in np.unique(folds)]


def inner_splits(Y: pd.DataFrame, n_inner: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    splitter = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(Y)), stratum(Y)))


# ---------------------------------------------------------------------------
# Fitting and predicting one estimator
# ---------------------------------------------------------------------------
def fit_estimator(estimator, X: pd.DataFrame, Y: pd.DataFrame, target: str, weights) -> None:
    """Fit on one target. An estimator with `uses_all_targets = True` (e.g. a
    two-stage model) receives both label columns instead of one."""
    y = Y if getattr(estimator, "uses_all_targets", False) else Y[target].to_numpy()
    if weights is None:
        estimator.fit(X, y)
    elif isinstance(estimator, Pipeline):
        estimator.fit(X, y, **{f"{estimator.steps[-1][0]}__sample_weight": weights})
    else:
        estimator.fit(X, y, sample_weight=weights)


def positive_proba(estimator, X: pd.DataFrame) -> np.ndarray:
    """Probability of class 1. Estimators must implement predict_proba."""
    classes = list(estimator.classes_)
    if 1 not in classes:
        return np.zeros(len(X))
    return estimator.predict_proba(X)[:, classes.index(1)]


def out_of_fold_proba(model, X, Y, target, weight_scheme, splits) -> np.ndarray:
    """Probability for every row of X from a clone fitted without that row."""
    proba = np.full(len(Y), np.nan)
    for train, val in splits:
        estimator = clone(model)
        Y_train = Y.iloc[train]
        fit_estimator(estimator, X.iloc[train], Y_train, target, sample_weights(Y_train, target, weight_scheme))
        proba[val] = positive_proba(estimator, X.iloc[val])
    assert not np.isnan(proba).any()
    return proba


def choose_threshold(spec: Spec, target: str, X, Y, splits) -> float:
    """The cut-off a Spec uses for one target, given its training data.
    For "tuned", it maximises weighted F1 on out-of-fold probabilities
    computed from `splits` of that training data only."""
    rule = spec.threshold_rule(target)
    if rule != "tuned":
        return float(rule)
    proba = out_of_fold_proba(spec.models[target], X, Y, target, spec.weights, splits)
    return best_threshold(Y[target], proba, metric_weights(Y[ADHD], Y[SEX]))


# ---------------------------------------------------------------------------
# Cross-validated evaluation (one Table 1 row)
# ---------------------------------------------------------------------------
def evaluate(spec: Spec, X: pd.DataFrame, Y: pd.DataFrame, folds: np.ndarray,
             n_inner: int = 5, seed: int = 0, verbose: bool = True) -> Result:
    start = time.perf_counter()
    oof = {t: np.full(len(Y), np.nan) for t in TARGETS}
    rows = []
    for k, (train, val) in zip(np.unique(folds), fold_splits(folds)):
        X_train, Y_train, X_val, Y_val = X.iloc[train], Y.iloc[train], X.iloc[val], Y.iloc[val]
        splits = inner_splits(Y_train, n_inner, seed) if spec.tunes_threshold() else None
        pred, thr = {}, {}
        for target in TARGETS:
            thr[target] = choose_threshold(spec, target, X_train, Y_train, splits)
            estimator = clone(spec.models[target])
            fit_estimator(estimator, X_train, Y_train, target, sample_weights(Y_train, target, spec.weights))
            proba = positive_proba(estimator, X_val)
            oof[target][val] = proba
            pred[target] = (proba >= thr[target]).astype(int)
        rows.append(_fold_row(k, Y_val, pred, thr))
    result = Result(spec, pd.DataFrame(rows), pd.DataFrame(oof, index=X.index), time.perf_counter() - start)
    if verbose:
        _report(result)
    return result


def combine_targets(name: str, sources: dict, Y: pd.DataFrame, folds: np.ndarray, verbose: bool = True) -> Result:
    """A per-target row put together from rows already evaluated on these folds:
    target t takes its model, thresholds and probabilities from sources[t].

    evaluate() fits and thresholds each target on its own, so this gives exactly
    what fitting the combination would, without fitting anything again."""
    weights = {sources[t].spec.weights for t in TARGETS}
    assert len(weights) == 1, "the rows being combined use different sample weights"
    spec = Spec(name, {t: sources[t].spec.models[t] for t in TARGETS},
                {t: sources[t].spec.threshold_rule(t) for t in TARGETS}, weights.pop())
    oof = pd.DataFrame({t: sources[t].oof_proba[t] for t in TARGETS})
    assert oof.index.equals(Y.index)
    column = {ADHD: "threshold_adhd", SEX: "threshold_sex"}
    used = {t: sources[t].fold_scores.set_index("fold")[column[t]] for t in TARGETS}
    rows = []
    for k, (_, val) in zip(np.unique(folds), fold_splits(folds)):
        thr = {t: float(used[t][k]) for t in TARGETS}
        pred = {t: (oof[t].to_numpy()[val] >= thr[t]).astype(int) for t in TARGETS}
        rows.append(_fold_row(k, Y.iloc[val], pred, thr))
    result = Result(spec, pd.DataFrame(rows), oof, seconds=0.0)
    if verbose:
        _report(result)
    return result


def _fold_row(k, Y_val, pred, thr) -> dict:
    return {
        "fold": int(k), "n": len(Y_val),
        **score_row(Y_val[ADHD], Y_val[SEX], pred[ADHD], pred[SEX]),
        "threshold_adhd": thr[ADHD], "threshold_sex": thr[SEX],
        "positive_rate_adhd": float(pred[ADHD].mean()), "positive_rate_sex": float(pred[SEX].mean()),
    }


def _report(result: Result) -> None:
    print(f"{result.spec.name:<48s} project score {result.mean('project_score'):.3f} ± "
          f"{result.sd('project_score'):.3f}   ({result.seconds:.0f} s)")


# ---------------------------------------------------------------------------
# The metric-aware decision rule, compared with thresholding as usual
# ---------------------------------------------------------------------------
def separate_models_proba(models_by_target: dict):
    """Probabilities from one model per target; P(ADHD and female) is taken as
    the product, i.e. the two are assumed independent given the child."""
    def proba(X_train, Y_train, X_val):
        p = {}
        for target in TARGETS:
            estimator = clone(models_by_target[target])
            fit_estimator(estimator, X_train, Y_train, target, None)
            p[target] = positive_proba(estimator, X_val)
        return p[ADHD], p[SEX], p[ADHD] * p[SEX]
    return proba


def joint_model_proba(model):
    """Probabilities from one 4-class model over (ADHD, sex), which estimates
    P(ADHD and female) directly instead of assuming independence."""
    def proba(X_train, Y_train, X_val):
        estimator = clone(model).fit(X_train, stratum(Y_train).to_numpy())  # 0..3, see data.STRATUM_NAMES
        column = dict(zip(estimator.classes_, estimator.predict_proba(X_val).T))
        return column[2] + column[3], column[1] + column[3], column[3]
    return proba


def evaluate_decision_rules(proba, X, Y, folds, names: tuple[str, str], n_inner: int = 5, seed: int = 0,
                            verbose: bool = True) -> tuple[Result, Result]:
    """Score the same fitted probabilities two ways on the fixed folds:
    names[0] thresholds P(ADHD) and P(female) as usual; names[1] thresholds the
    metric-aware scores (metrics.metric_scores). Each tunes its own cut-offs by
    inner CV inside the training folds."""
    start = time.perf_counter()
    rows = {name: [] for name in names}
    oof = {name: {t: np.full(len(Y), np.nan) for t in TARGETS} for name in names}
    for k, (train, val) in zip(np.unique(folds), fold_splits(folds)):
        X_train, Y_train, Y_val = X.iloc[train], Y.iloc[train], Y.iloc[val]
        inner = np.full((3, len(train)), np.nan)  # p_adhd, p_female, p_both for training children
        for i_train, i_val in inner_splits(Y_train, n_inner, seed):
            inner[:, i_val] = proba(X_train.iloc[i_train], Y_train.iloc[i_train], X_train.iloc[i_val])
        outer = np.array(proba(X_train, Y_train, X.iloc[val]))
        weights = metric_weights(Y_train[ADHD], Y_train[SEX])
        for name, use_rule in zip(names, (False, True)):
            def decision(p):
                return metric_scores(*p) if use_rule else {ADHD: p[0], SEX: p[1]}
            s_train, s_val = decision(inner), decision(outer)
            thr = {t: best_threshold(Y_train[t], s_train[t], weights) for t in TARGETS}
            pred = {t: (s_val[t] >= thr[t]).astype(int) for t in TARGETS}
            for t in TARGETS:
                oof[name][t][val] = s_val[t]
            rows[name].append(_fold_row(k, Y_val, pred, thr))
    seconds = time.perf_counter() - start
    results = tuple(
        Result(Spec(name, models={}, threshold="tuned"), pd.DataFrame(rows[name]),
               pd.DataFrame(oof[name], index=X.index), seconds)
        for name in names
    )
    if verbose:
        for result in results:
            _report(result)
    return results


# ---------------------------------------------------------------------------
# The final model (Section 8)
# ---------------------------------------------------------------------------
@dataclass
class FinalModel:
    spec: Spec
    estimators: dict
    thresholds: dict

    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({t: positive_proba(self.estimators[t], X) for t in TARGETS}, index=X.index)

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        proba = self.predict_proba(X)
        return pd.DataFrame({t: (proba[t] >= self.thresholds[t]).astype(int) for t in TARGETS}, index=X.index)


def fit_final(spec: Spec, X: pd.DataFrame, Y: pd.DataFrame, folds: np.ndarray) -> FinalModel:
    """Fit a Spec on all development children. A "tuned" threshold is chosen
    from out-of-fold probabilities on the same fixed folds."""
    splits = fold_splits(folds)
    estimators, thresholds = {}, {}
    for target in TARGETS:
        thresholds[target] = choose_threshold(spec, target, X, Y, splits)
        estimator = clone(spec.models[target])
        fit_estimator(estimator, X, Y, target, sample_weights(Y, target, spec.weights))
        estimators[target] = estimator
    return FinalModel(spec, estimators, thresholds)


def chosen_penalties(estimator, path: str = "") -> dict[str, tuple[float, bool]]:
    """The penalty C picked by every fitted LogisticRegressionCV inside an
    estimator (through pipelines, feature unions and voting ensembles), with
    whether it is the first or last value of its grid. A pick at the edge
    means the grid should be wider."""
    if hasattr(estimator, "Cs_") and hasattr(estimator, "C_"):
        c = float(np.ravel(estimator.C_)[0])
        return {path or "model": (c, bool(np.isclose(c, estimator.Cs_[0]) or np.isclose(c, estimator.Cs_[-1])))}
    parts = []
    if hasattr(estimator, "steps"):                                       # Pipeline
        parts = estimator.steps
    elif hasattr(estimator, "transformer_list"):                          # FeatureUnion
        parts = estimator.transformer_list
    elif hasattr(estimator, "named_estimators_"):                         # fitted VotingClassifier
        parts = list(estimator.named_estimators_.items())
    found = {}
    for name, part in parts:
        found.update(chosen_penalties(part, f"{path}/{name}" if path else name))
    return found


# ---------------------------------------------------------------------------
# Table 2: the held-out children (scored once, in Section 8)
# ---------------------------------------------------------------------------
TABLE2_COLUMNS = {
    "adhd_f1": "ADHD F1 (weighted)",
    "sex_f1": "Sex F1 (weighted)",
    "project_score": "Project score",
    "adhd_accuracy": "ADHD accuracy",
    "sex_accuracy": "Sex accuracy",
    "adhd_recall_girls": "ADHD found, girls",
    "adhd_recall_boys": "ADHD found, boys",
    "positive_rate_adhd": "Predicted ADHD",
    "positive_rate_sex": "Predicted female",
}


def score_once(model: FinalModel, frame: pd.DataFrame) -> tuple[dict, dict]:
    """Every Table 2 number for a fitted final model on a labelled set of
    children, plus both confusion matrices (rows actual, columns predicted).
    In run_all.ipynb it is only ever given the held-out children, once."""
    X = frame.drop(columns=[ID, *TARGETS])
    Y = frame[list(TARGETS)].astype(int)
    pred = model.predict(X)
    row = score_row(Y[ADHD], Y[SEX], pred[ADHD], pred[SEX])
    row.update(
        positive_rate_adhd=float(pred[ADHD].mean()),
        positive_rate_sex=float(pred[SEX].mean()),
        n_children=len(frame),
        girls_with_adhd=int(((Y[ADHD] == 1) & (Y[SEX] == 1)).sum()),
        boys_with_adhd=int(((Y[ADHD] == 1) & (Y[SEX] == 0)).sum()),
    )
    confusion = {t: confusion_matrix(Y[t], pred[t], labels=[0, 1]) for t in TARGETS}
    return row, confusion


def table2(model_name: str, row: dict) -> pd.DataFrame:
    return pd.DataFrame([{"Model": model_name, **{label: f"{row[key]:.3f}" for key, label in TABLE2_COLUMNS.items()}}])


# ---------------------------------------------------------------------------
# Table 1
# ---------------------------------------------------------------------------
def table1(results) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(formatted Table 1 in the brief's layout, the same numbers unrounded)."""
    text_rows, numeric_rows = [], []
    for r in results:
        numeric = {"model": r.spec.name}
        for m in METRICS:
            numeric[f"{m}_mean"], numeric[f"{m}_sd"] = r.mean(m), r.sd(m)
        numeric_rows.append(numeric)
        text = {"Model": r.spec.name}
        for m in ("adhd_f1", "sex_f1", "project_score"):
            text[TABLE1_COLUMNS[m]] = f"{r.mean(m):.3f} ± {r.sd(m):.3f}"
        for m in ("adhd_accuracy", "sex_accuracy"):
            text[TABLE1_COLUMNS[m]] = f"{r.mean(m):.3f}"
        text_rows.append(text)
    return pd.DataFrame(text_rows), pd.DataFrame(numeric_rows)


def compare(baseline: Result, candidate: Result) -> dict:
    """Candidate against baseline on the same folds: mean difference in project
    score and how many folds the candidate wins. Used for the keep-or-drop
    rule: keep only if the mean is higher AND it wins at least 4 of 5 folds."""
    diff = (candidate.fold_scores.set_index("fold")["project_score"]
            - baseline.fold_scores.set_index("fold")["project_score"])
    return {
        "candidate": candidate.spec.name,
        "against": baseline.spec.name,
        "mean_difference": float(diff.mean()),
        "folds_won": int((diff > 0).sum()),
        "keep": bool(diff.mean() > 0 and (diff > 0).sum() >= 4),
    }


def fold_scores_long(results) -> pd.DataFrame:
    """Every fold of every row, for per-fold figures and checks."""
    return pd.concat([r.fold_scores.assign(model=r.spec.name) for r in results], ignore_index=True)
