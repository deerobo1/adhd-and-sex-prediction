"""
Feature blocks. Each block is a scikit-learn transformer placed inside the
model pipeline, so everything it learns (medians, scaling, encodings, PCA,
clustering, ...) is fitted on the training folds of each split only.

M  metadata, optionally with questionnaire profile features
C  raw connectome (Fisher-z, standardise, PCA)
G  engineered connectome (ConnectomeSummarizer, being written)
T  tangent-space connectome (TangentSpace)
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import data

# The Barratt Simplified Measure of Social Status scores parent education
# (3-21) and occupation (0-45) so they can be added up into a social-status
# score, so they are used as numbers rather than as unordered categories.
BARRATT = ["Barratt_Barratt_P1_Edu", "Barratt_Barratt_P1_Occ",
           "Barratt_Barratt_P2_Edu", "Barratt_Barratt_P2_Occ"]
NUMERIC = data.META_QUANTITATIVE + BARRATT
NOMINAL = ["PreInt_Demos_Fam_Child_Ethnicity", "PreInt_Demos_Fam_Child_Race"]

# Left out by default: enrolment year (an administrative field; the Kaggle
# test children enrolled in later years than any training child) and the
# testing site and scan location, which reflect recruitment rather than the
# child. Table 1 has one row that keeps site and scan location.
SITE = ["Basic_Demos_Study_Site", "MRI_Track_Scan_Location"]


class ConnectomeSummarizer(BaseEstimator, TransformerMixin):
    """Rebuild one symmetric 200 x 200 correlation matrix per child."""

    def __init__(self, n_regions: int = 200):
        self.n_regions = n_regions

    def fit(self, X, y=None):
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        self.edge_columns_ = data.connectome_columns(frame)
        if len(self.edge_columns_) != data.N_EDGES:
            raise ValueError(
                f"Expected {data.N_EDGES} connectome edges, found {len(self.edge_columns_)}"
            )
        self._validate_edge_pairs()
        self.n_features_in_ = frame.shape[1]
        return self

    def _validate_edge_pairs(self):
        pairs = set()
        pattern = re.compile(r"^(\d+)throw_(\d+)thcolumn$")
        for column in self.edge_columns_:
            match = pattern.match(column)
            if match is None:
                raise ValueError(f"Invalid connectome edge name: {column}")
            row, column_index = map(int, match.groups())
            if row >= self.n_regions or column_index >= self.n_regions:
                raise ValueError(f"Region index outside 0-{self.n_regions - 1}: {column}")
            if row >= column_index:
                raise ValueError(f"Edge is not upper-triangle with row < column: {column}")
            pairs.add((row, column_index))

        expected = {
            (row, column_index)
            for row in range(self.n_regions)
            for column_index in range(row + 1, self.n_regions)
        }
        if pairs != expected:
            raise ValueError("Connectome edge names do not describe every upper-triangle pair exactly once")

    def transform(self, X):
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        values = frame[self.edge_columns_].to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError("Connectome contains missing or infinite values")

        matrices = np.repeat(
            np.eye(self.n_regions, dtype=np.float64)[None, :, :],
            repeats=len(frame),
            axis=0,
        )
        for edge_index, column in enumerate(self.edge_columns_):
            row, column_index = map(
                int,
                re.match(r"^(\d+)throw_(\d+)thcolumn$", column).groups(),
            )
            edge_values = values[:, edge_index]
            matrices[:, row, column_index] = edge_values
            matrices[:, column_index, row] = edge_values
        return matrices


# ---------------------------------------------------------------------------
# Questionnaire profile features (idea from the 1st-place Kaggle solution)
# ---------------------------------------------------------------------------
# The four SDQ difficulty scales add up to SDQ_SDQ_Difficulties_Total.
SDQ_DIFFICULTY = ["SDQ_SDQ_Conduct_Problems", "SDQ_SDQ_Emotional_Problems",
                  "SDQ_SDQ_Hyperactivity", "SDQ_SDQ_Peer_Problems"]
APQ = [c for c in data.META_QUANTITATIVE if c.startswith("APQ_")]
PROFILE = ([f"share_{c}" for c in SDQ_DIFFICULTY] + ["APQ_total"] + [f"share_{c}" for c in APQ]
           + ["parent_edu_gap", "parent_occ_gap"])


class ProfileFeatures(BaseEstimator, TransformerMixin):
    """Add columns describing the *shape* of a child's questionnaire profile.

    Stateless: each child's new values come only from that child's own scores,
    so nothing is learned from other children. Returns only the metadata
    columns (plus the new ones), not the connectome.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        out = X[NUMERIC + NOMINAL + SITE].copy()
        sdq_total = out["SDQ_SDQ_Difficulties_Total"].where(lambda s: s > 0)
        for c in SDQ_DIFFICULTY:
            out[f"share_{c}"] = out[c] / sdq_total
        out["APQ_total"] = out[APQ].sum(axis=1, min_count=len(APQ))
        for c in APQ:
            out[f"share_{c}"] = out[c] / out["APQ_total"].where(lambda s: s > 0)
        out["parent_edu_gap"] = out["Barratt_Barratt_P1_Edu"] - out["Barratt_Barratt_P2_Edu"]
        out["parent_occ_gap"] = out["Barratt_Barratt_P1_Occ"] - out["Barratt_Barratt_P2_Occ"]
        return out


# ---------------------------------------------------------------------------
# Block C: raw connectome
# ---------------------------------------------------------------------------
class FisherZ(BaseEstimator, TransformerMixin):
    """The 19,900 edges with the Fisher z-transform, arctanh(r). Stateless."""

    def fit(self, X, y=None):
        self.edge_columns_ = data.connectome_columns(X)
        return self

    def transform(self, X):
        values = X[self.edge_columns_].to_numpy(dtype=np.float32)
        return np.arctanh(np.clip(values, -0.9999, 0.9999))


class GramPCA(BaseEstimator, TransformerMixin):
    """Standardise each column, then PCA, computed from the children x
    children Gram matrix. Gives the same components as a full SVD (up to
    sign) but about six times faster when there are far fewer children than
    edges. n_components=None keeps every component with non-zero variance.
    Mean, scale and components are learned in fit() only."""

    def __init__(self, n_components: int | None = None):
        self.n_components = n_components

    def fit(self, Z, y=None):
        self.fit_transform(Z)
        return self

    def fit_transform(self, Z, y=None):
        A = np.asarray(Z, dtype=np.float64)
        self.mean_ = A.mean(axis=0)
        self.scale_ = A.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        A = (A - self.mean_) / self.scale_
        variances, U = np.linalg.eigh(A @ A.T)
        variances, U = variances[::-1], U[:, ::-1]  # largest first
        k = int((variances > variances[0] * 1e-10).sum())
        if self.n_components is not None:
            k = min(k, self.n_components)
        variances, U = variances[:k], U[:, :k]
        self.components_ = (A.T @ (U / np.sqrt(variances))).T  # k x edges
        return U * np.sqrt(variances)

    def transform(self, Z):
        A = (np.asarray(Z, dtype=np.float64) - self.mean_) / self.scale_
        return A @ self.components_.T


def connectome_block(n_components: int | None = None) -> Pipeline:
    """Block C: Fisher-z, then standardise and PCA (fitted on the training
    folds). With every component kept (None), an L2-penalised logistic
    regression on them is the same model as ridge on all 19,900 standardised
    edges."""
    return Pipeline([
        ("fisher", FisherZ()),
        ("pca", GramPCA(n_components)),
    ])


# ---------------------------------------------------------------------------
# Block T: tangent-space connectome
# ---------------------------------------------------------------------------
def _apply_to_eigenvalues(matrices: np.ndarray, fn) -> np.ndarray:
    """fn applied to the eigenvalues of a symmetric matrix, or of a stack of them."""
    values, vectors = np.linalg.eigh(matrices)
    return (vectors * fn(values)[..., None, :]) @ np.swapaxes(vectors, -1, -2)


class TangentSpace(BaseEstimator, TransformerMixin):
    """Each child's connectivity matrix measured from the training children's
    average matrix (tangent-space parametrisation; Varoquaux et al., 2010).

    The 19,900 correlations are rebuilt into a 200 x 200 matrix R and shrunk
    towards the identity, (1 - shrink) R + shrink I, so that every eigenvalue
    is safely above zero.

    fit        averages the training matrices, giving M, and keeps M^(-1/2).
    transform  returns log(M^(-1/2) R M^(-1/2)) for each child, a matrix
               logarithm that is all zeros for a child equal to the average:
               its upper triangle and diagonal, 20,100 numbers.

    M is learned in fit(), so from the training folds only. shrink is fixed
    beforehand, not tuned. Children are processed in batches to save memory.
    """

    def __init__(self, shrink: float = 0.1, batch: int = 100):
        self.shrink = shrink
        self.batch = batch

    def _matrices(self, edges: np.ndarray) -> np.ndarray:
        """n x 19,900 correlations -> n shrunk 200 x 200 matrices."""
        rows, columns = self.pairs_
        diagonal = np.arange(data.N_REGIONS)
        out = np.zeros((len(edges), data.N_REGIONS, data.N_REGIONS))
        out[:, rows, columns] = out[:, columns, rows] = (1 - self.shrink) * np.asarray(edges, dtype=np.float64)
        out[:, diagonal, diagonal] = 1.0
        return out

    def fit(self, X, y=None):
        self.edge_columns_ = data.connectome_columns(X)
        self.pairs_ = np.array([data.CONNECTOME_PATTERN.match(c).groups() for c in self.edge_columns_], dtype=int).T
        # Shrinking is linear, so the average shrunk matrix is the shrunk matrix of the average correlations.
        mean_edges = X[self.edge_columns_].to_numpy(dtype=np.float32).mean(axis=0, dtype=np.float64)
        self.whiten_ = _apply_to_eigenvalues(self._matrices(mean_edges[None, :])[0], lambda v: 1 / np.sqrt(v))
        return self

    def transform(self, X):
        edges = X[self.edge_columns_].to_numpy(dtype=np.float32)
        upper = np.triu_indices(data.N_REGIONS)
        out = np.empty((len(edges), len(upper[0])), dtype=np.float32)
        for start in range(0, len(edges), self.batch):
            matrices = self._matrices(edges[start:start + self.batch])
            logs = _apply_to_eigenvalues(self.whiten_ @ matrices @ self.whiten_,
                                         lambda v: np.log(np.maximum(v, 1e-6)))  # guard against round-off
            out[start:start + len(matrices)] = logs[:, upper[0], upper[1]]
        return out


def tangent_block() -> Pipeline:
    """Block T: tangent-space features, then standardisation and PCA with every
    component kept, as in block C."""
    return Pipeline([("tangent", TangentSpace()), ("pca", GramPCA())])


def metadata_connectome_block(n_components: int = 50, profile: bool = False) -> FeatureUnion:
    """Blocks M and C side by side. The connectome is reduced to its first
    `n_components` principal components, rescaled to unit variance so the
    penalty treats them like the metadata columns."""
    connectome = Pipeline([
        ("reduce", connectome_block(n_components)),
        ("rescale", StandardScaler()),
    ])
    return FeatureUnion([("meta", metadata_block(profile=profile)), ("connectome", connectome)])


def metadata_block(keep_site: bool = False, profile: bool = False):
    """Block M: questionnaire, age and parent scores, plus child ethnicity and race.
    With profile=True the questionnaire profile features are added first.

    numeric  median imputation with a missing-value flag per column, then
             standardisation (flags included)
    nominal  missing values become their own code (-1), then one-hot
             encoding; codes seen fewer than 10 times in the training fold
             are grouped, and codes never seen in training map to that group
    """
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    nominal = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value=-1)),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10, sparse_output=False)),
    ])
    nominal_columns = NOMINAL + (SITE if keep_site else [])
    numeric_columns = NUMERIC + (PROFILE if profile else [])
    columns = ColumnTransformer(
        [("numeric", numeric, numeric_columns), ("nominal", nominal, nominal_columns)],
        remainder="drop",
    )
    return Pipeline([("profile", ProfileFeatures()), ("columns", columns)]) if profile else columns
