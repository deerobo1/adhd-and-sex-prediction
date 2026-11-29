"""
Feature blocks. Each block is a scikit-learn transformer placed inside the
model pipeline, so everything it learns is fitted on the training folds only.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import squareform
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


class _ConnectomeBase(BaseEstimator, TransformerMixin):
    def __init__(self, n_regions: int):
        self.n_regions = n_regions

    def _fit_edges(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Connectome transformers require a DataFrame with named edge columns")
        if self.n_regions < 2:
            raise ValueError("n_regions must be at least 2")
        self.edge_columns_ = data.connectome_columns(X)
        expected_count = self.n_regions * (self.n_regions - 1) // 2
        if len(self.edge_columns_) != expected_count:
            raise ValueError(
                f"Expected {expected_count} connectome edges, found {len(self.edge_columns_)}"
            )
        self._validate_edge_pairs()
        self.n_features_in_ = X.shape[1]
        self.node_edge_indices_ = [
            np.flatnonzero((self.row_indices_ == node) | (self.column_indices_ == node))
            for node in range(self.n_regions)
        ]
        return X

    def _validate_edge_pairs(self):
        pairs = set()
        pattern = re.compile(r"^(\d+)throw_(\d+)thcolumn$")
        indices = []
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
            indices.append((row, column_index))

        expected = {
            (row, column_index)
            for row in range(self.n_regions)
            for column_index in range(row + 1, self.n_regions)
        }
        if pairs != expected:
            raise ValueError("Connectome edge names do not describe every upper-triangle pair exactly once")
        self.row_indices_ = np.asarray([pair[0] for pair in indices])
        self.column_indices_ = np.asarray([pair[1] for pair in indices])

    def _edge_values(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Connectome transformers require a DataFrame with named edge columns")
        values = X[self.edge_columns_].to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError("Connectome contains missing or infinite values")
        return values

    def rebuild_matrices(self, X):
        """Return one symmetric correlation matrix per input child."""
        values = self._edge_values(X)
        return self._rebuild_matrices(values)

    def _rebuild_matrices(self, values):
        matrices = np.repeat(
            np.eye(self.n_regions, dtype=np.float64)[None, :, :],
            repeats=len(values),
            axis=0,
        )
        matrices[:, self.row_indices_, self.column_indices_] = values
        matrices[:, self.column_indices_, self.row_indices_] = values
        return matrices


class ConnectomeSummarizer(_ConnectomeBase):
    """Create node, module, and whole-connectome features for each child.

    Modules are learned without labels from the training rows passed to fit,
    using average absolute connectivity and average-linkage clustering.
    """

    def __init__(self, n_regions: int = 200, n_modules: int = 10):
        super().__init__(n_regions=n_regions)
        self.n_modules = n_modules

    def fit(self, X, y=None):
        self._fit_edges(X)
        if not 2 <= self.n_modules <= self.n_regions:
            raise ValueError("n_modules must be between 2 and n_regions")
        values = self._edge_values(X)
        if len(values) == 0:
            raise ValueError("Cannot learn connectome modules from an empty training set")

        mean_absolute = np.zeros((self.n_regions, self.n_regions), dtype=np.float64)
        mean_absolute[self.row_indices_, self.column_indices_] = np.abs(values).mean(axis=0)
        mean_absolute[self.column_indices_, self.row_indices_] = mean_absolute[
            self.row_indices_, self.column_indices_
        ]
        distance = 1.0 - mean_absolute
        np.fill_diagonal(distance, 0.0)
        tree = linkage(squareform(distance, checks=False), method="average")
        learned = cut_tree(tree, n_clusters=[self.n_modules]).ravel()
        cluster_order = sorted(np.unique(learned), key=lambda label: np.flatnonzero(learned == label)[0])
        remap = {label: index for index, label in enumerate(cluster_order)}
        self.module_labels_ = np.asarray([remap[label] for label in learned], dtype=int)
        self.module_pairs_ = [
            (left, right)
            for left in range(self.n_modules)
            for right in range(left, self.n_modules)
        ]
        self.module_edge_indices_ = []
        for left, right in self.module_pairs_:
            in_pair = (
                (self.module_labels_[self.row_indices_] == left)
                & (self.module_labels_[self.column_indices_] == right)
            )
            if left != right:
                in_pair |= (
                    (self.module_labels_[self.row_indices_] == right)
                    & (self.module_labels_[self.column_indices_] == left)
                )
            self.module_edge_indices_.append(np.flatnonzero(in_pair))
        return self

    def transform(self, X):
        values = self._edge_values(X)
        node_strength = np.column_stack([
            np.abs(values[:, edge_indices]).sum(axis=1)
            for edge_indices in self.node_edge_indices_
        ])
        module_means = np.column_stack([
            values[:, edge_indices].mean(axis=1)
            if len(edge_indices)
            else np.zeros(len(values), dtype=np.float64)
            for edge_indices in self.module_edge_indices_
        ])
        whole_connectome = np.column_stack([values.mean(axis=1), values.std(axis=1)])
        return np.hstack([node_strength, module_means, whole_connectome])

    def get_feature_names_out(self, input_features=None):
        node_names = [f"node_strength_{node}" for node in range(self.n_regions)]
        module_names = [f"module_mean_{left}_{right}" for left, right in self.module_pairs_]
        return np.asarray(node_names + module_names + ["connectome_mean", "connectome_sd"], dtype=object)


class TangentSpaceConnectome(_ConnectomeBase):
    """Map each connectome to tangent coordinates around the training mean.

    The arithmetic training-fold mean is the reference SPD matrix. Eigenvalue
    clipping keeps the matrix logarithm defined for near-singular inputs.
    """

    def __init__(
        self,
        n_regions: int = 200,
        eigenvalue_floor: float = 1e-6,
        batch_size: int = 32,
    ):
        super().__init__(n_regions=n_regions)
        self.eigenvalue_floor = eigenvalue_floor
        self.batch_size = batch_size

    def fit(self, X, y=None):
        self._fit_edges(X)
        if self.eigenvalue_floor <= 0:
            raise ValueError("eigenvalue_floor must be positive")
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        values = self._edge_values(X)
        if len(values) == 0:
            raise ValueError("Cannot fit tangent space on an empty training set")
        mean_edges = values.mean(axis=0)
        reference = np.eye(self.n_regions, dtype=np.float64)
        reference[self.row_indices_, self.column_indices_] = mean_edges
        reference[self.column_indices_, self.row_indices_] = mean_edges
        reference = (reference + reference.T) / 2
        eigenvalues, eigenvectors = np.linalg.eigh(reference)
        eigenvalues = np.maximum(eigenvalues, self.eigenvalue_floor)
        self.reference_inverse_sqrt_ = (
            eigenvectors * (1.0 / np.sqrt(eigenvalues))
        ) @ eigenvectors.T
        self.triangle_indices_ = np.triu_indices(self.n_regions)
        self.off_diagonal_ = self.triangle_indices_[0] != self.triangle_indices_[1]
        return self

    def transform(self, X):
        values = self._edge_values(X)
        whitening = self.reference_inverse_sqrt_
        features = np.empty(
            (len(values), len(self.triangle_indices_[0])),
            dtype=np.float64,
        )
        for start in range(0, len(values), self.batch_size):
            stop = min(start + self.batch_size, len(values))
            matrices = self._rebuild_matrices(values[start:stop])
            whitened = whitening @ matrices @ whitening
            whitened = (whitened + whitened.transpose(0, 2, 1)) / 2
            eigenvalues, eigenvectors = np.linalg.eigh(whitened)
            log_eigenvalues = np.log(np.maximum(eigenvalues, self.eigenvalue_floor))
            tangent = (
                eigenvectors * log_eigenvalues[:, None, :]
            ) @ eigenvectors.transpose(0, 2, 1)
            batch_features = tangent[:, self.triangle_indices_[0], self.triangle_indices_[1]]
            batch_features[:, self.off_diagonal_] *= np.sqrt(2.0)
            features[start:stop] = batch_features
        return features

    def get_feature_names_out(self, input_features=None):
        row, column = np.triu_indices(self.n_regions)
        return np.asarray([f"tangent_{i}_{j}" for i, j in zip(row, column)], dtype=object)


def combined_block(connectome_transformer) -> FeatureUnion:
    """Combine metadata with a training-fold-fitted connectome transformer."""
    return FeatureUnion([
        ("metadata", metadata_block()),
        ("connectome", connectome_transformer),
    ])


def metadata_block(keep_site: bool = False) -> ColumnTransformer:
    """Block M: questionnaire, age and parent scores, plus child ethnicity and race.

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
    return ColumnTransformer(
        [("numeric", numeric, NUMERIC), ("nominal", nominal, nominal_columns)],
        remainder="drop",
    )
