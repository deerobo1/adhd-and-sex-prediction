"""
Feature blocks. Each block is a scikit-learn transformer placed inside the
model pipeline, so everything it learns (medians, scaling, encodings, PCA,
clustering, ...) is fitted on the training folds of each split only.

Block M (metadata) is the baseline version. Planned: questionnaire profile
features in M (Fri 27 Nov); blocks C, G and T for the connectome.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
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
