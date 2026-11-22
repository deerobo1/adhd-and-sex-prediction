"""
Loading, merging and cleaning the WiDS Datathon 2025 files, and the
holdout split.

Nothing in this module learns from the data. Cleaning only applies fixed
rules taken from the competition's data dictionary and the questionnaires'
published score ranges, so it treats every child the same way.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ID = "participant_id"
TARGETS = ["ADHD_Outcome", "Sex_F"]

# File names exactly as on the Kaggle Data tab. The zip also contains a
# TRAIN_OLD folder with an older TRAINING_SOLUTIONS.xlsx of the same name,
# so training files are always read from the folder that holds the "_new"
# categorical file, never found by name alone.
TRAIN_FILES = {
    "categorical": "TRAIN_CATEGORICAL_METADATA_new.xlsx",
    "quantitative": "TRAIN_QUANTITATIVE_METADATA_new.xlsx",
    "connectome": "TRAIN_FUNCTIONAL_CONNECTOME_MATRICES_new_36P_Pearson.csv",
    "labels": "TRAINING_SOLUTIONS.xlsx",
}
TEST_FILES = {
    "categorical": "TEST_CATEGORICAL.xlsx",
    "quantitative": "TEST_QUANTITATIVE_METADATA.xlsx",
    "connectome": "TEST_FUNCTIONAL_CONNECTOME_MATRICES.csv",
}
OTHER_FILES = {
    "sample_submission": "SAMPLE_SUBMISSION.xlsx",
    "dictionary": "Data Dictionary.xlsx",
}

# ---------------------------------------------------------------------------
# Column groups
# ---------------------------------------------------------------------------
ENROLL_YEAR = "Basic_Demos_Enroll_Year"
AGE = "MRI_Track_Age_at_Scan"

# Allowed codes for each categorical field, from the data dictionary.
CATEGORICAL_CODES: dict[str, set[int]] = {
    "Basic_Demos_Study_Site": {1, 2, 3, 4, 5},
    "PreInt_Demos_Fam_Child_Ethnicity": {0, 1, 2, 3},
    "PreInt_Demos_Fam_Child_Race": set(range(0, 12)),
    "MRI_Track_Scan_Location": {1, 2, 3, 4},
    "Barratt_Barratt_P1_Edu": {3, 6, 9, 12, 15, 18, 21},
    "Barratt_Barratt_P1_Occ": set(range(0, 50, 5)),
    "Barratt_Barratt_P2_Edu": {3, 6, 9, 12, 15, 18, 21},
    "Barratt_Barratt_P2_Occ": set(range(0, 50, 5)),
}
META_CATEGORICAL = list(CATEGORICAL_CODES)

META_QUANTITATIVE = [
    "EHQ_EHQ_Total", "ColorVision_CV_Score",
    "APQ_P_APQ_P_CP", "APQ_P_APQ_P_ID", "APQ_P_APQ_P_INV",
    "APQ_P_APQ_P_OPD", "APQ_P_APQ_P_PM", "APQ_P_APQ_P_PP",
    "SDQ_SDQ_Conduct_Problems", "SDQ_SDQ_Difficulties_Total", "SDQ_SDQ_Emotional_Problems",
    "SDQ_SDQ_Externalizing", "SDQ_SDQ_Generating_Impact", "SDQ_SDQ_Hyperactivity",
    "SDQ_SDQ_Internalizing", "SDQ_SDQ_Peer_Problems", "SDQ_SDQ_Prosocial",
    AGE,
]

# Possible score ranges (inclusive) of each instrument. Values outside them
# cannot be real scores and are set to missing. APQ scales are not checked:
# the dictionary gives no range for them and the scoring variant is unknown.
VALID_RANGES: dict[str, tuple[float, float]] = {
    "EHQ_EHQ_Total": (-100, 100),          # laterality index
    "ColorVision_CV_Score": (0, 14),       # 14 Ishihara plates
    "SDQ_SDQ_Conduct_Problems": (0, 10),   # SDQ subscales: 5 items scored 0-2
    "SDQ_SDQ_Emotional_Problems": (0, 10),
    "SDQ_SDQ_Hyperactivity": (0, 10),
    "SDQ_SDQ_Peer_Problems": (0, 10),
    "SDQ_SDQ_Prosocial": (0, 10),
    "SDQ_SDQ_Externalizing": (0, 20),      # conduct + hyperactivity
    "SDQ_SDQ_Internalizing": (0, 20),      # emotional + peer
    "SDQ_SDQ_Difficulties_Total": (0, 40), # four difficulty subscales
    "SDQ_SDQ_Generating_Impact": (0, 10),
}
# Values at most this far outside a range are rounding artefacts and are
# moved onto the bound instead of being discarded. Example: the test file
# records fully left/right-handed children as EHQ -100.05 / 100.05, where
# the training file uses -100 / 100.
ROUNDING_TOLERANCE = 0.1

CONNECTOME_PATTERN = re.compile(r"^(\d+)throw_(\d+)thcolumn$")
N_REGIONS = 200
N_EDGES = N_REGIONS * (N_REGIONS - 1) // 2  # 19,900 upper-triangle pairs

STRATUM_NAMES = {0: "Male, no ADHD", 1: "Female, no ADHD", 2: "Male, ADHD", 3: "Female, ADHD"}


# ---------------------------------------------------------------------------
# Finding and reading the files
# ---------------------------------------------------------------------------
def _find_one(root: Path, name: str) -> Path:
    matches = sorted(p for p in root.rglob(name) if p.is_file())
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected exactly one '{name}' under {root}, found {len(matches)}: {matches}")
    return matches[0]


def locate_files(data_dir: Path) -> dict[str, Path]:
    """Map each logical file to its path. Train files must sit together in
    the folder of the '_new' categorical file (TRAIN_NEW on Kaggle)."""
    train_dir = _find_one(data_dir, TRAIN_FILES["categorical"]).parent
    test_dir = _find_one(data_dir, TEST_FILES["categorical"]).parent
    paths = {f"train_{k}": train_dir / v for k, v in TRAIN_FILES.items()}
    paths |= {f"test_{k}": test_dir / v for k, v in TEST_FILES.items()}
    paths |= {k: _find_one(data_dir, v) for k, v in OTHER_FILES.items()}
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing competition files: {missing}")
    return paths


def read_connectome(path: Path) -> pd.DataFrame:
    """Read a connectome CSV: one row per child, 19,900 Pearson correlations
    (upper triangle of a 200 x 200 region matrix), stored as float32.

    Uses pandas' C parser with float32 types declared up front: about 15 s
    for the training file, where the pyarrow engine takes about 6 minutes
    on a file this wide."""
    header = pd.read_csv(path, nrows=0).columns
    edge_cols = [c for c in header if c != ID]
    bad = [c for c in edge_cols if not CONNECTOME_PATTERN.match(c)]
    if bad or len(edge_cols) != N_EDGES:
        raise ValueError(f"{path.name}: expected {N_EDGES} edge columns, got {len(edge_cols)} ({len(bad)} unexpected names)")
    df = pd.read_csv(path, engine="c", dtype={c: np.float32 for c in edge_cols})
    values = df[edge_cols].to_numpy()
    if not np.isfinite(values).all():
        raise ValueError(f"{path.name}: connectome contains missing or infinite values")
    if values.min() < -1 or values.max() > 1:
        raise ValueError(f"{path.name}: correlations outside [-1, 1]")
    return df


def _merge_on_id(frames: list[pd.DataFrame], names: list[str]) -> pd.DataFrame:
    """Inner-merge frames on participant_id after checking that every frame
    has unique IDs and that all frames hold exactly the same children."""
    for frame, name in zip(frames, names):
        if frame[ID].isna().any() or frame[ID].duplicated().any():
            raise ValueError(f"{name}: missing or duplicated participant IDs")
    reference = set(frames[0][ID])
    for frame, name in zip(frames[1:], names[1:]):
        if set(frame[ID]) != reference:
            raise ValueError(f"{name}: participant IDs differ from {names[0]}")
    merged = frames[0]
    for frame in frames[1:]:
        merged = merged.merge(frame, on=ID, how="inner", validate="one_to_one")
    assert len(merged) == len(reference)
    return merged


def load_competition_data(paths: dict[str, Path]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (train, test, sample_submission). `train` has one row per
    labelled child with all features and both labels; `test` has the same
    features and no labels. Rows are sorted by participant_id so that row
    order never depends on how a file happens to be ordered."""
    train_parts = [
        pd.read_excel(paths["train_categorical"]),
        pd.read_excel(paths["train_quantitative"]),
        read_connectome(paths["train_connectome"]),
        pd.read_excel(paths["train_labels"]),
    ]
    train = _merge_on_id(train_parts, ["train categorical", "train quantitative", "train connectome", "train labels"])

    test_parts = [
        pd.read_excel(paths["test_categorical"]),
        pd.read_excel(paths["test_quantitative"]),
        read_connectome(paths["test_connectome"]),
    ]
    test = _merge_on_id(test_parts, ["test categorical", "test quantitative", "test connectome"])

    sample_submission = pd.read_excel(paths["sample_submission"])

    # Schema checks: same feature columns in train and test, labels only in train.
    train_features = [c for c in train.columns if c not in TARGETS]
    if list(test.columns) != train_features:
        raise ValueError("Train and test feature columns differ")
    if set(train[ID]) & set(test[ID]):
        raise ValueError("Some children appear in both train and test")
    if set(sample_submission[ID]) != set(test[ID]):
        raise ValueError("Sample submission IDs do not match the test IDs")
    for target in TARGETS:
        if not set(train[target].unique()) <= {0, 1}:
            raise ValueError(f"{target} is not binary 0/1")

    train = train.sort_values(ID, ignore_index=True)
    test = test.sort_values(ID, ignore_index=True)
    return train, test, sample_submission


# ---------------------------------------------------------------------------
# Cleaning (fixed rules, no learning)
# ---------------------------------------------------------------------------
def clean_metadata(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the fixed cleaning rules and return (cleaned frame, report).

    1. All metadata columns become float64 in both train and test (the raw
       files store the same codes as int in one and float in the other).
    2. Categorical codes not listed in the data dictionary become missing.
    3. Questionnaire scores within ROUNDING_TOLERANCE of a range bound are
       moved onto the bound; scores further outside the range become missing.
    4. Age at scan of 0 or less becomes missing (it cannot be a real age).
    """
    df = df.copy()
    rows = []
    for col in META_CATEGORICAL + META_QUANTITATIVE + [ENROLL_YEAR]:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

    for col, codes in CATEGORICAL_CODES.items():
        bad = df[col].notna() & ~df[col].isin(codes)
        rows.append(("code not in data dictionary", col, int(bad.sum())))
        df.loc[bad, col] = np.nan

    for col, (low, high) in VALID_RANGES.items():
        outside = df[col].notna() & ((df[col] < low) | (df[col] > high))
        near = outside & (df[col] >= low - ROUNDING_TOLERANCE) & (df[col] <= high + ROUNDING_TOLERANCE)
        rows.append((f"rounded onto range bound [{low}, {high}]", col, int(near.sum())))
        df.loc[near, col] = df.loc[near, col].clip(low, high)
        far = outside & ~near
        rows.append((f"outside possible range [{low}, {high}]", col, int(far.sum())))
        df.loc[far, col] = np.nan

    bad = df[AGE].notna() & (df[AGE] <= 0)
    rows.append(("age at scan <= 0", AGE, int(bad.sum())))
    df.loc[bad, AGE] = np.nan

    report = pd.DataFrame(rows, columns=["rule", "column", "values_set_to_missing"])
    return df, report


def connectome_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if CONNECTOME_PATTERN.match(c)]


# ---------------------------------------------------------------------------
# Holdout split
# ---------------------------------------------------------------------------
def stratum(labels: pd.DataFrame) -> pd.Series:
    """Joint label used for stratification: 0 = male/no ADHD, 1 = female/no
    ADHD, 2 = male/ADHD, 3 = female/ADHD (the group weighted 2x)."""
    return labels["ADHD_Outcome"].astype(int) * 2 + labels["Sex_F"].astype(int)


def split_holdout(train: pd.DataFrame, seed: int, fraction: float) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Set aside a random `fraction` of children, stratified by both labels.

    IDs are sorted before splitting, so the split depends only on the seed
    and the set of children, never on file row order. Returns sorted
    development IDs, sorted holdout IDs, and a table of group counts.
    """
    labelled = train[[ID] + TARGETS].sort_values(ID, ignore_index=True)
    strata = stratum(labelled)
    dev_ids, hold_ids = train_test_split(
        labelled[ID].to_numpy(), test_size=fraction, stratify=strata, random_state=seed
    )
    dev_ids, hold_ids = np.sort(dev_ids), np.sort(hold_ids)

    group = strata.map(STRATUM_NAMES).set_axis(labelled[ID])
    summary = pd.DataFrame({
        "development": group.loc[dev_ids].value_counts(),
        "holdout": group.loc[hold_ids].value_counts(),
    }).reindex(list(STRATUM_NAMES.values()))
    summary.loc["Total"] = summary.sum()
    summary["holdout share"] = (summary["holdout"] / (summary["development"] + summary["holdout"])).round(3)
    return dev_ids, hold_ids, summary


class LockedHoldout:
    """The held-out children, kept out of reach until the final score.

    Development code can read the IDs (to save them and to assert that no
    held-out child appears in any fold) but not the features or labels.
    `open()` only works when SCORE_HOLDOUT is True, which is set once the
    final configuration is frozen.
    """

    def __init__(self, frame: pd.DataFrame):
        self._frame = frame.reset_index(drop=True)
        self.ids = frozenset(self._frame[ID])

    def __len__(self) -> int:
        return len(self._frame)

    def __repr__(self) -> str:
        return f"<LockedHoldout: {len(self)} children, features and labels locked>"

    def open(self, score_holdout: bool) -> pd.DataFrame:
        if not score_holdout:
            raise PermissionError(
                "The holdout is locked. Set SCORE_HOLDOUT = True in src/config.py "
                "only after the final configuration is frozen."
            )
        return self._frame.copy()
