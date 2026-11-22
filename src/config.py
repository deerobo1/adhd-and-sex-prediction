"""
Project-wide settings used by run_all.ipynb and everything in src/.

Every random choice in the project (holdout split, CV folds, models,
resampling) takes its seed from SEED below, so the seed is set in exactly
one place. The README states the same value.

Import this module FIRST in the notebook: it fixes the number of CPU
threads, and that only works if it happens before numpy/scipy are loaded.
"""
from __future__ import annotations

import os
import random
from pathlib import Path

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 2025

# A fixed thread count keeps floating-point summation order (and therefore
# results) the same from run to run. Must be set before numpy is imported.
N_THREADS = 4
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, str(N_THREADS))

# ---------------------------------------------------------------------------
# Validation design
# ---------------------------------------------------------------------------
HOLDOUT_FRACTION = 0.20   # brief: a random 20% of training children, stratified by both labels
N_FOLDS = 5               # same folds for every row of Table 1
N_INNER_FOLDS = 5         # CV inside each training fold, for thresholds a row tunes

# The held-out children stay locked until the final configuration is frozen
# (planned for Tue 1 Dec). Only then is this switched to True, and the
# notebook scores the holdout exactly once with the frozen model.
SCORE_HOLDOUT = False

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"

LOCAL_DATA_DIR = PROJECT_ROOT / "data"          # default local location of the Kaggle files
DATA_PATH_FILE = PROJECT_ROOT / "data_path.txt"  # optional, git-ignored: one line with another folder
KAGGLE_INPUT_DIR = Path("/kaggle/input")         # where Kaggle mounts attached competition data


def find_data_dir() -> Path:
    """Return the folder that holds the competition files.

    Checked in this order, first existing folder wins:
      1. the WIDS_DATA_DIR environment variable
      2. the path written in data_path.txt (kept out of git, for local setups)
      3. ./data inside the project
      4. /kaggle/input (on Kaggle; the loader searches inside it)
    """
    candidates: list[tuple[str, Path]] = []
    env_value = os.environ.get("WIDS_DATA_DIR", "").strip()
    if env_value:
        candidates.append(("WIDS_DATA_DIR", Path(env_value)))
    if DATA_PATH_FILE.is_file():
        text = DATA_PATH_FILE.read_text(encoding="utf-8").strip()
        if text:
            candidates.append(("data_path.txt", Path(text)))
    candidates.append(("./data", LOCAL_DATA_DIR))
    candidates.append(("Kaggle input", KAGGLE_INPUT_DIR))

    for _source, path in candidates:
        if path.is_dir():
            return path
    tried = "\n".join(f"  - {source}: {path}" for source, path in candidates)
    raise FileNotFoundError(
        "Could not find the competition data. Put the Kaggle files in ./data, "
        "write their folder in data_path.txt, or attach the competition on Kaggle.\n"
        f"Tried:\n{tried}"
    )


def set_global_seeds(seed: int = SEED) -> None:
    """Seed Python's and numpy's global generators. Models still get
    random_state=SEED explicitly; this only covers code that doesn't."""
    import numpy as np  # imported here so the thread settings above apply first

    random.seed(seed)
    np.random.seed(seed)


def ensure_output_dirs() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
