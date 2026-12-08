"""Export aggregate EDA data for the static website without participant IDs."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, pointbiserialr

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src import config, data

OUTPUT = Path(__file__).resolve().parent / "eda_data.json"
NOTEBOOK = REPO / "run_all.ipynb"


def pct(count: int, total: int) -> float:
    return round(count / total * 100, 2) if total else 0.0


def field_labels(dictionary: pd.DataFrame) -> dict[str, dict[str, str]]:
    result = {}
    for _, row in dictionary.iterrows():
        field = row.get("Field")
        labels = row.get("Labels")
        if pd.isna(field) or pd.isna(labels):
            continue
        mapping = {}
        for line in str(labels).splitlines():
            match = re.match(r"\s*(-?\d+)\s*=\s*(.*?)\s*$", line)
            if match:
                mapping[match.group(1)] = match.group(2)
        if mapping:
            result[str(field)] = mapping
    return result


def histogram(values: pd.Series | np.ndarray, bins: int, label: str, unit: str,
              missing: int = 0) -> dict:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not values.size:
        raise ValueError(f"No observed values for histogram: {label}")
    counts, edges = np.histogram(values, bins=bins)
    return {
        "label": label,
        "unit": unit,
        "observed": int(values.size),
        "missing": int(missing),
        "bins": [
            {
                "start": round(float(edges[i]), 3),
                "end": round(float(edges[i + 1]), 3),
                "count": int(counts[i]),
            }
            for i in range(len(counts))
        ],
    }


def distribution(series: pd.Series, labels: dict[str, str], total: int) -> list[dict]:
    counts = series.value_counts(dropna=False, sort=False)
    rows = []
    for value, count in counts.items():
        if pd.isna(value):
            name = "Missing"
            code = None
        else:
            code = str(int(value)) if float(value).is_integer() else str(value)
            name = labels.get(code, f"Code {code}")
        rows.append({
            "label": name,
            "code": code,
            "count": int(count),
            "percent": pct(int(count), total),
        })
    def sort_key(row: dict) -> tuple:
        try:
            return (row["code"] is None, int(row["code"] or 0))
        except ValueError:
            return (row["code"] is None, row["code"] or "")

    return sorted(rows, key=sort_key)


def saved_connectivity_associations() -> dict:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cell = next((cell for cell in notebook["cells"]
                 if cell.get("id") == "eda-connectome"), None)
    if cell is None:
        raise ValueError("EDA connectome output cell is missing from run_all.ipynb")
    text = "\n".join(
        "".join(output.get("data", {}).get("text/plain", []))
        for output in cell.get("outputs", [])
    )
    result = {}
    for target, label in [("ADHD_Outcome", "ADHD"), ("Sex_F", "Sex (female)")]:
        match = re.search(
            rf"(?m)^\s*{re.escape(target)}\s+(\d+)\s+(\d+)\s+([\d.]+)\s*$",
            text,
        )
        if match is None:
            raise ValueError(f"Saved edge-association output is missing {target}")
        result[label] = {
            "uncorrected": int(match.group(1)),
            "fdr": int(match.group(2)),
            "max_abs_r": float(match.group(3)),
        }
    return result


def metadata_target_associations(dev: pd.DataFrame) -> dict:
    """Return aggregate metadata associations with each binary target."""
    result = {}
    numeric_features = data.META_QUANTITATIVE + [data.ENROLL_YEAR]

    for target in data.TARGETS:
        rows = []
        for feature in numeric_features:
            valid = dev[[feature, target]].dropna()
            if valid[feature].nunique() < 2:
                value, p_value = None, None
            else:
                value, p_value = pointbiserialr(valid[target], valid[feature])
                value, p_value = float(value), float(p_value)
            rows.append({
                "feature": feature,
                "label": feature.replace("_", " "),
                "metric": "r",
                "value": round(value, 6) if value is not None else None,
                "strength": round(abs(value), 6) if value is not None else None,
                "p_value": p_value,
                "n": int(len(valid)),
            })

        for feature in data.META_CATEGORICAL:
            valid = dev[[feature, target]].dropna()
            table = pd.crosstab(valid[feature], valid[target])
            if table.size == 0:
                value, p_value = None, None
            else:
                chi2, p_value, _, _ = chi2_contingency(table)
                n = int(table.to_numpy().sum())
                rows_count, columns_count = table.shape
                if n == 0 or min(rows_count - 1, columns_count - 1) == 0:
                    value, p_value = None, None
                else:
                    value = float(np.sqrt(
                        chi2 / (n * min(rows_count - 1, columns_count - 1))
                    ))
                    p_value = float(p_value)
            rows.append({
                "feature": feature,
                "label": feature.replace("_", " "),
                "metric": "V",
                "value": round(value, 6) if value is not None else None,
                "strength": round(value, 6) if value is not None else None,
                "p_value": p_value,
                "n": int(len(valid)),
            })

        rows.sort(
            key=lambda row: row["strength"] if row["strength"] is not None else -1,
            reverse=True,
        )
        expected_features = len(numeric_features) + len(data.META_CATEGORICAL)
        if len(rows) != expected_features:
            raise ValueError(f"Expected {expected_features} metadata associations for {target}")
        result[target] = rows

    return result


def main() -> None:
    paths = data.locate_files(config.find_data_dir())
    train_raw, test_raw, _ = data.load_competition_data(paths)
    train, _ = data.clean_metadata(train_raw)
    test, _ = data.clean_metadata(test_raw)
    del train_raw, test_raw

    dev_ids, holdout_ids, _ = data.split_holdout(
        train, seed=config.SEED, fraction=config.HOLDOUT_FRACTION
    )
    dev = train.loc[train[data.ID].isin(dev_ids)].copy()
    del train

    total = len(dev)
    labels = field_labels(pd.read_excel(paths["dictionary"], sheet_name="Dictionary"))
    targets = {}
    for column, categories in [
        ("ADHD_Outcome", [(0, "Other / no ADHD"), (1, "ADHD")]),
        ("Sex_F", [(0, "Male"), (1, "Female")]),
    ]:
        targets[column] = [
            {
                "label": label,
                "count": int((dev[column] == code).sum()),
                "percent": pct(int((dev[column] == code).sum()), total),
            }
            for code, label in categories
        ]

    joint = []
    for adhd, sex, label in [
        (0, 0, "Male, no ADHD"),
        (0, 1, "Female, no ADHD"),
        (1, 0, "Male, ADHD"),
        (1, 1, "Female, ADHD"),
    ]:
        count = int(((dev["ADHD_Outcome"] == adhd) & (dev["Sex_F"] == sex)).sum())
        joint.append({"label": label, "count": count, "percent": pct(count, total)})

    quantitative = [
        ("MRI_Track_Age_at_Scan", "Age at scan", "years", 18),
        ("SDQ_SDQ_Hyperactivity", "SDQ hyperactivity score", "score", 12),
        ("APQ_P_APQ_P_CP", "APQ corporal punishment score", "score", 12),
    ]
    numeric_distributions = [
        histogram(dev[column], bins, label, unit, int(dev[column].isna().sum()))
        for column, label, unit, bins in quantitative
    ]

    category_fields = [
        "Basic_Demos_Study_Site",
        "PreInt_Demos_Fam_Child_Ethnicity",
        "PreInt_Demos_Fam_Child_Race",
        "MRI_Track_Scan_Location",
        "Barratt_Barratt_P1_Edu",
        "Barratt_Barratt_P2_Edu",
        "Barratt_Barratt_P1_Occ",
        "Barratt_Barratt_P2_Occ",
    ]
    category_distributions = [
        {
            "field": column,
            "label": {
                "Basic_Demos_Study_Site": "Study site",
                "PreInt_Demos_Fam_Child_Ethnicity": "Child ethnicity",
                "PreInt_Demos_Fam_Child_Race": "Child race",
                "MRI_Track_Scan_Location": "Scan location",
                "Barratt_Barratt_P1_Edu": "Parent 1 education",
                "Barratt_Barratt_P2_Edu": "Parent 2 education",
                "Barratt_Barratt_P1_Occ": "Parent 1 occupation",
                "Barratt_Barratt_P2_Occ": "Parent 2 occupation",
            }[column],
            "categories": distribution(dev[column], labels.get(column, {}), total),
        }
        for column in category_fields
    ]

    missing_labels = {
        "MRI_Track_Age_at_Scan": "Age at scan",
        "Barratt_Barratt_P2_Occ": "Parent 2 occupation",
        "Barratt_Barratt_P2_Edu": "Parent 2 education",
        "PreInt_Demos_Fam_Child_Race": "Child race",
        "PreInt_Demos_Fam_Child_Ethnicity": "Child ethnicity",
        "Barratt_Barratt_P1_Occ": "Parent 1 occupation",
        "ColorVision_CV_Score": "Color vision score",
        "Barratt_Barratt_P1_Edu": "Parent 1 education",
        "MRI_Track_Scan_Location": "Scan location",
        "Basic_Demos_Study_Site": "Study site",
        data.ENROLL_YEAR: "Enrolment year",
    }
    missingness = [
        {
            "field": column,
            "label": missing_labels.get(column, column.replace("_", " ")),
            "count": int(dev[column].isna().sum()),
            "percent": pct(int(dev[column].isna().sum()), total),
        }
        for column in data.META_CATEGORICAL + data.META_QUANTITATIVE + [data.ENROLL_YEAR]
    ]
    missingness.sort(key=lambda row: (-row["percent"], row["field"]))
    edge_columns = data.connectome_columns(dev)
    edge_values = dev[edge_columns].to_numpy(dtype=np.float32)
    edge_hist = histogram(edge_values.ravel(), 48, "Connectivity values", "Pearson r")
    edge_stats = {
        "count": len(edge_columns),
        "regions": data.N_REGIONS,
        "mean": round(float(edge_values.mean()), 6),
        "min": round(float(edge_values.min()), 6),
        "max": round(float(edge_values.max()), 6),
        "missing": int(np.isnan(edge_values).sum()),
    }
    del edge_values

    year = data.ENROLL_YEAR
    year_values = sorted(set(dev[year].dropna().astype(int)) | set(test[year].dropna().astype(int)))
    year_shift = {
        "label": "Enrolment year",
        "categories": [
            {
                "label": str(value),
                "development": int((dev[year] == value).sum()),
                "development_percent": pct(int((dev[year] == value).sum()), len(dev)),
                "test": int((test[year] == value).sum()),
                "test_percent": pct(int((test[year] == value).sum()), len(test)),
            }
            for value in year_values
        ],
    }
    development_years = dev[year].dropna().astype(float)
    test_years = test[year].dropna().astype(float)
    pooled_sd = np.sqrt(
        (development_years.var(ddof=1) + test_years.var(ddof=1)) / 2
    )
    year_shift.update({
        "development_mean": round(float(development_years.mean()), 3),
        "test_mean": round(float(test_years.mean()), 3),
        "smd": round(float((test_years.mean() - development_years.mean()) / pooled_sd), 3),
    })

    def categorical_shift(column: str, label: str) -> dict:
        code_labels = labels.get(column, {})
        dev_rows = distribution(dev[column], code_labels, len(dev))
        test_rows = distribution(test[column], code_labels, len(test))
        dev_by_code = {row["code"]: row for row in dev_rows}
        test_by_code = {row["code"]: row for row in test_rows}
        codes = sorted(set(dev_by_code) | set(test_by_code), key=lambda code: (code is None, code or ""))
        categories = []
        largest_change = 0.0
        for code in codes:
            dev_row, test_row = dev_by_code.get(code), test_by_code.get(code)
            dev_percent = dev_row["percent"] if dev_row else 0.0
            test_percent = test_row["percent"] if test_row else 0.0
            largest_change = max(largest_change, abs(test_percent - dev_percent))
            categories.append({
                "label": (dev_row or test_row)["label"],
                "development": dev_row["count"] if dev_row else 0,
                "development_percent": dev_percent,
                "test": test_row["count"] if test_row else 0,
                "test_percent": test_percent,
            })
        return {
            "label": label,
            "largest_share_change_percentage_points": round(largest_change, 1),
            "categories": categories,
        }

    shift = {
        "year": year_shift,
        "study_site": categorical_shift("Basic_Demos_Study_Site", "Study site"),
        "scan_location": categorical_shift("MRI_Track_Scan_Location", "Scan location"),
    }
    result = {
        "source": "run_all.ipynb EDA cells 13-18; split and cleaning from src.data",
        "cohorts": {
            "labelled_train": total + len(holdout_ids),
            "development": total,
            "holdout": len(holdout_ids),
            "competition_test": len(test),
            "metadata_features": len(data.META_CATEGORICAL) + len(data.META_QUANTITATIVE) + 1,
            "categorical_metadata": len(data.META_CATEGORICAL),
            "quantitative_metadata": len(data.META_QUANTITATIVE),
            "regions": data.N_REGIONS,
            "connectivity_edges": len(edge_columns),
        },
        "targets": targets,
        "metadata_associations": metadata_target_associations(dev),
        "joint_targets": joint,
        "numeric_distributions": numeric_distributions,
        "categorical_distributions": category_distributions,
        "missingness": missingness[:8],
        "missingness_n": total,
        "numeric_imputation": "Median imputation with a missing-value indicator, then standardisation.",
        "categorical_imputation": "Missing nominal values become their own code before one-hot encoding.",
        "connectivity": {
            **edge_stats,
            "histogram": edge_hist,
            "associations": saved_connectivity_associations(),
        },
        "shift": shift,
    }
    OUTPUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT.relative_to(REPO)} from {total} development and {len(test)} unlabelled test participants.")


if __name__ == "__main__":
    main()
