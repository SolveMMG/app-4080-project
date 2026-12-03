"""Load the data, build features and targets, and create the preprocessing step."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "student_performance.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.2
PASS_MARK = 10

TARGET = "G3"
EARLIER_GRADES = ["G1", "G2"]


def load_data(path=DATA_PATH):
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python scripts/download_data.py")
    return pd.read_csv(path)


def make_features(df, include_grades=False):
    """Return the model inputs. G3 is always dropped; G1 and G2 are dropped by default."""
    drop = [TARGET] if include_grades else [TARGET, *EARLIER_GRADES]
    return df.drop(columns=drop)


def make_target(df, task):
    if task == "classification":
        return (df[TARGET] >= PASS_MARK).astype(int).rename("passed")
    if task == "regression":
        return df[TARGET]
    raise ValueError(f"Unknown task: {task}")


def split_data(df, task, include_grades=False):
    """80/20 split, stratified on pass/fail.

    Both tasks and both experiments stratify on the same labels with the same
    seed, so every model is tested on the same students.
    """
    return train_test_split(
        make_features(df, include_grades),
        make_target(df, task),
        test_size=TEST_SIZE,
        stratify=make_target(df, "classification"),
        random_state=RANDOM_STATE,
    )


def make_pipeline(model):
    """Scale numbers, one-hot encode categories, then fit the model.

    Keeping these steps in the pipeline means they are fitted on training rows only,
    including inside each cross-validation fold.
    """
    preprocessor = ColumnTransformer(
        [
            ("numeric", StandardScaler(), make_column_selector(dtype_include="number")),
            (
                "categorical",
                OneHotEncoder(drop="if_binary", handle_unknown="ignore"),
                make_column_selector(dtype_exclude="number"),
            ),
        ],
        sparse_threshold=0,
    )
    return Pipeline([("preprocess", preprocessor), ("model", model)])
