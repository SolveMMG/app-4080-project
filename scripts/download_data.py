"""Download the UCI Student Performance dataset (Portuguese course) to data/."""

import sys
from pathlib import Path

import pandas as pd
from ucimlrepo import fetch_ucirepo

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocess import DATA_PATH  # noqa: E402

DATASET_ID = 320
EXPECTED_NAME = "Student Performance"
EXPECTED_ROWS = 649  # the Portuguese course; the Mathematics file has 395


def download(path=DATA_PATH):
    dataset = fetch_ucirepo(id=DATASET_ID)
    if dataset.metadata.name != EXPECTED_NAME:
        raise ValueError(f"UCI id {DATASET_ID} is '{dataset.metadata.name}', not '{EXPECTED_NAME}'")

    df = pd.concat([dataset.data.features, dataset.data.targets], axis=1)
    if len(df) != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS} rows, got {len(df)}")

    path.parent.mkdir(exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Saved {df.shape[0]} rows and {df.shape[1]} columns to {path}")


if __name__ == "__main__":
    download()
