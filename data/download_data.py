"""Download the Heart Disease UCI dataset and save a raw CSV.

Primary source : UCI ML Repository (id=45) via the `ucimlrepo` package.
Fallback source: a public raw-CSV mirror on GitHub, in case the UCI API is
                 unreachable from your environment.

Run:
    python data/download_data.py
"""
import sys
from pathlib import Path

import pandas as pd

# Allow running as a script from the project root
sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.config import RAW_DATA_DIR, RAW_DATA_PATH  # noqa: E402

# Column names for the processed Cleveland data (the mirror is header-less).
COLUMN_NAMES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num",
]

# Public mirror of the Cleveland Heart Disease data. This copy already has a
# header row and uses the binary target column name "target" (0/1).
UCI_MIRROR_URL = (
    "https://raw.githubusercontent.com/"
    "kb22/Heart-Disease-Prediction/master/dataset.csv"
)


def _from_ucimlrepo() -> pd.DataFrame:
    """Fetch directly from the UCI repository."""
    from ucimlrepo import fetch_ucirepo

    heart = fetch_ucirepo(id=45)
    df = heart.data.features.copy()
    df["num"] = heart.data.targets.iloc[:, 0].values
    return df


def _from_mirror() -> pd.DataFrame:
    """Fetch the Cleveland mirror (has its own header, binary 'target')."""
    df = pd.read_csv(UCI_MIRROR_URL, na_values="?")
    # Normalize the target column name to "num" so downstream code is
    # source-agnostic (the UCI API returns "num", this mirror uses "target").
    if "target" in df.columns and "num" not in df.columns:
        df = df.rename(columns={"target": "num"})
    return df


def download() -> pd.DataFrame:
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    try:
        print("Attempting download via ucimlrepo (UCI id=45)...")
        df = _from_ucimlrepo()
        print("  -> success via ucimlrepo")
    except Exception as exc:  # noqa: BLE001
        print(f"  -> ucimlrepo failed ({exc}); falling back to GitHub mirror")
        df = _from_mirror()
        print("  -> success via mirror")

    df.to_csv(RAW_DATA_PATH, index=False)
    print(f"Saved raw dataset: {RAW_DATA_PATH}  shape={df.shape}")
    return df


if __name__ == "__main__":
    download()
