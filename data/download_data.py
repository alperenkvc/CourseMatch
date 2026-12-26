"""Download and inspect the primary (Coursera) and external (UIUC) course datasets.

Usage:
    python data/download_data.py
"""

from pathlib import Path
import pandas as pd
import requests
from datasets import load_dataset


RAW_DIR = Path("data/raw")
COURSERA_DATASET_ID = "azrai99/coursera-course-dataset"
COURSERA_OUT = RAW_DIR / "coursera_courses.csv"

UIUC_URL = (
    "https://raw.githubusercontent.com/wadefagen/datasets/main/"
    "course-catalog/course-catalog.csv"
)
UIUC_OUT = RAW_DIR / "uiuc_course_catalog.csv"


def download_coursera() -> pd.DataFrame:
    print(f"Downloading primary dataset: {COURSERA_DATASET_ID} ...")
    ds = load_dataset(COURSERA_DATASET_ID)
    split_name = "train" if "train" in ds else next(iter(ds.keys()))
    df = ds[split_name].to_pandas()
    df.to_csv(COURSERA_OUT, index=False)
    print(f"Saved {len(df):,} rows to {COURSERA_OUT}")
    return df


def download_uiuc() -> pd.DataFrame:
    print(f"\nDownloading external dataset: {UIUC_URL} ...")
    resp = requests.get(UIUC_URL, timeout=60)
    resp.raise_for_status()
    UIUC_OUT.write_bytes(resp.content)
    df = pd.read_csv(UIUC_OUT)
    print(f"Saved {len(df):,} rows to {UIUC_OUT}")
    return df


def inspect_dataframe(name: str, df: pd.DataFrame) -> None:
    print(f"\n{'=' * 60}")
    print(f"INSPECTION: {name}")
    print(f"{'=' * 60}")
    print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"Columns: {list(df.columns)}")
    print("\nMissing values per column:")
    print(df.isna().sum().to_string())
    print(f"\nExact duplicate rows: {df.duplicated().sum():,}")
    print("\nFirst 2 rows (truncated):")
    for idx, row in df.head(2).iterrows():
        print(f"  Row {idx}:")
        for col, val in row.items():
            text = str(val).replace("\n", " ")
            if len(text) > 120:
                text = text[:117] + "..."
            print(f"    {col}: {text}")


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    coursera_df = download_coursera()
    uiuc_df = download_uiuc()
    inspect_dataframe("Primary Dataset — Coursera Courses", coursera_df)
    inspect_dataframe("External Dataset — UIUC Course Catalog", uiuc_df)


if __name__ == "__main__":
    main()
