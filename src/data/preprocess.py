"""
Download FEVER paper_dev, clean it, create train / val / test splits,
and persist to data/processed/.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
RAW_FILE = RAW_DIR / "paper_dev.jsonl"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
FEVER_PAPER_DEV_URL = "https://fever.ai/download/fever/paper_dev.jsonl"

LABEL_MAP = {"SUPPORTS": 0, "REFUTES": 1, "NOT ENOUGH INFO": 2}
LABEL_NAMES = {v: k for k, v in LABEL_MAP.items()}


def _download_fever() -> pd.DataFrame:
    if not RAW_FILE.exists():
        print(f"[preprocess] Downloading FEVER paper_dev from {FEVER_PAPER_DEV_URL} …")
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(
            FEVER_PAPER_DEV_URL, headers={"User-Agent": "Mozilla/5.0"}
        )
        with urllib.request.urlopen(req, timeout=60) as resp, open(RAW_FILE, "wb") as f:
            f.write(resp.read())
    else:
        print(f"[preprocess] Using cached {RAW_FILE} …")

    df = pd.read_json(RAW_FILE, lines=True)
    print(f"[preprocess] Loaded {len(df):,} rows.")
    return df


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    keep_cols = ["claim", "label"]
    available = [c for c in keep_cols if c in df.columns]
    df = df[available].copy()

    # Drop rows with missing claim or label
    df = df.dropna(subset=available)

    # Normalise label strings → ints
    df["label_id"] = df["label"].map(LABEL_MAP)
    df = df.dropna(subset=["label_id"])
    df["label_id"] = df["label_id"].astype(int)

    # Drop duplicate claims
    df = df.drop_duplicates(subset=["claim"]).reset_index(drop=True)

    print(f"[preprocess] After cleaning: {len(df):,} rows.")
    return df


def _split_and_save(df: pd.DataFrame) -> None:
    from sklearn.model_selection import train_test_split

    train_df, temp_df = train_test_split(
        df, test_size=0.30, random_state=42, stratify=df["label_id"]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=42, stratify=temp_df["label_id"]
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        path = OUTPUT_DIR / f"{name}.csv"
        split_df.to_csv(path, index=False)
        print(f"[preprocess] Saved {name} → {path}  ({len(split_df):,} rows)")


def main() -> None:
    df = _download_fever()
    df = _clean(df)
    _split_and_save(df)
    print("[preprocess] Done ✓")


if __name__ == "__main__":
    main()
