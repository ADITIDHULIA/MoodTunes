"""Data preprocessing pipeline for MoodTune.

Loads the raw Kaggle Spotify Tracks dataset from ``data/spotify_tracks.csv``,
cleans duplicates and missing/invalid values, normalizes numerical audio
features using MinMaxScaler while preserving original values, and writes the
result to ``data/cleaned.csv``.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# Project root resolved relative to this file (src/preprocess.py -> project root)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "spotify_tracks.csv"
CLEANED_DATA_PATH = PROJECT_ROOT / "data" / "cleaned.csv"

KAGGLE_DATASET_URL = (
    "https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset"
)

# All columns expected in the raw Spotify Tracks dataset
REQUIRED_COLUMNS: List[str] = [
    "track_id",
    "track_name",
    "artists",
    "album_name",
    "track_genre",
    "popularity",
    "danceability",
    "energy",
    "valence",
    "tempo",
    "acousticness",
    "instrumentalness",
    "speechiness",
    "liveness",
    "loudness",
]

# Audio features used for similarity and clustering
AUDIO_FEATURES: List[str] = [
    "danceability",
    "energy",
    "valence",
    "tempo",
    "acousticness",
    "instrumentalness",
    "speechiness",
    "liveness",
    "loudness",
]

# Normalized feature column names saved alongside original values
NORMALIZED_AUDIO_FEATURES: List[str] = [f"{col}_norm" for col in AUDIO_FEATURES]

# Essential columns that must be present and non-null for every track
ESSENTIAL_COLUMNS: List[str] = [
    "track_id",
    "track_name",
    "artists",
    "track_genre",
    "popularity",
] + AUDIO_FEATURES


class DatasetNotFoundError(FileNotFoundError):
    """Raised when the raw or cleaned Spotify dataset file is missing."""


class DatasetValidationError(ValueError):
    """Raised when the dataset is missing required columns or valid rows."""


def get_missing_dataset_message(path: Path = RAW_DATA_PATH) -> str:
    """Return a clear, beginner-friendly message when the dataset is missing."""
    return (
        f"Dataset not found at '{path}'.\n"
        "Please download the Spotify Tracks dataset manually from Kaggle:\n"
        f"  {KAGGLE_DATASET_URL}\n"
        "Then save the CSV file as 'data/spotify_tracks.csv' in the project root."
    )


def load_raw_dataset(raw_path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw Spotify CSV file and validate that required columns exist."""
    if not raw_path.exists():
        raise DatasetNotFoundError(get_missing_dataset_message(raw_path))

    try:
        df = pd.read_csv(raw_path)
    except Exception as exc:
        raise DatasetValidationError(
            f"Failed to read CSV file at '{raw_path}': {exc}"
        ) from exc

    if df.empty:
        raise DatasetValidationError(
            f"The dataset file '{raw_path}' is empty."
        )

    missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_columns:
        raise DatasetValidationError(
            "The dataset is missing required columns: "
            + ", ".join(missing_columns)
        )

    return df


def clean_and_normalize_data(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Clean raw Spotify track data and scale audio features to [0, 1].

    Original audio feature columns and popularity are preserved for display
    and exploratory analysis, while scaled columns are stored with a
    ``_norm`` suffix.
    """
    cleaned = df.copy()
    original_shape = cleaned.shape

    # Drop an unnamed CSV index column if present (common in Kaggle exports)
    unnamed_cols = [col for col in cleaned.columns if col.startswith("Unnamed:")]
    if unnamed_cols:
        cleaned = cleaned.drop(columns=unnamed_cols)

    # Clean whitespace in text columns and treat blank strings as missing
    text_cols = ["track_id", "track_name", "artists", "album_name", "track_genre"]
    for col in text_cols:
        cleaned[col] = cleaned[col].astype("string").str.strip()
        cleaned.loc[cleaned[col] == "", col] = pd.NA

    # Fill missing album names instead of dropping valid songs
    cleaned["album_name"] = cleaned["album_name"].fillna("Unknown Album")

    # Convert popularity and audio features to numeric; invalid values become NaN
    numeric_cols = ["popularity"] + AUDIO_FEATURES
    for col in numeric_cols:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    # Replace infinite values with NaN so they are caught during missing-row removal
    cleaned[numeric_cols] = cleaned[numeric_cols].replace([np.inf, -np.inf], np.nan)

    # Remove duplicate songs based on track_name and artists
    rows_before_dedup = len(cleaned)
    cleaned = cleaned.drop_duplicates(subset=["track_name", "artists"], keep="first")
    duplicates_removed = rows_before_dedup - len(cleaned)

    # Remove rows with missing essential metadata or invalid/missing audio features
    rows_before_dropna = len(cleaned)
    cleaned = cleaned.dropna(subset=ESSENTIAL_COLUMNS).reset_index(drop=True)
    missing_removed = rows_before_dropna - len(cleaned)

    if cleaned.empty:
        raise DatasetValidationError(
            "No valid rows remained after removing duplicates and missing values."
        )

    # Keep popularity bounded in [0, 100] and also create a [0, 1] scaled version
    cleaned["popularity"] = cleaned["popularity"].clip(lower=0, upper=100)

    # Normalize audio features to [0, 1] while preserving original columns
    scaler = MinMaxScaler()
    normalized_values = np.clip(scaler.fit_transform(cleaned[AUDIO_FEATURES]), 0.0, 1.0)
    for idx, norm_col in enumerate(NORMALIZED_AUDIO_FEATURES):
        cleaned[norm_col] = normalized_values[:, idx]

    pop_scaler = MinMaxScaler()
    cleaned["popularity_norm"] = np.clip(
        pop_scaler.fit_transform(cleaned[["popularity"]]).ravel(), 0.0, 1.0
    )

    stats: Dict[str, object] = {
        "original_shape": original_shape,
        "duplicates_removed": duplicates_removed,
        "missing_removed": missing_removed,
        "final_shape": cleaned.shape,
    }
    return cleaned, stats


def run_preprocessing(
    raw_path: Path = RAW_DATA_PATH,
    output_path: Path = CLEANED_DATA_PATH,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Execute the full preprocessing pipeline and save cleaned data to disk."""
    raw_df = load_raw_dataset(raw_path)
    cleaned_df, stats = clean_and_normalize_data(raw_df)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(output_path, index=False)

    print("=== MoodTune Data Preprocessing Summary ===")
    print(f"Original dataset shape   : {stats['original_shape']}")
    print(f"Duplicates removed       : {stats['duplicates_removed']}")
    print(f"Missing rows removed     : {stats['missing_removed']}")
    print(f"Final dataset shape      : {stats['final_shape']}")
    print(f"Saved cleaned dataset to : {output_path}")

    return cleaned_df, stats


if __name__ == "__main__":
    try:
        run_preprocessing()
    except (DatasetNotFoundError, DatasetValidationError) as err:
        print(f"Error: {err}", file=sys.stderr)
        sys.exit(1)
