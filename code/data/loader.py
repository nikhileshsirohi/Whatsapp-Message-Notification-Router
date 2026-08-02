"""CSV loading utilities for the contest dataset."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from config import CSV_KEY_BY_FILE, REQUIRED_CSV_FILES
from schemas import DatasetBundle


def load_dataset(dataset_dir: str | Path) -> DatasetBundle:
    """Load every required dataset CSV into pandas DataFrames.

    All columns are read as strings. Blank cells are preserved as empty strings
    rather than converted to NaN, which keeps optional IDs and message text easy
    for downstream modules to consume. Pandas' CSV parser handles quoted fields
    with embedded newlines, which occur in this dataset.

    Args:
        dataset_dir: Directory containing the participant-facing CSV files.

    Returns:
        A :class:`DatasetBundle` containing one DataFrame per required CSV.

    Raises:
        FileNotFoundError: If the dataset directory or a required CSV is absent.
    """

    dataset_path = Path(dataset_dir).resolve()
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_path}")
    if not dataset_path.is_dir():
        raise FileNotFoundError(f"Dataset path is not a directory: {dataset_path}")

    missing_files = [
        filename
        for filename in REQUIRED_CSV_FILES
        if not (dataset_path / filename).is_file()
    ]
    if missing_files:
        missing = ", ".join(sorted(missing_files))
        raise FileNotFoundError(f"Missing required dataset CSV file(s): {missing}")

    frames: dict[str, pd.DataFrame] = {}
    for filename in REQUIRED_CSV_FILES:
        key = CSV_KEY_BY_FILE[filename]
        frames[key] = _read_csv(dataset_path / filename)

    return DatasetBundle(dataset_dir=dataset_path, frames=frames)


def _read_csv(path: Path) -> pd.DataFrame:
    """Read a single CSV using settings suitable for this dataset."""

    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        na_filter=False,
        lineterminator=None,
    )
