"""Data loading helpers for the application dataset."""

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_APPLICATION_DATA_PATH = (
    PROJECT_ROOT / "data" / "raw" / "application_train.csv"
)


def load_application_data(
    data_path: str | Path | None = None,
) -> pd.DataFrame:
    """Load the raw Home Credit application data into a DataFrame."""
    path = (
        DEFAULT_APPLICATION_DATA_PATH
        if data_path is None
        else Path(data_path).expanduser()
    )

    if not path.is_file():
        raise FileNotFoundError(f"Application data not found: {path}")

    return pd.read_csv(path)
