"""Functions for loading and validating raw network traffic datasets."""

from pathlib import Path
from typing import List, Optional, Tuple, Union

import pandas as pd

from src import config

PathLike = Union[str, Path]


def load_csv(path: PathLike, column_names: Optional[List[str]] = None) -> pd.DataFrame:
    """Load a CSV file into a DataFrame.

    Args:
        path: location of the CSV file.
        column_names: pass a list of names if the file has NO header row
            (like the original NSL-KDD files). Leave as None if the first
            row already contains the column names.

    Raises:
        FileNotFoundError: if the file does not exist.
        ValueError: if the file is empty or has the wrong number of columns.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {path}\n"
            f"Please place your CSV file at this location."
        )

    try:
        if column_names is None:
            df = pd.read_csv(path)
        else:
            df = pd.read_csv(path, header=None, names=column_names)
    except pd.errors.EmptyDataError:
        raise ValueError(
            f"The file is empty: {path}\n"
            f"Please add a real dataset CSV."
        ) from None

    if df.empty:
        raise ValueError(f"The file is empty: {path}")

    df.columns = df.columns.str.strip()
    return df


def validate_label_column(df: pd.DataFrame, label_column: str = config.LABEL_COLUMN) -> None:
    """Check that the label column exists in the DataFrame.

    Raises:
        ValueError: if the label column is missing.
    """
    if label_column not in df.columns:
        raise ValueError(
            f"Label column '{label_column}' not found. "
            f"Available columns: {list(df.columns)}\n"
            f"Update LABEL_COLUMN in src/config.py."
        )


def load_train_test(
    train_path: PathLike = config.TRAIN_FILE,
    test_path: PathLike = config.TEST_FILE,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load the raw train and test CSV files and validate them."""
    names = None if config.HAS_HEADER else config.COLUMN_NAMES

    train_df = load_csv(train_path, column_names=names)
    test_df = load_csv(test_path, column_names=names)

    validate_label_column(train_df)
    validate_label_column(test_df)

    return train_df, test_df


def summarize_dataframe(df: pd.DataFrame, label_column: str = config.LABEL_COLUMN) -> None:
    """Print a quick summary of a dataset (shape, missing values, label counts)."""
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Missing values: {int(df.isna().sum().sum())}")
    if label_column in df.columns:
        print("Label distribution (top 10):")
        print(df[label_column].value_counts().head(10))


if __name__ == "__main__":
    # Quick manual check: python -m src.data_loader
    train, test = load_train_test()
    print("--- TRAIN ---")
    summarize_dataframe(train)
    print("--- TEST ---")
    summarize_dataframe(test)