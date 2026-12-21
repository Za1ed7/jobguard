from __future__ import annotations

from pathlib import Path
import re
from typing import Iterable

import pandas as pd

TEXT_COLUMNS = [
    "title", "location", "department", "salary_range", "company_profile",
    "description", "requirements", "benefits", "employment_type",
    "required_experience", "required_education", "industry", "function",
]
TARGET_COLUMN = "fraudulent"


def normalize_label(value: object) -> int:
    """Normalize common binary labels to 0 (legitimate) or 1 (fraudulent)."""
    if pd.isna(value):
        raise ValueError("The target column contains a missing label.")
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)) and value in (0, 1):
        return int(value)
    text = str(value).strip().lower()
    mapping = {
        "0": 0, "1": 1, "false": 0, "true": 1,
        "legitimate": 0, "real": 0, "genuine": 0,
        "fraudulent": 1, "fraud": 1, "fake": 1, "scam": 1,
    }
    if text not in mapping:
        raise ValueError(f"Unsupported target label: {value!r}. Expected 0/1 or a recognised label.")
    return mapping[text]


def clean_text(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value)
    text = re.sub(r"https?://\S+|www\.\S+", " URL ", text, flags=re.IGNORECASE)
    text = re.sub(r"[^\w\s@.+$%/#-]", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def combine_row(row: pd.Series, columns: Iterable[str] = TEXT_COLUMNS) -> str:
    parts = []
    for column in columns:
        if column in row.index:
            value = clean_text(row[column])
            if value:
                # Explicit field labels preserve useful context for the vectorizer.
                parts.append(f"{column.replace('_', ' ')}: {value}")
    return " ".join(parts)


def load_dataset(csv_path: str | Path) -> tuple[list[str], pd.Series, pd.DataFrame]:
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")
    frame = pd.read_csv(path)
    if TARGET_COLUMN not in frame.columns:
        raise ValueError(f"Dataset must contain a '{TARGET_COLUMN}' column.")
    available = [column for column in TEXT_COLUMNS if column in frame.columns]
    if not available:
        raise ValueError("Dataset does not contain any supported text columns.")
    frame = frame.dropna(subset=[TARGET_COLUMN]).copy()
    if frame.empty:
        raise ValueError("Dataset has no rows with a target label.")
    labels = frame[TARGET_COLUMN].map(normalize_label).astype(int)
    texts = [combine_row(row, available) for _, row in frame.iterrows()]
    nonempty = [bool(text.strip()) for text in texts]
    frame = frame.loc[nonempty].reset_index(drop=True)
    labels = labels.loc[nonempty].reset_index(drop=True)
    texts = [text for text in texts if text.strip()]
    if len(set(labels.tolist())) < 2:
        raise ValueError("Training requires both classes: legitimate (0) and fraudulent (1).")
    return texts, labels, frame
