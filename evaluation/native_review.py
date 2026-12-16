"""Validate native-speaker review CSVs and report pending work."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Mapping

import pandas as pd

DATASET_DIR = Path(__file__).resolve().parent.parent / "dataset"
REVIEW_STATUSES = (
    "needs_native_speaker_review",
    "reviewed",
    "needs_revision",
)


def validate_review_csv(path: Path) -> dict:
    frame = pd.read_csv(path).fillna("")
    required = {
        "native_speaker_review_status",
        "reviewer",
        "review_notes",
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{path.name} is missing required columns: {', '.join(missing)}")

    statuses = set(frame["native_speaker_review_status"].astype(str).str.strip())
    invalid_statuses = sorted(statuses.difference(REVIEW_STATUSES))
    if invalid_statuses:
        raise ValueError(
            f"{path.name} has invalid review statuses: {', '.join(invalid_statuses)}"
        )

    reviewed = frame[
        frame["native_speaker_review_status"].astype(str).str.casefold().eq("reviewed")
    ]
    pending = frame[
        ~frame["native_speaker_review_status"].astype(str).str.casefold().eq("reviewed")
    ]
    reviewed_without_reviewer = reviewed[
        reviewed["reviewer"].astype(str).str.strip().eq("")
    ]
    if not reviewed_without_reviewer.empty:
        raise ValueError(
            f"{path.name} has reviewed rows without a reviewer identifier."
        )
    return {
        "file": path.name,
        "total": len(frame),
        "reviewed": len(reviewed),
        "pending": len(pending),
    }


def update_review_row(
    path: Path,
    row_index: int,
    *,
    reviewer: str,
    status: str,
    review_notes: str,
    corrections: Mapping[str, object] | None = None,
) -> dict:
    """Persist one native-speaker review without marking unreviewed examples as valid."""
    if status not in REVIEW_STATUSES:
        raise ValueError(f"Invalid review status: {status}")

    reviewer = reviewer.strip()
    if status == "reviewed" and not reviewer:
        raise ValueError("A reviewer identifier is required for reviewed rows.")

    frame = pd.read_csv(path).fillna("")
    if row_index < 0 or row_index >= len(frame):
        raise IndexError(f"Review row {row_index} is outside {path.name}.")

    frame.at[row_index, "native_speaker_review_status"] = status
    frame.at[row_index, "reviewer"] = reviewer
    frame.at[row_index, "review_notes"] = review_notes.strip()
    for column, value in (corrections or {}).items():
        if column not in frame.columns:
            raise ValueError(f"{path.name} does not contain column: {column}")
        frame.at[row_index, column] = value

    frame.to_csv(path, index=False)
    return validate_review_csv(path)


def load_review_progress(paths: Iterable[Path]) -> list[dict]:
    """Load review progress for all supplied CSV files."""
    reports = []
    for path in paths:
        if path.exists():
            reports.append(validate_review_csv(path))
    return reports


def generate_review_report() -> dict:
    reports = []
    for name in ("human_kanglish_eval.csv", "kanglish_normalization_review.csv"):
        path = DATASET_DIR / name
        if path.exists():
            reports.append(validate_review_csv(path))
    return {"native_speaker_reviews": reports}


if __name__ == "__main__":
    print(json.dumps(generate_review_report(), indent=2))
