"""Validate native-speaker review CSVs and report pending work."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

DATASET_DIR = Path(__file__).resolve().parent.parent / "dataset"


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


def generate_review_report() -> dict:
    reports = []
    for name in ("human_kanglish_eval.csv", "kanglish_normalization_review.csv"):
        path = DATASET_DIR / name
        if path.exists():
            reports.append(validate_review_csv(path))
    return {"native_speaker_reviews": reports}


if __name__ == "__main__":
    print(json.dumps(generate_review_report(), indent=2))
