"""Prediction utilities for the trained CoLI-Kanglish word classifier."""

from __future__ import annotations

import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import joblib

from preprocessing import contains_kannada_script, preprocess_text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "coli_kanglish_language_id.joblib"

# These are the dataset's exact labels. Friendly names are only for display.
TAG_TO_LABEL = {
    "kn": "Kannada",
    "en": "English",
    "en-kn": "Mixed-language",
    "name": "Name",
    "location": "Location",
    "other": "Other",
}


def normalize_training_word(word: str) -> str:
    return unicodedata.normalize("NFKC", str(word)).strip().casefold()


@lru_cache(maxsize=4)
def load_language_model(path: str = str(MODEL_PATH)) -> Optional[Dict[str, Any]]:
    model_path = Path(path)
    if not model_path.exists():
        return None
    bundle = joblib.load(model_path)
    if not isinstance(bundle, dict) or "pipeline" not in bundle:
        raise ValueError(f"Unsupported CoLI model bundle at {model_path}")
    return bundle


def predict_words(
    words: Sequence[str],
    model_bundle: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, str]]:
    """Return model-generated CoLI tags for each input word, preserving input text."""
    bundle = model_bundle if model_bundle is not None else load_language_model()
    if bundle is None:
        return []
    original_words = [str(word) for word in words]
    normalized_words = [normalize_training_word(word) for word in original_words]
    predictions = bundle["pipeline"].predict(normalized_words)
    return [
        {
            "token": original,
            "normalized_token": normalized,
            "tag": str(tag),
            "label": TAG_TO_LABEL[str(tag)],
        }
        for original, normalized, tag in zip(original_words, normalized_words, predictions)
    ]


def predict_sentence_words(text: str) -> List[Dict[str, str]]:
    """Predict word tags for a sentence; Unicode Kannada is marked by script."""
    words = preprocess_text(text).word_tokens
    latin_words = [
        word for word in words
        if not contains_kannada_script(word) and not word.isdigit()
    ]
    latin_predictions = iter(predict_words(latin_words) if latin_words else [])
    output: List[Dict[str, str]] = []
    for word in words:
        if contains_kannada_script(word):
            output.append(
                {"token": word, "normalized_token": word, "tag": "kn", "label": "Kannada"}
            )
        elif word.isdigit():
            output.append(
                {"token": word, "normalized_token": word, "tag": "other", "label": "Other"}
            )
        else:
            prediction = next(latin_predictions, None)
            if prediction:
                output.append(prediction)
    return output
