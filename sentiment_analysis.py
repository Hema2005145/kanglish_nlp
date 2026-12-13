"""
sentiment_analysis.py
---------------------
Sentiment Analysis for Kannada-English code-mixed text.
Uses the TF-IDF (word + char_wb) + LogisticRegression model trained on
the DravidianCodeMix Kannada-English Sentiment dataset.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import joblib

from model_training import MODELS_DIR, train_sentiment_model
from preprocessing import preprocess_for_model

SENTIMENT_MODEL_PATH = MODELS_DIR / "sentiment_model.joblib"


@dataclass
class SentimentResult:
    label: str
    confidence: float
    probabilities: Dict[str, float]
    model_source: str


_CACHED_MODEL = None


def _get_model():
    global _CACHED_MODEL
    if _CACHED_MODEL is None:
        if not SENTIMENT_MODEL_PATH.exists():
            train_sentiment_model()
        _CACHED_MODEL = joblib.load(SENTIMENT_MODEL_PATH)
    return _CACHED_MODEL


def reload_sentiment_model() -> None:
    global _CACHED_MODEL
    _CACHED_MODEL = None


def predict_sentiment(text: str) -> SentimentResult:
    """Predict Positive, Negative, or Neutral sentiment with calibrated probabilities."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Input text cannot be empty.")

    cleaned = preprocess_for_model(text)
    if not cleaned:
        raise ValueError("Input text contains no valid words after preprocessing.")

    model = _get_model()
    probs = model.predict_proba([cleaned])[0]
    classes = list(model.classes_)
    prob_dict = {cls: round(float(p), 4) for cls, p in zip(classes, probs)}
    best_idx = int(probs.argmax())
    best_label = classes[best_idx]
    best_conf = round(float(probs[best_idx]), 4)

    return SentimentResult(
        label=best_label,
        confidence=best_conf,
        probabilities=prob_dict,
        model_source="Trained TF-IDF + LogisticRegression (DravidianCodeMix)",
    )
