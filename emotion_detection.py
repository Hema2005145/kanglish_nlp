"""
emotion_detection.py
--------------------
Emotion Detection for Kannada-English code-mixed text.
Predicts: Happiness, Sadness, Anger, Fear, Excitement, Neutral.

Uses a TF-IDF (word + char_wb) + LogisticRegression model trained on
the curated Kannada-English Emotion Demonstration Dataset.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import joblib

from model_training import MODELS_DIR, train_emotion_model
from preprocessing import preprocess_for_model

EMOTION_MODEL_PATH = MODELS_DIR / "emotion_model.joblib"


@dataclass
class EmotionResult:
    label: str
    confidence: float
    probabilities: Dict[str, float]
    model_source: str
    is_demo_model: bool = True


_CACHED_MODEL = None


def _get_model():
    global _CACHED_MODEL
    if _CACHED_MODEL is None:
        if not EMOTION_MODEL_PATH.exists():
            train_emotion_model()
        _CACHED_MODEL = joblib.load(EMOTION_MODEL_PATH)
    return _CACHED_MODEL


def reload_emotion_model() -> None:
    global _CACHED_MODEL
    _CACHED_MODEL = None


def predict_emotion(text: str) -> EmotionResult:
    """Predict emotion class and calibrated probabilities."""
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

    return EmotionResult(
        label=best_label,
        confidence=best_conf,
        probabilities=prob_dict,
        model_source="Trained TF-IDF + LogisticRegression (Curated Emotion Demo Dataset)",
        is_demo_model=True,
    )
