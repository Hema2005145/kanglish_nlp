"""
toxicity_detection.py
---------------------
Toxic Comment Detection for Kannada-English code-mixed text.
Classifies text independently of sentiment into:
- Non-toxic language
- Offensive language
- Abusive language
- Toxic language

Supports:
1. Trained TF-IDF + LogisticRegression on DravidianCodeMix Kannada Offensive dataset (default, fast CPU).
2. Optional Pretrained Hugging Face XLM-RoBERTa model:
   `Hate-speech-CNERG/deoffxlmr-mono-kannada` (fine-tuned on Kannada code-mixed offensive text).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import joblib

from model_training import MODELS_DIR, train_toxicity_model
from preprocessing import clean_text, preprocess_for_model

TOXICITY_MODEL_PATH = MODELS_DIR / "toxicity_model.joblib"
HF_TOXICITY_MODEL_ID = "Hate-speech-CNERG/deoffxlmr-mono-kannada"


@dataclass
class ToxicityResult:
    label: str
    confidence: float
    probabilities: Dict[str, float]
    model_source: str


_CACHED_ML_MODEL = None
_CACHED_HF_PIPE = None


def _get_ml_model():
    global _CACHED_ML_MODEL
    if _CACHED_ML_MODEL is None:
        if not TOXICITY_MODEL_PATH.exists():
            train_toxicity_model()
        _CACHED_ML_MODEL = joblib.load(TOXICITY_MODEL_PATH)
    return _CACHED_ML_MODEL


def reload_toxicity_model() -> None:
    global _CACHED_ML_MODEL
    _CACHED_ML_MODEL = None


def _get_hf_pipeline():
    global _CACHED_HF_PIPE
    if _CACHED_HF_PIPE is None:
        from transformers import pipeline

        _CACHED_HF_PIPE = pipeline(
            "text-classification",
            model=HF_TOXICITY_MODEL_ID,
            tokenizer=HF_TOXICITY_MODEL_ID,
            top_k=None,
            truncation=True,
            max_length=256,
        )
    return _CACHED_HF_PIPE


def _predict_with_transformer(text: str) -> ToxicityResult:
    cleaned = clean_text(text)
    pipe = _get_hf_pipeline()
    outputs = pipe(cleaned)[0]

    # Map deoffxlmr labels to our 4 standard categories
    # deoffxlmr labels: Not_offensive, Not_in_intended_language,
    # Off_target_other, Off_target_group, Profanity, Off_target_ind
    agg: Dict[str, float] = {
        "Non-toxic language": 0.0,
        "Offensive language": 0.0,
        "Abusive language": 0.0,
        "Toxic language": 0.0,
    }
    for item in outputs:
        raw_lbl = item["label"]
        score = float(item["score"])
        if raw_lbl in ("Not_offensive", "Not_in_intended_language"):
            agg["Non-toxic language"] += score
        elif raw_lbl == "Profanity":
            agg["Offensive language"] += score
        elif raw_lbl == "Off_target_ind":
            agg["Abusive language"] += score
        else:  # Off_target_group, Off_target_other
            agg["Toxic language"] += score

    prob_dict = {k: round(v, 4) for k, v in agg.items()}
    best_label = max(prob_dict, key=prob_dict.get)
    best_conf = prob_dict[best_label]

    return ToxicityResult(
        label=best_label,
        confidence=best_conf,
        probabilities=prob_dict,
        model_source=f"Pretrained Hugging Face XLM-RoBERTa ({HF_TOXICITY_MODEL_ID})",
    )


def predict_toxicity(text: str, use_transformer: bool = False) -> ToxicityResult:
    """
    Predict toxicity category independently of sentiment.
    Falls back cleanly to the trained ML model if transformer loading fails.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Input text cannot be empty.")

    if use_transformer:
        try:
            return _predict_with_transformer(text)
        except Exception as exc:
            # Fallback to trained ML model with clear note in model_source
            res = _predict_with_ml(text)
            res.model_source += f" (Transformer fallback: {type(exc).__name__})"
            return res

    return _predict_with_ml(text)


def _predict_with_ml(text: str) -> ToxicityResult:
    cleaned = preprocess_for_model(text)
    if not cleaned:
        raise ValueError("Input text contains no valid words after preprocessing.")

    model = _get_ml_model()
    probs = model.predict_proba([cleaned])[0]
    classes = list(model.classes_)
    prob_dict = {cls: round(float(p), 4) for cls, p in zip(classes, probs)}
    best_idx = int(probs.argmax())
    best_label = classes[best_idx]
    best_conf = round(float(probs[best_idx]), 4)

    return ToxicityResult(
        label=best_label,
        confidence=best_conf,
        probabilities=prob_dict,
        model_source="Trained TF-IDF + LogisticRegression (DravidianCodeMix Offensive)",
    )
