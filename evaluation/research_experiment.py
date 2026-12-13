"""
evaluation/research_experiment.py
---------------------------------
Research experiment investigating:
"Does Kanglish text normalization improve downstream NLP performance on
Romanized Kannada-English code-mixed text?"

Compares identical TF-IDF + Scikit-learn classifiers trained and evaluated on:
1. Original text (basic URL/mention/whitespace cleaning only, NO Kanglish normalization)
2. Normalized text (explainable Kanglish spelling & repeated-character normalization)

Uses the official DravidianCodeMix train+dev vs. test splits (zero data leakage).
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from evaluation.metrics import compute_evaluation_metrics
from model_training import (
    DRAVIDIAN_DIR,
    MODELS_DIR,
    _load_dravidian_offensive_csv,
    _load_dravidian_sentiment_csv,
)
from nlp.normalization import normalize_kanglish
from preprocessing import clean_text

EXPERIMENT_PATH = MODELS_DIR / "normalization_experiment.json"


def _build_pipeline(classifier_name: str = "LogisticRegression") -> Pipeline:
    features = FeatureUnion(
        [
            (
                "word_tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=25000,
                    sublinear_tf=True,
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=3,
                    max_features=35000,
                    sublinear_tf=True,
                ),
            ),
        ]
    )
    if classifier_name == "LinearSVC":
        clf = LinearSVC(C=1.0, random_state=42)
    else:
        clf = LogisticRegression(max_iter=1000, C=2.0, random_state=42)
    return Pipeline([("features", features), ("clf", clf)])


def _prepare_original(texts: List[str]) -> List[str]:
    """Basic cleaning only, without Kanglish spelling normalization."""
    return [clean_text(t) for t in texts]


def _prepare_normalized(texts: List[str]) -> tuple[List[str], int]:
    """Apply Kanglish spelling + repeated-char normalization before cleaning."""
    out: List[str] = []
    modified_count = 0
    for t in texts:
        res = normalize_kanglish(t)
        if res.was_modified:
            modified_count += 1
        out.append(clean_text(res.normalized_text))
    return out, modified_count


def _run_pair(
    task_name: str,
    dataset_name: str,
    raw_train: List[str],
    y_train: List[str],
    raw_test: List[str],
    y_test: List[str],
    labels: List[str],
    classifier_name: str = "LogisticRegression",
) -> Dict[str, Any]:
    X_train_orig = _prepare_original(raw_train)
    X_test_orig = _prepare_original(raw_test)

    X_train_norm, train_mod = _prepare_normalized(raw_train)
    X_test_norm, test_mod = _prepare_normalized(raw_test)

    pipe_orig = _build_pipeline(classifier_name)
    pipe_orig.fit(X_train_orig, y_train)
    pred_orig = pipe_orig.predict(X_test_orig).tolist()
    metrics_orig = compute_evaluation_metrics(y_test, pred_orig, labels=labels)

    pipe_norm = _build_pipeline(classifier_name)
    pipe_norm.fit(X_train_norm, y_train)
    pred_norm = pipe_norm.predict(X_test_norm).tolist()
    metrics_norm = compute_evaluation_metrics(y_test, pred_norm, labels=labels)

    return {
        "task": task_name,
        "dataset": dataset_name,
        "classifier": classifier_name,
        "train_samples": len(raw_train),
        "test_samples": len(raw_test),
        "train_texts_modified_by_normalization": train_mod,
        "test_texts_modified_by_normalization": test_mod,
        "original": metrics_orig,
        "normalized": metrics_norm,
        "delta": {
            "accuracy": round(metrics_norm["accuracy"] - metrics_orig["accuracy"], 4),
            "precision_macro": round(
                metrics_norm["precision_macro"] - metrics_orig["precision_macro"], 4
            ),
            "recall_macro": round(
                metrics_norm["recall_macro"] - metrics_orig["recall_macro"], 4
            ),
            "f1_macro": round(metrics_norm["f1_macro"] - metrics_orig["f1_macro"], 4),
        },
    }


def run_normalization_ablation_experiment(save: bool = True) -> Dict[str, Any]:
    """
    Run controlled Original vs. Normalized Kanglish experiments on
    DravidianCodeMix Sentiment and Offensive datasets.
    """
    sent_train_df = pd.concat(
        [
            _load_dravidian_sentiment_csv(DRAVIDIAN_DIR / "kannada_sentiment_train.csv"),
            _load_dravidian_sentiment_csv(DRAVIDIAN_DIR / "kannada_sentiment_dev.csv"),
        ],
        ignore_index=True,
    )
    sent_test_df = _load_dravidian_sentiment_csv(DRAVIDIAN_DIR / "kannada_sentiment_test.csv")

    tox_train_df = pd.concat(
        [
            _load_dravidian_offensive_csv(DRAVIDIAN_DIR / "kannada_offensive_train.csv"),
            _load_dravidian_offensive_csv(DRAVIDIAN_DIR / "kannada_offensive_dev.csv"),
        ],
        ignore_index=True,
    )
    tox_test_df = _load_dravidian_offensive_csv(DRAVIDIAN_DIR / "kannada_offensive_test.csv")

    results = [
        _run_pair(
            task_name="Sentiment Analysis (LogReg)",
            dataset_name="DravidianCodeMix Kannada Sentiment",
            raw_train=sent_train_df["text"].astype(str).tolist(),
            y_train=sent_train_df["label"].tolist(),
            raw_test=sent_test_df["text"].astype(str).tolist(),
            y_test=sent_test_df["label"].tolist(),
            labels=["Positive", "Negative", "Neutral"],
            classifier_name="LogisticRegression",
        ),
        _run_pair(
            task_name="Sentiment Analysis (LinearSVC)",
            dataset_name="DravidianCodeMix Kannada Sentiment",
            raw_train=sent_train_df["text"].astype(str).tolist(),
            y_train=sent_train_df["label"].tolist(),
            raw_test=sent_test_df["text"].astype(str).tolist(),
            y_test=sent_test_df["label"].tolist(),
            labels=["Positive", "Negative", "Neutral"],
            classifier_name="LinearSVC",
        ),
        _run_pair(
            task_name="Toxicity Detection (LogReg)",
            dataset_name="DravidianCodeMix Kannada Offensive",
            raw_train=tox_train_df["text"].astype(str).tolist(),
            y_train=tox_train_df["label"].tolist(),
            raw_test=tox_test_df["text"].astype(str).tolist(),
            y_test=tox_test_df["label"].tolist(),
            labels=[
                "Non-toxic language",
                "Offensive language",
                "Abusive language",
                "Toxic language",
            ],
            classifier_name="LogisticRegression",
        ),
    ]

    payload: Dict[str, Any] = {
        "research_question": (
            "Does Kanglish text normalization improve downstream NLP performance on "
            "Romanized Kannada-English code-mixed text?"
        ),
        "experiments": results,
    }
    if save:
        with EXPERIMENT_PATH.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
    return payload


def load_normalization_experiment() -> Dict[str, Any] | None:
    if not EXPERIMENT_PATH.exists():
        return None
    with EXPERIMENT_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_normalization_examples(task_name: str, limit: int = 10) -> pd.DataFrame:
    """Return held-out text examples in original and normalized form for inspection."""
    if task_name.startswith("Sentiment"):
        test_df = _load_dravidian_sentiment_csv(DRAVIDIAN_DIR / "kannada_sentiment_test.csv")
    elif task_name.startswith("Toxicity"):
        test_df = _load_dravidian_offensive_csv(DRAVIDIAN_DIR / "kannada_offensive_test.csv")
    else:
        raise ValueError(f"Unsupported normalization experiment task: {task_name}")
    examples = test_df.loc[:, ["text", "label"]].head(max(0, limit)).copy()
    examples["normalized_text"] = examples["text"].map(
        lambda text: normalize_kanglish(str(text)).normalized_text
    )
    return examples.rename(columns={
        "text": "original_text",
        "label": "gold_label",
    })[["gold_label", "original_text", "normalized_text"]]


if __name__ == "__main__":
    report = run_normalization_ablation_experiment(save=True)
    for exp in report["experiments"]:
        print(
            f"{exp['task']} | Orig Acc={exp['original']['accuracy']:.4f}, "
            f"Norm Acc={exp['normalized']['accuracy']:.4f}, "
            f"Delta Acc={exp['delta']['accuracy']:+.4f} | "
            f"Orig F1={exp['original']['f1_macro']:.4f}, "
            f"Norm F1={exp['normalized']['f1_macro']:.4f}, "
            f"Delta F1={exp['delta']['f1_macro']:+.4f}"
        )
