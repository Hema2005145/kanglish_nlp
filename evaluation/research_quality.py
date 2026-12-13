"""Research-quality audits and cross-validation for saved datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

from evaluation.metrics import add_error_analysis, compute_evaluation_metrics
from model_training import (
    DRAVIDIAN_DIR,
    MODELS_DIR,
    _load_dravidian_offensive_csv,
    _load_dravidian_sentiment_csv,
    build_text_classifier_pipeline,
)
from preprocessing import preprocess_for_model

REPORT_PATH = MODELS_DIR / "research_quality_report.json"


def _majority_metrics(X_train: list[str], y_train: list[str], X_test: list[str], y_test: list[str], labels: list[str]) -> dict[str, float]:
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)
    metrics = compute_evaluation_metrics(y_test, baseline.predict(X_test).tolist(), labels)
    return {"accuracy": metrics["accuracy"], "macro_f1": metrics["f1_macro"]}


def audit_dataset(
    name: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, Any]:
    train_text = set(train_df["text"].astype(str).str.strip().str.casefold())
    test_text = set(test_df["text"].astype(str).str.strip().str.casefold())
    overlap = sorted(train_text.intersection(test_text))
    return {
        "name": name,
        "train_samples": len(train_df),
        "test_samples": len(test_df),
        "train_class_distribution": train_df["label"].value_counts().to_dict(),
        "test_class_distribution": test_df["label"].value_counts().to_dict(),
        "train_test_exact_overlap_count": len(overlap),
        "train_test_overlap_examples": overlap[:20],
        "train_duplicate_count": int(train_df["text"].duplicated().sum()),
        "test_duplicate_count": int(test_df["text"].duplicated().sum()),
    }


def cross_validate_dataset(
    name: str,
    df: pd.DataFrame,
    text_column: str,
    label_column: str,
    labels: list[str],
    folds: int = 5,
) -> dict[str, Any]:
    X = df[text_column].astype(str).map(preprocess_for_model).tolist()
    y = df[label_column].astype(str).tolist()
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    scores = cross_validate(
        build_text_classifier_pipeline(class_weight=None),
        X,
        y,
        cv=cv,
        scoring={"accuracy": "accuracy", "f1_macro": "f1_macro"},
        n_jobs=1,
    )
    train_indices, test_indices = train_test_split(
        list(range(len(df))),
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
    X_train = [X[index] for index in train_indices]
    X_test = [X[index] for index in test_indices]
    y_train = [y[index] for index in train_indices]
    y_test = [y[index] for index in test_indices]
    pipeline = build_text_classifier_pipeline(class_weight=None)
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test).tolist()
    majority = _majority_metrics(X_train, y_train, X_test, y_test, labels)
    test_texts = [str(df.iloc[index][text_column]) for index in test_indices]
    add_error_analysis(
        y_test,
        y_pred,
        test_texts,
        MODELS_DIR / f"{name.lower().replace(' ', '_')}_error_analysis.csv",
    )
    return {
        "folds": folds,
        "accuracy_mean": round(float(scores["test_accuracy"].mean()), 4),
        "accuracy_std": round(float(scores["test_accuracy"].std()), 4),
        "f1_macro_mean": round(float(scores["test_f1_macro"].mean()), 4),
        "f1_macro_std": round(float(scores["test_f1_macro"].std()), 4),
        "majority_baseline": majority,
    }


def generate_report() -> dict[str, Any]:
    sentiment_train = pd.concat(
        [
            _load_dravidian_sentiment_csv(DRAVIDIAN_DIR / "kannada_sentiment_train.csv"),
            _load_dravidian_sentiment_csv(DRAVIDIAN_DIR / "kannada_sentiment_dev.csv"),
        ],
        ignore_index=True,
    )
    sentiment_test = _load_dravidian_sentiment_csv(DRAVIDIAN_DIR / "kannada_sentiment_test.csv")
    toxicity_train = pd.concat(
        [
            _load_dravidian_offensive_csv(DRAVIDIAN_DIR / "kannada_offensive_train.csv"),
            _load_dravidian_offensive_csv(DRAVIDIAN_DIR / "kannada_offensive_dev.csv"),
        ],
        ignore_index=True,
    )
    toxicity_test = _load_dravidian_offensive_csv(DRAVIDIAN_DIR / "kannada_offensive_test.csv")

    emotion = pd.read_csv(Path(__file__).resolve().parent.parent / "dataset" / "kannada_english_emotion_demo.csv")
    emotion = emotion.rename(columns={"emotion": "label"}).dropna(subset=["text", "label"])

    report = {
        "dataset_audits": [
            audit_dataset("Sentiment", sentiment_train, sentiment_test),
            audit_dataset("Toxicity", toxicity_train, toxicity_test),
            {
                "name": "Emotion Demonstration",
                "train_samples": len(emotion),
                "test_samples": 0,
                "train_class_distribution": emotion["label"].value_counts().to_dict(),
                "test_class_distribution": {},
                "train_test_exact_overlap_count": 0,
                "train_duplicate_count": int(emotion["text"].duplicated().sum()),
                "test_duplicate_count": 0,
                "is_demo_dataset": True,
            },
        ],
        "cross_validation": {
            "Sentiment": cross_validate_dataset(
                "Sentiment",
                sentiment_train,
                "text",
                "label",
                ["Positive", "Negative", "Neutral"],
            ),
            "Toxicity": cross_validate_dataset(
                "Toxicity",
                toxicity_train,
                "text",
                "label",
                ["Non-toxic language", "Offensive language", "Abusive language", "Toxic language"],
            ),
            "Emotion": cross_validate_dataset(
                "Emotion",
                emotion,
                "text",
                "label",
                ["Happiness", "Sadness", "Anger", "Fear", "Excitement", "Neutral"],
            ),
        },
    }
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    result = generate_report()
    print(json.dumps(result, indent=2, ensure_ascii=True))
