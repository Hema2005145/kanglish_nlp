"""
model_training.py
-----------------
Data loading, preprocessing, model training, evaluation, and serialization
for Sentiment Analysis, Toxicity Detection, and Emotion Detection.

Datasets used:
1. DravidianCodeMix (Chakravarthi et al., 2022) - Kannada-English Sentiment
   and Offensive Language Identification (real human-annotated benchmark).
2. kannada_english_emotion_demo.csv - Curated demonstration dataset for
   6-class Emotion Detection (Happiness, Sadness, Anger, Fear, Excitement, Neutral).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

from evaluation import compute_evaluation_metrics
from evaluation.metrics import add_error_analysis
from preprocessing import preprocess_for_model

BASE_DIR = Path(__file__).resolve().parent
DRAVIDIAN_DIR = BASE_DIR / "dataset" / "dravidian_codemix" / "DravidianCodeMix"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def build_text_classifier_pipeline(class_weight: str | None = "balanced") -> Pipeline:
    """
    Build a lightweight, high-performing TF-IDF (word + char_wb n-grams) +
    LogisticRegression pipeline suitable for Romanized & Kannada Unicode text.
    """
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
    clf = LogisticRegression(
        max_iter=1000,
        C=2.0,
        class_weight=class_weight,
        random_state=42,
    )
    return Pipeline([("features", features), ("clf", clf)])


def _load_dravidian_sentiment_csv(path: Path) -> pd.DataFrame:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.rstrip(";").rsplit(";", 1)
            if len(parts) == 2:
                rows.append((parts[0].strip(), parts[1].strip()))
    df = pd.DataFrame(rows, columns=["text", "original_label"])
    # Exclude 'not-Kannada' so the model focuses on Kannada & Kan-Eng code-mixed text
    df = df[df["original_label"] != "not-Kannada"].copy()
    label_map = {
        "Positive": "Positive",
        "Negative": "Negative",
        "Mixed_feelings": "Neutral",
        "unknown_state": "Neutral",
    }
    df["label"] = df["original_label"].map(label_map)
    df = df.dropna(subset=["text", "label"]).reset_index(drop=True)
    return df


def _load_dravidian_offensive_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["text", "original_label"],
        quoting=3,
        on_bad_lines="skip",
    )
    df = df[df["original_label"] != "not-Kannada"].copy()
    label_map = {
        "Not_offensive": "Non-toxic language",
        "Offensive_Untargetede": "Offensive language",
        "Offensive_Targeted_Insult_Individual": "Abusive language",
        "Offensive_Targeted_Insult_Group": "Toxic language",
        "Offensive_Targeted_Insult_Other": "Toxic language",
    }
    df["label"] = df["original_label"].map(label_map)
    df = df.dropna(subset=["text", "label"]).reset_index(drop=True)
    return df


def train_sentiment_model() -> Dict[str, Any]:
    """Train and evaluate the Sentiment Analysis model on DravidianCodeMix."""
    train_df = pd.concat(
        [
            _load_dravidian_sentiment_csv(DRAVIDIAN_DIR / "kannada_sentiment_train.csv"),
            _load_dravidian_sentiment_csv(DRAVIDIAN_DIR / "kannada_sentiment_dev.csv"),
        ],
        ignore_index=True,
    )
    test_df = _load_dravidian_sentiment_csv(DRAVIDIAN_DIR / "kannada_sentiment_test.csv")

    X_train = train_df["text"].astype(str).map(preprocess_for_model).tolist()
    y_train = train_df["label"].tolist()
    X_test = test_df["text"].astype(str).map(preprocess_for_model).tolist()
    y_test = test_df["label"].tolist()

    pipeline = build_text_classifier_pipeline(class_weight=None)
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test).tolist()

    labels = ["Happiness", "Sadness", "Anger", "Fear", "Excitement", "Neutral"]

    labels = ["Positive", "Negative", "Neutral"]
    metrics = compute_evaluation_metrics(y_test, y_pred, labels=labels)
    metrics.update(
        {
            "task": "Sentiment Analysis",
            "dataset_name": "DravidianCodeMix (Kannada-English Sentiment)",
            "is_demo_dataset": False,
            "model_type": "TF-IDF (Word 1-2 + Char 3-5) + LogisticRegression",
            "train_samples": len(X_train),
            "test_samples": len(X_test),
            "train_distribution": train_df["label"].value_counts().to_dict(),
            "test_distribution": test_df["label"].value_counts().to_dict(),
        }
    )

    joblib.dump(pipeline, MODELS_DIR / "sentiment_model.joblib")
    with (MODELS_DIR / "sentiment_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return metrics


def train_toxicity_model() -> Dict[str, Any]:
    """Train and evaluate the Toxicity Detection model on DravidianCodeMix."""
    train_df = pd.concat(
        [
            _load_dravidian_offensive_csv(DRAVIDIAN_DIR / "kannada_offensive_train.csv"),
            _load_dravidian_offensive_csv(DRAVIDIAN_DIR / "kannada_offensive_dev.csv"),
        ],
        ignore_index=True,
    )
    test_df = _load_dravidian_offensive_csv(DRAVIDIAN_DIR / "kannada_offensive_test.csv")

    X_train = train_df["text"].astype(str).map(preprocess_for_model).tolist()
    y_train = train_df["label"].tolist()
    X_test = test_df["text"].astype(str).map(preprocess_for_model).tolist()
    y_test = test_df["label"].tolist()

    pipeline = build_text_classifier_pipeline(class_weight=None)
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test).tolist()

    labels = [
        "Non-toxic language",
        "Offensive language",
        "Abusive language",
        "Toxic language",
    ]
    metrics = compute_evaluation_metrics(y_test, y_pred, labels=labels)
    metrics.update(
        {
            "task": "Toxic Comment Detection",
            "dataset_name": "DravidianCodeMix (Kannada-English Offensive)",
            "is_demo_dataset": False,
            "model_type": "TF-IDF (Word 1-2 + Char 3-5) + LogisticRegression",
            "train_samples": len(X_train),
            "test_samples": len(X_test),
            "train_distribution": train_df["label"].value_counts().to_dict(),
            "test_distribution": test_df["label"].value_counts().to_dict(),
        }
    )

    joblib.dump(pipeline, MODELS_DIR / "toxicity_model.joblib")
    with (MODELS_DIR / "toxicity_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return metrics


def train_emotion_model() -> Dict[str, Any]:
    """Train and evaluate the Emotion Detection model on the curated demonstration dataset."""
    demo_path = BASE_DIR / "dataset" / "kannada_english_emotion_demo.csv"
    df = pd.read_csv(demo_path)
    df = df.dropna(subset=["text", "emotion"]).reset_index(drop=True)

    duplicate_text_count = int(df["text"].duplicated().sum())
    normalized_duplicate_count = int(
        df["text"].astype(str).str.strip().str.casefold().duplicated().sum()
    )

    X = df["text"].astype(str).map(preprocess_for_model).tolist()
    y = df["emotion"].astype(str).tolist()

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
    test_texts = [str(df.iloc[index]["text"]) for index in test_indices]

    pipeline = build_text_classifier_pipeline(class_weight=None)
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test).tolist()

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_validate(
        build_text_classifier_pipeline(class_weight=None),
        X,
        y,
        cv=cv,
        scoring={"accuracy": "accuracy", "f1_macro": "f1_macro"},
        n_jobs=1,
    )
    labels = ["Happiness", "Sadness", "Anger", "Fear", "Excitement", "Neutral"]
    majority = DummyClassifier(strategy="most_frequent")
    majority.fit(X_train, y_train)
    majority_pred = majority.predict(X_test).tolist()
    majority_metrics = compute_evaluation_metrics(y_test, majority_pred, labels=labels)
    metrics = compute_evaluation_metrics(y_test, y_pred, labels=labels)
    metrics.update(
        {
            "task": "Emotion Detection",
            "dataset_name": "Curated Kannada-English Emotion Demonstration Dataset",
            "is_demo_dataset": True,
            "model_type": "TF-IDF (Word 1-2 + Char 3-5) + LogisticRegression",
            "train_samples": len(X_train),
            "test_samples": len(X_test),
            "train_distribution": pd.Series(y_train).value_counts().to_dict(),
            "test_distribution": pd.Series(y_test).value_counts().to_dict(),
            "duplicate_text_count": duplicate_text_count,
            "normalized_duplicate_count": normalized_duplicate_count,
            "train_test_exact_overlap_count": len(set(X_train).intersection(X_test)),
            "majority_baseline": {
                "accuracy": majority_metrics["accuracy"],
                "macro_f1": majority_metrics["f1_macro"],
            },
            "cross_validation": {
                "folds": 5,
                "accuracy_mean": round(float(cv_scores["test_accuracy"].mean()), 4),
                "accuracy_std": round(float(cv_scores["test_accuracy"].std()), 4),
                "f1_macro_mean": round(float(cv_scores["test_f1_macro"].mean()), 4),
                "f1_macro_std": round(float(cv_scores["test_f1_macro"].std()), 4),
            },
        }
    )

    add_error_analysis(
        y_test,
        y_pred,
        test_texts,
        MODELS_DIR / "emotion_error_analysis.csv",
    )

    joblib.dump(pipeline, MODELS_DIR / "emotion_model.joblib")
    with (MODELS_DIR / "emotion_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return metrics


def train_custom_csv_model(
    df: pd.DataFrame,
    text_col: str,
    label_col: str,
    task_name: str,
    test_size: float = 0.2,
) -> Tuple[Pipeline, Dict[str, Any]]:
    """Train and evaluate a model on a user-uploaded CSV dataset."""
    clean_df = df[[text_col, label_col]].dropna().copy()
    clean_df[text_col] = clean_df[text_col].astype(str)
    clean_df[label_col] = clean_df[label_col].astype(str)
    clean_df = clean_df[clean_df[text_col].str.strip() != ""]

    if len(clean_df) < 20:
        raise ValueError("Uploaded dataset must contain at least 20 valid rows.")
    if clean_df[label_col].nunique() < 2:
        raise ValueError("Uploaded dataset must contain at least 2 distinct classes.")

    X = clean_df[text_col].map(preprocess_for_model).tolist()
    y = clean_df[label_col].tolist()

    min_class_count = clean_df[label_col].value_counts().min()
    stratify_y = y if min_class_count >= 2 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=stratify_y
    )

    pipeline = build_text_classifier_pipeline(class_weight=None)
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test).tolist()

    labels = sorted(clean_df[label_col].unique().tolist())
    metrics = compute_evaluation_metrics(y_test, y_pred, labels=labels)
    metrics.update(
        {
            "task": task_name,
            "dataset_name": "User Uploaded CSV Dataset",
            "is_demo_dataset": False,
            "model_type": "TF-IDF (Word 1-2 + Char 3-5) + LogisticRegression",
            "train_samples": len(X_train),
            "test_samples": len(X_test),
        }
    )
    return pipeline, metrics


def train_all_models() -> Dict[str, Dict[str, Any]]:
    """Train and save all three models and return their evaluation metrics."""
    print("Training Sentiment Analysis model (DravidianCodeMix)...")
    sent_metrics = train_sentiment_model()
    print(f"  -> Accuracy: {sent_metrics['accuracy']:.4f}, Macro F1: {sent_metrics['f1_macro']:.4f}")

    print("Training Toxicity Detection model (DravidianCodeMix)...")
    tox_metrics = train_toxicity_model()
    print(f"  -> Accuracy: {tox_metrics['accuracy']:.4f}, Macro F1: {tox_metrics['f1_macro']:.4f}")

    print("Training Emotion Detection model (Demonstration Dataset)...")
    emo_metrics = train_emotion_model()
    print(f"  -> Accuracy: {emo_metrics['accuracy']:.4f}, Macro F1: {emo_metrics['f1_macro']:.4f}")

    return {
        "sentiment": sent_metrics,
        "toxicity": tox_metrics,
        "emotion": emo_metrics,
    }


if __name__ == "__main__":
    train_all_models()
