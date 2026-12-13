"""Train and evaluate word-level CoLI-Kanglish baselines on official splits."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from evaluation.metrics import compute_evaluation_metrics
from nlp.coli_language_id import MODEL_PATH, TAG_TO_LABEL, normalize_training_word
from nlp.normalization import normalize_kanglish

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset" / "coli_kanglish"
METRICS_PATH = PROJECT_ROOT / "models" / "coli_kanglish_language_id_metrics.json"
SVM_MODEL_PATH = PROJECT_ROOT / "models" / "coli_kanglish_language_id_svm.joblib"
EXPECTED_TAGS = set(TAG_TO_LABEL)


def load_split(path: str | Path) -> pd.DataFrame:
    """Load the published word/tag schema and fail loudly on unexpected labels."""
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if set(frame.columns) != {"word", "tag"}:
        raise ValueError(
            f"{path} must contain exactly the official 'word' and 'tag' columns; "
            f"found {list(frame.columns)!r}"
        )
    frame = frame[["word", "tag"]].copy()
    frame["word"] = frame["word"].map(normalize_training_word)
    frame["tag"] = frame["tag"].str.strip()
    frame = frame[(frame["word"] != "") & (frame["tag"] != "")]
    invalid = sorted(set(frame["tag"]) - EXPECTED_TAGS)
    if invalid:
        raise ValueError(f"Unexpected CoLI tag(s): {invalid!r}")
    return frame.reset_index(drop=True)


def prepare_official_splits(
    train_path: str | Path = DATASET_DIR / "train.csv",
    test_path: str | Path = DATASET_DIR / "test.csv",
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, int]]:
    """Clean duplicates/conflicts and remove train spellings that occur in test."""
    raw_train = load_split(train_path)
    raw_test = load_split(test_path)
    train_rows_before = len(raw_train)
    test_rows_before = len(raw_test)

    # Exact duplicate annotations add no independent evidence.
    train = raw_train.drop_duplicates(["word", "tag"]).copy()
    test = raw_test.drop_duplicates(["word", "tag"]).copy()
    train_exact_duplicates = train_rows_before - len(train)
    test_exact_duplicates = test_rows_before - len(test)

    # A spelling with conflicting train labels has no single gold class. Exclude it.
    train_conflicts = train.groupby("word")["tag"].nunique()
    conflicting_words = set(train_conflicts[train_conflicts > 1].index)
    train = train[~train["word"].isin(conflicting_words)].copy()

    # Official files share some tokens. To ensure a genuinely token-disjoint test,
    # remove every training spelling present in the official labeled test split.
    test_words = set(test["word"])
    overlap_words = set(train["word"]) & test_words
    train = train[~train["word"].isin(overlap_words)].copy()
    train = train.drop_duplicates("word")

    if set(test["tag"]) != EXPECTED_TAGS:
        raise ValueError(
            f"Held-out test split must include all six tags; got {sorted(set(test['tag']))!r}"
        )
    if set(train["tag"]) != EXPECTED_TAGS:
        raise ValueError(
            f"Filtered training split must include all six tags; got {sorted(set(train['tag']))!r}"
        )
    if set(train["word"]) & set(test["word"]):
        raise AssertionError("Train/test token overlap remains after leakage filtering.")

    counts = {
        "train_rows_before_filtering": train_rows_before,
        "test_rows_before_filtering": test_rows_before,
        "train_exact_duplicates_removed": train_exact_duplicates,
        "test_exact_duplicates_removed": test_exact_duplicates,
        "conflicting_train_words_removed": len(conflicting_words),
        "overlapping_train_words_removed": len(overlap_words),
        "train_samples": len(train),
        "test_samples": len(test),
        "train_test_word_overlap_after_filtering": 0,
    }
    return train.reset_index(drop=True), test.reset_index(drop=True), counts


def _make_pipeline(classifier: str) -> Pipeline:
    if classifier == "logistic_regression":
        estimator = LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            C=2.0,
            random_state=42,
        )
    elif classifier == "linear_svc":
        estimator = LinearSVC(class_weight="balanced", C=1.0, random_state=42)
    else:
        raise ValueError(f"Unsupported classifier: {classifier}")
    return Pipeline(
        [
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(2, 5),
                    min_df=1,
                    max_features=50000,
                    sublinear_tf=True,
                    lowercase=False,
                    dtype=np.float32,
                ),
            ),
            ("classifier", estimator),
        ]
    )


def _evaluate(
    classifier_name: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> Tuple[Pipeline, Dict[str, Any]]:
    pipeline = _make_pipeline(classifier_name)
    pipeline.fit(train["word"].tolist(), train["tag"].tolist())
    predicted = pipeline.predict(test["word"].tolist()).tolist()
    tags = [tag for tag in TAG_TO_LABEL if tag in set(test["tag"])]
    metrics = compute_evaluation_metrics(test["tag"].tolist(), predicted, labels=tags)
    report = classification_report(
        test["tag"].tolist(),
        predicted,
        labels=tags,
        output_dict=True,
        zero_division=0,
    )
    per_class = {
        tag: {
            "label": TAG_TO_LABEL[tag],
            "precision": round(float(report[tag]["precision"]), 4),
            "recall": round(float(report[tag]["recall"]), 4),
            "f1": round(float(report[tag]["f1-score"]), 4),
            "support": int(report[tag]["support"]),
        }
        for tag in tags
    }
    metrics["per_class"] = per_class
    metrics["classifier"] = classifier_name
    return pipeline, metrics


def _evaluate_normalization_ablation(
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> Dict[str, Any]:
    """Fit separate original/normalized pipelines on the same official partitions."""
    def normalize_words(words):
        return [normalize_training_word(normalize_kanglish(word).normalized_text) for word in words]

    train_original = train["word"].tolist()
    test_original = test["word"].tolist()
    train_normalized = normalize_words(train_original)
    test_normalized = normalize_words(test_original)
    labels = [tag for tag in TAG_TO_LABEL if tag in set(test["tag"])]
    outputs: Dict[str, Any] = {}

    for condition, x_train, x_test in (
        ("original", train_original, test_original),
        ("normalized", train_normalized, test_normalized),
    ):
        pipeline = _make_pipeline("logistic_regression")
        pipeline.fit(x_train, train["tag"].tolist())
        predicted = pipeline.predict(x_test).tolist()
        metrics = compute_evaluation_metrics(test["tag"].tolist(), predicted, labels=labels)
        metrics["per_class"] = {
            tag: {
                "label": TAG_TO_LABEL[tag],
                "f1": round(float(classification_report(
                    test["tag"].tolist(), predicted, labels=labels,
                    output_dict=True, zero_division=0,
                )[tag]["f1-score"]), 4),
            }
            for tag in labels
        }
        outputs[condition] = metrics

    outputs["changed_train_words"] = sum(a != b for a, b in zip(train_original, train_normalized))
    outputs["changed_test_words"] = sum(a != b for a, b in zip(test_original, test_normalized))
    outputs["delta"] = {
        "accuracy": round(outputs["normalized"]["accuracy"] - outputs["original"]["accuracy"], 4),
        "macro_f1": round(outputs["normalized"]["f1_macro"] - outputs["original"]["f1_macro"], 4),
    }
    return outputs


def train_and_evaluate(
    train_path: str | Path = DATASET_DIR / "train.csv",
    test_path: str | Path = DATASET_DIR / "test.csv",
    compare_svm: bool = True,
) -> Dict[str, Any]:
    train, test, cleaning = prepare_official_splits(train_path, test_path)
    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    lr_model, lr_metrics = _evaluate("logistic_regression", train, test)
    model_version = "coli-kanglish-char-tfidf-logreg-v1"
    data_digest = hashlib.sha256(
        (Path(train_path).read_bytes() + Path(test_path).read_bytes())
    ).hexdigest()
    lr_bundle = {
        "pipeline": lr_model,
        "model_version": model_version,
        "classifier": "LogisticRegression",
        "tag_to_label": TAG_TO_LABEL,
        "training_samples": len(train),
        "dataset_sha256": data_digest,
    }
    joblib.dump(lr_bundle, MODEL_PATH)

    comparisons: Dict[str, Any] = {"logistic_regression": lr_metrics}
    if compare_svm:
        svm_model, svm_metrics = _evaluate("linear_svc", train, test)
        joblib.dump(
            {
                "pipeline": svm_model,
                "model_version": "coli-kanglish-char-tfidf-linearsvc-v1",
                "classifier": "LinearSVC",
                "tag_to_label": TAG_TO_LABEL,
                "training_samples": len(train),
                "dataset_sha256": data_digest,
            },
            SVM_MODEL_PATH,
        )
        comparisons["linear_svc"] = svm_metrics
    normalization_ablation = _evaluate_normalization_ablation(train, test)

    payload = {
        "dataset": "CoLI-Kanglish@ICON2022",
        "source": "https://sites.google.com/view/kanglishicon2022/dataset",
        "source_schema": ["word", "tag"],
        "tag_to_label": TAG_TO_LABEL,
        "features": "character TF-IDF char_wb n-grams (2-5)",
        "production_model": "logistic_regression",
        "model_version": model_version,
        "dataset_sha256": data_digest,
        "split_cleaning": cleaning,
        "train_class_distribution": {
            tag: int(count) for tag, count in train["tag"].value_counts().items()
        },
        "test_class_distribution": {
            tag: int(count) for tag, count in test["tag"].value_counts().items()
        },
        "models": comparisons,
        "normalization_ablation_logistic_regression": normalization_ablation,
    }
    METRICS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=DATASET_DIR / "train.csv")
    parser.add_argument("--test", type=Path, default=DATASET_DIR / "test.csv")
    parser.add_argument("--no-svm", action="store_true", help="Train only Logistic Regression.")
    args = parser.parse_args()
    report = train_and_evaluate(args.train, args.test, compare_svm=not args.no_svm)
    for name, metrics in report["models"].items():
        print(
            f"{name}: accuracy={metrics['accuracy']:.4f}, "
            f"macro_f1={metrics['f1_macro']:.4f}, "
            f"weighted_f1={metrics['f1_weighted']:.4f}"
        )
    print(f"Saved model: {MODEL_PATH}")
    print(f"Saved metrics: {METRICS_PATH}")
    print(f"Leakage filtering: {report['split_cleaning']}")


if __name__ == "__main__":
    main()
