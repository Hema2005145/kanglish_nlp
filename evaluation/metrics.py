"""
evaluation/metrics.py
---------------------
Model evaluation utilities: accuracy, precision, recall, F1-score,
confusion matrix, classification report, model comparison, and Plotly charts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def compute_evaluation_metrics(
    y_true: List[str],
    y_pred: List[str],
    labels: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Compute genuine classification metrics, confusion matrix, and report."""
    if labels is None:
        labels = sorted(list(set(y_true) | set(y_pred)))

    acc = float(accuracy_score(y_true, y_pred))
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    report_dict = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    report_text = classification_report(
        y_true, y_pred, labels=labels, zero_division=0
    )
    n_samples = len(y_true)
    accuracy_interval = None
    if n_samples:
        # Wilson score interval is more reliable for held-out accuracy than a normal approximation.
        z = 1.96
        center = (acc + z * z / (2 * n_samples)) / (1 + z * z / n_samples)
        margin = (
            z
            * ((acc * (1 - acc) / n_samples) + (z * z / (4 * n_samples * n_samples))) ** 0.5
            / (1 + z * z / n_samples)
        )
        accuracy_interval = [
            round(max(0.0, center - margin), 4),
            round(min(1.0, center + margin), 4),
        ]

    return {
        "labels": labels,
        "accuracy": round(acc, 4),
        "accuracy_95ci": accuracy_interval,
        "precision_macro": round(float(p_macro), 4),
        "recall_macro": round(float(r_macro), 4),
        "f1_macro": round(float(f1_macro), 4),
        "precision_weighted": round(float(p_weighted), 4),
        "recall_weighted": round(float(r_weighted), 4),
        "f1_weighted": round(float(f1_weighted), 4),
        "confusion_matrix": cm.tolist(),
        "classification_report_dict": report_dict,
        "classification_report_text": report_text,
    }


def load_saved_metrics(metrics_path: str | Path) -> Optional[Dict[str, Any]]:
    """Load saved JSON evaluation metrics if present."""
    p = Path(metrics_path)
    if not p.exists():
        return None
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def plot_confusion_matrix(
    cm: List[List[int]],
    labels: List[str],
    title: str = "Confusion Matrix",
) -> go.Figure:
    """Create an interactive Plotly confusion matrix heatmap."""
    z = np.array(cm)
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=labels,
            y=labels,
            colorscale="Blues",
            text=z,
            texttemplate="%{text}",
            textfont={"size": 13},
            hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Predicted Label",
        yaxis_title="Actual Label",
        yaxis=dict(autorange="reversed"),
        height=420,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def load_all_model_metrics() -> Dict[str, Dict[str, Any]]:
    """Load all available saved model evaluation reports from models/."""
    report_files = {
        "Sentiment Analysis": MODELS_DIR / "sentiment_metrics.json",
        "Toxicity Detection": MODELS_DIR / "toxicity_metrics.json",
        "Emotion Detection": MODELS_DIR / "emotion_metrics.json",
    }
    loaded: Dict[str, Dict[str, Any]] = {}
    for name, path in report_files.items():
        data = load_saved_metrics(path)
        if data is not None:
            loaded[name] = data
    return loaded


def build_model_comparison_table(all_metrics: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    """Create a comparison DataFrame across all evaluated models."""
    rows: List[Dict[str, Any]] = []
    for name, m in all_metrics.items():
        rows.append(
            {
                "Task": name,
                "Dataset": m.get("dataset_name", "Unknown"),
                "Demo Data?": "Yes" if m.get("is_demo_dataset") else "No (Benchmark)",
                "Train Samples": m.get("train_samples", 0),
                "Test Samples": m.get("test_samples", 0),
                "Accuracy": m.get("accuracy", 0.0),
                "Macro Precision": m.get("precision_macro", 0.0),
                "Macro Recall": m.get("recall_macro", 0.0),
                "Macro F1": m.get("f1_macro", 0.0),
            }
        )
    return pd.DataFrame(rows)


def add_error_analysis(
    y_true: List[str],
    y_pred: List[str],
    texts: List[str],
    output_path: str | Path,
    limit: int = 100,
) -> pd.DataFrame:
    """Create a reproducible table of misclassified examples for manual review."""
    if not (len(y_true) == len(y_pred) == len(texts)):
        raise ValueError("Text, gold label, and prediction lists must have the same length.")
    rows = [
        {
            "text": text,
            "gold_label": gold,
            "predicted_label": pred,
        }
        for text, gold, pred in zip(texts, y_true, y_pred)
        if gold != pred
    ]
    frame = pd.DataFrame(rows)
    if frame.empty:
        frame = pd.DataFrame(columns=["text", "gold_label", "predicted_label"])
    frame.head(limit).to_csv(output_path, index=False)
    return frame
