"""Evaluation package for KanglishAI."""

from evaluation.metrics import (
    build_model_comparison_table,
    compute_evaluation_metrics,
    load_all_model_metrics,
    load_saved_metrics,
    plot_confusion_matrix,
)

__all__ = [
    "compute_evaluation_metrics",
    "load_saved_metrics",
    "plot_confusion_matrix",
    "load_all_model_metrics",
    "build_model_comparison_table",
]
