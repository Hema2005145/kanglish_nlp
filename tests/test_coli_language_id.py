from __future__ import annotations

import json

from nlp.coli_language_id import (
    MODEL_PATH,
    TAG_TO_LABEL,
    load_language_model,
    predict_sentence_words,
    predict_words,
)
from nlp.train_coli_language_id import (
    METRICS_PATH,
    prepare_official_splits,
)


def test_official_corpus_schema_labels_and_leakage_filter() -> None:
    train, test, cleaning = prepare_official_splits()
    assert set(train.columns) == {"word", "tag"}
    assert set(test.columns) == {"word", "tag"}
    assert set(train["tag"]) == set(TAG_TO_LABEL)
    assert set(test["tag"]) == set(TAG_TO_LABEL)
    assert not set(train["word"]) & set(test["word"])
    assert cleaning["overlapping_train_words_removed"] > 0
    assert cleaning["conflicting_train_words_removed"] > 0
    assert len(train) > 10_000
    assert len(test) > 4_000


def test_saved_model_loads_and_predicts_six_class_labels() -> None:
    load_language_model.cache_clear()
    bundle = load_language_model(str(MODEL_PATH))
    assert bundle is not None
    predictions = predict_words(["Nanage", "machine", "learning", "explain", "madi"], bundle)
    assert [item["token"] for item in predictions] == [
        "Nanage", "machine", "learning", "explain", "madi"
    ]
    assert all(item["tag"] in TAG_TO_LABEL for item in predictions)
    sentence_predictions = predict_sentence_words("Nanage machine learning explain madi")
    assert len(sentence_predictions) == 5


def test_held_out_metrics_are_saved_with_per_class_scores() -> None:
    report = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    assert report["dataset"] == "CoLI-Kanglish@ICON2022"
    assert report["source_schema"] == ["word", "tag"]
    assert report["split_cleaning"]["train_test_word_overlap_after_filtering"] == 0
    ablation = report["normalization_ablation_logistic_regression"]
    assert sum(map(sum, ablation["original"]["confusion_matrix"])) == report["split_cleaning"]["test_samples"]
    assert sum(map(sum, ablation["normalized"]["confusion_matrix"])) == report["split_cleaning"]["test_samples"]
    assert ablation["changed_test_words"] > 0
    for model in report["models"].values():
        assert 0 <= model["accuracy"] <= 1
        assert 0 <= model["f1_macro"] <= 1
        assert set(model["per_class"]) == set(TAG_TO_LABEL)
        assert all("f1" in values for values in model["per_class"].values())

