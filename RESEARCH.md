# KanglishAI Research Documentation

## Abstract

KanglishAI is a multilingual NLP application for Romanized Kannada, Kannada script,
and Kannada-English code-mixed text. The project combines conservative normalization,
word-level language identification, phrase interpretation, sentiment, emotion,
toxicity, conversational grounding, and controlled downstream evaluation.
Its main research question is whether explicit Kanglish normalization improves
classification on official DravidianCodeMix held-out splits.

## Methodology

### Preprocessing

Text is cleaned while preserving Kannada Unicode, Latin text, numbers, and basic
punctuation. Romanized spelling variants are mapped only through curated rules.
Original text is retained separately from normalized text.

### Features and classifiers

The benchmark models use word 1--2 grams and character 3--5 grams with TF-IDF,
followed by Logistic Regression. Toxicity, sentiment, and language experiments
include held-out and ablation comparisons.

### Evaluation

- Sentiment and toxicity use official train, development, and test partitions.
- CoLI-Kanglish evaluation removes duplicate labels, conflicting training words,
  and train/test spelling overlap.
- Emotion performance is demonstration-only because the curated dataset is not
  an external benchmark.
- Stratifed five-fold cross-validation and majority baselines are reported.
- 95% Wilson confidence intervals are included for held-out accuracy.

## Dataset qualification

DravidianCodeMix and CoLI-Kanglish sources are documented in
`dataset/DATASET_INFO.md`. The emotion dataset is a 240-sentence curated
demonstration corpus; it must not be presented as a standard benchmark.

Native-speaker human evaluation files are currently pending review. No human
agreement or native-speaker accuracy should be claimed until every selected row
has a recorded reviewer and status of `reviewed`.

## Reproducibility

```powershell
python model_training.py
python -m evaluation.research_experiment
python -m evaluation.research_quality
python -m evaluation.native_review
python -m pytest -q
```

Generated reports are stored in `models/`, and error-analysis CSV files identify
held-out misclassifications for manual inspection.

## Limitations

- Romanized Kannada spelling is highly variable.
- Human vocabulary entries are not independent ground truth.
- Emotion labels come from a small demonstration dataset.
- Live weather and news data are not available to the conversational model.
- Provider availability and quotas are controlled by external services.
- Lexicon and rule baselines can classify rare words incorrectly.

## Ethical and safety considerations

The system must not present uncertain facts as verified. Toxicity predictions
are probabilistic and may reflect annotation bias. Generated replies must remain
grounded in the input and explicitly say that live or external facts are unavailable.
