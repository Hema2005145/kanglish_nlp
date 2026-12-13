# KanglishAI

KanglishAI is a Streamlit research application for Romanized Kannada, Kannada script, and Kannada-English code-mixed text. Python NLP modules handle normalization, language identification, sentiment, emotion, toxicity, phrase interpretation, and evaluation. Gemini generates conversational responses; no local large language model is required.

## Architecture

- `app.py`: the three sections: Kanglish Chat, Text Intelligence, and Model Evaluation.
- `chatbot/`: conversation history, grounding/language checks, prompts, and Gemini/Ollama provider clients.
- `chatbot_engine.py`: compatibility facade for older callers; delegates to the same current provider pipeline.
- `nlp/`: explainable spelling normalization, phrase-level interpretation, and analysis orchestration.
- `language_detection.py`: word-level Kannada-script/Romanized Kannada/English/unknown tagging using Unicode checks and a conservative lexicon.
- `model_training.py`, `evaluation/`: TF-IDF word and character n-grams with Logistic Regression, metrics, saved models, and the normalization experiment.
- `nlp/coli_language_id.py`, `nlp/train_coli_language_id.py`: CoLI-Kanglish word-level language ID using character TF-IDF and Logistic Regression, with LinearSVC comparison. Run `python -m nlp.train_coli_language_id` to rebuild; metrics and model files are saved under `models/`.
- `nlp/vocabulary.py`: persistent SQLite vocabulary (`kanglish_vocabulary.sqlite3` in the project root by default), including review status, usage examples, edit history, and JSON/CSV import/export. Set `KANGLISHAI_VOCAB_DB` to choose a different database location.
- `dataset/`: CoLI-Kanglish word/tag training and held-out files, DravidianCodeMix Kannada-English sentiment/offensive language splits, a clearly marked emotion demo dataset, plus native-speaker review templates. See [`dataset/DATASET_INFO.md`](dataset/DATASET_INFO.md) for sources, label mapping, attribution, and review status.

The CoLI dashboard reports test results only after filtering duplicate labels, conflicting training spellings, and any train spelling also found in the official labeled test file. The normalization ablation fits on the cleaned training partition and evaluates on the same token-disjoint test partition. Current vocabulary and seeded human-evaluation examples have not been independently reviewed by a native speaker; CSV review statuses say `needs_native_speaker_review` until that work is completed.

## Technologies

Python, Streamlit, Pandas, NumPy, Scikit-learn, NLTK, Plotly, Joblib, `python-dotenv`, and Google's official `google-genai` Python SDK. The local classifiers use word and character TF-IDF features with Logistic Regression. No large model is trained or downloaded. Hugging Face Transformers/PyTorch are optional and are only needed if the optional toxicity classifier is enabled.

## Install on Windows

From PowerShell in the project directory:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Open `.env` in VS Code and set `GEMINI_API_KEY` to your Google AI Studio key. Keep the key private; `.env` is excluded by `.gitignore`. `KANGLISHAI_PROVIDER` defaults to `gemini`. The default model is `gemini-3.5-flash-lite`; change `KANGLISHAI_MODEL` only to a model available to your Gemini API project. The application reads `.env` from the project root, independently of the current working directory.

Run the application from the project directory:

```powershell
streamlit run app.py
```

Ollama is optional and disabled by default. If you explicitly set `KANGLISHAI_PROVIDER=ollama`, run `pip install ollama`, install Ollama, pull a supported model such as `gemma3:4b`, and start its service. Gemini errors are shown directly; the app does not silently switch providers or generate a fake answer.

## NLP functionality

- Normalization keeps the original sentence and provides a conservative, explainable normalized form; it does not claim full transliteration.
- Language ID returns word-level Kannada script, Romanized Kannada, English, number, or unknown tags. It is a lexicon and rule baseline, not a trained or benchmark-certified classifier.
- Sentiment and offensive-language classifiers are trained on the provided DravidianCodeMix splits. The six-way emotion model uses a small, curated demonstration dataset and must not be treated as a benchmark result.
- Phrase interpretation applies reusable sentence patterns and reports uncertainty for unmatched text. These rules provide context to Gemini and are not chatbot response templates.
- The multilingual Gemini model is a general conversational model guided by prompts; it has not been fine-tuned specifically for Kanglish.
- Unrecognized words trigger a chat clarification. The user's definition is saved to `kanglish_vocabulary.sqlite3` and can be searched or edited in the Vocabulary section. Only lowercase/punctuation normalization is applied to the key; different spellings are kept separate. Definitions are passed to Gemini as contextual hints while the original sentence stays intact.

## Research experiment

The Model Evaluation section runs the question: **Does Kanglish normalization improve downstream classification on Romanized Kannada-English code-mixed text?** It compares cleaned original text with normalized text using the same official train+development and held-out test splits, with word/character TF-IDF features and Logistic Regression (plus a sentiment LinearSVC comparison). It reports measured accuracy, macro precision, macro recall, macro F1, and confusion matrices. No test examples are used for training or vectorizer fitting.

For language identification research, the [CoLI-Kanglish shared-task dataset](https://sites.google.com/view/kanglishicon2022/dataset) provides word-level Roman-script labels for Kannada, English, mixed-language, name, location, and other. Its public landing page points to externally hosted files but does not state a dataset license, so it is not bundled or used for training/evaluation here. The included language identifier is a transparent lexicon/rule baseline with Kannada, English, number, and unknown tags; its outputs are not benchmark scores.

Run the experiment directly from PowerShell:

```powershell
python -m evaluation.research_experiment
```

The output is saved at `models/normalization_experiment.json`. Dataset source and attribution details are in `dataset/DATASET_INFO.md`. A CoLI-Kanglish/DravidianCodeMix-derived corpus is not bundled under a separate CoLI license in this project; use only the included dataset files and check the upstream license before adding other data.

## Evaluation metrics

Saved baseline metrics in `models/*_metrics.json` were produced by the repository's training/evaluation pipeline and are shown with dataset size, train/test class distributions, classification reports, and confusion matrices. Emotion metrics are explicitly identified as demo-data metrics. Run `python model_training.py` to regenerate classifier metrics and serialized models. Use the in-app CSV uploader for a separate labelled dataset; provide text and label columns and retain a held-out test split.

## Tests

Run:

```powershell
python -m pytest -q
```

The suite covers the NLP pipeline, 52 whole-sentence Kanglish regression pairs, saved evaluation data, Gemini SDK request handling with a mocked SDK, provider key handling, and conversation/history guardrails. A live Gemini request is separate from the unit test suite.

For development tooling:

```powershell
pip install -e ".[dev]"
ruff check .
python -m pytest
```

GitHub Actions runs the test suite on Python 3.11, 3.12, and 3.13.

## Known limitations

- Romanized Kannada spellings vary widely. The lexicon and phrase patterns cover common forms, but unknown and ambiguous text must be clarified and language ID can be wrong.
- Sentiment and toxicity labels inherit dataset limitations; the emotion training data is a small demonstration sample.
- Gemini availability, quota, model access, and free-tier terms are controlled by Google and can change. Check current model availability in AI Studio if generation fails.
- The optional Hugging Face toxicity mode downloads a large model and is off by default; it is not needed for normal use or for running the app on an 8 GB laptop.

## Native-speaker review workflow

The project does not claim that its vocabulary or research examples have been reviewed by native speakers until that work is performed.

1. Open `dataset/human_kanglish_eval.csv` and add one approved label or normalized output per row.
2. Set `native_speaker_review_status` to `reviewed` only after a qualified Kannada speaker has checked the row.
3. Record reviewer initials, date, and any disagreement notes in the CSV.
4. Update `dataset/kanglish_normalization_review.csv` with the same review discipline.
5. Re-run `python -m pytest -q` and the evaluation experiment.

Do not use the seeded rows as benchmark ground truth until the review status is `reviewed`.

Validate review progress without claiming completion:

```powershell
python -m evaluation.native_review
```

## Research-quality reports

Generate cross-validation, majority baselines, data-overlap audits, and misclassification
files:

```powershell
python model_training.py
python -m evaluation.research_experiment
python -m evaluation.research_quality
```

The persistent reports are written to `models/research_quality_report.json` and
`models/*_error_analysis.csv`. See [RESEARCH.md](RESEARCH.md) for methodology,
limitations, reproducibility, and ethical considerations.
