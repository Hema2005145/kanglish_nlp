# Software and Hardware Environment Used for Implementation

## Software Environment

| Component | Specification |
|---|---|
| Operating System | Windows |
| Programming Language | Python 3.13 |
| Web Interface | Streamlit |
| Development Environment | Visual Studio Code |
| Data Processing | Pandas and NumPy |
| Machine Learning | Scikit-learn |
| Model Serialization | Joblib |
| Database | SQLite |
| Visualization | Plotly |
| Natural Language Resources | NLTK, regular expressions, Unicode handling |
| External Conversational Providers | Google Gemini, Groq, and OpenRouter |
| Optional Local Provider | Ollama |
| Testing | Pytest |
| Code Quality | Ruff |
| Continuous Integration | GitHub Actions |
| Dependency Configuration | pip and pyproject.toml |

The project also uses the standard Python libraries `json`, `re`, `sqlite3`, `pathlib`,
`dataclasses`, `threading`, `urllib`, and `logging`.

## Hardware Environment

The exact processor, RAM capacity, GPU model, and storage capacity were not recorded
during the implementation. They should be checked and filled into the report before
submission:

| Specification | Value |
|---|---|
| Processor | [Enter CPU model] |
| RAM | [Enter RAM capacity] |
| GPU | No GPU required for the TF-IDF models |
| Storage | [Enter free/total storage] |
| Operating System | Windows |
| Internet | Required for Gemini, Groq, or OpenRouter |

The implemented models use TF-IDF word and character features and classical machine-learning
algorithms. A GPU is therefore not required. Ollama and large transformer models require
additional RAM and storage when they are enabled.

## Any Exposure to the New Tools

The project provided exposure to the following tools:

| Tool | Use in the Project |
|---|---|
| Streamlit | Developed the web interface for chat, text analysis, vocabulary management, and evaluation |
| Scikit-learn | Implemented TF-IDF vectorization, Logistic Regression, LinearSVC, cross-validation, and metrics |
| Pandas | Loaded and processed datasets and evaluation tables |
| NumPy | Supported numerical array operations |
| Joblib | Serialized and loaded trained machine-learning models |
| SQLite | Stored vocabulary entries, edit history, review status, and imported data |
| Plotly | Created bar charts, pie charts, and confusion matrices |
| NLTK | Provided English-language resources for lexicon support |
| Google Gemini SDK | Provided optional external conversational response generation |
| Ollama | Provided an optional local language-model interface |
| Pytest | Automated unit and regression testing |
| Ruff | Checked formatting and code quality |
| GitHub Actions | Configured automated tests and linting |
| pyproject.toml | Configured package metadata and development dependencies |

The project introduced experience in code-mixed preprocessing, Unicode handling,
low-resource NLP, train/test isolation, model serialization, conversational grounding,
reproducible evaluation, and anti-hallucination validation.

# Pseudocode for the Implemented Modules

## 1. Text Preprocessing

```text
ALGORITHM PreprocessText(inputText)

BEGIN
    IF inputText is empty THEN
        RETURN empty result
    END IF

    Convert inputText to Unicode NFKC form
    Remove unsupported characters
    Preserve Kannada Unicode characters
    Preserve Latin letters, numbers, and basic punctuation
    Replace extreme repeated characters
    Split the text into words, numbers, punctuation, and Kannada Unicode tokens

    RETURN cleaned text and token list
END
```

## 2. Romanized-Kannada Normalization

```text
ALGORITHM NormalizeKanglish(inputText)

BEGIN
    Load the built-in normalization dictionary
    Load optional dictionary overrides
    Split inputText into tokens
    Initialize normalizedSentence and changeList

    FOR each token in the token list DO
        IF token is Kannada Unicode, punctuation, or numeric THEN
            Keep the token unchanged
        ELSE
            Convert the token to lowercase
            Collapse repeated Latin characters
            Search for the token in the normalization dictionary

            IF the token has a mapping THEN
                Replace it with the canonical form
                Add the original token, normalized token, and rule to changeList
            ELSE
                Keep the original token
            END IF
        END IF
    END FOR

    RETURN original text, normalized text, changeList, and modification status
END
```

Examples:

```text
nange -> nanage
thumba -> tumba
gothilla -> gottilla
aagide -> agide
ivathu -> ivattu
```

The original sentence is retained as the authoritative text.

## 3. Word-Level Language Identification

```text
ALGORITHM DetectLanguages(inputText)

BEGIN
    Split inputText into word tokens
    Initialize counters for Kannada, English, unknown words, and numbers

    FOR each token DO
        IF token contains Kannada Unicode THEN
            Label it as Kannada Script
        ELSE IF token is numeric THEN
            Label it as Number
        ELSE
            Convert the token to lowercase

            IF token is in the English lexicon THEN
                Label it as English
            ELSE IF token is in the Romanized-Kannada lexicon THEN
                Label it as Romanized Kannada
            ELSE IF token matches a Kannada suffix pattern THEN
                Label it as Romanized Kannada
            ELSE
                Label it as Unknown
            END IF
        END IF
    END FOR

    Calculate Kannada, English, and unknown percentages

    IF the text contains Kannada and English THEN
        Label it as Kannada-English Code-Mixed
    ELSE IF it contains Kannada only THEN
        Label it as Kannada
    ELSE IF it contains English only THEN
        Label it as English
    ELSE
        Label it as Undetermined
    END IF

    RETURN the sentence profile and token details
END
```

## 4. Phrase Interpretation

```text
ALGORITHM InterpretPhrase(inputText, conversationHistory)

BEGIN
    Normalize and remove punctuation from inputText
    Perform word-level language identification
    Record unfamiliar Latin words

    IF inputText matches a complete known Kanglish phrase THEN
        RETURN the phrase meaning with high confidence
    END IF

    IF inputText matches a known compositional sentence pattern THEN
        Generate a contextual meaning
        RETURN the meaning and matched rule
    END IF

    IF inputText is a short follow-up and history is available THEN
        Refer to the previous relevant user message
        RETURN a medium-confidence contextual interpretation
    END IF

    IF no exact or compositional pattern matches THEN
        RETURN uncertain interpretation
        List unknown words
        Do not invent word meanings
    END IF
END
```

## 5. Text Classifier Training

```text
ALGORITHM TrainTextClassifier(trainingTexts, trainingLabels)

BEGIN
    Create word TF-IDF features using 1-to-2-word n-grams
    Create character TF-IDF features using 3-to-5-character n-grams
    Combine both feature groups
    Create Logistic Regression or LinearSVC classifier
    Fit the classifier using trainingTexts and trainingLabels
    Serialize the complete pipeline using Joblib

    RETURN trained pipeline
END
```

## 6. Text Classification

```text
ALGORITHM PredictText(inputText)

BEGIN
    IF inputText is empty THEN
        RETURN an invalid-input error
    END IF

    Preprocess inputText
    Load the trained model
    Calculate class probabilities
    Select the class with the highest probability

    RETURN class label, confidence, probabilities, and model source
END
```

## 7. Unknown-Word Clarification

```text
ALGORITHM HandleUnknownWords(inputText, analysis)

BEGIN
    Obtain unknown words from the language-analysis result
    Search each word in the SQLite vocabulary

    FOR each unknown word DO
        IF a saved and non-disputed meaning exists THEN
            Include it as contextual supporting information
        ELSE IF the sentence context is sufficient THEN
            Allow direct response generation
        ELSE IF the input is a direct word-definition question THEN
            Ask the user to explain the term
        ELSE IF the input has fewer than three meaningful tokens THEN
            Ask for clarification
        ELSE
            Respond conservatively without inventing a meaning
        END IF
    END FOR
END
```

## 8. Vocabulary Storage

```text
ALGORITHM SaveVocabulary(word, meaning, exampleSentence, usageNotes)

BEGIN
    Normalize word case and surrounding punctuation
    Validate meaning
    Validate review status
    Connect to SQLite database

    IF the exact word already exists THEN
        RETURN existing-word conflict
    ELSE
        Insert word and associated information
        Add a creation record to vocabulary history
        RETURN saved entry
    END IF
END
```

## 9. Chat Turn Processing

```text
ALGORITHM ProcessChatTurn(userMessage, history, responseLanguage)

BEGIN
    IF userMessage is empty THEN
        RETURN an invalid-input error
    END IF

    Run local text analysis
    Obtain normalization, language, phrase, sentiment, emotion, toxicity, and vocabulary data
    Detect user correction and real-time query flags
    Decide whether unknown-word clarification is required

    IF clarification is required THEN
        RETURN a focused clarification prompt
        Do not generate a model response
    END IF

    Build a system prompt containing:
        1. Original user message
        2. Normalized text
        3. NLP context
        4. Vocabulary context
        5. Response-language requirement
        6. Real-time information limitation
        7. User-correction instruction

    Call the selected provider

    FOR at most three attempts DO
        Validate the response language
        Validate grounding and hallucination safety

        IF the response is valid THEN
            RETURN the response and model name
        ELSE
            Add a corrective instruction and retry
        END IF
    END FOR

    IF grounding still fails THEN
        RETURN a safe uncertainty fallback
    END IF
END
```

## 10. Response Grounding Validation

```text
ALGORITHM ValidateResponse(reply, userMessage, history, analysis)

BEGIN
    IF reply is empty THEN
        REJECT the response
    END IF

    IF the requested language is Kannada THEN
        IF reply does not contain sufficient Kannada Unicode THEN
            REJECT the response
        END IF
    ELSE
        IF reply does not contain sufficient English text THEN
            REJECT the response
        END IF
    END IF

    IF reply invents a named college or an unmentioned location THEN
        REJECT the response
    END IF

    IF reply invents a definition for an unknown word THEN
        REJECT the response
    END IF

    RETURN valid status and rejection reason
END
```

# Experimental Results

## 1. Dataset Details

### DravidianCodeMix Sentiment Dataset

The processed sentiment dataset contains:

| Partition | Processed Samples |
|---|---:|
| Train | 5,874 |
| Test | 661 |
| Total | 6,535 |

The final classes are:

- Positive
- Negative
- Neutral

### DravidianCodeMix Toxicity Dataset

| Partition | Processed Samples |
|---|---:|
| Train | 5,279 |
| Test | 592 |
| Total | 5,871 |

The final classes are:

- Non-toxic language
- Offensive language
- Abusive language
- Toxic language

### Emotion Demonstration Dataset

The emotion demonstration dataset contains 240 manually curated sentences.

| Emotion | Number of Samples |
|---|---:|
| Happiness | 40 |
| Sadness | 40 |
| Anger | 40 |
| Fear | 40 |
| Excitement | 40 |
| Neutral | 40 |
| Total | 240 |

The emotion dataset uses an 80/20 stratified split. It is identified as demonstration
data and must not be presented as a standard benchmark.

### CoLI-Kanglish Language Identification Dataset

| Item | Value |
|---|---:|
| Training rows before filtering | 14,847 |
| Test rows before filtering | 4,585 |
| Duplicate annotations removed | 96 |
| Conflicting training words removed | 7 |
| Train/test overlapping words removed | 200 |
| Final training samples | 14,545 |
| Final test samples | 4,577 |
| Train/test word overlap after filtering | 0 |

## 2. Sentiment Classification Results

The TF-IDF word and character feature model with Logistic Regression produced:

| Metric | Value |
|---|---:|
| Accuracy | 70.35% |
| 95% Accuracy Confidence Interval | 66.76%-73.70% |
| Macro Precision | 66.64% |
| Macro Recall | 63.78% |
| Macro F1 | 64.81% |
| Weighted Precision | 69.38% |
| Weighted Recall | 70.35% |
| Weighted F1 | 69.49% |

Replace the confidence interval placeholder with the value from `sentiment_metrics.json`.

### Sentiment Confusion Matrix

| Actual \ Predicted | Positive | Negative | Neutral |
|---|---:|---:|---:|
| Positive | 305 | 25 | 28 |
| Negative | 39 | 84 | 21 |
| Neutral | 60 | 23 | 76 |

The Positive class is classified most consistently. The Neutral class has lower recall
than the Positive and Negative classes.

## 3. Toxicity Classification Results

The TF-IDF word and character feature model with Logistic Regression produced:

| Metric | Value |
|---|---:|
| Accuracy | 80.74% |
| 95% Accuracy Confidence Interval | 77.37%-83.72% |
| Macro Precision | 77.51% |
| Macro Recall | 48.26% |
| Macro F1 | 54.06% |
| Weighted Precision | 80.01% |
| Weighted Recall | 80.74% |
| Weighted F1 | 77.38% |

### Toxicity Confusion Matrix

| Actual \ Predicted | Non-toxic | Offensive | Abusive | Toxic |
|---|---:|---:|---:|---:|
| Non-toxic | 417 | 0 | 3 | 6 |
| Offensive | 24 | 4 | 2 | 3 |
| Abusive | 34 | 0 | 39 | 2 |
| Toxic | 38 | 1 | 1 | 18 |

### Toxicity Class Results

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Non-toxic language | 81.29% | 97.89% | 88.82% | 426 |
| Offensive language | 80.00% | 12.12% | 21.05% | 33 |
| Abusive language | 86.67% | 52.00% | 65.00% | 75 |
| Toxic language | 62.07% | 31.03% | 41.38% | 58 |

The result shows strong performance for non-toxic text but weak recall for rare
offensive and toxic categories.

## 4. Emotion Demonstration Results

The emotion demonstration model produced:

| Metric | Value |
|---|---:|
| Accuracy | 62.50% |
| 95% Accuracy Confidence Interval | 48.36%-74.78% |
| Macro Precision | 63.24% |
| Macro Recall | 62.50% |
| Macro F1 | 62.27% |

### Emotion Confusion Matrix

| Actual \ Predicted | Happiness | Sadness | Anger | Fear | Excitement | Neutral |
|---|---:|---:|---:|---:|---:|---:|
| Happiness | 4 | 2 | 1 | 0 | 0 | 1 |
| Sadness | 3 | 4 | 0 | 1 | 0 | 0 |
| Anger | 0 | 0 | 6 | 0 | 1 | 1 |
| Fear | 2 | 0 | 0 | 4 | 1 | 1 |
| Excitement | 0 | 0 | 0 | 1 | 6 | 1 |
| Neutral | 0 | 0 | 2 | 0 | 0 | 6 |

| Emotion | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Happiness | 44.44% | 50.00% | 47.06% | 8 |
| Sadness | 66.67% | 50.00% | 57.14% | 8 |
| Anger | 66.67% | 75.00% | 70.59% | 8 |
| Fear | 66.67% | 50.00% | 57.14% | 8 |
| Excitement | 75.00% | 75.00% | 75.00% | 8 |
| Neutral | 60.00% | 75.00% | 66.67% | 8 |

The emotion result is a demonstration result only because the dataset was manually
curated and is not an independent benchmark.

## 5. CoLI-Kanglish Language Identification

The character TF-IDF Logistic Regression model obtained:

| Metric | Value |
|---|---:|
| Accuracy | 81.04% |
| Macro Precision | 55.76% |
| Macro Recall | 64.66% |
| Macro F1 | 58.04% |
| Weighted F1 | 82.92% |

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Kannada | 90.31% | 82.03% | 85.97% | 2,193 |
| English | 92.00% | 86.50% | 89.16% | 1,807 |
| Mixed-language | 35.48% | 70.97% | 47.31% | 93 |
| Name | 61.02% | 64.12% | 62.53% | 354 |
| Location | 41.94% | 43.33% | 42.62% | 30 |
| Other | 13.80% | 41.00% | 20.65% | 100 |

Read the exact class values from `models/coli_kanglish_language_id_metrics.json` if
the detailed per-class values are required.

## 6. Five-Fold Cross-Validation

| Task | Accuracy Mean | Accuracy Standard Deviation | Macro F1 Mean | Macro F1 Standard Deviation |
|---|---:|---:|---:|---:|
| Sentiment | 70.79% | 1.25% | 65.73% | 1.62% |
| Toxicity | 81.38% | 0.67% | 47.97% | 2.34% |
| Emotion Demonstration | 61.67% | 2.12% | 61.83% | 2.47% |

## 7. Majority Baselines

| Task | Majority Accuracy | Majority Macro F1 |
|---|---:|---:|
| Sentiment | 53.79% | 23.32% |
| Toxicity | 75.19% | 21.46% |
| Emotion Demonstration | 16.67% | 4.76% |

The trained classifiers perform above the majority baselines. The sentiment and emotion
models show a meaningful improvement, but the toxicity baseline itself is strong because
one non-toxic class dominates the dataset.

## 8. Normalization Ablation

The controlled ablation compared original text with normalized text using identical
training and test partitions.

| Task | Classifier | Original Accuracy | Normalized Accuracy | Accuracy Difference | Original Macro F1 | Normalized Macro F1 |
|---|---|---:|---:|---:|---:|---:|
| Sentiment | Logistic Regression | 71.10% | 70.50% | -0.60% | 65.96% | 65.26% |
| Sentiment | LinearSVC | 69.74% | 69.89% | +0.15% | 64.61% | 65.32% |
| Toxicity | Logistic Regression | 81.25% | 80.57% | -0.68% | 53.89% | 52.79% |

Normalization did not consistently improve classification. One small improvement was
observed for LinearSVC sentiment F1, while Logistic Regression sentiment and toxicity
metrics showed small decreases. The differences should not be described as statistically
significant without additional repeated-split testing.

## 9. Data Leakage and Duplicate Audit

| Audit | Result |
|---|---:|
| Sentiment exact train/test overlap | 19 |
| Toxicity exact train/test overlap | 13 |
| Sentiment training duplicates | 223 |
| Toxicity training duplicates | 202 |
| Emotion demonstration duplicates | 0 |
| CoLI train/test word overlap after filtering | 0 |

The normalized overlap is a limitation that should be investigated in future work.
However, the project removes CoLI-Kanglish word overlap from the language-identification
experiment.

## 10. Comparison with Existing Work

A direct numerical comparison should only be made if the existing work uses the same
dataset, label mapping, split, preprocessing, random seed, exclusion rules, and metric.
The project should therefore use the following comparison language:

“The proposed TF-IDF and Logistic Regression sentiment baseline achieved 70.35%
accuracy and 64.81% macro F1 on the processed DravidianCodeMix test split. The result
provides a lightweight reproducible baseline, but it should not be described as superior
to existing transformer or ensemble systems without a controlled reproduction using the
same protocol.”

The CoLI-Kanglish model should be described similarly:

“The character TF-IDF Logistic Regression model achieved 81.04% accuracy and 58.04%
macro F1 on 4,577 held-out tokens after removal of train/test overlap. The macro F1
result is lower than the accuracy result because of rare and imbalanced classes.”

## 11. Required Experimental Screenshots

Place the following screenshots in the report:

1. Kanglish chat interface with a generated response.
2. Unknown-word clarification screen.
3. Text Intelligence page showing original and normalized text.
4. Language composition pie chart.
5. Sentiment, emotion, and toxicity probability bars.
6. Model comparison table and bar chart.
7. Confusion matrix for sentiment or toxicity.
8. CoLI-Kanglish language identification report.
9. Normalization ablation result.
10. SQLite vocabulary management interface.

Use the following captions:

```text
Figure 1: KanglishAI chat interface
Figure 2: Unknown-word clarification workflow
Figure 3: Text Intelligence and normalization result
Figure 4: Sentiment, emotion, and toxicity analysis
Figure 5: Model comparison dashboard
Figure 6: Confusion matrix for the selected model
Figure 7: CoLI-Kanglish held-out language identification
Figure 8: Original-versus-normalized ablation experiment
Figure 9: Vocabulary and review management
```

# Experimental Discussion

The experiments show that lightweight TF-IDF and Logistic Regression models provide
practical performance without GPU hardware. Sentiment classification performs reasonably
well for Positive text and less consistently for Neutral text. Toxicity accuracy is high,
but the macro recall and macro F1 expose weak performance for rare offensive categories.
The CoLI-Kanglish model achieves good overall accuracy but low macro F1 for rare classes.
The emotion result is limited by a small manually curated dataset.

Normalization is transparent and explainable, but it did not consistently improve held-out
classification. It therefore should be included as an experimental option rather than an
automatic guaranteed improvement.

# Experimental Limitations

The experimental study has the following limitations:

- Native-speaker review is pending.
- The emotion dataset is a manually curated demonstration dataset.
- Train/test overlap and duplicate rows exist in some benchmark partitions.
- External LLM output depends on provider availability and model updates.
- Rare toxicity classes contain fewer test examples.
- The ablation does not yet include a statistical significance test.
- Romanized-Kannada spelling remains variable and ambiguous.
- Error analysis requires further manual review.

# Final Experimental Conclusion

The experimental evaluation demonstrates that the proposed system is suitable as an
integrated low-resource NLP research prototype. It provides measurable sentiment,
toxicity, emotion, and language-identification results while using explainable local
analysis and lightweight classical machine-learning methods.

The principal contribution is not only classification accuracy but also the integration
of normalization, sentence interpretation, vocabulary learning, language control,
grounding checks, and anti-hallucination safeguards.
