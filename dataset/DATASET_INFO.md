# Dataset Documentation

## 1. DravidianCodeMix Kannada-English Dataset (Sentiment & Toxicity)
- **Source:** [bharathichezhiyan/DravidianCodeMix-Dataset](https://github.com/bharathichezhiyan/DravidianCodeMix-Dataset) (Zenodo Record 4750858)
- **Citation:** Chakravarthi et al. (2022), *"DravidianCodeMix: sentiment analysis and offensive language identification dataset for Dravidian languages in code-mixed text"*, Language Resources and Evaluation.
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0), as listed on the [Zenodo record](https://zenodo.org/records/4750858). Keep the attribution and paper citation below when redistributing or publishing results.
- **Contents:** Manually annotated YouTube comments in Kannada-English code-mixed (Romanized Kannada + English) and Kannada Unicode script.
- **Sentiment Splits:**
  - `kannada_sentiment_train.csv`: 6,136 rows
  - `kannada_sentiment_dev.csv`: 767 rows
  - `kannada_sentiment_test.csv`: 768 rows
  - **Label Mapping (3-class):**
    - `Positive` -> `Positive`
    - `Negative` -> `Negative`
    - `Mixed_feelings`, `unknown_state` -> `Neutral`
    - `not-Kannada` -> Excluded during Kannada-English model training/evaluation.
- **Offensive / Toxicity Splits:**
  - `kannada_offensive_train.csv`: 6,215 rows
  - `kannada_offensive_dev.csv`: 776 rows
  - `kannada_offensive_test.csv`: 777 rows
  - **Label Mapping (4-class):**
    - `Not_offensive` -> `Non-toxic language`
    - `Offensive_Untargetede` -> `Offensive language`
    - `Offensive_Targeted_Insult_Individual` -> `Abusive language`
    - `Offensive_Targeted_Insult_Group`, `Offensive_Targeted_Insult_Other` -> `Toxic language`
    - `not-Kannada` -> Excluded during Kannada-English model training/evaluation.

## 2. Kannada-English Emotion Demonstration Dataset (`kannada_english_emotion_demo.csv`)
- **Status:** **Demonstration Data** (curated academic sample dataset).
- **Reason:** No standard publicly available Kannada-English code-mixed dataset provides all six required emotion classes (`Happiness`, `Sadness`, `Anger`, `Fear`, `Excitement`, `Neutral`).
- **Contents:** 240 balanced sentences (40 per class) in Romanized Kannada-English code-mixed and Kannada script, used to train and evaluate a real TF-IDF + Logistic Regression baseline model.
- **Note:** Clearly labeled as demonstration data throughout the application and evaluation dashboard.


## 3. CoLI-Kanglish Word-Level Language Identification
- **Source:** [ICON 2022 shared-task dataset page](https://sites.google.com/view/kanglishicon2022/dataset), files distributed by the task organizers.
- **Schema:** `word,tag`; tags are `kn`, `en`, `en-kn`, `name`, `location`, and `other`.
- **Files:** `coli_kanglish/train.csv` and `coli_kanglish/test.csv`.
- **Preprocessing:** NFKC, trim, casefold; exact duplicate annotations removed; training words with conflicting labels removed; training spellings overlapping the held-out test are removed. Class distribution and exact filtering counts are saved in `models/coli_kanglish_language_id_metrics.json`.
- **Models:** character-boundary TF-IDF (2?5 character n-grams) with Logistic Regression as the production baseline and LinearSVC as a comparison.
- **License:** the dataset landing page does not clearly state a license. Treat the files as organizer-provided research data and contact the organizers before redistribution.
- **Human evaluation:** `human_kanglish_eval.csv` and `kanglish_normalization_review.csv` are seeded only with project examples. Every row is pending native-speaker review; these are not ground-truth evaluations and no human scores are claimed.
