# Week 3 NLP Task — Model Building and Experimentation

**Student:** Ayush Verma  
**Problem:** Binary movie-review sentiment classification

## Project note
This repository includes a small, balanced, hand-authored demonstration dataset (40 reviews) so the code runs immediately without a large download. It is **not** the official IMDb Large Movie Review Dataset and results should not be presented as IMDb benchmark results. For a stronger academic experiment, replace the CSV with a properly licensed/public IMDb dataset using the same `review,sentiment` columns, then rerun the pipeline.

## Methods
- TF-IDF unigram + bigram features
- Logistic Regression
- Multinomial Naive Bayes
- Stratified 75/25 train/test split, `random_state=42`
- Accuracy, positive-class precision/recall/F1 and confusion matrix

The TF-IDF vectorizer is inside each scikit-learn Pipeline. It is fitted only on training data, preventing vocabulary leakage from the test set.

## Setup
Python 3.9 or newer is recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

## Run
From the repository root:

```bash
python src/preprocess.py
python src/train_models.py
```

Results are written to `outputs/experiment_results.json`; cleaned data is written to `outputs/cleaned_reviews.csv`.

## Folder structure
```text
NLP_Week3_Model_Building_Ayush_Verma/
├── data/
│   └── movie_reviews_demo.csv
├── outputs/
│   ├── experiment_results.json
│   ├── run_summary.txt
│   └── cleaned_reviews.csv
├── src/
│   ├── preprocess.py
│   └── train_models.py
├── README.md
├── requirements.txt
└── .gitignore
```

## Limitations and next steps
The small dataset is suitable for demonstrating the pipeline only. It is too small to support general claims about real-world sentiment performance. Evaluate on a larger public corpus, use cross-validation, test word/character n-grams and regularization values, inspect misclassified reviews, and consider a transformer baseline.
