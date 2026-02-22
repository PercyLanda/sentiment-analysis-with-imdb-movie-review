# Sentiment Analysis with IMDb Movie Reviews

A clean, script-based sentiment analysis project using the IMDb dataset from Hugging Face.

Dataset: [stanfordnlp/imdb](https://huggingface.co/datasets/stanfordnlp/imdb)

## What It Does

- Downloads the IMDb movie review dataset (`stanfordnlp/imdb`).
- Trains a baseline sentiment classifier using `TF-IDF + Logistic Regression`.
- Evaluates model performance on the official test split.
- Saves a reusable trained model and metrics artifacts.
- Runs one-off sentiment predictions from the command line.
- Supports an interactive feedback loop where users can type reviews until they enter `exit`.
- Adds automated tests (`pytest`) and artifact validation checks.

## Project Structure

```text
sentiment-analysis-with-imdb-movie-review/
  artifacts/
    tfidf_logreg/
      model.joblib
      metrics.json
  scripts/
    train_tfidf_logreg.py
    predict.py
    validate_model.py
  tests/
    test_predict.py
  requirements.txt
  README.md
```

## Installation

### Clone from GitHub repo

```bash
git clone https://github.com/PercyLanda/sentiment-analysis-with-imdb-movie-review.git
cd sentiment-analysis-with-imdb-movie-review
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

### Train the baseline model

```bash
python scripts/train_tfidf_logreg.py
```

### Predict sentiment for custom text

```bash
python scripts/predict.py --text "This movie was absolutely fantastic. The acting and story were amazing."
```

### Interactive feedback loop

```bash
python scripts/predict.py --interactive
```

Type your movie review experience repeatedly.  
Type `exit` when you are done.

## Testing and Validation

- **Testing** checks code behavior (functions, outputs, CLI logic).
- **Validation** checks trained model artifacts and metric thresholds.

Order:
1. Train model.
2. Run automated tests.
3. Run validation checks.
4. Run inference (one-shot or interactive).

## Running, Testing, and Validation

```bash
cd /Users/p24p/ml-projects/sentiment-analysis-with-imdb-movie-review
source .venv/bin/activate

# 1) Train
python scripts/train_tfidf_logreg.py

# 2) Test (code-level)
pytest -q

# 3) Validate (artifact/metric-level)
python scripts/validate_model.py

# 4) Inference
python scripts/predict.py --text "This movie was absolutely fantastic. The acting and story were amazing."
python scripts/predict.py --interactive
```

## Process

1. Load IMDb data from Hugging Face (`train` and `test` splits).
2. Build a Scikit-learn pipeline:
- `TfidfVectorizer` for text features.
- `LogisticRegression` for binary sentiment classification.
3. Fit the model on the training split.
4. Evaluate on the test split using:
- Accuracy
- Precision
- Recall
- F1
- ROC-AUC
- Confusion matrix
5. Save artifacts to `artifacts/tfidf_logreg/`.
6. Run tests and validation.

## What Each File Does

- `scripts/train_tfidf_logreg.py`: trains and evaluates the model, then saves model + metrics.
- `scripts/predict.py`: loads saved model, supports one-shot prediction (`--text`) and interactive loop mode (`--interactive`).
- `scripts/validate_model.py`: verifies model/metrics artifacts and enforces metric thresholds.
- `tests/test_predict.py`: automated tests for prediction behavior.
- `requirements.txt`: Python dependencies (including `pytest`).
- `artifacts/tfidf_logreg/model.joblib`: serialized trained model.
- `artifacts/tfidf_logreg/metrics.json`: saved evaluation metrics and config.

## Output Example (from running)

```text
Loading dataset: stanfordnlp/imdb
Training model...
Evaluating model...
Saved model:   artifacts/tfidf_logreg/model.joblib
Saved metrics: artifacts/tfidf_logreg/metrics.json
Summary -> accuracy=0.8931, f1=0.8937, roc_auc=0.9589
Validation passed.
accuracy=0.8931, f1=0.8937, roc_auc=0.9589
prediction: positive
probability_positive: 0.8139

Interactive IMDb sentiment mode
Enter your movie review experience. Type 'exit' to quit.

Your review> I loved the cinematography and acting.
prediction: positive
probability_positive: 0.9021

Your review> exit
Goodbye.
```

## Current Limits

- Baseline model only (classical ML, no transformer fine-tuning yet).
- Tests currently focus on inference behavior and not full training pipeline internals.
- No experiment tracking/versioned runs yet.
- Single-task binary sentiment classification only.
- English-only training data may underperform on non-English input.

## Author

Teófilo PERCY Landa<br>
San Francisco Bay Area, California<br>
GitHub: [https://github.com/PercyLanda](https://github.com/PercyLanda)<br>
LinkedIn: [https://www.linkedin.com/in/percylanda/](https://www.linkedin.com/in/percylanda/)
