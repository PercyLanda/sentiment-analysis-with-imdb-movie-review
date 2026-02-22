#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a TF-IDF + Logistic Regression baseline on IMDb sentiment."
    )
    parser.add_argument("--max-features", type=int, default=10000)
    parser.add_argument("--ngram-min", type=int, default=1)
    parser.add_argument("--ngram-max", type=int, default=2)
    parser.add_argument("--c", type=float, default=1.0, help="Inverse regularization strength")
    parser.add_argument("--max-iter", type=int, default=2000)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/tfidf_logreg"))
    parser.add_argument("--dataset-name", type=str, default="stanfordnlp/imdb")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading dataset: {args.dataset_name}")
    ds = load_dataset(args.dataset_name)

    x_train = ds["train"]["text"]
    y_train = ds["train"]["label"]
    x_test = ds["test"]["text"]
    y_test = ds["test"]["label"]

    model = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=args.max_features,
                    ngram_range=(args.ngram_min, args.ngram_max),
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=args.c,
                    max_iter=args.max_iter,
                    solver="liblinear",
                    random_state=42,
                ),
            ),
        ]
    )

    print("Training model...")
    model.fit(x_train, y_train)

    print("Evaluating model...")
    y_pred = model.predict(x_test)
    y_prob = model.predict_proba(x_test)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(y_test, y_pred, digits=4, output_dict=True),
        "config": {
            "max_features": args.max_features,
            "ngram_range": [args.ngram_min, args.ngram_max],
            "C": args.c,
            "max_iter": args.max_iter,
            "dataset": args.dataset_name,
        },
    }

    model_path = args.output_dir / "model.joblib"
    metrics_path = args.output_dir / "metrics.json"

    joblib.dump(model, model_path)
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Saved model:   {model_path}")
    print(f"Saved metrics: {metrics_path}")
    print(
        "Summary -> "
        f"accuracy={metrics['accuracy']:.4f}, "
        f"f1={metrics['f1']:.4f}, "
        f"roc_auc={metrics['roc_auc']:.4f}"
    )


if __name__ == "__main__":
    main()
