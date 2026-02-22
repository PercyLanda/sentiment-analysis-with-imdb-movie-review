#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate trained IMDb model artifacts.")
    parser.add_argument("--model-path", type=Path, default=Path("artifacts/tfidf_logreg/model.joblib"))
    parser.add_argument("--metrics-path", type=Path, default=Path("artifacts/tfidf_logreg/metrics.json"))
    parser.add_argument("--min-accuracy", type=float, default=0.85)
    parser.add_argument("--min-f1", type=float, default=0.85)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.model_path.exists():
        raise FileNotFoundError(f"Missing model artifact: {args.model_path}")
    if not args.metrics_path.exists():
        raise FileNotFoundError(f"Missing metrics artifact: {args.metrics_path}")

    _ = joblib.load(args.model_path)

    with args.metrics_path.open("r", encoding="utf-8") as f:
        metrics = json.load(f)

    required_keys = ["accuracy", "f1", "roc_auc", "confusion_matrix", "classification_report", "config"]
    missing = [k for k in required_keys if k not in metrics]
    if missing:
        raise KeyError(f"Missing required metric keys: {missing}")

    accuracy = float(metrics["accuracy"])
    f1 = float(metrics["f1"])

    if accuracy < args.min_accuracy:
        raise ValueError(
            f"Accuracy below threshold: {accuracy:.4f} < {args.min_accuracy:.4f}."
        )

    if f1 < args.min_f1:
        raise ValueError(f"F1 below threshold: {f1:.4f} < {args.min_f1:.4f}.")

    print("Validation passed.")
    print(f"accuracy={accuracy:.4f}, f1={f1:.4f}, roc_auc={float(metrics['roc_auc']):.4f}")


if __name__ == "__main__":
    main()
