#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import joblib


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict sentiment with a trained IMDb model.")
    parser.add_argument("--model-path", type=Path, default=Path("artifacts/tfidf_logreg/model.joblib"))
    parser.add_argument("--text", type=str, help="Review text to classify")
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Start an interactive feedback loop (type 'exit' to quit).",
    )
    return parser.parse_args()


def predict_label_and_probability(model, text: str) -> tuple[str, float]:
    pred = int(model.predict([text])[0])
    prob_pos = float(model.predict_proba([text])[0][1])
    label = "positive" if pred == 1 else "negative"
    return label, prob_pos


def predict_one(model, text: str) -> None:
    label, prob_pos = predict_label_and_probability(model, text)
    print(f"prediction: {label}")
    print(f"probability_positive: {prob_pos:.4f}")


def run_interactive(model) -> None:
    print("Interactive IMDb sentiment mode")
    print("Enter your movie review experience. Type 'exit' to quit.\n")

    while True:
        review = input("Your review> ").strip()
        if review.lower() == "exit":
            print("Goodbye.")
            break
        if not review:
            print("Please enter some text or type 'exit'.")
            continue

        predict_one(model, review)
        print()


def main() -> None:
    args = parse_args()
    if not args.model_path.exists():
        raise FileNotFoundError(f"Model not found: {args.model_path}")

    if not args.interactive and not args.text:
        raise ValueError("Provide --text for one-shot prediction, or use --interactive for loop mode.")

    model = joblib.load(args.model_path)

    if args.interactive:
        run_interactive(model)
    else:
        predict_one(model, args.text)


if __name__ == "__main__":
    main()
