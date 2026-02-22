from __future__ import annotations

import sys
from pathlib import Path

import joblib

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.append(str(SCRIPTS_DIR))

from predict import predict_label_and_probability  # noqa: E402


MODEL_PATH = PROJECT_ROOT / "artifacts" / "tfidf_logreg" / "model.joblib"


def _load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {MODEL_PATH}. Run train_tfidf_logreg.py first."
        )
    return joblib.load(MODEL_PATH)


def test_predict_returns_valid_shape_and_range() -> None:
    model = _load_model()
    label, prob = predict_label_and_probability(model, "Great movie with excellent acting.")

    assert label in {"positive", "negative"}
    assert isinstance(prob, float)
    assert 0.0 <= prob <= 1.0


def test_predict_sentiment_direction_on_strong_examples() -> None:
    model = _load_model()

    label_pos, prob_pos = predict_label_and_probability(
        model, "Absolutely fantastic film. I loved every minute of it."
    )
    label_neg, prob_neg = predict_label_and_probability(
        model, "Terrible movie. Boring plot and awful acting."
    )

    assert label_pos == "positive"
    assert label_neg == "negative"
    assert prob_pos > prob_neg
