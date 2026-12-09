"""Tests for model training and evaluation."""

from verity_ml.data import generate_dataset
from verity_ml.evaluate import evaluate_models
from verity_ml.models import MODELS, predict, train_and_compare


def test_all_models_train_and_predict():
    rows = generate_dataset(n_per_class=20, seed=42)
    fitted, (x_test, y_test) = train_and_compare(rows)
    assert set(fitted) == set(MODELS)
    for model in fitted.values():
        preds = predict(model, x_test)
        assert len(preds) == len(y_test)
        assert set(preds) <= {"billing", "technical", "account"}


def test_evaluation_scores_are_in_range_and_ranked():
    rows = generate_dataset(n_per_class=20, seed=42)
    fitted, (x_test, y_test) = train_and_compare(rows)
    evaluation = evaluate_models(fitted, x_test, y_test)
    assert evaluation["best"] in MODELS
    assert set(evaluation["ranking"]) == set(MODELS)
    for result in evaluation["models"].values():
        for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
            assert 0.0 <= result[key] <= 1.0
        assert result["macro_f1"] > 0.5  # templates make the classes separable
    assert len(evaluation["models"][evaluation["best"]]["confusion_matrix"]["matrix"]) == 3


def test_model_handles_unseen_phrasing():
    rows = generate_dataset(n_per_class=20, seed=42)
    fitted, _ = train_and_compare(rows)
    model = fitted["logistic_regression"]
    assert predict(model, ["I was charged twice for the same invoice"])[0] == "billing"
    assert predict(model, ["The app crashes when I open a report"])[0] == "technical"
