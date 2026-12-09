"""Evaluation: precision, recall, F1 and a confusion summary.

Every model is scored on the same held-out test set, so the numbers in the
report are directly comparable. The best model is picked by macro F1.
"""

import json
from pathlib import Path

from sklearn.metrics import classification_report, confusion_matrix

LABELS = ["account", "billing", "technical"]


def evaluate_model(model, x_test, y_test):
    """Score one fitted model. Returns a plain-dict report."""
    y_pred = list(model.predict(x_test))
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    matrix = confusion_matrix(y_test, y_pred, labels=LABELS).tolist()
    return {
        "accuracy": report["accuracy"],
        "macro_precision": report["macro avg"]["precision"],
        "macro_recall": report["macro avg"]["recall"],
        "macro_f1": report["macro avg"]["f1-score"],
        "per_class": {
            label: {
                "precision": report[label]["precision"],
                "recall": report[label]["recall"],
                "f1": report[label]["f1-score"],
                "support": report[label]["support"],
            }
            for label in LABELS
            if label in report
        },
        "confusion_matrix": {"labels": LABELS, "matrix": matrix},
    }


def evaluate_models(fitted, x_test, y_test):
    """Score every fitted model and rank them by macro F1 (best first)."""
    results = {name: evaluate_model(model, x_test, y_test) for name, model in fitted.items()}
    ranked = sorted(results, key=lambda n: results[n]["macro_f1"], reverse=True)
    return {"models": results, "ranking": ranked, "best": ranked[0]}


def format_report(evaluation, rag_results=None):
    """Render the evaluation (and optional RAG results) as a readable report."""
    lines = ["VerityML evaluation report", "=" * 28, ""]
    lines.append(f"Best model: {evaluation['best']} (macro F1 "
                 f"{evaluation['models'][evaluation['best']]['macro_f1']:.3f})")
    lines.append("")
    lines.append(f"{'model':<22}{'accuracy':>10}{'precision':>11}{'recall':>9}{'f1':>8}")
    for name in evaluation["ranking"]:
        m = evaluation["models"][name]
        lines.append(f"{name:<22}{m['accuracy']:>10.3f}{m['macro_precision']:>11.3f}"
                     f"{m['macro_recall']:>9.3f}{m['macro_f1']:>8.3f}")
    lines.append("")
    best = evaluation["models"][evaluation["best"]]
    lines.append(f"Confusion matrix — {evaluation['best']} (rows = true, columns = predicted)")
    lines.append("labels: " + ", ".join(best["confusion_matrix"]["labels"]))
    for label, row in zip(best["confusion_matrix"]["labels"], best["confusion_matrix"]["matrix"]):
        lines.append(f"  {label:<10} {row}")
    lines.append("")
    lines.append("Per-class scores (best model):")
    for label, scores in best["per_class"].items():
        lines.append(f"  {label:<10} precision {scores['precision']:.3f}  "
                     f"recall {scores['recall']:.3f}  f1 {scores['f1']:.3f}  "
                     f"(n={scores['support']})")
    if rag_results:
        lines.append("")
        lines.append("RAG benchmark")
        lines.append(f"  retrieval accuracy @1: {rag_results['accuracy_at_1']:.3f}")
        lines.append(f"  retrieval accuracy @3: {rag_results['accuracy_at_3']:.3f}")
        lines.append(f"  mean reciprocal rank:  {rag_results['mean_reciprocal_rank']:.3f}")
        lines.append(f"  answer keyword hit rate: {rag_results['answer_keyword_hit_rate']:.3f}")
        lines.append(f"  questions: {rag_results['n_questions']}")
    return "\n".join(lines)


def save_report(report, path):
    """Write a report dict to JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return path
