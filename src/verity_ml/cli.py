"""Command line entry point: train, evaluate, benchmark RAG, print a report.

Usage:
    python -m verity_ml.cli [--output reports/evaluation.json] [--no-rag]
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
DATA_PATH = ROOT / "data" / "dataset.csv"

from verity_ml.data import generate_dataset, load_dataset, write_dataset  # noqa: E402
from verity_ml.evaluate import evaluate_models, format_report, save_report  # noqa: E402
from verity_ml.models import train_and_compare  # noqa: E402
from verity_ml.rag import RAGBenchmark, load_knowledge_base, load_questions  # noqa: E402


def run(output=None, include_rag=True):
    if DATA_PATH.exists():
        rows = load_dataset(DATA_PATH)
    else:
        write_dataset(DATA_PATH)
        rows = load_dataset(DATA_PATH)

    fitted, (x_test, y_test) = train_and_compare(rows)
    evaluation = evaluate_models(fitted, x_test, y_test)

    rag_results = None
    if include_rag:
        benchmark = RAGBenchmark(load_knowledge_base())
        rag_results = benchmark.run(load_questions())

    report = {"n_train": len(rows) - len(x_test), "n_test": len(x_test),
              "evaluation": evaluation, "rag": rag_results}
    text = format_report(evaluation, rag_results)
    print(text)
    if output:
        save_report(report, output)
        print(f"\nReport saved to {output}")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train and evaluate VerityML models.")
    parser.add_argument("--output", default="reports/evaluation.json",
                        help="Path for the JSON report (default: reports/evaluation.json)")
    parser.add_argument("--no-rag", action="store_true", help="Skip the RAG benchmark")
    args = parser.parse_args(argv)
    run(output=args.output, include_rag=not args.no_rag)
    return 0


if __name__ == "__main__":
    sys.exit(main())
