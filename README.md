# verity-ml

A small toolkit for comparing text-classification models and benchmarking a retrieval-augmented generation (RAG) pipeline. I built it because I kept re-doing the same two things by hand whenever I tried out a model: scoring it properly on a held-out set, and checking whether a retriever actually finds the right document before I trust anything built on top of it. VerityML does both in one run and writes the results to a JSON report.

## What it does

- Generates a small labelled dataset of anonymised support requests (billing, technical, account) — written from generic templates, no real customer data.
- Trains three models on the same split (logistic regression, linear SVM, random forest, all on TF-IDF features) and compares them on precision, recall, F1 and a confusion matrix.
- Benchmarks a RAG pipeline: TF-IDF retrieval over a small knowledge base of help articles, plus a simple answer-scoring step that checks whether the retrieved passage contains the facts the answer needs. It reports retrieval accuracy at 1 and 3, mean reciprocal rank, and the answer keyword hit rate.

## Quickstart

Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python train.py
```

That trains all three models, runs the RAG benchmark, prints a report, and saves the full results to `reports/evaluation.json`.

## Example output

```
VerityML evaluation report
============================

Best model: logistic_regression (macro F1 1.000)

model                 accuracy  precision   recall      f1
logistic_regression      1.000      1.000    1.000   1.000
linear_svc               1.000      1.000    1.000   1.000
random_forest            1.000      1.000    1.000   1.000

Confusion matrix — logistic_regression (rows = true, columns = predicted)
labels: account, billing, technical
  account    [12, 0, 0]
  billing    [0, 13, 0]
  technical  [0, 0, 13]

RAG benchmark
  retrieval accuracy @1: 1.000
  retrieval accuracy @3: 1.000
  mean reciprocal rank:  1.000
  answer keyword hit rate: 1.000
  questions: 12
```

The seed data is template-generated, so the classes are cleanly separable and the models all score highly on it — the point of the project is the comparison and reporting machinery, not beating a benchmark. Swap in a messier real dataset and the same report will show where the models actually differ.

## How evaluation is scored

The dataset is split 75/25 with stratification, so each class is represented the same way in train and test. Every model is scored on the **same** test set:

- **Precision** — of the requests the model put in a class, how many really belonged there.
- **Recall** — of the requests that really belonged in a class, how many the model found.
- **F1** — the harmonic mean of precision and recall, reported per class and as a macro average across classes.
- **Confusion matrix** — rows are the true label, columns are the predicted label, so you can see exactly which classes get mixed up.
- **Best model** — picked by macro F1, so a model can't win by doing well on one easy class and badly on the rest.

For RAG, each benchmark question has an expected document and a list of answer keywords:

- **Retrieval accuracy @k** — the share of questions whose expected document is in the top-k retrieved documents.
- **Mean reciprocal rank** — rewards the retriever for ranking the right document first, not just somewhere in the top-k.
- **Answer keyword hit rate** — the share of the expected answer keywords that appear in the top retrieved passage. It's a simple proxy for answer quality: if the passage has the facts, the answer built from it has a chance; if it doesn't, it can't.

## Project structure

```
verity-ml/
├── src/verity_ml/
│   ├── data.py       # Dataset generation (templates, deterministic seed)
│   ├── models.py     # TF-IDF + classifier pipelines, train/compare
│   ├── evaluate.py   # Precision/recall/F1, confusion matrix, report
│   ├── rag.py        # TF-IDF retriever, answer scoring, benchmark
│   └── cli.py        # Entry point: train, evaluate, benchmark, report
├── data/
│   ├── dataset.csv        # Generated labelled dataset (150 examples)
│   ├── knowledge_base.json  # 12 short help articles for RAG
│   └── rag_questions.json   # 12 benchmark questions with expected docs
├── tests/
│   ├── test_data.py    # Dataset generation and round-trip
│   ├── test_models.py  # Training, scoring, predictions
│   └── test_rag.py     # Retrieval, answer scoring, benchmark
├── train.py          # `python train.py` — run everything
├── requirements.txt
└── pyproject.toml
```

## Reproducibility

The dataset generator is seeded (`seed=42`), so the same 150 examples come out every time. Change the seed in `train.py` / `data.py` if you want a different sample. Everything runs offline — no model downloads, no external API calls.

## Running tests

```bash
pytest
```

Tests run offline in seconds; the models are trained on small generated samples inside the tests.

## Tech stack

Python 3.12, scikit-learn, NumPy, pytest.

## License

MIT — see [LICENSE](LICENSE).
