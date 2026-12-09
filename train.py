#!/usr/bin/env python3
"""Train and evaluate VerityML models and run the RAG benchmark.

    python train.py [--output reports/evaluation.json] [--no-rag]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from verity_ml.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
