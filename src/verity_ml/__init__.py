"""VerityML — ML model evaluation and RAG benchmarking."""
from verity_ml.evaluate import evaluate_models, format_report
from verity_ml.models import MODELS, train_and_compare
from verity_ml.rag import RAGBenchmark, load_knowledge_base

__all__ = ["MODELS", "train_and_compare", "evaluate_models", "format_report", "RAGBenchmark", "load_knowledge_base"]
__version__ = "0.1.0"
