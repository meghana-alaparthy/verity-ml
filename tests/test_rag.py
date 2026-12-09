"""Tests for the RAG benchmark."""

from verity_ml.rag import RAGBenchmark, load_knowledge_base, load_questions

DOCS = [
    {"id": "d1", "title": "Password reset", "text": "To reset your password click Forgot password and use the reset link."},
    {"id": "d2", "title": "Refund policy", "text": "Refunds are available within 30 days of a charge if the service was not used."},
    {"id": "d3", "title": "Team members", "text": "Admins can add team members from Settings, then Team, by email invitation."},
]


def test_retrieve_returns_best_match_first():
    bench = RAGBenchmark(DOCS)
    results = bench.retrieve("How do I reset my password?", top_k=1)
    assert results[0]["id"] == "d1"
    assert results[0]["score"] > 0


def test_answer_score_counts_keyword_hits():
    bench = RAGBenchmark(DOCS)
    assert bench.answer_score("Reset your password with the reset link", ["reset", "password"]) == 1.0
    assert bench.answer_score("Reset your password", ["reset", "refund"]) == 0.5
    assert bench.answer_score("nothing relevant here", ["reset"]) == 0.0


def test_run_reports_retrieval_accuracy():
    bench = RAGBenchmark(DOCS)
    questions = [
        {"question": "How do I reset my password?", "expected_doc_id": "d1", "answer_keywords": ["reset"]},
        {"question": "How do I get a refund for a charge?", "expected_doc_id": "d2", "answer_keywords": ["refund"]},
    ]
    result = bench.run(questions)
    assert result["n_questions"] == 2
    assert result["accuracy_at_1"] == 1.0
    assert result["accuracy_at_3"] == 1.0
    assert result["mean_reciprocal_rank"] == 1.0
    assert len(result["details"]) == 2


def test_real_knowledge_base_benchmark():
    bench = RAGBenchmark(load_knowledge_base())
    result = bench.run(load_questions())
    assert result["n_questions"] == 12
    assert result["accuracy_at_1"] >= 0.75
    assert result["accuracy_at_3"] >= 0.9
