"""RAG benchmark: TF-IDF retrieval plus a simple answer-scoring step.

A small knowledge base of short help articles is indexed with TF-IDF. For
each benchmark question, the retriever returns the top-k most similar
documents, and the answer scorer checks whether the expected answer keywords
appear in the retrieved text. Retrieval accuracy is the share of questions
whose expected document is in the top-k results. No model downloads, no
external API — everything runs offline.
"""

import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DEFAULT_KB_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "knowledge_base.json"
DEFAULT_QUESTIONS_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "rag_questions.json"


def load_knowledge_base(path=DEFAULT_KB_PATH):
    """Load the knowledge base: a list of {"id", "title", "text"} dicts."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_questions(path=DEFAULT_QUESTIONS_PATH):
    """Load benchmark questions: {"question", "expected_doc_id", "answer_keywords"}."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class RAGBenchmark:
    """TF-IDF retriever over a fixed knowledge base."""

    def __init__(self, documents):
        self.documents = documents
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.doc_matrix = self.vectorizer.fit_transform([d["text"] for d in documents])

    def retrieve(self, question, top_k=3):
        """Return the top-k documents for a question, each with a score."""
        query_vec = self.vectorizer.transform([question])
        scores = cosine_similarity(query_vec, self.doc_matrix)[0]
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [
            {"id": self.documents[i]["id"], "title": self.documents[i]["title"],
             "score": float(scores[i]), "text": self.documents[i]["text"]}
            for i in ranked
        ]

    def answer_score(self, retrieved_text, answer_keywords):
        """Share of the expected answer keywords present in the retrieved text.

        A deliberately simple proxy for answer quality: if the retrieved
        passage contains the facts the answer needs, it scores well.
        """
        if not answer_keywords:
            return 0.0
        text = retrieved_text.lower()
        hits = sum(1 for kw in answer_keywords if kw.lower() in text)
        return hits / len(answer_keywords)

    def run(self, questions, top_k=3):
        """Benchmark every question. Returns a summary dict plus per-question detail."""
        details = []
        hits_at_1 = 0
        hits_at_k = 0
        reciprocal_ranks = []
        keyword_scores = []
        for q in questions:
            results = self.retrieve(q["question"], top_k=top_k)
            retrieved_ids = [r["id"] for r in results]
            expected = q["expected_doc_id"]
            if retrieved_ids and retrieved_ids[0] == expected:
                hits_at_1 += 1
            if expected in retrieved_ids:
                hits_at_k += 1
                reciprocal_ranks.append(1.0 / (retrieved_ids.index(expected) + 1))
            else:
                reciprocal_ranks.append(0.0)
            top_text = results[0]["text"] if results else ""
            kw_score = self.answer_score(top_text, q.get("answer_keywords", []))
            keyword_scores.append(kw_score)
            details.append({
                "question": q["question"],
                "expected_doc_id": expected,
                "retrieved_ids": retrieved_ids,
                "top_score": results[0]["score"] if results else 0.0,
                "answer_keyword_score": kw_score,
            })
        n = len(questions)
        return {
            "n_questions": n,
            "accuracy_at_1": hits_at_1 / n if n else 0.0,
            "accuracy_at_3": hits_at_k / n if n else 0.0,
            "mean_reciprocal_rank": sum(reciprocal_ranks) / n if n else 0.0,
            "answer_keyword_hit_rate": sum(keyword_scores) / n if n else 0.0,
            "details": details,
        }
