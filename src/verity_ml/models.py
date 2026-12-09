"""Model training and comparison.

Two TF-IDF + classifier pipelines are trained on the same split and compared
head to head, so the report shows which one actually does better on this
data rather than assuming it.
"""

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

MODELS = {
    "logistic_regression": lambda: Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ]),
    "linear_svc": lambda: Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
        ("clf", LinearSVC(random_state=42)),
    ]),
    "random_forest": lambda: Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=2000)),
        ("clf", RandomForestClassifier(n_estimators=100, random_state=42)),
    ]),
}


def split_data(rows, test_size=0.25, seed=42):
    """Stratified train/test split of a list of {"text", "label"} dicts."""
    texts = [r["text"] for r in rows]
    labels = [r["label"] for r in rows]
    return train_test_split(texts, labels, test_size=test_size, random_state=seed, stratify=labels)


def train_and_compare(rows, test_size=0.25, seed=42):
    """Train every model in MODELS and return {name: fitted pipeline} plus the split."""
    x_train, x_test, y_train, y_test = split_data(rows, test_size=test_size, seed=seed)
    fitted = {name: build().fit(x_train, y_train) for name, build in MODELS.items()}
    return fitted, (x_test, y_test)


def predict(model, texts):
    """Predict labels for a list of texts with a fitted pipeline."""
    return list(model.predict(texts))
