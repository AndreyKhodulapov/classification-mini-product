from itertools import product
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from app.word2vec import Word2VecVectorizer

project_root = Path(__file__).resolve().parents[1]
datasets_dir = project_root / "datasets"
model_path = project_root / "storage" / "best_model.joblib"
vectoriser_path = project_root / "storage" / "best_vectoriser.joblib"
metadata_path = model_path.with_name("model_metadata.json")
report_path = project_root / "reports" / "report_from_app.txt"

name = "financial_sentiment_analysis"
# Увеличивайте версию при изменении логики обучения или препроцессинга.
training_version = 1
SENTIMENT_LABELS = {"negative": 0, "positive": 1, "neutral": 2}
models = {
    "LogReg": LogisticRegression,
    "LogReg balanced": LogisticRegression,
    "LinearSVC": LinearSVC,
    "RandomForest": RandomForestClassifier,
}
vectorisers = {
    "TF-IDF": TfidfVectorizer,
    "TF-IDF (1–3)": TfidfVectorizer,
    "CountVectorizer": CountVectorizer,
    "Word2Vec": Word2VecVectorizer,
}
baseline_model = "LogReg"
baseline_vectoriser = "TF-IDF"
model_options = {
    "LogReg": {"max_iter": 200},
    "LogReg balanced": {"max_iter": 200, "class_weight": "balanced"},
    "LinearSVC": {"max_iter": 20000, "random_state": 42},
    "RandomForest": {"n_estimators": 100, "random_state": 42},
}
vectoriser_options = {
    "TF-IDF": {"max_features": 5000, "ngram_range": (1, 2)},
    "TF-IDF (1–3)": {"max_features": 5000, "ngram_range": (1, 3)},
    "CountVectorizer": {"max_features": 5000, "ngram_range": (1, 2)},
    "Word2Vec": {"vector_size": 100, "window": 5, "min_count": 2, "epochs": 15, "seed": 42},
}
model_grids = {
    "LogReg": {"model__C": [0.1, 1, 10], "model__max_iter": [2000]},
    "LogReg balanced": {"model__C": [0.1, 1, 10], "model__max_iter": [2000]},
    "LinearSVC": {"model__C": [0.1, 1, 10]},
    "RandomForest": {
        "model__n_estimators": [100, 200],
        "model__min_samples_leaf": [1, 2],
    },
}
lemmatizers = ("simplemma", "spaCy")
experiments = tuple(product(vectorisers, models, (None, *lemmatizers)))
cv_folds = 3
