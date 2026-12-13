from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

project_root = Path(__file__).resolve().parents[1]
datasets_dir = project_root / "datasets"
model_path = project_root / "storage" / "best_model.joblib"
vectoriser_path = project_root / "storage" / "best_vectoriser.joblib"
report_path = project_root / "reports" / "report_from_app.txt"

name = "financial_sentiment_analysis"
SENTIMENT_LABELS = {"negative": 0, "positive": 1, "neutral": 2}
models = {"LogReg": LogisticRegression}
vectorisers = {"TF-IDF": TfidfVectorizer}
baseline_model = "LogReg"
baseline_vectoriser = "TF-IDF"
model_options = {"LogReg": {"max_iter": 200}}
vectoriser_options = {"TF-IDF": {"max_features": 5000, "ngram_range": (1, 2)}}
baseline_f1: float | None = None
