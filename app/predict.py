import joblib
from sklearn.pipeline import Pipeline

from app import config
from app.preprocessing import clean_text


def load_inference_pipeline() -> Pipeline:
    return Pipeline([
        ("vectoriser", joblib.load(config.vectoriser_path)),
        ("model", joblib.load(config.model_path)),
    ])


def predict_sentiment(text: str, pipeline: Pipeline) -> int:
    cleaned_text = clean_text(text)
    if not cleaned_text:
        raise ValueError("Введите текст новости")
    return int(pipeline.predict([cleaned_text])[0])
