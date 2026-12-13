import joblib
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from app import config
from app.preprocessing import clean_text


def load_inference_pipeline() -> Pipeline:
    vectoriser = joblib.load(config.vectoriser_path)
    model = joblib.load(config.model_path)
    check_is_fitted(vectoriser)
    check_is_fitted(model)
    return Pipeline([
        ("vectoriser", vectoriser),
        ("model", model),
    ])


def predict_sentiment(text: str, pipeline: Pipeline) -> int:
    cleaned_text = clean_text(text)
    if not cleaned_text:
        raise ValueError("Введите текст новости")
    return int(pipeline.predict([cleaned_text])[0])
