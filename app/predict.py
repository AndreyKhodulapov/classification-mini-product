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


def classify_sentiment(
    text: str, pipeline: Pipeline, *, include_probabilities: bool = False,
) -> tuple[int, dict[int, float]]:
    cleaned_text = clean_text(text)
    if not cleaned_text:
        raise ValueError("Введите текст новости")
    inputs = [cleaned_text]
    prediction = int(pipeline.predict(inputs)[0])
    probabilities = {}
    if include_probabilities and hasattr(pipeline, "predict_proba"):
        scores = pipeline.predict_proba(inputs)[0]
        probabilities = {int(label): float(score) for label, score in zip(pipeline.classes_, scores, strict=True)}
    return prediction, probabilities


def predict_sentiment(text: str, pipeline: Pipeline) -> int:
    prediction, _ = classify_sentiment(text, pipeline)
    return prediction
