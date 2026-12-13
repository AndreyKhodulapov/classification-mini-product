import logging
from math import ceil

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from app import config

logger = logging.getLogger(__name__)

TEST_SIZE = 0.2
RANDOM_STATE = 42


def split_data(data: pd.DataFrame):
    labels = data["label"]
    class_counts = labels.value_counts()
    n_classes = len(class_counts)
    n_test = ceil(len(data) * TEST_SIZE)
    if n_classes < 2 or class_counts.min() < 2 or min(n_test, len(data) - n_test) < n_classes:
        raise ValueError("Недостаточно данных по классам для стратифицированного разбиения 80/20")

    return train_test_split(
        data["text_clean"], labels, test_size=TEST_SIZE,
        random_state=RANDOM_STATE, stratify=labels,
    )


def evaluate_pipeline(data: pd.DataFrame, vectoriser, model) -> tuple[Pipeline, float]:
    x_train, x_test, y_train, y_test = split_data(data)
    logger.info("Обучение %s + %s: train=%d, test=%d",
                type(vectoriser).__name__, type(model).__name__, len(x_train), len(x_test))
    pipeline = Pipeline([("vectoriser", vectoriser), ("model", model)])
    pipeline.fit(x_train, y_train)
    predictions = pipeline.predict(x_test)
    classes = sorted(data["label"].unique())
    logger.info("Отчёт по классам:\n%s", classification_report(
        y_test, predictions, labels=classes, zero_division=0,
    ))
    score = float(f1_score(y_test, predictions, labels=classes, average="macro", zero_division=0))
    logger.info("Macro F1: %.4f", score)
    return pipeline, score


def train_baseline(data: pd.DataFrame) -> Pipeline:
    model_class = config.models.get(config.baseline_model, LogisticRegression)
    model_name = config.baseline_model if config.baseline_model in config.models else "LogReg"
    if model_name != config.baseline_model:
        logger.warning("Модель %s отсутствует в конфиге, используется LogReg", config.baseline_model)

    vectoriser_class = config.vectorisers[config.baseline_vectoriser]
    pipeline, score = evaluate_pipeline(
        data,
        vectoriser=vectoriser_class(**config.vectoriser_options.get(config.baseline_vectoriser, {})),
        model=model_class(**config.model_options.get(model_name, {})),  # type: ignore
    )

    save_components(pipeline)

    config.report_path.parent.mkdir(parents=True, exist_ok=True)
    config.report_path.write_text(
        "| Метод | Macro F1 | Улучшение |\n"
        "|-------|----------|-----------|\n"
        f"| Baseline {config.baseline_vectoriser} + {model_name} | {score:.2f} | - |\n",
        encoding="utf-8",
    )
    config.baseline_f1 = score
    logger.info("Отчёт записан в %s", config.report_path)
    return pipeline


def save_components(pipeline: Pipeline) -> None:
    config.model_path.parent.mkdir(parents=True, exist_ok=True)
    config.vectoriser_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline.named_steps["model"], config.model_path)
    joblib.dump(pipeline.named_steps["vectoriser"], config.vectoriser_path)
    logger.info("Модель сохранена в %s", config.model_path)
    logger.info("Векторизатор сохранён в %s", config.vectoriser_path)
