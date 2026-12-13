import logging
import re

import pandas as pd
from pandas.api.types import is_numeric_dtype

from app.config import SENTIMENT_LABELS

logger = logging.getLogger(__name__)


def clean_text(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", str(text).lower())
    return re.sub(r"\s+", " ", text).strip()


def preprocessing(data: pd.DataFrame) -> pd.DataFrame:
    data = data.rename(columns={"Sentence": "text", "Sentiment": "sentiment"})
    missing_columns = {"text", "sentiment"} - set(data.columns)
    if missing_columns:
        raise ValueError(f"Отсутствуют столбцы: {', '.join(sorted(missing_columns))}")

    logger.info("Препроцессинг: %d строк на входе", len(data))
    data = data.dropna(subset=["text"])
    full_duplicates = data.duplicated().sum()
    rows_before = len(data)
    data = data.drop_duplicates(subset=["text"]).copy()
    raw_text_duplicates = rows_before - len(data)

    data["text_clean"] = data["text"].map(clean_text)
    data = data.loc[data["text_clean"].ne("")]
    rows_before = len(data)
    data = data.drop_duplicates(subset=["text_clean"]).copy()
    clean_text_duplicates = rows_before - len(data)
    logger.info(
        "Удалено строк-дубликатов: %d. По исходному тексту: %d, "
        "включая полные дубликаты строк: %d. По очищенному тексту: %d",
        raw_text_duplicates + clean_text_duplicates,
        raw_text_duplicates,
        full_duplicates,
        clean_text_duplicates,
    )

    data["word_count_clean"] = data["text_clean"].str.split().str.len()
    data["char_count"] = data["text_clean"].str.len()
    data["dollar_count"] = data["text_clean"].str.count(r"\$")

    sentiment = data["sentiment"]
    if sentiment.isna().any():
        raise ValueError("В столбце sentiment есть пропуски")
    labels = sentiment if is_numeric_dtype(sentiment) else sentiment.map(SENTIMENT_LABELS)
    valid_labels = labels.isin(SENTIMENT_LABELS.values())
    if not valid_labels.all():
        invalid_labels = sentiment.loc[~valid_labels].unique().tolist()
        raise ValueError(f"Неизвестные метки тональности: {invalid_labels}")
    data["label"] = labels.astype(int)
    logger.info("После очистки: %d строк, распределение классов: %s",
                len(data), data["label"].value_counts().sort_index().to_dict())
    return data
