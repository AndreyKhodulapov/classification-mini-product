import logging

import pandas as pd

from app import config

logger = logging.getLogger(__name__)


def load_data() -> pd.DataFrame:
    dataset = config.name
    if dataset == "financial_phrasebank":
        path = config.datasets_dir / f"{dataset}.txt"
        separator = "@"
    else:
        path = config.datasets_dir / f"{dataset}.csv"
        separator = ","

    logger.info("Загрузка датасета %s", path)
    data = pd.read_csv(path, sep=separator, encoding="utf-8")
    logger.info("Загружено строк: %d, столбцов: %d", *data.shape)
    return data
