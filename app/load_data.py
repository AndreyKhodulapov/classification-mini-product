from io import BytesIO
import logging
from pathlib import Path

import pandas as pd

from app import config

logger = logging.getLogger(__name__)


def get_dataset_path() -> Path:
    dataset = config.name
    suffix = ".txt" if dataset == "financial_phrasebank" else ".csv"
    return config.datasets_dir / f"{dataset}{suffix}"


def load_data(path: Path | None = None, *, contents: bytes | None = None) -> pd.DataFrame:
    path = path if path is not None else get_dataset_path()
    separator = "@" if path.suffix == ".txt" else ","
    logger.info("Загрузка датасета %s", path)
    source = path if contents is None else BytesIO(contents)
    data = pd.read_csv(source, sep=separator, encoding="utf-8")
    logger.info("Загружено строк: %d, столбцов: %d", *data.shape)
    return data
