import logging
from pathlib import Path
import sys

# Поддержка запуска python app/main.py и python -m app.main.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.load_data import load_data
from app.preprocessing import preprocessing
from app.train_baseline import train_baseline

logger = logging.getLogger(__name__)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        data = load_data()
        prepared_data = preprocessing(data)
        train_baseline(prepared_data)
    except Exception:
        logger.exception("Запуск baseline завершился ошибкой")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
