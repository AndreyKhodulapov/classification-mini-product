import argparse
from fcntl import LOCK_EX, flock
from hashlib import sha256
import json
import logging
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import joblib
from sklearn.pipeline import Pipeline

# Поддержка запуска python app/main.py и python -m app.main.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import config
from app.load_data import get_dataset_path
from app.predict import load_inference_pipeline, predict_sentiment

logger = logging.getLogger(__name__)


def training_identity(path: Path, contents: bytes) -> dict[str, str | int]:
    settings = {
        "labels": config.SENTIMENT_LABELS,
        "baseline": (config.baseline_vectoriser, config.baseline_model),
        "models": {name: cls.__qualname__ for name, cls in config.models.items()},
        "vectorisers": {name: cls.__qualname__ for name, cls in config.vectorisers.items()},
        "model_options": config.model_options,
        "vectoriser_options": config.vectoriser_options,
        "model_grids": config.model_grids,
        "experiments": config.experiments,
        "cv_folds": config.cv_folds,
    }
    return {
        "dataset": path.name,
        "dataset_sha256": sha256(contents).hexdigest(),
        "training_version": config.training_version,
        "training_config_sha256": sha256(json.dumps(settings, sort_keys=True).encode("utf-8")).hexdigest(),
    }


def load_cached_pipeline(identity: dict[str, str | int], *, require_reports: bool = False) -> Pipeline | None:
    try:
        metadata = json.loads(config.metadata_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        logger.info("Метаданные модели отсутствуют")
        return None
    except (OSError, ValueError) as error:
        logger.warning("Не удалось прочитать метаданные модели: %s", error)
        return None

    if not isinstance(metadata, dict) or any(metadata.get(key) != value for key, value in identity.items()):
        logger.info("Изменились данные или настройки обучения")
        return None

    if require_reports and not all(path.is_file() for path in (config.error_analysis_path, config.confusion_matrix_path)):
        logger.info("Файлы анализа ошибок отсутствуют")
        return None

    try:
        pipeline = load_inference_pipeline()
    except Exception as error:
        logger.warning("Не удалось загрузить сохранённую модель: %s", error)
        return None
    logger.info("Загружена сохранённая модель для инференса: %s", metadata.get("method", config.model_path.name))
    return pipeline


def train_pipeline(path: Path, contents: bytes, identity: dict[str, str | int]) -> Pipeline:
    from app.error_analysis import analyze_errors
    from app.load_data import load_data
    from app.preprocessing import preprocessing
    from app.train_baseline import train_baseline
    from app.train_improved import train_improved

    data = preprocessing(load_data(path, contents=contents))
    config.report_path.parent.mkdir(parents=True, exist_ok=True)
    with (
        TemporaryDirectory(dir=config.metadata_path.parent, prefix=".training-") as storage_tmp,
        TemporaryDirectory(dir=config.report_path.parent, prefix=".training-") as reports_tmp,
    ):
        storage_dir, report_dir = Path(storage_tmp), Path(reports_tmp)
        comparison_path = report_dir / config.report_path.name
        logger.info("Обучение бейзлайна")
        baseline = train_baseline(data, comparison_path)
        logger.info("Запуск экспериментов по улучшению бейзлайна")
        pipeline, method, score = train_improved(data, comparison_path, baseline)
        logger.info("Анализ ошибок лучшей модели")
        analyze_errors(data, pipeline, report_dir, dataset=path.name, method=method)

        model = storage_dir / config.model_path.name
        vectoriser = storage_dir / config.vectoriser_path.name
        metadata = storage_dir / config.metadata_path.name
        joblib.dump(pipeline.named_steps["model"], model)
        joblib.dump(pipeline.named_steps["vectoriser"], vectoriser)
        metadata.write_text(
            json.dumps({**identity, "method": method, "macro_f1": score}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        # Метаданные публикуются последними, чтобы прерванный запуск не оставил запись о готовой модели.
        config.metadata_path.unlink(missing_ok=True)
        for report in report_dir.iterdir():
            report.replace(config.report_path.parent / report.name)
        model.replace(config.model_path)
        vectoriser.replace(config.vectoriser_path)
        metadata.replace(config.metadata_path)

    logger.info("Модель сохранена в %s, отчёты в %s", config.model_path.parent, config.report_path.parent)
    return pipeline


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("gensim").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description="Обучение и инференс тональности финансовых новостей")
    parser.add_argument("--text", action="append", default=[], help="Текст новости. Аргумент можно повторять.")
    parser.add_argument("--ui", action="store_true", help="Запустить веб-интерфейс Gradio.")
    args = parser.parse_args(argv)

    demo = None
    try:
        if args.ui:
            from app.ui import build_ui

        config.metadata_path.parent.mkdir(parents=True, exist_ok=True)
        with config.metadata_path.with_name(".training.lock").open("a") as lock:
            flock(lock, LOCK_EX)
            dataset_path = get_dataset_path()
            contents = dataset_path.read_bytes()
            identity = training_identity(dataset_path, contents)
            pipeline = load_cached_pipeline(identity, require_reports=args.ui)
            if pipeline is None:
                pipeline = train_pipeline(dataset_path, contents, identity)
            if args.ui:
                # Gradio копирует отчёты в свой кеш до снятия блокировки обучения.
                demo = build_ui(pipeline)
    except Exception:
        logger.exception("Не удалось подготовить модель")
        return 1

    try:
        for news in args.text:
            print(config.SENTIMENT_NAMES[predict_sentiment(news, pipeline)])
    except ValueError as error:
        logger.error("Ошибка инференса: %s", error)
        return 1
    if demo is not None:
        demo.launch(share=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
