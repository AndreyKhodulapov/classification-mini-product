import logging
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from app import config
from app.lemmatization import lemmatize, lemmatize_spacy
from app.train_baseline import RANDOM_STATE, split_data

logger = logging.getLogger(__name__)
LEMMATIZERS = {"simplemma": lemmatize, "spaCy": lemmatize_spacy}


def train_improved(
    data: pd.DataFrame, report_path: Path, baseline_result: tuple[Pipeline, str, float],
) -> tuple[Pipeline, str, float]:
    best_pipeline, best_method, baseline = baseline_result

    x_train, x_test, y_train, y_test = split_data(data)
    if y_train.value_counts().min() < config.cv_folds:
        raise ValueError("Недостаточно примеров каждого класса для стратифицированной CV")

    classes = sorted(data["label"].unique())
    macro_f1 = make_scorer(f1_score, labels=classes, average="macro", zero_division=0)
    cv = StratifiedKFold(n_splits=config.cv_folds, shuffle=True, random_state=RANDOM_STATE)
    baseline_experiment = (config.baseline_vectoriser, config.baseline_model, None)
    best_score = baseline

    with report_path.open("a", encoding="utf-8") as report:
        for use_grid in (False, True):
            for experiment in config.experiments:
                if not use_grid and experiment == baseline_experiment:
                    continue
                vectoriser_name, model_name, lemmatizer = experiment
                vectoriser_options = config.vectoriser_options[vectoriser_name].copy()
                method = f"{vectoriser_name} + {model_name}"
                if lemmatizer is not None:
                    vectoriser_options["preprocessor"] = LEMMATIZERS[lemmatizer]
                    method += f" + лемматизация ({lemmatizer})"

                pipeline = Pipeline([
                    ("vectoriser", config.vectorisers[vectoriser_name](**vectoriser_options)),
                    ("model", config.models[model_name](**config.model_options[model_name])),
                ])
                if use_grid:
                    method += " + GridSearchCV"
                    logger.info("Подбор гиперпараметров: %s", method)
                    search = GridSearchCV(
                        pipeline, config.model_grids[model_name], scoring=macro_f1, cv=cv,
                        error_score="raise",
                    )
                    search.fit(x_train, y_train)
                    pipeline = search.best_estimator_
                    logger.info("CV Macro F1: %.4f, параметры: %s", search.best_score_, search.best_params_)
                    method += " (" + ", ".join(
                        f"{key.removeprefix('model__')}={value}"
                        for key, value in search.best_params_.items()
                    ) + ")"
                else:
                    logger.info("Обучение: %s", method)
                    pipeline.fit(x_train, y_train)

                score = float(macro_f1(pipeline, x_test, y_test))
                improvement = f"{(score - baseline) / baseline:+.2%}" if baseline else "—"
                report.write(f"| {method} | {score:.4f} | {improvement} |\n")
                report.flush()
                logger.info("%s: Macro F1 %.4f, изменение к baseline %s", method, score, improvement)
                if score > best_score:
                    best_pipeline = pipeline
                    best_score = score
                    best_method = method

    logger.info("Лучший результат: %s, Macro F1 %.4f", best_method, best_score)
    return best_pipeline, best_method, best_score
