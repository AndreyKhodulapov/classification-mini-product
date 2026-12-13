from pathlib import Path
from typing import TextIO

from matplotlib.figure import Figure
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.pipeline import Pipeline

from app.config import SENTIMENT_NAMES, confusion_matrix_path, error_analysis_path
from app.train_baseline import split_data


def write_cases(report: TextIO, cases: pd.DataFrame, label_names: dict[int, str]) -> None:
    for case in cases.itertuples():
        report.write(
            f"Строка {case.Index} | {label_names[case.actual]} → {label_names[case.predicted]}\n{case.text}\n\n"
        )


def analyze_errors(
    data: pd.DataFrame, pipeline: Pipeline, report_dir: Path, *, dataset: str, method: str,
) -> None:
    _, x_test, _, y_test = split_data(data)
    predictions = pipeline.predict(x_test)
    label_names = SENTIMENT_NAMES
    labels = sorted(label_names)
    matrix = confusion_matrix(y_test, predictions, labels=labels)

    figure = Figure(figsize=(7, 6), layout="constrained")
    axes = figure.subplots()
    ConfusionMatrixDisplay(matrix, display_labels=[label_names[label] for label in labels]).plot(
        ax=axes, cmap="Blues", colorbar=False, values_format="d",
    )
    axes.set(title=f"Confusion matrix — {dataset}", xlabel="Предсказанный класс", ylabel="Фактический класс")
    figure.savefig(report_dir / confusion_matrix_path.name, dpi=160)

    cases = pd.DataFrame({"text": data.loc[y_test.index, "text"], "actual": y_test, "predicted": predictions})
    errors = cases.loc[cases["actual"].ne(cases["predicted"])]
    header = (
        f"Датасет: {dataset}\nМодель: {method}\n"
        f"Ошибок на тесте: {len(errors)} из {len(y_test)} ({len(errors) / len(y_test):.1%})\n"
        "Строки пронумерованы с 0 по порядку записей в датасете.\n\n"
    )

    with (report_dir / "full_errors_cases.txt").open("w", encoding="utf-8") as report:
        report.write(header)
        write_cases(report, errors, label_names)

    with (report_dir / error_analysis_path.name).open("w", encoding="utf-8") as report:
        report.write(header)
        report.write("Ошибки по фактическим классам\n")
        errors_by_class = []
        for label in labels:
            class_errors = errors.loc[errors["actual"].eq(label)]
            errors_by_class.append((label, class_errors))
            class_size = int(y_test.eq(label).sum())
            rate = f"{len(class_errors) / class_size:.1%}" if class_size else "—"
            report.write(f"{label_names[label]}: {len(class_errors)} из {class_size} ({rate})\n")

        report.write("\nПары ошибочных меток (фактическая → предсказанная)\n")
        for (actual, predicted), count in errors.value_counts(["actual", "predicted"]).items():
            report.write(f"{label_names[actual]} → {label_names[predicted]}: {count}\n")
        if errors.empty:
            report.write("Ошибок нет.\n")

        report.write("\nПримеры ошибок по фактическим классам\n")
        for label, class_errors in errors_by_class:
            report.write(f"\n{label_names[label]}\n")
            if class_errors.empty:
                report.write("Ошибок нет.\n")
            write_cases(report, class_errors.head(5), label_names)
