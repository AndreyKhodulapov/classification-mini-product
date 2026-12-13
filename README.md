# classification-mini-product

Обучение и предсказание тональности финансовых новостей. Датасет выбирается в `app/config.py`.

```bash
python -m app.main
python -m app.main --text "Shares rose after the earnings report" --text "The company cut its forecast"
```

При первом запуске приложение обучает модели и записывает отчёты в `reports/`. При повторном запуске оно проверяет SHA-256 файла датасета и настройки обучения по `storage/model_metadata.json`, затем загружает сохранённые модель и векторизатор или переобучает их. Каждый `--text` выводит одну метку тональности в порядке переданных аргументов.

- `report_from_app.txt` — сравнение методов по Macro F1.
- `confusion_matrix.png` — матрица ошибок лучшей модели на тестовой выборке.
- `error_analysis.txt` — частота ошибок и до пяти примеров на фактический класс.
- `full_errors_cases.txt` — все ошибки тестовой выборки с исходными текстами и метками.
