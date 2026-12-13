import gradio as gr
from sklearn.pipeline import Pipeline

from app import config
from app.predict import classify_sentiment


def build_ui(pipeline: Pipeline) -> gr.Blocks:
    def predict(text: str) -> tuple[str, str, str]:
        try:
            label, probabilities = classify_sentiment(text, pipeline, include_probabilities=True)
        except ValueError as error:
            return "", "", str(error)

        scores = "\n".join(
            f"{config.SENTIMENT_NAMES[class_id]} · {probability:.2%}"
            for class_id, probability in sorted(probabilities.items(), key=lambda item: -item[1])
        )
        return config.SENTIMENT_NAMES[label], scores, ""

    title = "Тональность финансовых новостей"
    with gr.Blocks(title=title, analytics_enabled=False) as demo:
        gr.Markdown(f"# {title}")
        with gr.Row():
            with gr.Column():
                headline = gr.Textbox(label="Англоязычный заголовок", lines=3)
                classify = gr.Button("Определить тональность", variant="primary")
                gr.Examples(
                    examples=[
                        ["Shares jumped after the company reported record profits."],
                        ["Operating profit fell by 40 percent as sales declined sharply."],
                        ["The company will publish its quarterly results on Tuesday."],
                    ],
                    inputs=headline,
                    label="Примеры заголовков",
                )
            with gr.Column():
                sentiment = gr.Textbox(label="Тональность", interactive=False)
                probabilities = gr.Textbox(
                    label="Вероятности по классам", lines=3, interactive=False,
                    visible=hasattr(pipeline, "predict_proba"),
                )
                validation = gr.Markdown()

        gr.Markdown("## Оценка модели на тестовой выборке")
        with gr.Row():
            gr.DownloadButton("Скачать отчёт об ошибках · TXT", value=config.error_analysis_path)
            gr.DownloadButton("Скачать матрицу ошибок · PNG", value=config.confusion_matrix_path)

        gr.on(
            triggers=[classify.click, headline.submit], fn=predict, inputs=headline,
            outputs=[sentiment, probabilities, validation], api_name="predict_sentiment",
        )
    return demo
