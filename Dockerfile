FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MPLBACKEND=Agg \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860 \
    CLASSIFICATION_ARTIFACTS_DIR=/app/artifacts

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && useradd --create-home --uid 10001 appuser \
    && install -d -o appuser -g appuser /app/artifacts /app/artifacts/storage /app/artifacts/reports

COPY app/ ./app/
COPY datasets/ ./datasets/

USER appuser
EXPOSE 7860
HEALTHCHECK --interval=10s --timeout=5s --start-period=30m \
    CMD python -c "from urllib.request import urlopen; urlopen('http://127.0.0.1:7860/', timeout=3).close()"
CMD ["python", "-m", "app.main", "--ui"]
