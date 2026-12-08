FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install Python dependencies first for better layer caching
COPY requirements.txt ./
RUN pip install --upgrade pip && pip install -r requirements.txt

# Copy application code and configuration (never copy .env or local secrets)
COPY pyproject.toml config.yaml .env.example README.md ./
COPY neuroroute ./neuroroute
COPY eval ./eval
COPY app ./app
COPY scripts ./scripts
COPY docs ./docs
COPY data/squad_sample.json ./data/squad_sample.json

RUN mkdir -p data eval/results

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

CMD ["streamlit", "run", "app/dashboard.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
