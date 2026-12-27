FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    PORT=8000

RUN apt-get update && \
    apt-get install -y --no-install-recommends libsndfile1 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir "fastapi>=0.115.0" "uvicorn[standard]>=0.30.0" "websockets>=13.0"

COPY src/ ./src/
COPY scripts/ ./scripts/
COPY web/ ./web/
COPY models/ ./models/

RUN pip install --no-cache-dir -e . --no-deps

EXPOSE 8000

CMD ["sh", "-c", "uvicorn web.backend.app:app --host 0.0.0.0 --port ${PORT}"]
