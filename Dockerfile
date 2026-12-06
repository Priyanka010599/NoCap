FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    PORT=8080

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY config.yaml ./
COPY src/ ./src/
COPY outputs/ ./outputs/
COPY validation/ ./validation/

EXPOSE 8080

CMD ["sh", "-c", "python -m src.cli ui --host 0.0.0.0 --port ${PORT:-8080}"]
