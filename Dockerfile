FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    KOI_FRY_DB=/app/data/koi_fry_recall.sqlite3 \
    KOI_FRY_POLICY=/app/configs/quarantine_policy.json \
    KOI_FRY_POND_SEED=/app/configs/pond_stock_seed.json

WORKDIR /app

COPY pyproject.toml requirements.txt ./
COPY configs ./configs
COPY sample_data ./sample_data
COPY src ./src
COPY tests ./tests

RUN mkdir -p /app/data

EXPOSE 8000

CMD ["python3", "-m", "koi_fry_recall.server", "--host", "0.0.0.0", "--port", "8000"]
