# ---------- image commune (API + dashboard, pipeline) ----------
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[boost,ts]"

COPY scripts ./scripts

# utilisateur non root
RUN useradd --create-home --uid 1000 talentia && mkdir -p data/raw data/processed data/external artifacts reports \
    && chown -R talentia:talentia /app
USER talentia

ENV DATA_DIR=/app/data ARTIFACTS_DIR=/app/artifacts REPORTS_DIR=/app/reports
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD curl -fs http://localhost:8000/health || exit 1
CMD ["uvicorn", "talentia.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
