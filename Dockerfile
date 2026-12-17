# runtime: the image the API and the worker run (no test tools, no tests).
# test:    runtime plus pytest, ruff and the test suite (docker compose run --rm test).
FROM python:3.13-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install .

RUN useradd --create-home app && mkdir -p /app/workspace && chown -R app /app/workspace
USER app

EXPOSE 8000
CMD ["uvicorn", "orchestrator.api:app", "--host", "0.0.0.0", "--port", "8000"]


FROM runtime AS test

USER root
RUN pip install ".[dev]"
COPY tests ./tests
USER app
CMD ["pytest", "-q", "-p", "no:cacheprovider"]
