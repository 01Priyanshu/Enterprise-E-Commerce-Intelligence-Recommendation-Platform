FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

RUN groupadd --gid 10001 retail \
    && useradd \
        --uid 10001 \
        --gid 10001 \
        --create-home \
        --shell /usr/sbin/nologin \
        retail

COPY requirements-v2.txt requirements-v2-dev.txt requirements-v2-linux.lock ./

RUN python -m pip install \
    --constraint requirements-v2-linux.lock \
    --requirement requirements-v2.txt

COPY --chown=retail:retail retail_v2/ ./retail_v2/

RUN find /app/retail_v2 -type f -exec chmod 0644 {} + \
    && mkdir -p /app/data/features /app/reports \
    && chown -R retail:retail /app/data /app/reports


FROM base AS test

RUN python -m pip install \
    --constraint requirements-v2-linux.lock \
    --requirement requirements-v2-dev.txt

COPY --chown=retail:retail tests/ ./tests/

RUN find /app/tests -type f -name '*.py' \
    -exec chmod 0644 {} +

USER retail

CMD ["python", "-m", "pytest", "tests/", "-q", "-p", "no:cacheprovider"]


FROM base AS runtime

USER retail

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=3).read()"

CMD ["python", "-m", "uvicorn", "retail_v2.api:app", "--host", "0.0.0.0", "--port", "8000"]