# Production image: pinned interpreter, exactly pinned dependencies (mirrors pyproject.toml),
# non-root user, deterministic environment.
FROM python:3.12.10-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1

WORKDIR /app

# dependency layer first so code edits do not invalidate it
RUN pip install --no-deps \
        numpy==2.2.6 \
        pytest==8.3.4 iniconfig==2.0.0 packaging==24.2 pluggy==1.5.0

COPY pyproject.toml README.md ./
COPY src ./src
COPY tests ./tests

RUN useradd --create-home --uid 10001 engine && mkdir -p /app/output && chown -R engine /app
USER engine

# One command end-to-end: test suite, sample snapshot, 5k-bond stress run, benchmark.
CMD ["sh", "-c", "python -m pytest -p no:cacheprovider -q && python -m bond_engine demo"]
