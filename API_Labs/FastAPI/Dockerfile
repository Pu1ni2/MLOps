# The lab's image, in two stages:
#   test - the packages plus pytest; docker-compose mounts the lab folder into it to run the tests
#   api  - the API: its packages, its code and the model it serves (what you would deploy).
#          It is the last stage, so a plain "docker build" makes it.
FROM python:3.14-slim AS base
# No .pyc files, logs printed straight away, no pip cache or pip version check.
# PYTHON_CONTEXT_AWARE_WARNINGS: scikit-learn resets Python's warning filters around each tree of the forest. By default
# those filters are shared by all threads, so threads running the model at the same time mix them up and flood the log
# with warnings. This Python 3.14 option gives each thread its own filters.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHON_CONTEXT_AWARE_WARNINGS=1 \
    PYTHONPATH=/app/src
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

FROM base AS test
COPY requirements-dev.txt .
RUN pip install -r requirements-dev.txt
CMD ["pytest"]

FROM base AS api
COPY data/ data/
COPY src/ src/
# Train the model during the build (a few seconds): models/model.skops and models/model_card.json
RUN python -m penguin_api.train --out models
# Run as a normal user, not root
RUN useradd --create-home --uid 10001 api
USER api
EXPOSE 8000
# --no-access-log: the API writes its own log line for each request
CMD ["uvicorn", "penguin_api.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
