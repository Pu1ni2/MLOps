# Image for the load study and for Locust's web UI
FROM python:3.14-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /loadtest
COPY requirements.txt .
RUN pip install -r requirements.txt
# docker-compose mounts the loadtest folder at /loadtest, so changes to it need no rebuild
