FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_OFFLINE=1 \
    XDG_CONFIG_HOME=/config \
    XDG_DATA_HOME=/state/data \
    XDG_STATE_HOME=/state/logs \
    XDG_RUNTIME_DIR=/run/scribe

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    mkvtoolnix \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir ".[all]" && \
    mkdir -p /config/scribe /data/inbox /data/output /data/archive /data/vault /state /run/scribe

VOLUME ["/data/inbox", "/data/output", "/data/archive", "/data/vault", "/state", "/root/.cache/huggingface"]

ENTRYPOINT ["scribe"]
CMD ["daemon"]
