# Primavista HTTP service on the CPU (ONNX Runtime; no PyTorch).
#
#   docker build -t primavista .
#   docker run --rm -p 8000:8000 --memory 4g --read-only --tmpfs /tmp:size=1g primavista
#   curl -F "files=@page.png" "http://localhost:8000/v1/read?format=mxl" -o score.mxl
#
# Settings (environment): PRIMAVISTA_WORKERS (reader processes, default 2),
# PRIMAVISTA_THREADS (network threads per reader, default 2), PRIMAVISTA_TIMEOUT,
# PRIMAVISTA_MAX_UPLOAD_MB, PRIMAVISTA_MAX_PAGES, PRIMAVISTA_MAX_PIXELS,
# PRIMAVISTA_API_KEY (if set, required as an X-API-Key header). See
# primavista/service/limits.py. Pin the base image by digest for reproducible builds:
#   docker buildx imagetools inspect python:3.12.10-slim-bookworm
FROM python:3.12.10-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# exact versions of every dependency (docker/requirements.txt), then the package itself
COPY docker/requirements.txt /tmp/requirements.txt
RUN pip install --no-deps -r /tmp/requirements.txt && rm /tmp/requirements.txt
COPY pyproject.toml README.md LICENSE /tmp/src/
COPY primavista /tmp/src/primavista
RUN pip install --no-deps /tmp/src && rm -rf /tmp/src \
    && pip check && python -c "import primavista.backends as b; assert 'onnx' in b.installed()"

RUN useradd --system --uid 10001 --home-dir /nonexistent --shell /usr/sbin/nologin primavista
USER 10001
ENV HOME=/tmp \
    PRIMAVISTA_BACKEND=onnx \
    PRIMAVISTA_WORKERS=2 \
    PRIMAVISTA_THREADS=2

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; r = urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4); sys.exit(0 if b'\"ok\"' in r.read() else 1)"]
CMD ["python", "-m", "primavista.service", "--host", "0.0.0.0", "--port", "8000"]
