# syntax=docker/dockerfile:1
# JJ AI 영상 - server edition (login, mobile app, automatic cleanup)
#   docker compose up -d --build        (see DEPLOY.md)
# Behind a TLS-inspecting company proxy, pass its CA for the build only (not stored in the image):
#   docker build --secret id=extra_ca,src=company-ca.crt .
ARG BASE_IMAGE=python:3.11-slim
FROM ${BASE_IMAGE}

# 1 = include Claude SDK + faster-whisper (voice subtitles). 0 = smaller image.
ARG WITH_AI=1

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OPENCV_LOG_LEVEL=ERROR \
    AIVIDEO_DATA=/data \
    AIVIDEO_CACHE=/data/cache \
    HF_HOME=/data/models \
    AIVIDEO_HOST=0.0.0.0 \
    AIVIDEO_PORT=7860

WORKDIR /app
COPY requirements.txt requirements-ai.txt requirements-server.txt ./
RUN --mount=type=secret,id=extra_ca,required=false \
    if [ -s /run/secrets/extra_ca ]; then export PIP_CERT=/run/secrets/extra_ca; fi \
 && pip install -r requirements-server.txt \
 && if [ "$WITH_AI" = "1" ]; then pip install -r requirements-ai.txt; fi

COPY assets ./assets
COPY aivideo ./aivideo
COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh \
 && useradd --create-home --uid 1000 --shell /usr/sbin/nologin app \
 && mkdir -p /data && chown app:app /data \
 && python -c "import aivideo.server.app, cv2, PIL, scipy, waitress"

VOLUME /data
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD python -c "import sys,urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:7860/healthz', timeout=4).status == 200 else 1)"

ENTRYPOINT ["entrypoint.sh"]
CMD ["python", "-m", "aivideo", "serve"]
