# syntax=docker/dockerfile:1
# Inference image for the Deepfake Detector.
#
# Before building, models/ must contain deepfake_model.keras and deepfake_model.json
# (from `python -m ml.train`) and, recommended, face_detection_yunet_2023mar.onnx
# (from `python -m ml.download_models`). The build stops early if the model files are missing.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    PORT=8000
WORKDIR /srv

# Dependencies first, so this slow layer is cached when only code changes.
# constraints.txt is optional: save `pip freeze` from your working environment as constraints.txt
# next to this file to reproduce your exact TensorFlow / Keras versions inside the image.
COPY requirements.txt constraints.tx[t] ./
RUN if [ -f constraints.txt ]; then \
      pip install --no-cache-dir -r requirements.txt -c constraints.txt; \
    else \
      pip install --no-cache-dir -r requirements.txt; \
    fi

COPY app app
COPY deepfake deepfake
COPY models models
COPY wsgi.py .

# Fail the build now rather than shipping an app that starts "offline".
RUN for f in models/deepfake_model.keras models/deepfake_model.json; do \
      [ -f "$f" ] || { echo "ERROR: $f is missing. Train a model first (python -m ml.train)."; exit 1; }; \
    done; \
    [ -f models/face_detection_yunet_2023mar.onnx ] || \
      echo "WARNING: YuNet model not found; the weaker Haar detector will be used (run: python -m ml.download_models)."

RUN useradd --create-home --uid 1000 appuser
USER appuser
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/healthz' % os.environ.get('PORT', '8000'), timeout=4)"

# Platforms such as Cloud Run set $PORT; locally it defaults to 8000.
# One worker: every worker would load its own copy of the model, threads share it.
# --timeout 300: loading TensorFlow and the model on a small shared CPU can take a minute or more,
# and gunicorn kills a worker that hasn't finished starting within this time.
CMD exec gunicorn --workers 1 --threads 4 --timeout 300 --graceful-timeout 30 \
    --bind "0.0.0.0:${PORT}" --access-logfile - --error-logfile - wsgi:app
