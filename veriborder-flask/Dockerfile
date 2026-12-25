# VeriBorder AI: container image for Render (runtime: Docker)
FROM python:3.11-slim

# OMP_THREAD_LIMIT=1      Tesseract uses one thread: less RAM, and the free tier has under one core
# MALLOC_ARENA_MAX=2      glibc keeps fewer spare memory pools, so freed image memory is returned
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_THREAD_LIMIT=1 \
    MALLOC_ARENA_MAX=2 \
    PORT=10000

# Tesseract with its English model is the only system package needed. The "headless" OpenCV build
# does without the usual libGL and glib libraries.
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
# Draw the 12 test specimens once, while the image is built.
RUN python generate_specimens.py \
    && useradd --create-home app && chown -R app /app
USER app

EXPOSE 10000
# "sh -c" lets the shell fill in $PORT, "exec" makes gunicorn receive Render's stop signal.
# --worker-tmp-dir /dev/shm keeps gunicorn's heartbeat file in RAM.
CMD ["sh", "-c", "exec gunicorn app:app --bind 0.0.0.0:${PORT} --workers 1 --threads 2 --timeout 120 --worker-tmp-dir /dev/shm"]
