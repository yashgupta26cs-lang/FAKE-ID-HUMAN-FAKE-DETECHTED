# VeriBorder AI - container image for Render (Runtime: Docker)
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_THREAD_LIMIT=1 \
    PORT=10000

# System packages:
#   tesseract-ocr        OCR engine used by pytesseract (MRZ + ID text)
#   libgl1, libglib2.0-0 shared libraries OpenCV may load at import time
#   fonts-dejavu-core    monospace font so generate_samples.py renders a readable MRZ
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        tesseract-ocr \
        tesseract-ocr-eng \
        libgl1 \
        libglib2.0-0 \
        fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY . .

# Build the synthetic test documents into the image (served at /samples)
RUN python generate_samples.py && mkdir -p uploads static

EXPOSE 10000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "10000", "--workers", "1"]
