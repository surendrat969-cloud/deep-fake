# Root Dockerfile for 100% Free Hugging Face Spaces (Docker SDK, 16 GB RAM CPU)
# Also works on Railway, Render, Fly.io, and VPS deployments.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/backend:/app \
    STORAGE_DIR=/app/storage \
    ML_WEIGHTS_DIR=/app/ml/weights \
    HF_HOME=/tmp/hf_cache \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first to keep image size small and fast
COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --upgrade pip \
    && pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r /app/backend/requirements.txt

COPY backend/app /app/backend/app
COPY ml /app/ml
COPY scripts/download_models.py /app/scripts/download_models.py

# Pre-create writable directories for Hugging Face Spaces non-root user (UID 1000)
RUN mkdir -p /app/storage/uploads/images \
             /app/storage/uploads/videos \
             /app/storage/uploads/audio \
             /app/storage/frames \
             /app/storage/heatmaps \
             /app/storage/spectrograms \
             /app/storage/reports \
             /app/ml/weights \
    && chmod -R 777 /app/storage /app/ml/weights

# Download Apache-2.0 ViT & Wav2Vec2 models at build time so cold starts are instant
RUN python /app/scripts/download_models.py

EXPOSE 7860

CMD ["sh", "-c", "uvicorn app.main:app --app-dir /app/backend --host 0.0.0.0 --port ${PORT:-7860}"]
