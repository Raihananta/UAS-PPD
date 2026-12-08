# Dockerfile siap pakai untuk lokal, Render, Hugging Face Spaces, Railway, maupun VPS
# Build dari root repositori:
#   docker build -f backend/Dockerfile -t food-price-backend .
# Run:
#   docker run -p 8000:8000 -v $(pwd)/backend/storage:/app/backend/storage food-price-backend

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000

WORKDIR /app

# Dependensi sistem minimal (libgomp1 dibutuhkan scikit-learn / OpenMP)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install dependensi ML & Backend terlebih dahulu agar layer cache Docker optimal
COPY requirements.txt ./requirements.txt
COPY backend/requirements-backend.txt ./backend/requirements-backend.txt
RUN pip install --upgrade pip \
    && pip install -r requirements.txt -r backend/requirements-backend.txt

# Salin modul ML, dataset, artefak, evaluasi, dan kode backend
COPY config.py preprocessing.py train.py inference.py ./
COPY artifacts ./artifacts
COPY data ./data
COPY evaluation ./evaluation
COPY backend/app ./backend/app
COPY backend/.env.example ./backend/.env.example

RUN mkdir -p /app/backend/storage

# Ekspos port default (bisa di-override via env PORT, mis. 7860 untuk Hugging Face Spaces)
EXPOSE 8000

CMD ["sh", "-c", "uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port ${PORT:-8000}"]
