# ============================================================================
# Stage 1: Build ReactJS + Tailwind CSS v4 Frontend (Vite)
# ============================================================================
FROM node:20-slim AS frontend-builder

WORKDIR /frontend

COPY frontend/package*.json ./
RUN npm ci

COPY frontend/ ./
# Use same-origin relative API path when served from the unified FastAPI server
ENV VITE_API_BASE_URL=/api/v1
RUN npm run build

# ============================================================================
# Stage 2: Python 3.12 FastAPI + XLM-RoBERTa NER + MiniLM + FAISS + EasyOCR
# ============================================================================
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MALLOC_ARENA_MAX=2 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 \
    NUMEXPR_NUM_THREADS=2

# System libraries required by OpenCV, PyMuPDF, FAISS OpenMP, and EasyOCR
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Run container as non-root user (uid=1000) for cloud security best practices
RUN useradd -m -u 1000 user

WORKDIR /app

# Install CPU-only PyTorch & Torchvision first so easyocr/transformers stay lean (~200 MB vs ~2.5 GB CUDA)
COPY requirements-deploy.txt ./
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchvision \
    && pip install --no-cache-dir -r requirements-deploy.txt

# Configure writable cache directories owned by uid=1000
ENV HOME=/home/user \
    HF_HOME=/home/user/.cache/huggingface \
    TORCH_HOME=/home/user/.cache/torch \
    EASYOCR_MODULE_PATH=/home/user/.EasyOCR \
    PATH="/home/user/.local/bin:${PATH}"

RUN mkdir -p /home/user/.cache/huggingface /home/user/.cache/torch /home/user/.EasyOCR /app/model_training \
    && chown -R user:user /home/user /app

USER user

# Optional build arg: when set (e.g. via `az acr build --build-arg HF_NER_MODEL_REPO=...`),
# pre-bakes XLM-RoBERTa NER + FAISS index into /app/model_training for ~10s cold starts
ARG HF_NER_MODEL_REPO=""
ENV HF_NER_MODEL_REPO=${HF_NER_MODEL_REPO}

COPY --chown=user:user deploy/prefetch_models.py /tmp/prefetch_models.py
RUN python /tmp/prefetch_models.py && rm -f /tmp/prefetch_models.py

# Copy FastAPI Backend and built React Frontend bundle
COPY --chown=user:user backend/ ./backend/
COPY --chown=user:user --from=frontend-builder /frontend/dist ./frontend/dist

EXPOSE 7860

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "7860"]
