# ── Stage 1: base image ──────────────────────────────────────────────────
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# System deps:
#   libjpeg-dev / libpng-dev  → Pillow image support
#   libgomp1                  → PyTorch OpenMP parallelism
#   wget                      → Docker healthcheck (BUG FIX: was missing)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libjpeg-dev \
        libpng-dev \
        libgomp1 \
        wget \
    && rm -rf /var/lib/apt/lists/*

# ── Stage 2: Python dependencies ─────────────────────────────────────────
FROM base AS deps

COPY requirements.txt .

# Install PyTorch CPU-only build first (keeps image ~2 GB smaller than CUDA)
# then install the rest of the requirements
RUN pip install torch==2.3.0 torchvision==0.18.0 \
        --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements.txt

# ── Stage 3: application ──────────────────────────────────────────────────
FROM deps AS app

COPY app/ ./app/

# Persistent data lives on named volumes; create dirs so app starts cleanly
RUN mkdir -p /app/datasets /app/trained_models

# Pre-download MobileNetV3-Small weights during build
# Weights → ~/.cache/torch/hub/checkpoints/ (stays in image layer)
RUN python -c "\
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights; \
m = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1); \
import torch; \
x = torch.randn(1, 3, 224, 224); \
out = m.features(x); \
print(f'Weights cached. Feature shape check: {out.shape}'); \
"

EXPOSE 8000

CMD ["uvicorn", "app.main:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "1", \
     "--log-level", "info"]
