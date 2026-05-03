# syntax=docker/dockerfile:1.4
#
# CE-VAE: CPU-only Docker image for reproducible inference and tests.
# The image is intentionally small (~1.5 GB) so that it can be pulled and
# executed on a laptop without a GPU. For GPU training use the README
# instructions to install the CUDA wheels manually.
#
# Build:   docker build -t cevae:cpu .
# Run:     docker run --rm cevae:cpu                       # smoke-test
# Run:     docker run --rm -v "$PWD/output:/app/output" \
#               cevae:cpu python examples/quickstart.py    # demo inference

ARG PYTHON_VERSION=3.11
FROM python:${PYTHON_VERSION}-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    TORCH_HOME=/app/.cache/torch \
    HF_HUB_OFFLINE=1 \
    WANDB_MODE=disabled \
    PYTHONPATH=/app

# Minimal native libs needed by Pillow / OpenCV-headless / scikit-image.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install CPU PyTorch first (much smaller than the CUDA wheels: ~250 MB
# instead of ~2 GB). Pinning matches the versions used in the paper.
RUN pip install --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cpu \
        torch==2.2.0+cpu \
        torchvision==0.17.0+cpu

COPY requirements-docker.txt /app/requirements-docker.txt
RUN pip install --no-cache-dir -r requirements-docker.txt

# Copy the source code last so that small code edits don't bust the
# (heavy) dependency layer cache.
COPY . /app

# Pre-create cache & output dirs so they exist even when the image is run
# without volume mounts.
RUN mkdir -p /app/output /app/.cache/torch

# Default: run the reproducible smoke test (no checkpoint required).
CMD ["python", "RunCheckerTest.py"]
