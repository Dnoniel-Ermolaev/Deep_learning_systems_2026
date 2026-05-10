# syntax=docker/dockerfile:1.4

# Образ для проекта CE-VAE. CPU-only, под него же тесты гонять.

ARG PYTHON_VERSION=3.11
FROM python:${PYTHON_VERSION}-slim AS base

# Чтоб не плодились .pyc, логи шли сразу, pip не кэшировал.
# Треды фиксирую, чтобы не скакали результаты на разных машинах.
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

# Системные либы для opencv и openmp.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# PyTorch ставлю отдельно и из CPU-репо, иначе подтянет CUDA на 2 ГБ.
RUN pip install --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cpu \
        torch==2.2.0+cpu \
        torchvision==0.17.0+cpu

# requirements кладу до кода, чтобы кэш слоёв не сбивался при правках.
COPY requirements-docker.txt /app/requirements-docker.txt
RUN pip install --no-cache-dir -r requirements-docker.txt

COPY . /app

RUN mkdir -p /app/output /app/.cache/torch

# По умолчанию - смок-тест, он работает без чекпойнта.
CMD ["python", "RunCheckerTest.py"]
