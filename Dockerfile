# RadEmbedBench Dockerfile.
# Source of truth for both Docker (local Mac dev with Linux containers) and
# Apptainer (HPC). The apptainer.def bootstraps from this image.
#
# Build:
#   docker build -t radembedbench:0.0.1 .
# Run:
#   docker run --rm --gpus all -v "$PWD":/workspace radembedbench:0.0.1 \
#       python scripts/embed.py +experiment=smoke

ARG CUDA_TAG=12.1.1-cudnn8-runtime-ubuntu22.04
FROM nvidia/cuda:${CUDA_TAG}

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_INSTALL_DIR=/opt/uv-python \
    UV_CACHE_DIR=/opt/uv-cache \
    PATH="/opt/venv/bin:/root/.local/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        curl \
        git \
        git-lfs \
        wget \
        ssh \
        libgl1 \
        libglib2.0-0 \
        libjpeg-dev \
        libpng-dev \
        libtiff-dev \
        libsm6 \
        libxext6 \
    && rm -rf /var/lib/apt/lists/* \
    && git lfs install --system

RUN curl -LsSf https://astral.sh/uv/install.sh | sh \
    && ln -s /root/.local/bin/uv /usr/local/bin/uv \
    && ln -s /root/.local/bin/uvx /usr/local/bin/uvx

WORKDIR /workspace

COPY pyproject.toml uv.lock README.md ./
COPY radembedbench ./radembedbench
COPY scripts ./scripts
COPY configs ./configs

RUN uv venv /opt/venv --python 3.11 \
    && VIRTUAL_ENV=/opt/venv uv sync --frozen --extra gpu --extra tracking --extra medvlm --extra stats --extra dev

ENV VIRTUAL_ENV=/opt/venv \
    HYDRA_FULL_ERROR=1 \
    WANDB_DIR=/workspace/results/runs \
    HF_HOME=/workspace/.cache/huggingface

CMD ["python", "scripts/embed.py", "+experiment=smoke"]
