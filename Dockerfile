FROM nvidia/cuda:13.2.0-cudnn-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

WORKDIR /workspace/LTX-2

# ---------------------------------------------------------
# Sistema
# ---------------------------------------------------------

RUN apt-get update && apt-get install -y \
    python3 \
    python3-dev \
    python3-pip \
    build-essential \
    git \
    curl \
    wget \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------
# uv
# ---------------------------------------------------------

RUN curl -LsSf https://astral.sh/uv/install.sh | sh

ENV PATH="/root/.local/bin:${PATH}"

# ---------------------------------------------------------
# Código LTX-2
# ---------------------------------------------------------

COPY . .

# ---------------------------------------------------------
# Dependências LTX-2
#
# O projeto atual utiliza torch CUDA 13.2 e natten.
# ---------------------------------------------------------

RUN uv sync --frozen --extra natten

# ---------------------------------------------------------
# RunPod Serverless SDK
# ---------------------------------------------------------

RUN uv pip install runpod

# ---------------------------------------------------------
# Modelos
# ---------------------------------------------------------

ENV MODEL_DIR=/workspace/models/LTX-2.5

RUN mkdir -p ${MODEL_DIR}

# ---------------------------------------------------------
# Runtime
# ---------------------------------------------------------

ENV PYTHONUNBUFFERED=1

CMD ["uv", "run", "python", "-u", "handler.py"]
