FROM nvidia/cuda:13.2.0-cudnn-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

WORKDIR /workspace/LTX-2

RUN apt-get update && apt-get install -y \
    python3 \
    python3-dev \
    python3-pip \
    build-essential \
    git \
    curl \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# uv
RUN curl -LsSf https://astral.sh/uv/install.sh | sh

ENV PATH="/root/.local/bin:$PATH"

# Código do LTX-2
COPY . .

# Dependências
RUN uv sync --frozen --extra natten

# RunPod
RUN uv pip install runpod

ENV MODEL_DIR=/workspace/models/LTX-2.5

RUN mkdir -p ${MODEL_DIR}

CMD ["uv", "run", "python", "-u", "handler.py"]
