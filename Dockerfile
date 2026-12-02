FROM nvidia/cuda:13.2.0-cudnn-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

WORKDIR /workspace/LTX-2

# Dependências do sistema
RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    python3-dev \
    git \
    curl \
    wget \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Instala uv
RUN curl -LsSf https://astral.sh/uv/install.sh | sh

ENV PATH="/root/.local/bin:${PATH}"

# Copia o projeto
COPY . .

# Instala dependências do projeto
RUN uv sync --frozen --extra natten

# Instala RunPod SDK
RUN uv pip install runpod

# Diretório para modelos
RUN mkdir -p /workspace/models

ENV MODEL_DIR=/workspace/models

# Handler Serverless
CMD ["uv", "run", "python", "handler.py"]
