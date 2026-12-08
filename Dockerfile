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

# Dependências do LTX-2
RUN uv sync --extra natten

# RunPod
RUN uv pip install runpod

# Modelos: o handler detecta automaticamente o layout do volume
# (/runpod-volume/LTX-2.5, /runpod-volume/models/ltx-2.5, ...) ou usa
# MODEL_DIR se definido. Ajustes de memória podem ser sobrescritos no endpoint.
ENV LTX_OFFLOAD=cpu
ENV LTX_QUANTIZATION=fp8-cast
ENV LTX_WIDTH=640
ENV LTX_HEIGHT=384

CMD ["uv", "run", "python", "-u", "handler.py"]
