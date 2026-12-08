import base64
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

import runpod

PROJECT_ROOT = Path(__file__).resolve().parent

# Arquivos obrigatórios, relativos à pasta que contém os modelos.
REQUIRED_FILES = {
    "transformer": "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors",
    "text_encoder": "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
    "video_vae": "vae/ltx-2.5-video-vae-bf16.safetensors",
    "audio_vae": "vae/ltx-2.5-audio-vae-bf16.safetensors",
    "upsampler": "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
}

# O volume do RunPod é montado em /runpod-volume; o layout interno varia
# (models/ltx-2.5, LTX-2.5, ltx-2.5, ...). Testamos os caminhos mais comuns.
CANDIDATE_DIRS = [
    "/runpod-volume/LTX-2.5",
    "/runpod-volume/ltx-2.5",
    "/runpod-volume/models/LTX-2.5",
    "/runpod-volume/models/ltx-2.5",
    "/workspace/models/LTX-2.5",
    "/workspace/models/ltx-2.5",
    "/workspace/LTX-2.5",
    "/models/LTX-2.5",
    "/models/ltx-2.5",
]


def _is_model_dir(path: Path) -> bool:
    return all((path / rel).is_file() for rel in REQUIRED_FILES.values())


def find_model_dir(override=None):
    """Retorna a primeira pasta que contém todos os pesos obrigatórios."""
    candidates = []
    for value in (override, os.getenv("MODEL_DIR"), *CANDIDATE_DIRS):
        if value:
            candidate = Path(value)
            if candidate not in candidates:
                candidates.append(candidate)

    for candidate in candidates:
        if _is_model_dir(candidate):
            return candidate

    # Diagnóstico útil: mostra o que existe em cada caminho testado.
    details = []
    for candidate in candidates:
        if candidate.is_dir():
            try:
                entries = sorted(p.name for p in candidate.iterdir())[:10]
            except OSError as exc:
                entries = [f"<erro ao listar: {exc}>"]
            details.append(f"{candidate} (existe; conteúdo: {', '.join(entries) or 'vazio'})")
        else:
            details.append(f"{candidate} (não existe)")

    raise FileNotFoundError(
        "Modelos do LTX-2.5 não encontrados. Passe 'model_dir' no input ou "
        "defina MODEL_DIR no endpoint. Caminhos testados:\n- " + "\n- ".join(details)
    )


def _publish_video(output_file: Path) -> dict:
    """Torna o vídeo recuperável: volume persistente e/ou base64."""
    published = {}

    volume_root = Path("/runpod-volume")
    if volume_root.is_dir():
        volume_dir = Path(os.getenv("OUTPUT_DIR", str(volume_root / "outputs")))
        try:
            volume_dir.mkdir(parents=True, exist_ok=True)
            destination = volume_dir / output_file.name
            shutil.copy2(output_file, destination)
            published["video_path"] = str(destination)
        except OSError as exc:
            published["video_path_error"] = str(exc)

    if os.getenv("RETURN_BASE64", "0") == "1":
        published["video_base64"] = base64.b64encode(output_file.read_bytes()).decode("ascii")

    return published


def handler(job):
    data = job.get("input", {})
    prompt = data.get("prompt")

    if not prompt:
        return {"error": "prompt is required"}

    try:
        model_dir = find_model_dir(data.get("model_dir"))
    except FileNotFoundError as exc:
        return {"status": "error", "message": str(exc)}

    output_dir = Path(os.getenv("OUTPUT_TMP_DIR", "/tmp/ltx"))
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"{uuid.uuid4()}.mp4"

    command = [
        sys.executable,
        "-m",
        "ltx_pipelines.distilled",
        "--transformer-path", str(model_dir / REQUIRED_FILES["transformer"]),
        "--text-encoder-path", str(model_dir / REQUIRED_FILES["text_encoder"]),
        "--video-vae-path", str(model_dir / REQUIRED_FILES["video_vae"]),
        "--audio-vae-path", str(model_dir / REQUIRED_FILES["audio_vae"]),
        "--spatial-upsampler-path", str(model_dir / REQUIRED_FILES["upsampler"]),
        "--num-frames", str(data.get("num_frames", 121)),
        "--height", str(data.get("height", os.getenv("LTX_HEIGHT", "384"))),
        "--width", str(data.get("width", os.getenv("LTX_WIDTH", "640"))),
        "--seed", str(data.get("seed", 42)),
        "--output-path", str(output_file),
        "--prompt", prompt,
    ]

    # Em GPUs menores, FP8 + offload de CPU evita OOM.
    quantization = data.get("quantization", os.getenv("LTX_QUANTIZATION", "fp8-cast"))
    if quantization and quantization != "none":
        command += ["--quantization", quantization]

    offload = data.get("offload", os.getenv("LTX_OFFLOAD", "cpu"))
    if offload and offload != "none":
        command += ["--offload", offload]

    if data.get("frame_rate"):
        command += ["--frame-rate", str(data["frame_rate"])]

    print("Executando LTX-2.5:")
    print(" ".join(command), flush=True)

    env = os.environ.copy()
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    result = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    print(result.stdout, flush=True)

    if result.returncode != 0:
        return {
            "status": "error",
            "message": result.stdout[-4000:],
        }

    payload = {
        "status": "success",
        "prompt": prompt,
        "model_dir": str(model_dir),
        "video_local_path": str(output_file),
        "video_size_bytes": output_file.stat().st_size,
    }
    payload.update(_publish_video(output_file))
    return payload


runpod.serverless.start({"handler": handler})
