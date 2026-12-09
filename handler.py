import base64
import logging
import os
import resource
import shutil
import threading
import time
import traceback
import urllib.request
import uuid
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

from ltx_core.model.video_vae import AUTO_TILING  # noqa: E402
from ltx_pipelines.distilled import DistilledPipeline  # noqa: E402
from ltx_pipelines.utils.media_io import encode_media_segments  # noqa: E402
from ltx_pipelines.utils.model_paths import ModelPaths  # noqa: E402
from ltx_pipelines.utils.quantization_factory import QuantizationKind  # noqa: E402
from ltx_pipelines.utils.types import ImageConditioningInput, OffloadMode  # noqa: E402
import runpod  # noqa: E402
import torch  # noqa: E402

SERVICE_VERSION = "9-keyframes"

PROJECT_ROOT = Path(__file__).resolve().parent

REQUIRED_FILES = {
    "transformer": "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors",
    "text_encoder": "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
    "video_vae": "vae/ltx-2.5-video-vae-bf16.safetensors",
    "audio_vae": "vae/ltx-2.5-audio-vae-bf16.safetensors",
    "upsampler": "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
}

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

# Cached models do Runpod: o snapshot do repo HF fica em .../snapshots/<hash>/.
# O snapshot tem o mesmo layout do repo (diffusion_models/, text_encoders/, ...).
HF_CACHE_GLOBS = [
    "/runpod-volume/huggingface-cache/hub/models--Lightricks--LTX-2.5/snapshots/*",
    "/root/.cache/huggingface/hub/models--Lightricks--LTX-2.5/snapshots/*",
]

# O pipeline é carregado uma única vez por worker e reutilizado entre jobs.
# Com --offload cpu a primeira inferência lê os pesos do disco; as seguintes
# reutilizam o cache em RAM do próprio processo.
_pipeline: DistilledPipeline | None = None
_pipeline_key: tuple[str, str, str] | None = None
_effective_offload: str = ""
_effective_quantization: str = ""
_pipeline_lock = threading.Lock()
_inference_lock = threading.Lock()


def _is_model_dir(path: Path) -> bool:
    return all((path / rel).is_file() for rel in REQUIRED_FILES.values())


def find_model_dir(override=None) -> Path:
    candidates = []
    for value in (override, os.getenv("MODEL_DIR"), *CANDIDATE_DIRS):
        if value:
            candidate = Path(value)
            if candidate not in candidates:
                candidates.append(candidate)

    for pattern in HF_CACHE_GLOBS:
        for cached in sorted(Path("/").glob(pattern.lstrip("/")), reverse=True):
            if cached.is_dir() and cached not in candidates:
                candidates.insert(0, cached)

    for candidate in candidates:
        if _is_model_dir(candidate):
            return candidate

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


def _snap64(value: int) -> int:
    return max(64, int(round(int(value) / 64.0)) * 64)


def _load_input_image(value: str, output_dir: Path) -> tuple[Path, int, int]:
    """Aceita URL http(s), data URI ou base64 puro; salva como PNG RGB."""
    from PIL import Image  # import tardio: PIL só é necessário quando há imagem

    output_dir.mkdir(parents=True, exist_ok=True)
    raw = output_dir / f"input_{uuid.uuid4().hex}.bin"

    value = value.strip()

    looks_like_path = (
        value.startswith(("/", "file://", "\\\\"))
        or (len(value) > 1 and value[1] == ":" and value[0].isalpha())
    )
    if looks_like_path:
        raise ValueError(
            "o worker nao acessa arquivos locais; envie uma URL http(s), "
            "data URI (data:image/...;base64,...) ou base64 do conteudo"
        )

    if value.startswith("data:"):
        _, b64 = value.split(",", 1)
        raw.write_bytes(base64.b64decode(b64))
    elif value.startswith(("http://", "https://")):
        request = urllib.request.Request(value, headers={"User-Agent": "ltx-serverless/1.0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = response.read(20 * 1024 * 1024 + 1)
        if len(payload) > 20 * 1024 * 1024:
            raise ValueError("imagem maior que 20 MB")
        raw.write_bytes(payload)
    else:
        compact = "".join(value.split())
        compact += "=" * (-len(compact) % 4)
        try:
            raw.write_bytes(base64.b64decode(compact, validate=True))
        except Exception as exc:
            raise ValueError(
                "imagem invalida: envie URL http(s) ou base64/data URI valido"
            ) from exc

    with Image.open(raw) as img:
        rgb = img.convert("RGB")
        width, height = rgb.size
        path = output_dir / f"input_{uuid.uuid4().hex}.png"
        rgb.save(path)

    raw.unlink(missing_ok=True)
    return path, width, height


def _fit_size(width: int, height: int, max_side: int = 1024) -> tuple[int, int]:
    scale = min(1.0, max_side / max(width, height))
    return _snap64(round(width * scale)), _snap64(round(height * scale))


def _build_pipeline(model_dir: Path, quantization: str, offload: str) -> DistilledPipeline:
    model_paths = ModelPaths.from_split(
        transformer_path=str(model_dir / REQUIRED_FILES["transformer"]),
        text_encoder_path=str(model_dir / REQUIRED_FILES["text_encoder"]),
        video_vae_path=str(model_dir / REQUIRED_FILES["video_vae"]),
        audio_vae_path=str(model_dir / REQUIRED_FILES["audio_vae"]),
    )

    policy = None
    if quantization and quantization != "none":
        policy = QuantizationKind(quantization).to_policy(checkpoint_path=model_paths.transformer())

    offload_mode = OffloadMode[offload.upper()] if offload and offload != "none" else OffloadMode.NONE

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    return DistilledPipeline(
        model_paths=model_paths,
        spatial_upsampler_path=str(model_dir / REQUIRED_FILES["upsampler"]),
        loras=(),
        device=device,
        quantization=policy,
        offload_mode=offload_mode,
    )


def get_pipeline(model_dir: Path) -> tuple[DistilledPipeline, bool]:
    """Retorna o pipeline do worker, construindo-o só na primeira chamada."""
    global _pipeline, _pipeline_key

    global _effective_offload, _effective_quantization

    quantization = os.getenv("LTX_QUANTIZATION", "fp8-cast")
    offload = os.getenv("LTX_OFFLOAD") or _default_offload()
    _effective_offload = offload
    _effective_quantization = quantization
    key = (str(model_dir), quantization, offload)

    with _pipeline_lock:
        if _pipeline is not None and _pipeline_key == key:
            return _pipeline, False

        if _pipeline is not None:
            print(f"[handler] modelo mudou ({_pipeline_key} -> {key}); recarregando", flush=True)
            _pipeline = None
            _pipeline_key = None

        started = time.perf_counter()
        print(f"[handler] carregando pipeline de {model_dir} (quantization={quantization}, offload={offload})", flush=True)
        _pipeline = _build_pipeline(model_dir, quantization, offload)
        _pipeline_key = key
        print(f"[handler] pipeline carregado em {time.perf_counter() - started:.1f}s", flush=True)
        return _pipeline, True


def _default_offload() -> str:
    """Com VRAM suficiente, mantém os pesos na GPU (sem streaming por CPU)."""
    if not torch.cuda.is_available():
        return "cpu"
    total_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    return "none" if total_gb >= 46 else "cpu"


def _start_monitor(stop_event: threading.Event) -> threading.Thread:
    """Loga RSS e VRAM a cada 20s para mostrar onde o job esta parado."""

    def loop() -> None:
        while not stop_event.wait(20):
            rss_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
            if torch.cuda.is_available():
                alloc = torch.cuda.memory_allocated() / 1024**3
                reserved = torch.cuda.memory_reserved() / 1024**3
            else:
                alloc = reserved = 0.0
            print(f"[monitor] rss={rss_gib:.1f}GiB cuda_alloc={alloc:.1f}GiB cuda_reserved={reserved:.1f}GiB", flush=True)

    thread = threading.Thread(target=loop, daemon=True)
    thread.start()
    return thread


def _gpu_info() -> dict:
    if not torch.cuda.is_available():
        return {"available": False}
    props = torch.cuda.get_device_properties(0)
    return {
        "available": True,
        "name": props.name,
        "capability": f"{props.major}.{props.minor}",
        "total_gb": round(props.total_memory / 1024**3, 1),
    }


def _publish_video(output_file: Path) -> dict:
    published = {}

    volume_root = Path("/runpod-volume")
    if volume_root.is_dir():
        volume_dir = Path(os.getenv("OUTPUT_DIR", str(volume_root / "outputs")))
        try:
            volume_dir.mkdir(parents=True, exist_ok=True)
            destination = volume_dir / output_file.name
            # copyfile evita copystat/chmod, que o FUSE do volume global recusa (EPERM).
            shutil.copyfile(output_file, destination)
            published["video_path"] = str(destination)
        except OSError as exc:
            published["video_path_error"] = f"{type(exc).__name__}: {exc}"

    # RETURN_BASE64: "1" sempre inclui; "0" nunca; ausente inclui só quando a
    # cópia para o volume falhou e o arquivo é pequeno (teste/uso imediato).
    flag = os.getenv("RETURN_BASE64", "auto").lower()
    include = flag == "1" or (flag not in {"0", "false"} and output_file.stat().st_size <= 8 * 1024 * 1024)
    if include:
        published["video_base64"] = base64.b64encode(output_file.read_bytes()).decode("ascii")

    return published


def handler(job):
    data = job.get("input", {})
    prompt = data.get("prompt")
    if not prompt:
        return {"error": "prompt is required", "service_version": SERVICE_VERSION}

    try:
        model_dir = find_model_dir(data.get("model_dir"))
    except FileNotFoundError as exc:
        return {"status": "error", "message": str(exc), "service_version": SERVICE_VERSION}

    frame_rate = float(data.get("frame_rate", 24))
    num_frames = int(data.get("num_frames", 121))
    num_frames = max(9, min(num_frames, 961))

    output_dir = Path(os.getenv("OUTPUT_TMP_DIR", "/tmp/ltx"))
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"{uuid.uuid4()}.mp4"

    height_raw = data.get("height") or os.getenv("LTX_HEIGHT")
    width_raw = data.get("width") or os.getenv("LTX_WIDTH")

    image_ref = data.get("image") or data.get("image_url")
    input_image_path: Path | None = None
    input_image_size: list[int] | None = None
    image_mode = str(data.get("image_mode", "replace")).lower()

    if image_ref:
        try:
            input_image_path, image_w, image_h = _load_input_image(str(image_ref), output_dir)
        except Exception as exc:
            return {
                "status": "error",
                "message": f"Falha ao carregar a imagem: {type(exc).__name__}: {exc}",
                "service_version": SERVICE_VERSION,
            }
        input_image_size = [image_w, image_h]

        if width_raw and height_raw:
            width, height = _snap64(width_raw), _snap64(height_raw)
        elif width_raw:
            width = _snap64(width_raw)
            height = _snap64(round(width * image_h / image_w))
        elif height_raw:
            height = _snap64(height_raw)
            width = _snap64(round(height * image_w / image_h))
        else:
            width, height = _fit_size(image_w, image_h)
    else:
        width = _snap64(width_raw or "640")
        height = _snap64(height_raw or "384")

    images: list[ImageConditioningInput] = []
    image_frames_used: list[int] = []
    if input_image_path is not None:
        try:
            image_strength = float(data.get("image_strength", 1.0))
            frames_raw = data.get("image_frames")
            interval = data.get("image_keyframe_interval")

            if frames_raw:
                if isinstance(frames_raw, str):
                    frames = [int(part) for part in frames_raw.split(",") if part.strip()]
                else:
                    frames = [int(part) for part in frames_raw]
            elif interval:
                frames = list(range(0, num_frames, max(1, int(interval))))
            else:
                frames = [int(data.get("image_frame", 0))]

            for idx in sorted({f for f in frames if 0 <= f < num_frames}):
                # replace só é válido no frame 0 (início de um latent causal);
                # os demais frames funcionam como guide.
                if image_mode == "replace" and idx == 0:
                    images.append(ImageConditioningInput.replace(str(input_image_path), 0, image_strength))
                else:
                    images.append(ImageConditioningInput.guide(str(input_image_path), idx, image_strength))
                image_frames_used.append(idx)

            if not images:
                images = [ImageConditioningInput.replace(str(input_image_path), 0, image_strength)]
                image_frames_used = [0]
        except Exception as exc:
            return {
                "status": "error",
                "message": f"Condicionamento de imagem invalido: {exc}",
                "service_version": SERVICE_VERSION,
            }

    try:
        pipeline, loaded_now = get_pipeline(model_dir)
    except Exception:
        return {
            "status": "error",
            "message": "Falha ao carregar o pipeline:\n" + traceback.format_exc()[-4000:],
            "service_version": SERVICE_VERSION,
        }

    print(
        f"[handler] job prompt={prompt!r} frames={num_frames} {width}x{height} "
        f"seed={data.get('seed', 42)} loaded_now={loaded_now} "
        f"image={bool(input_image_path)} frames={image_frames_used}",
        flush=True,
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    started = time.perf_counter()
    first_segment_seconds: float | None = None

    def timed_segments(segments):
        nonlocal first_segment_seconds
        for segment in segments:
            if first_segment_seconds is None:
                first_segment_seconds = round(time.perf_counter() - started, 1)
            yield segment

    monitor_stop = threading.Event()
    _start_monitor(monitor_stop)

    # Um job por vez por worker: evita duas inferências disputando a GPU.
    with _inference_lock, torch.inference_mode():
        try:
            chunks, _, _ = pipeline.stream_chunks(
                prompt=prompt,
                seed=int(data.get("seed", 42)),
                height=height,
                width=width,
                frame_rate=frame_rate,
                images=images,
                num_frames=num_frames,
                vae_dtype=torch.bfloat16,
                tiling_config=AUTO_TILING,
            )
            encode_media_segments(
                timed_segments(chunks),
                fps=frame_rate,
                output_path=output_file,
                video_chunks_number=None,
            )
        except Exception:
            return {
                "status": "error",
                "message": traceback.format_exc()[-4000:],
                "service_version": SERVICE_VERSION,
            }
        finally:
            monitor_stop.set()
            torch.cuda.empty_cache()

    generation_seconds = round(time.perf_counter() - started, 1)

    payload = {
        "status": "success",
        "service_version": SERVICE_VERSION,
        "prompt": prompt,
        "model_dir": str(model_dir),
        "offload": _effective_offload or os.getenv("LTX_OFFLOAD", "cpu"),
        "quantization": _effective_quantization or os.getenv("LTX_QUANTIZATION", "fp8-cast"),
        "gpu": _gpu_info(),
        "gpu_peak_allocated_gb": (
            round(torch.cuda.max_memory_allocated() / 1024**3, 2) if torch.cuda.is_available() else None
        ),
        "input_image": str(input_image_path) if input_image_path is not None else None,
        "input_image_size": input_image_size,
        "image_mode": image_mode if input_image_path is not None else None,
        "image_frames_used": image_frames_used,
        "model_loaded_this_job": loaded_now,
        "generation_seconds": generation_seconds,
        "first_segment_seconds": first_segment_seconds,
        "video_local_path": str(output_file),
        "video_size_bytes": output_file.stat().st_size,
    }
    payload.update(_publish_video(output_file))
    return payload


print(f"[handler] {SERVICE_VERSION} iniciado gpu={_gpu_info()}", flush=True)
runpod.serverless.start({"handler": handler})
