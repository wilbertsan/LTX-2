import base64
import logging
import os
import resource
import shutil
import subprocess
import threading
import time
import traceback
import urllib.request
import uuid
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

from ltx_core.loader import LTXV_LORA_COMFY_RENAMING_MAP, LoraPathStrengthAndSDOps  # noqa: E402
from ltx_core.model.video_vae import AUTO_TILING  # noqa: E402
from ltx_pipelines.distilled import DistilledPipeline  # noqa: E402
from ltx_pipelines.ic_lora import ICLoraPipeline, ICLoraStageConfig  # noqa: E402
from ltx_pipelines.utils.constants import DISTILLED_SIGMA_VALUES  # noqa: E402
from ltx_pipelines.utils.media_io import encode_media_segments  # noqa: E402
from ltx_pipelines.utils.model_paths import ModelPaths  # noqa: E402
from ltx_pipelines.utils.quantization_factory import QuantizationKind  # noqa: E402
from ltx_pipelines.utils.types import ImageConditioningInput, OffloadMode  # noqa: E402
import runpod  # noqa: E402
import torch  # noqa: E402

SERVICE_VERSION = "12-ingredients-attn"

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

# Permite trocar para o adapter 2.3 (usado pelo workflow oficial 2.5) via env:
#   INGREDIENTS_REPO=Lightricks/LTX-2.3-22b-IC-LoRA-Ingredients
#   INGREDIENTS_FILE=ltx-2.3-22b-ic-lora-ingredients-0.9.safetensors
INGREDIENTS_REPO = os.getenv("INGREDIENTS_REPO", "Lightricks/LTX-2.5-22b-IC-LoRA-Ingredients")
INGREDIENTS_FILE = os.getenv("INGREDIENTS_FILE", "ltx-2.5-22b-ic-lora-ingredients-0.9.safetensors")

# O pipeline é carregado uma única vez por worker e reutilizado entre jobs.
# Com --offload cpu a primeira inferência lê os pesos do disco; as seguintes
# reutilizam o cache em RAM do próprio processo.
_pipeline: object | None = None
_pipeline_key: tuple | None = None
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


def _ingredients_lora_path() -> Path:
    override = os.getenv("INGREDIENTS_LORA_PATH")
    if override and Path(override).is_file():
        return Path(override)

    candidates = [Path("/runpod-volume/loras"), Path("/tmp/ltx/loras")]
    target = None
    for base in candidates:
        candidate = base / INGREDIENTS_FILE
        if candidate.is_file() and candidate.stat().st_size > 100 * 1024 * 1024:
            return candidate

    token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
    if not token:
        raise RuntimeError(
            "IC-LoRA Ingredients nao encontrado. Defina HF_TOKEN no endpoint e aceite os "
            f"termos em https://huggingface.co/{INGREDIENTS_REPO}"
        )

    from huggingface_hub import hf_hub_download

    last_error = None
    for base in candidates:
        try:
            base.mkdir(parents=True, exist_ok=True)
            if target is None:
                print(f"[handler] baixando IC-LoRA Ingredients para {base}", flush=True)
                downloaded = hf_hub_download(
                    repo_id=INGREDIENTS_REPO,
                    filename=INGREDIENTS_FILE,
                    local_dir=str(base),
                    token=token,
                )
                return Path(downloaded)
        except Exception as exc:  # tenta o proximo diretorio
            last_error = exc
            print(f"[handler] falha ao baixar em {base}: {exc}", flush=True)

    raise RuntimeError(f"nao foi possivel baixar o IC-LoRA Ingredients: {last_error}")


def _lora_metadata(lora_path: Path) -> dict:
    try:
        from safetensors import safe_open

        with safe_open(str(lora_path), framework="pt") as handle:
            metadata = handle.metadata() or {}
        return {k: v for k, v in metadata.items() if k in {"reference_downscale_factor", "reference_temporal_scale_factor"}}
    except Exception as exc:
        return {"error": str(exc)}


def _make_static_video(sheet: Path, width: int, height: int, num_frames: int, fps: float, out_dir: Path) -> Path:
    """Repete a reference sheet em um video estatico no tamanho alvo (fundo preto)."""
    out = out_dir / f"ref_{uuid.uuid4().hex}.mp4"
    vf = (
        f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black,format=yuv420p"
    )
    command = [
        "ffmpeg", "-y", "-loop", "1", "-i", str(sheet),
        "-frames:v", str(num_frames), "-r", str(fps),
        "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
        str(out),
    ]
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if result.returncode != 0:
        raise RuntimeError("ffmpeg falhou ao montar o video de referencia: " + result.stdout[-2000:])
    return out


def _build_pipeline(
    model_dir: Path,
    quantization: str,
    offload: str,
    mode: str = "distilled",
    lora_path: Path | None = None,
) -> object:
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
    spatial_upsampler_path = str(model_dir / REQUIRED_FILES["upsampler"])

    if mode == "ingredients":
        if lora_path is None:
            raise ValueError("modo ingredients exige o LoRA")
        return ICLoraPipeline(
            model_paths=model_paths,
            spatial_upsampler_path=spatial_upsampler_path,
            loras=[LoraPathStrengthAndSDOps(str(lora_path), 1.0, LTXV_LORA_COMFY_RENAMING_MAP)],
            device=device,
            quantization=policy,
            offload_mode=offload_mode,
            stages=(
                ICLoraStageConfig(
                    resolution_divisor=1,
                    apply_ic_lora=True,
                    sigmas=tuple(DISTILLED_SIGMA_VALUES),
                ),
            ),
        )

    return DistilledPipeline(
        model_paths=model_paths,
        spatial_upsampler_path=spatial_upsampler_path,
        loras=(),
        device=device,
        quantization=policy,
        offload_mode=offload_mode,
    )


def get_pipeline(
    model_dir: Path,
    mode: str = "distilled",
    lora_path: Path | None = None,
) -> tuple[object, bool]:
    """Retorna o pipeline do worker, construindo-o só na primeira chamada."""
    global _pipeline, _pipeline_key

    global _effective_offload, _effective_quantization

    quantization = os.getenv("LTX_QUANTIZATION", "fp8-cast")
    offload = os.getenv("LTX_OFFLOAD") or _default_offload()
    _effective_offload = offload
    _effective_quantization = quantization
    key = (str(model_dir), quantization, offload, mode, str(lora_path) if lora_path else "")

    with _pipeline_lock:
        if _pipeline is not None and _pipeline_key == key:
            return _pipeline, False

        if _pipeline is not None:
            print(f"[handler] modelo mudou ({_pipeline_key} -> {key}); recarregando", flush=True)
            _pipeline = None
            _pipeline_key = None

        started = time.perf_counter()
        print(
            f"[handler] carregando pipeline de {model_dir} "
            f"(mode={mode}, quantization={quantization}, offload={offload})",
            flush=True,
        )
        _pipeline = _build_pipeline(model_dir, quantization, offload, mode=mode, lora_path=lora_path)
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

    mode = str(data.get("pipeline") or data.get("mode") or "distilled").lower()
    if mode not in {"distilled", "ingredients"}:
        return {
            "status": "error",
            "message": f"modo invalido: {mode!r} (use 'distilled' ou 'ingredients')",
            "service_version": SERVICE_VERSION,
        }

    frame_rate = float(data.get("frame_rate", 24))
    num_frames = int(data.get("num_frames", 121))
    num_frames = max(9, min(num_frames, 961))

    output_dir = Path(os.getenv("OUTPUT_TMP_DIR", "/tmp/ltx"))
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"{uuid.uuid4()}.mp4"

    height_raw = data.get("height") or os.getenv("LTX_HEIGHT")
    width_raw = data.get("width") or os.getenv("LTX_WIDTH")

    image_ref = data.get("image") or data.get("image_url")
    if mode == "ingredients":
        image_ref = data.get("reference_sheet") or data.get("sheet") or image_ref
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

    lora_path: Path | None = None
    reference_video: Path | None = None
    video_conditioning: list[tuple[str, float]] = []

    if mode == "ingredients":
        if input_image_path is None:
            return {
                "status": "error",
                "message": "modo ingredients exige 'reference_sheet' (imagem da folha de personagem)",
                "service_version": SERVICE_VERSION,
            }
        reference_mode = str(data.get("reference_mode", "guide")).lower()
        reference_strength = float(data.get("conditioning_strength", 1.0))
        try:
            lora_path = _ingredients_lora_path()
            if reference_mode == "video":
                # modo antigo: folha repetida como video de condicionamento
                reference_video = _make_static_video(
                    input_image_path, width, height, num_frames, frame_rate, output_dir
                )
                images = []
            else:
                # guia oficial: imagem unica fora do clip (attention conditioning)
                reference_frame = int(data.get("reference_frame", 0))
                images = [
                    ImageConditioningInput.guide(
                        str(input_image_path), reference_frame, reference_strength
                    )
                ]
        except Exception as exc:
            return {
                "status": "error",
                "message": f"Falha ao preparar o IC-LoRA Ingredients: {type(exc).__name__}: {exc}",
                "service_version": SERVICE_VERSION,
            }

        if reference_mode == "video":
            video_conditioning = [(str(reference_video), reference_strength)]

        sheet_description = data.get("sheet_description")
        if sheet_description:
            prompt = f"Reference sheet: {sheet_description} Generated video: {prompt}"
        elif "reference sheet:" not in prompt.lower():
            prompt = (
                "Reference sheet: character reference sheet with the person's face, full body, "
                "wardrobe and setting shown on a black background. Generated video: " + prompt
            )

    try:
        pipeline, loaded_now = get_pipeline(model_dir, mode=mode, lora_path=lora_path)
    except Exception:
        return {
            "status": "error",
            "message": "Falha ao carregar o pipeline:\n" + traceback.format_exc()[-4000:],
            "service_version": SERVICE_VERSION,
        }

    print(
        f"[handler] job mode={mode} prompt={prompt!r} frames={num_frames} {width}x{height} "
        f"seed={data.get('seed', 42)} loaded_now={loaded_now} "
        f"image={bool(input_image_path)} frames={image_frames_used} "
        f"lora={lora_path is not None}",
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
            call_kwargs = dict(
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
            if mode == "ingredients":
                if reference_mode == "video":
                    call_kwargs["video_conditioning"] = video_conditioning
                call_kwargs["conditioning_attention_strength"] = float(
                    data.get("attention_strength", 1.0)
                )
            chunks, _, _ = pipeline.stream_chunks(**call_kwargs)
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
        "mode": mode,
        "lora_path": str(lora_path) if lora_path is not None else None,
        "reference_video": str(reference_video) if reference_video is not None else None,
        "reference_mode": str(data.get("reference_mode", "guide")) if mode == "ingredients" else None,
        "attention_strength": float(data.get("attention_strength", 1.0)) if mode == "ingredients" else None,
        "lora_metadata": _lora_metadata(lora_path) if lora_path is not None else None,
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
        "reference_frame": int(data.get("reference_frame", 0)) if mode == "ingredients" else None,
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
