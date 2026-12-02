import os
import subprocess
import uuid
from pathlib import Path

import runpod


MODEL_DIR = Path(
    os.getenv(
        "MODEL_DIR",
        "/workspace/models/LTX-2.5"
    )
)


def handler(job):

    data = job.get("input", {})

    prompt = data.get("prompt")

    if not prompt:
        return {
            "error": "prompt is required"
        }

    output_dir = Path("/tmp/ltx")
    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        output_dir /
        f"{uuid.uuid4()}.mp4"
    )

    command = [
        "uv",
        "run",
        "python",
        "-m",
        "ltx_pipelines.distilled",

        "--transformer-path",
        str(
            MODEL_DIR /
            "diffusion_models" /
            "ltx-2.5-22b-distilled-transformer-bf16.safetensors"
        ),

        "--text-encoder-path",
        str(
            MODEL_DIR /
            "text_encoders" /
            "gemma4-12b-with-proj-ltx-2.5-bf16.safetensors"
        ),

        "--video-vae-path",
        str(
            MODEL_DIR /
            "vae" /
            "ltx-2.5-video-vae-bf16.safetensors"
        ),

        "--audio-vae-path",
        str(
            MODEL_DIR /
            "vae" /
            "ltx-2.5-audio-vae-bf16.safetensors"
        ),

        "--spatial-upsampler-path",
        str(
            MODEL_DIR /
            "latent_upscale_models" /
            "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"
        ),

        "--num-frames",
        str(data.get("num_frames", 121)),

        "--seed",
        str(data.get("seed", 42)),

        "--output-path",
        str(output_file),

        "--prompt",
        prompt,
    ]

    print("Executando LTX-2.5:")
    print(" ".join(command))

    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    print(result.stdout)

    if result.returncode != 0:
        return {
            "status": "error",
            "message": result.stdout,
        }

    return {
        "status": "success",
        "video": str(output_file),
        "prompt": prompt,
    }


runpod.serverless.start({
    "handler": handler
})
