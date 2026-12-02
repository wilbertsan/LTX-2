import os
import subprocess
import uuid

import runpod


MODEL_DIR = os.environ.get(
    "MODEL_DIR",
    "/workspace/models"
)


def handler(job):
    job_input = job.get("input", {})

    prompt = job_input.get("prompt")

    if not prompt:
        return {
            "error": "Missing 'prompt'"
        }

    num_frames = int(
        job_input.get("num_frames", 121)
    )

    seed = int(
        job_input.get("seed", 42)
    )

    output_name = f"{uuid.uuid4()}.mp4"
    output_path = f"/tmp/{output_name}"

    transformer = (
        f"{MODEL_DIR}/ltx-2.5/"
        "diffusion_models/"
        "ltx-2.5-22b-distilled-transformer-bf16.safetensors"
    )

    text_encoder = (
        f"{MODEL_DIR}/ltx-2.5/"
        "text_encoders/"
        "gemma4-12b-with-proj-ltx-2.5-bf16.safetensors"
    )

    video_vae = (
        f"{MODEL_DIR}/ltx-2.5/"
        "vae/"
        "ltx-2.5-video-vae-bf16.safetensors"
    )

    audio_vae = (
        f"{MODEL_DIR}/ltx-2.5/"
        "vae/"
        "ltx-2.5-audio-vae-bf16.safetensors"
    )

    spatial_upscaler = (
        f"{MODEL_DIR}/ltx-2.5/"
        "latent_upscale_models/"
        "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"
    )

    cmd = [
        "uv",
        "run",
        "python",
        "-m",
        "ltx_pipelines.distilled",

        "--transformer-path",
        transformer,

        "--text-encoder-path",
        text_encoder,

        "--video-vae-path",
        video_vae,

        "--audio-vae-path",
        audio_vae,

        "--spatial-upsampler-path",
        spatial_upscaler,

        "--num-frames",
        str(num_frames),

        "--seed",
        str(seed),

        "--output-path",
        output_path,

        "--prompt",
        prompt,
    ]

    try:
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=True,
        )

        print(result.stdout)

    except subprocess.CalledProcessError as e:
        return {
            "error": "LTX-2 generation failed",
            "output": e.stdout,
        }

    return {
        "status": "success",
        "video": output_path,
        "output": output_name,
    }


runpod.serverless.start({
    "handler": handler
})
