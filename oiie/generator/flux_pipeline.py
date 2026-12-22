"""FLUX.1 Kontext generator: model loading and single-sample prediction.

The generator is FLUX.1 Kontext [dev] with the FLUX.1 [dev] text encoders and
autoencoder, the InstantX Union ControlNet in pose mode, and our generator LoRA.
It renders the reference subject in a target pose. All weights resolve under one
root (see ``oiie.paths``)::

    <weights>/FLUX.1-Kontext-dev/flux1-kontext-dev.safetensors
    <weights>/FLUX.1-dev/text_encoder/model.safetensors
    <weights>/FLUX.1-dev/text_encoder_2/
    <weights>/FLUX.1-dev/ae.safetensors
    <weights>/controlnet-union/diffusion_pytorch_model.safetensors
    <weights>/oiie/generator_lora.safetensors
"""

from __future__ import annotations

from pathlib import Path

import torch
from diffsynth.pipelines.flux_image_new import ControlNetInput, FluxImagePipeline, ModelConfig
from PIL import Image

DEFAULT_PROMPT = "The camera is viewed from a different angle. Person's appearance and pose is unchanged."

# Loaded in this order; DiffSynth detects each model type from its state dict.
_BASE_MODELS = ("controlnet", "kontext_dit", "text_encoder_1", "text_encoder_2", "vae")


def model_paths(weights: Path) -> dict[str, Path]:
    """Return the generator weight files under a weights root.

    Args:
        weights: Weights root.

    Returns:
        Mapping from model role to file or folder path.
    """
    return {
        "controlnet": weights / "controlnet-union" / "diffusion_pytorch_model.safetensors",
        "kontext_dit": weights / "FLUX.1-Kontext-dev" / "flux1-kontext-dev.safetensors",
        "text_encoder_1": weights / "FLUX.1-dev" / "text_encoder" / "model.safetensors",
        "text_encoder_2": weights / "FLUX.1-dev" / "text_encoder_2",
        "vae": weights / "FLUX.1-dev" / "ae.safetensors",
        "lora": weights / "oiie" / "generator_lora.safetensors",
    }


def load_flux_pipeline(
    weights: Path,
    device: str = "cuda",
    torch_dtype: torch.dtype = torch.bfloat16,
    lora_alpha: float = 1.0,
) -> FluxImagePipeline:
    """Load the Kontext + ControlNet pipeline and apply the generator LoRA.

    Args:
        weights: Weights root.
        device: Torch device for the pipeline.
        torch_dtype: Model dtype.
        lora_alpha: Scale of the generator LoRA.

    Returns:
        The DiffSynth ``FluxImagePipeline`` with the LoRA fused into the DiT.

    Raises:
        FileNotFoundError: If a weight file is missing.
    """
    paths = model_paths(Path(weights))
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing generator weights:\n  " + "\n  ".join(missing))
    pipe = FluxImagePipeline.from_pretrained(
        torch_dtype=torch_dtype,
        device=device,
        model_configs=[ModelConfig(path=str(paths[name])) for name in _BASE_MODELS],
    )
    pipe.load_lora(pipe.dit, str(paths["lora"]), alpha=lora_alpha)
    return pipe


def predict(
    pipe: FluxImagePipeline,
    reference: Image.Image,
    pose_image: Image.Image,
    *,
    width: int,
    height: int,
    seed: int,
    prompt: str = DEFAULT_PROMPT,
    num_inference_steps: int = 30,
    embedded_guidance: float = 3.5,
) -> Image.Image:
    """Generate one frame of the reference subject in the given pose.

    Args:
        pipe: Pipeline from ``load_flux_pipeline``.
        reference: Reference image (Kontext input); resized to ``(width, height)``.
        pose_image: Pose map at ``(width, height)`` for the ControlNet.
        width: Output width, a multiple of 16.
        height: Output height, a multiple of 16.
        seed: Seed of the initial noise.
        prompt: Text prompt.
        num_inference_steps: Number of sampling steps.
        embedded_guidance: FLUX embedded guidance scale.

    Returns:
        The generated image at ``(width, height)``.
    """
    return pipe(
        prompt=prompt,
        kontext_images=reference.resize((width, height), Image.Resampling.LANCZOS),
        embedded_guidance=embedded_guidance,
        controlnet_inputs=[ControlNetInput(image=pose_image, processor_id="pose")],
        seed=seed,
        height=height,
        width=width,
        num_inference_steps=num_inference_steps,
    )
