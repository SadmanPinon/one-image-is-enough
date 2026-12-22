"""Reward-guided particle sampler for pseudo-frame generation (App. A).

N particles run the deterministic flow-matching Euler sampler of the FLUX
pipeline. At resample points in the second half of the schedule, each particle's
clean estimate is decoded and scored by a reference-based reward (DINOv2 body
similarity to the reference image plus image sharpness). Particles are
resampled in proportion to the softmax of the standardized reward, and every
resampled particle gets fresh noise ("churn") so that copies of the same parent
diverge. The cost equals best-of-N: N model evaluations per step.

Flow-matching convention of the DiffSynth ``FlowMatchScheduler``::

    x_t   = (1 - s) * x0 + s * eps
    v     = eps - x0                     (model output)
    x0^   = x_t - s * v
    eps^  = x0^ + v
    Euler step:  x_next = x_t + v * (s_next - s)
    churn:       eps_mix = sqrt(1 - eta^2) * eps^ + eta * eps_fresh
                 x_next  = (1 - s_next) * x0^ + s_next * eps_mix

The churn keeps the marginal noise level at ``s_next`` and adds no model
evaluations.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from diffsynth.pipelines.flux_image_new import ControlNetInput
from torchvision import transforms


def load_dinov2(dinov2_dir: Path, device) -> torch.nn.Module:
    """Load DINOv2 ViT-B/14 from local files.

    Expects ``<dinov2_dir>/repo`` (the facebookresearch/dinov2 code, loaded as a
    local torch hub repo) and ``<dinov2_dir>/dinov2_vitb14_pretrain.pth``.

    Args:
        dinov2_dir: Folder holding the DINOv2 code and checkpoint.
        device: Torch device.

    Returns:
        The backbone in float32 eval mode.

    Raises:
        FileNotFoundError: If the code or checkpoint is missing.
    """
    repo = Path(dinov2_dir) / "repo"
    ckpt = Path(dinov2_dir) / "dinov2_vitb14_pretrain.pth"
    if not (repo / "hubconf.py").exists() or not ckpt.exists():
        raise FileNotFoundError(f"DINOv2 not found: expected {repo}/hubconf.py and {ckpt}")
    # Use PyTorch attention even if xformers is installed.
    os.environ["XFORMERS_DISABLED"] = "1"
    model = torch.hub.load(str(repo), "dinov2_vitb14", source="local", pretrained=False)
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    return model.to(device).float().eval()


class SubjectReward:
    """Reference-based reward: ``w_bodysim * z(DINO cos) + w_sharp * z(sharpness)``.

    Each term is standardized across the N candidates, so the weights are on a
    common scale. Body similarity is the cosine between DINOv2 ViT-B/14 features
    of a candidate and of the reference image. Sharpness is the variance of the
    Laplacian of the grayscale image.
    """

    def __init__(self, dinov2_dir: Path, device, w_bodysim: float = 1.0, w_sharp: float = 0.5):
        """Load DINOv2 and set the reward weights.

        Args:
            dinov2_dir: Folder holding the DINOv2 code and checkpoint.
            device: Torch device for DINOv2.
            w_bodysim: Weight of the body-similarity term.
            w_sharp: Weight of the sharpness term.
        """
        self.device = device
        self.w_b = float(w_bodysim)
        self.w_sharp = float(w_sharp)
        self.ref_feat = None
        self._dino = load_dinov2(dinov2_dir, device)
        self._tf = transforms.Compose([
            transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])

    def _feat(self, pil_list):
        x = torch.stack([self._tf(im.convert("RGB")) for im in pil_list]).to(self.device).float()
        with torch.no_grad():
            f = self._dino(x)
        return F.normalize(f.float(), p=2, dim=1)

    def set_reference(self, ref_pil):
        """Set the reference image that body similarity is measured against."""
        self.ref_feat = self._feat([ref_pil])

    @staticmethod
    def _sharpness(pil_list):
        out = []
        for im in pil_list:
            g = cv2.cvtColor(np.array(im.convert("RGB")), cv2.COLOR_RGB2GRAY)
            out.append(float(cv2.Laplacian(g, cv2.CV_64F).var()))
        return torch.tensor(out, dtype=torch.float32)

    @staticmethod
    def _z(t):
        t = t.float()
        return (t - t.mean()) / (t.std() + 1e-6)

    def score(self, pil_list) -> torch.Tensor:
        """Score candidate images.

        Args:
            pil_list: N candidate images.

        Returns:
            Reward of shape (N,); higher is better.
        """
        if self.ref_feat is None:
            raise RuntimeError("call set_reference() before score()")
        feats = self._feat(pil_list)
        r = torch.zeros(len(pil_list), device=feats.device)
        if self.w_b:
            r = r + self.w_b * self._z((feats * self.ref_feat).sum(dim=1))
        if self.w_sharp:
            r = r + self.w_sharp * self._z(self._sharpness(pil_list).to(feats.device))
        return r


@dataclass
class SamplerConfig:
    """Particle sampler settings. Defaults follow App. A of the paper.

    Attributes:
        n_particles: Number of particles N.
        t_start: Fraction of the schedule after which resampling starts.
        resample_pts: Number of resample points, evenly spaced after ``t_start``.
        tau: Softmax temperature on the standardized reward.
        churn: Fresh-noise fraction eta injected after each resample.
        seed: Base seed; particle i starts from seed ``seed + seed_stride * i``.
        seed_stride: Seed offset between particles (same as best-of-K).
    """

    n_particles: int = 8
    t_start: float = 0.5
    resample_pts: int = 3
    tau: float = 1.0
    churn: float = 0.5
    seed: int = 2
    seed_stride: int = 101


def resample_steps(num_steps: int, t_start: float, resample_pts: int) -> list[int]:
    """Return the step indices at which particles are resampled.

    The points are evenly spaced in ``[int(t_start * T), T - 2]``, so at least one
    step follows the last resample. With T=30, t_start=0.5 and 3 points this
    gives steps 18, 22 and 25.
    """
    back_start = int(t_start * num_steps)
    hi = max(back_start, num_steps - 2)
    if resample_pts < 1 or hi <= back_start:
        return []
    return sorted(set(int(round(back_start + (hi - back_start) * (k + 1) / (resample_pts + 1)))
                      for k in range(resample_pts)))


@torch.no_grad()
def sample_particles(pipe, *, prompt, kontext_image, pose_image, height, width,
                     num_inference_steps, embedded_guidance, cfg: SamplerConfig,
                     reward: SubjectReward, log=print):
    """Run the particle sampler and return all N final particles.

    The conditioning is built by the pipeline's own units, as in
    ``FluxImagePipeline.__call__`` with ``cfg_scale=1.0``, so each step runs one
    model pass per particle. The caller picks the final frame from the pool
    (ArcFace selection, ``select_arcface.py``).

    Args:
        pipe: Pipeline from ``flux_pipeline.load_flux_pipeline``.
        prompt: Text prompt.
        kontext_image: Reference image at ``(width, height)``.
        pose_image: Pose map at ``(width, height)``.
        height: Output height.
        width: Output width.
        num_inference_steps: Number of sampling steps T.
        embedded_guidance: FLUX embedded guidance scale.
        cfg: Sampler settings.
        reward: Reward with the reference already set.
        log: Logging function.

    Returns:
        List of N PIL images at ``(width, height)``, in particle order.
    """
    dev, dtype = pipe.device, pipe.torch_dtype
    controlnet_inputs = [ControlNetInput(image=pose_image, processor_id="pose")]

    pipe.scheduler.set_timesteps(num_inference_steps, denoising_strength=1.0, shift=None)
    inputs_posi = {"prompt": prompt}
    inputs_nega = {"negative_prompt": ""}
    inputs_shared = {
        "cfg_scale": 1.0, "embedded_guidance": embedded_guidance, "t5_sequence_length": 512,
        "input_image": None, "denoising_strength": 1.0, "height": height, "width": width,
        "seed": cfg.seed, "rand_device": "cpu", "sigma_shift": None,
        "num_inference_steps": num_inference_steps,
        "multidiffusion_prompts": (), "multidiffusion_masks": (), "multidiffusion_scales": (),
        "kontext_images": kontext_image, "controlnet_inputs": controlnet_inputs,
        "ipadapter_images": None, "ipadapter_scale": 1.0,
        "eligen_entity_prompts": None, "eligen_entity_masks": None,
        "eligen_enable_on_negative": False, "eligen_enable_inpaint": False,
        "infinityou_id_image": None, "infinityou_guidance": 1.0,
        "flex_inpaint_image": None, "flex_inpaint_mask": None, "flex_control_image": None,
        "flex_control_strength": 0.5, "flex_control_stop": 0.5,
        "value_controller_inputs": None, "step1x_reference_image": None,
        "nexus_gen_reference_image": None, "lora_encoder_inputs": None, "lora_encoder_scale": 1.0,
        "tea_cache_l1_thresh": None,
        "tiled": False, "tile_size": 128, "tile_stride": 64,
        "progress_bar_cmd": (lambda x: x),
    }
    for unit in pipe.units:
        inputs_shared, inputs_posi, inputs_nega = pipe.unit_runner(unit, pipe, inputs_shared, inputs_posi, inputs_nega)

    # The VAE decoder stays on the device to decode clean estimates inside the loop.
    pipe.load_models_to_device(list(pipe.in_iteration_models) + ["vae_decoder"])
    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}

    timesteps = pipe.scheduler.timesteps
    sigmas = pipe.scheduler.sigmas
    T = len(timesteps)
    H8, W8 = height // 8, width // 8

    particles = [pipe.generate_noise((1, 16, H8, W8), seed=cfg.seed + cfg.seed_stride * i, rand_device="cpu")
                 for i in range(cfg.n_particles)]
    resample_at = resample_steps(T, cfg.t_start, cfg.resample_pts)
    churn_gen = torch.Generator(device="cpu").manual_seed(cfg.seed + 7777)

    def _decode(latent):
        img = pipe.vae_decoder(latent, device=dev, tiled=False)
        return pipe.vae_output_to_image(img)

    log(f"[sampler] N={cfg.n_particles} T={T} resample_at={resample_at} churn={cfg.churn} tau={cfg.tau}")

    # Every step is a deterministic Euler step; churn is applied once per resample point.
    x0_cache = [None] * cfg.n_particles
    v_cache = [None] * cfg.n_particles
    for pid, t in enumerate(timesteps):
        tt = t.unsqueeze(0).to(dtype=dtype, device=dev)
        sigma = float(sigmas[pid])
        sigma_next = float(sigmas[pid + 1]) if pid + 1 < T else 0.0
        for i in range(cfg.n_particles):
            inputs_shared["latents"] = particles[i]
            v = pipe.model_fn(**models, **inputs_shared, **inputs_posi, timestep=tt, progress_id=pid)
            x0_cache[i] = particles[i] - sigma * v
            v_cache[i] = v
            particles[i] = particles[i] + v * (sigma_next - sigma)

        if pid in resample_at and sigma_next > 0 and cfg.n_particles > 1:
            imgs = [_decode(x0_cache[i]) for i in range(cfg.n_particles)]
            r = reward.score(imgs).float()
            z = (r - r.mean()) / (r.std() + 1e-6) / max(cfg.tau, 1e-6)
            w = torch.softmax(z, dim=0)
            idx = [int(k) for k in torch.multinomial(w, cfg.n_particles, replacement=True)]
            new_parts = []
            for k in idx:
                if cfg.churn > 0:
                    eps_fresh = torch.randn(x0_cache[k].shape, generator=churn_gen, device="cpu",
                                            dtype=torch.float32).to(device=dev, dtype=dtype)
                    eps_hat = x0_cache[k] + v_cache[k]
                    eps_mix = (1.0 - cfg.churn ** 2) ** 0.5 * eps_hat + cfg.churn * eps_fresh
                    new_parts.append((1.0 - sigma_next) * x0_cache[k] + sigma_next * eps_mix)
                else:
                    new_parts.append(particles[k].clone())
            particles = new_parts
            log(f"[sampler] resample at step {pid}: rewards={[round(float(x), 4) for x in r]} kept={idx}")

    finals = [_decode(particles[i]) for i in range(cfg.n_particles)]
    rf = reward.score(finals).float()
    log(f"[sampler] final rewards={[round(float(x), 4) for x in rf]}")
    pipe.load_models_to_device([])
    return finals
