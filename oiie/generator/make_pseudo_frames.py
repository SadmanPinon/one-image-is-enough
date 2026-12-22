"""Generate pseudo-frame candidates for one subject (generator env).

For every key pose except the reference, the generator renders the reference
subject in that pose, conditioned on the reference image and the pose map with
face keypoints. Two samplers are available:

- ``guided`` (default): the reward-guided particle sampler; all N particles are
  written as candidates.
- ``bestofk``: K independent samples with seeds ``seed + 101 * j``.

The candidates are then scored by ``oiie.generator.select_arcface`` (animator
env), which writes the training data for the subject adapter.

Inputs, in ``<work>/<subject>/``: ``frame_data.pkl``,
``dw_pose_with_foot_with_face.pkl`` and ``keyposes.txt`` (frame indices, the
reference index first). Outputs, in ``<work>/<subject>/pseudo/candidates/``:
``<key>_cand<j>.jpg`` for each key pose and candidate, ``_reference.jpg`` and
``manifest.json``.

Example::

    python -m oiie.generator.make_pseudo_frames --subject_dir <work>/<subject> --weights_dir <weights>
"""

from __future__ import annotations

import argparse
import io
import json
import pickle
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from oiie.generator.flux_pipeline import DEFAULT_PROMPT, load_flux_pipeline, predict
from oiie.generator.particle_sampler import SamplerConfig, SubjectReward, sample_particles
from oiie.paths import weights_dir


def read_keyposes(path: Path) -> list[int]:
    """Read frame indices separated by commas, spaces or newlines."""
    return [int(tok) for tok in re.split(r"[,\s]+", path.read_text().strip()) if tok]


def native_size(img: Image.Image) -> tuple[int, int]:
    """Return the generation size: longest side at most 1024, both sides multiples of 16."""
    w0, h0 = img.size
    scale = min(1024 / max(w0, h0), 1.0)
    return (max(16, round(w0 * scale / 16) * 16), max(16, round(h0 * scale / 16) * 16))


def seed_everything(seed: int) -> None:
    """Seed the Python, NumPy and torch global generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    weights = weights_dir(args.weights_dir)

    subject_dir = args.subject_dir
    out_dir = subject_dir / "pseudo" / "candidates"
    out_dir.mkdir(parents=True, exist_ok=True)

    indices = read_keyposes(args.keyposes or subject_dir / "keyposes.txt")
    ref_idx, pseudo_idxs = indices[0], indices[1:]

    with open(subject_dir / "frame_data.pkl", "rb") as f:
        frames = pickle.load(f)
    with open(subject_dir / "dw_pose_with_foot_with_face.pkl", "rb") as f:
        poses_wf = pickle.load(f)
    keys = sorted(frames.keys())

    pipe = load_flux_pipeline(weights, device=args.device)

    reward = cfg = None
    if args.sampler == "guided":
        reward = SubjectReward(weights / "dinov2", args.device, w_bodysim=args.w_bodysim, w_sharp=args.w_sharp)
        cfg = SamplerConfig(n_particles=args.particles, t_start=args.t_start, resample_pts=args.resample_pts,
                            tau=args.tau, churn=args.churn, seed=args.seed)
        print(f"[pseudo] guided sampler: {cfg}", flush=True)

    reference = Image.open(io.BytesIO(frames[keys[ref_idx]])).convert("RGB")
    native = reference.size
    size = (args.width, args.height) if (args.width and args.height) else native_size(reference)
    if reward is not None:
        reward.set_reference(reference)
    print(f"[pseudo] reference f{ref_idx:03d}, generating {pseudo_idxs} at {size[0]}x{size[1]}", flush=True)

    n_cand = args.particles if args.sampler == "guided" else max(1, args.candidates)
    for k in pseudo_idxs:
        pose_image = Image.open(io.BytesIO(poses_wf[keys[k]])).convert("RGB").resize(size, Image.Resampling.LANCZOS)
        t0 = time.perf_counter()
        if args.sampler == "guided":
            cands = sample_particles(
                pipe, prompt=args.prompt,
                kontext_image=reference.resize(size, Image.Resampling.LANCZOS),
                pose_image=pose_image, height=size[1], width=size[0],
                num_inference_steps=args.steps, embedded_guidance=args.guidance,
                cfg=cfg, reward=reward)
        else:
            cands = [predict(pipe, reference, pose_image, width=size[0], height=size[1],
                             seed=args.seed + 101 * j, prompt=args.prompt,
                             num_inference_steps=args.steps, embedded_guidance=args.guidance)
                     for j in range(n_cand)]
        for j, cand in enumerate(cands):
            cand.resize(native, Image.Resampling.LANCZOS).save(out_dir / f"{keys[k]}_cand{j}.jpg", quality=95)
        print(f"[pseudo] f{k:03d}: {len(cands)} candidates ({time.perf_counter() - t0:.1f}s)", flush=True)

    reference.save(out_dir / "_reference.jpg", quality=95)
    manifest = {
        "reference_index": ref_idx,
        "pseudo_indices": pseudo_idxs,
        "keys": [keys[k] for k in pseudo_idxs],
        "candidates": n_cand,
        "args": {k: str(v) for k, v in vars(args).items()},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[pseudo] wrote {out_dir}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Generate pseudo-frame candidates for one subject.")
    p.add_argument("--subject_dir", type=Path, required=True, help="Subject work folder <work>/<subject>.")
    p.add_argument("--weights_dir", default=None, help="Weights root (default: $OIIE_WEIGHTS).")
    p.add_argument("--keyposes", type=Path, default=None,
                   help="Key-pose index file (default: <subject_dir>/keyposes.txt), reference index first.")
    p.add_argument("--sampler", choices=("guided", "bestofk"), default="guided")
    p.add_argument("--particles", type=int, default=8, help="Guided sampler: number of particles N.")
    p.add_argument("--t_start", type=float, default=0.5, help="Guided sampler: resampling starts at this schedule fraction.")
    p.add_argument("--resample_pts", type=int, default=3, help="Guided sampler: number of resample points.")
    p.add_argument("--churn", type=float, default=0.5, help="Guided sampler: fresh-noise fraction eta.")
    p.add_argument("--tau", type=float, default=1.0, help="Guided sampler: softmax temperature.")
    p.add_argument("--w_bodysim", type=float, default=1.0, help="Guided sampler: DINOv2 body-similarity weight.")
    p.add_argument("--w_sharp", type=float, default=0.5, help="Guided sampler: sharpness weight.")
    p.add_argument("--candidates", type=int, default=4, help="Best-of-K sampler: number of samples K.")
    p.add_argument("--prompt", default=DEFAULT_PROMPT)
    p.add_argument("--width", type=int, default=None, help="Generation width (default: from the reference size).")
    p.add_argument("--height", type=int, default=None, help="Generation height (default: from the reference size).")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--guidance", type=float, default=3.5, help="FLUX embedded guidance.")
    p.add_argument("--seed", type=int, default=2)
    p.add_argument("--device", default="cuda")
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
