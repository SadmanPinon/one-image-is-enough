"""Render a pose-driven video with UniAnimate-DiT and an optional subject adapter.

Model: the base Wan2.1-I2V-14B-720P transformer shards with one LoRA merged into the
weights in bf16, plus the UniAnimate pose encoders. With ``--adapter none`` the merged
LoRA is the UniAnimate LoRA (the base model). With a subject adapter, the adapter's LoRA
is merged instead of the UniAnimate LoRA, never on top of it, because the adapter was
initialised from the UniAnimate LoRA and already contains it. The pose encoders are
frozen during adaptation, so they always come from the UniAnimate checkpoint.

Sampling follows the paper: long-video mode (windows of 21 latent frames, overlap 4),
50 steps, cfg 1.0, TeaCache threshold 0.3, seed 7, 832x480, no colour correction. The
seed initialises python, numpy and torch (CPU and CUDA) before the models load;
the long-video pipeline draws its window-start latents from the CUDA generator.

Inputs:
    --reference  reference image; resized to the output size without cropping
    --poses      folder of rendered pose images (DWPose with face), one per output frame,
                 used in sorted file-name order. An optional ``pose.jpg`` in the folder is
                 the pose of the reference image; without it the first pose frame is used.

Outputs, under ``--out``: ``frames/0001.jpg, ...`` and ``video.mp4``.

Usage:
    python -m oiie.animator.infer --reference ref.png --poses poses/ \\
        --adapter adapter.safetensors --out output/ [--weights_dir W]
"""

import argparse
import os
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision
from PIL import Image

from diffsynth import ModelManager, WanUniAnimateLongVideoPipeline, save_video
from diffsynth.models.lora import GeneralLoRAFromPeft

from oiie.animator.common import HEIGHT, PROMPT, WIDTH, load_adapter, load_unianimate, wan_paths
from oiie.paths import weights_dir

NEGATIVE_PROMPT = (
    "细节模糊不清，字幕，作品，画作，画面，静止，最差质量，低质量，JPEG压缩残留，"
    "丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，"
    "形态畸形的肢体，手指融合，杂乱的背景，三条腿，背景人很多，倒着走"
)
NUM_INFERENCE_STEPS = 50
CFG_SCALE = 1.0
CONTEXT_SIZE = 21
CONTEXT_OVERLAP = 4
TEA_CACHE_THRESHOLD = 0.3
TEA_CACHE_MODEL_ID = "Wan2.1-I2V-14B-720P"
NUM_PERSISTENT_DIT_PARAMS = 6 * 10**9
MIN_FRAMES = 4 * CONTEXT_SIZE - 3  # one full window
POSE_REFERENCE = "pose.jpg"
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def merge_lora(model_manager, lora):
    """Add a LoRA to the transformer weights held by the model manager.

    Args:
        model_manager: ModelManager with ``wan_video_dit`` loaded.
        lora: Mapping from LoRA tensor names to tensors (PEFT or adapter key format).
    """
    dit = model_manager.model[model_manager.model_name.index("wan_video_dit")]
    loader = GeneralLoRAFromPeft()
    if loader.match(dit, lora) is None:
        raise ValueError("LoRA tensor names do not match the Wan transformer")
    loader.load(dit, lora, alpha=1.0)


def load_pipeline(paths, adapter):
    """Load Wan2.1, merge one LoRA, and build the long-video pipeline.

    Args:
        paths: Weight paths from ``oiie.animator.common.wan_paths``.
        adapter: Path of a subject adapter, or None for the base model.

    Returns:
        A ``WanUniAnimateLongVideoPipeline`` on CUDA.
    """
    model_manager = ModelManager(device="cpu")
    model_manager.load_models([paths["clip"]], torch_dtype=torch.float32)
    model_manager.load_models([paths["dit"], paths["t5"], paths["vae"]], torch_dtype=torch.bfloat16)

    lora, pose = load_unianimate(paths["unianimate_lora"])
    model_manager.state_dict_new_module.update(pose)
    if adapter is not None:
        lora = load_adapter(adapter)
    merge_lora(model_manager, lora)

    pipe = WanUniAnimateLongVideoPipeline.from_model_manager(
        model_manager, torch_dtype=torch.bfloat16, device="cuda")
    pipe.enable_vram_management(num_persistent_param_in_dit=NUM_PERSISTENT_DIT_PARAMS)
    return pipe


def load_inputs(reference, pose_dir, num_frames, height, width):
    """Read the reference image and the driving poses.

    Args:
        reference: Path of the reference image.
        pose_dir: Folder of pose images.
        num_frames: Use the first ``num_frames`` poses (all of them if there are fewer, or if 0).
        height: Output height.
        width: Output width.

    Returns:
        Tuple ``(ref_image, pose_video, ref_pose)``: the reference as a PIL image, the
        poses as a float tensor ``[3, T, H, W]`` in 0..255, and the reference pose as a
        uint8 tensor ``[H, W, 3]``.
    """
    ref_bgr = cv2.imread(str(reference))
    if ref_bgr is None:
        raise FileNotFoundError(f"Could not read reference image: {reference}")
    ref_image = Image.fromarray(cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2RGB))

    names = sorted(n for n in os.listdir(pose_dir) if n.lower().endswith(IMAGE_SUFFIXES))
    frame_names = [n for n in names if n != POSE_REFERENCE]
    if not frame_names:
        raise FileNotFoundError(f"No pose images in {pose_dir}")
    ref_pose_name = POSE_REFERENCE if POSE_REFERENCE in names else frame_names[0]
    if num_frames:
        frame_names = frame_names[:num_frames]

    def resize(image):
        out = torchvision.transforms.functional.resize(
            image, (height, width), interpolation=torchvision.transforms.InterpolationMode.BILINEAR)
        return torch.from_numpy(np.array(out))

    poses = [Image.open(Path(pose_dir) / n).convert("RGB") for n in frame_names]
    pose_video = torch.stack([resize(p).permute(2, 0, 1) for p in poses]).float().permute(1, 0, 2, 3)
    ref_pose = resize(Image.open(Path(pose_dir) / ref_pose_name).convert("RGB"))
    return ref_image, pose_video, ref_pose


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--reference", required=True, help="Reference image.")
    p.add_argument("--poses", required=True, help="Folder of rendered pose images.")
    p.add_argument("--adapter", required=True,
                   help="Subject adapter (.safetensors), or 'none' for the base model.")
    p.add_argument("--out", required=True, help="Output folder.")
    p.add_argument("--weights_dir", default=None, help="Weights root (default: $OIIE_WEIGHTS).")
    p.add_argument("--num_frames", type=int, default=305,
                   help="Number of pose frames to render (paper: the first 305). The long-video "
                        "pipeline rounds it down to 4k+1. 0 renders all poses.")
    p.add_argument("--fps", type=float, default=30, help="Frame rate of video.mp4.")
    p.add_argument("--match_reference", action="store_true",
                   help="Resize the output frames to the aspect ratio of the reference image.")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--height", type=int, default=HEIGHT)
    p.add_argument("--width", type=int, default=WIDTH)
    return p.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)
    adapter = None if args.adapter.lower() == "none" else args.adapter
    paths = wan_paths(weights_dir(args.weights_dir))
    pipe = load_pipeline(paths, adapter)

    ref_image, pose_video, ref_pose = load_inputs(
        args.reference, args.poses, args.num_frames, args.height, args.width)
    num_poses = pose_video.shape[1]
    if num_poses < MIN_FRAMES:  # the pipeline needs one full window: hold the last pose, trim below
        hold = pose_video[:, -1:].repeat(1, MIN_FRAMES - num_poses, 1, 1)
        pose_video = torch.cat([pose_video, hold], dim=1)
    video = pipe(
        prompt=PROMPT,
        negative_prompt=NEGATIVE_PROMPT,
        input_image=ref_image,
        num_inference_steps=NUM_INFERENCE_STEPS,
        cfg_scale=CFG_SCALE,
        num_frames=pose_video.shape[1],
        seed=args.seed,
        tiled=True,
        dwpose_data=pose_video,
        random_ref_dwpose=ref_pose,
        height=args.height,
        width=args.width,
        tea_cache_l1_thresh=TEA_CACHE_THRESHOLD,
        tea_cache_model_id=TEA_CACHE_MODEL_ID,
        context_size=CONTEXT_SIZE,
        context_overlap=CONTEXT_OVERLAP,
    )

    video = video[:num_poses]
    if args.match_reference:
        width = 2 * round(args.height * ref_image.width / ref_image.height / 2)
        video = [frame.resize((width, args.height), Image.Resampling.LANCZOS) for frame in video]

    out = Path(args.out)
    for old in (out / "frames").glob("[0-9]*.jpg"):
        old.unlink()
    save_video(video, str(out / "video.mp4"), fps=args.fps, quality=10,
               save_images=str(out / "frames"))
    print(f"Saved {len(video)} frames to {out}")


if __name__ == "__main__":
    main()
