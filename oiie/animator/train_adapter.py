"""Train a subject adapter with static-clip adaptation (Sec. 3.3).

A LoRA (rank 128, alpha 128, on q, k, v, o, ffn.0 and ffn.2 of all 40 blocks) on the
UniAnimate-DiT transformer (Wan2.1-I2V-14B with the UniAnimate pose LoRA) is initialised
from the UniAnimate LoRA and trained for 100 steps with AdamW at a constant learning rate
of 1e-4, bf16 mixed precision and gradient clipping at 1.0. Each step draws one key-pose
frame, crops it, and repeats it with its pose into a static 5-frame clip at 832x480.

Inputs: ``keyposes.txt`` in the subject folder ``<work>/<subject>`` (frame indices,
reference first), and in the data folder (default ``<work>/<subject>/pseudo/selected``,
written by ``oiie.generator.select_arcface``):
    frame_data.pkl                 dict of encoded images; the slots listed in
                                   keyposes.txt hold the training frames (the reference
                                   image and the selected pseudo frames)
    dw_pose_with_foot_wo_face.pkl  dict of encoded pose renders with the same keys

Output: ``<work>/<subject>/adapter/adapter.safetensors``, the 800 trained LoRA tensors in
bf16 (see ``oiie.animator.common``). Inference merges the LoRA in bf16, so bf16 storage
renders exactly as the fp32 training weights would.

Usage:
    python -m oiie.animator.train_adapter --subject_dir <work>/<subject> [--weights_dir W]
"""

import argparse
import os
import pickle
import random
from io import BytesIO
from pathlib import Path

import lightning as pl
import numpy as np
import torch
import torch.nn as nn
import torchvision
from einops import rearrange
from peft import LoraConfig, inject_adapter_in_model
from PIL import Image
from torchvision.transforms import v2

from diffsynth import ModelManager, WanVideoPipeline

from oiie.animator.common import (
    HEIGHT, LORA_RANK, LORA_TARGETS, NUM_LORA_TENSORS, PROMPT, WIDTH,
    adapter_key, load_unianimate, read_keyposes, save_adapter, wan_paths,
)
from oiie.paths import weights_dir

os.environ["TOKENIZERS_PARALLELISM"] = "false"

FRAME_PICKLE = "frame_data.pkl"
POSE_PICKLE = "dw_pose_with_foot_wo_face.pkl"
NUM_FRAMES = 5
LEARNING_RATE = 1e-4
TILER_KWARGS = {"tiled": True, "tile_size": (34, 34), "tile_stride": (18, 16)}


class StaticClipDataset(torch.utils.data.Dataset):
    """Yields one static clip per step, built from a random key-pose frame.

    Args:
        subject_dir: Subject folder with the two pickles.
        keyposes: Frame indices into the pickles, reference first.
        num_frames: Clip length; must satisfy ``(num_frames - 1) % 4 == 0``.
        height: Output height in pixels.
        width: Output width in pixels.
    """

    def __init__(self, subject_dir, keyposes, num_frames=NUM_FRAMES, height=HEIGHT, width=WIDTH):
        if (num_frames - 1) % 4 != 0:
            raise ValueError("num_frames must satisfy (num_frames - 1) % 4 == 0")
        with open(Path(subject_dir) / FRAME_PICKLE, "rb") as f:
            frames_all = pickle.load(f)
        with open(Path(subject_dir) / POSE_PICKLE, "rb") as f:
            poses_all = pickle.load(f)
        keys = sorted(frames_all)
        if max(keyposes) >= len(keys):
            raise ValueError(f"Key-pose index {max(keyposes)} is out of range: "
                             f"{FRAME_PICKLE} has {len(keys)} frames")
        self.frames = {keys[i]: frames_all[keys[i]] for i in keyposes}
        self.poses = {keys[i]: poses_all[keys[i]] for i in keyposes}
        self.num_frames = num_frames
        self.height = height
        self.width = width
        self.frame_process = v2.Compose([
            v2.Resize(size=(height, width), antialias=True),
            v2.ToTensor(),
            v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])

    def resize(self, image):
        return torchvision.transforms.functional.resize(
            image, (self.height, self.width),
            interpolation=torchvision.transforms.InterpolationMode.BILINEAR)

    def __len__(self):
        return 1

    def __getitem__(self, index):
        key = random.choice(list(self.frames))
        clip_keys = [key]
        # The reference is drawn from the clip frames, so it is the selected frame itself.
        ref_key = clip_keys[random.randint(0, len(clip_keys) - 1)]
        ref_frame = Image.open(BytesIO(self.frames[ref_key]))
        if ref_frame.mode != "RGB":
            ref_frame = ref_frame.convert("RGB")
        ref_pose = Image.open(BytesIO(self.poses[ref_key]))

        frame_list, pose_list = [], []
        for k in clip_keys:
            frame = Image.open(BytesIO(self.frames[k]))
            if frame.mode != "RGB":
                frame = frame.convert("RGB")
            frame_list.append(frame)
            pose_list.append(Image.open(BytesIO(self.poses[k])))
        n = len(frame_list)
        for i in range(self.num_frames - n):
            frame_list.append(frame_list[i % n])
            pose_list.append(pose_list[i % n])

        # Random crop of up to 1/14 of the width and height on each side, shared by all images.
        width, height = ref_frame.size
        x1 = random.randint(0, width // 14)
        x2 = random.randint(0, width // 14)
        y1 = random.randint(0, height // 14)
        y2 = random.randint(0, height // 14)
        box = (x1, y1, width - x2, height - y2)

        first_frame = torch.from_numpy(np.array(self.resize(ref_frame.crop(box))))
        ref_pose = torch.from_numpy(np.array(self.resize(ref_pose.crop(box))))
        video = torch.stack([self.frame_process(self.resize(f.crop(box))) for f in frame_list])
        poses = torch.stack([torch.from_numpy(np.array(self.resize(p.crop(box)))).permute(2, 0, 1)
                             for p in pose_list]).float()
        return {
            "text": PROMPT,
            "video": video.permute(1, 0, 2, 3),
            "first_frame": first_frame,
            "dwpose_data": poses.permute(1, 0, 2, 3),
            "random_ref_dwpose_data": ref_pose,
        }


def pose_encoders():
    """Build the UniAnimate pose encoders (weights are loaded from the UniAnimate checkpoint).

    Returns:
        Tuple ``(dwpose_embedding, randomref_embedding_pose)``.
    """
    concat_dim = 4
    dwpose_embedding = nn.Sequential(
        nn.Conv3d(3, concat_dim * 4, (3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1)),
        nn.SiLU(),
        nn.Conv3d(concat_dim * 4, concat_dim * 4, (3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1)),
        nn.SiLU(),
        nn.Conv3d(concat_dim * 4, concat_dim * 4, (3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1)),
        nn.SiLU(),
        nn.Conv3d(concat_dim * 4, concat_dim * 4, (3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1)),
        nn.SiLU(),
        nn.Conv3d(concat_dim * 4, concat_dim * 4, 3, stride=(2, 2, 2), padding=1),
        nn.SiLU(),
        nn.Conv3d(concat_dim * 4, concat_dim * 4, 3, stride=(2, 2, 2), padding=1),
        nn.SiLU(),
        nn.Conv3d(concat_dim * 4, 5120, (1, 2, 2), stride=(1, 2, 2), padding=0))
    randomref_dim = 20
    randomref_embedding_pose = nn.Sequential(
        nn.Conv2d(3, concat_dim * 4, 3, stride=1, padding=1),
        nn.SiLU(),
        nn.Conv2d(concat_dim * 4, concat_dim * 4, 3, stride=1, padding=1),
        nn.SiLU(),
        nn.Conv2d(concat_dim * 4, concat_dim * 4, 3, stride=1, padding=1),
        nn.SiLU(),
        nn.Conv2d(concat_dim * 4, concat_dim * 4, 3, stride=2, padding=1),
        nn.SiLU(),
        nn.Conv2d(concat_dim * 4, concat_dim * 4, 3, stride=2, padding=1),
        nn.SiLU(),
        nn.Conv2d(concat_dim * 4, randomref_dim, 3, stride=2, padding=1))
    return dwpose_embedding, randomref_embedding_pose


class AdapterModule(pl.LightningModule):
    """UniAnimate-DiT with a trainable LoRA, frozen encoders and frozen pose encoders.

    Args:
        encoders: WanVideoPipeline holding the frozen T5, VAE and CLIP encoders.
        paths: Weight paths from ``oiie.animator.common.wan_paths``.
        learning_rate: AdamW learning rate (constant).
    """

    def __init__(self, encoders, paths, learning_rate=LEARNING_RATE):
        super().__init__()
        model_manager = ModelManager(torch_dtype=torch.bfloat16, device="cpu")
        model_manager.load_models([paths["dit"]])
        self.pipe = WanVideoPipeline.from_model_manager(model_manager)
        self.pipe.scheduler.set_timesteps(1000, training=True)
        self.encoders = encoders.eval()
        self.dwpose_embedding, self.randomref_embedding_pose = pose_encoders()

        self.pipe.requires_grad_(False)
        self.pipe.eval()
        self.pipe.denoising_model().train()
        self.encoders.requires_grad_(False)
        self.encoders.eval()
        self.dwpose_embedding.eval()
        self.randomref_embedding_pose.eval()
        self.dwpose_embedding.requires_grad_(False)
        self.randomref_embedding_pose.requires_grad_(False)

        self.add_lora(paths["unianimate_lora"])
        self.learning_rate = learning_rate

    def add_lora(self, unianimate_path):
        """Inject the LoRA and initialise it and the pose encoders from UniAnimate-DiT."""
        dit = self.pipe.denoising_model()
        config = LoraConfig(r=LORA_RANK, lora_alpha=LORA_RANK, init_lora_weights=True,
                            target_modules=LORA_TARGETS.split(","))
        dit = inject_adapter_in_model(config, dit)
        for param in dit.parameters():
            if param.requires_grad:
                param.data = param.to(torch.float32)

        lora, pose = load_unianimate(unianimate_path)
        for name in ("dwpose_embedding", "randomref_embedding_pose"):
            prefix = name + "."
            getattr(self, name).load_state_dict(
                {k[len(prefix):]: v for k, v in pose.items() if k.startswith(prefix)}, strict=True)
        missing, unexpected = dit.load_state_dict(lora, strict=False)
        loaded = len(list(dit.parameters())) - len(missing)
        if unexpected or loaded != NUM_LORA_TENSORS:
            raise RuntimeError(f"UniAnimate LoRA init loaded {loaded} tensors, "
                               f"{len(unexpected)} unexpected")
        for name, param in dit.named_parameters():
            param.requires_grad = "lora" in name

    def training_step(self, batch, batch_idx):
        text, video = batch["text"][0], batch["video"]
        self.encoders.device = self.device
        pose_frames = batch["dwpose_data"]
        pose_emb = self.dwpose_embedding(
            (torch.cat([pose_frames[:, :, :1].repeat(1, 1, 3, 1, 1), pose_frames], dim=2) / 255.).to(self.device))
        ref_pose_emb = self.randomref_embedding_pose(
            (batch["random_ref_dwpose_data"] / 255.).to(torch.bfloat16).to(self.device).permute(0, 3, 1, 2)
        ).unsqueeze(2)

        with torch.no_grad():
            prompt_emb = self.encoders.encode_prompt(text)
            video = video.to(dtype=self.encoders.torch_dtype, device=self.encoders.device)
            latents = self.encoders.encode_video(video, **TILER_KWARGS)[0].unsqueeze(0)
            first_frame = Image.fromarray(batch["first_frame"][0].cpu().numpy())
            _, _, num_frames, height, width = video.shape
            image_emb = self.encoders.encode_image(first_frame, num_frames, height, width)

        latents = latents.to(self.device)
        prompt_emb["context"] = prompt_emb["context"].to(self.device)
        image_emb["clip_feature"] = image_emb["clip_feature"].to(self.device)
        image_emb["y"] = image_emb["y"].to(self.device) + ref_pose_emb
        condition = rearrange(pose_emb, "b c f h w -> b (f h w) c").contiguous()

        self.pipe.device = self.device
        noise = torch.randn_like(latents)
        timestep_id = torch.randint(0, self.pipe.scheduler.num_train_timesteps, (1,))
        timestep = self.pipe.scheduler.timesteps[timestep_id].to(dtype=self.pipe.torch_dtype, device=self.pipe.device)
        noisy_latents = self.pipe.scheduler.add_noise(latents, noise, timestep)
        training_target = self.pipe.scheduler.training_target(latents, noise, timestep)

        noise_pred = self.pipe.denoising_model()(
            noisy_latents, timestep=timestep, **prompt_emb, **image_emb,
            use_gradient_checkpointing=True,
            use_gradient_checkpointing_offload=True,
            add_condition=condition,
        )
        loss = torch.nn.functional.mse_loss(noise_pred.float(), training_target.float())
        loss = loss * self.pipe.scheduler.training_weight(timestep)
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def configure_optimizers(self):
        params = [p for p in self.pipe.denoising_model().parameters() if p.requires_grad]
        return torch.optim.AdamW(params, lr=self.learning_rate)

    def adapter_state_dict(self):
        """Return the trained LoRA tensors under adapter keys."""
        return {adapter_key(name): param for name, param in self.pipe.denoising_model().named_parameters()
                if "lora" in name}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--subject_dir", required=True, help="Subject folder <work>/<subject>.")
    p.add_argument("--data_dir", default=None,
                   help="Folder with frame_data.pkl and the pose pickle (default: <subject_dir>/pseudo/selected).")
    p.add_argument("--weights_dir", default=None, help="Weights root (default: $OIIE_WEIGHTS).")
    p.add_argument("--steps", type=int, default=100, help="Adaptation steps.")
    p.add_argument("--seed", type=int, default=0, help="Seed for python, numpy and torch.")
    return p.parse_args()


def main():
    args = parse_args()
    torch.set_float32_matmul_precision("high")
    subject_dir = Path(args.subject_dir)
    paths = wan_paths(weights_dir(args.weights_dir))
    out_path = subject_dir / "adapter" / "adapter.safetensors"

    pl.seed_everything(args.seed, workers=True)
    keyposes = read_keyposes(subject_dir / "keyposes.txt")
    data_dir = Path(args.data_dir) if args.data_dir else subject_dir / "pseudo" / "selected"
    dataset = StaticClipDataset(data_dir, keyposes)
    dataloader = torch.utils.data.DataLoader(dataset, shuffle=True, batch_size=1, num_workers=0)

    encoder_manager = ModelManager(torch_dtype=torch.bfloat16, device="cpu")
    encoder_manager.load_models([paths["t5"], paths["vae"], paths["clip"]])
    encoders = WanVideoPipeline.from_model_manager(encoder_manager)
    model = AdapterModule(encoders, paths)

    trainer = pl.Trainer(
        max_steps=args.steps,
        accelerator="gpu",
        devices=1,
        precision="bf16-mixed",
        accumulate_grad_batches=1,
        gradient_clip_val=1.0,
        default_root_dir=str(out_path.parent),
        logger=False,
        enable_checkpointing=False,
    )
    trainer.fit(model, dataloader)
    save_adapter(model.adapter_state_dict(), out_path)
    print(f"Saved adapter: {out_path}")


if __name__ == "__main__":
    main()
