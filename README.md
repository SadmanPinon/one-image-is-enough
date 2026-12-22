<div align="center">

# One Image Is Enough: Self-Generated Supervision for Personalizing Human Video Diffusion at Test Time

**WACV 2027**

Sadman Rakib Pinon<sup>1,2</sup>, Adamo Orsini<sup>1,2</sup>, Yanis Falaki<sup>1</sup>, Linlian Jiang<sup>1,2</sup>,
Jacob Kingi<sup>1,2</sup>, Yang Wang<sup>1,2</sup>, Xinxin Zuo<sup>1</sup>

<sup>1</sup>Concordia University &nbsp;&nbsp; <sup>2</sup>Mila – Quebec AI Institute

[Project page](https://sadmanpinon.github.io/one-image-is-enough) · [Paper (arXiv)](https://arxiv.org/abs/2611.02964) · [Weights (Hugging Face)](https://huggingface.co/SadmanPinon/one-image-is-enough) · [Video](https://youtu.be/5BZ2FyyKBeo)

</div>

<p align="center">
  <img src="assets/teaser.jpg" width="100%" alt="Qualitative comparison on TikTok: reference image, target pose, ground truth, six prior animators, the UniAnimate-DiT base, and ours.">
</p>

## TL;DR

Pose-driven human video models lose the subject's face and garment details as the pose moves away
from the reference image. We personalize the model to each subject **at test time, from the single
reference image alone**: a pose-conditioned generator synthesizes pseudo-ground-truth frames of the
subject at new poses, a reward-guided sampler keeps the most identity-consistent ones, and a
per-subject LoRA is trained on **static clips** of them so the video model learns appearance without
losing its motion prior. No subject video, ground truth, or labels are needed.

## News

- **[2026-12]** Code and weights released.
- **[2026-11]** Preprint released on [arXiv](https://arxiv.org/abs/2611.02964).
- **[2026-10]** Paper accepted to **WACV 2027**.

## How it works

Given one reference image and a driving pose sequence:

1. **Key poses.** Pick K=5 poses from the driving sequence by farthest-point sampling in 2D keypoint
   space, starting from the reference pose.
2. **Pseudo frames.** A FLUX.1 Kontext [dev] generator, fine-tuned for pose transfer, renders the
   subject in each key pose. A particle sampler (8 particles, resampled toward a DINOv2 body-similarity
   and sharpness reward in the second half of denoising) proposes candidates, and ArcFace face
   similarity to the reference picks one per pose.
3. **Subject adapter.** Each pseudo frame is repeated into a static clip with its pose held fixed, and
   a rank-128 LoRA on UniAnimate-DiT (Wan2.1-I2V-14B) is trained on these clips.
4. **Render.** The adapted model animates the subject along the driving sequence, at the cost of
   the base model.

## Installation

The generator and the animator run in two separate environments, because they depend on different
releases of DiffSynth-Studio and PyTorch. We run both on Linux with an NVIDIA H100 (80 GB).

**GPU memory:** training a subject adapter peaks at about 62 GB, so the full pipeline needs an 80 GB
card. Rendering with an existing adapter needs far less (see [Hardware and runtime](#hardware-and-runtime)).

```bash
git clone https://github.com/SadmanPinon/one-image-is-enough
cd one-image-is-enough

# Generator: FLUX.1 Kontext pseudo frames
conda create -n oiie-gen python=3.11 -y
conda activate oiie-gen
pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r envs/generator.txt
conda deactivate

# Animator: pose extraction, ArcFace selection, adapter training and rendering
conda create -n oiie-anim python=3.10 -y
conda activate oiie-anim
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r envs/animator.txt
# deepface pulls in the desktop build of OpenCV; keep only the headless one
pip uninstall -y opencv-python opencv-python-headless
pip install opencv-python-headless==4.9.0.80
conda deactivate
```

Optional: `flash-attn==2.8.3` in the animator environment speeds up attention. It may compile from
source, which needs a CUDA toolkit: `pip install flash-attn==2.8.3 --no-build-isolation`.

## Weights

We release our generator LoRA on [Hugging Face](https://huggingface.co/SadmanPinon/one-image-is-enough). The base models are
downloaded from their official repositories:

| Model | Source | Used by |
|---|---|---|
| Wan2.1-I2V-14B-720P | [Wan-AI/Wan2.1-I2V-14B-720P](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-720P) | animator |
| UniAnimate-DiT LoRA | [ZheWang123/UniAnimate-DiT](https://huggingface.co/ZheWang123/UniAnimate-DiT) | animator |
| FLUX.1 Kontext [dev] | [black-forest-labs/FLUX.1-Kontext-dev](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev) (gated) | generator |
| FLUX.1 [dev] text encoders and autoencoder | [black-forest-labs/FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) (gated) | generator |
| Union ControlNet | [InstantX/FLUX.1-dev-Controlnet-Union](https://huggingface.co/InstantX/FLUX.1-dev-Controlnet-Union) | generator |
| DINOv2 ViT-B/14 | [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) | particle sampler |
| ArcFace | [serengil/deepface_models](https://github.com/serengil/deepface_models) | pseudo-frame selection |
| DWPose | [yzd-v/DWPose](https://huggingface.co/yzd-v/DWPose) | pose extraction |
| Ours: generator LoRA | [SadmanPinon/one-image-is-enough](https://huggingface.co/SadmanPinon/one-image-is-enough) | generator |

Accept the FLUX.1 [dev] and FLUX.1 Kontext [dev] licenses on their Hugging Face pages, log in, and
download everything (about 130 GB) into one folder:

```bash
conda activate oiie-gen   # provides the hf command
hf auth login
bash scripts/download_weights.sh /path/to/weights
export OIIE_WEIGHTS=/path/to/weights
```

The script pins the revisions of the base models and checks the hashes of the smaller files and of our
weights.

## Quick start: animate your own subject

```bash
bash scripts/run_subject.sh my_photo.png driving_dance.mp4 work/my_subject --align
# -> work/my_subject/output/video.mp4
```

Use `--align` when the driving video shows a different person: it rescales the driving poses to the
body proportions in your photo. Leave it out when the video shows the same person at the same framing,
as in the TikTok benchmark.

**Good inputs**

- Photo: JPG or PNG, one person, face visible, showing at least head to hips (full body is best).
  Portrait photos work best; landscape photos are cropped to a centred square.
- Video: one person, some of it facing the same way as the photo. The first 305 frames are used,
  about 10 s at 30 fps; `--max_frames` changes this.
- The models run at 832x480. The final video is resized back to the photo's aspect ratio and keeps
  the driving video's frame rate (videos of 45 fps or more are subsampled).

**Known limitation:** when the driving person turns far to the side or away from the camera, the adapted
result can look blurred or ghosted in those frames. On one such clip we tested, a 5-step adapter was
much cleaner than the default 100 steps. To retrain only the adapter and render again, run
`FROM_STAGE=5 ADAPTER_STEPS=5 bash scripts/run_subject.sh ...` with the same arguments.

Before the long GPU stages, check `W/poses/` after stage 1 and `W/pseudo/selected/` after stage 4.
To resume after a failure, set `FROM_STAGE`, for example `FROM_STAGE=5 bash scripts/run_subject.sh ...`
with the same arguments.

The script runs six stages, each a separate command that reads and writes files in the work folder:

| Stage | Command | Env | Output |
|---|---|---|---|
| 1. Pose extraction | `python -m oiie.prepare.build_subject --reference IMG --driving VIDEO --subject_dir W` | anim | `W/poses/`, pose pickles, `W/keypoints.npz` |
| 2. Key poses | `python -m oiie.prepare.keyposes --subject_dir W` | anim | `W/keyposes.txt` |
| 3. Pseudo-frame candidates | `python -m oiie.generator.make_pseudo_frames --subject_dir W` | gen | `W/pseudo/candidates/` |
| 4. ArcFace selection | `python -m oiie.generator.select_arcface --subject_dir W` | anim | `W/pseudo/selected/` |
| 5. Subject adapter | `python -m oiie.animator.train_adapter --subject_dir W` | anim | `W/adapter/adapter.safetensors` |
| 6. Render | `python -m oiie.animator.infer --reference W/reference.png --poses W/poses --adapter W/adapter/adapter.safetensors --out W/output --match_reference` | anim | `W/output/video.mp4` |

Set `PYTHONPATH` to the repository root plus `third_party/diffsynth_flux` (generator) or
`third_party/diffsynth_unianimate` (animator) when running a stage by hand; `run_subject.sh` does
this for you. `infer` renders at most 305 frames at 30 fps unless `--num_frames` and `--fps` say
otherwise. `--adapter none` renders with the UniAnimate-DiT base model.

## Paper settings

- **Rendering:** the defaults of `infer`: 832x480, 50 denoising steps, cfg 1.0, seed 7, sliding windows
  of 21 latent frames with an overlap of 4.
- **Pseudo frames:** the default is the 8-particle sampler. The TikTok results reported in the paper used
  four independent candidates per pose instead: `make_pseudo_frames --sampler bestofk --candidates 4`.
- **Adapter steps:** the default is 100 training steps, the setting behind the paper's main TikTok
  results. The paper lists 5 steps as its default; for that faster setting use `train_adapter --steps 5`,
  or `ADAPTER_STEPS=5 bash scripts/run_subject.sh ...`.
- **Variation between runs:** adapter training is a short fit on five images, so PSNR on a single sequence
  can differ by 1 dB or more between runs.
- **Test sequences:** `build_subject --from_pickles SEQUENCE_DIR --subject_dir W` reads a sequence stored
  in [UniAnimate-DiT's training format](https://github.com/ali-vilab/UniAnimate-DiT) (`frame_data.pkl`
  and the two DWPose pickles), with frame 0 as the reference. Continue from stage 2.

## Hardware and runtime

Measured on one NVIDIA H100 80 GB with a 200-frame driving video at 832x624, model loading included:

| Stage | Time | Peak GPU memory |
|---|---|---|
| Poses and key poses | 1 min | runs on the CPU (24 cores) |
| Pseudo frames (4 key poses, 8 particles) and selection | 8 min | 42 GB |
| Subject adapter (100 steps) | 5 min | 62 GB |
| Render (197 frames) | 5 min | 26 GB |

The first run on a machine can take several minutes longer while the weights are read from disk.

## Repository layout

```
oiie/prepare/      pose extraction, key-pose selection, work-folder builder
oiie/generator/    FLUX.1 Kontext pipeline, particle sampler, pseudo frames, ArcFace selection
oiie/animator/     subject adapter training, rendering
third_party/       DiffSynth-Studio (generator), UniAnimate-DiT's DiffSynth fork (animator), DWPose
scripts/           weight download, end-to-end run
envs/              pinned requirements for the two environments
```

## Acknowledgements

This work builds on the following open-source projects; we thank their authors.

- [UniAnimate-DiT](https://github.com/ali-vilab/UniAnimate-DiT): the base pose-driven human video model.
  `third_party/diffsynth_unianimate` and `third_party/dwpose` come from its repository; their
  copyright stays with the UniAnimate-DiT and DWPose authors. The UniAnimate-DiT repository has no
  license file; its `setup.py` declares the Apache Software License.
- [Wan2.1](https://github.com/Wan-Video/Wan2.1): the video diffusion backbone of UniAnimate-DiT.
- [FLUX.1 Kontext](https://github.com/black-forest-labs/flux): the base of our pseudo-ground-truth generator.
- [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio): the training and inference
  framework; `third_party/diffsynth_flux` is an unmodified subset of commit `f5506d1`.
- [DWPose](https://github.com/IDEA-Research/DWPose), [DINOv2](https://github.com/facebookresearch/dinov2),
  [DeepFace](https://github.com/serengil/deepface).

## License

- **Code:** [Apache License 2.0](LICENSE). Third-party code under `third_party/` keeps its own
  license and copyright notices.
- **Generator weights** are a LoRA derived from FLUX.1 Kontext [dev] and are distributed under the
  [FLUX.1 [dev] Non-Commercial License](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev/blob/main/LICENSE.md):
  non-commercial use only. The FLUX.1 [dev] Model is licensed by Black Forest Labs Inc. under the
  FLUX.1 [dev] Non-Commercial License. Copyright Black Forest Labs Inc. We modified the model by
  fine-tuning a LoRA for pose transfer. The full notice is on the
  [weights page](https://huggingface.co/SadmanPinon/one-image-is-enough).
- **Third-party models** (Wan2.1, UniAnimate-DiT, FLUX.1, ControlNet, DINOv2, ArcFace, DWPose) are not
  redistributed here and remain under their own licenses.
- **Datasets:** TikTok and UBC Fashion remain under their original terms and are not distributed here.

This project is for research. Do not use it to create content of a person without their consent.

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{pinon2027oneimage,
  title     = {One Image Is Enough: Self-Generated Supervision for Personalizing Human Video Diffusion at Test Time},
  author    = {Pinon, Sadman Rakib and Orsini, Adamo and Falaki, Yanis and Jiang, Linlian and
               Kingi, Jacob and Wang, Yang and Zuo, Xinxin},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
```

## Contact

Sadman Rakib Pinon: sadmanrakib.pinon@mail.concordia.ca
