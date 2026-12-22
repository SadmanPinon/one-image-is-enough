#!/usr/bin/env bash
# Download every model the pipeline uses into one weights folder.
#
#   bash scripts/download_weights.sh <weights_dir>      (or set OIIE_WEIGHTS)
#
# FLUX.1-dev and FLUX.1-Kontext-dev are gated: accept their licenses on
# huggingface.co with your account and run `hf auth login` before this script.
# Needs `hf` (huggingface_hub >= 0.34), git, curl and sha256sum. About 130 GB.
set -euo pipefail

W="${1:-${OIIE_WEIGHTS:-}}"
if [[ -z "$W" ]]; then
    echo "usage: $0 <weights_dir>   (or export OIIE_WEIGHTS)" >&2
    exit 1
fi
mkdir -p "$W"
cd "$W"

echo "== Checking access to the gated FLUX repositories"
hf download black-forest-labs/FLUX.1-Kontext-dev LICENSE.md --local-dir FLUX.1-Kontext-dev
hf download black-forest-labs/FLUX.1-dev LICENSE.md --local-dir FLUX.1-dev

echo "== Animator: Wan2.1-I2V-14B-720P and the UniAnimate-DiT LoRA"
hf download Wan-AI/Wan2.1-I2V-14B-720P \
    --revision 8823af45fcc58a8aa999a54b04be9abc7d2aac98 --local-dir Wan2.1-I2V-14B-720P
hf download ZheWang123/UniAnimate-DiT UniAnimate-Wan2.1-14B-Lora-12000.ckpt \
    --revision 77f855e096ca9b1d62387bfd0c3fb2a9691702cf --local-dir UniAnimate-DiT

echo "== Generator: FLUX.1 Kontext [dev], FLUX.1 [dev] encoders and autoencoder, Union ControlNet"
hf download black-forest-labs/FLUX.1-Kontext-dev flux1-kontext-dev.safetensors \
    --revision 5b73edc910e96f4bf9588a4708e2b9a6d0755123 --local-dir FLUX.1-Kontext-dev
hf download black-forest-labs/FLUX.1-dev \
    text_encoder/config.json text_encoder/model.safetensors \
    text_encoder_2/config.json text_encoder_2/model.safetensors.index.json \
    text_encoder_2/model-00001-of-00002.safetensors text_encoder_2/model-00002-of-00002.safetensors \
    ae.safetensors \
    --revision 45d95c497444bbaebe766e1528792fc9158c0c3a --local-dir FLUX.1-dev
hf download InstantX/FLUX.1-dev-Controlnet-Union diffusion_pytorch_model.safetensors \
    --revision 4f32d6f2b220f8873d49bb8acc073e1df180c994 --local-dir controlnet-union

echo "== Rewards and selection: DINOv2 ViT-B/14, ArcFace"
if [[ ! -d dinov2/repo ]]; then
    git clone -q https://github.com/facebookresearch/dinov2 dinov2/repo
fi
git -C dinov2/repo checkout -q 7b187bd4df8efce2cbcbbb67bd01532c19bf4c9c
curl -fL --create-dirs -o dinov2/dinov2_vitb14_pretrain.pth \
    https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth
curl -fL --create-dirs -o deepface/.deepface/weights/arcface_weights.h5 \
    https://github.com/serengil/deepface_models/releases/download/v1.0/arcface_weights.h5

echo "== Pose estimation: DWPose"
hf download yzd-v/DWPose dw-ll_ucoco_384.onnx yolox_l.onnx \
    --revision 1a7144101628d69ee7a3768d1ee3a094070dc388 --local-dir dwpose

echo "== Ours: generator LoRA"
hf download SadmanPinon/one-image-is-enough \
    generator_lora.safetensors SHA256SUMS LICENSE.md NOTICE --local-dir oiie

echo "== Checking hashes"
sha256sum -c - <<'EOF'
2cd23f9da9f2f24d75ded22c0c2596782312aa0b88e05076b4b8621a0b1fa9d1  controlnet-union/diffusion_pytorch_model.safetensors
0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73  dinov2/dinov2_vitb14_pretrain.pth
6336979c0c602cae08d1122a66f4dfb862d059bbcd8ef80306aef2b2249b0c93  deepface/.deepface/weights/arcface_weights.h5
40168450068e38d556558bacd3701fbd6f1c88012aebed1b06aeb444f14bae3d  oiie/generator_lora.safetensors
EOF
(cd oiie && sha256sum -c SHA256SUMS)

echo "Done. export OIIE_WEIGHTS=$W"
