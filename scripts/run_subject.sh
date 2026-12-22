#!/usr/bin/env bash
# Personalize the animator to one subject and render a video, end to end.
#
#   bash scripts/run_subject.sh <reference image> <driving video or frame folder> <work folder> [--align] [--max_frames N]
#
# Stages (each one reads and writes files in the work folder, so any stage can be rerun alone):
#   1. pose maps and keypoints of the driving video          (animator env)
#   2. key poses: farthest-point sampling, K=5                (animator env)
#   3. pseudo-frame candidates with the guided sampler        (generator env)
#   4. ArcFace pick of one pseudo frame per key pose           (animator env)
#   5. subject adapter, trained on static clips                (animator env)
#   6. video rendered with the adapter                         (animator env)
#
# ADAPTER_STEPS=N sets the number of adapter training steps (default 100).
# FROM_STAGE=N skips the stages before N, to resume after a failure.
#
# Needs OIIE_WEIGHTS (see scripts/download_weights.sh) and the two conda envs from the README.
# Env names default to oiie-gen and oiie-anim; override with OIIE_GEN_ENV / OIIE_ANIM_ENV.
set -euo pipefail

if [[ $# -lt 3 ]]; then
    sed -n '2,4p' "$0" >&2
    exit 1
fi
REF=$1; DRIVING=$2; WORK=$3; shift 3
: "${OIIE_WEIGHTS:?set OIIE_WEIGHTS to the weights folder (see scripts/download_weights.sh)}"
FROM_STAGE=${FROM_STAGE:-1}
GEN_ENV=${OIIE_GEN_ENV:-oiie-gen}
ANIM_ENV=${OIIE_ANIM_ENV:-oiie-anim}
REPO="$(cd "$(dirname "$0")/.." && pwd)"

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
anim() { conda activate "$ANIM_ENV"; PYTHONPATH="$REPO:$REPO/third_party/diffsynth_unianimate" python -m "$@"; conda deactivate; }
gen() { conda activate "$GEN_ENV"; PYTHONPATH="$REPO:$REPO/third_party/diffsynth_flux" python -m "$@"; conda deactivate; }

from() { [[ $FROM_STAGE -le $1 ]]; }

if from 1; then anim oiie.prepare.build_subject --reference "$REF" --driving "$DRIVING" --subject_dir "$WORK" "$@"; fi
if from 2; then anim oiie.prepare.keyposes --subject_dir "$WORK"; fi
if from 3; then gen oiie.generator.make_pseudo_frames --subject_dir "$WORK"; fi
if from 4; then anim oiie.generator.select_arcface --subject_dir "$WORK"; fi
if from 5; then anim oiie.animator.train_adapter --subject_dir "$WORK" --steps "${ADAPTER_STEPS:-100}"; fi
anim oiie.animator.infer --reference "$WORK/reference.png" --poses "$WORK/poses" \
    --adapter "$WORK/adapter/adapter.safetensors" --out "$WORK/output" \
    --num_frames 0 --fps "$(cat "$WORK/fps.txt")" --match_reference

echo "Video: $WORK/output/video.mp4"
