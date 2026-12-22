"""Pick one pseudo frame per key pose by ArcFace similarity (animator env).

Reads the candidates written by ``oiie.generator.make_pseudo_frames`` and scores
each against the reference with DeepFace ArcFace: a face is detected and aligned
with MTCNN (confidence at least 0.80, face side at least 20 px, crop expanded by
20%), resized to 112x112, and embedded; the score is the cosine between the
candidate and reference embeddings. If no face is accepted the score is NaN.
The highest-scoring candidate wins; if every score is NaN, candidate 0 wins.

Writes ``<work>/<subject>/pseudo/selected/`` in the training format of the
subject adapter: ``frame_data.pkl`` (the subject's frames with the key-pose
frames replaced by the winners), the two DWPose pickles, and
``selection_log.json``.

DeepFace reads its weights from ``$DEEPFACE_HOME/.deepface/weights/``. When
``<weights>/deepface`` exists it is used as ``DEEPFACE_HOME``, so the ArcFace
weights are expected at ``<weights>/deepface/.deepface/weights/arcface_weights.h5``.
Otherwise DeepFace uses its default location and downloads the weights there.

Example::

    python -m oiie.generator.select_arcface --subject_dir <work>/<subject> --weights_dir <weights>
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
from pathlib import Path

import cv2
import numpy as np

from oiie.paths import weights_dir

DETECTOR = "mtcnn"
MIN_CONFIDENCE = 0.80
MIN_FACE_PX = 20
EXPAND_PERCENT = 20
POSE_FILES = ("dw_pose_with_foot_wo_face.pkl", "dw_pose_with_foot_with_face.pkl")


def _normalise_arcface(face_rgb):
    """Resize an RGB face crop to the ArcFace input, shape (112, 112, 3), scaled as (x - 127.5) / 128."""
    face = np.asarray(face_rgb)
    if face.size == 0:
        raise ValueError("empty face crop")
    if face.dtype != np.uint8:
        face = face.astype(np.float32)
        if float(np.nanmax(face)) <= 1.0:
            face = face * 255.0
        face = np.clip(face, 0.0, 255.0).astype(np.uint8)
    face = cv2.resize(face, (112, 112), interpolation=cv2.INTER_AREA)
    return (face.astype(np.float32) - 127.5) / 128.0


def _detection_inputs(path):
    """Return the full image and a 2x upscaled upper-body window (BGR), searched in that order."""
    img = cv2.imread(str(path))
    if img is None:
        return []
    H, W = img.shape[:2]
    candidates = [("full", img)]
    side = min(W, H // 2)
    cx, cy = W // 2, H // 5
    x1, x2 = max(0, cx - side // 2), min(W, cx + side // 2)
    y1, y2 = max(0, cy - side // 2), min(H, cy + side // 2)
    upper = img[y1:y2, x1:x2]
    if upper.size:
        candidates.append(("upper_body_2x", cv2.resize(upper, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)))
    return candidates


def detect_face(path):
    """Detect and align one face.

    Args:
        path: Image path.

    Returns:
        The normalized ArcFace crop of shape (112, 112, 3), or None if no face
        passes the confidence and size gates.
    """
    from deepface.modules import detection
    from deepface.modules.exceptions import FaceNotDetected

    def _rank(face_obj):
        area = face_obj.get("facial_area", {})
        conf = float(face_obj.get("confidence", 0.0) or 0.0)
        return conf, float(area.get("w", 0) or 0) * float(area.get("h", 0) or 0)

    for _, image in _detection_inputs(path):
        try:
            faces = detection.extract_faces(
                img_path=image, detector_backend=DETECTOR, enforce_detection=True, align=True,
                expand_percentage=EXPAND_PERCENT, color_face="rgb", normalize_face=False, max_faces=None)
        except FaceNotDetected:
            continue
        if not faces:
            continue
        face_obj = max(faces, key=_rank)
        area = face_obj.get("facial_area", {})
        conf = float(face_obj.get("confidence", 0.0) or 0.0)
        if conf < MIN_CONFIDENCE:
            continue
        if min(int(area.get("w", 0) or 0), int(area.get("h", 0) or 0)) < MIN_FACE_PX:
            continue
        return _normalise_arcface(face_obj["face"])
    return None


class ArcFace:
    """DeepFace ArcFace embedder."""

    def __init__(self):
        from deepface.modules import modeling
        import tensorflow as tf

        self._tf = tf
        client = modeling.build_model(task="facial_recognition", model_name="ArcFace")
        self._fn = tf.function(client.model, reduce_retracing=True)
        self._fn(tf.constant(np.zeros((1, 112, 112, 3), dtype=np.float32)))

    def embed(self, crop):
        """Return the L2-normalized embedding of one crop, shape (1, 512)."""
        e = self._fn(self._tf.constant(crop[None])).numpy()
        return e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-8)


def main(args: argparse.Namespace) -> None:
    deepface_home = weights_dir(args.weights_dir) / "deepface"
    if deepface_home.is_dir():
        os.environ["DEEPFACE_HOME"] = str(deepface_home)
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

    subject_dir = args.subject_dir
    cand_dir = subject_dir / "pseudo" / "candidates"
    out_dir = subject_dir / "pseudo" / "selected"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((cand_dir / "manifest.json").read_text())
    with open(subject_dir / "frame_data.pkl", "rb") as f:
        frames = pickle.load(f)

    ref_face = detect_face(cand_dir / "_reference.jpg")
    if ref_face is None:
        print("[select] warning: no face found in the reference image, so identity is not checked; "
              "the first candidate is kept for every pose", flush=True)
    arcface = ref_emb = None

    def score(path):
        nonlocal arcface, ref_emb
        face = detect_face(path) if ref_face is not None else None
        if face is None:
            return float("nan")
        if arcface is None:
            arcface = ArcFace()
            ref_emb = arcface.embed(ref_face)
        return float((arcface.embed(face) * ref_emb).sum(axis=1).mean())

    log = {}
    n_cand = manifest["candidates"]
    for key in manifest["keys"]:
        cands = [cand_dir / f"{key}_cand{j}.jpg" for j in range(n_cand)]
        cands = [c for c in cands if c.exists()]
        if not cands:
            print(f"[select] {key}: no candidates, keeping the original frame", flush=True)
            continue
        scores = [score(c) for c in cands]
        best = 0 if np.all(np.isnan(scores)) else int(np.nanargmax(scores))
        frames[key] = cands[best].read_bytes()
        log[str(key)] = {"winner": best, "scores": [round(float(s), 4) for s in scores]}
        print(f"[select] {key}: winner cand{best} scores={log[str(key)]['scores']}", flush=True)

    with open(out_dir / "frame_data.pkl", "wb") as f:
        pickle.dump(frames, f)
    for name in POSE_FILES:
        if (subject_dir / name).exists():
            shutil.copy2(subject_dir / name, out_dir / name)
    (out_dir / "selection_log.json").write_text(json.dumps(log, indent=2))
    print(f"[select] wrote {out_dir}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Pick one pseudo frame per key pose by ArcFace similarity.")
    p.add_argument("--subject_dir", type=Path, required=True, help="Subject work folder <work>/<subject>.")
    p.add_argument("--weights_dir", default=None, help="Weights root (default: $OIIE_WEIGHTS).")
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
