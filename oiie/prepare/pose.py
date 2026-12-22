"""DWPose detection and pose-map rendering in UniAnimate-DiT's data format.

The pose maps match those in UniAnimate-DiT's training pickles: DWPose whole-body
keypoints of the first detected person, drawn by UniAnimate-DiT's ``draw_pose``
on a black canvas the size of the frame, then JPEG-encoded by OpenCV at quality
95. The "wo_face" map holds body, feet and hands; the "with_face" map adds the
68 face landmarks.

``keypoints.npz`` stores the drawn points of every frame in a fixed layout of
130 points (``BODY``, ``FACE``, ``HANDS`` below), in pixels of the pose-map
canvas, with NaN for points below DWPose's confidence threshold. Confident
points can lie outside the canvas (e.g. feet below the frame edge).
"""

import os
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

_THIRD_PARTY = Path(__file__).resolve().parents[2] / "third_party"
if str(_THIRD_PARTY) not in sys.path:
    sys.path.insert(0, str(_THIRD_PARTY))

from dwpose.pose_align import DWposeDetector, draw_pose  # noqa: E402
from dwpose.wholebody import Wholebody  # noqa: E402

DET_ONNX = "yolox_l.onnx"
POSE_ONNX = "dw-ll_ucoco_384.onnx"
VISIBLE = 0.3  # DWposeDetector's confidence threshold for drawing a point

BODY = slice(0, 20)  # OpenPose-18 body, then left and right toe midpoints
FACE = slice(20, 88)  # 68 face landmarks
HANDS = slice(88, 130)  # 21 left-hand points, then 21 right-hand points

__all__ = [
    "BODY", "FACE", "HANDS", "VISIBLE", "PoseEstimator",
    "encode_jpeg", "pose_points", "preprocess_frame", "render_pose_maps",
]


class _Wholebody(Wholebody):
    """UniAnimate-DiT's Wholebody with explicit ONNX paths.

    It also keeps the raw confidences of the last call, which DWposeDetector
    turns into visibility flags and drops.
    """

    def __init__(self, det_path, pose_path, providers, threads=0):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads or len(os.sched_getaffinity(0))
        self.session_det = ort.InferenceSession(str(det_path), sess_options=options, providers=providers)
        self.session_pose = ort.InferenceSession(str(pose_path), sess_options=options, providers=providers)
        self.last_scores = None

    def __call__(self, oriImg):
        keypoints, scores = super().__call__(oriImg)
        self.last_scores = scores[0].astype(np.float32)
        return keypoints, scores


class PoseEstimator:
    """DWPose whole-body estimator with weights from ``<weights>/dwpose/``.

    Args:
        weights_dir: weights root.
        device: "cuda" uses onnxruntime's CUDA provider when installed
            (onnxruntime-gpu), else the CPU; "cpu" forces the CPU.
        threads: CPU threads per ONNX session; 0 uses all CPUs available to the process.
    """

    def __init__(self, weights_dir, device="cuda", threads=0):
        folder = Path(weights_dir) / "dwpose"
        det_path, pose_path = folder / DET_ONNX, folder / POSE_ONNX
        missing = [str(p) for p in (det_path, pose_path) if not p.is_file()]
        if missing:
            raise FileNotFoundError("DWPose weights not found: " + ", ".join(missing))
        providers = ["CPUExecutionProvider"]
        if device == "cuda":
            if "CUDAExecutionProvider" in ort.get_available_providers():
                providers.insert(0, "CUDAExecutionProvider")
            else:
                print("[pose] onnxruntime has no CUDA provider; DWPose runs on the CPU", flush=True)
        self._wholebody = _Wholebody(det_path, pose_path, providers, threads)
        self._detector = DWposeDetector(self._wholebody)

    def __call__(self, frame_bgr):
        """Detect the first person in a BGR frame.

        Args:
            frame_bgr: HxWx3 uint8 image in OpenCV's BGR order.

        Returns:
            (pose, scores): DWposeDetector's pose dict, in coordinates
            normalized by the frame size, and the 134 raw DWPose confidences.
        """
        pose = self._detector(frame_bgr)
        return pose, self._wholebody.last_scores


def preprocess_frame(frame):
    """Apply UniAnimate-DiT's frame rule from prepare_training_data.py.

    A landscape frame is cropped to a centred square, and a frame 2048 px or
    wider is halved.

    Args:
        frame: HxWx3 uint8 image.

    Returns:
        The processed image.
    """
    if frame.shape[1] > frame.shape[0]:
        margin = (frame.shape[1] - frame.shape[0]) // 2
        if margin > 0:
            frame = frame[:, margin:-margin]
    h, w = frame.shape[:2]
    if w >= 2048:
        frame = cv2.resize(frame, (w // 2, h // 2))
    return frame


def encode_jpeg(img):
    """Encode an image as ``cv2.imencode(".jpg", img)`` does (quality 95).

    Args:
        img: HxWx3 uint8 image.

    Returns:
        JPEG bytes.
    """
    ok, buf = cv2.imencode(".jpg", img)
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


def render_pose_maps(pose, height, width):
    """Draw one pose as the two pose maps of the training pickles.

    Args:
        pose: DWposeDetector pose dict.
        height: canvas height in pixels.
        width: canvas width in pixels.

    Returns:
        (wo_face, with_face) JPEG bytes.
    """
    wo_face, with_face = draw_pose(pose, H=height, W=width)
    return encode_jpeg(wo_face), encode_jpeg(with_face)


def pose_points(pose, scores, height, width):
    """Flatten a pose to the 130-point layout of ``keypoints.npz``.

    Args:
        pose: DWposeDetector pose dict (normalized coordinates, aligned or not).
        scores: the 134 raw DWPose confidences of the same detection.
        height: canvas height in pixels.
        width: canvas width in pixels.

    Returns:
        (points, conf): float32 arrays of shape (130, 2) and (130,). Points are
        in canvas pixels, NaN where draw_pose skips them as not confident. A
        toe midpoint gets the lower confidence of its two toes.
    """
    s = np.asarray(scores, dtype=np.float32)
    conf = np.concatenate([s[:18], [min(s[18], s[19]), min(s[21], s[22])], s[24:92], s[92:134]])
    points = np.concatenate([
        pose["bodies"]["candidate"][:20],
        pose["faces"][0],
        pose["hands"].reshape(-1, 2),
    ]).astype(np.float32) * np.array([width, height], dtype=np.float32)
    visible = conf >= VISIBLE
    visible[BODY] = np.asarray(pose["bodies"]["subset"][0]) != -1
    points[~visible] = np.nan
    return points, conf.astype(np.float32)
