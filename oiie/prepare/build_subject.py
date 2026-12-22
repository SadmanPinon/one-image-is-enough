"""Build a subject work folder from one reference image and a driving video.

Usage:
    python -m oiie.prepare.build_subject --reference ref.png --driving dance.mp4 \\
        --subject_dir work/my_subject [--align] [--weights_dir WEIGHTS]
    python -m oiie.prepare.build_subject --from_pickles data/my_sequence \\
        --subject_dir work/my_sequence [--reference ref.jpg]

Files written to ``--subject_dir``:
    reference.png                    the reference image
    frame_data.pkl                   {"000000.jpg": JPEG bytes, ...}; key 0 is the
                                     reference, the next keys the driving frames
    dw_pose_with_foot_wo_face.pkl    pose maps without face landmarks, same keys
    dw_pose_with_foot_with_face.pkl  pose maps with face landmarks, same keys
    poses/0000.jpg, ...              with-face maps resized to 480x832 (W x H): the
                                     inference conditioning, one per output frame
    poses/pose.jpg                   with --driving: the pose of the reference image
    fps.txt                          frame rate of the driving frames (30 with --from_pickles)
    keypoints.npz                    drawn keypoints per key (see oiie.prepare.pose)

The pickles follow UniAnimate-DiT's training format (prepare_training_data.py)
with the reference prepended as frame 0, as in the TikTok test sequences, whose
reference is their first frame. Images keep their native resolution, after
UniAnimate-DiT's rule (landscape frames cropped to a centred square, frames
2048 px or wider halved); with --driving they are also reduced to at most 720 px
wide, about the size of the training data. The models run at 832x480 (H x W), and
``infer.py --match_reference`` restores the photo's aspect ratio afterwards.

Videos of 45 fps or more are subsampled to about 30 fps, and at most ``--max_frames``
frames (default 305, about 10 s at 30 fps) are used.

Without ``--align`` the driving poses are used as detected (self-reenactment,
as in the TikTok test). With ``--align`` they are rescaled to the reference's
body proportions and moved onto its position (see oiie.prepare.align).

``--from_pickles`` builds the folder from a sequence already in that training
format (three pickles): it copies the pickles, takes the reference from
frame index 0 of the sorted keys unless ``--reference`` is given, copies the
pose maps from ``--poses_dir`` (or renders them from the with-face pickle the
same way), and runs DWPose on the frames for keypoints.npz.
"""

import argparse
import io
import pickle
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from oiie.paths import weights_dir
from oiie.prepare import pose as dw
from oiie.prepare.align import align_to_reference

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PICKLES = ("frame_data.pkl", "dw_pose_with_foot_wo_face.pkl", "dw_pose_with_foot_with_face.pkl")
OUTPUT_FILES = ("reference.png", *PICKLES, "keypoints.npz")
MAX_FRAMES = 305
MAX_WIDTH = 720


def frame_key(index):
    """Return the pickle key of frame ``index``, e.g. ``000007.jpg``."""
    return f"{index:06d}.jpg"


def driving_rate(path):
    """Return ``(step, fps)``: keep every ``step``-th frame, which gives ``fps`` frames per second.

    A folder of images, or a video without a frame rate, counts as 30 fps.
    """
    fps = 0.0
    if not Path(path).is_dir():
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
    if not 1 <= fps <= 1000:
        return 1, 30.0
    step = max(1, round(fps / 30))
    return step, fps / step


def limit_width(frame):
    """Shrink a frame to at most ``MAX_WIDTH`` pixels wide."""
    h, w = frame.shape[:2]
    if w <= MAX_WIDTH:
        return frame
    return cv2.resize(frame, (MAX_WIDTH, round(h * MAX_WIDTH / w)), interpolation=cv2.INTER_AREA)


def read_driving(path, max_frames, step=1):
    """Yield BGR frames from a video file or a folder of images.

    Args:
        path: video file, or folder of images read in sorted file-name order.
        max_frames: stop after yielding this many frames.
        step: yield every ``step``-th frame.

    Yields:
        HxWx3 uint8 BGR frames.
    """
    path = Path(path)
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        for p in files[::step][:max_frames]:
            frame = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if frame is None:
                raise SystemExit(f"Cannot read image: {p}")
            yield frame
        return
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {path}")
    count = 0
    try:
        while count < max_frames * step:
            ok, frame = cap.read()
            if not ok:
                break
            if count % step == 0:
                yield frame
            count += 1
    finally:
        cap.release()


def prepare_out_dir(out, overwrite):
    """Create ``out`` and clear old pose maps.

    Args:
        out: subject work folder.
        overwrite: allow replacing outputs of an earlier run.

    Raises:
        SystemExit: if ``out`` holds earlier outputs and ``overwrite`` is False.
    """
    out.mkdir(parents=True, exist_ok=True)
    poses_dir = out / "poses"
    old_maps = [p for p in poses_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS] \
        if poses_dir.is_dir() else []
    existing = [name for name in OUTPUT_FILES if (out / name).exists()] + (["poses/"] if old_maps else [])
    if existing and not overwrite:
        raise SystemExit(f"{out} already holds {', '.join(existing)}; pass --overwrite to replace them.")
    for p in old_maps:
        p.unlink()


def dump_pickle(obj, path):
    """Write ``obj`` to ``path`` with pickle."""
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def write_pose_files(with_face, out_dir, height, width):
    """Write the with-face maps as ``poses/0000.jpg``, ... in key order.

    Maps are resized to ``width`` x ``height`` (LANCZOS) and saved at JPEG quality 95.

    Args:
        with_face: dict key -> with-face pose map JPEG bytes.
        out_dir: the ``poses`` folder.
        height: output height in pixels.
        width: output width in pixels.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    digits = max(4, len(str(len(with_face) - 1)))
    for i, key in enumerate(sorted(with_face)):
        img = Image.open(io.BytesIO(with_face[key])).convert("RGB")
        img = img.resize((width, height), Image.Resampling.LANCZOS)
        img.save(out_dir / f"{i:0{digits}d}.jpg", quality=95)


def save_keypoints(path, keys, points, scores, sizes):
    """Write ``keypoints.npz``.

    Arrays: ``keys`` (N,) frame keys; ``keypoints`` (N, 130, 2) float32 pixel
    coordinates on the pose-map canvas, NaN where not confident; ``scores``
    (N, 130) float32 DWPose confidences; ``image_hw`` (N, 2) canvas sizes.
    Point layout: oiie.prepare.pose.BODY, FACE, HANDS.
    """
    np.savez_compressed(
        path,
        keys=np.array(keys),
        keypoints=np.stack(points).astype(np.float32),
        scores=np.stack(scores).astype(np.float32),
        image_hw=np.array(sizes, dtype=np.int32),
    )


def build_from_inputs(args):
    """Build the work folder from ``--reference`` and ``--driving``."""
    weights = weights_dir(args.weights_dir)
    estimator = dw.PoseEstimator(weights, device=args.device, threads=args.threads)
    prepare_out_dir(args.subject_dir, args.overwrite)

    reference = cv2.imread(str(args.reference), cv2.IMREAD_COLOR)
    if reference is None:
        raise SystemExit(f"Cannot read reference image: {args.reference} (use JPG or PNG)")
    if reference.shape[1] > reference.shape[0]:
        print("[prepare] landscape photo: cropped to a centred square", flush=True)
    reference = limit_width(dw.preprocess_frame(reference))
    height, width = reference.shape[:2]
    pose_ref, scores_ref = estimator(reference)

    frames, poses, scores = [dw.encode_jpeg(reference)], [], []
    step, fps = driving_rate(args.driving)
    for i, frame in enumerate(read_driving(args.driving, args.max_frames, step)):
        frame = limit_width(dw.preprocess_frame(frame))
        driving_aspect = frame.shape[1] / frame.shape[0]
        pose, score = estimator(frame)
        poses.append(pose)
        scores.append(score)
        if frame.shape[:2] != (height, width):
            frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
        frames.append(dw.encode_jpeg(frame))
        if (i + 1) % 50 == 0:
            print(f"[prepare] {i + 1} driving frames", flush=True)
    if not poses:
        raise SystemExit(f"No frames read from {args.driving}")

    if len(poses) == args.max_frames:
        print(f"[prepare] using the first {len(poses)} frames ({len(poses) / fps:.1f} s); "
              "raise --max_frames for more", flush=True)

    if args.align:
        align_to_reference(poses, pose_ref, width / height, driving_aspect)
    poses = [pose_ref, *poses]
    scores = [scores_ref, *scores]

    keys = [frame_key(i) for i in range(len(frames))]
    frame_data, wo_face, with_face = {}, {}, {}
    points, confs = [], []
    for key, jpeg, pose, score in zip(keys, frames, poses, scores):
        frame_data[key] = jpeg
        wo_face[key], with_face[key] = dw.render_pose_maps(pose, height, width)
        p, c = dw.pose_points(pose, score, height, width)
        points.append(p)
        confs.append(c)

    cv2.imwrite(str(args.subject_dir / "reference.png"), reference)
    for name, obj in zip(PICKLES, (frame_data, wo_face, with_face)):
        dump_pickle(obj, args.subject_dir / name)
    poses_out = args.subject_dir / "poses"
    write_pose_files({k: with_face[k] for k in keys[1:]}, poses_out, args.height, args.width)
    ref_map = Image.open(io.BytesIO(with_face[keys[0]])).convert("RGB")
    ref_map.resize((args.width, args.height), Image.Resampling.LANCZOS).save(poses_out / "pose.jpg", quality=95)
    (args.subject_dir / "fps.txt").write_text(f"{fps:.3f}\n")
    save_keypoints(args.subject_dir / "keypoints.npz", keys, points, confs, [(height, width)] * len(keys))
    print(f"[prepare] {args.subject_dir}: reference + {len(keys) - 1} driving frames at {width}x{height}"
          f"{' (aligned)' if args.align else ''}", flush=True)


def build_from_pickles(args):
    """Build the work folder from a sequence in UniAnimate-DiT's training format."""
    src = args.from_pickles
    missing = [name for name in PICKLES if not (src / name).is_file()]
    if missing:
        raise SystemExit(f"{src} lacks {', '.join(missing)}")
    estimator = None
    if not args.no_keypoints:
        weights = weights_dir(args.weights_dir)
        estimator = dw.PoseEstimator(weights, device=args.device, threads=args.threads)
    prepare_out_dir(args.subject_dir, args.overwrite)

    for name in PICKLES:
        shutil.copyfile(src / name, args.subject_dir / name)
    with open(src / "frame_data.pkl", "rb") as f:
        frame_data = pickle.load(f)
    keys = sorted(frame_data)
    if list(frame_data) != keys:
        print("[prepare] warning: frame_data.pkl keys are not stored in sorted order", flush=True)

    if args.reference is not None:
        reference = cv2.imread(str(args.reference), cv2.IMREAD_COLOR)
        if reference is None:
            raise SystemExit(f"Cannot read reference image: {args.reference}")
    else:
        reference = cv2.imdecode(np.frombuffer(frame_data[keys[0]], np.uint8), cv2.IMREAD_COLOR)
    cv2.imwrite(str(args.subject_dir / "reference.png"), reference)

    (args.subject_dir / "fps.txt").write_text("30\n")
    poses_out = args.subject_dir / "poses"
    if args.poses_dir is not None:
        files = sorted(p for p in args.poses_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        if len(files) != len(keys):
            print(f"[prepare] warning: {len(files)} pose maps in {args.poses_dir} for {len(keys)} frames",
                  flush=True)
        poses_out.mkdir(parents=True, exist_ok=True)
        for p in files:
            shutil.copyfile(p, poses_out / p.name)
    else:
        with open(src / "dw_pose_with_foot_with_face.pkl", "rb") as f:
            write_pose_files(pickle.load(f), poses_out, args.height, args.width)

    if estimator is not None:
        points, confs, sizes = [], [], []
        for i, key in enumerate(keys):
            frame = cv2.imdecode(np.frombuffer(frame_data[key], np.uint8), cv2.IMREAD_COLOR)
            height, width = frame.shape[:2]
            pose, score = estimator(frame)
            p, c = dw.pose_points(pose, score, height, width)
            points.append(p)
            confs.append(c)
            sizes.append((height, width))
            if (i + 1) % 50 == 0:
                print(f"[prepare] keypoints for {i + 1}/{len(keys)} frames", flush=True)
        save_keypoints(args.subject_dir / "keypoints.npz", keys, points, confs, sizes)
    print(f"[prepare] {args.subject_dir}: {len(keys)} frames from {src.name}", flush=True)


def parse_args(argv=None):
    """Parse and check the command line."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--reference", type=Path,
                   help="reference image; with --from_pickles it replaces frame 0 as reference.png")
    p.add_argument("--driving", type=Path, help="driving video file or folder of frames")
    p.add_argument("--from_pickles", type=Path, metavar="SEQUENCE_DIR",
                   help="sequence folder in UniAnimate-DiT's training format (the three pickles)")
    p.add_argument("--poses_dir", type=Path,
                   help="with --from_pickles: folder of with-face pose maps to copy into poses/")
    p.add_argument("--subject_dir", type=Path, required=True, help="subject work folder to write")
    p.add_argument("--align", action="store_true",
                   help="rescale the driving poses to the reference's body proportions")
    p.add_argument("--weights_dir", type=Path, help="weights root (default: $OIIE_WEIGHTS)")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="device for DWPose")
    p.add_argument("--threads", type=int, default=0,
                   help="CPU threads per ONNX session; 0 uses all available CPUs")
    p.add_argument("--max_frames", type=int, default=MAX_FRAMES,
                   help="use at most this many driving frames")
    p.add_argument("--no_keypoints", action="store_true",
                   help="with --from_pickles: skip DWPose and keypoints.npz")
    p.add_argument("--height", type=int, default=832, help="height of the maps in poses/")
    p.add_argument("--width", type=int, default=480, help="width of the maps in poses/")
    p.add_argument("--overwrite", action="store_true", help="replace outputs already in --subject_dir")
    args = p.parse_args(argv)

    if (args.driving is None) == (args.from_pickles is None):
        p.error("give exactly one of --driving and --from_pickles")
    if args.driving is not None:
        if args.reference is None:
            p.error("--driving needs --reference")
        if args.poses_dir is not None or args.no_keypoints:
            p.error("--poses_dir and --no_keypoints apply only to --from_pickles")
    elif args.align:
        p.error("--align applies only to --driving")
    return args


def main(argv=None):
    """Build one subject work folder."""
    args = parse_args(argv)
    if args.from_pickles is not None:
        build_from_pickles(args)
    else:
        build_from_inputs(args)


if __name__ == "__main__":
    main()
