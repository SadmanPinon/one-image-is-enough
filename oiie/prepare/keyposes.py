"""Key-pose selection (paper App. A).

Picks K frames, the reference first, by greedy farthest-point sampling (FPS)
over the driving frames in 2D keypoint space, seeded at the reference frame.
The result goes to ``<work>/keyposes.txt`` as one comma-separated line, the
reference index first and the others ascending, e.g. ``0,20,45,80,110``.

Usage:
    python -m oiie.prepare.keyposes --subject_dir work/my_subject [--k 5]
    python -m oiie.prepare.keyposes --subject_dir work/my_subject --indices 0,20,45,80,110

``--indices`` writes an explicit list.

Pose descriptor. Each frame contributes its 20 body and foot points from
``keypoints.npz``. Only confident points (score >= 0.3, the threshold DWPose
uses for drawing) count. The points are centred on the bounding box of the
frame's confident body points and divided by the box's longer side, so where
the person stands in the frame and how large they appear (camera framing,
distance) are not counted as pose change; what remains is the configuration of
the limbs. Face and hand landmarks are left out: they are 110 of the 130 points
and would outweigh the limbs with detail that barely changes the body outline,
while the nose, eyes and ears already carry head turns.

Distance. The distance between two frames is the mean Euclidean distance over
the points confident in both. Frames with fewer than ``--min_joints`` confident
body points (missed or cut-off detections) are not candidates, so FPS does not
pick detection failures as "far" poses.
"""

import argparse
import pickle
from pathlib import Path

import numpy as np

BODY = slice(0, 20)  # body and toe points in keypoints.npz (oiie.prepare.pose.BODY)
MIN_SCORE = 0.3


def normalized_body(points, scores, min_score=MIN_SCORE):
    """Centre and scale one frame's body points by their bounding box.

    Args:
        points: (130, 2) keypoints of one frame.
        scores: (130,) confidences.
        min_score: confidence a point needs to count.

    Returns:
        (20, 2) float array with NaN for points that do not count, or None if
        fewer than two points count.
    """
    body = np.asarray(points[BODY], dtype=np.float64)
    ok = np.isfinite(body).all(axis=1) & (np.asarray(scores[BODY]) >= min_score)
    if ok.sum() < 2:
        return None
    lo, hi = body[ok].min(axis=0), body[ok].max(axis=0)
    scale = float((hi - lo).max())
    if scale <= 0:
        return None
    out = (body - (lo + hi) / 2) / scale
    out[~ok] = np.nan
    return out


def pose_distances(feats, i, others):
    """Mean distance over shared confident points from frame ``i`` to ``others``.

    Args:
        feats: (N, 20, 2) normalized body points, NaN where not confident.
        i: index of one frame.
        others: (M,) indices of the frames to compare with.

    Returns:
        (M,) distances; 0 where two frames share no confident point.
    """
    d = np.linalg.norm(feats[others] - feats[i][None], axis=-1)
    shared = np.isfinite(d)
    total = np.where(shared, d, 0.0).sum(axis=1)
    count = shared.sum(axis=1)
    return np.where(count > 0, total / np.maximum(count, 1), 0.0)


def select_keyposes(points, scores, k=5, reference=0, min_joints=8, min_score=MIN_SCORE):
    """Greedy farthest-point sampling seeded at the reference frame.

    Args:
        points: (N, 130, 2) keypoints of every frame (keypoints.npz).
        scores: (N, 130) confidences.
        k: number of key poses, the reference included.
        reference: index of the reference frame.
        min_joints: confident body points a driving frame needs to be a candidate.
        min_score: confidence a point needs to count.

    Returns:
        List of k frame indices: the reference, then the others ascending.
    """
    n = len(points)
    feats = np.full((n, 20, 2), np.nan)
    usable = np.zeros(n, dtype=bool)
    for j in range(n):
        f = normalized_body(points[j], scores[j], min_score)
        if f is not None:
            feats[j] = f
            usable[j] = np.isfinite(f).all(axis=1).sum() >= min_joints
    if not np.isfinite(feats[reference]).any():
        raise SystemExit("No body detected in the reference frame; pass --indices instead.")
    candidates = np.array([j for j in range(n) if j != reference and usable[j]], dtype=int)
    if len(candidates) < k - 1:
        raise SystemExit(f"Only {len(candidates)} driving frames have {min_joints}+ confident body "
                         f"points; need {k - 1}. Lower --min_joints or pass --indices.")
    chosen = []
    nearest = pose_distances(feats, reference, candidates)
    taken = np.zeros(len(candidates), dtype=bool)
    for _ in range(k - 1):
        far = int(np.argmax(np.where(taken, -np.inf, nearest)))
        taken[far] = True
        chosen.append(int(candidates[far]))
        nearest = np.minimum(nearest, pose_distances(feats, candidates[far], candidates))
    return [reference, *sorted(chosen)]


def frame_count(work):
    """Return the number of frames in a work folder."""
    if (work / "keypoints.npz").is_file():
        with np.load(work / "keypoints.npz") as kp:
            return len(kp["keys"])
    with open(work / "frame_data.pkl", "rb") as f:
        return len(pickle.load(f))


def check_indices(indices, n, reference=0):
    """Validate an index list for a work folder with ``n`` frames.

    Args:
        indices: frame indices, the reference first.
        n: number of frames in the work folder.
        reference: index of the reference frame.

    Raises:
        SystemExit: if the list does not start at the reference, repeats an
            index, or points past the last frame.
    """
    if not indices or indices[0] != reference:
        raise SystemExit(f"The first index must be the reference frame ({reference}).")
    if len(set(indices)) != len(indices):
        raise SystemExit(f"Repeated index in {indices}.")
    bad = [i for i in indices if not 0 <= i < n]
    if bad:
        raise SystemExit(f"Indices {bad} are outside the {n} frames of this work folder.")


def parse_args(argv=None):
    """Parse the command line."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--subject_dir", type=Path, required=True, help="subject work folder <work>/<subject>")
    p.add_argument("--indices", help="explicit comma-separated list, reference first, e.g. 0,20,45,80,110")
    p.add_argument("--k", type=int, default=5, help="number of key poses, the reference included")
    p.add_argument("--min_joints", type=int, default=8,
                   help="confident body points a driving frame needs to be picked")
    return p.parse_args(argv)


def main(argv=None):
    """Select key poses and write ``keyposes.txt``."""
    args = parse_args(argv)
    if args.indices:
        indices = [int(i) for i in args.indices.split(",")]
        check_indices(indices, frame_count(args.subject_dir))
    else:
        with np.load(args.subject_dir / "keypoints.npz") as kp:
            indices = select_keyposes(kp["keypoints"], kp["scores"], k=args.k, min_joints=args.min_joints)
    line = ",".join(str(i) for i in indices)
    (args.subject_dir / "keyposes.txt").write_text(line + "\n")
    print(f"[keyposes] {args.subject_dir / 'keyposes.txt'}: {line}", flush=True)


if __name__ == "__main__":
    main()
