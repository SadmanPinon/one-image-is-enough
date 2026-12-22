"""Align a driving pose sequence to the body proportions of the reference image.

Wraps UniAnimate-DiT's ``align_pose_sequence``, which measures one global scale and
per-limb length ratios on a single driving frame and assumes that every joint was
detected. This module makes it safe for ordinary photos and videos:

- the ratios are measured on a driving frame that shows the torso from the same side as
  the reference, not blindly on the first frame;
- a limb that is missing in either image, or whose ratio is implausible, keeps the global
  scale;
- points that were not detected stay hidden and do not displace the visible joints;
- lengths are measured in square pixels, so the photo's aspect ratio does not distort them;
- the head and the hands keep their shape: they are scaled uniformly, by the ratio of the face
  heights, and follow the nose and the wrists.
"""

import copy

import numpy as np

from dwpose.pose_align import align_pose_sequence

NOSE, NECK, R_SHOULDER, L_SHOULDER, R_HIP, L_HIP = 0, 1, 2, 5, 8, 11
HEAD = (14, 15, 16, 17)  # eyes and ears
WRISTS = (7, 4)  # body joints of pose["hands"][0] and [1]
TORSO = (NECK, R_SHOULDER, L_SHOULDER, R_HIP, L_HIP)
# (joint, parent) pairs whose length align_pose_sequence rescales, parents first.
LIMBS = ((0, 1), (2, 1), (5, 1), (3, 2), (4, 3), (6, 5), (7, 6), (14, 0), (15, 0),
         (16, 14), (17, 15), (9, 8), (10, 9), (12, 11), (13, 12))
MAX_RATIO = 3.0
MIN_TORSO = 0.02  # smallest usable shoulder width or torso height, as a fraction of the image


def _visible(pose):
    """Return the visibility of the 20 body and foot points as a boolean array."""
    return np.asarray(pose["bodies"]["subset"][0]) != -1


def _torso(pose):
    """Return (signed shoulder width, signed torso height), or None if a torso joint is missing."""
    if not _visible(pose)[list(TORSO)].all():
        return None
    c = pose["bodies"]["candidate"]
    width = c[L_SHOULDER][0] - c[R_SHOULDER][0]
    height = 0.5 * (c[R_HIP][1] + c[L_HIP][1] - c[R_SHOULDER][1] - c[L_SHOULDER][1])
    return float(width), float(height)


def _pick_template(poses, ref_torso):
    """Return the index of the driving frame on which the ratios are measured.

    Among the frames that show the torso facing the same way as the reference with at
    least 70% of the widest shoulder width, the first one with the most visible joints.
    """
    usable = {}
    for i, pose in enumerate(poses):
        torso = _torso(pose)
        if torso is None or min(abs(torso[0]), abs(torso[1])) < MIN_TORSO:
            continue
        if torso[0] * ref_torso[0] > 0 and torso[1] * ref_torso[1] > 0:
            usable[i] = abs(torso[0])
    if not usable:
        return None
    widest = max(usable.values())
    frames = [i for i, width in usable.items() if width >= 0.7 * widest]
    return max(frames, key=lambda i: (int(_visible(poses[i])[:18].sum()), -i))


def _scale_x(pose, factor):
    """Multiply every x coordinate of a pose in place."""
    pose["bodies"]["candidate"][:, 0] *= factor
    pose["faces"][..., 0] *= factor
    pose["hands"][..., 0] *= factor


def _fill_hidden(pose):
    """Give hidden joints a nearby visible position.

    ``align_pose_sequence`` moves each joint by an offset computed from its parent. A hidden
    joint placed on its neighbour makes that offset zero instead of arbitrary.
    """
    points, seen = pose["bodies"]["candidate"], _visible(pose)
    for joint, nearby in ((NECK, (2, 5, 0, 14, 15, 3, 6, 4, 7)), (R_HIP, (9, 10)), (L_HIP, (12, 13))):
        if not seen[joint]:
            points[joint] = next((points[n] for n in nearby if seen[n]), points[joint])
    for joint, parent in LIMBS:
        if not seen[joint]:
            points[joint] = points[parent]


def _face_height(pose):
    """Return the vertical extent of the 68 face landmarks, or None if some are missing."""
    y = pose["faces"][0, :, 1]
    return float(y.max() - y.min()) if (pose["faces"] >= 0).all() and y.max() > y.min() else None


def _head_scale(poses, ref, default):
    """Return the uniform scale of the head: reference face height / median driving face height."""
    ref_height = _face_height(ref)
    heights = [h for h in map(_face_height, poses) if h]
    if ref_height is None or not heights:
        return default
    return float(np.clip(ref_height / np.median(heights), 1 / MAX_RATIO, MAX_RATIO))


def align_to_reference(poses, pose_ref, aspect, driving_aspect):
    """Rescale and move ``poses`` onto the reference body.

    Args:
        poses: DWposeDetector pose dicts of the driving frames, modified in place.
        pose_ref: Pose dict of the reference image, not modified.
        aspect: Width / height of the reference image, on which the poses are drawn.
        driving_aspect: Width / height of the driving frames.

    Raises:
        SystemExit: if the reference or the driving video does not show a usable torso.
    """
    ref = copy.deepcopy(pose_ref)
    _scale_x(ref, aspect)
    for pose in poses:
        _scale_x(pose, driving_aspect)

    ref_torso = _torso(ref)
    if ref_torso is None or min(abs(ref_torso[0]), abs(ref_torso[1])) < MIN_TORSO:
        raise SystemExit("--align needs a photo that shows both shoulders and both hips, "
                         "with the person turned towards or away from the camera.")
    template = _pick_template(poses, ref_torso)
    if template is None:
        raise SystemExit("--align found no driving frame that shows both shoulders and both hips "
                         "from the same side as the photo.")

    torso = _torso(poses[template])
    scale = np.array([ref_torso[0] / torso[0], ref_torso[1] / torso[1]])
    if scale.max() > MAX_RATIO or scale.min() < 1 / MAX_RATIO:
        raise SystemExit(f"--align would scale the driving pose by {scale[0]:.2f} x {scale[1]:.2f}. "
                         "Use a photo and a video that frame the person at a similar size.")

    head_scale = _head_scale(poses, ref, default=float(np.sqrt(scale.prod())))
    hidden = [((p["faces"] < 0).any(axis=-1), (p["hands"] < 0).any(axis=-1)) for p in poses]
    detected = [copy.deepcopy(p) for p in poses]

    ref_points, points = ref["bodies"]["candidate"], poses[template]["bodies"]["candidate"]
    ref_seen, seen = _visible(ref), _visible(poses[template])
    kept_global = []
    for joint, parent in LIMBS:
        if not seen[joint]:
            points[joint] = points[parent] + 0.05  # hidden joint: any non-zero length works
        limb = (points[joint] - points[parent]) * scale
        measured = bool(seen[joint] and seen[parent] and ref_seen[joint] and ref_seen[parent])
        if measured:
            ratio = np.linalg.norm(ref_points[joint] - ref_points[parent]) / max(np.linalg.norm(limb), 1e-6)
            measured = 1 / MAX_RATIO <= ratio <= MAX_RATIO
        if not measured:
            ref_points[joint] = ref_points[parent] + limb
            kept_global.append(joint)

    for i, pose in enumerate(poses):
        if i != template:
            _fill_hidden(pose)
    align_pose_sequence([poses[template], *poses[:template], *poses[template + 1:]], ref)

    for pose, (face_hidden, hand_hidden), old in zip(poses, hidden, detected):
        points, old_points, seen = pose["bodies"]["candidate"], old["bodies"]["candidate"], _visible(pose)
        if seen[NOSE]:
            shift = points[NOSE] - old_points[NOSE] * head_scale
            pose["faces"][...] = old["faces"] * head_scale + shift
            points[list(HEAD)] = old_points[list(HEAD)] * head_scale + shift
        for hand, wrist in enumerate(WRISTS):
            if seen[wrist]:
                pose["hands"][hand] = (old["hands"][hand] - old_points[wrist]) * head_scale + points[wrist]
            else:
                hand_hidden[hand] = True
        _scale_x(pose, 1 / aspect)
        pose["faces"][face_hidden] = -1
        pose["hands"][hand_hidden] = -1
        points[~seen] = -1
    print(f"[prepare] aligned on driving frame {template}: body scale {scale[0]:.2f} x {scale[1]:.2f}, "
          f"head scale {head_scale:.2f}, "
          f"{len(LIMBS) - len(kept_global)}/{len(LIMBS)} limbs measured", flush=True)
