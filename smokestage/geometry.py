"""Shared geometry on top of a PoseSeq: mouth point, hand points, head width, region of interest (ROI).

All coordinates returned here are in PIXELS of the pose frame (PoseSeq.width x PoseSeq.height).
Missing values are NaN. Functions are vectorised over frames.
"""
from __future__ import annotations

import numpy as np

from . import pose as P

MIN_VIS = 0.3  # pose landmark visibility needed to trust a point
EYES = (2, 5)  # MediaPipe Pose left / right eye centres
# Frontal ratio ear-to-ear / eye-to-mouth: median over clips of the per-clip median ratio on frontal-ish frames
# (ears, eyes, nose and mouth corners visible, nose within 0.1 ear-to-ear of the ear midpoint, ears >= 10 px) of the
# 2931 Kinetics TRAIN pose caches (2214 clips with >= 3 such frames): 1.902; 1.91 / 1.88 with symmetry 0.05 / 0.2.
EAR_PER_EYE_MOUTH = 1.90
FACE_MATCH = 1.0       # head widths: the face-mesh mouth must lie this close to the pose mouth (or nose)
FOREIGN_HAND = 1.5     # head widths: a hand-model hand this far from both visible pose wrists is another person's
NO_WRIST_COST = 1e4    # px, cost of a hand on a side whose pose wrist is not seen when the head width is unknown


def _px(seq: P.PoseSeq, xy: np.ndarray) -> np.ndarray:
    out = np.array(xy[..., :2], dtype=np.float32, copy=True)
    out[..., 0] *= seq.width
    out[..., 1] *= seq.height
    return out


def pose_point(seq: P.PoseSeq, idx: int, min_vis: float = MIN_VIS) -> np.ndarray:
    """[T, 2] pixel coordinates of one pose landmark, NaN where not visible enough."""
    pts = _px(seq, seq.pose[:, idx, :2])
    vis = seq.pose[:, idx, 3]
    pts[~(vis >= min_vis)] = np.nan
    return pts


def face_point(seq: P.PoseSeq, mesh_idx: int) -> np.ndarray:
    k = P.FACE_IDX.index(mesh_idx)
    return _px(seq, seq.face[:, k, :2])


def _pose_mouth(seq: P.PoseSeq) -> np.ndarray:
    return (pose_point(seq, P.MOUTH_L) + pose_point(seq, P.MOUTH_R)) / 2.0


def _face_mouth(seq: P.PoseSeq) -> np.ndarray:
    return (face_point(seq, 13) + face_point(seq, 14)) / 2.0


def head_width(seq: P.PoseSeq) -> float:
    """Robust head width in pixels for the whole clip (median over frames), used to normalise distances.

    Per frame the larger of the pose ear-to-ear distance and EAR_PER_EYE_MOUTH x the eye-to-mouth distance (pose eye
    midpoint to mouth-corner midpoint), so the size does not shrink when the head turns towards profile. Falls back to
    face-mesh edge points, then to 2.5 x mouth width. NaN if the head is never seen.
    """
    ears = np.linalg.norm(pose_point(seq, P.L_EAR) - pose_point(seq, P.R_EAR), axis=1)
    eyes = (pose_point(seq, EYES[0]) + pose_point(seq, EYES[1])) / 2.0
    size = np.fmax(ears, EAR_PER_EYE_MOUTH * np.linalg.norm(eyes - _pose_mouth(seq), axis=1))
    face = np.linalg.norm(face_point(seq, 234) - face_point(seq, 454), axis=1)
    mouth = 2.5 * np.linalg.norm(pose_point(seq, P.MOUTH_L) - pose_point(seq, P.MOUTH_R), axis=1)
    for cand in (size, face, mouth):
        cand = cand[np.isfinite(cand) & (cand > 1.0)]
        if len(cand) >= 3:
            return float(np.median(cand))
    return float("nan")


def face_matches(seq: P.PoseSeq, head_w: float | None = None) -> np.ndarray:
    """[T] bool: the face mesh is found and belongs to the tracked body.

    The face, pose and hand models run independently, so in multi-person clips the face mesh may show another person.
    The face-mesh mouth must lie within FACE_MATCH head widths of the pose mouth-corner midpoint (the pose nose when
    the corners are not seen); without either pose point the face is accepted.
    """
    head_w = head_width(seq) if head_w is None else head_w
    face = _face_mouth(seq)
    ref = _pose_mouth(seq)
    ref = np.where(np.isnan(ref), pose_point(seq, P.NOSE), ref)
    gap = np.linalg.norm(face - ref, axis=1)
    found = np.isfinite(face).all(axis=1)
    return found & (np.isnan(ref).any(axis=1) | (gap <= FACE_MATCH * head_w))


def mouth_center(seq: P.PoseSeq, head_w: float | None = None) -> np.ndarray:
    """[T, 2] mouth centre: inner-lip midpoint from the face mesh where it matches the body (face_matches), else
    midpoint of the pose mouth corners."""
    return np.where(face_matches(seq, head_w)[:, None], _face_mouth(seq), _pose_mouth(seq))


def associated_hands(seq: P.PoseSeq, head_w: float | None = None) -> np.ndarray:
    """[T, 2, 21, 2] hand-model points (px) re-ordered so slot k belongs to body side k.

    MediaPipe handedness labels are often mirrored, so each frame keeps or swaps the two slots, whichever costs less:
    a hand costs its wrist distance to that side's pose wrist, one head width if that pose wrist is not seen, nothing
    if the slot is empty. When both pose wrists are seen, a hand farther than FOREIGN_HAND head widths from both is
    dropped (another person's hand). With one pose wrist hidden the hand is kept: at the face it is mostly the
    subject's own hand whose wrist the pose model missed.
    """
    head_w = head_width(seq) if head_w is None else head_w
    hands = _px(seq, seq.hands[..., :2])
    wr = np.stack([pose_point(seq, P.L_WRIST), pose_point(seq, P.R_WRIST)], 1)
    gap = np.linalg.norm(hands[:, :, None, 0] - wr[:, None], axis=3)                  # [T, slot, side]
    both = np.isfinite(wr).all(axis=(1, 2))
    hands[both[:, None] & (gap.min(axis=2) > FOREIGN_HAND * head_w)] = np.nan
    has_hand = np.isfinite(hands[:, :, 0]).all(axis=2)
    gap = np.where(has_hand[:, :, None], gap, 0.0)
    cost = np.where(np.isfinite(gap), gap, head_w if np.isfinite(head_w) else NO_WRIST_COST)
    keep = cost[:, 0, 0] + cost[:, 1, 1]
    swap = cost[:, 0, 1] + cost[:, 1, 0]
    return np.where((swap < keep)[:, None, None, None], hands[:, ::-1], hands)


def hand_points(seq: P.PoseSeq, side: int, hands: np.ndarray | None = None) -> np.ndarray:
    """[T, K, 2] candidate points of one hand (side 0 = left, 1 = right): 4 pose points + 21 hand-model points.

    ``hands`` = precomputed :func:`associated_hands`."""
    hands = associated_hands(seq) if hands is None else hands
    body = np.stack([pose_point(seq, i) for i in P.HAND_POINTS[side]], axis=1)  # [T,4,2]
    return np.concatenate([body, hands[:, side]], axis=1)


def hand_mouth_distance(seq: P.PoseSeq, mouth: np.ndarray | None = None,
                        head_w: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per-hand minimal distance (pixels) from any point of the hand to the mouth centre.

    Returns (dist [T, 2], closest_point [T, 2, 2]) for left / right hands; NaN when unknown.
    """
    head_w = head_width(seq) if head_w is None else head_w
    mouth = mouth_center(seq, head_w) if mouth is None else mouth
    hands = associated_hands(seq, head_w)
    T = seq.T
    dist = np.full((T, 2), np.nan, np.float32)
    closest = np.full((T, 2, 2), np.nan, np.float32)
    for side in (0, 1):
        pts = hand_points(seq, side, hands)
        d = np.linalg.norm(pts - mouth[:, None, :], axis=2)  # [T, K]
        ok = np.isfinite(d).any(axis=1)
        if ok.any():
            k = np.nanargmin(np.where(np.isfinite(d[ok]), d[ok], np.inf), axis=1)
            dist[ok, side] = d[ok][np.arange(ok.sum()), k]
            closest[ok, side] = pts[ok][np.arange(ok.sum()), k]
    return dist, closest


def roi_box(mouth_xy: np.ndarray, hand_xy: np.ndarray, head_w: float, width: int, height: int,
            scale: float = 2.2) -> np.ndarray:
    """Square box [x0, y0, x1, y1] (pixels, clipped to the frame) around the mouth and the nearest hand.

    Used to crop the "hand + mouth" region for the object detector and the ROI image features.
    If the hand is unknown the box is centred on the mouth; if the mouth is unknown, returns NaN.
    """
    mouth_xy = np.asarray(mouth_xy, dtype=np.float32)
    hand_xy = np.asarray(hand_xy, dtype=np.float32)
    if not np.all(np.isfinite(mouth_xy)) or not np.isfinite(head_w):
        return np.full(4, np.nan, np.float32)
    if np.all(np.isfinite(hand_xy)):
        c = (mouth_xy + hand_xy) / 2.0
        side = max(scale * head_w, 1.3 * float(np.linalg.norm(mouth_xy - hand_xy)) + head_w)
    else:
        c = mouth_xy
        side = scale * head_w
    side = min(side, float(max(width, height)))
    x0, y0 = c - side / 2.0
    x0 = float(np.clip(x0, 0, max(width - side, 0)))
    y0 = float(np.clip(y0, 0, max(height - side, 0)))
    return np.array([x0, y0, min(x0 + side, width), min(y0 + side, height)], np.float32)
