"""Per-frame signals of the hand-to-mouth gesture computed from a PoseSeq.

The main signal ``d`` is the distance from the closest hand point to the mouth centre divided by the head width
(min over both hands), with short gaps interpolated and the curve smoothed (median 3 + Savitzky-Golay).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter

from . import geometry as G
from . import pose as P

MAX_GAP_INTERP = 0.5  # s, default span of missing data that is linearly interpolated
SMOOTH_S = 0.5        # s, Savitzky-Golay window
BLEND_KEYS = {"jaw_open": "jawOpen", "mouth_funnel": "mouthFunnel", "mouth_pucker": "mouthPucker",
              "cheek_puff": "cheekPuff"}


@dataclass
class Signals:
    times: np.ndarray        # [T] s
    d: np.ndarray            # [T] hand-mouth distance / head width (min over hands), smoothed, NaN = unknown
    d_side: np.ndarray       # [T, 2] per hand (left, right), same units
    side: np.ndarray         # [T] int8 0/1 active (closest) hand, -1 unknown
    v: np.ndarray            # [T] dd/dt (head widths per second)
    mouth: np.ndarray        # [T, 2] px (PoseSeq frame)
    hand: np.ndarray         # [T, 2] px, closest point of the active hand
    head_w: float            # px
    hand_ear: np.ndarray     # [T] active hand to nearest ear / head width
    hand_above: np.ndarray   # [T] (mouth_y - hand_y) / head width, > 0 = hand above mouth
    head_pitch: np.ndarray   # [T] (ear_mid_y - nose_y) / head width, larger = head tilted back
    jaw_open: np.ndarray     # [T] blendshape scores 0..1
    mouth_funnel: np.ndarray
    mouth_pucker: np.ndarray
    cheek_puff: np.ndarray
    lip_gap: np.ndarray      # [T] inner-lip gap / head width
    face_ok: np.ndarray      # [T] bool, face mesh found and matching the body (geometry.face_matches)
    pose_ok: np.ndarray      # [T] bool, body pose found
    width: int
    height: int

    @property
    def fps(self) -> float:
        return frame_rate(self.times)


def frame_rate(times: np.ndarray) -> float:
    dt = np.diff(np.asarray(times, np.float64))
    dt = dt[dt > 0]
    return float(1.0 / np.median(dt)) if len(dt) else 10.0


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Inclusive (start, end) index pairs of True runs."""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    dm = np.diff(m.astype(np.int8))
    return list(zip(np.where(dm == 1)[0], np.where(dm == -1)[0] - 1))


def interp_gaps(times: np.ndarray, x: np.ndarray, max_gap: float) -> np.ndarray:
    """Linearly fill NaN runs whose valid neighbours are at most ``max_gap`` seconds apart (last axis = time)."""
    x = np.array(x, dtype=np.float64, copy=True)
    ok = np.isfinite(x)
    for a, b in runs(~ok):
        if a == 0 or b == len(x) - 1 or times[b + 1] - times[a - 1] > max_gap + 1e-6:
            continue
        x[a:b + 1] = np.interp(times[a:b + 1], [times[a - 1], times[b + 1]], [x[a - 1], x[b + 1]])
    return x


def smooth(times: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Median-3 + Savitzky-Golay (window SMOOTH_S, order 2) on each finite run; NaN stays NaN."""
    out = np.full(len(x), np.nan)
    win = max(3, int(round(SMOOTH_S * frame_rate(times))) | 1)
    for a, b in runs(np.isfinite(x)):
        seg = np.asarray(x[a:b + 1], np.float64)
        if len(seg) >= 3:
            seg = median_filter(seg, size=3, mode="nearest")
        w = min(win, len(seg) if len(seg) % 2 else len(seg) - 1)
        if w >= 5:
            seg = savgol_filter(seg, w, 2, mode="interp")
        out[a:b + 1] = seg
    return out


def derivative(times: np.ndarray, x: np.ndarray) -> np.ndarray:
    """dx/dt on each finite run (central differences), NaN elsewhere."""
    out = np.full(len(x), np.nan)
    for a, b in runs(np.isfinite(x)):
        if b > a:
            out[a:b + 1] = np.gradient(x[a:b + 1], times[a:b + 1])
    return out


def _clean(times, x, max_gap):
    """Interpolated and smoothed distance; smoothing overshoot below zero is clipped."""
    return np.maximum(smooth(times, interp_gaps(times, x, max_gap)), 0.0)


def _min_side(d_side: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    fin = np.isfinite(d_side)
    any_ok = fin.any(axis=1)
    side = np.where(any_ok, np.argmin(np.where(fin, d_side, np.inf), axis=1), -1).astype(np.int8)
    d = np.where(any_ok, np.min(np.where(fin, d_side, np.inf), axis=1), np.nan)
    return d, side


def _nan(T: int) -> np.ndarray:
    return np.full(T, np.nan)


def signals_from_xy(times, d, mouth=None, hand=None, head_w: float = 1.0, max_gap: float = MAX_GAP_INTERP,
                    width: int = 0, height: int = 0) -> Signals:
    """Signals from precomputed normalised distances ``d`` ([T] or [T, K] per hand), e.g. EatSense official poses.

    ``mouth`` [T, 2] and ``hand`` [T, K, 2] (pixels) are optional; fields that need a face are NaN.
    """
    times = np.asarray(times, np.float64)
    T = len(times)
    d = np.asarray(d, np.float64)
    d = d[:, None] if d.ndim == 1 else d
    d_side = np.stack([_clean(times, d[:, k], max_gap) for k in range(d.shape[1])], axis=1)
    dmin, side = _min_side(d_side)
    hand_xy = np.full((T, 2), np.nan)
    if hand is not None:
        hand = np.asarray(hand, np.float64).reshape(T, -1, 2)
        ok = side >= 0
        hand_xy[ok] = hand[np.where(ok)[0], side[ok]]
    mouth = np.full((T, 2), np.nan) if mouth is None else np.asarray(mouth, np.float64)
    if d_side.shape[1] == 1:
        d_side = np.concatenate([d_side, np.full((T, 1), np.nan)], axis=1)
    return Signals(times=times, d=dmin, d_side=d_side, side=side, v=derivative(times, dmin), mouth=mouth,
                   hand=hand_xy, head_w=float(head_w), hand_ear=_nan(T),
                   hand_above=(mouth[:, 1] - hand_xy[:, 1]) / head_w, head_pitch=_nan(T), jaw_open=_nan(T),
                   mouth_funnel=_nan(T), mouth_pucker=_nan(T), cheek_puff=_nan(T), lip_gap=_nan(T),
                   face_ok=np.zeros(T, bool), pose_ok=np.isfinite(dmin), width=int(width), height=int(height))


def _blend(seq: P.PoseSeq, name: str) -> np.ndarray:
    if name in seq.blend_names:
        return seq.blend[:, seq.blend_names.index(name)].astype(np.float64)
    return _nan(seq.T)


def _ears(seq: P.PoseSeq, face_ok: np.ndarray) -> np.ndarray:
    """[T, 2, 2] left/right ear points: pose ears, else face-mesh edge points (only where the face matches the body)."""
    pose_ears = np.stack([G.pose_point(seq, P.L_EAR), G.pose_point(seq, P.R_EAR)], axis=1)
    face_ears = np.stack([G.face_point(seq, 454), G.face_point(seq, 234)], axis=1)
    face_ears[~face_ok] = np.nan
    return np.where(np.isfinite(pose_ears), pose_ears, face_ears).astype(np.float64)


def compute_signals(seq: P.PoseSeq, max_gap: float = MAX_GAP_INTERP) -> Signals:
    """All per-frame signals of one clip (see :class:`Signals`)."""
    times = np.asarray(seq.times, np.float64)
    T = len(times)
    head_w = G.head_width(seq)
    face_ok = G.face_matches(seq, head_w)
    mouth = G.mouth_center(seq, head_w).astype(np.float64)
    dist, closest = G.hand_mouth_distance(seq, mouth, head_w)
    if not np.isfinite(head_w) or T == 0:
        dist = np.full((T, 2), np.nan)
        head_w = float("nan")
    d_side = np.stack([_clean(times, dist[:, k] / head_w, max_gap) for k in (0, 1)], axis=1)
    d, side = _min_side(d_side)
    mouth_i = np.stack([interp_gaps(times, mouth[:, k], max_gap) for k in (0, 1)], axis=1)
    hand_s = np.stack([np.stack([interp_gaps(times, closest[:, s, k], max_gap) for k in (0, 1)], axis=1)
                       for s in (0, 1)], axis=1)  # [T, 2 sides, 2]
    hand = np.full((T, 2), np.nan)
    ok = side >= 0
    hand[ok] = hand_s[np.where(ok)[0], side[ok]]

    ears = _ears(seq, face_ok)
    hand_ear = np.nanmin(np.linalg.norm(ears - hand[:, None, :], axis=2), axis=1, initial=np.inf)
    hand_ear = np.where(np.isfinite(hand_ear), hand_ear / head_w, np.nan)
    nose = G.pose_point(seq, P.NOSE).astype(np.float64)
    nose = np.where(np.isfinite(nose) | ~face_ok[:, None], nose, G.face_point(seq, 1))
    with warnings.catch_warnings(action="ignore", category=RuntimeWarning):
        ear_mid_y = np.nanmean(ears[:, :, 1], axis=1)
    # face-mesh signals only where the face belongs to the tracked body
    lip_gap = np.linalg.norm(G.face_point(seq, 13) - G.face_point(seq, 14), axis=1) / head_w
    lip_gap = np.where(face_ok, lip_gap, np.nan)
    blends = {k: np.where(face_ok, _blend(seq, v), np.nan) for k, v in BLEND_KEYS.items()}
    return Signals(times=times, d=d, d_side=d_side, side=side, v=derivative(times, d), mouth=mouth_i, hand=hand,
                   head_w=float(head_w), hand_ear=hand_ear, hand_above=(mouth_i[:, 1] - hand[:, 1]) / head_w,
                   head_pitch=(ear_mid_y - nose[:, 1]) / head_w, lip_gap=lip_gap.astype(np.float64),
                   face_ok=face_ok, pose_ok=np.isfinite(seq.pose[:, 0, 0]),
                   width=int(seq.width), height=int(seq.height), **blends)

