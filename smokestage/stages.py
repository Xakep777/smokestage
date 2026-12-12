"""Split hand-to-mouth gestures into stages raise -> hold -> lower -> exhale (rule-based, no training).

hold   = runs where the hand-mouth distance d < near_thr (gaps < merge_gap merged, runs < min_hold dropped),
         without the edge frames where the hand still moves faster than hold_max_speed;
raise  = from the last local maximum of d before the hold (within max_raise s), trimmed to where the approach
         speed first exceeds speed_frac * peak speed, until the hold start; None if the excursion is smaller than
         min_raise_amp or the motion was already under way at the clip start / a data gap;
lower  = the mirror image after the hold;
exhale = after the lower until the next gesture, exhale_max s or the clip end.
Frame labels use the priority hold > raise/lower > exhale > rest.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np

from . import config
from .pose import PoseSeq
from .signals import Signals, compute_signals, derivative, runs

PARAMS_JSON = config.RESULTS / "stages" / "stage_params.json"
CODE = {s: i for i, s in enumerate(config.STAGES)}


@dataclass
class StageParams:
    near_thr: float = 0.6        # d below this = hand at the mouth (head widths)
    merge_gap: float = 0.3       # s, holds separated by a shorter gap are merged
    min_hold: float = 0.2        # s, shorter holds are dropped
    max_raise: float = 2.0       # s, how far before the hold the raise may start
    max_lower: float = 2.0       # s, how far after the hold the lower may end
    speed_frac: float = 0.2      # raise/lower boundary = speed above this fraction of the peak speed
    min_raise_amp: float = 0.3   # minimal excursion of d for a raise / lower (head widths)
    hold_max_speed: float = 2.0  # head widths/s; faster frames at the hold edges go to raise / lower (0 = off)
    exhale_max: float = 2.5      # s
    max_gap_interp: float = 0.5  # s, missing data interpolated in the signal
    peak_drop: float = 0.05      # walk to the local maximum stops once d falls this far below the best value

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "StageParams":
        names = {f.name for f in fields(cls)}
        return cls(**{k: float(v) for k, v in d.items() if k in names})


def load_params(path: str | Path = PARAMS_JSON) -> StageParams:
    """Tuned parameters from stage_params.json ({"params": {...}, ...}); built-in defaults if absent."""
    path = Path(path)
    if not path.exists():
        return StageParams()
    with open(path) as f:
        return StageParams.from_dict(json.load(f)["params"])


DEFAULT_PARAMS = load_params()


@dataclass
class StageResult:
    times: np.ndarray   # [T]
    labels: np.ndarray  # [T] int8 codes of config.STAGES
    cycles: list        # {"raise": (t0,t1)|None, "hold": (t1,t2), "lower": (t2,t3)|None,
                        #  "exhale": (t3,t4)|None, "min_d": float, "side": int}


def _cross(t: np.ndarray, d: np.ndarray, i: int, j: int, thr: float) -> float:
    """Time where d crosses thr between frames i and j (linear), clipped to [t_i, t_j]."""
    if d[j] == d[i]:
        return float(t[j])
    f = np.clip((thr - d[i]) / (d[j] - d[i]), 0.0, 1.0)
    return float(t[i] + f * (t[j] - t[i]))


def _holds(t: np.ndarray, d: np.ndarray, v: np.ndarray, p: StageParams) -> list[tuple[int, int, float, float]]:
    """(first frame, last frame, start time, end time) of every hold.

    Edge frames where the hand still moves faster than hold_max_speed (towards the closest point of the run, or
    away from it) are left to the raise / lower.
    """
    merged: list[list[int]] = []
    for a, b in runs(np.isfinite(d) & (d < p.near_thr)):
        if merged and t[a] - t[merged[-1][1]] <= p.merge_gap + 1e-6:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    out = []
    T = len(t)
    for a, b in merged:
        t1 = _cross(t, d, a - 1, a, p.near_thr) if a > 0 and np.isfinite(d[a - 1]) else float(t[a])
        t2 = _cross(t, d, b, b + 1, p.near_thr) if b < T - 1 and np.isfinite(d[b + 1]) else float(t[b])
        if p.hold_max_speed > 0:
            m = a + int(np.nanargmin(d[a:b + 1]))
            a2, b2 = a, b
            while a2 < m and -v[a2] > p.hold_max_speed:
                a2 += 1
            while b2 > m and v[b2] > p.hold_max_speed:
                b2 -= 1
            if a2 > a:
                a, t1 = a2, float(t[a2] + t[a2 - 1]) / 2.0
            if b2 < b:
                b, t2 = b2, float(t[b2] + t[b2 + 1]) / 2.0
        if t2 - t1 > 1e-6 and t2 - t1 >= p.min_hold - 1e-6:
            out.append((a, b, t1, t2))
    return out


def _excursion(t, d, v, start: int, limit: int, step: int, max_s: float, p: StageParams) -> int | None:
    """Index where the raise starts (step=-1, walking back from the hold start) or the lower ends (step=+1).

    Walks away from the hold while d stays within peak_drop of its running maximum, takes the highest point, then
    trims to the first/last frame faster than speed_frac * peak speed. None if too small or truncated by an edge.
    """
    T = len(t)
    k, edge, best = start, False, d[start]
    while True:
        n = k + step
        if n < 0 or n >= T:
            edge = True
            break
        if (n - limit) * step > 0 or abs(t[n] - t[start]) > max_s + 1e-6:
            break
        if not np.isfinite(d[n]):
            edge = True
            break
        if d[n] < best - p.peak_drop:
            break
        best = max(best, d[n])
        k = n
    lo, hi = sorted((k, start))
    peak = lo + int(np.argmax(d[lo:hi + 1]))
    if d[peak] - d[start] < p.min_raise_amp:
        return None
    a, b = sorted((peak, start))
    speed = step * v[a:b + 1]  # > 0 while the hand approaches (raise) / leaves (lower) the mouth
    speed = np.where(np.isfinite(speed), speed, 0.0)
    if speed.max() <= 0:
        return None
    fast = np.where(speed >= p.speed_frac * speed.max())[0] + a
    edge_idx = fast.min() if step < 0 else fast.max()
    if edge and edge_idx == k:
        return None
    if edge_idx == start:
        return None
    return int(edge_idx)


def segment(sig: Signals, params: StageParams = DEFAULT_PARAMS) -> StageResult:
    """Stage labels and gesture cycles of one clip."""
    p = params
    t = np.asarray(sig.times, np.float64)
    d = np.asarray(sig.d, np.float64)
    v = np.asarray(sig.v, np.float64)
    T = len(t)
    labels = np.zeros(T, np.int8)
    holds = _holds(t, d, v, p) if T else []
    d_side = np.asarray(sig.d_side, np.float64)
    v_side = [derivative(t, d_side[:, k]) for k in range(d_side.shape[1])] if holds else []
    sides, raises, lowers = [], [], []
    for j, (a, b, t1, t2) in enumerate(holds):
        sd = sig.side[a:b + 1]
        sd = sd[sd >= 0]
        side = int(np.bincount(sd).argmax()) if len(sd) else -1
        sides.append(side)
        lo = holds[j - 1][1] + 1 if j > 0 else 0
        hi = holds[j + 1][0] - 1 if j + 1 < len(holds) else T - 1
        # the raise / lower of one hand is followed on that hand's own distance (the other hand may be closer)
        dd, vv = (d_side[:, side], v_side[side]) if side >= 0 else (d, v)
        r = _excursion(t, dd, vv, a, lo, -1, p.max_raise, p) if np.isfinite(dd[a]) else None
        w = _excursion(t, dd, vv, b, hi, +1, p.max_lower, p) if np.isfinite(dd[b]) else None
        raises.append((float(t[r]), t1) if r is not None and t[r] < t1 else None)
        lowers.append((t2, float(t[w])) if w is not None and t[w] > t2 else None)
    cycles = []
    for j, (a, b, t1, t2) in enumerate(holds):
        exhale = None
        if lowers[j] is not None:
            t3 = lowers[j][1]
            t4 = min(t3 + p.exhale_max, float(t[-1]))
            if j + 1 < len(holds):
                nxt = raises[j + 1][0] if raises[j + 1] is not None else holds[j + 1][2]
                t4 = min(t4, nxt)
            exhale = (t3, t4) if t4 > t3 else None
        cycles.append({"raise": raises[j], "hold": (t1, t2), "lower": lowers[j], "exhale": exhale,
                       "min_d": float(np.nanmin(d[a:b + 1])), "side": sides[j]})
    for stage in ("exhale", "raise", "lower", "hold"):
        for c in cycles:
            if c[stage] is not None:
                labels[(t >= c[stage][0] - 1e-9) & (t <= c[stage][1] + 1e-9)] = CODE[stage]
    return StageResult(times=t, labels=labels, cycles=cycles)


def stage_mask(res: StageResult, query_times: np.ndarray, stage: str) -> np.ndarray:
    """True where the query time falls inside the given stage (nearest frame of ``res.times``)."""
    q = np.asarray(query_times, np.float64)
    if len(res.times) == 0:
        return np.zeros(len(q), bool)
    t = res.times
    j = np.clip(np.searchsorted(t, q), 1, max(len(t) - 1, 1))
    i = np.where(q - t[j - 1] <= t[np.minimum(j, len(t) - 1)] - q, j - 1, np.minimum(j, len(t) - 1))
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.1
    inside = (q >= t[0] - dt) & (q <= t[-1] + dt)
    return (res.labels[i] == CODE[stage]) & inside


def main_window(res: StageResult, duration: float, length: float = 6.4) -> tuple[float, float]:
    """Window of ``length`` s centred on the main cycle (longest hold), clipped to [0, duration]."""
    duration = float(duration)
    if length >= duration:
        return 0.0, duration
    if res.cycles:
        c = max(res.cycles, key=lambda c: c["hold"][1] - c["hold"][0])
        start = c["raise"][0] if c["raise"] else c["hold"][0]
        end = c["lower"][1] if c["lower"] else c["hold"][1]
        centre = (start + end) / 2.0
    else:
        centre = duration / 2.0
    lo = float(np.clip(centre - length / 2.0, 0.0, duration - length))
    return lo, lo + length


def analyze_pose(seq: PoseSeq, params: StageParams = DEFAULT_PARAMS) -> tuple[Signals, StageResult]:
    sig = compute_signals(seq, max_gap=params.max_gap_interp)
    return sig, segment(sig, params)


def ascii_timeline(res: StageResult, d: np.ndarray | None = None, step: int = 1) -> str:
    """One character per frame (r/R/H/L/E for rest/raise/hold/lower/exhale) plus an optional coarse d line."""
    chars = np.array([".", "R", "H", "L", "E"])[res.labels[::step]]
    out = "".join(chars)
    if d is not None:
        lv = np.array(list("0123456789+"))
        q = np.where(np.isfinite(d[::step]), np.clip((d[::step] * 5).astype(int), 0, 10), -1)
        out += "\n" + "".join("_" if x < 0 else lv[x] for x in q)
    return out
