"""Per-clip stage features: numbers describing the raise / hold / lower / exhale stages and the gesture rhythm.

Units: durations in seconds, distances and amplitudes in head widths, speeds in head widths per second.
A feature is NaN when its stage is absent in the clip (HistGradientBoosting handles NaN natively).
"""
from __future__ import annotations

import json

import numpy as np

from . import config, pose, stages
from .signals import derivative

OBJECT_KEYS = ["cigarette", "vessel", "phone", "utensil", "food", "toothbrush"]
GROUP_FEATURES = {
    "raise": ["raise_dur", "raise_speed", "raise_amp"],
    "hold": ["hold_dur_med", "hold_dur_max", "hold_total", "near_frac", "hold_min_d", "hold_d_std", "hold_jaw",
             "hold_pucker", "hold_funnel", "hold_hand_ear", "hold_hand_above", "hold_pitch"]
            + [f"obj_{k}" for k in OBJECT_KEYS],
    "lower": ["lower_dur", "lower_speed", "lower_amp"],
    "exhale": ["exh_funnel", "exh_pucker", "exh_jaw", "exh_lip_gap", "exh_pitch_delta", "exh_dur"],
    "rhythm": ["n_cycles", "cycles_per_10s", "interval_med"],      # repetitions: hold onsets only, no durations
}
FEATURE_GROUPS: dict[str, str] = {f: g for g, fs in GROUP_FEATURES.items() for f in fs}
FEATURES: list[str] = list(FEATURE_GROUPS)          # fixed model column order
GROUPS: list[str] = list(GROUP_FEATURES)
STAGE_GROUPS = ["raise", "hold", "lower", "exhale"]
QUALITY_COLS = ["valid_frac", "face_frac", "pose_frac", "head_w_rel"]   # reliability only, never model inputs
GROUP_UA = {**{g: config.STAGE_UA[g] for g in STAGE_GROUPS}, "rhythm": "повтори жесту (ритм)"}
FEATURE_UA = {
    "raise_dur": "тривалість підйому руки, с", "raise_speed": "пікова швидкість підйому руки",
    "raise_amp": "амплітуда підйому руки",
    "hold_dur_med": "типова тривалість затримки біля рота, с", "hold_dur_max": "найдовша затримка біля рота, с",
    "hold_min_d": "найменша відстань рука–рот", "hold_d_std": "коливання відстані рука–рот під час затримки",
    "hold_jaw": "відкритість рота під час затримки", "hold_pucker": "витягнуті губи під час затримки",
    "hold_funnel": "губи «трубочкою» під час затримки", "hold_hand_ear": "відстань руки до вуха під час затримки",
    "hold_hand_above": "рука вище рота під час затримки", "hold_pitch": "нахил голови під час затримки",
    "obj_cigarette": "сигарета біля рота", "obj_vessel": "чашка чи пляшка біля рота",
    "obj_phone": "телефон біля обличчя", "obj_utensil": "столові прибори біля рота", "obj_food": "їжа біля рота",
    "obj_toothbrush": "зубна щітка біля рота",
    "lower_dur": "тривалість опускання руки, с", "lower_speed": "пікова швидкість опускання руки",
    "lower_amp": "амплітуда опускання руки",
    "exh_funnel": "губи «трубочкою» після жесту", "exh_pucker": "витягнуті губи після жесту",
    "exh_jaw": "відкритість рота після жесту", "exh_lip_gap": "проміжок між губами після жесту",
    "exh_pitch_delta": "нахил голови після жесту", "exh_dur": "тривалість фази видиху, с",
    "n_cycles": "кількість циклів «рука до рота»", "cycles_per_10s": "циклів за 10 с",
    "interval_med": "інтервал між циклами, с", "near_frac": "частка часу з рукою біля рота",
    "hold_total": "сумарний час затримок, с",
}

FEATURES_CSV = config.CACHE / "features.csv"
REST = config.STAGES.index("rest")
NAN = float("nan")


def _finite(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).ravel()
    return x[np.isfinite(x)]


def _mean(x) -> float:
    x = _finite(x)
    return float(x.mean()) if len(x) else NAN


def _median(x) -> float:
    x = _finite(x)
    return float(np.median(x)) if len(x) else NAN


def _max(x) -> float:
    x = _finite(x)
    return float(x.max()) if len(x) else NAN


def _min(x) -> float:
    x = _finite(x)
    return float(x.min()) if len(x) else NAN


def _std(x) -> float:
    x = _finite(x)
    return float(x.std()) if len(x) >= 2 else NAN


def _intervals(res, stage: str) -> list[tuple[float, float]]:
    return [tuple(c[stage]) for c in res.cycles if c.get(stage) is not None]


def _inside(times: np.ndarray, iv: tuple[float, float]) -> np.ndarray:
    return (times >= iv[0] - 1e-6) & (times <= iv[1] + 1e-6)


def _union(times: np.ndarray, ivs: list) -> np.ndarray:
    m = np.zeros(len(times), bool)
    for iv in ivs:
        m |= _inside(times, iv)
    return m


def _motion(sig, cycles: list[dict], stage: str, sign: float) -> tuple[float, float, float]:
    """(median duration, median peak speed, median amplitude) over the raise or lower intervals of the cycles.

    Speed and amplitude are measured on the moving hand's own distance (d_side of the cycle's side), as in the
    segmentation; the min-over-hands distance only when the side is unknown. sign = -1 for raise, +1 for lower.
    """
    times = np.asarray(sig.times, dtype=np.float64)
    durs, speeds, amps = [], [], []
    for c in cycles:
        iv = c.get(stage)
        if iv is None:
            continue
        side = int(c.get("side", -1))
        if side >= 0:
            d = np.asarray(sig.d_side, dtype=np.float64)[:, side]
            v = derivative(times, d)
        else:
            d, v = np.asarray(sig.d, dtype=np.float64), np.asarray(sig.v, dtype=np.float64)
        m = _inside(times, iv)
        durs.append(iv[1] - iv[0])
        speeds.append(_max(sign * v[m]))
        dm = _finite(d[m])
        amps.append(float(dm.max() - dm.min()) if len(dm) else NAN)
    if not durs:
        return NAN, NAN, NAN
    return _median(durs), _median(speeds), _median(amps)


def clip_duration(times: np.ndarray) -> float:
    """Covered time span of a sampled sequence (last - first + one step)."""
    if len(times) < 2:
        return NAN
    return float(times[-1] - times[0] + np.median(np.diff(times)))


def clip_features(sig, res, objects: dict | None = None, near_thr: float | None = None) -> dict:
    """Stage features (FEATURES order) plus quality columns (QUALITY_COLS) for one clip.

    sig: stages.Signals, res: stages.StageResult on the same time grid, objects: detector JSON
    (``{"hold": {key: max score}, ...}``) or None. ``near_thr`` defaults to stages.DEFAULT_PARAMS.near_thr.
    """
    if near_thr is None:
        near_thr = stages.DEFAULT_PARAMS.near_thr
    times = np.asarray(sig.times, dtype=np.float64)
    if len(res.labels) != len(times):
        raise ValueError("Signals and StageResult must share the time grid")
    f: dict = {}

    f["raise_dur"], f["raise_speed"], f["raise_amp"] = _motion(sig, res.cycles, "raise", -1.0)
    f["lower_dur"], f["lower_speed"], f["lower_amp"] = _motion(sig, res.cycles, "lower", +1.0)

    holds = _intervals(res, "hold")
    hold_durs = [b - a for a, b in holds]
    hm = _union(times, holds)
    rest = np.asarray(res.labels) == REST
    pitch = np.asarray(sig.head_pitch, dtype=np.float64)
    base_pitch = _median(pitch[rest]) if np.isfinite(pitch[rest]).sum() >= 3 else _median(pitch)
    if holds:
        f["hold_dur_med"] = _median(hold_durs)
        f["hold_dur_max"] = float(max(hold_durs))
        f["hold_min_d"] = _median([_min(sig.d[_inside(times, iv)]) for iv in holds])
        f["hold_d_std"] = _median([_std(sig.d[_inside(times, iv)]) for iv in holds])
        f["hold_jaw"] = _mean(sig.jaw_open[hm])
        f["hold_pucker"] = _mean(sig.mouth_pucker[hm])
        f["hold_funnel"] = _mean(sig.mouth_funnel[hm])
        f["hold_hand_ear"] = _mean(sig.hand_ear[hm])
        f["hold_hand_above"] = _mean(sig.hand_above[hm])
        f["hold_pitch"] = _mean(pitch[hm]) - base_pitch
        seen = (objects or {}).get("hold") or {}
        for k in OBJECT_KEYS:
            f[f"obj_{k}"] = float(seen[k]) if k in seen else NAN
    else:
        for name in GROUP_FEATURES["hold"]:
            f[name] = NAN
    d = np.asarray(sig.d, dtype=np.float64)
    known = np.isfinite(d)
    f["hold_total"] = float(sum(hold_durs))             # defined without holds too: 0 s / share of near frames
    f["near_frac"] = float((d[known] < near_thr).mean()) if known.any() else NAN

    exh = _intervals(res, "exhale")
    if exh:
        em = _union(times, exh)
        f["exh_funnel"] = _mean(sig.mouth_funnel[em])
        f["exh_pucker"] = _mean(sig.mouth_pucker[em])
        f["exh_jaw"] = _mean(sig.jaw_open[em])
        f["exh_lip_gap"] = _mean(sig.lip_gap[em])
        f["exh_pitch_delta"] = _mean(pitch[em]) - base_pitch
        f["exh_dur"] = _median([b - a for a, b in exh])
    else:
        for name in GROUP_FEATURES["exhale"]:
            f[name] = NAN

    duration = clip_duration(times)
    starts = sorted(a for a, _ in holds)
    f["n_cycles"] = float(len(holds))
    f["cycles_per_10s"] = 10.0 * len(holds) / duration if duration > 0 else NAN
    f["interval_med"] = _median(np.diff(starts)) if len(starts) >= 2 else NAN

    out = {k: float(f[k]) for k in FEATURES}
    out["valid_frac"] = float(known.mean()) if len(d) else 0.0
    out["face_frac"] = float(np.mean(sig.face_ok)) if len(sig.face_ok) else 0.0
    out["pose_frac"] = float(np.mean(sig.pose_ok)) if len(sig.pose_ok) else 0.0
    short = min(sig.width, sig.height)
    out["head_w_rel"] = float(sig.head_w / short) if short > 0 and np.isfinite(sig.head_w) else NAN
    return out


def load_objects(clip_id: str, dataset: str) -> dict | None:
    """Detector output for a clip (data/cache/objects/<dataset>/<clip_id>.json) or None."""
    path = config.CACHE / "objects" / dataset / f"{clip_id}.json"
    if not path.exists():
        return None
    with open(path) as fh:
        return json.load(fh)


def features_for_clip(clip_id: str, dataset: str) -> dict:
    """Features + quality columns of one clip from its pose cache (and object cache when present)."""
    seq = pose.load_pose(pose.pose_path(clip_id, dataset))
    sig, res = stages.analyze_pose(seq)
    return clip_features(sig, res, load_objects(clip_id, dataset), stages.DEFAULT_PARAMS.near_thr)
