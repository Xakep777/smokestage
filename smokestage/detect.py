"""Objects in the hand + mouth region (module B).

:class:`ObjectDetector` runs two YOLO11n models on RGB crops: the fine-tuned cigarette detector and the COCO model
(vessel, phone, utensil, food, toothbrush). :func:`clip_objects` picks frames at the middle of the holds (or evenly
spaced frames), crops the ROI from ORIGINAL-resolution frames and summarises the scores in the format of
``data/cache/objects/<dataset>/<clip_id>.json``.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from . import config, geometry
from . import pose as P

CIG_WEIGHTS = config.MODELS / "detector" / "cigarette_yolo11n.pt"
COCO_WEIGHTS = config.MODELS / "ultralytics" / "yolo11n.pt"

OBJECT_KEYS = ["cigarette", "vessel", "phone", "utensil", "food", "toothbrush"]
COCO_GROUPS = {
    "vessel": (39, 40, 41),             # bottle, wine glass, cup
    "phone": (67,),                     # cell phone
    "utensil": (42, 43, 44),            # fork, knife, spoon
    "food": (45, *range(46, 56)),       # bowl, banana .. cake
    "toothbrush": (79,),
}
COCO_TO_KEY = {c: k for k, ids in COCO_GROUPS.items() for c in ids}

MAX_HOLDS = 4        # frames at the middle of at most this many (longest) holds
N_FALLBACK = 3       # evenly spaced frames when there is no hold
DET_CONF = 0.05      # keep low-confidence boxes so the scores stay graded
NEAR_WINDOW = 0.3    # s: look for a visible mouth / hand this far from the requested time


def objects_path(clip_id: str, dataset: str) -> Path:
    return config.CACHE / "objects" / dataset / f"{clip_id}.json"


def empty_scores() -> dict[str, float]:
    return {k: 0.0 for k in OBJECT_KEYS}


class ObjectDetector:
    """Fine-tuned cigarette YOLO11n + COCO YOLO11n; ``scores`` returns the max confidence per object key."""

    def __init__(self, device=None, imgsz: int = 320, conf: float = DET_CONF, batch: int = 32,
                 cig_weights: Path = CIG_WEIGHTS, coco_weights: Path = COCO_WEIGHTS):
        from ultralytics import YOLO

        dev = config.device() if device is None else device
        self.device = str(getattr(dev, "type", dev))
        self.imgsz, self.conf, self.batch = imgsz, conf, batch
        self.cig = YOLO(str(cig_weights))
        self.coco = YOLO(str(coco_weights))
        self.coco_classes = sorted(COCO_TO_KEY)

    def _predict(self, model, images: list[np.ndarray], classes=None) -> list[tuple[np.ndarray, np.ndarray]]:
        # rect=False: always a square letterbox, so a crop is preprocessed the same alone or in a mixed batch
        res = model.predict(images, imgsz=self.imgsz, conf=self.conf, device=self.device, classes=classes,
                            rect=False, verbose=False)
        return [(r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy()) for r in res]

    def scores(self, crops: list[np.ndarray | None]) -> list[dict[str, float]]:
        """Per RGB crop: {key: max confidence, 0 if nothing}. Empty / missing crops get all zeros."""
        out = [empty_scores() for _ in crops]
        valid = [i for i, c in enumerate(crops) if c is not None and c.ndim == 3 and min(c.shape[:2]) >= 2]
        for s in range(0, len(valid), self.batch):
            idx = valid[s:s + self.batch]
            bgr = [np.ascontiguousarray(crops[i][..., ::-1]) for i in idx]  # Ultralytics expects BGR arrays
            for i, (_, conf) in zip(idx, self._predict(self.cig, bgr)):
                if len(conf):
                    out[i]["cigarette"] = float(conf.max())
            for i, (cls, conf) in zip(idx, self._predict(self.coco, bgr, self.coco_classes)):
                for c, p in zip(cls, conf):
                    key = COCO_TO_KEY[int(c)]
                    out[i][key] = max(out[i][key], float(p))
        return out


def clip_duration(seq: P.PoseSeq) -> float:
    if seq.n_src_frames > 0 and seq.src_fps > 0:
        return seq.n_src_frames / seq.src_fps
    return float(seq.times[-1]) + 1.0 / seq.sample_fps if seq.T else 0.0


def select_times(seq: P.PoseSeq, stage_result=None, max_holds: int = MAX_HOLDS,
                 n_fallback: int = N_FALLBACK) -> list[tuple[float, str, int]]:
    """Frames to analyse as (time s, kind, hand side): middles of up to ``max_holds`` longest holds in time order
    (kind "hold", side of the cycle or -1); with no hold, ``n_fallback`` evenly spaced frames (kind "sample") from
    the first pose sample on (a slice of a longer video keeps its absolute times)."""
    cycles = [c for c in (getattr(stage_result, "cycles", None) or []) if c.get("hold") is not None]
    if cycles:
        cycles = sorted(cycles, key=lambda c: c["hold"][1] - c["hold"][0], reverse=True)[:max_holds]
        cycles.sort(key=lambda c: c["hold"][0])
        out = []
        for c in cycles:
            side = c.get("side")
            side = int(side) if side is not None and int(side) in (0, 1) else -1
            out.append(((c["hold"][0] + c["hold"][1]) / 2.0, "hold", side))
        return out
    dur = clip_duration(seq)
    t0 = float(seq.times[0]) if seq.T else 0.0
    return [(t0 + dur * (i + 1) / (n_fallback + 1), "sample", -1) for i in range(n_fallback)]


def pose_geometry(seq: P.PoseSeq) -> dict:
    """Per-frame mouth, hand points and the clip head width (pose-frame pixels), computed once per clip."""
    mouth = geometry.mouth_center(seq)
    dist, closest = geometry.hand_mouth_distance(seq, mouth)
    return {"mouth": mouth, "dist": dist, "closest": closest, "head_w": geometry.head_width(seq)}


def roi_at(seq: P.PoseSeq, t: float, side: int = -1, geo: dict | None = None) -> np.ndarray:
    """ROI box [x0, y0, x1, y1] in pose-frame pixels at time ``t`` (NaN if the mouth is not seen nearby).

    Uses the pose frame nearest to ``t`` (within NEAR_WINDOW) that shows the mouth, preferring one that also shows
    the hand (the given side, else the hand closest to the mouth)."""
    geo = pose_geometry(seq) if geo is None else geo
    if not seq.T:
        return np.full(4, np.nan, np.float32)
    gap = np.abs(seq.times - t)
    order = np.argsort(gap, kind="stable")
    near = order[gap[order] <= NEAR_WINDOW]
    order = near if len(near) else order[:1]

    def hand(k: int) -> np.ndarray:
        d = geo["dist"][k]
        if side in (0, 1) and np.isfinite(d[side]):
            return geo["closest"][k, side]
        if np.isfinite(d).any():
            return geo["closest"][k, int(np.nanargmin(d))]
        return np.full(2, np.nan, np.float32)

    for need_hand in (True, False):
        for k in order:
            if not np.all(np.isfinite(geo["mouth"][k])):
                continue
            h = hand(k)
            if need_hand and not np.all(np.isfinite(h)):
                continue
            return geometry.roi_box(geo["mouth"][k], h, geo["head_w"], seq.width, seq.height)
    return np.full(4, np.nan, np.float32)


def fallback_box(width: int, height: int) -> np.ndarray:
    """Central square of the upper half of the frame (used when the ROI is unknown)."""
    side = min(width, height / 2.0)
    x0, y0 = (width - side) / 2.0, (height / 2.0 - side) / 2.0
    return np.array([x0, y0, x0 + side, y0 + side], np.float32)


def read_frames_at(video_path: str | Path, times: list[float]) -> tuple[list[np.ndarray], int, int]:
    """RGB frames at full resolution for the given times (frame index = round(t * fps), clamped to the last
    decodable frame). Decodes sequentially with grab() so the index is exact. Returns (frames, width, height)."""
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    wanted = [max(int(round(t * fps)), 0) for t in times]
    got: dict[int, np.ndarray] = {}
    i, last = 0, max(wanted, default=-1)
    while i <= last and cap.grab():
        if i in wanted:
            ok, fr = cap.retrieve()
            if ok:
                got[i] = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        i += 1
    cap.release()
    missing = [w for w in wanted if w not in got]
    if missing and i > 0:  # requested past the real end (frame count / fps metadata off): take the last frame
        frames, _, _ = read_frames_at(video_path, [(i - 1) / fps])
        if frames:
            for w in missing:
                got[w] = frames[0]
    if len(got) < len(set(wanted)):
        raise ValueError(f"cannot decode frames {sorted(set(wanted) - set(got))} of {video_path}")
    h, w = next(iter(got.values())).shape[:2] if got else (0, 0)
    return [got[k] for k in wanted], w, h


def clip_crops(video_path: str | Path, seq: P.PoseSeq, stage_result=None) -> tuple[list[dict], list[np.ndarray]]:
    """Frame descriptions (t, stage, roi source, box in original px) and the matching RGB ROI crops."""
    picks = select_times(seq, stage_result)
    frames, W, H = read_frames_at(video_path, [t for t, _, _ in picks])
    geo = pose_geometry(seq)
    scale = np.array([W / seq.width, H / seq.height] * 2, np.float32) if seq.width and seq.height else None
    meta, crops = [], []
    for (t, kind, side), fr in zip(picks, frames):
        box = roi_at(seq, t, side, geo)
        roi_ok = scale is not None and bool(np.all(np.isfinite(box)))
        box = box * scale if roi_ok else fallback_box(W, H)
        x0, y0 = int(max(np.floor(box[0]), 0)), int(max(np.floor(box[1]), 0))
        x1, y1 = int(min(np.ceil(box[2]), W)), int(min(np.ceil(box[3]), H))
        crops.append(fr[y0:y1, x0:x1])
        meta.append({"t": round(float(t), 3), "stage": kind, "roi": "pose" if roi_ok else "fallback",
                     "box": [round(float(v), 1) for v in box]})
    return meta, crops


def summarize(meta: list[dict], scores: list[dict]) -> dict:
    """JSON record: {"hold": {key: max} | None, "any": {key: max}, "frames": [{t, stage, roi, box, scores}]}."""
    frames = [{**m, "scores": {k: round(float(s[k]), 4) for k in OBJECT_KEYS}} for m, s in zip(meta, scores)]

    def best(fs: list[dict]) -> dict[str, float]:
        return {k: max((f["scores"][k] for f in fs), default=0.0) for k in OBJECT_KEYS}

    hold = [f for f in frames if f["stage"] == "hold"]
    return {"hold": best(hold) if hold else None, "any": best(frames), "frames": frames}


def clip_objects(video_path: str | Path, seq: P.PoseSeq, stage_result, detector: ObjectDetector) -> dict:
    """Object scores of one clip (frames at the holds, or evenly spaced when ``stage_result`` has no hold)."""
    meta, crops = clip_crops(video_path, seq, stage_result)
    return summarize(meta, detector.scores(crops))
