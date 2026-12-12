"""Per-frame ResNet-50 features of the full frame and of the hand + mouth region (module C).

One clip -> ``data/cache/frames/<dataset>/<clip_id>.npz`` with keys
    times     float32 [T]        seconds (5 frames per second over the whole clip)
    glob      float16 [T, 2048]  ResNet-50 (ImageNet V2, fc removed) on the full frame (short side 256, centre 224)
    roi       float16 [T, 2048]  same network on the hand + mouth crop (square, padded with grey, resized 224)
    roi_box   float32 [T, 4]     crop box x0, y0, x1, y1 in ORIGINAL video pixels
    roi_ok    bool    [T]        True when the box came from the pose cache, False = fallback (upper-half square)
    has_pose  bool               a pose file was available at extraction time
    width, height                original frame size
    max_side  int                frames were decoded with the longer side shrunk to at most this (MAX_SIDE)
``data/cache/frames/neutral.npz`` holds the features of a mid-grey image (keys ``glob``, ``roi``, float32 [2048]).
"""
from __future__ import annotations

import zlib
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from . import config, geometry
from . import pose as P

SAMPLE_FPS = 5.0
MAX_SIDE = 1280    # px, longer side of the decoded frames (training cache and uploads alike); crops are 224
FEAT_DIM = 2048
IMG = 224
GREY = 128
MAX_GAP = 1.0      # s, longest pose gap bridged by interpolation
EDGE_TOL = 0.15    # s, how far a query may lie outside the known pose samples
FRAMES_DIR = config.CACHE / "frames"
NEUTRAL_PATH = FRAMES_DIR / "neutral.npz"
WEIGHTS_FILE = config.MODELS / "torch" / "hub" / "checkpoints" / "resnet50-11ad3fa6.pth"
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


def frames_path(clip_id: str, dataset: str) -> Path:
    return FRAMES_DIR / dataset / f"{clip_id}.npz"


def balanced(rows: list[dict], limit: int = 0) -> list[dict]:
    """Round-robin over labels in a fixed pseudo-random order, so the first `limit` rows are class-balanced."""
    by_label = defaultdict(list)
    for r in sorted(rows, key=lambda r: zlib.crc32(r["clip_id"].encode())):
        by_label[r["label"]].append(r)
    out, k = [], 0
    while len(out) < len(rows):
        for lab in sorted(by_label):
            if k < len(by_label[lab]):
                out.append(by_label[lab][k])
        k += 1
    return out[:limit] if limit else out


def _interp_track(t_src: np.ndarray, xy: np.ndarray, t_query: np.ndarray) -> np.ndarray:
    """Linear interpolation of a [T, 2] track (NaN = unknown) to query times; NaN across gaps > MAX_GAP."""
    out = np.full((len(t_query), 2), np.nan, np.float32)
    ok = np.isfinite(xy).all(axis=1)
    if not ok.any():
        return out
    ts, v = t_src[ok].astype(np.float64), xy[ok]
    j = np.searchsorted(ts, t_query)
    lo = np.clip(j - 1, 0, len(ts) - 1)
    hi = np.clip(j, 0, len(ts) - 1)
    t0, t1 = ts[lo], ts[hi]
    w = np.clip(np.where(t1 > t0, (t_query - t0) / np.maximum(t1 - t0, 1e-9), 0.0), 0.0, 1.0)
    inside = (t_query >= t0) & (t_query <= t1) & (t1 - t0 <= MAX_GAP)
    nearest = np.where(np.abs(t_query - t0) <= np.abs(t_query - t1), lo, hi)
    val = np.where(inside[:, None], v[lo] * (1 - w)[:, None] + v[hi] * w[:, None], v[nearest])
    good = inside | (np.abs(t_query - ts[nearest]) <= EDGE_TOL)
    out[good] = val[good]
    return out


def fallback_box(width: int, height: int) -> np.ndarray:
    """Central square of the upper half of the frame."""
    side = float(min(width, height / 2.0))
    x0 = (width - side) / 2.0
    y0 = (height / 2.0 - side) / 2.0
    return np.array([x0, y0, x0 + side, y0 + side], np.float32)


def roi_boxes(seq: P.PoseSeq | None, times: np.ndarray, width: int, height: int):
    """Hand + mouth boxes in original pixels for each frame time -> (boxes [T, 4] f32, ok [T] bool)."""
    T = len(times)
    boxes = np.tile(fallback_box(width, height), (T, 1))
    ok = np.zeros(T, bool)
    if seq is None or seq.T == 0 or seq.width <= 0 or seq.height <= 0:
        return boxes, ok
    sx, sy = width / seq.width, height / seq.height
    head_w = geometry.head_width(seq) * (sx + sy) / 2.0
    if not np.isfinite(head_w):
        return boxes, ok
    mouth = geometry.mouth_center(seq)
    dist, closest = geometry.hand_mouth_distance(seq, mouth)
    known = np.isfinite(dist).any(axis=1)
    side = np.argmin(np.where(np.isfinite(dist), dist, np.inf), axis=1)
    hand = np.where(known[:, None], closest[np.arange(seq.T), side], np.nan)
    scale = np.array([sx, sy], np.float32)
    t_q = np.asarray(times, np.float64)
    mouth_q = _interp_track(seq.times, mouth, t_q) * scale
    hand_q = _interp_track(seq.times, hand, t_q) * scale
    for k in range(T):
        if np.all(np.isfinite(mouth_q[k])):
            boxes[k] = geometry.roi_box(mouth_q[k], hand_q[k], head_w, width, height)
            ok[k] = True
    return boxes, ok


def _resize(img: np.ndarray, w: int, h: int) -> np.ndarray:
    """Antialiased resize: exact-integer INTER_AREA (OpenCV fast path) down to < 2x the target, then bilinear.

    Measured ~0.2 ms per 630 px crop vs ~18 ms for a fractional INTER_AREA (mean difference 0.45 grey levels).
    """
    k = min(img.shape[1] // w, img.shape[0] // h)
    if k >= 2:
        hh, ww = img.shape[0] // k * k, img.shape[1] // k * k
        img = cv2.resize(img[:hh, :ww], (ww // k, hh // k), interpolation=cv2.INTER_AREA)
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)


def crop_square(frame: np.ndarray, box: np.ndarray, size: int = IMG) -> np.ndarray:
    """Crop box (clipped to the frame), pad to a square with grey, resize to size x size."""
    h, w = frame.shape[:2]
    x0, y0 = int(np.floor(max(box[0], 0))), int(np.floor(max(box[1], 0)))
    x1, y1 = int(np.ceil(min(box[2], w))), int(np.ceil(min(box[3], h)))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return np.full((size, size, 3), GREY, np.uint8)
    crop = frame[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    s = max(ch, cw)
    if ch != cw:
        top, left = (s - ch) // 2, (s - cw) // 2
        crop = cv2.copyMakeBorder(crop, top, s - ch - top, left, s - cw - left, cv2.BORDER_CONSTANT,
                                  value=(GREY, GREY, GREY))
    return _resize(crop, size, size)


def full_frame(frame: np.ndarray, short: int = 256, size: int = IMG) -> np.ndarray:
    """Same view as "resize the short side to `short`, centre crop size x size" (crop first, then resize)."""
    h, w = frame.shape[:2]
    side = min(h, w, max(2, round(min(h, w) * size / short)))
    y0, x0 = (h - side) // 2, (w - side) // 2
    return _resize(frame[y0:y0 + side, x0:x0 + side], size, size)


def source_scale(video: str | Path, width: int, height: int, max_side: int) -> float:
    """Original / decoded frame size (1 unless read_frames shrank the frames to max_side)."""
    if max(width, height) < max_side:
        return 1.0
    cap = cv2.VideoCapture(str(video))
    long_side = max(cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT))  # rotation-proof
    cap.release()
    return long_side / max(width, height) if long_side > 0 else 1.0


def prepare_clip(video: str | Path, seq: P.PoseSeq | None, sample_fps: float = SAMPLE_FPS, max_side: int = MAX_SIDE,
                 window: tuple[float, float] | None = None) -> dict:
    """CPU part: decode at sample_fps (longer side <= max_side), compute ROI boxes, make the 224 x 224 crops.

    ``window`` = (t0, t1) s keeps only the frames with t0 <= t < t1 (the analysis window of an upload)."""
    frames, times, meta = P.read_frames(video, sample_fps=sample_fps, max_side=max_side)
    if window is not None:
        keep = (times >= window[0] - 1e-6) & (times < window[1] - 1e-6)
        frames, times = [f for f, k in zip(frames, keep) if k], times[keep]
    if not frames:
        raise ValueError(f"no frames decoded from {video}")
    width, height = meta["width"], meta["height"]
    boxes, ok = roi_boxes(seq, times, width, height)
    glob = np.stack([full_frame(f) for f in frames])
    roi = np.stack([crop_square(f, b) for f, b in zip(frames, boxes)])
    scale = source_scale(video, width, height, max_side)
    return {"times": times.astype(np.float32), "glob_img": glob, "roi_img": roi, "roi_box": boxes * scale,
            "roi_ok": ok, "has_pose": seq is not None, "width": round(width * scale),
            "height": round(height * scale), "max_side": max_side}


class FrameEncoder:
    """ResNet-50 (ImageNet V2 weights from the local torch hub cache) without the fc layer, fp32.

    fp16 was measured on this Mac (MPS): autocast 112 img/s vs fp32 channels-last 128 img/s, so it is not used.
    """

    def __init__(self, device=None, batch_size: int = 128):
        import torch
        from torchvision.models import ResNet50_Weights, resnet50

        if not WEIGHTS_FILE.exists():
            raise FileNotFoundError(f"ResNet-50 weights missing: {WEIGHTS_FILE}")
        self.torch = torch
        self.device = torch.device(device) if device is not None else config.device()
        net = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        net.fc = torch.nn.Identity()
        self.net = net.eval().to(self.device).to(memory_format=torch.channels_last)
        self.batch_size = batch_size
        self.mean = torch.tensor(_MEAN, device=self.device).view(1, 3, 1, 1) * 255
        self.std = torch.tensor(_STD, device=self.device).view(1, 3, 1, 1) * 255

    def encode(self, images: np.ndarray) -> np.ndarray:
        """uint8 [N, 224, 224, 3] RGB -> float32 [N, 2048]."""
        torch = self.torch
        out = []
        with torch.inference_mode():
            for i in range(0, len(images), self.batch_size):
                x = torch.from_numpy(np.ascontiguousarray(images[i:i + self.batch_size])).to(self.device)
                x = (x.permute(0, 3, 1, 2).float() - self.mean) / self.std
                out.append(self.net(x.contiguous(memory_format=torch.channels_last)).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, FEAT_DIM), np.float32)


def encode_clip(prep: dict, encoder: FrameEncoder) -> dict:
    """GPU part: features of the prepared crops (one ResNet pass over full frames and ROIs together)."""
    T = len(prep["times"])
    f = encoder.encode(np.concatenate([prep["glob_img"], prep["roi_img"]]))
    return {"times": prep["times"], "glob": f[:T].astype(np.float16), "roi": f[T:].astype(np.float16),
            "roi_box": prep["roi_box"].astype(np.float32), "roi_ok": prep["roi_ok"],
            "has_pose": bool(prep["has_pose"]), "width": prep["width"], "height": prep["height"],
            "max_side": int(prep["max_side"])}


def extract_clip(video: str | Path, seq: P.PoseSeq | str | Path | None, encoder: FrameEncoder,
                 window: tuple[float, float] | None = None) -> dict:
    """Features of one video (only the frames inside ``window`` when given); `seq` = PoseSeq, path to a pose .npz,
    or None (fallback ROI)."""
    if seq is not None and not isinstance(seq, P.PoseSeq):
        seq = P.load_pose(seq)
    return encode_clip(prepare_clip(video, seq, window=window), encoder)


def save_features(feats: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **feats)
    tmp.replace(path)
    return path


def load_features(path: str | Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def neutral_features(encoder: FrameEncoder | None = None, path: Path = NEUTRAL_PATH) -> dict:
    """Features of a mid-grey image (cached in neutral.npz); identical for the full-frame and ROI paths."""
    if path.exists():
        return load_features(path)
    encoder = encoder or FrameEncoder()
    grey = np.full((1, IMG, IMG, 3), GREY, np.uint8)
    f = encoder.encode(grey)[0].astype(np.float32)
    feats = {"glob": f, "roi": f.copy()}
    save_features(feats, path)
    return feats


class ClipDataset:
    """Map-style dataset for torch DataLoader workers: job (clip_id, dataset, video, pose_path|None) -> prepared."""

    def __init__(self, jobs: list[tuple]):
        self.jobs = jobs

    def __len__(self) -> int:
        return len(self.jobs)

    def __getitem__(self, i: int) -> dict:
        clip_id, dataset, video, pose_file = self.jobs[i]
        try:
            seq = P.load_pose(pose_file) if pose_file is not None else None
            prep = prepare_clip(video, seq)
            prep.update(clip_id=clip_id, dataset=dataset, error=None)
            return prep
        except Exception as e:  # reported by the caller, extraction continues
            return {"clip_id": clip_id, "dataset": dataset, "error": f"{type(e).__name__}: {e}"}


def identity_collate(x):
    return x
