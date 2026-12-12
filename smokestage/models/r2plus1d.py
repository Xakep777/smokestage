"""R(2+1)D-18 (torchvision, Kinetics-400 weights) on 16 frames sampled uniformly over the main gesture window.

Cache per clip: data/cache/r3d/<dataset>/<clip_id>.npz with frames [16, 128, 128, 3] uint8 RGB (short side resized
to 128, centre square) and times [16] (seconds of the decoded frames), plus window [2] (start, end of the window).
Network input: crop 112 (random in training, centre otherwise), Kinetics-400 mean / std, [N, 3, 16, 112, 112].
"""
from __future__ import annotations

from pathlib import Path

from .. import config  # first: keeps model caches inside the project

import cv2
import numpy as np
import torch
from torch import nn

from .stgcn import freeze_source

N_FRAMES = 16
SIDE = 128
CROP = 112
WINDOW = 6.4                     # seconds covered by the 16 frames
K400_MEAN = (0.43216, 0.394666, 0.37645)
K400_STD = (0.22803, 0.22145, 0.216989)
MEAN_RGB = np.round(np.array(K400_MEAN) * 255).astype(np.uint8)   # "neutral" frame colour
WEIGHTS = config.MODELS / "torch" / "hub" / "checkpoints" / "r2plus1d_18-91a641e6.pth"
FROZEN = ("stem", "layer1", "layer2")


def r3d_path(clip_id: str, dataset: str) -> Path:
    return config.CACHE / "r3d" / dataset / f"{clip_id}.npz"


# ---------------------------------------------------------------------------------------------------- frames

def video_duration(path: str | Path) -> float:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.release()
    return float(n / fps)


def centre_window(duration: float, length: float = WINDOW) -> tuple[float, float]:
    lo = max(0.0, (duration - length) / 2.0)
    return lo, min(duration, lo + length)


def window_times(t0: float, t1: float, n: int = N_FRAMES) -> np.ndarray:
    """Centres of n equal sub-intervals of [t0, t1]."""
    return (t0 + (np.arange(n) + 0.5) * (t1 - t0) / n).astype(np.float32)


def square_frame(frame: np.ndarray, side: int = SIDE) -> np.ndarray:
    """Resize the short side to `side` and take the centre square."""
    h, w = frame.shape[:2]
    s = side / min(h, w)
    nw, nh = max(side, round(w * s)), max(side, round(h * s))
    frame = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    y0, x0 = (nh - side) // 2, (nw - side) // 2
    return frame[y0:y0 + side, x0:x0 + side]


def read_frames_at(path: str | Path, times: np.ndarray, side: int = SIDE) -> tuple[np.ndarray, np.ndarray]:
    """Decode (OpenCV, sequentially) the frames shown at `times` -> (frames [n, side, side, 3] RGB, frame times).

    Requests past the real end of the video get the last decoded frame."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    idx = np.maximum(np.floor(np.asarray(times, np.float64) * fps + 1e-4).astype(int), 0)
    want = set(idx.tolist())
    got: dict[int, np.ndarray] = {}
    last, last_i, i = None, 0, 0
    while i <= idx.max():
        ok, fr = cap.read()
        if not ok:
            break
        last, last_i = fr, i
        if i in want:
            got[i] = square_frame(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), side)
        i += 1
    cap.release()
    if last is None:
        raise ValueError(f"no frames decoded from {path}")
    tail = square_frame(cv2.cvtColor(last, cv2.COLOR_BGR2RGB), side)
    frames = np.stack([got.get(k, tail) for k in idx])
    used = np.array([k if k in got else last_i for k in idx], np.float64)
    return frames, (used / fps).astype(np.float32)


def build_r3d_frames(video_path: str | Path, stage_result=None, duration: float | None = None,
                     window: tuple[float, float] | None = None) -> dict:
    """16 frames over the main gesture window -> {"frames", "times", "window"} (the r3d cache content).

    Window priority: explicit `window`, else stages.main_window(stage_result, duration, 6.4), else clip centre."""
    if duration is None:
        duration = video_duration(video_path)
    if window is None:
        if stage_result is not None:
            from .. import stages
            window = stages.main_window(stage_result, duration, WINDOW)
        else:
            window = centre_window(duration)
    frames, times = read_frames_at(video_path, window_times(*window))
    return {"frames": frames, "times": times, "window": np.asarray(window, np.float32)}


def save_r3d(data: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **data)
    tmp.replace(path)


# ---------------------------------------------------------------------------------------------------- network

def build_net(num_classes: int = len(config.CLASSES), pretrained: bool = True) -> nn.Module:
    """r2plus1d_18 with a new head; Kinetics-400 weights read from the local torch cache (never downloaded)."""
    from torchvision.models.video import r2plus1d_18
    net = r2plus1d_18(weights=None)
    if pretrained:
        if not WEIGHTS.exists():
            raise FileNotFoundError(f"Kinetics-400 weights not found: {WEIGHTS}")
        net.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    net.fc = nn.Linear(net.fc.in_features, num_classes)
    return net


def freeze_early(net: nn.Module) -> None:
    for name in FROZEN:
        getattr(net, name).requires_grad_(False)


def train_mode(net: nn.Module) -> None:
    """Training mode for the trainable part; frozen blocks keep their BatchNorm statistics."""
    net.train()
    for name in FROZEN:
        getattr(net, name).eval()


def to_input(frames: np.ndarray, device, rng: np.random.Generator | None = None) -> torch.Tensor:
    """uint8 [N, T, H, W, 3] -> normalised float [N, 3, T, CROP, CROP] on `device`.

    With `rng`: random crop and random horizontal flip per clip (training); else centre crop."""
    n, _, h, w, _ = frames.shape
    if rng is None:
        y0, x0 = (h - CROP) // 2, (w - CROP) // 2
        crops = frames[:, :, y0:y0 + CROP, x0:x0 + CROP]
    else:
        crops = np.empty((n, frames.shape[1], CROP, CROP, 3), np.uint8)
        for k in range(n):
            y0, x0 = rng.integers(0, h - CROP + 1), rng.integers(0, w - CROP + 1)
            c = frames[k, :, y0:y0 + CROP, x0:x0 + CROP]
            crops[k] = c[:, :, ::-1] if rng.random() < 0.5 else c
    x = torch.from_numpy(np.ascontiguousarray(crops)).to(device)
    x = x.permute(0, 4, 1, 2, 3).float().div_(255.0)
    mean = torch.tensor(K400_MEAN, device=device).view(1, 3, 1, 1, 1)
    std = torch.tensor(K400_STD, device=device).view(1, 3, 1, 1, 1)
    return (x - mean) / std


def load_checkpoint(path: str | Path, device) -> nn.Module:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    net = build_net(len(ck["classes"]), pretrained=False)
    net.load_state_dict(ck["state_dict"])
    return net.to(device).eval()


# ---------------------------------------------------------------------------------------------------- masking

def mask_frames(inputs: dict, step_mask: np.ndarray, strategy: str) -> dict:
    """Hide frames: freeze (repeat last visible) / neutral (dataset mean colour) / drop (remove, resample the
    remaining frames by nearest index back to the same count)."""
    x, t = inputs["x"], inputs["times"]
    m = np.asarray(step_mask, bool)
    out = dict(inputs)
    if strategy == "neutral" or (strategy in ("freeze", "drop") and m.all()):
        y = x.copy()
        y[m] = MEAN_RGB
        out["x"] = y
    elif strategy == "freeze":
        src = freeze_source(m)
        out["x"] = x[src]
    elif strategy == "drop":
        keep = np.flatnonzero(~m)
        sel = keep[np.round(np.linspace(0, len(keep) - 1, len(m))).astype(int)]
        out.update(x=x[sel], times=t[sel])
    else:
        raise ValueError(f"unknown mask strategy {strategy!r}")
    return out


# ---------------------------------------------------------------------------------------------------- ClipModel

class R2plus1dClipModel:
    """ClipModel interface (DESIGN.md section 7) for the 3D CNN."""

    name = "r2plus1d"

    def __init__(self, seed: int = 0, device=None, checkpoint: str | Path | None = None):
        self.seed = seed
        self.device = torch.device(device) if device is not None else config.device()
        self.checkpoint = Path(checkpoint) if checkpoint else config.CHECKPOINTS / self.name / f"seed{seed}.pt"
        self._net: nn.Module | None = None

    @property
    def net(self) -> nn.Module:
        if self._net is None:
            if not self.checkpoint.exists():
                raise FileNotFoundError(f"R(2+1)D checkpoint not found: {self.checkpoint}")
            self._net = load_checkpoint(self.checkpoint, self.device)
        return self._net

    @net.setter
    def net(self, net: nn.Module) -> None:
        self._net = net.to(self.device).eval()

    def load_inputs(self, clip: dict) -> dict:
        path = clip.get("r3d_npz") or r3d_path(clip["clip_id"], clip["dataset"])
        with np.load(path) as z:
            return {"x": z["frames"], "times": z["times"].astype(np.float32)}

    @torch.no_grad()
    def predict_logits(self, inputs: list[dict], batch_size: int = 16) -> np.ndarray:
        net = self.net.eval()
        out = []
        for i in range(0, len(inputs), batch_size):
            xb = to_input(np.stack([d["x"] for d in inputs[i:i + batch_size]]), self.device)
            out.append(net(xb).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, len(config.CLASSES)), np.float32)

    def mask(self, inputs: dict, step_mask: np.ndarray, strategy: str) -> dict:
        return mask_frames(inputs, step_mask, strategy)
