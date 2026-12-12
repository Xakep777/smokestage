"""ST-GCN skeleton network (Yan et al., AAAI 2018) on MediaPipe pose joints, re-implemented in pure PyTorch.

Joints: MediaPipe pose 0-22 (face, shoulders, elbows, wrists, hand points) + virtual joint 23 = mouth centre.
Input per clip: float32 [C=3, T=100, V=24] with channels (x, y, visibility); x, y are pixels relative to the mouth
centre divided by the head width; missing joints are 0 with visibility 0. 10 pose steps per second.
"""
from __future__ import annotations

from pathlib import Path

from .. import config  # first: keeps model caches inside the project
from .. import geometry as G
from .. import pose as P

import numpy as np
import torch
from torch import nn

T_STEPS = 100
STEP = 0.1                      # seconds between pose steps (10 fps)
N_BODY = 23                     # MediaPipe pose joints 0..22
MOUTH = 23                      # virtual joint index
V = N_BODY + 1
COORD_CLIP = 10.0               # |x|, |y| clipped to this many head widths

# MediaPipe pose topology restricted to joints 0..22, plus the mouth joint. MediaPipe has no neck edge, so the
# mouth is also linked to both shoulders; otherwise the body would be disconnected from the head.
EDGES = [(0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
         (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
         (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
         (MOUTH, 9), (MOUTH, 10), (MOUTH, 0), (MOUTH, 11), (MOUTH, 12)]
# left/right pairs swapped by the horizontal mirror
MIRROR_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22)]
MIRROR_PERM = np.arange(V)
for _a, _b in MIRROR_PAIRS:
    MIRROR_PERM[_a], MIRROR_PERM[_b] = _b, _a


# ---------------------------------------------------------------------------------------------------- inputs

def _interp_nan(y: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Fill NaNs of a 1-D series by linear interpolation in time (edges held); all-NaN stays NaN."""
    ok = np.isfinite(y)
    if ok.all() or not ok.any():
        return y
    return np.interp(t, t[ok], y[ok]).astype(y.dtype)


def pose_to_joints(seq: P.PoseSeq) -> np.ndarray:
    """[T, 24, 3] (x, y, visibility) normalised as described in the module docstring; 0 where missing."""
    T = seq.T
    out = np.zeros((T, V, 3), np.float32)
    if T == 0:
        return out
    wh = np.array([seq.width, seq.height], np.float32)
    body = seq.pose[:, :N_BODY, :2] * wh                                   # [T,23,2] px
    vis = np.nan_to_num(seq.pose[:, :N_BODY, 3], nan=0.0)
    person = np.isfinite(seq.pose[:, 0, 0])

    mouth = G.mouth_center(seq)                                             # face mesh or visible corners
    mouth_seen = np.isfinite(mouth).all(axis=1)
    rough = (body[:, P.MOUTH_L] + body[:, P.MOUTH_R]) / 2.0                 # unfiltered pose corners
    mouth = np.where(mouth_seen[:, None], mouth, rough)
    mouth = np.stack([_interp_nan(mouth[:, k], seq.times) for k in (0, 1)], axis=1)

    head_w = G.head_width(seq)
    if not np.isfinite(head_w):
        shoulders = np.linalg.norm(body[:, P.L_SHOULDER] - body[:, P.R_SHOULDER], axis=1)
        shoulders = shoulders[np.isfinite(shoulders) & (shoulders > 1.0)]
        head_w = 0.5 * float(np.median(shoulders)) if len(shoulders) else float("nan")
    if not np.isfinite(head_w) or not np.isfinite(mouth).any():
        return out

    xy = np.clip((body - mouth[:, None, :]) / head_w, -COORD_CLIP, COORD_CLIP)
    ok = person[:, None] & np.isfinite(xy).all(axis=2)
    out[:, :N_BODY, :2] = np.where(ok[..., None], xy, 0.0)
    out[:, :N_BODY, 2] = np.where(ok, vis, 0.0)
    mouth_vis = np.where(mouth_seen, 1.0, vis[:, [P.MOUTH_L, P.MOUTH_R]].mean(axis=1))
    out[:, MOUTH, 2] = np.where(person | mouth_seen, mouth_vis, 0.0)        # mouth x, y = 0 (the origin)
    return out


def fit_length(joints: np.ndarray, times: np.ndarray, length: int = T_STEPS):
    """Centre-crop or zero-pad [T,V,C] to `length` steps -> (x [C,length,V], times [length], n_valid).

    Padded steps get times continuing after the clip end (STEP apart)."""
    T = len(joints)
    if T > length:
        s = (T - length) // 2
        joints, times = joints[s:s + length], times[s:s + length]
        T = length
    x = np.zeros((length, V, 3), np.float32)
    x[:T] = joints
    t = np.empty(length, np.float32)
    t[:T] = times
    last = float(times[T - 1]) if T else -STEP
    t[T:] = last + STEP * np.arange(1, length - T + 1)
    return np.ascontiguousarray(x.transpose(2, 0, 1)), t, T


def inputs_from_pose(seq: P.PoseSeq) -> dict:
    x, t, n = fit_length(pose_to_joints(seq), seq.times.astype(np.float32))
    return {"x": x, "times": t, "n_valid": n}


# ---------------------------------------------------------------------------------------------------- masking

def freeze_source(step_mask: np.ndarray) -> np.ndarray | None:
    """For each step, the index to copy from: itself if unmasked, else the last unmasked step before it
    (or the first one after it at the start). None if every step is masked."""
    step_mask = np.asarray(step_mask, bool)
    keep = np.flatnonzero(~step_mask)
    if len(keep) == 0:
        return None
    idx = np.arange(len(step_mask))
    prev = np.maximum.accumulate(np.where(~step_mask, idx, -1))
    return np.where(prev >= 0, prev, keep[0])


def mask_steps(inputs: dict, step_mask: np.ndarray, strategy: str) -> dict:
    """Hide time steps of skeleton inputs: freeze / neutral (zeros, visibility 0) / drop (shift left, pad)."""
    x, t = inputs["x"], inputs["times"]
    n = int(inputs.get("n_valid", x.shape[1]))
    m = np.zeros(x.shape[1], bool)
    m[:n] = np.asarray(step_mask, bool)[:n]          # padded steps stay padding
    out = dict(inputs)
    if strategy == "freeze":
        src = freeze_source(m[:n])
        y = x.copy()
        if src is None:
            y[:, :n] = 0.0
        else:
            y[:, :n] = x[:, src]
        out["x"] = y
    elif strategy == "neutral":
        y = x.copy()
        y[:, m] = 0.0
        out["x"] = y
    elif strategy == "drop":
        keep = np.flatnonzero(~m[:n])
        y = np.zeros_like(x)
        y[:, :len(keep)] = x[:, keep]
        tt = np.empty_like(t)
        tt[:len(keep)] = t[keep]
        last = float(tt[len(keep) - 1]) if len(keep) else -STEP
        tt[len(keep):] = last + STEP * np.arange(1, len(t) - len(keep) + 1)
        out.update(x=y, times=tt, n_valid=len(keep))
    else:
        raise ValueError(f"unknown mask strategy {strategy!r}")
    return out


# ---------------------------------------------------------------------------------------------------- augment

def augment(x: np.ndarray, n_valid: int, rng: np.random.Generator) -> np.ndarray:
    """Training augmentation: temporal crop (p=0.5, 60-100 %), mirror with joint swap (p=0.5),
    rotation +-10 deg, scale 0.9-1.1, shift +-0.2 head widths (present joints only)."""
    x = x.copy()
    if n_valid > 2 and rng.random() < 0.5:
        L = int(rng.integers(int(np.ceil(0.6 * n_valid)), n_valid + 1))
        s = int(rng.integers(0, n_valid - L + 1))
        y = np.zeros_like(x)
        y[:, :L] = x[:, s:s + L]
        x = y
    present = (x != 0).any(axis=0)                                           # [T,V]
    if rng.random() < 0.5:
        x = x[:, :, MIRROR_PERM]
        x[0] = -x[0]
        present = present[:, MIRROR_PERM]
    a = np.deg2rad(rng.uniform(-10, 10))
    s = rng.uniform(0.9, 1.1)
    rot = s * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32)
    xy = np.einsum("ij,jtv->itv", rot, x[:2]) + rng.uniform(-0.2, 0.2, size=(2, 1, 1)).astype(np.float32)
    x[:2] = np.where(present[None], xy, 0.0)
    return x.astype(np.float32)


# ---------------------------------------------------------------------------------------------------- graph

def spatial_partition(edges=EDGES, num_nodes: int = V, center: int = MOUTH) -> np.ndarray:
    """Adjacency [3, V, V] of the "spatial" partition strategy with max hop 1, exactly as in the original
    ST-GCN: [self, neighbours at the same or a larger hop distance from the centre, nearer neighbours],
    normalised A D^-1 (column sums)."""
    adj = np.eye(num_nodes)
    for i, j in edges:
        adj[i, j] = adj[j, i] = 1
    hop = np.full((num_nodes, num_nodes), np.inf)
    reach = np.eye(num_nodes, dtype=bool)
    for d in range(num_nodes):
        hop[reach & np.isinf(hop)] = d
        reach = (reach.astype(float) @ adj) > 0
    norm = adj / adj.sum(axis=0, keepdims=True)
    self_, close, far = (np.zeros_like(adj) for _ in range(3))
    for i in range(num_nodes):
        for j in range(num_nodes):
            if hop[j, i] == 0:
                self_[j, i] = norm[j, i]
            elif hop[j, i] == 1:
                (close if hop[j, center] >= hop[i, center] else far)[j, i] = norm[j, i]
    return np.stack([self_, close, far]).astype(np.float32)


# ---------------------------------------------------------------------------------------------------- network

class GraphConv(nn.Module):
    def __init__(self, c_in: int, c_out: int, k: int):
        super().__init__()
        self.k = k
        self.conv = nn.Conv2d(c_in, c_out * k, 1)

    def forward(self, x: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        n, _, t, v = x.shape
        x = self.conv(x).view(n, self.k, -1, t, v)
        return torch.einsum("nkctv,kvw->nctw", x, A)


class StgcnBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, k: int, stride: int = 1, dropout: float = 0.0,
                 residual: bool = True, t_kernel: int = 9):
        super().__init__()
        self.gcn = GraphConv(c_in, c_out, k)
        self.tcn = nn.Sequential(
            nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, (t_kernel, 1), (stride, 1), ((t_kernel - 1) // 2, 0)),
            nn.BatchNorm2d(c_out), nn.Dropout(dropout, inplace=True))
        if not residual:
            self.res = None
        elif c_in == c_out and stride == 1:
            self.res = nn.Identity()
        else:
            self.res = nn.Sequential(nn.Conv2d(c_in, c_out, 1, (stride, 1)), nn.BatchNorm2d(c_out))
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        y = self.tcn(self.gcn(x, A))
        if self.res is not None:
            y = y + self.res(x)
        return self.relu(y)


# (c_out, stride) per block; the first block has no residual, as in the original. Six blocks instead of the
# original ten keep 40 epochs on ~4.5k clips well within an hour on the MPS GPU (1.65 GMAC per clip).
DEFAULT_BLOCKS = ((64, 1), (64, 1), (128, 2), (128, 1), (256, 2), (256, 1))


class STGCN(nn.Module):
    """Input [N, C, T, V] -> logits [N, num_classes]. Learnable edge-importance masks per block."""

    def __init__(self, in_channels: int = 3, num_classes: int = len(config.CLASSES),
                 blocks=DEFAULT_BLOCKS, dropout: float = 0.25):
        super().__init__()
        self.kwargs = {"in_channels": in_channels, "num_classes": num_classes,
                       "blocks": [list(b) for b in blocks], "dropout": dropout}
        A = torch.from_numpy(spatial_partition())
        self.register_buffer("A", A)
        self.data_bn = nn.BatchNorm1d(in_channels * A.shape[1])
        layers, c = [], in_channels
        for i, (c_out, stride) in enumerate(blocks):
            layers.append(StgcnBlock(c, c_out, A.shape[0], stride, dropout if i else 0.0, residual=i > 0))
            c = c_out
        self.blocks = nn.ModuleList(layers)
        self.edge_importance = nn.ParameterList([nn.Parameter(torch.ones_like(A)) for _ in layers])
        self.fc = nn.Linear(c, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, c, t, v = x.shape
        x = self.data_bn(x.permute(0, 3, 1, 2).reshape(n, v * c, t))
        x = x.view(n, v, c, t).permute(0, 2, 3, 1).contiguous()
        for block, imp in zip(self.blocks, self.edge_importance):
            x = block(x, self.A * imp)
        return self.fc(x.mean(dim=(2, 3)))


def load_checkpoint(path: str | Path, device) -> STGCN:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    net = STGCN(**ck["kwargs"])
    net.load_state_dict(ck["state_dict"])
    return net.to(device).eval()


# ---------------------------------------------------------------------------------------------------- ClipModel

class StgcnClipModel:
    """ClipModel interface (DESIGN.md section 7) for the skeleton network."""

    name = "stgcn"

    def __init__(self, seed: int = 0, device=None, checkpoint: str | Path | None = None):
        self.seed = seed
        self.device = torch.device(device) if device is not None else config.device()
        self.checkpoint = Path(checkpoint) if checkpoint else config.CHECKPOINTS / self.name / f"seed{seed}.pt"
        self._net: STGCN | None = None

    @property
    def net(self) -> STGCN:
        if self._net is None:
            if not self.checkpoint.exists():
                raise FileNotFoundError(f"ST-GCN checkpoint not found: {self.checkpoint}")
            self._net = load_checkpoint(self.checkpoint, self.device)
        return self._net

    @net.setter
    def net(self, net: STGCN) -> None:
        self._net = net.to(self.device).eval()

    def load_inputs(self, clip: dict) -> dict:
        path = clip.get("pose_npz") or P.pose_path(clip["clip_id"], clip["dataset"])
        return inputs_from_pose(P.load_pose(path))

    @torch.no_grad()
    def predict_logits(self, inputs: list[dict], batch_size: int = 64) -> np.ndarray:
        net = self.net.eval()
        out = []
        for i in range(0, len(inputs), batch_size):
            xb = torch.from_numpy(np.stack([d["x"] for d in inputs[i:i + batch_size]])).to(self.device)
            out.append(net(xb).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, len(config.CLASSES)), np.float32)

    def mask(self, inputs: dict, step_mask: np.ndarray, strategy: str) -> dict:
        return mask_steps(inputs, step_mask, strategy)
