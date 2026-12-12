"""Temporal Transformer over per-frame ResNet-50 features (module C, model name "frames").

Input per clip: x [T, 4096] = [full-frame features | hand/mouth ROI features] at 5 frames/s, times [T] in seconds.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .. import common, config
from .. import frame_features as F

IN_DIM = 2 * F.FEAT_DIM
N_CLASSES = len(config.CLASSES)


class TimeEncoding(nn.Module):
    """Fixed sinusoidal encoding of time in seconds (periods log-spaced from 0.4 s = 2 frames at 5 fps to 60 s)."""

    def __init__(self, d_model: int, min_period: float = 0.4, max_period: float = 60.0):
        super().__init__()
        periods = torch.logspace(math.log10(min_period), math.log10(max_period), d_model // 2)
        self.register_buffer("freq", 2 * math.pi / periods)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        a = t.unsqueeze(-1) * self.freq
        return torch.cat([a.sin(), a.cos()], dim=-1)


class FrameTransformer(nn.Module):
    """Linear(4096 -> d) + time encoding -> TransformerEncoder (key-padding mask) -> masked mean -> Linear(d -> 9)."""

    def __init__(self, in_dim: int = IN_DIM, d_model: int = 256, n_heads: int = 4, n_layers: int = 2,
                 ff_dim: int = 512, dropout: float = 0.1, in_dropout: float = 0.1, n_classes: int = N_CLASSES):
        super().__init__()
        self.hparams = dict(in_dim=in_dim, d_model=d_model, n_heads=n_heads, n_layers=n_layers, ff_dim=ff_dim,
                            dropout=dropout, in_dropout=in_dropout, n_classes=n_classes)
        self.in_drop = nn.Dropout(in_dropout)
        self.proj = nn.Linear(in_dim, d_model)
        self.time = TimeEncoding(d_model)
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=ff_dim, dropout=dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x: torch.Tensor, times: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        """x [B, T, in_dim], times [B, T] s, pad [B, T] bool (True = padding) -> logits [B, n_classes]."""
        t0 = times.masked_fill(pad, float("inf")).min(dim=1, keepdim=True).values
        t = (times - t0).masked_fill(pad, 0.0)
        h = self.drop(self.proj(self.in_drop(x)) + self.time(t))
        h = self.norm(self.encoder(h, src_key_padding_mask=pad))
        keep = (~pad).unsqueeze(-1).to(h.dtype)
        return self.head((h * keep).sum(1) / keep.sum(1).clamp(min=1.0))


def load_clip_features(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """(x float16 [T, 4096], times float32 [T]) from a frames .npz."""
    with np.load(path, allow_pickle=False) as z:
        return np.concatenate([z["glob"], z["roi"]], axis=1), z["times"].astype(np.float32)


def neutral_vector(feats: dict | None = None) -> np.ndarray:
    """[4096] grey-image features: from ``feats`` ({"glob", "roi"}), else from data/cache/frames/neutral.npz."""
    n = F.load_features(F.NEUTRAL_PATH) if feats is None else feats
    return np.concatenate([n["glob"], n["roi"]]).astype(np.float32)


def pad_batch(items: list[dict], device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """List of {"x": [T, D], "times": [T]} (T >= 1) -> padded x [B, Tmax, D], times [B, Tmax], pad mask [B, Tmax]."""
    B, Tm, D = len(items), max(len(it["times"]) for it in items), items[0]["x"].shape[1]
    x = np.zeros((B, Tm, D), np.float32)
    t = np.zeros((B, Tm), np.float32)
    pad = np.ones((B, Tm), bool)
    for i, it in enumerate(items):
        n = len(it["times"])
        x[i, :n], t[i, :n], pad[i, :n] = it["x"], it["times"], False
    return (torch.from_numpy(x).to(device), torch.from_numpy(t).to(device), torch.from_numpy(pad).to(device))


def augment(x: np.ndarray, times: np.ndarray, rng: np.random.Generator, min_crop: float = 0.6,
            drop: float = 0.1) -> dict:
    """Random temporal crop (>= min_crop of the steps) and random step drop (keeps at least one step)."""
    T = len(times)
    n = int(rng.integers(max(1, math.ceil(min_crop * T)), T + 1))
    s = int(rng.integers(0, T - n + 1))
    keep = np.zeros(T, bool)
    keep[s:s + n] = True
    dropped = keep & (rng.random(T) < drop)
    if (keep & ~dropped).any():
        keep &= ~dropped
    return {"x": x[keep], "times": times[keep]}


def mask_steps(inputs: dict, step_mask: np.ndarray, strategy: str, neutral: np.ndarray | None) -> dict:
    """Hide steps where step_mask is True: freeze (repeat last unmasked step, or first after), neutral (grey-image
    features), drop (remove steps). Freeze with every step masked falls back to neutral."""
    x, times = inputs["x"], inputs["times"]
    m = np.asarray(step_mask, bool)
    if m.shape != times.shape:
        raise ValueError(f"step_mask shape {m.shape} != times shape {times.shape}")
    if strategy == "drop":
        return dict(inputs, x=x[~m], times=times[~m])
    if strategy not in ("freeze", "neutral"):
        raise ValueError(f"unknown strategy {strategy!r}")
    x = x.copy()
    if strategy == "neutral" or m.all():
        x[m] = neutral
    else:
        keep = np.flatnonzero(~m)
        j = np.searchsorted(keep, np.arange(len(m)), side="right") - 1
        src = np.where(j >= 0, keep[np.clip(j, 0, None)], keep[0])
        x[m] = x[src[m]]
    return dict(inputs, x=x, times=times.copy())


def predict(net: FrameTransformer, inputs: list[dict], device, neutral: np.ndarray | None = None,
            batch_size: int = 64) -> np.ndarray:
    """Logits [N, 9]; an empty sequence (e.g. everything dropped) is replaced by one neutral step."""
    net.eval()
    out = []
    with torch.inference_mode():
        for i in range(0, len(inputs), batch_size):
            chunk = []
            for it in inputs[i:i + batch_size]:
                if len(it["times"]) == 0:
                    nv = neutral_vector() if neutral is None else neutral
                    it = {"x": nv[None], "times": np.zeros(1, np.float32)}
                chunk.append(it)
            out.append(net(*pad_batch(chunk, device)).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, N_CLASSES), np.float32)


class FramesClipModel:
    """ClipModel interface (DESIGN.md section 7) for the trained FrameTransformer."""

    name = "frames"

    def __init__(self, seed: int = 0, device=None, checkpoint: str | Path | None = None, batch_size: int = 64):
        path = Path(checkpoint) if checkpoint is not None else common.checkpoint_path(self.name, seed)
        if not path.exists():
            raise FileNotFoundError(f"no checkpoint {path}; run scripts/train_temporal.py --seed {seed}")
        ck = torch.load(path, map_location="cpu", weights_only=True)
        self.device = torch.device(device) if device is not None else config.device()
        self.net = FrameTransformer(**ck["hparams"])
        self.net.load_state_dict(ck["state_dict"])
        self.net.to(self.device).eval()
        self.seed = seed
        self.batch_size = batch_size
        self._neutral = ck["neutral"].numpy().astype(np.float32) if "neutral" in ck else None

    @property
    def neutral(self) -> np.ndarray:
        """Grey-image features stored in the checkpoint (older checkpoints: the frames cache), read on first use."""
        if self._neutral is None:
            self._neutral = neutral_vector()
        return self._neutral

    def load_inputs(self, clip: dict) -> dict:
        """clip: row of clips.csv ({"clip_id", "dataset"}) or {"frames_npz": path} for an uploaded video."""
        path = clip.get("frames_npz") or F.frames_path(clip["clip_id"], clip["dataset"])
        x, times = load_clip_features(path)
        return {"x": x.astype(np.float32), "times": times}

    def predict_logits(self, inputs: list[dict]) -> np.ndarray:
        neutral = self.neutral if any(len(it["times"]) == 0 for it in inputs) else None
        return predict(self.net, inputs, self.device, neutral, self.batch_size)

    def mask(self, inputs: dict, step_mask: np.ndarray, strategy: str) -> dict:
        need = strategy == "neutral" or (strategy == "freeze" and np.asarray(step_mask, bool).all())
        return mask_steps(inputs, step_mask, strategy, self.neutral if need else None)
