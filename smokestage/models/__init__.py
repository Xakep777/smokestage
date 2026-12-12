"""Common clip-model interface and registry (stage, frames, stgcn, r2plus1d)."""
from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np

from .. import config

MODEL_NAMES = ["stage", "frames", "stgcn", "r2plus1d"]
SEQUENCE_MODELS = ["frames", "stgcn", "r2plus1d"]
CHECKPOINT_EXT = {"stage": ".joblib"}


class ClipModel(Protocol):
    name: str

    def load_inputs(self, clip: dict) -> dict:
        """{"x": model input, "times": np.ndarray[T_in]} for a clips.csv row (or an uploaded clip dict)."""

    def predict_logits(self, inputs: list[dict]) -> np.ndarray:
        """[N, 9] logits in config.CLASSES order."""

    def mask(self, inputs: dict, step_mask: np.ndarray, strategy: str) -> dict:
        """Hide the steps where step_mask is True; strategy in {"freeze", "neutral", "drop"}."""


def get_model(name: str, seed: int = 0, device=None) -> ClipModel:
    """Load a trained model by name (modules are imported lazily so one missing model does not break others)."""
    if name == "stage":
        from ..stage_model import StageClipModel as cls
    elif name == "frames":
        from .temporal import FramesClipModel as cls
    elif name == "stgcn":
        from .stgcn import StgcnClipModel as cls
    elif name == "r2plus1d":
        from .r2plus1d import R2plus1dClipModel as cls
    else:
        raise ValueError(f"unknown model {name!r}; expected one of {MODEL_NAMES}")
    return cls(seed=seed, device=device)


def checkpoint_file(name: str, seed: int) -> Path:
    """outputs/checkpoints/<name>/seed<k>.pt (.joblib for the stage model), whether or not it exists."""
    return config.CHECKPOINTS / name / f"seed{seed}{CHECKPOINT_EXT.get(name, '.pt')}"


def available_seeds(name: str) -> list[int]:
    """Seeds with a checkpoint at outputs/checkpoints/<name>/seed<k>.pt (.joblib for the stage model)."""
    ext = CHECKPOINT_EXT.get(name, ".pt")
    seeds = []
    for p in (config.CHECKPOINTS / name).glob(f"seed*{ext}"):
        tail = p.name[len("seed"):-len(ext)]
        if tail.isdigit():
            seeds.append(int(tail))
    return sorted(seeds)
