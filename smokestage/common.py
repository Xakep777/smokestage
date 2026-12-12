"""Small helpers shared by training / evaluation scripts."""
from __future__ import annotations

import csv
import random
from pathlib import Path

import numpy as np

from . import config


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def load_clips(splits: tuple[str, ...] | None = None, dataset: str | None = None) -> list[dict]:
    """Rows of data/clips.csv (as dicts), optionally filtered by split and dataset."""
    with open(config.METADATA_CSV) as f:
        rows = list(csv.DictReader(f))
    if splits is not None:
        rows = [r for r in rows if r["split"] in splits]
    if dataset is not None:
        rows = [r for r in rows if r["dataset"] == dataset]
    for r in rows:
        r["duration"] = float(r["duration"])
        r["label_idx"] = config.CLASSES.index(r["label"]) if r["label"] in config.CLASSES else -1
    return rows


def predictions_path(model: str, seed: int) -> Path:
    return config.RESULTS / "predictions" / f"{model}_seed{seed}.csv"


def save_predictions(model: str, seed: int, rows: list[dict], logits: np.ndarray) -> Path:
    """Write the common prediction file (clip_id, dataset, split, label, logit_<class>...)."""
    path = predictions_path(model, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "dataset", "split", "label"] + [f"logit_{c}" for c in config.CLASSES])
        for r, lg in zip(rows, logits):
            w.writerow([r["clip_id"], r["dataset"], r["split"], r["label"]] + [f"{x:.6f}" for x in lg])
    return path


def history_path(model: str, seed: int) -> Path:
    p = config.RESULTS / model / f"history_seed{seed}.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def checkpoint_path(model: str, seed: int, ext: str = ".pt") -> Path:
    p = config.CHECKPOINTS / model / f"seed{seed}{ext}"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p
