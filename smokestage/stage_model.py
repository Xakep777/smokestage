"""Tabular stage model ("stage"): gradient boosting over the per-clip stage features of smokestage.features."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import common, config
from .features import FEATURE_GROUPS, FEATURES, FEATURES_CSV, features_for_clip

N_CLASSES = len(config.CLASSES)
LOG_EPS = 1e-9


def feature_frame(rows, columns: list[str] = FEATURES) -> pd.DataFrame:
    """Float DataFrame with exactly `columns` in order (missing -> NaN) from a DataFrame or list of dicts."""
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(list(rows))
    return df.reindex(columns=columns).astype(np.float64)


def load_table(features_csv: str | Path = FEATURES_CSV, splits: tuple[str, ...] | None = None) -> pd.DataFrame:
    """features.csv joined with clips.csv (clip_id, dataset, split, label, label_idx + features + quality)."""
    feats = pd.read_csv(features_csv, dtype={"clip_id": str})
    clips = pd.DataFrame(common.load_clips(splits))[["clip_id", "dataset", "split", "label", "label_idx"]]
    return clips.merge(feats, on="clip_id", how="inner")


class StageFeatureModel:
    """HistGradientBoostingClassifier on FEATURES; predict_logits gives log-probabilities in config.CLASSES order."""

    def __init__(self, clf, features: list[str] = FEATURES):
        self.clf = clf
        self.features = list(features)

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "StageFeatureModel":
        """Fit on the features observed at least once in X (an all-NaN column, e.g. object scores before the
        detector has run, carries no information and cannot be binned); the used list is kept with the model."""
        X = feature_frame(X, self.features)
        self.features = [c for c in self.features if X[c].notna().any()]
        self.clf.fit(X[self.features], np.asarray(y))
        return self

    def predict_logits(self, X: pd.DataFrame) -> np.ndarray:
        p = self.clf.predict_proba(feature_frame(X, self.features))
        out = np.full((len(p), N_CLASSES), np.log(LOG_EPS))
        out[:, np.asarray(self.clf.classes_, int)] = np.log(np.clip(p, LOG_EPS, None))
        return out

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"clf": self.clf, "features": self.features, "classes": config.CLASSES}, path)

    @classmethod
    def load(cls, path: str | Path) -> "StageFeatureModel":
        d = joblib.load(path)
        if d["classes"] != config.CLASSES:
            raise ValueError(f"{path}: class order differs from config.CLASSES")
        return cls(d["clf"], d["features"])


def hide_columns(X: pd.DataFrame, cols: list[str], how: str = "absent",
                 rng: np.random.Generator | None = None) -> pd.DataFrame:
    """Copy of X with `cols` hidden: "absent" = NaN (looks like a missing stage), "permute" = the columns are
    shuffled jointly across rows (needs rng)."""
    out = X.copy()
    if how == "absent":
        out[cols] = np.nan
    elif how == "permute":
        out[cols] = X[cols].to_numpy()[rng.permutation(len(X))]
    else:
        raise ValueError(f"unknown hiding mode {how!r}")
    return out


def group_columns(groups, columns: list[str] = FEATURES) -> list[str]:
    groups = set(groups)
    return [c for c in columns if FEATURE_GROUPS.get(c) in groups]


def hide_groups(X: pd.DataFrame, groups, how: str = "absent", rng: np.random.Generator | None = None) -> pd.DataFrame:
    """Hide every feature of the given groups (stage names or "rhythm"), see hide_columns."""
    return hide_columns(X, group_columns(groups, list(X.columns)), how, rng)


class StageClipModel:
    """ClipModel wrapper of StageFeatureModel (model name "stage"; not time-based)."""

    name = "stage"

    def __init__(self, seed: int = 0, device=None, checkpoint: str | Path | None = None,
                 features_csv: str | Path = FEATURES_CSV):
        self.seed = seed
        self.checkpoint = Path(checkpoint) if checkpoint else config.CHECKPOINTS / self.name / f"seed{seed}.joblib"
        self.model = StageFeatureModel.load(self.checkpoint)
        self.features_csv = Path(features_csv)
        self._table: pd.DataFrame | None = None

    def _lookup(self, clip_id: str) -> dict | None:
        if self._table is None:
            self._table = (pd.read_csv(self.features_csv, dtype={"clip_id": str}).set_index("clip_id")
                           if self.features_csv.exists() else pd.DataFrame())
        if clip_id in self._table.index:
            return self._table.loc[clip_id].to_dict()
        return None

    def load_inputs(self, clip: dict) -> dict:
        """{"x": one-row DataFrame of FEATURES, "times": empty}; uses clip["features"] when given (uploads),
        else data/cache/features.csv, else computes the features from the pose (and object) caches."""
        row = clip.get("features")
        if row is None:
            row = self._lookup(clip["clip_id"])
        if row is None:
            row = features_for_clip(clip["clip_id"], clip["dataset"])
        return {"x": feature_frame([row], self.model.features), "times": np.zeros(0, np.float32)}

    def predict_logits(self, inputs: list[dict]) -> np.ndarray:
        if not inputs:
            return np.zeros((0, N_CLASSES))
        return self.model.predict_logits(pd.concat([d["x"] for d in inputs], ignore_index=True))

    def mask(self, inputs: dict, step_mask: np.ndarray, strategy: str) -> dict:
        """The stage model has no time steps; stages are hidden per feature group (mask_stages / hide_groups)."""
        if np.any(step_mask):
            raise ValueError("stage model is not time-based: use mask_stages()")
        return inputs

    def mask_stages(self, inputs: dict, stages) -> dict:
        """Hide whole stages: their feature groups become NaN, as if the stage were absent."""
        return {"x": hide_groups(inputs["x"], stages, "absent"), "times": inputs["times"]}
