"""Late fusion of the per-model outputs and the reliability level of the final verdict.

Fitted by scripts/train_fusion.py on the VAL split only; files in outputs/results/fusion/:
fusion.joblib (logistic regression over concatenated per-model log-softmax, seed-averaged, and the seeds of every
model it was fitted on) and reliability.json (thresholds on fused max-probability, model agreement and pose quality).
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import config

FUSION_DIR = config.RESULTS / "fusion"
PRED_DIR = config.RESULTS / "predictions"
LOGIT_COLS = [f"logit_{c}" for c in config.CLASSES]
LEVELS = ["висока", "середня", "знижена"]
QUALITY_KEY = "valid_frac"
N_CLASSES = len(config.CLASSES)


def log_softmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    m = x.max(axis=-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=-1, keepdims=True))


def softmax(x: np.ndarray) -> np.ndarray:
    return np.exp(log_softmax(x))


def _pct(x: float) -> str:
    return f"{round(100 * x)} %"


def reliability_level(p_max: float, agreement: float, quality: float | None, th: dict) -> str:
    """Level from thresholds th = {"t_high", "a_high", "t_low", "q_min"}; quality None/NaN skips the pose gate."""
    q_bad = quality is not None and np.isfinite(quality) and quality < th["q_min"]
    if q_bad or p_max < th["t_low"]:
        return "знижена"
    if p_max >= th["t_high"] and agreement >= th["a_high"] - 1e-9:
        return "висока"
    return "середня"


def _of_models(n: int) -> str:
    """«з N моделей» with the genitive after «з» (1, 21, 31 … -> «моделі»)."""
    return f"з {n} {'моделі' if n % 10 == 1 and n % 100 != 11 else 'моделей'}"


def agreement_text(n_agree: int, n_models: int) -> str:
    """How many of the models rank the verdict's class first, in grammatical Ukrainian."""
    if n_models <= 1:
        return "працювала одна модель"
    if n_agree == 0:
        return f"жодна {_of_models(n_models)} не вважає цей клас найімовірнішим"
    if n_agree == 1:
        return f"висновок підтримує одна {_of_models(n_models)}"
    return f"висновок підтримують {n_agree} {_of_models(n_models)}"


def reliability_reason(level: str, p_max: float, n_agree: int, n_models: int, quality: float | None,
                       th: dict) -> str:
    """Plain-Ukrainian explanation of the reliability level."""
    seen = quality is not None and np.isfinite(quality)
    agree = agreement_text(n_agree, n_models)
    if level == "знижена":
        if seen and quality < th["q_min"]:
            return (f"Руку й обличчя видно лише в {_pct(quality)} кадрів, тому стадії жесту виділено неповно; "
                    f"ймовірність висновку {_pct(p_max)}.")
        return f"Жоден клас не має чіткої переваги: найвища ймовірність лише {_pct(p_max)}; {agree}."
    tail = f"; руку й обличчя видно в {_pct(quality)} кадрів" if seen else ""
    if level == "висока":
        return f"Ймовірність висновку {_pct(p_max)}, {agree}{tail}."
    return f"Ймовірність висновку {_pct(p_max)}, {agree}{tail}; для високої надійності бракує запасу."


class Fusion:
    """Fitted fusion: logistic regression over the models' seed-averaged log-softmax + reliability thresholds.

    seeds_by_model: {model: seeds} whose predictions were averaged at fit time (inference should use the same)."""

    def __init__(self, models: list[str], lr, thresholds: dict, seeds_by_model: dict | None = None):
        self.models = list(models)
        self.lr = lr
        self.thresholds = dict(thresholds)
        self.seeds_by_model = {m: [int(s) for s in v] for m, v in (seeds_by_model or {}).items()}

    def features(self, logits_by_model: dict) -> np.ndarray:
        """[N, 9 * M] concatenated seed-averaged log-softmax in self.models order (inputs [N, 9] or [S, N, 9])."""
        return np.concatenate([seed_average(logits_by_model[m]) for m in self.models], axis=-1)

    def fuse(self, logits_by_model: dict) -> tuple[np.ndarray, str]:
        """Fused probabilities [N, 9] and the method: "lr" if all fitted models are present, else "mean"
        (mean of the available models' softmax)."""
        if self.lr is not None and all(m in logits_by_model for m in self.models):
            p = self.lr.predict_proba(self.features(logits_by_model))
            out = np.zeros((len(p), N_CLASSES))
            out[:, np.asarray(self.lr.classes_, int)] = p
            return out, "lr"
        return mean_softmax(logits_by_model), "mean"

    def apply(self, logits_by_model: dict, quality: dict | None = None) -> dict:
        """Verdict for ONE clip: logits_by_model[name] is [9] or [S, 9] (seeds); quality has "valid_frac"."""
        lg = {m: np.asarray(v, dtype=np.float64)[None] if np.asarray(v).ndim == 1 else
              np.asarray(v, dtype=np.float64)[:, None] for m, v in logits_by_model.items()}
        probs, method = self.fuse(lg)
        probs = probs[0]
        k = int(probs.argmax())
        model_probs = {m: softmax(seed_average(v))[0] for m, v in lg.items()}
        n_agree = sum(int(p.argmax()) == k for p in model_probs.values())
        q = None if quality is None else quality.get(QUALITY_KEY)
        agreement = n_agree / max(len(model_probs), 1)
        level = reliability_level(float(probs[k]), agreement, q, self.thresholds)
        reason = reliability_reason(level, float(probs[k]), n_agree, len(model_probs), q, self.thresholds)
        if method != "lr" and level == "висока":
            level = "середня"
            reason = reason[:-1] + ("; поєднання моделей ще не навчене, тому рівень обмежено середнім."
                                    if self.lr is None else
                                    "; частина моделей недоступна, тому рівень обмежено середнім.")
        return {"class": config.CLASSES[k], "class_ua": config.CLASS_UA[config.CLASSES[k]],
                "is_smoking": config.CLASSES[k] == "smoking", "method": method,
                "probs": {c: float(p) for c, p in zip(config.CLASSES, probs)},
                "reliability": level, "reliability_reason": reason,
                "agreement": agreement,
                "models": {m: {c: float(x) for c, x in zip(config.CLASSES, p)} for m, p in model_probs.items()}}

    def save(self, out_dir: str | Path = FUSION_DIR) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump({"models": self.models, "lr": self.lr, "classes": config.CLASSES, "seeds": self.seeds_by_model},
                    out_dir / "fusion.joblib")

    @classmethod
    def load(cls, out_dir: str | Path = FUSION_DIR) -> "Fusion":
        out_dir = Path(out_dir)
        d = joblib.load(out_dir / "fusion.joblib")
        if d["classes"] != config.CLASSES:
            raise ValueError("fusion was fitted with a different class order")
        with open(out_dir / "reliability.json") as fh:
            th = json.load(fh)["thresholds"]
        return cls(d["models"], d["lr"], th, d.get("seeds"))


def seed_average(x: np.ndarray) -> np.ndarray:
    """Renormalised mean log-softmax over seeds: [S, N, 9] -> [N, 9]; [N, 9] -> log-softmax (idempotent)."""
    x = np.asarray(x, dtype=np.float64)
    return log_softmax(log_softmax(x).mean(axis=0) if x.ndim == 3 else x)


def mean_softmax(logits_by_model: dict) -> np.ndarray:
    """Baseline fusion: mean over models of softmax(seed-averaged log-softmax)."""
    return np.mean([softmax(seed_average(v)) for v in logits_by_model.values()], axis=0)


def low_confidence_cut(p_max: np.ndarray, correct: np.ndarray, target_low: float) -> float:
    """Smallest max-probability whose isotonic (monotone) accuracy estimate exceeds target_low; below it the
    expected accuracy is <= target_low. 0 when the estimate is above target everywhere."""
    from sklearn.isotonic import IsotonicRegression
    xs = np.unique(p_max)
    fit = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(p_max, correct.astype(float)).predict(xs)
    above = xs[fit > target_low]
    if len(above) == len(xs):
        return 0.0
    return float(above[0]) if len(above) else float(xs[-1]) + 1e-9


def quality_cut(quality: np.ndarray, correct: np.ndarray, min_n: int, gap: float = 0.10,
                alpha: float = 0.01) -> float:
    """Largest pose-quality grid value q such that clips with quality < q (>= min_n of them) are less accurate
    than the rest by >= gap and the difference is significant (one-sided Fisher exact test, p < alpha); else 0."""
    from scipy.stats import fisher_exact
    ok = np.isfinite(quality)
    best = 0.0
    for g in np.round(np.arange(0.05, 0.81, 0.05), 2):
        lo, hi = ok & (quality < g), ok & (quality >= g)
        if lo.sum() < min_n or hi.sum() < min_n:
            continue
        a, b = correct[lo], correct[hi]
        table = [[int(a.sum()), int((~a).sum())], [int(b.sum()), int((~b).sum())]]
        if b.mean() - a.mean() >= gap and fisher_exact(table, alternative="less")[1] < alpha:
            best = float(g)
    return best


def choose_thresholds(p_max: np.ndarray, agreement: np.ndarray, quality: np.ndarray, correct: np.ndarray,
                      target_high: float = 0.95, target_low: float = 0.70, min_n: int | None = None) -> dict:
    """Reliability thresholds from (out-of-fold) VAL predictions only.

    t_low: low_confidence_cut; q_min: quality_cut; (t_high, a_high): the widest "висока" group among the remaining
    clips with accuracy >= target_high (>= min_n clips), else the most accurate such group (target_met = False).
    """
    p_max, agreement = np.asarray(p_max, float), np.asarray(agreement, float)
    correct, quality = np.asarray(correct, bool), np.asarray(quality, float)
    min_n = min_n or max(10, int(0.02 * len(p_max)))
    t_low = low_confidence_cut(p_max, correct, target_low)
    q_min = quality_cut(quality, correct, min_n)
    ok = ~((np.isfinite(quality) & (quality < q_min)) | (p_max < t_low))
    cands = []
    for a in sorted(set(np.round(agreement, 6))):
        for t in np.round(np.arange(0.30, 1.0, 0.01), 2):
            sel = ok & (p_max >= t) & (agreement >= a - 1e-9)
            if sel.sum() >= min_n:
                cands.append((float(t), float(a), int(sel.sum()), float(correct[sel].mean())))
    met = [c for c in cands if c[3] >= target_high]
    if met:
        t_high, a_high, _, _ = max(met, key=lambda c: (c[2], c[3]))
    elif cands:
        t_high, a_high, _, _ = max(cands, key=lambda c: (c[3], c[2]))
    else:
        t_high, a_high = 1.01, 1.0
    return {"t_high": t_high, "a_high": a_high, "t_low": t_low, "q_min": q_min,
            "target_high": target_high, "target_low": target_low, "target_met": bool(met), "min_n": min_n}


def level_stats(levels: list[str], correct: np.ndarray) -> dict:
    """Share of clips and accuracy per reliability level."""
    levels, correct = np.asarray(levels), np.asarray(correct, bool)
    out = {}
    for lv in LEVELS:
        sel = levels == lv
        out[lv] = {"n": int(sel.sum()), "share": float(sel.mean()) if len(sel) else 0.0,
                   "accuracy": float(correct[sel].mean()) if sel.any() else None}
    return out


def prediction_files(pred_dir: str | Path = PRED_DIR) -> dict[str, dict[int, Path]]:
    """{model: {seed: path}} for every <model>_seed<k>.csv in the predictions folder."""
    out: dict[str, dict[int, Path]] = {}
    for p in sorted(Path(pred_dir).glob("*_seed*.csv")):
        name, _, seed = p.stem.rpartition("_seed")
        if seed.isdigit():
            out.setdefault(name, {})[int(seed)] = p
    return out


def read_predictions(path: str | Path) -> pd.DataFrame:
    """Common prediction file indexed by clip_id (dataset, split, label, logit_<class>...)."""
    return pd.read_csv(path, dtype={"clip_id": str, "label": str}).set_index("clip_id")


def model_logits(files: dict[int, Path]) -> pd.DataFrame:
    """Seed-averaged log-softmax of one model for the clips present in every seed file."""
    dfs = [read_predictions(p) for _, p in sorted(files.items())]
    idx = dfs[0].index
    for d in dfs[1:]:
        idx = idx.intersection(d.index, sort=False)
    avg = seed_average(np.stack([d.loc[idx, LOGIT_COLS].to_numpy(float) for d in dfs]))
    out = dfs[0].loc[idx, ["dataset", "split", "label"]].copy()
    out[LOGIT_COLS] = avg
    return out
