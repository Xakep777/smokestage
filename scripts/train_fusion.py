"""Fit the late fusion and the reliability thresholds on the VAL split only; evaluate on test / HMDB.

Inputs: outputs/results/predictions/<model>_seed<k>.csv for the models in smokestage.models.MODEL_NAMES that exist
(seed-averaged log-softmax), data/cache/features.csv (pose quality for reliability).
Fusion = multinomial logistic regression (standardised inputs) on the concatenated per-model log-softmax; C is
chosen by stratified group k-fold log loss on VAL (groups = YouTube videos, so overlapping segments of one video
never sit on both sides of a fold). Baseline = mean of the models' softmax. Reliability thresholds use out-of-fold
VAL predictions. The test split is never used to choose anything. HMDB51 scores are 3-way (smoking / drinking /
eating logits only), as in scripts/evaluate.py.
Outputs (outputs/results/fusion/): fusion.joblib (with the seeds of every model), reliability.json, metrics.json,
pred_lr.csv, pred_mean.csv (common prediction format, logit = log-probability; VAL rows of pred_lr are out-of-fold).

    python scripts/train_fusion.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from smokestage import config  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score, log_loss  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from smokestage.features import FEATURES_CSV  # noqa: E402
from smokestage.fusion import (FUSION_DIR, LOGIT_COLS, PRED_DIR, QUALITY_KEY, Fusion, choose_thresholds,  # noqa: E402
                               level_stats, mean_softmax, model_logits, prediction_files, reliability_level,
                               softmax)
from smokestage.models import MODEL_NAMES  # noqa: E402
from smokestage.significance import cluster_ids  # noqa: E402

LABELS = list(range(len(config.CLASSES)))
HMDB_LABELS = [config.CLASSES.index(c) for c in ("smoking", "drinking", "eating")]
C_GRID = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]


def make_lr(c: float, seed: int):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=5000, random_state=seed))


def scores(y: np.ndarray, probs: np.ndarray, labels: list[int] = LABELS) -> dict:
    """Accuracy and macro-F1 over `labels`, predicting the most probable of those classes (clips of other or
    unknown labels are left out)."""
    keep = np.isin(y, labels)
    if not keep.any():
        return {"n": 0}
    pred = np.asarray(labels)[probs[keep][:, labels].argmax(1)]
    return {"n": int(keep.sum()), "accuracy": float(accuracy_score(y[keep], pred)),
            "macro_f1": float(f1_score(y[keep], pred, average="macro", labels=labels, zero_division=0))}


def video_groups(clip_ids) -> np.ndarray:
    """Cross-validation group of every clip: its YouTube video (data/clips.csv), else the clip itself."""
    yt = pd.read_csv(config.METADATA_CSV, dtype=str, usecols=["clip_id", "youtube_id"]).set_index("clip_id")
    return cluster_ids(clip_ids, yt["youtube_id"].reindex(clip_ids).tolist())


def write_pred(path: Path, meta: pd.DataFrame, probs: np.ndarray) -> None:
    out = meta[["dataset", "split", "label"]].reset_index()
    out[LOGIT_COLS] = np.log(np.clip(probs, 1e-9, None))
    out.to_csv(path, index=False, float_format="%.6f")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=None, help="default: every model with predictions")
    ap.add_argument("--pred-dir", type=Path, default=PRED_DIR)
    ap.add_argument("--features", type=Path, default=FEATURES_CSV)
    ap.add_argument("--out-dir", type=Path, default=FUSION_DIR)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    files = prediction_files(args.pred_dir)
    models = [m for m in (args.models or MODEL_NAMES) if m in files]
    missing = [m for m in (args.models or MODEL_NAMES) if m not in files]
    if not models:
        sys.exit(f"no prediction files in {args.pred_dir}")
    print(f"models: {models}; seeds: {{{', '.join(f'{m}: {sorted(files[m])}' for m in models)}}}; "
          f"missing: {missing}")
    per_model = {m: model_logits(files[m]) for m in models}
    idx = per_model[models[0]].index
    for m in models[1:]:
        idx = idx.intersection(per_model[m].index, sort=False)
    meta = per_model[models[0]].loc[idx, ["dataset", "split", "label"]]
    y = np.array([config.CLASSES.index(lb) if lb in config.CLASSES else -1 for lb in meta.label])
    logits = {m: per_model[m].loc[idx, LOGIT_COLS].to_numpy(float) for m in models}
    split = meta.split.to_numpy()
    val = split == "val"
    print("clips with every model: " + ", ".join(f"{s} {(split == s).sum()}" for s in ("val", "test", "hmdb_test")))

    seeds = {m: sorted(files[m]) for m in models}
    fusion = Fusion(models, None, {}, seeds)
    X = fusion.features(logits)
    cv = StratifiedGroupKFold(args.folds, shuffle=True, random_state=args.seed)
    groups = video_groups(idx[val])
    cv_loss = {}
    for c in C_GRID:
        oof = cross_val_predict(make_lr(c, args.seed), X[val], y[val], groups=groups, cv=cv, method="predict_proba")
        cv_loss[c] = float(log_loss(y[val], oof, labels=LABELS))
    c_best = min(cv_loss, key=cv_loss.get)
    print("val CV log loss: " + ", ".join(f"C={c}: {v:.4f}" for c, v in cv_loss.items()) + f" -> C={c_best}")
    fusion.lr = make_lr(c_best, args.seed).fit(X[val], y[val])
    probs_lr, _ = fusion.fuse(logits)
    probs_lr[val] = cross_val_predict(make_lr(c_best, args.seed), X[val], y[val], groups=groups, cv=cv,
                                      method="predict_proba")
    probs_mean = mean_softmax(logits)

    # reliability: thresholds on out-of-fold VAL predictions only
    quality = np.full(len(idx), np.nan)
    if args.features.exists():
        q = pd.read_csv(args.features, dtype={"clip_id": str}).set_index("clip_id")[QUALITY_KEY]
        quality = q.reindex(idx).to_numpy(float)
    fused_k = probs_lr.argmax(1)
    agreement = np.mean([logits[m].argmax(1) == fused_k for m in models], axis=0)
    p_max = probs_lr.max(1)
    correct = fused_k == y
    th = choose_thresholds(p_max[val], agreement[val], quality[val], correct[val])
    fusion.thresholds = th
    levels = np.array([reliability_level(p, a, q, th) for p, a, q in zip(p_max, agreement, quality)])
    rel = {"thresholds": th, "quality_key": QUALITY_KEY, "models": models,
           "note": "thresholds chosen on out-of-fold VAL predictions; test numbers are applied, not tuned",
           "val": level_stats(levels[val], correct[val])}
    test = split == "test"
    if test.any():
        rel["test"] = level_stats(levels[test], correct[test])
    print(f"reliability thresholds: {th}")

    metrics = {"models": models, "seeds": seeds, "missing_models": missing, "C": c_best, "cv_log_loss": cv_loss,
               "cv": f"StratifiedGroupKFold({args.folds}) over YouTube videos of VAL",
               "n_clips": {s: int((split == s).sum()) for s in ("val", "test", "hmdb_test")},
               "hmdb_test_classes": [config.CLASSES[k] for k in HMDB_LABELS], "methods": {}}
    methods = {m: softmax(logits[m]) for m in models}
    methods.update({"mean_softmax": probs_mean, "fusion_lr": probs_lr})
    for name, pr in methods.items():
        metrics["methods"][name] = {s: scores(y[split == s], pr[split == s],
                                              HMDB_LABELS if s == "hmdb_test" else LABELS)
                                    for s in ("val", "test", "hmdb_test")}
        t = metrics["methods"][name]["test"]
        if t.get("n"):
            print(f"  {name:13s} test acc {t['accuracy']:.4f}  macro-F1 {t['macro_f1']:.4f}  (n={t['n']})")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fusion.save(args.out_dir)
    with open(args.out_dir / "reliability.json", "w") as fh:
        json.dump(rel, fh, ensure_ascii=False, indent=2)
    with open(args.out_dir / "metrics.json", "w") as fh:
        json.dump(metrics, fh, ensure_ascii=False, indent=2)
    write_pred(args.out_dir / "pred_lr.csv", meta, probs_lr)
    write_pred(args.out_dir / "pred_mean.csv", meta, probs_mean)
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
