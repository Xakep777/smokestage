"""Evaluate every model / seed with predictions (plus seed ensembles and the fusion) and draw the figures.

Test (Kinetics): accuracy and macro-F1 with bootstrap 95 % CI, per-class P/R/F1, confusion matrix (PNG, Ukrainian
labels), pairwise AUC smoking-vs-X on the margin logit_smoking - logit_X (bootstrap CI).
HMDB51 external test: 3-way smoke/drink/eat accuracy and macro-F1 with the logits restricted to those classes;
smoking false-alarm rate on the other HMDB classes at a P(smoking) threshold chosen on VAL (VAL false-positive
rate <= 5 %), and the HMDB smoke recall at that threshold. Training curves for every history CSV found.
Bootstrap CIs resample YouTube videos (clips of one video together; HMDB51 clips one by one).
Missing models are skipped with a note. Output: outputs/results/summary.json, outputs/results/figures/*.png.

    python scripts/evaluate.py
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from smokestage import config  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_fscore_support  # noqa: E402

from smokestage.fusion import (FUSION_DIR, LOGIT_COLS, PRED_DIR, model_logits, prediction_files,  # noqa: E402
                               read_predictions, softmax)
from smokestage.models import MODEL_NAMES  # noqa: E402
from smokestage.report_plots import plot_confusion, plot_history  # noqa: E402
from smokestage.significance import (auc, boot_auc, bootstrap_counts, ci, cluster_counts, cluster_ids,  # noqa: E402
                                     comparison_matrix, pair_margin)

THREE = ["smoking", "drinking", "eating"]
FPR_BUDGET = 0.05
FUSION_FILES = {"fusion_lr": "pred_lr.csv", "fusion_mean": "pred_mean.csv"}
DISPLAY = {"stage": "модель стадій", "frames": "кадри + трансформер", "stgcn": "ST-GCN (скелет)",
           "r2plus1d": "R(2+1)D-18", "fusion_lr": "злиття (логістична регресія)",
           "fusion_mean": "злиття (середнє softmax)"}


def _value(x: float, samples: np.ndarray) -> dict:
    lo, hi = ci(samples)
    return {"value": float(x), "ci_low": lo, "ci_high": hi}


def _counts(n: int, n_boot: int, rng, groups) -> np.ndarray:
    """[n_boot, n] cluster-bootstrap resampling counts (groups None: every clip its own cluster)."""
    return cluster_counts(np.arange(n) if groups is None else np.asarray(groups), n_boot, rng)


def boot_scores(y: np.ndarray, pred: np.ndarray, labels: list[int], n_boot: int, rng,
                groups: np.ndarray | None = None) -> dict:
    """Accuracy and macro-F1 (over `labels`) with bootstrap CIs from (cluster) resampling counts."""
    n, k = len(y), len(labels)
    pos = {lb: i for i, lb in enumerate(labels)}
    cell = np.array([pos[a] * k + pos[b] for a, b in zip(y, pred)])
    onehot = np.zeros((n, k * k))
    onehot[np.arange(n), cell] = 1.0
    counts = np.vstack([np.ones(n), _counts(n, n_boot, rng, groups)])
    cm = (counts @ onehot).reshape(-1, k, k)
    tp = np.einsum("bii->bi", cm)
    denom = cm.sum(1) + cm.sum(2)
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    acc, mf1 = tp.sum(1) / counts.sum(1), f1.mean(1)
    return {"accuracy": _value(acc[0], acc[1:]), "macro_f1": _value(mf1[0], mf1[1:])}


def clip_groups(df: pd.DataFrame) -> np.ndarray:
    """Bootstrap cluster of every row: its YouTube video when known (column youtube_id), else the clip."""
    return cluster_ids(df.index, df["youtube_id"] if "youtube_id" in df else [None] * len(df))


def label_idx(labels) -> np.ndarray:
    return np.array([config.CLASSES.index(lb) if lb in config.CLASSES else -1 for lb in labels])


def test_metrics(df: pd.DataFrame, n_boot: int, rng) -> dict | None:
    t = df[df.split == "test"]
    if t.empty:
        return None
    y, L = label_idx(t.label), t[LOGIT_COLS].to_numpy(float)
    pred = L.argmax(1)
    labels = list(range(len(config.CLASSES)))
    groups = clip_groups(t)
    out = {"n": int(len(t)), **boot_scores(y, pred, labels, n_boot, rng, groups)}
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    out["per_class"] = {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
                        for i, c in enumerate(config.CLASSES)}
    cm = np.zeros((len(labels), len(labels)), int)
    np.add.at(cm, (y, pred), 1)
    out["confusion"] = cm.tolist()
    out["pairwise_auc"] = {}
    for x in config.LOOKALIKES:
        sel = np.isin(t.label.to_numpy(), ["smoking", x])
        yy = (t.label.to_numpy()[sel] == "smoking").astype(int)
        if yy.min() == yy.max():
            continue
        m = pair_margin(L[sel], x)
        boot = bootstrap_counts(yy, n_boot, rng, groups[sel])
        lo, hi = ci(boot_auc(comparison_matrix(m, yy), boot))
        out["pairwise_auc"][x] = {"auc": auc(m, yy), "ci_low": lo, "ci_high": hi,
                                  "n_pos": int(yy.sum()), "n_neg": int((1 - yy).sum())}
    return out


def _rate(hit: np.ndarray, n_boot: int, rng, groups: np.ndarray | None = None) -> dict:
    n = len(hit)
    counts = _counts(n, n_boot, rng, groups)
    samples = counts @ hit.astype(float) / counts.sum(1)
    return {**_value(hit.mean(), samples), "n": int(n)}


def hmdb_metrics(df: pd.DataFrame, n_boot: int, rng) -> dict | None:
    h, v = df[df.split == "hmdb_test"], df[df.split == "val"]
    if h.empty:
        return None
    out: dict = {}
    three = h[h.label.isin(THREE)]
    if len(three):
        cols = [f"logit_{c}" for c in THREE]
        y = np.array([THREE.index(lb) for lb in three.label])
        pred = three[cols].to_numpy(float).argmax(1)
        out["three_way"] = {"n": int(len(three)), **boot_scores(y, pred, [0, 1, 2], n_boot, rng, clip_groups(three)),
                            "n_per_class": {c: int((three.label == c).sum()) for c in THREE}}
    if len(v):
        p_val = softmax(v[LOGIT_COLS].to_numpy(float))[:, 0]
        neg, pos = p_val[v.label.to_numpy() != "smoking"], p_val[v.label.to_numpy() == "smoking"]
        thr = float(np.quantile(neg, 1 - FPR_BUDGET, method="higher"))
        p_h = softmax(h[LOGIT_COLS].to_numpy(float))[:, 0]
        other, smoke = h.label.to_numpy() == "other", h.label.to_numpy() == "smoking"
        groups = clip_groups(h)
        out.update({"smoking_threshold": thr, "val_fpr": float((neg > thr).mean()),
                    "val_tpr": float((pos > thr).mean()) if len(pos) else None})
        if other.any():
            out["other_false_alarm"] = _rate(p_h[other] > thr, n_boot, rng, groups[other])
            if "hmdb_class" in h:
                cls = h.hmdb_class.to_numpy()
                out["other_false_alarm_by_class"] = {
                    c: float((p_h[other & (cls == c)] > thr).mean()) for c in sorted(set(cls[other]) - {np.nan})
                    if isinstance(c, str)}
        if smoke.any():
            out["smoke_recall"] = _rate(p_h[smoke] > thr, n_boot, rng, groups[smoke])
    return out


def evaluate(df: pd.DataFrame, n_boot: int, rng) -> dict:
    return {"test": test_metrics(df, n_boot, rng), "hmdb": hmdb_metrics(df, n_boot, rng)}


def seed_summary(per_seed: dict) -> dict:
    out = {}
    for key in ("accuracy", "macro_f1"):
        vals = [m["test"][key]["value"] for m in per_seed.values() if m["test"]]
        if vals:
            out[key] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                        "n_seeds": len(vals)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred-dir", type=Path, default=PRED_DIR)
    ap.add_argument("--fusion-dir", type=Path, default=FUSION_DIR)
    ap.add_argument("--results-dir", type=Path, default=config.RESULTS, help="where <model>/history_seed*.csv live")
    ap.add_argument("--out", type=Path, default=config.RESULTS / "summary.json")
    ap.add_argument("--fig-dir", type=Path, default=config.RESULTS / "figures")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    rng = np.random.default_rng(config.SEED)
    labels_ua = [config.CLASS_UA[c] for c in config.CLASSES]
    clip_meta = None
    clips_csv = config.METADATA_CSV
    if clips_csv.exists():
        clip_meta = pd.read_csv(clips_csv, dtype={"clip_id": str, "youtube_id": str},
                                usecols=["clip_id", "hmdb_class", "youtube_id"]).set_index("clip_id")

    def with_meta(df: pd.DataFrame) -> pd.DataFrame:
        if clip_meta is None:
            return df
        return df.join(clip_meta[[c for c in clip_meta.columns if c not in df]])

    files = prediction_files(args.pred_dir)
    summary = {"generated": date.today().isoformat(), "n_boot": args.n_boot,
               "bootstrap": "cluster bootstrap over YouTube videos (HMDB51: single clips)", "models": {}, "fusion": {},
               "missing": [m for m in MODEL_NAMES if m not in files], "figures": [], "notes": []}
    for name in [m for m in MODEL_NAMES if m in files] + sorted(set(files) - set(MODEL_NAMES)):
        seeds = files[name]
        entry = {"seeds": sorted(seeds), "per_seed": {}}
        for seed, path in sorted(seeds.items()):
            df = with_meta(read_predictions(path))
            entry["per_seed"][str(seed)] = evaluate(df, args.n_boot, rng)
        entry["seed_mean"] = seed_summary(entry["per_seed"])
        if len(seeds) > 1:
            ens = with_meta(model_logits(seeds))
            entry["ensemble"] = evaluate(ens, args.n_boot, rng)
            shown, tag = entry["ensemble"], "ансамбль сідів"
        else:
            shown, tag = next(iter(entry["per_seed"].values())), f"seed {next(iter(seeds))}"
        if shown["test"]:
            fig = plot_confusion(np.array(shown["test"]["confusion"]), labels_ua,
                                 args.fig_dir / f"confusion_{name}.png",
                                 f"Матриця помилок: {DISPLAY.get(name, name)} ({tag}), тест")
            summary["figures"].append(str(fig))
        summary["models"][name] = entry
        print(f"{name}: seeds {sorted(seeds)}" + (f", test acc {shown['test']['accuracy']['value']:.4f}, macro-F1 "
                                                  f"{shown['test']['macro_f1']['value']:.4f}" if shown["test"] else ""))
    for name, fname in FUSION_FILES.items():
        path = args.fusion_dir / fname
        if not path.exists():
            summary["notes"].append(f"{name}: {path} not found (run scripts/train_fusion.py)")
            continue
        res = evaluate(with_meta(read_predictions(path)), args.n_boot, rng)
        summary["fusion"][name] = res
        if res["test"]:
            fig = plot_confusion(np.array(res["test"]["confusion"]), labels_ua, args.fig_dir / f"confusion_{name}.png",
                                 f"Матриця помилок: {DISPLAY[name]}, тест")
            summary["figures"].append(str(fig))
            print(f"{name}: test acc {res['test']['accuracy']['value']:.4f}, "
                  f"macro-F1 {res['test']['macro_f1']['value']:.4f}")
    for m in summary["missing"]:
        summary["notes"].append(f"{m}: no predictions in {args.pred_dir}, skipped")

    curves = []
    for model_dir in sorted(p for p in args.results_dir.iterdir() if p.is_dir()) if args.results_dir.exists() else []:
        for hist in sorted(model_dir.glob("history_seed*.csv")):
            df = pd.read_csv(hist)
            if df.empty or "epoch" not in df:
                continue
            seed = hist.stem.removeprefix("history_seed")
            fig = plot_history(df, args.fig_dir / f"curves_{model_dir.name}_seed{seed}.png",
                               f"Криві навчання: {DISPLAY.get(model_dir.name, model_dir.name)}, seed {seed}",
                               xlabel="Ітерація бустингу" if model_dir.name == "stage" else "Епоха")
            curves.append(str(fig))
    summary["curves"] = curves
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(f"wrote {args.out}; {len(summary['figures'])} confusion matrices, {len(curves)} curve figures")
    for note in summary["notes"]:
        print("note:", note)


if __name__ == "__main__":
    main()
