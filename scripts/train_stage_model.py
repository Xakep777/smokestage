"""Train the tabular stage model (HistGradientBoostingClassifier on data/cache/features.csv) for one seed.

Hyper-parameters (learning rate, leaves, L2) are chosen on the VAL split by macro-F1 (ties: val log loss); early
stopping uses the loss on an internal 15 % hold-out of TRAIN. Writes:
outputs/checkpoints/stage/seed<k>.joblib, outputs/results/stage/{history,tuning}_seed<k>.csv,
outputs/results/stage/curves_seed<k>.png, outputs/results/predictions/stage_seed<k>.csv (val, test, hmdb_test).

    python scripts/train_stage_model.py --seed 0
"""
from __future__ import annotations

import argparse
import itertools
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from smokestage import config  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score, log_loss  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from smokestage import common  # noqa: E402
from smokestage.features import FEATURES, FEATURES_CSV  # noqa: E402
from smokestage.report_plots import plot_history  # noqa: E402
from smokestage.stage_model import StageFeatureModel, feature_frame, load_table  # noqa: E402

LABELS = list(range(len(config.CLASSES)))
GRID = {"learning_rate": [0.05, 0.1], "max_leaf_nodes": [15, 31], "l2_regularization": [0.0, 1.0]}


def make_clf(seed: int, max_iter: int, **hp) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(max_iter=max_iter, early_stopping=True, scoring="loss",
                                          validation_fraction=0.15, n_iter_no_change=25, random_state=seed, **hp)


def history(clf, Xtr, ytr, Xva, yva) -> pd.DataFrame:
    """Per boosting iteration: losses from train_score_/validation_score_ (internal early-stopping split, sklearn
    stores -loss) plus accuracy / log loss / macro-F1 on the full train and VAL splits (staged predictions)."""
    rows = []
    staged = zip(clf.staged_predict_proba(Xtr), clf.staged_predict_proba(Xva))
    for it, (ptr, pva) in enumerate(staged, 1):
        ptr_full, pva_full = np.zeros((len(Xtr), len(LABELS))), np.zeros((len(Xva), len(LABELS)))
        ptr_full[:, clf.classes_], pva_full[:, clf.classes_] = ptr, pva
        rows.append({"epoch": it, "train_loss": -float(clf.train_score_[it]),
                     "val_loss": log_loss(yva, pva_full, labels=LABELS),
                     "train_acc": accuracy_score(ytr, ptr_full.argmax(1)),
                     "val_acc": accuracy_score(yva, pva_full.argmax(1)),
                     "val_macro_f1": f1_score(yva, pva_full.argmax(1), average="macro", labels=LABELS,
                                              zero_division=0),
                     "es_val_loss": -float(clf.validation_score_[it])})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--features", type=Path, default=FEATURES_CSV)
    ap.add_argument("--max-iter", type=int, default=600, help="boosting iterations before early stopping")
    ap.add_argument("--threads", type=int, default=None,
                    help="OpenMP threads (default: all cores; use 1-2 while other jobs load the machine)")
    args = ap.parse_args()
    with threadpool_limits(args.threads):
        train(args)


def train(args: argparse.Namespace) -> None:
    table = load_table(args.features)
    tr = table[table.split == "train"]
    va = table[table.split == "val"]
    print(f"rows with features: train {len(tr)}, val {len(va)}, test {(table.split == 'test').sum()}, "
          f"hmdb_test {(table.split == 'hmdb_test').sum()}")
    Xtr, ytr = feature_frame(tr), tr.label_idx.to_numpy()
    Xva, yva = feature_frame(va), va.label_idx.to_numpy()

    tuning, best, best_key = [], None, None
    for values in itertools.product(*GRID.values()):
        hp = dict(zip(GRID, values))
        t0 = time.time()
        model = StageFeatureModel(make_clf(args.seed, args.max_iter, **hp)).fit(Xtr, ytr)
        pva = np.exp(model.predict_logits(Xva))
        pva /= pva.sum(1, keepdims=True)
        f1 = f1_score(yva, pva.argmax(1), average="macro", labels=LABELS, zero_division=0)
        ll = log_loss(yva, pva, labels=LABELS)
        tuning.append({**hp, "n_iter": model.clf.n_iter_, "val_macro_f1": f1, "val_loss": ll,
                       "val_acc": accuracy_score(yva, pva.argmax(1)), "seconds": round(time.time() - t0, 2)})
        print(f"  {hp} iters {model.clf.n_iter_}: val macro-F1 {f1:.4f}, val loss {ll:.4f}")
        if best_key is None or (f1, -ll) > best_key:
            best, best_key = model, (f1, -ll)
    model = best
    unused = [f for f in FEATURES if f not in model.features]
    print(f"chosen {({k: getattr(model.clf, k) for k in GRID})}, iterations {model.clf.n_iter_}; "
          f"features never observed in train (not used): {unused or 'none'}")

    ckpt = common.checkpoint_path("stage", args.seed, ".joblib")
    model.save(ckpt)
    out_dir = config.RESULTS / "stage"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(tuning).to_csv(out_dir / f"tuning_seed{args.seed}.csv", index=False)
    hist = history(model.clf, feature_frame(tr, model.features), ytr, feature_frame(va, model.features), yva)
    hist.to_csv(common.history_path("stage", args.seed), index=False)
    plot_history(hist, out_dir / f"curves_seed{args.seed}.png",
                 f"Модель стадій (градієнтний бустинг), seed {args.seed}", xlabel="Ітерація бустингу")

    pred = table[table.split.isin(["val", "test", "hmdb_test"])]
    logits = model.predict_logits(feature_frame(pred))
    path = common.save_predictions("stage", args.seed, pred.to_dict("records"), logits)
    te = pred.split.to_numpy() == "test"
    if te.any():
        yte = pred.label_idx.to_numpy()[te]
        print(f"test accuracy {accuracy_score(yte, logits[te].argmax(1)):.4f}, macro-F1 "
              f"{f1_score(yte, logits[te].argmax(1), average='macro', labels=LABELS, zero_division=0):.4f} "
              f"(n={te.sum()})")
    print(f"checkpoint {ckpt}\npredictions {path}")


if __name__ == "__main__":
    main()
