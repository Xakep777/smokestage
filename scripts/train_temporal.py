"""Train the temporal Transformer ("frames" model) on cached per-frame ResNet-50 features.

Model selection by val macro-F1. Writes outputs/results/frames/history_seed<k>.csv, curves_seed<k>.png,
outputs/checkpoints/frames/seed<k>.pt and outputs/results/predictions/frames_seed<k>.csv (val, test, hmdb_test).
"""
import argparse
import csv
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from smokestage import common, config  # noqa: E402  (config first: sets cache dirs)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as nnf  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

from smokestage import frame_features as F  # noqa: E402
from smokestage.models import temporal as TM  # noqa: E402

NAME = "frames"


def load_split(split: str, limit: int) -> list[dict]:
    """Clips of a split that have a feature file (class-balanced first `limit`), with features in memory (f16)."""
    rows = common.load_clips((split,))
    have = [r for r in rows if F.frames_path(r["clip_id"], r["dataset"]).exists()]
    if len(have) < len(rows):
        print(f"{split}: {len(rows) - len(have)} of {len(rows)} clips have no frame features, skipped", flush=True)
    have = F.balanced(have, limit)
    for r in have:
        r["x"], r["times"] = TM.load_clip_features(F.frames_path(r["clip_id"], r["dataset"]))
    return have


def macro_f1(y: np.ndarray, pred: np.ndarray) -> float:
    """Macro-F1 over the classes present in y (tiny test splits may miss classes)."""
    return float(f1_score(y, pred, labels=np.unique(y), average="macro", zero_division=0))


def evaluate(net, rows: list[dict], device) -> dict:
    logits = TM.predict(net, [{"x": r["x"], "times": r["times"]} for r in rows], device)
    y = np.array([r["label_idx"] for r in rows])
    loss = float(nnf.cross_entropy(torch.from_numpy(logits), torch.from_numpy(y)).item())
    pred = logits.argmax(1)
    return {"loss": loss, "acc": float((pred == y).mean()), "f1": macro_f1(y, pred)}


def plot_curves(hist: list[dict], best_epoch: int, path: Path, seed: int) -> None:
    ep = [h["epoch"] for h in hist]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(ep, [h["train_loss"] for h in hist], label="навчання")
    ax[0].plot(ep, [h["val_loss"] for h in hist], label="валідація")
    ax[0].set(xlabel="епоха", ylabel="втрати (крос-ентропія)", title="Функція втрат")
    ax[1].plot(ep, [h["train_acc"] for h in hist], label="точність, навчання")
    ax[1].plot(ep, [h["val_acc"] for h in hist], label="точність, валідація")
    ax[1].plot(ep, [h["val_macro_f1"] for h in hist], label="макро-F1, валідація")
    ax[1].set(xlabel="епоха", ylabel="частка", title="Якість", ylim=(0, 1))
    for a in ax:
        a.axvline(best_epoch, color="grey", ls="--", lw=1)
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.suptitle(f"Темпоральний трансформер (ResNet-50 кадри), seed {seed}")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="at most N clips per split (class-balanced), for tests")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--warmup", type=float, default=2.0, help="linear warm-up, epochs")
    args = ap.parse_args()

    common.set_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = config.device()
    t_start = time.time()
    train, val = load_split("train", args.limit), load_split("val", args.limit)
    if not train or not val:
        sys.exit("no train or val clips with frame features; run scripts/extract_frame_features.py first")
    print(f"train {len(train)} clips, val {len(val)} clips, device {device}", flush=True)
    neutral = torch.from_numpy(TM.neutral_vector(F.neutral_features()))  # saved with the model: no cache at inference

    net = TM.FrameTransformer().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(train) / args.batch_size)
    total, warm = args.epochs * steps_per_epoch, max(1, int(args.warmup * steps_per_epoch))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    ck_path = common.checkpoint_path(NAME, args.seed)
    hist_path = common.history_path(NAME, args.seed)
    hist, best = [], {"f1": -1.0, "epoch": 0}
    for epoch in range(1, args.epochs + 1):
        net.train()
        order = rng.permutation(len(train))
        tot_loss = tot_ok = n = 0
        for i in range(0, len(order), args.batch_size):
            batch = [train[j] for j in order[i:i + args.batch_size]]
            items = [TM.augment(r["x"], r["times"], rng) for r in batch]
            x, t, pad = TM.pad_batch(items, device)
            y = torch.tensor([r["label_idx"] for r in batch], device=device)
            logits = net(x, t, pad)
            loss = nnf.cross_entropy(logits, y, label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            tot_loss += float(nnf.cross_entropy(logits.detach(), y).item()) * len(batch)  # unsmoothed, as val
            tot_ok += int((logits.argmax(1) == y).sum().item())
            n += len(batch)
        ev = evaluate(net, val, device)
        hist.append({"epoch": epoch, "train_loss": tot_loss / n, "val_loss": ev["loss"], "train_acc": tot_ok / n,
                     "val_acc": ev["acc"], "val_macro_f1": ev["f1"]})
        if ev["f1"] > best["f1"]:
            best = {"f1": ev["f1"], "epoch": epoch}
            torch.save({"state_dict": {k: v.detach().cpu() for k, v in net.state_dict().items()},
                        "hparams": net.hparams, "neutral": neutral, "classes": list(config.CLASSES), "epoch": epoch,
                        "val_macro_f1": ev["f1"], "seed": args.seed}, ck_path)
        with open(hist_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(hist[0]))
            w.writeheader()
            w.writerows({k: (round(v, 6) if isinstance(v, float) else v) for k, v in h.items()} for h in hist)
        h = hist[-1]
        print(f"epoch {epoch:3d}  train loss {h['train_loss']:.4f} acc {h['train_acc']:.3f}  val loss "
              f"{h['val_loss']:.4f} acc {h['val_acc']:.3f} macro-F1 {h['val_macro_f1']:.3f}"
              f"{'  *' if best['epoch'] == epoch else ''}  ({time.time() - t_start:.0f} s)", flush=True)

    curves = config.RESULTS / NAME / f"curves_seed{args.seed}.png"
    plot_curves(hist, best["epoch"], curves, args.seed)
    del train
    model = TM.FramesClipModel(seed=args.seed, device=device, checkpoint=ck_path)
    rows, logits = [], []
    for split in ("val", "test", "hmdb_test"):
        part = val if split == "val" else load_split(split, args.limit)
        if not part:
            continue
        lg = model.predict_logits([{"x": r["x"], "times": r["times"]} for r in part])
        rows += part
        logits.append(lg)
        known = np.array([r["label_idx"] >= 0 for r in part])
        if known.any():
            y, pred = np.array([r["label_idx"] for r in part])[known], lg[known].argmax(1)
            print(f"{split}: {len(part)} clips, acc {np.mean(pred == y):.3f}, macro-F1 {macro_f1(y, pred):.3f} "
                  f"(over {known.sum()} clips with a 9-class label)", flush=True)
        for r in part:
            r.pop("x")
    pred_path = common.save_predictions(NAME, args.seed, rows, np.concatenate(logits))
    print(f"best epoch {best['epoch']} (val macro-F1 {best['f1']:.3f}); checkpoint {ck_path}; history {hist_path}; "
          f"curves {curves}; predictions {pred_path}", flush=True)


if __name__ == "__main__":
    main()
