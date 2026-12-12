"""Train the ST-GCN skeleton network from scratch on the pose cache (DESIGN.md section 5).

    python scripts/train_stgcn.py --seed 0 [--limit N] [--epochs 40]

Writes outputs/checkpoints/stgcn/seed<k>.pt (epoch with the best val macro-F1),
outputs/results/stgcn/history_seed<k>.csv, outputs/results/stgcn/curves_seed<k>.png and
outputs/results/predictions/stgcn_seed<k>.csv (splits val, test, hmdb_test).
Clips whose pose file does not exist are skipped (and counted).
Helpers below are shared with scripts/train_r2plus1d.py.
"""
import argparse
import csv
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from smokestage import config, common, pose  # noqa: E402  (config first: caches inside the project)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from torch.nn import functional as F  # noqa: E402

from smokestage.models import stgcn as S  # noqa: E402

HISTORY_COLS = ["epoch", "train_loss", "val_loss", "train_acc", "val_acc", "val_macro_f1", "seconds"]
PRED_SPLITS = ("val", "test", "hmdb_test")
N_CLASSES = len(config.CLASSES)


# ---------------------------------------------------------------------------------------------------- shared helpers

def balanced_subset(rows: list[dict], n: int, seed: int) -> list[dict]:
    """At most n rows with the classes interleaved (round robin over shuffled per-class lists)."""
    rng = np.random.default_rng(seed)
    by_label: dict[str, list] = {}
    for r in rows:
        by_label.setdefault(r["label"], []).append(r)
    queues = [list(rng.permutation(len(v))) for v in by_label.values()]
    groups = list(by_label.values())
    out = []
    while len(out) < n and any(queues):
        for g, q in zip(groups, queues):
            if q and len(out) < n:
                out.append(g[q.pop()])
    return out


def select_clips(available, limit: int, seed: int) -> dict[str, list[dict]]:
    """clips.csv rows per split (train, val, test, hmdb_test) for which available(row) is true."""
    out = {}
    for split in ("train",) + PRED_SPLITS:
        rows = common.load_clips((split,))
        ok = [r for r in rows if available(r)]
        if limit:
            ok = balanced_subset(ok, limit, seed)
        print(f"{split}: {len(ok)} clips used, {len(rows) - sum(map(available, rows))} without inputs", flush=True)
        out[split] = ok
    return out


def scores(logits: np.ndarray, labels: np.ndarray) -> tuple[float, float, float]:
    """(cross-entropy, accuracy, macro-F1 over the 9 classes)."""
    loss = float(F.cross_entropy(torch.from_numpy(logits).float(), torch.from_numpy(labels).long()))
    pred = logits.argmax(1)
    f1 = f1_score(labels, pred, labels=list(range(N_CLASSES)), average="macro", zero_division=0)
    return loss, float((pred == labels).mean()), float(f1)


def write_history(model: str, seed: int, rows: list[dict]) -> Path:
    path = common.history_path(model, seed)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, HISTORY_COLS)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})
    return path


def plot_curves(model: str, seed: int, rows: list[dict], title: str) -> Path:
    """Loss and accuracy / macro-F1 per epoch (two panels, Ukrainian labels); dashed line = selected epoch."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    ink, muted, grid = "#0b0b0b", "#52514e", "#e4e3df"
    blue, orange, aqua = "#2a78d6", "#eb6834", "#1baf7a"
    ep = [r["epoch"] for r in rows]
    best = max(rows, key=lambda r: r["val_macro_f1"])["epoch"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), facecolor="#fcfcfb")
    panels = [("Функція втрат", [("train_loss", "навчання", blue), ("val_loss", "валідація", orange)]),
              ("Точність і macro-F1", [("train_acc", "точність, навчання", blue),
                                       ("val_acc", "точність, валідація", orange),
                                       ("val_macro_f1", "macro-F1, валідація", aqua)])]
    for ax, (name, series) in zip(axes, panels):
        ax.set_facecolor("#fcfcfb")
        for key, label, color in series:
            ax.plot(ep, [r[key] for r in rows], color=color, lw=2, marker="o", ms=3, label=label)
        ax.axvline(best, color=muted, lw=1, ls="--")
        ax.set_title(name, color=ink, fontsize=11, loc="left")
        ax.set_xlabel("епоха", color=muted)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(color=grid, lw=0.8)
        ax.tick_params(colors=muted)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(grid)
        ax.legend(frameon=False, fontsize=8, labelcolor=muted)
    axes[1].set_ylim(0, 1)
    fig.suptitle(f"{title}: криві навчання (seed {seed}; пунктир — обрана епоха {best})", color=ink, fontsize=11)
    fig.tight_layout()
    path = config.RESULTS / model / f"curves_seed{seed}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def save_checkpoint(model: str, seed: int, state: dict) -> Path:
    path = common.checkpoint_path(model, seed)
    torch.save(state, path)
    return path


# ---------------------------------------------------------------------------------------------------- training

def load_all(model: S.StgcnClipModel, rows: list[dict]) -> list[dict]:
    with ThreadPoolExecutor(8) as ex:
        return list(ex.map(model.load_inputs, rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--limit", type=int, default=0, help="at most N clips per split (quick test)")
    args = ap.parse_args()

    common.set_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = config.device()
    clip_model = S.StgcnClipModel(seed=args.seed, device=device)
    clips = select_clips(lambda r: pose.pose_path(r["clip_id"], r["dataset"]).exists(), args.limit, args.seed)
    if not clips["train"] or not clips["val"]:
        sys.exit("no train / val clips with pose files")

    t0 = time.time()
    data = {s: load_all(clip_model, rows) for s, rows in clips.items()}
    print(f"inputs built in {time.time() - t0:.1f} s", flush=True)
    x_tr = np.stack([d["x"] for d in data["train"]])
    nv_tr = np.array([d["n_valid"] for d in data["train"]])
    y_tr = np.array([r["label_idx"] for r in clips["train"]])
    y_val = np.array([r["label_idx"] for r in clips["val"]])

    net = S.STGCN().to(device)
    clip_model.net = net
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = int(np.ceil(len(x_tr) / args.batch))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps_per_epoch)
    print(f"ST-GCN {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M params, {len(x_tr)} train clips, "
          f"{steps_per_epoch} steps/epoch, device {device}", flush=True)

    history, best_f1 = [], -1.0
    for epoch in range(1, args.epochs + 1):
        t_ep = time.time()
        net.train()
        loss_sum = correct = 0.0
        perm = rng.permutation(len(x_tr))
        for b in range(steps_per_epoch):
            idx = perm[b * args.batch:(b + 1) * args.batch]
            xb = torch.from_numpy(np.stack([S.augment(x_tr[i], nv_tr[i], rng) for i in idx])).to(device)
            yb = torch.from_numpy(y_tr[idx]).to(device)
            out = net(xb)
            loss = F.cross_entropy(out, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += float(loss.detach()) * len(idx)
            correct += float((out.argmax(1) == yb).sum())
        t_train = time.time() - t_ep
        val_loss, val_acc, val_f1 = scores(clip_model.predict_logits(data["val"]), y_val)
        row = {"epoch": epoch, "train_loss": loss_sum / len(x_tr), "val_loss": val_loss,
               "train_acc": correct / len(x_tr), "val_acc": val_acc, "val_macro_f1": val_f1,
               "seconds": time.time() - t_ep}
        history.append(row)
        if val_f1 > best_f1:
            best_f1 = val_f1
            save_checkpoint("stgcn", args.seed, {"state_dict": net.state_dict(), "kwargs": net.kwargs,
                                                 "classes": config.CLASSES, "epoch": epoch, "val_macro_f1": val_f1,
                                                 "seed": args.seed})
        print(f"epoch {epoch:3d}  train {row['train_loss']:.3f}/{row['train_acc']:.3f}  "
              f"val {val_loss:.3f}/{val_acc:.3f} F1 {val_f1:.3f}  {t_train:.1f}+{row['seconds'] - t_train:.1f} s"
              f"  ({t_train / len(x_tr) * 1000:.1f} ms/train clip)", flush=True)
        write_history("stgcn", args.seed, history)

    plot_curves("stgcn", args.seed, history, "ST-GCN")
    clip_model = S.StgcnClipModel(seed=args.seed, device=device)          # best checkpoint
    rows = [r for s in PRED_SPLITS for r in clips[s]]
    logits = clip_model.predict_logits([d for s in PRED_SPLITS for d in data[s]])
    path = common.save_predictions("stgcn", args.seed, rows, logits)
    print(f"best val macro-F1 {best_f1:.3f}; predictions -> {path}", flush=True)


if __name__ == "__main__":
    main()
