"""Fine-tune R(2+1)D-18 (Kinetics-400 weights) on the r3d frame cache (DESIGN.md section 5).

    python scripts/train_r2plus1d.py --seed 0 [--limit N] [--epochs 6]

stem + layer1 + layer2 frozen, AdamW (lr 3e-4) with a cosine schedule for the rest, batch 8, random crop 112 and
horizontal flip. Selects the epoch with the best val macro-F1. Writes outputs/checkpoints/r2plus1d/seed<k>.pt,
outputs/results/r2plus1d/history_seed<k>.csv, curves_seed<k>.png and
outputs/results/predictions/r2plus1d_seed<k>.csv (splits val, test, hmdb_test).
Clips without a cache file (scripts/cache_r3d.py) are skipped and counted.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from smokestage import config, common  # noqa: E402  (config first: caches inside the project)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.nn import functional as F  # noqa: E402

from smokestage.models import r2plus1d as R  # noqa: E402
from train_stgcn import PRED_SPLITS, plot_curves, save_checkpoint, scores, select_clips, write_history  # noqa: E402


def predict(clip_model: R.R2plus1dClipModel, rows: list[dict], chunk: int = 64) -> np.ndarray:
    """Logits for many clips, loading the cached frames chunk by chunk."""
    out = [clip_model.predict_logits([clip_model.load_inputs(r) for r in rows[i:i + chunk]])
           for i in range(0, len(rows), chunk)]
    return np.concatenate(out) if out else np.zeros((0, len(config.CLASSES)), np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--limit", type=int, default=0, help="at most N clips per split (quick test)")
    args = ap.parse_args()

    common.set_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = config.device()
    clip_model = R.R2plus1dClipModel(seed=args.seed, device=device)
    clips = select_clips(lambda r: R.r3d_path(r["clip_id"], r["dataset"]).exists(), args.limit, args.seed)
    if not clips["train"] or not clips["val"]:
        sys.exit("no train / val clips with r3d cache files (run scripts/cache_r3d.py)")
    train = clips["train"]
    y_tr = np.array([r["label_idx"] for r in train])
    y_val = np.array([r["label_idx"] for r in clips["val"]])

    net = R.build_net(pretrained=True)
    R.freeze_early(net)
    net.to(device)
    clip_model.net = net
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = int(np.ceil(len(train) / args.batch))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps_per_epoch)
    print(f"R(2+1)D-18: {sum(p.numel() for p in params) / 1e6:.1f} M trainable of "
          f"{sum(p.numel() for p in net.parameters()) / 1e6:.1f} M, {len(train)} train clips, "
          f"{steps_per_epoch} steps/epoch, device {device}", flush=True)

    history, best_f1 = [], -1.0
    for epoch in range(1, args.epochs + 1):
        t_ep = time.time()
        R.train_mode(net)
        loss_sum = correct = 0.0
        perm = rng.permutation(len(train))
        for b in range(steps_per_epoch):
            idx = perm[b * args.batch:(b + 1) * args.batch]
            frames = np.stack([clip_model.load_inputs(train[i])["x"] for i in idx])
            xb = R.to_input(frames, device, rng)
            yb = torch.from_numpy(y_tr[idx]).to(device)
            out = net(xb)
            loss = F.cross_entropy(out, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += float(loss.detach()) * len(idx)
            correct += float((out.argmax(1) == yb).sum())
            if b % 50 == 0:
                print(f"  step {b}/{steps_per_epoch}  loss {float(loss.detach()):.3f}  "
                      f"{(time.time() - t_ep) / (b + 1):.2f} s/step", flush=True)
        t_train = time.time() - t_ep
        val_loss, val_acc, val_f1 = scores(predict(clip_model, clips["val"]), y_val)
        row = {"epoch": epoch, "train_loss": loss_sum / len(train), "val_loss": val_loss,
               "train_acc": correct / len(train), "val_acc": val_acc, "val_macro_f1": val_f1,
               "seconds": time.time() - t_ep}
        history.append(row)
        if val_f1 > best_f1:
            best_f1 = val_f1
            save_checkpoint("r2plus1d", args.seed, {"state_dict": net.state_dict(), "classes": config.CLASSES,
                                                    "epoch": epoch, "val_macro_f1": val_f1, "seed": args.seed})
        print(f"epoch {epoch}  train {row['train_loss']:.3f}/{row['train_acc']:.3f}  "
              f"val {val_loss:.3f}/{val_acc:.3f} F1 {val_f1:.3f}  {t_train:.0f}+{row['seconds'] - t_train:.0f} s  "
              f"({t_train / len(train):.3f} s/train clip, {(row['seconds'] - t_train) / len(clips['val']):.3f} "
              f"s/val clip)", flush=True)
        write_history("r2plus1d", args.seed, history)

    plot_curves("r2plus1d", args.seed, history, "R(2+1)D-18")
    clip_model = R.R2plus1dClipModel(seed=args.seed, device=device)       # best checkpoint
    rows = [r for s in PRED_SPLITS for r in clips[s]]
    path = common.save_predictions("r2plus1d", args.seed, rows, predict(clip_model, rows))
    print(f"best val macro-F1 {best_f1:.3f}; predictions -> {path}", flush=True)


if __name__ == "__main__":
    main()
