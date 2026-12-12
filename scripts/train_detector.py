"""Fine-tune YOLO11n as a cigarette detector and evaluate it.

Data: CigDet train (85 % train / 15 % val, seeded) + Smoker Detection not-smoking Training images as background
(hard negatives without boxes; the not-smoking Validation images are added to val as background too).
Report: CigDet test (P, R, mAP50, mAP50-95), false-positive rate on Smoker Detection not-smoking Testing images,
and (information only) detection rate on Smoker Detection smoking Testing images, which are the same photos as
CigDet test. Outputs: data/detector_yolo/ (dataset), models_cache/detector/ (runs + final weights),
outputs/results/detector/ (metrics.json, curves PNG, report .md).

    python scripts/train_detector.py                 # build dataset, train, evaluate, report
    python scripts/train_detector.py --skip-train    # re-evaluate the saved weights
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smokestage import config  # noqa: E402  (sets offline caches before ultralytics / matplotlib)
from smokestage.detect import CIG_WEIGHTS, COCO_WEIGHTS  # noqa: E402

import numpy as np  # noqa: E402

CIGDET = config.DATA / "cigdet_x" / "CigDet_dataset"
SMOKER = config.DATA / "smoker_x" / "Smoker Detection"
YOLO_DIR = config.DATA / "detector_yolo"
RUNS = config.MODELS / "detector" / "runs"
RUN_NAME = "cigarette_yolo11n"
OUT = config.RESULTS / "detector"
OP_CONF = 0.25      # operating confidence for FP / detection rates
MATCH_IOU = 0.5

# chart tokens (reference palette, light surface)
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]


def build_dataset(val_frac: float = 0.15, seed: int = config.SEED) -> tuple[Path, dict]:
    """Create data/detector_yolo/{images,labels}/{train,val,test} (symlinked images, copied labels) + data.yaml."""
    for sub in ("images", "labels"):
        shutil.rmtree(YOLO_DIR / sub, ignore_errors=True)
    for p in YOLO_DIR.glob("*.cache"):
        p.unlink()
    cig_train = sorted((CIGDET / "train").glob("*.jpg"))
    order = list(range(len(cig_train)))
    random.Random(seed).shuffle(order)
    n_val = round(val_frac * len(cig_train))
    val_set = {cig_train[i] for i in order[:n_val]}
    parts = {
        "train": [(p, True) for p in cig_train if p not in val_set]
        + [(p, False) for p in sorted((SMOKER / "Training").glob("notsmoking_*.jpg"))],
        "val": [(p, True) for p in cig_train if p in val_set]
        + [(p, False) for p in sorted((SMOKER / "Validation").glob("notsmoking_*.jpg"))],
        "test": [(p, True) for p in sorted((CIGDET / "test").glob("*.jpg"))],
    }
    counts = {}
    for split, items in parts.items():
        (YOLO_DIR / "images" / split).mkdir(parents=True)
        (YOLO_DIR / "labels" / split).mkdir(parents=True)
        for src, labelled in items:
            name = ("cig_" if labelled else "bg_") + src.name
            (YOLO_DIR / "images" / split / name).symlink_to(src.resolve())
            if labelled:
                shutil.copyfile(src.with_suffix(".txt"), YOLO_DIR / "labels" / split / Path(name).with_suffix(".txt"))
        counts[split] = {"labelled": sum(lab for _, lab in items), "background": sum(not lab for _, lab in items)}
    yaml = YOLO_DIR / "data.yaml"
    yaml.write_text(f"path: {YOLO_DIR}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                    "names:\n  0: cigarette\n")
    return yaml, counts


def train(yaml: Path, epochs: int, imgsz: int, batch: int, device: str, workers: int, patience: int) -> tuple[Path, str]:
    """Fine-tune from the COCO YOLO11n checkpoint; on an MPS failure retry on CPU. Returns (run dir, device used)."""
    from ultralytics import YOLO

    for dev in ([device, "cpu"] if device != "cpu" else ["cpu"]):
        shutil.rmtree(RUNS / RUN_NAME, ignore_errors=True)  # results.csv would otherwise be appended to
        try:
            model = YOLO(str(COCO_WEIGHTS))
            model.train(data=str(yaml), epochs=epochs, imgsz=imgsz, batch=batch, device=dev, workers=workers,
                        patience=patience, project=str(RUNS), name=RUN_NAME, exist_ok=True, seed=config.SEED,
                        deterministic=True, cache=False, plots=True, verbose=False)
            return RUNS / RUN_NAME, dev
        except RuntimeError as e:  # MPS kernels occasionally fail; CPU is the documented fallback
            if dev == "cpu":
                raise
            print(f"[train] {dev} failed ({e}); retrying on cpu", flush=True)
    raise RuntimeError("unreachable")


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix between boxes a[N,4] and b[M,4] (xyxy)."""
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=2)
    area = lambda x: np.prod(x[:, 2:] - x[:, :2], axis=1)  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def _gt_boxes(img: Path, w: int, h: int) -> np.ndarray:
    rows = [list(map(float, ln.split()[1:5])) for ln in img.with_suffix(".txt").read_text().splitlines() if ln.strip()]
    if not rows:
        return np.zeros((0, 4), np.float32)
    xywh = np.array(rows, np.float32) * [w, h, w, h]
    return np.concatenate([xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2], axis=1)


def predict_dir(model, paths: list[Path], imgsz: int, device: str, conf: float = 0.001) -> list[dict]:
    """Predictions per image: {"path", "boxes"[N,4] xyxy px, "conf"[N], "size"(w, h)}."""
    out = []
    for i in range(0, len(paths), 32):
        chunk = paths[i:i + 32]
        res = model.predict([str(p) for p in chunk], imgsz=imgsz, conf=conf, device=device, verbose=False)
        for p, r in zip(chunk, res):
            h, w = r.orig_shape
            out.append({"path": p, "boxes": r.boxes.xyxy.cpu().numpy(), "conf": r.boxes.conf.cpu().numpy(),
                        "size": (w, h)})
    return out


def match_detections(preds: list[dict]) -> tuple[np.ndarray, np.ndarray, int]:
    """Greedy IoU>=0.5 matching per image. Returns (confidences, is_tp flags, number of GT boxes)."""
    confs, tps, n_gt = [], [], 0
    for pr in preds:
        gt = _gt_boxes(pr["path"], *pr["size"])
        n_gt += len(gt)
        order = np.argsort(-pr["conf"])
        used = np.zeros(len(gt), bool)
        iou = _iou(pr["boxes"][order], gt) if len(gt) and len(order) else np.zeros((len(order), len(gt)))
        for k, j in enumerate(order):
            hit = False
            if len(gt):
                cand = np.where(~used & (iou[k] >= MATCH_IOU))[0]
                if len(cand):
                    used[cand[np.argmax(iou[k, cand])]] = True
                    hit = True
            confs.append(float(pr["conf"][j]))
            tps.append(hit)
    return np.asarray(confs), np.asarray(tps, bool), n_gt


def pr_curve(confs: np.ndarray, tps: np.ndarray, n_gt: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = np.argsort(-confs)
    tp = np.cumsum(tps[order])
    fp = np.cumsum(~tps[order])
    return tp / max(n_gt, 1), tp / np.maximum(tp + fp, 1), confs[order]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % Wilson score interval for a proportion k/n."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def image_rate(preds: list[dict], conf: float) -> dict:
    """Share of images with at least one detection >= conf (+ Wilson CI)."""
    k = sum(bool((p["conf"] >= conf).any()) for p in preds)
    lo, hi = wilson(k, len(preds))
    return {"conf": conf, "images": len(preds), "with_detection": k, "rate": k / max(len(preds), 1),
            "ci95": [lo, hi]}


def _md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def evaluate(yaml: Path, imgsz: int, device: str) -> dict:
    from ultralytics import YOLO

    model = YOLO(str(CIG_WEIGHTS))
    v = model.val(data=str(yaml), split="test", imgsz=imgsz, batch=32, device=device, plots=False,
                  project=str(RUNS), name="test_eval", exist_ok=True, verbose=False)
    ultra = {"precision": float(v.box.mp), "recall": float(v.box.mr), "mAP50": float(v.box.map50),
             "mAP50_95": float(v.box.map)}

    test_imgs = sorted((CIGDET / "test").glob("*.jpg"))
    preds = predict_dir(model, test_imgs, imgsz, device)
    confs, tps, n_gt = match_detections(preds)
    keep = confs >= OP_CONF
    tp, fp = int(tps[keep].sum()), int((~tps[keep]).sum())
    op = {"conf": OP_CONF, "iou": MATCH_IOU, "tp": tp, "fp": fp, "fn": n_gt - tp,
          "precision": tp / max(tp + fp, 1), "recall": tp / max(n_gt, 1)}
    op["f1"] = 2 * op["precision"] * op["recall"] / max(op["precision"] + op["recall"], 1e-9)
    rec, prec, thr = pr_curve(confs, tps, n_gt)

    neg = predict_dir(model, sorted((SMOKER / "Testing").glob("notsmoking_*.jpg")), imgsz, device)
    pos = predict_dir(model, sorted((SMOKER / "Testing").glob("smoking_*.jpg")), imgsz, device)
    cig_hashes = {_md5(p) for p in test_imgs}
    overlap = sum(_md5(p["path"]) in cig_hashes for p in pos)
    worst = sorted(((float(p["conf"].max()) if len(p["conf"]) else 0.0, p["path"].name) for p in neg), reverse=True)

    return {
        "cigdet_test": {"images": len(test_imgs), "boxes": n_gt, "ultralytics": ultra, "at_conf_0.25": op},
        "smoker_notsmoking_testing_fp": {**image_rate(neg, OP_CONF), "at_conf_0.5": image_rate(neg, 0.5),
                                         "top_false_alarms": [{"image": n, "conf": round(c, 3)}
                                                              for c, n in worst[:5]]},
        "smoker_smoking_testing_detection_info_only": {
            **image_rate(pos, OP_CONF), "identical_to_cigdet_test": overlap,
            "note": "NOT a clean test: these photos are the source of CigDet test (byte-identical files)"},
        "_pr": {"recall": rec.tolist(), "precision": prec.tolist(), "conf": thr.tolist()},
    }


def read_results_csv(run_dir: Path) -> dict[str, np.ndarray]:
    with open(run_dir / "results.csv") as f:
        rows = list(csv.DictReader(f))
    return {k.strip(): np.array([float(r[k]) for r in rows]) for k in rows[0]}


def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.tick_params(colors=MUTED, labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c3c2b7")


def plot_curves(hist: dict, pr: dict, best_epoch: int, op: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep = hist["epoch"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), facecolor=SURFACE)
    ax = axes[0]
    for k, (name, key) in enumerate([("box", "box_loss"), ("cls", "cls_loss"), ("dfl", "dfl_loss")]):
        ax.plot(ep, hist[f"train/{key}"], color=SERIES[k], lw=2, label=f"{name}, навчання")
        ax.plot(ep, hist[f"val/{key}"], color=SERIES[k], lw=2, ls="--", label=f"{name}, валідація")
    ax.set_yscale("log")  # early validation cls loss spikes by orders of magnitude
    _style(ax, "Функції втрат (лог. шкала)", "епоха", "втрата")
    ax.legend(fontsize=7, frameon=False, ncol=2, labelcolor=INK2, loc="upper right")

    ax = axes[1]
    for k, (name, key) in enumerate([("точність (P)", "metrics/precision(B)"), ("повнота (R)", "metrics/recall(B)"),
                                     ("mAP50", "metrics/mAP50(B)"), ("mAP50-95", "metrics/mAP50-95(B)")]):
        ax.plot(ep, hist[key], color=SERIES[k], lw=2, label=name)
    ax.axvline(best_epoch, color=MUTED, lw=1, ls=":")
    ax.text(best_epoch, 0.97, f"найкраща епоха {best_epoch} ", color=INK2, fontsize=8, ha="right", va="top")
    ax.set_ylim(0, 1)
    _style(ax, "Метрики на валідації", "епоха", "значення")
    ax.legend(fontsize=7, frameon=False, labelcolor=INK2, loc="upper left")

    ax = axes[2]
    ax.plot(pr["recall"], pr["precision"], color=SERIES[0], lw=2)
    ax.plot([op["recall"]], [op["precision"]], "o", ms=8, color=SERIES[1], mec=SURFACE, mew=2)
    ax.annotate(f"поріг {_num(op['conf'], 2)}: P = {_num(op['precision'], 2)}, R = {_num(op['recall'], 2)}",
                (op["recall"], op["precision"]), xytext=(-10, -22), textcoords="offset points", ha="right",
                fontsize=8, color=INK2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    _style(ax, "Точність–повнота, тест CigDet", "повнота", "точність")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def _pct(x: float) -> str:
    return f"{100 * x:.1f}".replace(".", ",") + " %"


def _num(x: float, nd: int = 3) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def write_report(m: dict, path: Path) -> None:
    t, op = m["cigdet_test"]["ultralytics"], m["cigdet_test"]["at_conf_0.25"]
    fp, fp5 = m["smoker_notsmoking_testing_fp"], m["smoker_notsmoking_testing_fp"]["at_conf_0.5"]
    det = m["smoker_smoking_testing_detection_info_only"]
    d, tr = m["dataset"], m["training"]
    lines = [
        "# Детектор сигарети (YOLO11n)",
        "",
        f"Донавчання YOLO11n (COCO) на CigDet: {d['train']['labelled']} зображень із розміткою + "
        f"{d['train']['background']} фонових (не курять: пиття, інгалятор, телефон, кашель — Smoker Detection, "
        f"Training). Валідація: {d['val']['labelled']} зображень CigDet (15 % train, seed {config.SEED}) + "
        f"{d['val']['background']} фонових (Smoker Detection, Validation). imgsz {tr['imgsz']}, batch {tr['batch']}, "
        f"пристрій {tr['device']}, епох виконано {tr['epochs_run']} (найкраща {tr['best_epoch']}), "
        f"час {tr['minutes']:.0f} хв. Найкраща епоха — за mAP50-95 на валідації (як best.pt в Ultralytics).",
        "",
    ]
    if len(m.get("candidate_runs", [])) > 1:
        runs = "; ".join(f"{c['epochs_max']} епох — mAP50-95 {_num(c['val_at_best']['mAP50-95'])} "
                         f"(mAP50 {_num(c['val_at_best']['mAP50'])})" for c in m["candidate_runs"])
        lines += [f"Вибір між прогонами лише за валідацією (mAP50-95): {runs}. Обрано прогін "
                  f"{tr['epochs_max']} епох.", ""]
    lines += [
        "## Тест CigDet",
        "",
        f"{m['cigdet_test']['images']} зображень, {m['cigdet_test']['boxes']} рамок.",
        "",
        "| Метрика | Значення |",
        "|---|---|",
        f"| Точність P (Ultralytics, поріг max-F1) | {_num(t['precision'])} |",
        f"| Повнота R (Ultralytics, поріг max-F1) | {_num(t['recall'])} |",
        f"| mAP50 | {_num(t['mAP50'])} |",
        f"| mAP50-95 | {_num(t['mAP50_95'])} |",
        f"| P / R / F1 при порозі {_num(op['conf'], 2)} (IoU ≥ {_num(op['iou'], 1)}) | {_num(op['precision'])} / "
        f"{_num(op['recall'])} / {_num(op['f1'])} |",
        "",
        "## Хибні спрацювання на «не курять» (Smoker Detection, Testing)",
        "",
        f"Частка зображень, де детектор бачить сигарету: при порозі 0,25 — **{_pct(fp['rate'])}** "
        f"({fp['with_detection']} з {fp['images']}; 95 % ДІ {_pct(fp['ci95'][0])}–{_pct(fp['ci95'][1])}); "
        f"при порозі 0,5 — {_pct(fp5['rate'])} ({fp5['with_detection']} з {fp5['images']}).",
        "",
        "## Лише для довідки: «курять» (Smoker Detection, Testing)",
        "",
        f"Частка зображень зі знайденою сигаретою (поріг 0,25): {_pct(det['rate'])} ({det['with_detection']} з "
        f"{det['images']}). **Це не чистий тест:** {det['identical_to_cigdet_test']} з {det['images']} файлів "
        "побайтно збігаються з тестом CigDet (CigDet зібрано з цих фото), тож число лише дублює повноту на тесті "
        "CigDet для рівня «зображення».",
        "",
        "Криві навчання та крива точність–повнота: `detector_curves.png`. Ваги: "
        "`models_cache/detector/cigarette_yolo11n.pt`.",
        "",
    ]
    path.write_text("\n".join(lines))


def run_summary(run_dir: Path) -> dict:
    """Training settings and the validation metrics of the best epoch (max val mAP50-95, as Ultralytics' best.pt)."""
    import yaml

    hist = read_results_csv(run_dir)
    args = yaml.safe_load((run_dir / "args.yaml").read_text())
    best = int(np.argmax(hist["metrics/mAP50-95(B)"]))
    return {"run": run_dir.name, "imgsz": args["imgsz"], "batch": args["batch"], "device": str(args["device"]),
            "epochs_max": args["epochs"], "epochs_run": len(hist["epoch"]), "best_epoch": int(hist["epoch"][best]),
            "minutes": round(float(hist["time"][-1]) / 60, 1),
            "val_at_best": {k: float(hist[f"metrics/{k}(B)"][best]) for k in ("precision", "recall", "mAP50", "mAP50-95")}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="mps" if config.device().type == "mps" else "cpu")
    ap.add_argument("--skip-train", action="store_true", help="only evaluate the saved weights")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    yaml, counts = build_dataset()
    print(f"[data] {counts}", flush=True)
    run_dir, dev = RUNS / RUN_NAME, args.device
    if not args.skip_train:
        run_dir, dev = train(yaml, args.epochs, args.imgsz, args.batch, args.device, args.workers, args.patience)
        CIG_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(run_dir / "weights" / "best.pt", CIG_WEIGHTS)

    summary = run_summary(run_dir)
    m = evaluate(yaml, summary["imgsz"], dev)
    pr = m.pop("_pr")
    m["dataset"] = counts
    m["training"] = summary
    # other kept runs (e.g. a longer schedule), compared on validation only
    m["candidate_runs"] = [run_summary(d) for d in sorted(RUNS.glob(f"{RUN_NAME}*")) if (d / "results.csv").exists()]
    (OUT / "metrics.json").write_text(json.dumps(m, indent=2, ensure_ascii=False))
    plot_curves(read_results_csv(run_dir), pr, summary["best_epoch"], m["cigdet_test"]["at_conf_0.25"],
                OUT / "detector_curves.png")
    write_report(m, OUT / "detector.md")
    print(json.dumps(m, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
