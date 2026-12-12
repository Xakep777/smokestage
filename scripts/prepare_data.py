"""Extract the Kinetics class tars, drop duplicates and broken clips, build data/clips.csv with honest splits.

Split rule (prevents leakage from Kinetics-400 pretraining of the video backbones):
  * val / test take ONLY clips whose YouTube id is not in the Kinetics-400 train set;
  * the split is done by YouTube id, so one source video never lands in two splits;
  * train takes everything else (seeing a K400-train clip again while fine-tuning is not leakage).
HMDB51 (external test) clips are listed too, with split = "hmdb_test".
"""
import argparse
import csv
import random
import re
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smokestage import config  # noqa: E402

TARS = config.RAW / "kinetics" / "tars"
ANN = config.RAW / "kinetics" / "annotations"
NAME_RE = re.compile(r"^(?P<yt>.{11})_(?P<s>\d{6})_(?P<e>\d{6})\.mp4$")
HMDB_CLASS = {"smoke": "smoking", "drink": "drinking", "eat": "eating"}  # other HMDB classes are "other"

MIN_FPS = 12.0
MIN_SECONDS = 5.0


def safe_extract_mp4(tar_path: Path, dest: Path) -> list[Path]:
    """Extract only plain .mp4 members, flattening any folder prefix (archives are untrusted data)."""
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    with tarfile.open(tar_path, "r:gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            name = Path(m.name).name
            if not NAME_RE.match(name):
                continue
            target = dest / name
            if not target.exists() or target.stat().st_size != m.size:
                f = tf.extractfile(m)
                target.write_bytes(f.read())
            out.append(target)
    return out


def probe(path: Path) -> tuple[float, int, float, int, int]:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    ok, _ = cap.read()
    cap.release()
    if not ok:
        return 0.0, 0, 0.0, 0, 0
    return fps, n, (n / fps if fps > 0 else 0.0), w, h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-per-class", type=int, default=60)
    ap.add_argument("--test-per-class", type=int, default=120)
    ap.add_argument("--train-per-class", type=int, default=500)
    args = ap.parse_args()
    rng = random.Random(config.SEED)

    k400_train = set()
    with open(ANN / "k400_train.csv") as f:
        for r in csv.DictReader(f):
            k400_train.add(r["youtube_id"])

    # 1) extract and deduplicate (overlapping segments of one YouTube id in K600 and K700 -> keep one copy)
    clips = {}
    by_yt = defaultdict(list)
    for kin_class, cls in config.KINETICS_TO_CLASS.items():
        safe = kin_class.replace(" ", "_")
        for src in ("k700", "k600"):
            for split in ("train", "val"):
                tar = TARS / f"{src}_{split}_{safe}.tar.gz"
                if not tar.exists():
                    print("missing", tar)
                    continue
                for p in safe_extract_mp4(tar, config.VIDEOS / "kinetics" / safe):
                    m = NAME_RE.match(p.name)
                    s, e = int(m["s"]), int(m["e"])
                    # the same YouTube segment can appear in K600 and K700 shifted by 1-2 s: keep one copy
                    dup = next((k for k in by_yt[m["yt"]] if k[1] < e and s < k[2]), None)
                    if dup is not None:
                        if clips[dup]["kinetics_class"] != kin_class:
                            clips[dup]["conflict"] = True
                        continue
                    key = (m["yt"], s, e)
                    by_yt[m["yt"]].append(key)
                    clips.setdefault(key, {
                        "clip_id": p.stem, "path": str(p.relative_to(config.ROOT)), "dataset": "kinetics",
                        "kinetics_class": kin_class, "label": cls, "youtube_id": m["yt"],
                        "source": f"{src}_{split}", "in_k400_train": int(m["yt"] in k400_train),
                    })
        print(f"extracted {kin_class}", flush=True)

    rows = [c for c in clips.values() if not c.get("conflict")]
    print("distinct clips:", len(rows), "label conflicts dropped:", len(clips) - len(rows))

    # 2) probe and filter
    kept = []
    drop = Counter()
    for i, r in enumerate(rows):
        fps, n, dur, w, h = probe(config.ROOT / r["path"])
        r.update(fps=round(fps, 3), n_frames=n, duration=round(dur, 2), width=w, height=h)
        if fps < MIN_FPS:
            drop["low_fps_or_unreadable"] += 1
        elif dur < MIN_SECONDS:
            drop["too_short"] += 1
        else:
            kept.append(r)
        if i % 1000 == 0:
            print(f"probed {i}/{len(rows)}", flush=True)
    print("dropped:", dict(drop))

    # 3) split by YouTube id; val/test only from ids unseen in K400 train
    by_class = defaultdict(list)
    for r in kept:
        by_class[r["label"]].append(r)
    for cls, items in by_class.items():
        clean_ids = sorted({r["youtube_id"] for r in items if not r["in_k400_train"]})
        rng.shuffle(clean_ids)
        per_id = defaultdict(list)
        for r in items:
            per_id[r["youtube_id"]].append(r)
        test, val = [], []
        for yt in clean_ids:
            if len(test) < args.test_per_class:
                test.extend(per_id[yt])
            elif len(val) < args.val_per_class:
                val.extend(per_id[yt])
        used = {r["youtube_id"] for r in test + val}
        train = [r for r in items if r["youtube_id"] not in used]
        rng.shuffle(train)
        for r in test:
            r["split"] = "test"
        for r in val:
            r["split"] = "val"
        for j, r in enumerate(train):
            r["split"] = "train" if j < args.train_per_class else "unused"
        print(f"{cls:15s} total {len(items):5d} clean_ids {len(clean_ids):4d} "
              f"train {min(len(train), args.train_per_class)} val {len(val)} test {len(test)}")

    # 4) HMDB51 external test set
    hmdb_root = config.RAW / "hmdb51" / "hmdb51_org"
    hmdb = []
    for d in sorted(hmdb_root.iterdir()) if hmdb_root.exists() else []:
        for p in sorted(d.glob("*.avi")):
            fps, n, dur, w, h = probe(p)
            if fps <= 0:
                continue
            hmdb.append({
                "clip_id": p.stem, "path": str(p.relative_to(config.ROOT)), "dataset": "hmdb51",
                "kinetics_class": "", "label": HMDB_CLASS.get(d.name, "other"), "hmdb_class": d.name,
                "youtube_id": "", "source": "hmdb51", "in_k400_train": 0, "split": "hmdb_test",
                "fps": round(fps, 3), "n_frames": n, "duration": round(dur, 2), "width": w, "height": h,
            })
    print("hmdb51 clips:", len(hmdb), Counter(r["hmdb_class"] for r in hmdb))

    fields = ["clip_id", "path", "dataset", "label", "kinetics_class", "hmdb_class", "youtube_id", "source",
              "in_k400_train", "split", "fps", "n_frames", "duration", "width", "height"]
    with open(config.METADATA_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in sorted(kept, key=lambda r: (r["label"], r["clip_id"])) + hmdb:
            w.writerow(r)
    print("wrote", config.METADATA_CSV)
    print(Counter((r["label"], r["split"]) for r in kept))


if __name__ == "__main__":
    main()
