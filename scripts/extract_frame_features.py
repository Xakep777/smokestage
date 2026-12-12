"""ResNet-50 features (full frame + hand/mouth ROI) at 5 frames/s for every clip in data/clips.csv.

Output: data/cache/frames/<dataset>/<clip_id>.npz (format in smokestage/frame_features.py) and
data/cache/frames/neutral.npz. Frames are decoded with the longer side <= frame_features.MAX_SIDE, exactly as for
an uploaded video in the web app. Finished clips are skipped, except clips decoded with another MAX_SIDE and clips
that were extracted with the fallback ROI because their pose file did not exist yet and now does (disable with
--no-refresh).
Decoding/cropping runs in DataLoader workers (CPU), the ResNet runs on MPS in fp32.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from smokestage import common, config  # noqa: E402,F401  (config first: sets TORCH_HOME)
from smokestage import frame_features as F  # noqa: E402
from smokestage import pose as P  # noqa: E402


def needs_work(row: dict, refresh: bool) -> bool:
    out = F.frames_path(row["clip_id"], row["dataset"])
    if not out.exists():
        return True
    try:
        with np.load(out) as z:
            if "max_side" not in z.files or int(z["max_side"]) != F.MAX_SIDE:
                return True  # decoded at another frame size than the web app uses
            if not refresh or not P.pose_path(row["clip_id"], row["dataset"]).exists():
                return False
            return not bool(z["has_pose"])
    except Exception:
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="train,val,test,hmdb_test")
    ap.add_argument("--limit", type=int, default=0, help="at most N clips per split (class-balanced), for tests")
    ap.add_argument("--workers", type=int, default=2, help="DataLoader worker processes for decoding")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--no-refresh", action="store_true")
    args = ap.parse_args()

    from torch.utils.data import DataLoader

    rows = []
    for split in args.splits.split(","):
        rows += F.balanced(common.load_clips((split,)), args.limit)
    todo = [r for r in rows if needs_work(r, not args.no_refresh)]
    # clips whose pose already exists first: the rest may get their pose file while this runs
    todo.sort(key=lambda r: not P.pose_path(r["clip_id"], r["dataset"]).exists())
    print(f"{len(rows)} clips selected, {len(todo)} to extract", flush=True)

    encoder = F.FrameEncoder(batch_size=args.batch_size)
    F.neutral_features(encoder)
    if not todo:
        return
    jobs = []
    for r in todo:
        pf = P.pose_path(r["clip_id"], r["dataset"])
        jobs.append((r["clip_id"], r["dataset"], str(config.ROOT / r["path"]), str(pf) if pf.exists() else None))
    est_frames = {r["clip_id"]: r["duration"] * F.SAMPLE_FPS for r in todo}
    remaining = sum(est_frames.values())
    loader = DataLoader(F.ClipDataset(jobs), batch_size=None, shuffle=False, num_workers=args.workers,
                        collate_fn=F.identity_collate, prefetch_factor=2 if args.workers else None)
    t0 = time.time()
    done = errors = frames = fallback = 0
    for k, prep in enumerate(loader, 1):
        remaining -= est_frames[prep["clip_id"]]
        if prep["error"]:
            errors += 1
            print("ERROR", prep["clip_id"], prep["error"], flush=True)
            continue
        feats = F.encode_clip(prep, encoder)
        F.save_features(feats, F.frames_path(prep["clip_id"], prep["dataset"]))
        done += 1
        frames += len(feats["times"])
        fallback += int(not feats["has_pose"])
        if k % 25 == 0 or k == len(jobs):
            el = time.time() - t0
            fps = frames / max(el, 1e-6)
            print(f"{k}/{len(jobs)} clips, ok {done} (no pose {fallback}), errors {errors}, {fps:.1f} frames/s "
                  f"({2 * fps:.0f} img/s), {done / max(el, 1e-6):.2f} clips/s, elapsed {el / 60:.1f} min, "
                  f"ETA {max(remaining, 0) / max(fps, 1e-6) / 60:.0f} min", flush=True)
    print("DONE", done, "errors", errors, flush=True)


if __name__ == "__main__":
    main()
