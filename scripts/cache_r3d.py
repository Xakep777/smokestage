"""Build the R(2+1)D frame cache data/cache/r3d/<dataset>/<clip_id>.npz (format in smokestage/models/r2plus1d.py).

16 frames over stages.main_window(res, duration, 6.4) of each clip. The window needs the gesture stages, so clips
whose pose file does not exist yet are skipped (run again later). An existing file is kept while its stored window
still matches the current stage segmentation (re-running after the stage parameters change rebuilds only the
clips whose window moved); --overwrite rebuilds everything.

    python scripts/cache_r3d.py [--workers 4] [--limit N] [--splits train,val,test,hmdb_test] [--overwrite]
"""
import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from smokestage import common, config, pose, stages  # noqa: E402

import numpy as np  # noqa: E402

from smokestage.models import r2plus1d as R  # noqa: E402
from train_stgcn import balanced_subset  # noqa: E402


def _work(job):
    clip_id, dataset, rel, duration, overwrite = job
    pose_file = pose.pose_path(clip_id, dataset)
    if not pose_file.exists():
        return clip_id, "no_pose"
    out = R.r3d_path(clip_id, dataset)
    try:
        _, res = stages.analyze_pose(pose.load_pose(pose_file))
        window = stages.main_window(res, duration, R.WINDOW)
        if out.exists() and not overwrite:
            with np.load(out) as z:
                if "window" in z and np.allclose(z["window"], window, atol=0.05):
                    return clip_id, "skip"
        R.save_r3d(R.build_r3d_frames(config.ROOT / rel, duration=duration, window=window), out)
        return clip_id, "ok"
    except Exception as e:  # keep going; failures are listed in the log
        return clip_id, f"error {type(e).__name__}: {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="at most N clips per split (quick test)")
    ap.add_argument("--splits", default="train,val,test,hmdb_test")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    rows = []
    for split in args.splits.split(","):
        part = common.load_clips((split,))
        if args.limit:
            part = balanced_subset([r for r in part if pose.pose_path(r["clip_id"], r["dataset"]).exists()],
                                   args.limit, seed=0)
        rows += part
    jobs = [(r["clip_id"], r["dataset"], r["path"], r["duration"], args.overwrite) for r in rows]
    counts: dict[str, int] = {}
    t0 = time.time()
    with Pool(args.workers) as pool:
        for k, (clip_id, status) in enumerate(pool.imap_unordered(_work, jobs, chunksize=4), 1):
            key = "error" if status.startswith("error") else status
            counts[key] = counts.get(key, 0) + 1
            if key == "error":
                print("ERROR", clip_id, status, flush=True)
            if k % 200 == 0 or k == len(jobs):
                el = time.time() - t0
                print(f"{k}/{len(jobs)} {counts}  {el / 60:.1f} min, "
                      f"{el / max(counts.get('ok', 0), 1):.2f} s wall per built clip", flush=True)
    print("DONE", counts)


if __name__ == "__main__":
    main()
