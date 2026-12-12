"""Run MediaPipe pose/face/hand landmarkers on every clip in data/clips.csv (10 frames per second).

Output: data/cache/pose/<dataset>/<clip_id>.npz (format in smokestage/pose.py). Already finished clips are skipped.
"""
import argparse
import csv
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from smokestage import config, pose  # noqa: E402

_EXTRACTOR = None


def _work(job):
    global _EXTRACTOR
    clip_id, dataset, rel = job
    out = pose.pose_path(clip_id, dataset)
    if out.exists():
        return clip_id, "skip", 0
    if _EXTRACTOR is None:
        _EXTRACTOR = pose.PoseExtractor(use_hands=True)
    try:
        seq = pose.extract_clip(_EXTRACTOR, config.ROOT / rel, sample_fps=10.0)
        pose.save_pose(seq, out)
        return clip_id, "ok", seq.T
    except Exception as e:  # keep going; failures are listed in the log
        return clip_id, f"error {type(e).__name__}: {e}", 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="only the first N clips (for a quick test)")
    ap.add_argument("--splits", default="train,val,test,hmdb_test")
    args = ap.parse_args()
    splits = set(args.splits.split(","))
    with open(config.METADATA_CSV) as f:
        rows = [r for r in csv.DictReader(f) if r["split"] in splits]
    # interleave classes so partial runs stay balanced
    rows.sort(key=lambda r: (r["split"] != "test", hash(r["clip_id"]) % 1000))
    jobs = [(r["clip_id"], r["dataset"], r["path"]) for r in rows]
    if args.limit:
        jobs = jobs[:args.limit]
    t0 = time.time()
    done = errors = frames = 0
    with Pool(args.workers) as pool:
        for k, (clip_id, status, T) in enumerate(pool.imap_unordered(_work, jobs, chunksize=4), 1):
            if status.startswith("error"):
                errors += 1
                print("ERROR", clip_id, status, flush=True)
            elif status == "ok":
                done += 1
                frames += T
            if k % 200 == 0 or k == len(jobs):
                el = time.time() - t0
                print(f"{k}/{len(jobs)} clips, new {done}, errors {errors}, {frames / max(el, 1e-6):.0f} frames/s, "
                      f"elapsed {el / 60:.1f} min", flush=True)
    print("DONE", done, "errors", errors)


if __name__ == "__main__":
    main()
