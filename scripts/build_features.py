"""Build data/cache/features.csv: stage features (smokestage.features.FEATURES) + quality columns per clip.

Uses every clip of the chosen splits that already has a pose cache; object scores are taken from
data/cache/objects/ when present (otherwise obj_* = NaN).

    python scripts/build_features.py                      # train, val, test, hmdb_test
    python scripts/build_features.py --limit 40 --out /tmp/f.csv
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from smokestage import config  # noqa: E402,F401
import pandas as pd  # noqa: E402

from smokestage import common, pose  # noqa: E402
from smokestage.features import FEATURES, FEATURES_CSV, QUALITY_COLS, features_for_clip  # noqa: E402


def _work(job: tuple[str, str]):
    clip_id, dataset = job
    try:
        return clip_id, features_for_clip(clip_id, dataset), None
    except Exception as e:  # one broken cache must not stop the whole build
        return clip_id, None, f"{type(e).__name__}: {e}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test", "hmdb_test"])
    ap.add_argument("--limit", type=int, default=0, help="only the first N clips with a pose cache")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=FEATURES_CSV)
    args = ap.parse_args()

    clips = common.load_clips(tuple(args.splits))
    jobs = [(c["clip_id"], c["dataset"]) for c in clips if pose.pose_path(c["clip_id"], c["dataset"]).exists()]
    print(f"{len(jobs)} of {len(clips)} clips have a pose cache")
    if args.limit:
        jobs = jobs[:args.limit]
    t0 = time.time()
    rows, errors = [], []
    with ProcessPoolExecutor(max_workers=max(args.workers, 1)) as ex:
        for k, (clip_id, feats, err) in enumerate(ex.map(_work, jobs, chunksize=8), 1):
            if feats is None:
                errors.append((clip_id, err))
            else:
                rows.append({"clip_id": clip_id, **feats})
            if k % 500 == 0:
                print(f"{k}/{len(jobs)} clips, {time.time() - t0:.0f} s", flush=True)
    df = pd.DataFrame(rows, columns=["clip_id"] + FEATURES + QUALITY_COLS)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False, float_format="%.6g")
    print(f"wrote {len(df)} rows to {args.out} in {time.time() - t0:.0f} s; errors: {len(errors)}")
    for clip_id, err in errors[:10]:
        print(f"  {clip_id}: {err}")


if __name__ == "__main__":
    main()
