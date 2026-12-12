"""Object scores in the hand + mouth region for every clip with a pose file.

Per clip: frames at the middle of up to 4 holds (smokestage.stages.analyze_pose), or 3 evenly spaced frames when
the clip has no hold; ROI crops at original resolution; YOLO scores -> data/cache/objects/<dataset>/<clip_id>.json.

    python scripts/extract_objects.py                       # all clips (except split "unused") with a pose file
    python scripts/extract_objects.py --limit 20 --print 3  # quick test
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smokestage import config  # noqa: E402  (sets offline caches before ultralytics)
from smokestage import common, detect  # noqa: E402
from smokestage import pose as P  # noqa: E402

CHUNK = 32  # clips prepared in parallel threads, then scored in one batched detector pass


def stage_analyzer():
    """smokestage.stages.analyze_pose, or None while module A is not importable (then: evenly spaced frames)."""
    try:
        from smokestage.stages import analyze_pose
    except ImportError as e:
        print(f"[objects] WARNING: smokestage.stages not importable ({e}); using evenly spaced frames", flush=True)
        return None
    return analyze_pose


def is_done(path: Path, analyzer) -> bool:
    """An existing JSON is kept unless it was made without stages and the stage module is now available."""
    if not path.exists():
        return False
    try:
        rec = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return analyzer is None or rec.get("n_holds") is not None


def write_json(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, ensure_ascii=False))
    tmp.replace(path)


def prepare(row: dict, analyzer) -> tuple[dict, list | None, list | None, int | None, str | None]:
    """Load pose, find holds, decode and crop the frames (runs in a worker thread)."""
    try:
        seq = P.load_pose(P.pose_path(row["clip_id"], row["dataset"]))
        res = analyzer(seq)[1] if analyzer is not None else None
        n_holds = None if res is None else sum(c.get("hold") is not None for c in res.cycles)
        meta, crops = detect.clip_crops(config.ROOT / row["path"], seq, res)
        return row, meta, crops, n_holds, None
    except Exception as e:  # one broken clip must not stop the whole extraction
        return row, None, None, None, f"{type(e).__name__}: {e}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["kinetics", "hmdb51"], default=None)
    ap.add_argument("--splits", nargs="*", default=["train", "val", "test", "hmdb_test"])
    ap.add_argument("--clips", nargs="*", default=None, help="only these clip ids")
    ap.add_argument("--limit", type=int, default=None, help="at most this many clips (after filtering)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default=None)
    ap.add_argument("--print", type=int, default=0, dest="n_print", help="print this many JSON records")
    args = ap.parse_args()

    analyzer = stage_analyzer()
    rows = common.load_clips(tuple(args.splits), args.dataset)
    if args.clips:
        wanted = set(args.clips)
        rows = [r for r in rows if r["clip_id"] in wanted]
    with_pose = [r for r in rows if P.pose_path(r["clip_id"], r["dataset"]).exists()]
    todo = [r for r in with_pose
            if args.overwrite or not is_done(detect.objects_path(r["clip_id"], r["dataset"]), analyzer)]
    if args.limit is not None:
        todo = todo[:args.limit]
    print(f"[objects] clips {len(rows)}, with pose {len(with_pose)}, to process {len(todo)}", flush=True)
    if not todo:
        return

    detector = detect.ObjectDetector(device=args.device)
    t0, n_ok, errors, printed = time.time(), 0, [], 0
    with ThreadPoolExecutor(args.threads) as pool:
        for s in range(0, len(todo), CHUNK):
            prepared = list(pool.map(lambda r: prepare(r, analyzer), todo[s:s + CHUNK]))
            good = [p for p in prepared if p[4] is None]
            errors += [(p[0]["clip_id"], p[4]) for p in prepared if p[4] is not None]
            scores = detector.scores([c for p in good for c in p[2]])
            k = 0
            for row, meta, crops, n_holds, _ in good:
                rec = {"clip_id": row["clip_id"], "n_holds": n_holds,
                       **detect.summarize(meta, scores[k:k + len(crops)])}
                k += len(crops)
                write_json(detect.objects_path(row["clip_id"], row["dataset"]), rec)
                n_ok += 1
                if printed < args.n_print:
                    print(json.dumps(rec, indent=1, ensure_ascii=False), flush=True)
                    printed += 1
            done = s + len(prepared)
            rate = done / max(time.time() - t0, 1e-6)
            print(f"[objects] {done}/{len(todo)}  {rate:.1f} clips/s  ETA {(len(todo) - done) / rate / 60:.1f} min",
                  flush=True)
    for cid, err in errors[:20]:
        print(f"[objects] ERROR {cid}: {err}", flush=True)
    print(f"[objects] done: {n_ok} written, {len(errors)} errors, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
