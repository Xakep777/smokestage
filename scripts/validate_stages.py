"""Validate and tune the gesture-stage segmentation on EatSense.

Steps (run all by default, or pick with --steps):
  extract   MediaPipe on the 5 RGB EatSense videos at the native 15 fps -> data/cache/pose/eatsense/<video>.npz
  official  EatSense official 2D poses (HigherHRNet), wrist-head distance / shoulder width; tune on ~100 videos,
            report on ~35 held-out videos
  pipeline  our full pipeline (MediaPipe, mouth-hand distance / head width) on the 5 RGB videos, poses subsampled
            to 10 fps like Kinetics; leave-one-video-out tuning; final parameters -> stage_params.json
Reports: outputs/results/stages/stages_eatsense.json and stages_eatsense.md (+ stage_params.json).
Frame labels: move hand towards mouth -> raise, eat it / drink -> hold, move hand away from mouth -> lower,
everything else -> rest; our exhale counts as rest.
"""
import argparse
import datetime
import hashlib
import itertools
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from smokestage import config, geometry, pose  # noqa: E402
from smokestage.signals import compute_signals, runs, signals_from_xy  # noqa: E402
from smokestage.stages import CODE, PARAMS_JSON, StageParams, segment  # noqa: E402

RGB_VIDEOS = ["20210620_150313", "20210804_145925", "20210923_161107", "20210923_163801", "20211029_144948"]
EATSENSE_FPS = 15.0
KINETICS_FPS = 10.0
CHUNK = 300                 # frames per landmarker session (keeps memory bounded on long videos)
ES = config.DATA / "eatsense_x"
OUT = config.RESULTS / "stages"
ACTION_TO_STAGE = {"move hand towards mouth": "raise", "eat it": "hold", "drink": "hold",
                   "move hand away from mouth": "lower"}
EVAL = ("raise", "hold", "lower")
TEST_FRAC = 0.26            # share of official-pose videos held out for testing (by video-id hash)
MAX_RESID_PX = 2.0          # official 2D poses must match the projected True3D poses this well
OFFICIAL_GRID_1 = {"near_thr": [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9],
                   "speed_frac": [0.05, 0.1, 0.2, 0.3], "min_raise_amp": [0.1, 0.2, 0.3]}
OFFICIAL_GRID_2 = {"hold_max_speed": [0.0, 0.5, 0.8, 1.2], "min_hold": [0.0, 0.1, 0.2], "merge_gap": [0.1, 0.3],
                   "max_raise": [1.5, 2.5], "peak_drop": [0.03, 0.08]}
PIPELINE_GRID = {"near_thr": [0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4], "hold_max_speed": [0.0, 1.5, 2.0, 3.0],
                 "speed_frac": [0.1, 0.2, 0.3], "min_raise_amp": [0.2, 0.4], "min_hold": [0.0, 0.1, 0.2],
                 "merge_gap": [0.2, 0.4], "peak_drop": [0.05, 0.1]}


# ---------------------------------------------------------------- MediaPipe on the RGB videos

def rgb_video_path(video: str) -> Path:
    return config.RAW / "eatsense" / "videos" / f"{video}_deepfaked.mp4"


def _extract_one(video: str) -> tuple[str, int]:
    """Stream the video through PoseExtractor in chunks and save one PoseSeq (all frames, 15 fps)."""
    out = pose.pose_path(video, "eatsense")
    if out.exists():
        return video, -1
    ext = pose.PoseExtractor(use_hands=True)
    cap = cv2.VideoCapture(str(rgb_video_path(video)))
    fps = cap.get(cv2.CAP_PROP_FPS) or EATSENSE_FPS
    parts, frames, times, i = [], [], [], 0
    meta = None

    def flush():
        parts.append(ext.run(frames, np.asarray(times, np.float32), meta, fps))
        if len(parts) % 10 == 0:
            print(f"  {video}: {i} frames", flush=True)
        frames.clear()
        times.clear()

    while True:
        ok, fr = cap.read()
        if not ok:
            break
        h, w = fr.shape[:2]
        s = 640 / max(h, w)
        if s < 1.0:
            fr = cv2.resize(fr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        if meta is None:
            meta = {"src_fps": float(fps), "n_src_frames": 0, "width": fr.shape[1], "height": fr.shape[0]}
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        times.append(i / fps)
        i += 1
        if len(frames) == CHUNK:
            flush()
    cap.release()
    if frames:
        flush()
    cat = lambda name: np.concatenate([getattr(p, name) for p in parts])  # noqa: E731
    names = next((p.blend_names for p in parts if any(p.blend_names)), parts[0].blend_names)
    seq = pose.PoseSeq(times=cat("times"), pose=cat("pose"), face=cat("face"), blend=cat("blend"),
                       hands=cat("hands"), blend_names=names, width=meta["width"], height=meta["height"],
                       src_fps=float(fps), sample_fps=float(fps), n_src_frames=i)
    pose.save_pose(seq, out)
    return video, seq.T


def step_extract(workers: int) -> None:
    order = sorted(RGB_VIDEOS, key=lambda v: -int(cv2.VideoCapture(str(rgb_video_path(v))).get(7)))
    with Pool(workers) as pool:
        for video, T in pool.imap_unordered(_extract_one, order):
            print(f"extract {video}: {'cached' if T < 0 else f'{T} frames'}", flush=True)


# ---------------------------------------------------------------- EatSense official poses and labels

def true2d_path(video: str) -> Path:
    for name in (f"{video}.mp4_preds_HigherHRNet.csv", f"{video}_preds_HigherHRNet.csv"):
        if (ES / "True2D" / name).exists():
            return ES / "True2D" / name
    raise FileNotFoundError(video)


def _xy(col: pd.Series) -> np.ndarray:
    """'(x, y)' strings -> [N, 2] float, NaN where missing."""
    parts = col.str.strip("()").str.split(",", expand=True)
    return parts.astype(float).to_numpy() if parts.shape[1] == 2 else np.full((len(col), 2), np.nan)


def load_official(video: str) -> dict:
    """Labels from True3D joined with HigherHRNet 2D poses on the frame index (Imgs == imgName).

    The join is verified by projecting the True3D head (x/z) onto the 2D head x (linear fit, median residual px).
    """
    a = pd.read_csv(ES / "True3D" / f"{video}.csv")
    imgs = a["Imgs"].to_numpy()
    a = a[imgs > np.maximum.accumulate(np.r_[-1, imgs[:-1]])]          # drop out-of-order duplicate rows
    b = pd.read_csv(true2d_path(video)).drop_duplicates("imgName")
    m = a.merge(b, left_on="Imgs", right_on="imgName", how="left", suffixes=("", "_2d"))
    J = {k: _xy(m[k]) for k in ("head", "Left-Wrist", "Right-Wrist", "Left-shoulder", "Right-Shoulder")}
    z = m["head_z"].to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        proj = m["head_x"].to_numpy() / z
    ok = np.isfinite(proj) & np.isfinite(J["head"][:, 0]) & (z > 0)
    A = np.c_[proj[ok], np.ones(ok.sum())]
    resid = float(np.median(np.abs(J["head"][ok, 0] - A @ np.linalg.lstsq(A, J["head"][ok, 0], rcond=None)[0])))
    shoulder = float(np.nanmedian(np.linalg.norm(J["Left-shoulder"] - J["Right-Shoulder"], axis=1)))
    d = np.stack([np.linalg.norm(J[w] - J["head"], axis=1) / shoulder for w in ("Left-Wrist", "Right-Wrist")], 1)
    actions = m["Action"].astype(str).to_numpy()
    gt = np.array([CODE[ACTION_TO_STAGE.get(s, "rest")] for s in actions], np.int8)
    return {"video": video, "frames": m["Imgs"].to_numpy(), "times": m["Imgs"].to_numpy() / EATSENSE_FPS,
            "gt": gt, "actions": actions, "d": d, "head": J["head"],
            "wrists": np.stack([J["Left-Wrist"], J["Right-Wrist"]], 1), "resid_px": resid,
            "matched": float(np.isfinite(J["head"][:, 0]).mean())}


def split_of(video: str) -> str:
    h = int(hashlib.md5(video.encode()).hexdigest(), 16) % 10000 / 10000
    return "test" if h < TEST_FRAC else "tune"


# ---------------------------------------------------------------- metrics

def confusion(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """4 x 4 counts (rest, raise, hold, lower); exhale predictions count as rest; gt < 0 ignored."""
    pred = np.where(pred == CODE["exhale"], 0, pred)
    ok = gt >= 0
    return np.bincount(gt[ok].astype(int) * 4 + pred[ok], minlength=16).reshape(4, 4)


def frame_scores(C: np.ndarray) -> dict:
    out = {"frames": int(C.sum()), "accuracy": float(np.trace(C) / max(C.sum(), 1))}
    for s in EVAL:
        k = CODE[s]
        tp = C[k, k]
        p = tp / max(C[:, k].sum(), 1)
        r = tp / max(C[k, :].sum(), 1)
        out[s] = {"precision": float(p), "recall": float(r), "f1": float(2 * p * r / max(p + r, 1e-12)),
                  "support": int(C[k, :].sum())}
    out["mean_f1"] = float(np.mean([out[s]["f1"] for s in EVAL]))
    return out


def gt_events(gt: np.ndarray, times: np.ndarray, fps: float) -> list[dict]:
    """GT holds with the adjacent raise start / lower end (half-frame boundaries)."""
    h = 0.5 / fps
    out = []
    for a, b in runs(gt == CODE["hold"]):
        ev = {"hold": (times[a] - h, times[b] + h), "raise0": None, "lower1": None}
        if a > 0 and gt[a - 1] == CODE["raise"]:
            r = a - 1
            while r > 0 and gt[r - 1] == CODE["raise"]:
                r -= 1
            ev["raise0"] = times[r] - h
        if b + 1 < len(gt) and gt[b + 1] == CODE["lower"]:
            w = b + 1
            while w + 1 < len(gt) and gt[w + 1] == CODE["lower"]:
                w += 1
            ev["lower1"] = times[w] + h
        out.append(ev)
    return out


def match_events(gt_ev: list[dict], cycles: list[dict]) -> dict:
    """Greedy one-to-one matching of GT and predicted holds by IoU (> 0); boundary errors in seconds."""
    pairs = []
    for i, g in enumerate(gt_ev):
        for j, c in enumerate(cycles):
            inter = min(g["hold"][1], c["hold"][1]) - max(g["hold"][0], c["hold"][0])
            if inter > 0:
                union = max(g["hold"][1], c["hold"][1]) - min(g["hold"][0], c["hold"][0])
                pairs.append((inter / union, i, j))
    used_g, used_p, err = set(), set(), {"hold_start": [], "hold_end": [], "raise_start": [], "lower_end": []}
    for _, i, j in sorted(pairs, reverse=True):
        if i in used_g or j in used_p:
            continue
        used_g.add(i)
        used_p.add(j)
        g, c = gt_ev[i], cycles[j]
        err["hold_start"].append(c["hold"][0] - g["hold"][0])
        err["hold_end"].append(c["hold"][1] - g["hold"][1])
        if g["raise0"] is not None and c["raise"] is not None:
            err["raise_start"].append(c["raise"][0] - g["raise0"])
        if g["lower1"] is not None and c["lower"] is not None:
            err["lower_end"].append(c["lower"][1] - g["lower1"])
    return {"n_gt": len(gt_ev), "n_pred": len(cycles), "n_matched": len(used_g), "err": err}


def event_scores(matches: list[dict]) -> dict:
    n_gt = sum(m["n_gt"] for m in matches)
    n_pred = sum(m["n_pred"] for m in matches)
    n_m = sum(m["n_matched"] for m in matches)
    out = {"n_gt_holds": n_gt, "n_pred_holds": n_pred, "hold_event_recall": n_m / max(n_gt, 1),
           "hold_event_precision": n_m / max(n_pred, 1)}
    for k in ("hold_start", "hold_end", "raise_start", "lower_end"):
        e = np.concatenate([m["err"][k] for m in matches]) if matches else np.zeros(0)
        out[k] = {"n": int(len(e)), "median_abs_s": float(np.median(np.abs(e))) if len(e) else None,
                  "median_signed_s": float(np.median(e)) if len(e) else None}
    return out


def hold_recall_by_action(items: list[dict], preds: list[np.ndarray]) -> dict:
    out = {}
    for act in ("eat it", "drink"):
        hit = sum(int(((it["actions"] == act) & (p == CODE["hold"])).sum()) for it, p in zip(items, preds))
        tot = sum(int((it["actions"] == act).sum()) for it in items)
        out[act] = {"frames": tot, "recall": hit / max(tot, 1)}
    return out


def duration_bias(gt_durs: dict, pred_durs: dict) -> dict:
    """Median stage durations (s): ground-truth runs vs predicted cycles."""
    med = lambda x: float(np.median(x)) if len(x) else None  # noqa: E731
    return {s: {"gt_median": med(gt_durs[s]), "pred_median": med(pred_durs[s]), "n_gt": len(gt_durs[s]),
                "n_pred": len(pred_durs[s])} for s in EVAL}


def evaluate(items: list[dict], sigs: list, params: StageParams | list, fps: float) -> dict:
    """Pooled metrics; ``params`` may be one StageParams or one per video (leave-one-video-out)."""
    plist = params if isinstance(params, list) else [params] * len(items)
    preds, matches, C = [], [], np.zeros((4, 4), int)
    gt_durs, pred_durs = {s: [] for s in EVAL}, {s: [] for s in EVAL}
    for it, sig, prm in zip(items, sigs, plist):
        res = segment(sig, prm)
        preds.append(res.labels)
        C += confusion(it["gt"], res.labels)
        ok = it["gt"] >= 0
        matches.append(match_events(gt_events(it["gt"][ok], sig.times[ok], fps), res.cycles))
        for s in EVAL:
            gt_durs[s] += [(b - a + 1) / fps for a, b in runs(it["gt"] == CODE[s])]
            pred_durs[s] += [c[s][1] - c[s][0] for c in res.cycles if c[s] is not None]
    return {"frame": frame_scores(C), "events": event_scores(matches),
            "hold_recall_by_action": hold_recall_by_action(items, preds),
            "durations": duration_bias(gt_durs, pred_durs), "confusion": C.tolist()}


# ---------------------------------------------------------------- grid search (parallel)

_G: dict = {}


def _init(sigs, gts):
    _G["sigs"], _G["gts"] = sigs, gts


def _conf_all(pdict: dict) -> np.ndarray:
    p = StageParams.from_dict(pdict)
    return np.stack([confusion(g, segment(s, p).labels) for s, g in zip(_G["sigs"], _G["gts"])])


def grid_confusions(sigs, gts, base: StageParams, grid: dict, workers: int) -> tuple[list[dict], np.ndarray]:
    """Per-combination, per-video confusion matrices [n_combos, n_videos, 4, 4]."""
    keys = list(grid)
    combos = [{**base.to_dict(), **dict(zip(keys, vals))} for vals in itertools.product(*grid.values())]
    with Pool(workers, initializer=_init, initargs=(sigs, gts)) as pool:
        confs = pool.map(_conf_all, combos, chunksize=max(1, len(combos) // (workers * 8)))
    return combos, np.stack(confs)


def best_combo(combos, confs, video_idx) -> tuple[int, float]:
    scores = [frame_scores(c[video_idx].sum(0))["mean_f1"] for c in confs]
    i = int(np.argmax(scores))
    return i, float(scores[i])


def top_rows(combos, confs, video_idx, keys, n=10) -> list[dict]:
    rows = [{**{k: c[k] for k in keys}, "mean_f1": frame_scores(cf[video_idx].sum(0))["mean_f1"]}
            for c, cf in zip(combos, confs)]
    return sorted(rows, key=lambda r: -r["mean_f1"])[:n]


# ---------------------------------------------------------------- step 1: official poses

def step_official(workers: int) -> dict:
    videos = sorted(p.stem for p in (ES / "True3D").glob("*.csv"))
    items = [load_official(v) for v in videos]
    excluded = [{"video": it["video"], "resid_px": it["resid_px"]} for it in items if it["resid_px"] > MAX_RESID_PX]
    items = [it for it in items if it["resid_px"] <= MAX_RESID_PX]
    sigs = [signals_from_xy(it["times"], it["d"], max_gap=StageParams().max_gap_interp) for it in items]
    gts = [it["gt"] for it in items]
    split = np.array([split_of(it["video"]) for it in items])
    tune = np.where(split == "tune")[0]
    test = np.where(split == "test")[0]
    print(f"official: {len(items)} videos ({len(excluded)} excluded), tune {len(tune)}, test {len(test)}", flush=True)

    tune_sigs, tune_gts, all_tune = [sigs[i] for i in tune], [gts[i] for i in tune], list(range(len(tune)))
    combos1, confs1 = grid_confusions(tune_sigs, tune_gts, StageParams(hold_max_speed=0.0), OFFICIAL_GRID_1,
                                      workers)
    i1, f1 = best_combo(combos1, confs1, all_tune)
    print(f"  grid 1 best mean F1 (tune) {f1:.3f}: {combos1[i1]}", flush=True)
    combos2, confs2 = grid_confusions(tune_sigs, tune_gts, StageParams.from_dict(combos1[i1]), OFFICIAL_GRID_2,
                                      workers)
    i2, f2 = best_combo(combos2, confs2, all_tune)
    best = StageParams.from_dict(combos2[i2])
    print(f"  grid 2 best mean F1 (tune) {f2:.3f}: {best}", flush=True)

    sub = lambda idx: ([items[i] for i in idx], [sigs[i] for i in idx])  # noqa: E731
    res_tune = evaluate(*sub(tune), best, EATSENSE_FPS)
    res_test = evaluate(*sub(test), best, EATSENSE_FPS)
    rgb = [i for i, it in enumerate(items) if it["video"] in RGB_VIDEOS]
    res_rgb = evaluate(*sub(rgb), best, EATSENSE_FPS)
    print(f"  test: acc {res_test['frame']['accuracy']:.3f}, mean F1 {res_test['frame']['mean_f1']:.3f}", flush=True)
    return {"signal": "min over wrists of |wrist - head| / median shoulder width (HigherHRNet 2D, px)",
            "fps": EATSENSE_FPS, "n_videos": len(items), "excluded": excluded,
            "split": {"tune": [items[i]["video"] for i in tune], "test": [items[i]["video"] for i in test]},
            "grid_stage1": OFFICIAL_GRID_1, "grid_stage2": OFFICIAL_GRID_2,
            "top_stage1": top_rows(combos1, confs1, all_tune, list(OFFICIAL_GRID_1)),
            "top_stage2": top_rows(combos2, confs2, all_tune, list(OFFICIAL_GRID_2)),
            "best_params": best.to_dict(), "tune": res_tune, "test": res_test,
            "rgb5": {"videos": [items[i]["video"] for i in rgb], "split": [split[i] for i in rgb], **res_rgb}}


# ---------------------------------------------------------------- step 2: full pipeline on the RGB videos

def _slice(seq: pose.PoseSeq, idx: np.ndarray, fps: float) -> pose.PoseSeq:
    return pose.PoseSeq(times=seq.times[idx], pose=seq.pose[idx], face=seq.face[idx], blend=seq.blend[idx],
                        hands=seq.hands[idx], blend_names=seq.blend_names, width=seq.width, height=seq.height,
                        src_fps=seq.src_fps, sample_fps=fps, n_src_frames=seq.n_src_frames)


def frame_offset(seq: pose.PoseSeq, off: dict, max_shift: int = 5) -> tuple[int, float]:
    """Shift (frames) between the RGB video and the official labels: maximal correlation of the MediaPipe nose
    with the HigherHRNet head point (mean over x and y)."""
    nose = geometry.pose_point(seq, pose.NOSE)
    best = (-2.0, 0)
    for s in range(-max_shift, max_shift + 1):
        f = off["frames"] + s
        ok = (f >= 0) & (f < seq.T)
        x, y = nose[f[ok]], off["head"][ok]
        g = np.isfinite(x).all(1) & np.isfinite(y).all(1)
        if g.sum() > 100:
            r = np.mean([np.corrcoef(x[g, k], y[g, k])[0, 1] for k in (0, 1)])
            best = max(best, (float(r), s))
    return best[1], best[0]


def load_pipeline(video: str, off: dict, fps: float) -> tuple[dict, object, int, float]:
    seq = pose.load_pose(pose.pose_path(video, "eatsense"))
    shift, corr = frame_offset(seq, off)
    gt_full = np.full(seq.T, -1, np.int8)
    act_full = np.full(seq.T, "", object)
    f = off["frames"] + shift
    ok = (f >= 0) & (f < seq.T)
    gt_full[f[ok]] = off["gt"][ok]
    act_full[f[ok]] = off["actions"][ok]
    idx = np.arange(seq.T) if fps >= EATSENSE_FPS else pose.sample_frame_indices(seq.T, seq.src_fps, fps)
    sub = _slice(seq, idx, fps)
    sig = compute_signals(sub, max_gap=StageParams().max_gap_interp)
    item = {"video": video, "gt": gt_full[idx], "actions": act_full[idx]}
    return item, sig, shift, corr


def step_pipeline(official_items: dict, workers: int) -> dict:
    out = {"signal": "min over hands of |closest hand point - mouth centre| / head width (MediaPipe)",
           "videos": RGB_VIDEOS, "grid": PIPELINE_GRID}
    data = {}
    for fps in (KINETICS_FPS, EATSENSE_FPS):
        data[fps] = [load_pipeline(v, official_items[v], fps) for v in RGB_VIDEOS]
    out["alignment"] = {v: {"shift_frames": s, "corr": c} for v, (_, _, s, c) in zip(RGB_VIDEOS, data[EATSENSE_FPS])}
    out["quality"] = {}
    for v, (it, sig, _, _) in zip(RGB_VIDEOS, data[KINETICS_FPS]):
        lab = it["gt"] >= 0
        out["quality"][v] = {"labelled_frames": int(lab.sum()), "valid_d": float(np.isfinite(sig.d[lab]).mean()),
                             "face_frac": float(sig.face_ok[lab].mean()), "head_w_px": sig.head_w}
    print(f"pipeline alignment: {out['alignment']}", flush=True)

    items, sigs = [d[0] for d in data[KINETICS_FPS]], [d[1] for d in data[KINETICS_FPS]]
    combos, confs = grid_confusions(sigs, [it["gt"] for it in items], StageParams(), PIPELINE_GRID, workers)
    lovo, lovo_params = [], []
    for k, v in enumerate(RGB_VIDEOS):
        others = [j for j in range(len(RGB_VIDEOS)) if j != k]
        i, f_tr = best_combo(combos, confs, others)
        p = StageParams.from_dict(combos[i])
        lovo_params.append(p)
        r = evaluate([items[k]], [sigs[k]], p, KINETICS_FPS)
        lovo.append({"video": v, "params": p.to_dict(), "train_mean_f1": f_tr, **r})
        print(f"  LOVO {v}: near_thr {p.near_thr}, held-out mean F1 {r['frame']['mean_f1']:.3f}", flush=True)
    out["lovo"] = lovo
    out["lovo_pooled"] = evaluate(items, sigs, lovo_params, KINETICS_FPS)
    i, _ = best_combo(combos, confs, list(range(len(RGB_VIDEOS))))
    final = StageParams.from_dict(combos[i])
    out["final_params"] = final.to_dict()
    out["top"] = top_rows(combos, confs, list(range(len(RGB_VIDEOS))), list(PIPELINE_GRID))
    out["final_in_sample_10fps"] = evaluate(items, sigs, final, KINETICS_FPS)
    out["final_in_sample_15fps"] = evaluate([d[0] for d in data[EATSENSE_FPS]], [d[1] for d in data[EATSENSE_FPS]],
                                            final, EATSENSE_FPS)
    out["near_thr_curve"] = near_thr_curve(combos, confs, final)
    print(f"  final params {final}; pooled LOVO mean F1 {out['lovo_pooled']['frame']['mean_f1']:.3f}", flush=True)
    return out


def near_thr_curve(combos, confs, final: StageParams) -> list[dict]:
    """Pooled mean F1 as a function of near_thr with the other final parameters fixed (sensitivity)."""
    fd = final.to_dict()
    rows = []
    for c, cf in zip(combos, confs):
        if all(np.isclose(c[k], fd[k]) for k in PIPELINE_GRID if k != "near_thr"):
            sc = frame_scores(cf.sum(0))
            rows.append({"near_thr": c["near_thr"], "mean_f1": sc["mean_f1"], "hold_f1": sc["hold"]["f1"]})
    return sorted(rows, key=lambda r: r["near_thr"])


# ---------------------------------------------------------------- reports

def _f(x, nd=3):
    return "—" if x is None else f"{x:.{nd}f}".replace(".", ",")


def _metrics_rows(name: str, r: dict) -> list[str]:
    fr, ev = r["frame"], r["events"]
    cells = [f"{_f(fr[s]['precision'], 2)} / {_f(fr[s]['recall'], 2)} / {_f(fr[s]['f1'], 2)}" for s in EVAL]
    return [f"| {name} | {fr['frames']} | {_f(fr['accuracy'])} | " + " | ".join(cells) + f" | {_f(fr['mean_f1'])} | "
            f"{_f(ev['hold_event_recall'], 2)} / {_f(ev['hold_event_precision'], 2)} | "
            f"{_f(ev['hold_start']['median_abs_s'], 2)} / {_f(ev['hold_end']['median_abs_s'], 2)} | "
            f"{_f(ev['raise_start']['median_abs_s'], 2)} / {_f(ev['lower_end']['median_abs_s'], 2)} |"]


def _dur_line(name: str, r: dict) -> str:
    return f"{name}: " + "; ".join(
        f"{config.STAGE_UA[s]} — еталон {_f(v['gt_median'], 2)} с, наше {_f(v['pred_median'], 2)} с"
        for s, v in r["durations"].items()) + "."


HEAD = ["| Набір | Кадрів | Точність (accuracy) | Підняття P / R / F1 | Затримка P / R / F1 | Опускання P / R / F1 | "
        "Середній F1 | Затримки-події: повнота / точність | Медіана \\|Δt\\| початку / кінця затримки, с | "
        "Медіана \\|Δt\\| початку підняття / кінця опускання, с |", "|---|---|---|---|---|---|---|---|---|---|"]


def write_md(res: dict) -> str:
    L = ["# Валідація сегментації жесту «рука до рота» на EatSense", "",
         f"Створено {res['created']}. Мітки EatSense → стадії: «move hand towards mouth» → підняття, «eat it» / "
         "«drink» → затримка, «move hand away from mouth» → опускання, решта → поза жестом; наш «видих» "
         "рахується як «поза жестом». Метрики кадрові (P — влучність, R — повнота), події — затримки, "
         "зіставлені з еталонними за перекриттям (IoU > 0).", ""]
    if "official" in res:
        o = res["official"]
        L += ["## 1. Офіційні пози EatSense (HigherHRNet 2D)", "",
              "Сигнал: менша з двох відстаней зап'ясток–голова, поділена на медіанну ширину плечей у відео; "
              f"15 кадр/с. Відео: {o['n_videos']} (виключено {len(o['excluded'])} з "
              f"розбіжністю 2D/3D > {MAX_RESID_PX} px: " + ", ".join(e["video"] for e in o["excluded"]) + "). "
              f"Поділ за хешем id відео: налаштування {len(o['split']['tune'])}, тест {len(o['split']['test'])}.",
              "", "Обрані параметри (одиниці — ширина плечей, секунди): `" + json.dumps(o["best_params"]) + "`", ""]
        L += HEAD + _metrics_rows("налаштування", o["tune"]) + _metrics_rows("**тест**", o["test"])
        n_in = sum(sp == "tune" for sp in o["rgb5"]["split"])
        L += _metrics_rows(f"5 RGB-відео (офіційні пози; {n_in} з 5 — у наборі налаштування)", o["rgb5"])
        hr = o["test"]["hold_recall_by_action"]
        L += ["", "Медіанні тривалості стадій (еталон проти нашої сегментації). " + _dur_line("Тест", o["test"])]
        L += ["", f"Повнота кадрів затримки на тесті: «eat it» {_f(hr['eat it']['recall'], 2)} "
              f"({hr['eat it']['frames']} кадрів), «drink» {_f(hr['drink']['recall'], 2)} ({hr['drink']['frames']}).",
              "", "Найкращі комбінації сітки (етап 1, середній F1 на налаштуванні):", "",
              "| near_thr | speed_frac | min_raise_amp | Середній F1 |", "|---|---|---|---|"]
        L += [f"| {r['near_thr']} | {r['speed_frac']} | {r['min_raise_amp']} | {_f(r['mean_f1'])} |"
              for r in o["top_stage1"][:5]]
        L.append("")
    if "pipeline" in res:
        p = res["pipeline"]
        L += ["## 2. Повний конвеєр (MediaPipe) на 5 RGB-відео", "",
              "Сигнал: відстань від найближчої точки кисті (будь-якої руки) до центру рота, поділена на ширину "
              "голови. Пози MediaPipe обчислено на всіх кадрах (15 кадр/с) і проріджено до "
              "10 кадр/с, як у Kinetics. Зсув кадрів між відео та мітками (за кореляцією з офіційними позами): "
              + ", ".join(f"{v} {a['shift_frames']:+d} (r = {_f(a['corr'], 3)})" for v, a in p["alignment"].items())
              + ".", "", "### Leave-one-video-out (параметри підібрано на 4 відео, оцінка на п'ятому)", ""]
        L += HEAD
        for r in p["lovo"]:
            L += _metrics_rows(f"{r['video']} (near_thr = {r['params']['near_thr']})", r)
        L += _metrics_rows("**усі 5 (об'єднано)**", p["lovo_pooled"])
        L += ["", "Медіанні тривалості стадій. " + _dur_line("LOVO, усі 5", p["lovo_pooled"])]
        L += ["", "### Остаточні параметри (підібрано на всіх 5 відео) — `stage_params.json`", "",
              "`" + json.dumps(p["final_params"]) + "`", ""]
        L += HEAD + _metrics_rows("усі 5, 10 кадр/с (на тих самих даних)", p["final_in_sample_10fps"])
        L += _metrics_rows("усі 5, 15 кадр/с (на тих самих даних)", p["final_in_sample_15fps"])
        L += ["", "Чутливість до порогу near_thr (інші параметри — остаточні):", "",
              "| near_thr | Середній F1 | F1 затримки |", "|---|---|---|"]
        L += [f"| {r['near_thr']} | {_f(r['mean_f1'])} | {_f(r['hold_f1'])} |" for r in p["near_thr_curve"]]
        L += ["", "Якість поз на розмічених кадрах: " + "; ".join(
            f"{v}: валідний сигнал {_f(q['valid_d'], 2)}, обличчя {_f(q['face_frac'], 2)}, "
            f"ширина голови {_f(q['head_w_px'], 1)} px" for v, q in p["quality"].items()) + ".", ""]
    return "\n".join(L)


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", default="extract,official,pipeline",
                    help="comma-separated; 'report' alone only rewrites the .md from the saved .json")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    steps = args.steps.split(",")
    if "extract" in steps:
        step_extract(args.workers)
    OUT.mkdir(parents=True, exist_ok=True)
    js = OUT / "stages_eatsense.json"
    res = json.loads(js.read_text()) if js.exists() else {}
    res["created"] = datetime.date.today().isoformat()
    if "official" in steps:
        res["official"] = step_official(args.workers)
    if "pipeline" in steps:
        off = {v: load_official(v) for v in RGB_VIDEOS}
        res["pipeline"] = step_pipeline(off, args.workers)
        p = res["pipeline"]
        PARAMS_JSON.write_text(json.dumps(_jsonable({
            "params": p["final_params"],
            "source": "EatSense, 5 RGB videos (deepfaked), MediaPipe poses subsampled to 10 fps, our mouth-hand "
                      "signal; grid search maximising the pooled frame-level mean F1 of raise/hold/lower",
            "grid": PIPELINE_GRID, "lovo_pooled_mean_f1": p["lovo_pooled"]["frame"]["mean_f1"],
            "in_sample_mean_f1": p["final_in_sample_10fps"]["frame"]["mean_f1"],
            "not_tuned": {"exhale_max": "no exhale ground truth in EatSense",
                          "max_raise/max_lower": "kept at the default", "max_gap_interp": "kept at the default"},
            "created": res["created"]}), indent=2))
    js.write_text(json.dumps(_jsonable(res), indent=1))
    (OUT / "stages_eatsense.md").write_text(write_md(res))
    print(f"wrote {js} and stages_eatsense.md", flush=True)


if __name__ == "__main__":
    main()
