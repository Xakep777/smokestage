"""Tests for smokestage.detect (module B): frame selection, ROI scaling, frame reading, summaries, detector."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from smokestage import config, detect, geometry
from smokestage import pose as P

POSE_W, POSE_H = 160, 120   # pose-frame size
VID_W, VID_H = 320, 240     # original video size (scale 2)
FPS, N_FRAMES = 10, 30


def make_seq(face: bool = True) -> P.PoseSeq:
    T = N_FRAMES
    pose = np.full((T, 33, 5), np.nan, np.float32)
    facea = np.full((T, len(P.FACE_IDX), 3), np.nan, np.float32)
    hands = np.full((T, 2, 21, 3), np.nan, np.float32)
    if face:
        pose[:, P.L_EAR] = (0.4, 0.3, 0, 1, 1)
        pose[:, P.R_EAR] = (0.6, 0.3, 0, 1, 1)
        facea[:, P.FACE_IDX.index(13)] = (0.5, 0.50, 0)
        facea[:, P.FACE_IDX.index(14)] = (0.5, 0.52, 0)
    hands[:, 1, :, :2] = (0.55, 0.6)
    return P.PoseSeq(times=np.arange(T, dtype=np.float32) / FPS, pose=pose, face=facea,
                     blend=np.full((T, 52), np.nan, np.float32), hands=hands, blend_names=[""] * 52,
                     width=POSE_W, height=POSE_H, src_fps=FPS, sample_fps=FPS, n_src_frames=T)


def write_video(path, n=N_FRAMES, w=VID_W, h=VID_H) -> None:
    """MJPG video whose frame i is uniform grey 8*i."""
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (w, h))
    for i in range(n):
        vw.write(np.full((h, w, 3), 8 * i, np.uint8))
    vw.release()


def stage_result(holds: list[tuple[float, float]], sides=None) -> SimpleNamespace:
    sides = sides or [1] * len(holds)
    return SimpleNamespace(cycles=[{"raise": None, "hold": h, "lower": None, "exhale": None, "min_d": 0.1,
                                    "side": s} for h, s in zip(holds, sides)])


class FakeDetector:
    def scores(self, crops):
        return [{**detect.empty_scores(), "cigarette": 0.1 * (i + 1), "vessel": 0.05} for i in range(len(crops))]


def test_coco_groups():
    assert ["cigarette", *detect.COCO_GROUPS] == detect.OBJECT_KEYS
    m = detect.COCO_TO_KEY
    assert m[39] == m[40] == m[41] == "vessel" and m[67] == "phone" and m[79] == "toothbrush"
    assert {m[i] for i in (42, 43, 44)} == {"utensil"}
    assert {i for i, k in m.items() if k == "food"} == set(range(45, 56))


def test_select_times_holds_and_fallback():
    seq = make_seq()
    holds = [(0.1, 0.3), (0.5, 1.5), (1.6, 1.7), (2.0, 2.6), (2.7, 2.85), (2.9, 2.95)]
    res = stage_result(holds, sides=[0, 1, 0, 1, None, -1])
    got = detect.select_times(seq, res)
    assert [k for _, k, _ in got] == ["hold"] * 4
    assert np.allclose([t for t, _, _ in got], [0.2, 1.0, 2.3, 2.775])     # 4 longest, in time order
    assert [s for _, _, s in got] == [0, 1, 1, -1]
    for empty in (None, stage_result([]), SimpleNamespace(cycles=[{"hold": None, "side": 1}])):
        got = detect.select_times(seq, empty)
        assert [k for _, k, _ in got] == ["sample"] * 3
        assert np.allclose([t for t, _, _ in got], [0.75, 1.5, 2.25])   # duration 3 s
    late = dataclasses.replace(seq, times=seq.times + 20.0)             # slice of a longer video
    assert np.allclose([t for t, _, _ in detect.select_times(late, None)], [20.75, 21.5, 22.25])


def test_fallback_box():
    assert np.allclose(detect.fallback_box(640, 360), [230, 0, 410, 180])
    assert np.allclose(detect.fallback_box(360, 1280), [0, 140, 360, 500])


def test_read_frames_at(tmp_path):
    video = tmp_path / "v.avi"
    write_video(video)
    frames, w, h = detect.read_frames_at(video, [0.0, 1.0, 2.3, 9.0])
    assert (w, h) == (VID_W, VID_H) and all(f.shape == (VID_H, VID_W, 3) for f in frames)
    means = [float(f.mean()) for f in frames]
    assert np.allclose(means, [0, 80, 184, 232], atol=6)                  # frames 0, 10, 23, last (29)


def test_clip_crops_scales_pose_roi(tmp_path):
    video = tmp_path / "v.avi"
    write_video(video)
    seq = make_seq()
    meta, crops = detect.clip_crops(video, seq, stage_result([(1.0, 2.0)]))
    assert len(meta) == len(crops) == 1 and meta[0]["stage"] == "hold" and meta[0]["roi"] == "pose"
    mouth = geometry.mouth_center(seq)[15]
    pose_box = geometry.roi_box(mouth, np.array([0.55 * POSE_W, 0.6 * POSE_H]), geometry.head_width(seq),
                                POSE_W, POSE_H)
    assert np.allclose(meta[0]["box"], pose_box * 2, atol=0.1)
    x0, y0, x1, y1 = meta[0]["box"]
    assert abs(crops[0].shape[1] - (x1 - x0)) <= 2 and abs(crops[0].shape[0] - (y1 - y0)) <= 2


def test_clip_crops_fallback_without_face(tmp_path):
    video = tmp_path / "v.avi"
    write_video(video)
    meta, crops = detect.clip_crops(video, make_seq(face=False), None)
    assert [m["roi"] for m in meta] == ["fallback"] * 3
    assert np.allclose(meta[0]["box"], detect.fallback_box(VID_W, VID_H))
    assert crops[0].shape[:2] == (120, 120)


def test_clip_objects_record(tmp_path):
    video = tmp_path / "v.avi"
    write_video(video)
    rec = detect.clip_objects(video, make_seq(), stage_result([(0.5, 0.9), (1.5, 2.5)]), FakeDetector())
    json.dumps(rec)
    assert set(rec) == {"hold", "any", "frames"} and len(rec["frames"]) == 2
    assert rec["hold"]["cigarette"] == pytest.approx(0.2) and rec["any"]["vessel"] == pytest.approx(0.05)
    assert set(rec["frames"][0]) == {"t", "stage", "roi", "box", "scores"}
    rec = detect.clip_objects(video, make_seq(), None, FakeDetector())
    assert rec["hold"] is None and rec["any"]["cigarette"] == pytest.approx(0.3)


class _Arr:
    def __init__(self, a):
        self.a = np.asarray(a)

    def cpu(self):
        return self

    def numpy(self):
        return self.a


def test_predict_requests_square_letterbox():
    calls = []

    class FakeYolo:
        def predict(self, images, **kw):
            calls.append(kw)
            return [SimpleNamespace(boxes=SimpleNamespace(cls=_Arr([41]), conf=_Arr([0.4]))) for _ in images]

    det = object.__new__(detect.ObjectDetector)
    det.imgsz, det.conf, det.device, det.batch = 320, detect.DET_CONF, "cpu", 32
    det.cig = det.coco = FakeYolo()
    det.coco_classes = sorted(detect.COCO_TO_KEY)
    out = det.scores([np.zeros((240, 300, 3), np.uint8)])
    assert out[0]["vessel"] == pytest.approx(0.4) and out[0]["cigarette"] == pytest.approx(0.4)
    assert len(calls) == 2 and all(kw["rect"] is False for kw in calls)


@pytest.mark.skipif(not detect.COCO_WEIGHTS.exists(), reason="COCO YOLO11n weights missing")
def test_crop_scored_the_same_alone_and_in_mixed_batch():
    """A non-square crop gets the same square letterbox (and detections) alone and next to other shapes."""
    import ultralytics

    det = detect.ObjectDetector(device="cpu", cig_weights=detect.COCO_WEIGHTS)
    bus = cv2.imread(str(Path(ultralytics.__file__).parent / "assets" / "bus.jpg"))
    crop, other = bus[200:500, 0:240], bus[0:200, 0:400]
    alone = det._predict(det.coco, [crop])[0]
    mixed = det._predict(det.coco, [other, crop])[1]
    assert det.coco.predictor.pre_transform([crop])[0].shape == (320, 320, 3)
    assert len(alone[1]) > 0
    np.testing.assert_allclose(np.sort(alone[1]), np.sort(mixed[1]), atol=1e-4)


@pytest.mark.skipif(not detect.CIG_WEIGHTS.exists(), reason="cigarette weights not trained yet")
def test_object_detector_scores():
    det = detect.ObjectDetector()
    cig = [cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
           for p in sorted((config.DATA / "cigdet_x" / "CigDet_dataset" / "test").glob("*.jpg"))[:8]]
    blank = np.full((120, 120, 3), 127, np.uint8)
    out = det.scores([blank, None, np.zeros((1, 5, 3), np.uint8), *cig])
    assert len(out) == 3 + len(cig)
    assert all(list(o) == detect.OBJECT_KEYS and all(0.0 <= v <= 1.0 for v in o.values()) for o in out)
    assert out[1] == out[2] == detect.empty_scores()
    assert max(o["cigarette"] for o in out[3:]) >= 0.25
    assert det.scores([]) == []
