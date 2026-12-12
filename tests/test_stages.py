"""Tests for smokestage.signals / smokestage.stages on synthetic signals and poses."""
import glob
import json

import numpy as np
import pytest

from smokestage import config, geometry, pose, stages
from smokestage.signals import compute_signals, interp_gaps, signals_from_xy, smooth
from smokestage.stages import StageParams, StageResult, main_window, segment, stage_mask

FPS = 10.0
P = StageParams(near_thr=0.6, merge_gap=0.3, min_hold=0.2, max_raise=2.0, max_lower=2.0, speed_frac=0.2,
                min_raise_amp=0.3, exhale_max=2.0, max_gap_interp=0.5, peak_drop=0.05, hold_max_speed=0.0)


def gesture(t, t_start, ramp=0.8, hold=1.9, far=1.5, near=0.2):
    """Piecewise-linear d(t): rest -> raise (ramp s) -> hold -> lower (ramp s) -> rest."""
    t1, t2, t3 = t_start + ramp, t_start + ramp + hold, t_start + 2 * ramp + hold
    return np.interp(t, [t_start, t1, t2, t3], [far, near, near, far])


def crossing(t_start, ramp=0.8, hold=1.9, far=1.5, near=0.2, thr=0.6):
    f = (far - thr) / (far - near) * ramp
    return t_start + f, t_start + 2 * ramp + hold - f


def make(d, fps=FPS, **kw):
    t = np.arange(len(d)) / fps
    return signals_from_xy(t, d, max_gap=P.max_gap_interp, **kw)


def test_single_cycle_boundaries():
    t = np.arange(0, 10, 1 / FPS)
    sig = make(gesture(t, 3.0))
    res = segment(sig, P)
    assert len(res.cycles) == 1
    c = res.cycles[0]
    h0, h1 = crossing(3.0)
    assert abs(c["hold"][0] - h0) < 0.15 and abs(c["hold"][1] - h1) < 0.15
    assert c["raise"] is not None and abs(c["raise"][0] - 3.0) < 0.3 and c["raise"][1] == c["hold"][0]
    assert c["lower"] is not None and abs(c["lower"][1] - 6.5) < 0.3
    assert c["exhale"] is not None and c["exhale"][0] == c["lower"][1]
    assert c["exhale"][1] - c["exhale"][0] == pytest.approx(P.exhale_max, abs=1e-6)
    assert c["min_d"] < 0.3
    seq = "".join(".RHLE"[x] for x in res.labels)
    assert seq.strip(".").replace("RR", "R").startswith("R")
    order = [ch for i, ch in enumerate(seq) if ch != "." and (i == 0 or seq[i - 1] != ch)]
    assert order == ["R", "H", "L", "E"]


def test_two_cycles_and_exhale_stops_at_next_raise():
    t = np.arange(0, 12, 1 / FPS)
    d = np.minimum(gesture(t, 1.0), gesture(t, 6.0))
    res = segment(make(d), P)
    assert len(res.cycles) == 2
    a, b = res.cycles
    assert a["exhale"][1] <= b["raise"][0] + 1e-9
    assert all(c["raise"] and c["lower"] for c in res.cycles)


def test_short_gap_inside_hold_is_bridged_and_long_gap_is_kept():
    t = np.arange(0, 10, 1 / FPS)
    d = gesture(t, 3.0)
    d[42:45] = np.nan                        # 0.3 s inside the hold
    d[80:100] = np.nan                       # 2 s at rest
    sig = make(d)
    assert np.isfinite(sig.d[42:45]).all() and np.isnan(sig.d[82:98]).all()
    res = segment(sig, P)
    assert len(res.cycles) == 1


def test_clip_starts_and_ends_mid_hold():
    t = np.arange(0, 3, 1 / FPS)
    res = segment(make(np.full(len(t), 0.2)), P)
    assert len(res.cycles) == 1
    c = res.cycles[0]
    assert c["raise"] is None and c["lower"] is None and c["exhale"] is None
    assert c["hold"] == (0.0, pytest.approx(t[-1]))
    assert (res.labels == stages.CODE["hold"]).all()


def test_raise_truncated_by_clip_start_is_none():
    t = np.arange(0, 5, 1 / FPS)
    d = gesture(t, -0.5)                      # clip starts in the middle of the raise
    res = segment(make(d), P)
    assert len(res.cycles) == 1
    assert res.cycles[0]["raise"] is None and res.cycles[0]["lower"] is not None


def test_small_excursion_gives_no_raise():
    t = np.arange(0, 8, 1 / FPS)
    d = gesture(t, 2.0, far=0.75, near=0.4)
    c = segment(make(d), P).cycles
    assert len(c) == 1 and c[0]["raise"] is None and c[0]["lower"] is None


def test_two_hands_pick_closest():
    t = np.arange(0, 8, 1 / FPS)
    left = np.full(len(t), 1.8)
    right = gesture(t, 2.0)
    sig = make(np.stack([left, right], axis=1))
    res = segment(sig, P)
    assert len(res.cycles) == 1 and res.cycles[0]["side"] == 1
    assert sig.side[40] == 1 and sig.d_side.shape == (len(t), 2)


def test_raise_followed_on_the_active_hand():
    """The idle hand rests at 0.9 head widths; the raise of the other hand starts far above that."""
    t = np.arange(0, 8, 1 / FPS)
    left = np.full(len(t), 0.9)
    right = gesture(t, 2.0, far=2.0)
    c = segment(make(np.stack([left, right], axis=1)), P).cycles
    assert len(c) == 1 and c[0]["raise"] is not None and abs(c[0]["raise"][0] - 2.0) < 0.3


def test_hold_edges_trimmed_by_speed():
    t = np.arange(0, 10, 1 / FPS)
    sig = make(gesture(t, 3.0, ramp=0.4, near=0.1))          # fast approach: ~3.5 head widths / s
    loose = segment(sig, P).cycles[0]
    tight = segment(sig, StageParams(**{**P.to_dict(), "hold_max_speed": 1.0})).cycles[0]
    assert tight["hold"][0] > loose["hold"][0] and tight["hold"][1] < loose["hold"][1]
    assert tight["raise"][1] == tight["hold"][0] and tight["raise"][0] == pytest.approx(loose["raise"][0])
    assert abs(tight["hold"][0] - 3.4) < 0.15 and abs(tight["hold"][1] - 5.3) < 0.15


@pytest.mark.parametrize("T", [0, 1, 2, 3, 5])
def test_very_short_clips(T):
    sig = make(np.full(T, 0.2))
    res = segment(sig, P)
    assert len(res.labels) == T
    assert len(res.cycles) <= 1


def test_all_nan_no_face():
    sig = make(np.full(50, np.nan))
    res = segment(sig, P)
    assert res.cycles == [] and (res.labels == 0).all()
    assert main_window(res, 5.0, 2.0) == (1.5, 3.5)


def test_interp_and_smooth_helpers():
    t = np.arange(10) / 10
    x = np.arange(10, dtype=float)
    x[3:5] = np.nan
    y = interp_gaps(t, x, 0.5)
    assert np.allclose(y, np.arange(10))
    x[3:9] = np.nan
    assert np.isnan(interp_gaps(t, x, 0.5)[3:9]).all()
    s = smooth(t, np.r_[np.zeros(5), 10.0, np.zeros(5)])  # spike removed by the median
    assert np.nanmax(s) < 1.0


def test_stage_mask_and_main_window():
    t = np.arange(0, 10, 1 / FPS)
    res = segment(make(gesture(t, 3.0)), P)
    q = np.arange(0, 10, 0.2)
    m = stage_mask(res, q, "hold")
    h0, h1 = res.cycles[0]["hold"]
    assert m[(q > h0 + 0.1) & (q < h1 - 0.1)].all() and not m[(q < h0 - 0.1) | (q > h1 + 0.1)].any()
    assert not stage_mask(res, np.array([50.0]), "rest").any()
    lo, hi = main_window(res, 10.0, 6.4)
    assert hi - lo == pytest.approx(6.4) and lo <= res.cycles[0]["raise"][0] and hi >= res.cycles[0]["lower"][1]
    assert main_window(res, 4.0, 6.4) == (0.0, 4.0)
    empty = StageResult(times=np.zeros(0), labels=np.zeros(0, np.int8), cycles=[])
    assert stage_mask(empty, q, "hold").sum() == 0
    one = StageResult(times=np.array([1.0]), labels=np.array([2], np.int8), cycles=[])
    assert stage_mask(one, np.array([1.05, 5.0]), "hold").tolist() == [True, False]


def test_params_json_roundtrip(tmp_path):
    p = StageParams(near_thr=0.7, exhale_max=3.0)
    f = tmp_path / "p.json"
    f.write_text(json.dumps({"params": p.to_dict(), "source": "test", "unknown": 1}))
    assert stages.load_params(f) == p
    assert stages.load_params(tmp_path / "missing.json") == StageParams()


def _put(seq, idx, x, y, vis=0.99):
    """Pose landmark ``idx`` at pixel (x, y) (scalars or [T]) with the given visibility."""
    seq.pose[:, idx, 0], seq.pose[:, idx, 1] = np.asarray(x) / seq.width, np.asarray(y) / seq.height
    seq.pose[:, idx, 2:] = [0.0, vis, 0.99]


def _put_face(seq, mesh_idx, x, y):
    k = pose.FACE_IDX.index(mesh_idx)
    seq.face[:, k, 0], seq.face[:, k, 1], seq.face[:, k, 2] = x / seq.width, y / seq.height, 0.0


def _put_hand(seq, slot, x, y, frames=slice(None)):
    """Hand-model hand in ``slot``: 21 points from (x, y) (the wrist, scalars or [T]) 1 px apart towards -y."""
    T = seq.T
    xs = np.broadcast_to(np.asarray(x, np.float64), (T,))[frames]
    ys = np.broadcast_to(np.asarray(y, np.float64), (T,))[frames]
    seq.hands[frames, slot, :, 0] = xs[:, None] / seq.width
    seq.hands[frames, slot, :, 1] = (ys[:, None] - np.arange(21)[None, :]) / seq.height
    seq.hands[frames, slot, :, 2] = 0.0


def _synthetic_pose(T=80, fps=10.0):
    """Frontal person: ears 100 px apart, mouth at (320, 260); right wrist rises to the mouth and back."""
    W, H = 640, 480
    t = np.arange(T) / fps
    seq = pose.PoseSeq(times=t.astype(np.float32), pose=np.full((T, 33, 5), np.nan, np.float32),
                       face=np.full((T, 12, 3), np.nan, np.float32), blend=np.full((T, 52), np.nan, np.float32),
                       hands=np.full((T, 2, 21, 3), np.nan, np.float32), blend_names=[""] * 52, width=W,
                       height=H, src_fps=30.0, sample_fps=fps, n_src_frames=T * 3)
    _put(seq, pose.NOSE, 320, 240)
    _put(seq, pose.L_EAR, 370, 230)
    _put(seq, pose.R_EAR, 270, 230)
    _put(seq, pose.MOUTH_L, 335, 260)
    _put(seq, pose.MOUTH_R, 305, 260)
    _put(seq, pose.L_WRIST, 420, 450)
    ry = np.interp(t, [0, 2, 2.8, 4.8, 5.6, 8], [450, 450, 275, 275, 450, 450])
    for i in pose.HAND_POINTS[1]:
        _put(seq, i, np.full(T, 320.0), ry)
    return seq


def test_compute_signals_and_analyze_pose_on_synthetic_pose():
    seq = _synthetic_pose()
    sig, res = stages.analyze_pose(seq, P)
    assert sig.head_w == pytest.approx(100.0, rel=1e-3)
    assert np.nanmin(sig.d) == pytest.approx(0.15, abs=0.02)
    assert np.nanmax(sig.d) > 1.5
    assert sig.side[35] == 1
    assert sig.hand_above[35] < 0                 # hand slightly below the mouth centre
    assert sig.head_pitch[0] == pytest.approx(-0.1, abs=1e-3)
    assert not sig.face_ok.any() and sig.pose_ok.all()
    assert len(res.cycles) == 1 and res.cycles[0]["raise"] and res.cycles[0]["lower"]


def test_hand_model_attached_to_nearest_wrist():
    """Hand-model points stored in the 'left' slot but lying on the right wrist belong to the right side."""
    seq = _synthetic_pose()
    W, H = seq.width, seq.height
    seq.hands[:, 0, :, 0] = seq.pose[:, pose.R_WRIST, 0][:, None] + (np.arange(21) - 10)[None, :] / W
    seq.hands[:, 0, :, 1] = seq.pose[:, pose.R_WRIST, 1][:, None] - np.arange(21)[None, :] / H
    seq.hands[:, 0, :, 2] = 0.0
    sig = compute_signals(seq)
    assert sig.side[35] == 1
    assert np.nanmin(sig.d_side[:, 0]) > 1.0 and np.nanmin(sig.d_side[:, 1]) < 0.2


def test_no_face_pose_gives_nan_signal():
    seq = _synthetic_pose()
    seq.pose[:, :11, 3] = 0.0                       # head landmarks invisible
    sig, res = stages.analyze_pose(seq, P)
    assert np.isnan(sig.d).all() and res.cycles == []


def test_real_pose_files_if_present():
    files = sorted(glob.glob(str(config.CACHE / "pose" / "kinetics" / "*.npz")))[:5]
    if not files:
        pytest.skip("no pose cache yet")
    for f in files:
        sig, res = stages.analyze_pose(pose.load_pose(f))
        assert len(res.labels) == len(sig.times)
        for c in res.cycles:
            assert c["hold"][1] >= c["hold"][0]
            json.dumps(c)


def test_hidden_wrist_does_not_attract_the_visible_hand():
    """Left pose wrist hidden; the hand model sees the right hand (slot 1) only near the mouth: it stays right."""
    seq = _synthetic_pose()
    seq.pose[:, pose.L_WRIST, 3] = 0.0
    ry = seq.pose[:, pose.R_WRIST, 1] * seq.height
    _put_hand(seq, 1, 320.0, ry - 8, frames=ry < 300)
    hands = geometry.associated_hands(seq)
    assert np.isnan(hands[:, 0]).all() and np.isfinite(hands[ry < 300, 1]).all()
    sig, res = stages.analyze_pose(seq, P)
    assert np.isnan(sig.d_side[:, 0]).all()
    assert len(res.cycles) == 1 and res.cycles[0]["side"] == 1
    assert res.cycles[0]["raise"] is not None and res.cycles[0]["lower"] is not None


def test_hand_on_the_hidden_wrist_side_and_foreign_hands():
    """A hand at the mouth while the right wrist is down: with both pose wrists visible it is another person's hand
    and is dropped; with the left wrist hidden it is attached to the left side. Near the raised right wrist it is the
    right hand."""
    seq = _synthetic_pose()
    _put_hand(seq, 1, 330.0, 262.0)
    down = slice(0, 15)                               # right wrist at y = 450: >= 1.9 head widths from the hand
    hands = geometry.associated_hands(seq)
    assert np.isnan(hands[down]).all() and np.isfinite(hands[35, 1]).all()
    assert np.nanmin(compute_signals(seq).d[down]) > 1.5
    seq.pose[:, pose.L_WRIST, 3] = 0.0
    hands = geometry.associated_hands(seq)
    assert np.isfinite(hands[down, 0]).all() and np.isnan(hands[down, 1]).all() and np.isfinite(hands[35, 1]).all()
    assert np.nanmax(compute_signals(seq).d_side[down, 0]) < 0.2


def test_face_mesh_of_another_person_is_ignored():
    seq = _synthetic_pose()
    seq.blend_names = ["jawOpen", "mouthFunnel", "mouthPucker", "cheekPuff"] + [""] * 48
    seq.blend[:, :4] = 0.5

    def face_at(x, y):
        _put_face(seq, 13, x, y - 3)
        _put_face(seq, 14, x, y + 3)
        _put_face(seq, 1, x, y - 20)

    face_at(321.0, 262.0)                            # the tracked person's face
    sig = compute_signals(seq)
    assert sig.face_ok.all() and np.allclose(sig.jaw_open, 0.5) and np.allclose(sig.lip_gap, 0.06)
    assert np.allclose(sig.mouth[:, 0], 321.0)
    face_at(520.0, 100.0)                            # another face, 2.6 head widths from the pose mouth
    sig = compute_signals(seq)
    assert not sig.face_ok.any() and np.isnan(sig.jaw_open).all() and np.isnan(sig.lip_gap).all()
    assert np.allclose(sig.mouth, [320.0, 260.0])
    assert np.nanmin(sig.d) == pytest.approx(0.15, abs=0.02)
    seq.pose[:, :11, 3] = 0.0                        # no pose head: nothing contradicts the face mesh
    assert geometry.face_matches(seq).all()
    seq.pose[:, pose.MOUTH_L, 3] = seq.pose[:, pose.MOUTH_R, 3] = 0.0
    seq.pose[:, pose.NOSE, 3] = 0.99                 # pose mouth hidden: the nose is the reference
    assert not geometry.face_matches(seq, 100.0).any()


def test_head_width_does_not_shrink_with_yaw():
    """Frontal: ears 100 px, eye-to-mouth 100 / K. Profile: ears 30 px, eye-to-mouth unchanged."""
    seq = _synthetic_pose()
    e2m = 100.0 / geometry.EAR_PER_EYE_MOUTH
    _put(seq, geometry.EYES[0], 335, 260 - e2m)
    _put(seq, geometry.EYES[1], 305, 260 - e2m)
    assert geometry.head_width(seq) == pytest.approx(100.0, rel=1e-3)
    _put(seq, pose.L_EAR, 335, 230)
    _put(seq, pose.R_EAR, 305, 230)
    assert geometry.head_width(seq) == pytest.approx(100.0, rel=1e-3)
    seq.pose[:, pose.R_EAR, 3] = 0.0                 # far ear hidden in profile
    assert geometry.head_width(seq) == pytest.approx(100.0, rel=1e-3)
    seq.pose[:, [geometry.EYES[0], geometry.EYES[1], pose.L_EAR], 3] = 0.0
    assert geometry.head_width(seq) == pytest.approx(2.5 * 30.0)    # mouth-width fallback

