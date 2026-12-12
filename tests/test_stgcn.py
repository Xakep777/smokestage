"""Tests for module D: ST-GCN (smokestage/models/stgcn.py) and R(2+1)D (smokestage/models/r2plus1d.py)."""
from smokestage import config, pose as P  # first: model caches inside the project
from smokestage.models import r2plus1d as R
from smokestage.models import stgcn as S

import cv2
import numpy as np
import pytest
import torch

CPU = torch.device("cpu")


def make_seq(T=30, width=640, height=480, missing=()) -> P.PoseSeq:
    """Person facing the camera: mouth corners at (300, 200) / (340, 200), ears 100 px apart, wrist moving."""
    pose = np.zeros((T, 33, 5), np.float32)
    pose[..., 3:] = 0.9
    pts = {P.MOUTH_L: (300, 200), P.MOUTH_R: (340, 200), P.L_EAR: (270, 170), P.R_EAR: (370, 170),
           P.NOSE: (320, 170), P.L_SHOULDER: (220, 300), P.R_SHOULDER: (420, 300),
           2: (305, 170), 5: (335, 170)}  # pose eye centres (used by geometry.head_width)
    for j, (x, y) in pts.items():
        pose[:, j, 0], pose[:, j, 1] = x / width, y / height
    pose[:, P.R_WRIST, 0] = 400 / width
    pose[:, P.R_WRIST, 1] = np.linspace(400, 220, T) / height
    for t in missing:
        pose[t] = np.nan
    nan = np.float32(np.nan)
    return P.PoseSeq(times=np.arange(T, dtype=np.float32) * 0.1, pose=pose,
                     face=np.full((T, 12, 3), nan), blend=np.full((T, 52), nan),
                     hands=np.full((T, 2, 21, 3), nan), blend_names=[""] * 52, width=width, height=height,
                     src_fps=30.0, sample_fps=10.0, n_src_frames=T * 3)


# ---------------------------------------------------------------------------------------------------- ST-GCN

def test_partition_is_normalised_and_connected():
    A = S.spatial_partition()
    assert A.shape == (3, S.V, S.V)
    np.testing.assert_allclose(A.sum(axis=(0, 1)), 1.0, atol=1e-6)          # A D^-1: columns sum to 1
    np.testing.assert_allclose(np.diag(A[0]), 1.0 / A.astype(bool).sum(axis=(0, 1)), atol=1e-6)
    reach = (A.sum(0) > 0).astype(float)
    assert (np.linalg.matrix_power(reach, S.V) > 0).all()                    # one connected graph


def test_pose_to_joints_normalisation_and_missing():
    seq = make_seq(missing=(5,))
    j = S.pose_to_joints(seq)
    assert j.shape == (30, S.V, 3)
    head_w = 100.0                                                             # ear to ear
    np.testing.assert_allclose(j[0, P.MOUTH_L, :2], [-20 / head_w, 0.0], atol=1e-5)
    np.testing.assert_allclose(j[0, P.L_SHOULDER, :2], [-100 / head_w, 100 / head_w], atol=1e-5)
    np.testing.assert_allclose(j[-1, P.R_WRIST, :2], [80 / head_w, 20 / head_w], atol=1e-5)
    assert np.all(j[:, S.MOUTH, :2] == 0) and j[0, S.MOUTH, 2] == 1.0
    assert np.all(j[5] == 0)                                                   # no person -> zeros, visibility 0
    np.testing.assert_allclose(j[0, :S.N_BODY, 2], 0.9)


def test_fit_length_pads_and_crops():
    joints = np.ones((30, S.V, 3), np.float32)
    x, t, n = S.fit_length(joints, np.arange(30, dtype=np.float32) * 0.1)
    assert x.shape == (3, S.T_STEPS, S.V) and n == 30
    assert np.all(x[:, 30:] == 0) and np.all(x[:, :30] == 1)
    assert np.all(np.diff(t) > 0) and t[30] > 2.9
    x2, t2, n2 = S.fit_length(np.ones((101, S.V, 3), np.float32), np.arange(101, dtype=np.float32) * 0.1)
    assert x2.shape[1] == 100 and n2 == 100 and t2[0] == pytest.approx(0.0)


def test_freeze_source():
    m = np.array([1, 1, 0, 0, 1, 1, 0, 1], bool)
    assert S.freeze_source(m).tolist() == [2, 2, 2, 3, 3, 3, 6, 6]
    assert S.freeze_source(np.ones(4, bool)) is None


def test_mask_strategies():
    inp = S.inputs_from_pose(make_seq(T=30))
    x = inp["x"]
    m = np.zeros(S.T_STEPS, bool)
    m[10:15] = True
    m[50:60] = True                                                            # padding: must be ignored
    fr = S.mask_steps(inp, m, "freeze")["x"]
    assert np.all(fr[:, 10:15] == x[:, 9:10]) and np.all(fr[:, 50:60] == 0)
    ne = S.mask_steps(inp, m, "neutral")["x"]
    assert np.all(ne[:, 10:15] == 0) and np.array_equal(ne[:, :10], x[:, :10])
    dr = S.mask_steps(inp, m, "drop")
    assert dr["n_valid"] == 25 and np.array_equal(dr["x"][:, 10], x[:, 15]) and np.all(dr["x"][:, 25:] == 0)
    assert dr["times"][10] == pytest.approx(inp["times"][15]) and np.all(np.diff(dr["times"]) > 0)
    with pytest.raises(ValueError):
        S.mask_steps(inp, m, "blur")


def test_augment_keeps_missing_zero_and_mirrors():
    inp = S.inputs_from_pose(make_seq(T=30))
    rng = np.random.default_rng(0)
    for _ in range(20):
        a = S.augment(inp["x"], inp["n_valid"], rng)
        assert a.shape == inp["x"].shape and a.dtype == np.float32
        assert np.all(a[:, 30:] == 0)                                          # padding stays empty
        shoulders = [np.linalg.norm(v[:2, 0, P.L_SHOULDER] - v[:2, 0, P.R_SHOULDER]) for v in (inp["x"], a)]
        assert 0.9 * shoulders[0] - 1e-5 <= shoulders[1] <= 1.1 * shoulders[0] + 1e-5   # rigid + scale only
    perm = S.MIRROR_PERM
    assert perm[P.L_WRIST] == P.R_WRIST and perm[S.MOUTH] == S.MOUTH and np.array_equal(perm[perm], np.arange(S.V))


def test_stgcn_forward_and_clip_model(tmp_path):
    torch.manual_seed(0)
    net = S.STGCN(blocks=((16, 1), (32, 2), (32, 1)))
    out = net(torch.zeros(2, 3, S.T_STEPS, S.V))
    assert out.shape == (2, len(config.CLASSES))
    P.save_pose(make_seq(T=40), tmp_path / "pose.npz")
    model = S.StgcnClipModel(seed=0, device="cpu", checkpoint=tmp_path / "missing.pt")
    inp = model.load_inputs({"clip_id": "upload", "dataset": "upload", "pose_npz": str(tmp_path / "pose.npz")})
    assert inp["x"].shape == (3, S.T_STEPS, S.V) and inp["times"].shape == (S.T_STEPS,)
    with pytest.raises(FileNotFoundError):
        model.predict_logits([inp])
    model.net = net
    logits = model.predict_logits([inp, model.mask(inp, np.arange(S.T_STEPS) < 20, "drop")])
    assert logits.shape == (2, 9) and np.isfinite(logits).all()
    torch.save({"state_dict": net.state_dict(), "kwargs": net.kwargs}, tmp_path / "seed0.pt")
    again = S.StgcnClipModel(device="cpu", checkpoint=tmp_path / "seed0.pt").predict_logits([inp])
    np.testing.assert_allclose(again, logits[:1], atol=1e-5)


# ---------------------------------------------------------------------------------------------------- R(2+1)D

def write_video(path, n=60, fps=10.0, size=(160, 120)):
    """Frame k is filled with grey level 4k, so the decoded colour identifies the frame."""
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for k in range(n):
        w.write(np.full((size[1], size[0], 3), 4 * k, np.uint8))
    w.release()


def test_window_and_square_frame():
    t = R.window_times(1.0, 7.4)
    assert len(t) == R.N_FRAMES and t[0] == pytest.approx(1.2) and t[-1] == pytest.approx(7.2)
    assert R.centre_window(10.0) == pytest.approx((1.8, 8.2))
    assert R.centre_window(4.0) == (0.0, 4.0)
    sq = R.square_frame(np.zeros((360, 640, 3), np.uint8))
    assert sq.shape == (R.SIDE, R.SIDE, 3)


def test_build_r3d_frames_reads_the_right_frames(tmp_path):
    video = tmp_path / "v.mp4"
    write_video(video)                                                         # 6 s at 10 fps
    d = R.build_r3d_frames(video, duration=6.0, window=(0.0, 3.2))
    assert d["frames"].shape == (R.N_FRAMES, R.SIDE, R.SIDE, 3) and d["frames"].dtype == np.uint8
    expected = np.floor(R.window_times(0.0, 3.2).astype(np.float64) * 10 + 1e-4).astype(int)
    np.testing.assert_allclose(d["times"], expected / 10.0, atol=1e-6)
    np.testing.assert_allclose(d["frames"][:, 64, 64, 0], 4 * expected, atol=6)   # codec noise
    centre = R.build_r3d_frames(video)                                         # no stages -> clip centre
    np.testing.assert_allclose(centre["window"], (0.0, 6.0), atol=0.01)
    late = R.read_frames_at(video, np.array([5.9, 9.0]))                      # past the end -> last frame
    assert late[1][1] == pytest.approx(5.9)


def test_r3d_masks():
    x = np.stack([np.full((R.SIDE, R.SIDE, 3), k, np.uint8) for k in range(R.N_FRAMES)])
    inp = {"x": x, "times": np.arange(R.N_FRAMES, dtype=np.float32)}
    m = np.zeros(R.N_FRAMES, bool)
    m[4:8] = True
    fr = R.mask_frames(inp, m, "freeze")["x"]
    assert fr[:, 0, 0, 0].tolist()[3:9] == [3, 3, 3, 3, 3, 8]
    ne = R.mask_frames(inp, m, "neutral")["x"]
    assert np.all(ne[5, 0, 0] == R.MEAN_RGB) and ne[3, 0, 0, 0] == 3
    dr = R.mask_frames(inp, m, "drop")
    assert dr["x"].shape == x.shape and not set(dr["x"][:, 0, 0, 0].tolist()) & {4, 5, 6, 7}
    assert np.all(np.diff(dr["times"]) >= 0)
    assert np.all(R.mask_frames(inp, np.ones(R.N_FRAMES, bool), "drop")["x"] == R.MEAN_RGB)


def test_r3d_input_and_network(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "CROP", 32)                                         # small frames: fast on CPU
    frames = np.full((2, R.N_FRAMES, 40, 40, 3), R.MEAN_RGB, np.uint8)
    xb = R.to_input(frames, CPU)
    assert xb.shape == (2, 3, R.N_FRAMES, R.CROP, R.CROP)
    assert float(xb.abs().max()) < 0.02                                        # mean colour -> ~0
    assert R.to_input(frames, CPU, np.random.default_rng(0)).shape == xb.shape
    net = R.build_net(pretrained=False)
    R.freeze_early(net)
    frozen = [p.requires_grad for n, p in net.named_parameters() if n.startswith(R.FROZEN)]
    assert frozen and not any(frozen) and net.fc.weight.requires_grad
    R.train_mode(net)
    assert net.training and not net.stem.training and net.layer3.training
    model = R.R2plus1dClipModel(device="cpu", checkpoint=tmp_path / "missing.pt")
    with pytest.raises(FileNotFoundError):
        model.predict_logits([])
    model.net = net
    path = tmp_path / "r3d.npz"
    np.savez(path, frames=frames[0], times=np.arange(R.N_FRAMES, dtype=np.float32))
    inp = model.load_inputs({"clip_id": "x", "dataset": "upload", "r3d_npz": str(path)})
    with torch.no_grad():
        assert model.predict_logits([inp]).shape == (1, 9)


@pytest.mark.skipif(not R.WEIGHTS.exists(), reason="Kinetics-400 weights not in the local cache")
def test_pretrained_weights_load_offline():
    net = R.build_net(pretrained=True)
    assert net.fc.out_features == 9
