"""Tests for module C: frame-feature preprocessing and the temporal Transformer (synthetic data, CPU)."""
import cv2
import numpy as np
import pytest
import torch

from smokestage import config, frame_features as F, pose as P
from smokestage.models import temporal as TM


def make_seq(T=20, fps=10.0, w=320, h=180, mouth=(160, 60), hand=(200, 90), head=40.0) -> P.PoseSeq:
    """PoseSeq with a fixed mouth (face inner lips), ears one head width apart and a visible right wrist."""
    pose = np.full((T, 33, 5), np.nan, np.float32)
    face = np.full((T, len(P.FACE_IDX), 3), np.nan, np.float32)
    for k, x in ((P.L_EAR, mouth[0] - head / 2), (P.R_EAR, mouth[0] + head / 2)):
        pose[:, k] = [x / w, (mouth[1] - 10) / h, 0, 1, 1]
    pose[:, P.R_WRIST] = [hand[0] / w, hand[1] / h, 0, 1, 1]
    for idx in (13, 14):
        face[:, P.FACE_IDX.index(idx)] = [mouth[0] / w, mouth[1] / h, 0]
    return P.PoseSeq(times=np.arange(T, dtype=np.float32) / fps, pose=pose, face=face,
                     blend=np.full((T, P.N_BLEND), np.nan, np.float32),
                     hands=np.full((T, 2, 21, 3), np.nan, np.float32), blend_names=[""] * P.N_BLEND,
                     width=w, height=h, src_fps=30.0, sample_fps=fps, n_src_frames=T * 3)


def test_fallback_box():
    np.testing.assert_allclose(F.fallback_box(640, 360), [230, 0, 410, 180])
    np.testing.assert_allclose(F.fallback_box(200, 800), [0, 100, 200, 300])


def test_roi_boxes_scaled_to_original_and_gaps():
    seq = make_seq()
    seq.face[5:18] = np.nan  # 1.3 s without a mouth -> beyond MAX_GAP
    times = np.arange(10, dtype=np.float32) / 5.0
    boxes, ok = F.roi_boxes(seq, times, 1280, 720)  # original = 4 x pose frame
    assert ok.tolist() == [True, True, True, False, False, False, False, False, False, True]
    centre = (boxes[ok, :2] + boxes[ok, 2:]) / 2
    np.testing.assert_allclose(centre, np.tile([(160 + 200) / 2 * 4, (60 + 90) / 2 * 4], (ok.sum(), 1)), atol=1)
    side = boxes[ok, 2] - boxes[ok, 0]
    head_w, hand_dist = 40 * 4, np.hypot(40, 30) * 4
    np.testing.assert_allclose(side, max(2.2 * head_w, 1.3 * hand_dist + head_w), rtol=1e-4)  # geometry.roi_box
    np.testing.assert_allclose(boxes[~ok], np.tile(F.fallback_box(1280, 720), ((~ok).sum(), 1)))


def test_roi_boxes_without_pose():
    boxes, ok = F.roi_boxes(None, np.arange(3, dtype=np.float32), 640, 360)
    assert not ok.any() and boxes.shape == (3, 4)


def test_interp_track_linear_inside_short_gap():
    t = np.array([0.0, 0.2, 0.4, 0.6], np.float32)
    xy = np.array([[0, 0], [np.nan, np.nan], [4, 8], [6, 12]], np.float32)
    out = F._interp_track(t, xy, np.array([0.2, 0.5, 0.75, 1.0]))
    np.testing.assert_allclose(out[:2], [[2, 4], [5, 10]], atol=1e-5)
    np.testing.assert_allclose(out[2], [6, 12])          # 0.15 s after the last sample: kept
    assert np.isnan(out[3]).all()                          # 0.4 s after: unknown
    far = F._interp_track(np.array([0.0, 2.0]), np.array([[0, 0], [10, 10]], np.float32), np.array([0.1, 1.0]))
    np.testing.assert_allclose(far[0], [0, 0])             # long gap: nearest sample, no blending
    assert np.isnan(far[1]).all()


def test_crops():
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[300:420, 580:700] = 255  # bright centre square
    g = F.full_frame(frame)
    assert g.shape == (224, 224, 3) and g[112, 112].min() == 255 and g[5, 5].max() == 0
    c = F.crop_square(frame, np.array([1100, 600, 1400, 900], np.float32))  # clipped to 180 x 120, padded
    assert c.shape == (224, 224, 3) and abs((c == F.GREY).all(axis=2).mean() - 1 / 3) < 0.02
    assert (F.crop_square(frame, np.array([10, 10, 11, 11], np.float32)) == F.GREY).all()  # degenerate box


def test_prepare_and_encode_synthetic_video(tmp_path):
    path = tmp_path / "clip.mp4"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (96, 64))
    for i in range(20):
        vw.write(np.full((64, 96, 3), 10 * i, np.uint8))
    vw.release()
    prep = F.prepare_clip(path, None)
    assert len(prep["times"]) == 10 and prep["glob_img"].shape == (10, 224, 224, 3)
    assert not prep["roi_ok"].any() and prep["roi_box"].shape == (10, 4)

    class FakeEncoder:
        def encode(self, images):
            return np.repeat(images.reshape(len(images), -1).mean(1, keepdims=True), F.FEAT_DIM, 1)

    feats = F.encode_clip(prep, FakeEncoder())
    assert feats["glob"].dtype == np.float16 and feats["roi"].shape == (10, F.FEAT_DIM)
    out = F.save_features(feats, tmp_path / "f" / "clip.npz")
    x, times = TM.load_clip_features(out)
    assert x.shape == (10, 2 * F.FEAT_DIM) and np.allclose(times, prep["times"])
    assert not F.load_features(out)["has_pose"]


def test_balanced():
    rows = [{"clip_id": f"{lab}{i}", "label": lab} for lab in "abc" for i in range(5 if lab != "c" else 1)]
    first = F.balanced(rows, 6)
    assert sorted(r["label"] for r in first) == ["a", "a", "a", "b", "b", "c"]
    assert len(F.balanced(rows)) == len(rows)


def small_net():
    torch.manual_seed(0)
    return TM.FrameTransformer(in_dim=16, d_model=32, n_heads=4, ff_dim=64).eval()


def test_transformer_padding_and_time_shift_invariance():
    net = small_net()
    rng = np.random.default_rng(0)
    a = {"x": rng.normal(size=(7, 16)).astype(np.float32), "times": np.arange(7, dtype=np.float32) / 5}
    b = {"x": rng.normal(size=(3, 16)).astype(np.float32), "times": np.arange(3, dtype=np.float32) / 5}
    both = TM.predict(net, [a, b], "cpu")
    alone = np.concatenate([TM.predict(net, [a], "cpu"), TM.predict(net, [b], "cpu")])
    assert both.shape == (2, len(config.CLASSES))
    np.testing.assert_allclose(both, alone, atol=1e-5)
    shifted = TM.predict(net, [dict(a, times=a["times"] + 3.0)], "cpu")
    np.testing.assert_allclose(shifted[0], alone[0], atol=1e-5)


def test_augment_crop_and_drop():
    rng = np.random.default_rng(1)
    x, t = np.arange(50, dtype=np.float32)[:, None], np.arange(50, dtype=np.float32) / 5
    for _ in range(200):
        out = TM.augment(x, t, rng)
        n = len(out["times"])
        assert 1 <= n <= 50 and np.all(np.diff(out["times"]) > 0)
        assert out["times"][-1] - out["times"][0] >= (30 - 1) / 5 - 1e-6  # span of a >= 60 % crop
    assert len(TM.augment(x[:1], t[:1], rng)["times"]) == 1


def test_mask_strategies():
    x = np.arange(6, dtype=np.float32)[:, None].repeat(2, 1)
    inp = {"x": x, "times": np.arange(6, dtype=np.float32)}
    neutral = np.array([-1, -1], np.float32)
    m = np.array([1, 0, 1, 1, 0, 1], bool)
    fr = TM.mask_steps(inp, m, "freeze", neutral)
    assert fr["x"][:, 0].tolist() == [1, 1, 1, 1, 4, 4]
    ne = TM.mask_steps(inp, m, "neutral", neutral)
    assert ne["x"][:, 0].tolist() == [-1, 1, -1, -1, 4, -1]
    dr = TM.mask_steps(inp, m, "drop", neutral)
    assert dr["times"].tolist() == [1, 4] and dr["x"][:, 0].tolist() == [1, 4]
    assert (TM.mask_steps(inp, np.ones(6, bool), "freeze", neutral)["x"] == -1).all()
    assert inp["x"][:, 0].tolist() == [0, 1, 2, 3, 4, 5]  # input untouched
    with pytest.raises(ValueError):
        TM.mask_steps(inp, m, "blur", neutral)
    with pytest.raises(ValueError):
        TM.mask_steps(inp, m[:3], "drop", neutral)


def test_frames_clip_model(tmp_path, monkeypatch):
    torch.manual_seed(0)
    net = TM.FrameTransformer(d_model=32, n_heads=4, ff_dim=64)
    ck = tmp_path / "seed0.pt"
    torch.save({"state_dict": net.state_dict(), "hparams": net.hparams}, ck)
    rng = np.random.default_rng(0)
    neutral = {"glob": rng.random(F.FEAT_DIM).astype(np.float32)}
    neutral["roi"] = neutral["glob"].copy()
    F.save_features(neutral, tmp_path / "neutral.npz")
    monkeypatch.setattr(F, "NEUTRAL_PATH", tmp_path / "neutral.npz")
    T = 12
    feats = {"times": np.arange(T, dtype=np.float32) / 5, "glob": rng.random((T, F.FEAT_DIM)).astype(np.float16),
             "roi": rng.random((T, F.FEAT_DIM)).astype(np.float16)}
    npz = F.save_features(feats, tmp_path / "upload.npz")

    model = TM.FramesClipModel(seed=0, device="cpu", checkpoint=ck)
    assert model.name == "frames"
    inp = model.load_inputs({"frames_npz": str(npz)})
    assert inp["x"].shape == (T, 2 * F.FEAT_DIM) and inp["x"].dtype == np.float32
    m = np.zeros(T, bool)
    m[3:7] = True
    batch = [inp] + [model.mask(inp, m, s) for s in ("freeze", "neutral", "drop")]
    batch.append(model.mask(inp, np.ones(T, bool), "drop"))  # empty -> one neutral step
    logits = model.predict_logits(batch)
    assert logits.shape == (5, len(config.CLASSES)) and np.isfinite(logits).all()
    np.testing.assert_allclose(logits[1], model.predict_logits([batch[1]])[0], atol=1e-5)
    np.testing.assert_allclose(model.mask(inp, m, "neutral")["x"][4], np.concatenate([neutral["glob"]] * 2))
    with pytest.raises(FileNotFoundError):
        TM.FramesClipModel(seed=0, device="cpu", checkpoint=tmp_path / "missing.pt")


def test_frames_model_neutral_from_checkpoint_or_lazily(tmp_path, monkeypatch):
    """The checkpoint carries the grey-image features; an older checkpoint reads neutral.npz only when needed."""
    torch.manual_seed(0)
    net = TM.FrameTransformer(d_model=32, n_heads=4, ff_dim=64)
    neutral = np.linspace(-1, 1, 2 * F.FEAT_DIM, dtype=np.float32)
    torch.save({"state_dict": net.state_dict(), "hparams": net.hparams, "neutral": torch.from_numpy(neutral)},
               tmp_path / "new.pt")
    torch.save({"state_dict": net.state_dict(), "hparams": net.hparams}, tmp_path / "old.pt")
    monkeypatch.setattr(F, "NEUTRAL_PATH", tmp_path / "missing" / "neutral.npz")
    rng = np.random.default_rng(0)
    inp = {"x": rng.random((6, 2 * F.FEAT_DIM)).astype(np.float32), "times": np.arange(6, dtype=np.float32) / 5}
    m = np.array([0, 1, 1, 0, 0, 0], bool)

    new = TM.FramesClipModel(device="cpu", checkpoint=tmp_path / "new.pt")
    np.testing.assert_array_equal(new.mask(inp, m, "neutral")["x"][1], neutral)
    assert new.predict_logits([inp, new.mask(inp, np.ones(6, bool), "drop")]).shape == (2, len(config.CLASSES))

    old = TM.FramesClipModel(device="cpu", checkpoint=tmp_path / "old.pt")
    unmasked = old.predict_logits([inp, old.mask(inp, m, "freeze"), old.mask(inp, m, "drop")])
    np.testing.assert_allclose(unmasked, new.predict_logits([inp, new.mask(inp, m, "freeze"),
                                                              new.mask(inp, m, "drop")]), atol=1e-6)
    with pytest.raises(FileNotFoundError):
        old.mask(inp, m, "neutral")


def test_prepare_clip_max_side_and_window(tmp_path):
    """Frames are shrunk to MAX_SIDE (boxes and size still in original pixels); a window keeps only its frames."""
    path = tmp_path / "wide.mp4"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (640, 320))
    for i in range(30):
        vw.write(np.full((320, 640, 3), 8 * i, np.uint8))
    vw.release()
    seq = make_seq(T=30, w=160, h=80, mouth=(80, 30), hand=(100, 45), head=20.0)
    full = F.prepare_clip(path, seq, max_side=10000)
    small = F.prepare_clip(path, seq, max_side=320)
    assert (small["width"], small["height"], small["max_side"]) == (640, 320, 320)
    np.testing.assert_allclose(small["roi_box"], full["roi_box"], atol=1.0)
    assert np.abs(small["roi_img"].astype(int) - full["roi_img"].astype(int)).mean() < 2
    win = F.prepare_clip(path, seq, max_side=320, window=(1.0, 2.0))
    np.testing.assert_allclose(win["times"], [1.0, 1.2, 1.4, 1.6, 1.8], atol=1e-6)
    np.testing.assert_array_equal(win["roi_img"], small["roi_img"][5:10])
    assert F.prepare_clip(path, seq)["max_side"] == F.MAX_SIDE == 1280
