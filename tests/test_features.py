"""Stage features (smokestage.features), the tabular stage model and the model registry."""
from __future__ import annotations

import glob

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

from smokestage import config, features as F, models, stages
from smokestage.signals import Signals, signals_from_xy
from smokestage.stage_model import StageClipModel, StageFeatureModel, feature_frame, hide_groups

CODE = {s: i for i, s in enumerate(config.STAGES)}
CYCLE = {"raise": (1.0, 2.0), "hold": (2.0, 4.0), "lower": (4.0, 5.0), "exhale": (5.0, 6.5), "min_d": 0.2, "side": 1}


def _signals(t: np.ndarray) -> Signals:
    d = np.interp(t, [0, 1, 2, 4, 5, 10], [3.0, 3.0, 0.2, 0.2, 3.0, 3.0])
    T = len(t)
    hold, exh = (t >= 2) & (t <= 4), (t >= 5) & (t <= 6.5)
    return Signals(times=t, d=d, d_side=np.stack([np.full(T, np.nan), d], 1), side=np.ones(T, np.int8),
                   v=np.gradient(d, t), mouth=np.zeros((T, 2)), hand=np.zeros((T, 2)), head_w=60.0,
                   hand_ear=np.where(hold, 1.5, 2.5), hand_above=np.where(hold, -0.1, -2.0),
                   head_pitch=np.select([hold, exh], [0.3, 0.5], 0.0), jaw_open=np.where(hold, 0.5, 0.1),
                   mouth_funnel=np.where(exh, 0.6, 0.1), mouth_pucker=np.where(hold, 0.4, 0.0),
                   cheek_puff=np.zeros(T), lip_gap=np.where(exh, 0.08, 0.02), face_ok=t < 8.0,
                   pose_ok=np.ones(T, bool), width=640, height=360)


def _result(t: np.ndarray, cycles: list[dict]) -> stages.StageResult:
    labels = np.zeros(len(t), np.int8)
    for stage in ("exhale", "raise", "lower", "hold"):
        for c in cycles:
            if c[stage] is not None:
                labels[(t >= c[stage][0] - 1e-9) & (t <= c[stage][1] + 1e-9)] = CODE[stage]
    return stages.StageResult(times=t, labels=labels, cycles=cycles)


def test_feature_groups_are_consistent():
    assert set(F.FEATURE_GROUPS.values()) == set(F.GROUPS) == set(F.STAGE_GROUPS) | {"rhythm"}
    assert F.FEATURES == list(F.FEATURE_GROUPS) and len(set(F.FEATURES)) == len(F.FEATURES) == 33
    assert not set(F.QUALITY_COLS) & set(F.FEATURES)
    assert set(F.FEATURE_UA) == set(F.FEATURES)
    # hold durations belong to "hold": hiding the hold stage must not leave them readable via rhythm
    assert F.FEATURE_GROUPS["hold_total"] == F.FEATURE_GROUPS["near_frac"] == "hold"
    assert F.GROUP_FEATURES["rhythm"] == ["n_cycles", "cycles_per_10s", "interval_med"]


def test_clip_features_on_known_cycle():
    t = np.arange(100) / 10.0
    sig = _signals(t)
    f = F.clip_features(sig, _result(t, [CYCLE]), {"hold": {"cigarette": 0.83, "vessel": 0.0}}, near_thr=0.6)
    assert list(f) == F.FEATURES + F.QUALITY_COLS
    assert f["raise_dur"] == pytest.approx(1.0) and f["raise_amp"] == pytest.approx(2.8)
    assert f["raise_speed"] == pytest.approx(2.8, rel=1e-6)
    assert f["lower_dur"] == pytest.approx(1.0) and f["lower_amp"] == pytest.approx(2.8)
    assert f["hold_dur_med"] == f["hold_dur_max"] == pytest.approx(2.0)
    assert f["hold_min_d"] == pytest.approx(0.2) and f["hold_d_std"] == pytest.approx(0.0, abs=1e-12)
    assert f["hold_jaw"] == pytest.approx(0.5) and f["hold_pucker"] == pytest.approx(0.4)
    assert f["hold_hand_ear"] == pytest.approx(1.5) and f["hold_hand_above"] == pytest.approx(-0.1)
    assert f["hold_pitch"] == pytest.approx(0.3)                      # relative to the rest baseline 0
    assert f["obj_cigarette"] == pytest.approx(0.83) and f["obj_vessel"] == 0.0 and np.isnan(f["obj_phone"])
    assert f["exh_funnel"] == pytest.approx(0.6) and f["exh_lip_gap"] == pytest.approx(0.08)
    assert f["exh_pitch_delta"] == pytest.approx(0.5) and f["exh_dur"] == pytest.approx(1.5)
    assert f["n_cycles"] == 1 and f["cycles_per_10s"] == pytest.approx(1.0) and np.isnan(f["interval_med"])
    assert f["near_frac"] == pytest.approx(np.mean(sig.d < 0.6)) and f["hold_total"] == pytest.approx(2.0)
    assert f["valid_frac"] == 1.0 and f["face_frac"] == pytest.approx(0.8) and f["pose_frac"] == 1.0
    assert f["head_w_rel"] == pytest.approx(60.0 / 360.0)


def test_absent_stages_give_nan_and_rhythm_counts():
    t = np.arange(100) / 10.0
    sig = _signals(t)
    f = F.clip_features(sig, _result(t, []), None, near_thr=0.6)
    for name, group in F.FEATURE_GROUPS.items():
        if group != "rhythm" and name not in ("hold_total", "near_frac"):
            assert np.isnan(f[name]), name
    assert f["n_cycles"] == 0 and f["cycles_per_10s"] == 0 and f["hold_total"] == 0 and np.isnan(f["interval_med"])
    assert f["near_frac"] == pytest.approx(np.mean(sig.d < 0.6))     # defined without a detected hold
    two = [CYCLE, {**CYCLE, "raise": None, "hold": (7.0, 7.5), "lower": None, "exhale": None}]
    g = F.clip_features(sig, _result(t, two), {"hold": {"cigarette": 0.5}}, near_thr=0.6)
    assert g["n_cycles"] == 2 and g["interval_med"] == pytest.approx(5.0)
    assert g["hold_dur_med"] == pytest.approx(1.25) and g["hold_dur_max"] == pytest.approx(2.0)
    assert g["raise_dur"] == pytest.approx(1.0)                       # cycles without a raise are skipped


def test_raise_lower_use_the_moving_hand():
    """A still hand nearer to the mouth than the moving hand's start must not cap the raise / lower amplitude."""
    t = np.arange(80) / 10.0
    right = np.interp(t, [0, 1, 2, 4, 5, 8], [3.0, 3.0, 0.3, 0.3, 3.0, 3.0])
    feats = []
    for left in (4.0, 1.5):
        sig = signals_from_xy(t, np.stack([np.full(len(t), left), right], 1), head_w=50.0, width=320, height=240)
        res = stages.segment(sig, stages.StageParams(near_thr=0.6))
        assert [c["side"] for c in res.cycles] == [1] and res.cycles[0]["raise"] and res.cycles[0]["lower"]
        feats.append(F.clip_features(sig, res, None, near_thr=0.6))
    for name in ("raise_amp", "raise_speed", "lower_amp", "lower_speed", "raise_dur", "lower_dur"):
        assert feats[1][name] == pytest.approx(feats[0][name]), name
    assert feats[1]["raise_amp"] > 2.0 and feats[1]["lower_amp"] > 2.0
    unknown = [{**c, "side": -1} for c in res.cycles]                  # side unknown: min-over-hands distance
    g = F.clip_features(sig, stages.StageResult(res.times, res.labels, unknown), None, near_thr=0.6)
    assert g["raise_amp"] < 1.3 < feats[1]["raise_amp"]


def test_features_with_stage_module_segmentation():
    t = np.arange(120) / 10.0
    d = np.interp(t, [0, 2, 2.8, 4.7, 5.5, 12], [1.5, 1.5, 0.2, 0.2, 1.5, 1.5])
    sig = signals_from_xy(t, d, head_w=50.0, width=320, height=240)
    res = stages.segment(sig, stages.StageParams(near_thr=0.6))     # fixed, independent of the tuned JSON
    f = F.clip_features(sig, res, None, near_thr=0.6)
    assert f["n_cycles"] == len(res.cycles) == 1
    assert 1.0 < f["hold_dur_med"] < 3.0 and np.isfinite(f["hold_min_d"])
    assert np.isnan(f["hold_jaw"])                                     # no face in signals_from_xy


@pytest.mark.parametrize("path", sorted(glob.glob(str(config.CACHE / "pose" / "kinetics" / "*.npz")))[:3])
def test_features_for_real_pose_files(path):
    clip_id = path.rsplit("/", 1)[1][:-4]
    f = F.features_for_clip(clip_id, "kinetics")
    assert list(f) == F.FEATURES + F.QUALITY_COLS
    assert 0 <= f["valid_frac"] <= 1 and f["n_cycles"] >= 0


def _toy_table(n: int = 60, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, len(F.FEATURES))), columns=F.FEATURES)
    y = np.array([0, 1, 3] * (n // 3))
    X["hold_dur_med"] += y
    X.loc[::7, "raise_dur"] = np.nan
    return X, y


def _toy_model(seed: int = 0) -> StageFeatureModel:
    X, y = _toy_table(seed=seed)
    clf = HistGradientBoostingClassifier(max_iter=20, early_stopping=False, random_state=seed)
    return StageFeatureModel(clf).fit(X, y)


def test_stage_feature_model_logits_and_roundtrip(tmp_path):
    model = _toy_model()
    X, _ = _toy_table(seed=1)
    lg = model.predict_logits(X)
    assert lg.shape == (len(X), len(config.CLASSES))
    np.testing.assert_allclose(np.exp(lg[:, [0, 1, 3]]).sum(1), 1.0, atol=1e-6)
    assert (lg[:, 2] < -20).all()                                      # class never seen in training
    model.save(tmp_path / "m.joblib")
    np.testing.assert_allclose(StageFeatureModel.load(tmp_path / "m.joblib").predict_logits(X), lg)
    shuffled = X[F.FEATURES[::-1]]                                     # column order does not matter
    np.testing.assert_allclose(model.predict_logits(shuffled), lg)


def test_fit_skips_features_never_observed():
    X, y = _toy_table()
    X["obj_cigarette"] = np.nan                                       # detector has not run yet
    model = StageFeatureModel(HistGradientBoostingClassifier(max_iter=10, early_stopping=False)).fit(X, y)
    assert "obj_cigarette" not in model.features and len(model.features) == len(F.FEATURES) - 1
    assert model.predict_logits(X.assign(obj_cigarette=0.9)).shape == (len(X), len(config.CLASSES))


def test_hide_groups():
    X, _ = _toy_table()
    hold_cols = [c for c in F.FEATURES if F.FEATURE_GROUPS[c] == "hold"]
    other = [c for c in F.FEATURES if c not in hold_cols]
    a = hide_groups(X, ["hold"], "absent")
    assert a[hold_cols].isna().all().all() and a[other].equals(X[other])
    p = hide_groups(X, ["hold"], "permute", np.random.default_rng(0))
    assert p[other].equals(X[other])
    src = [int(np.flatnonzero(X["hold_dur_med"].to_numpy() == v)[0]) for v in p["hold_dur_med"]]
    assert sorted(src) == list(range(len(X))) and src != list(range(len(X)))
    np.testing.assert_allclose(p[hold_cols].to_numpy(), X[hold_cols].to_numpy()[src])   # the group moves together
    with pytest.raises(ValueError):
        hide_groups(X, ["hold"], "blur")


def test_stage_clip_model_and_registry(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CHECKPOINTS", tmp_path)
    _toy_model().save(tmp_path / "stage" / "seed3.joblib")
    (tmp_path / "stgcn").mkdir()
    (tmp_path / "stgcn" / "seed1.pt").write_bytes(b"")
    assert models.available_seeds("stage") == [3] and models.available_seeds("stgcn") == [1]
    assert models.available_seeds("frames") == []
    X, _ = _toy_table(seed=2)
    table = X.head(2).assign(clip_id=["a", "b"], valid_frac=1.0)
    table.to_csv(tmp_path / "features.csv", index=False)
    m = models.get_model("stage", seed=3)
    m.features_csv = tmp_path / "features.csv"
    from_dict = m.load_inputs({"clip_id": "upload", "dataset": "upload", "features": X.iloc[0].to_dict()})
    from_csv = m.load_inputs({"clip_id": "a", "dataset": "kinetics"})
    assert list(from_dict["x"].columns) == F.FEATURES and len(from_dict["times"]) == 0
    lg = m.predict_logits([from_dict, from_csv])
    np.testing.assert_allclose(lg[0], lg[1], atol=1e-9)
    assert m.mask(from_dict, np.zeros(0, bool), "freeze") is from_dict
    with pytest.raises(ValueError):
        m.mask(from_dict, np.ones(3, bool), "freeze")
    hidden = m.mask_stages(from_dict, ["exhale"])
    assert hidden["x"][[c for c in F.FEATURES if F.FEATURE_GROUPS[c] == "exhale"]].isna().all().all()
    with pytest.raises(ValueError):
        models.get_model("nope")
    assert isinstance(m, StageClipModel)
    assert feature_frame([{"hold_dur_med": 1.0}]).shape == (1, len(F.FEATURES))
