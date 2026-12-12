"""Tests of smokestage.infer (analyzer plumbing, Shapley, texts) and the Flask site (mock and real analyzer, the
«Експерименти» page built from result files, the «Про метод» novelty text)."""
from __future__ import annotations

import io
import json
import re
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pytest

from smokestage import config, infer
from smokestage import pose as P
from smokestage.stages import main_window
from webapp import mdlite, views
from webapp.app import create_app

BANNED = ("не впевнений", "Не впевнений", "не знаю")


def make_video(path: Path, seconds: float = 5.0, fps: int = 10, size=(320, 240)) -> Path:
    """Tiny synthetic clip (a moving square), written with OpenCV."""
    w, h = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for k in range(int(seconds * fps)):
        fr = np.full((h, w, 3), 230, np.uint8)
        x = 20 + 5 * k
        cv2.rectangle(fr, (x, 80), (x + 40, 120), (60, 40, 160), -1)
        writer.write(fr)
    writer.release()
    assert path.stat().st_size > 0
    return path


@pytest.fixture()
def video(tmp_path) -> Path:
    return make_video(tmp_path / "clip.mp4")


# ------------------------------------------------------------------------------------------- fake modules A–E

STAGE_SPANS = {"raise": (1.5, 2.0), "hold": (2.0, 3.0), "lower": (3.0, 3.5), "exhale": (3.5, 4.5)}
STAGE_W = {"raise": 0.02, "hold": 0.1, "lower": 0.01, "exhale": 0.05}  # smoking logit per visible step


def stage_codes(times: np.ndarray, offset: float = 0.0) -> np.ndarray:
    codes = np.zeros(len(times), int)
    for s, (t0, t1) in STAGE_SPANS.items():
        codes[(times >= t0 + offset - 1e-6) & (times < t1 + offset - 1e-6)] = config.STAGES.index(s)
    return codes


def fake_analyze_pose(seq, offset: float = 0.0):
    """One gesture cycle at STAGE_SPANS + offset (if the sequence covers it)."""
    times = np.asarray(seq.times, dtype=np.float64)
    labels = stage_codes(times, offset)
    d = np.where(labels == 2, 0.2, 2.4)
    T = len(times)
    sig = types.SimpleNamespace(times=times, d=d, mouth=np.tile([[150.0, 90.0]], (T, 1)),
                                hand=np.tile([[170.0, 150.0]], (T, 1)), head_w=40.0,
                                pose_ok=np.ones(T, bool), face_ok=np.ones(T, bool))
    spans = {s: (t0 + offset, t1 + offset) for s, (t0, t1) in STAGE_SPANS.items()}
    inside = T and times[0] <= spans["raise"][0] and spans["exhale"][1] <= times[-1]
    cycles = [dict(spans, min_d=0.2, side=1)] if inside else []
    return sig, types.SimpleNamespace(times=times, labels=labels, cycles=cycles)


def fake_stage_mask(res, query_times, stage):
    idx = np.abs(np.asarray(res.times)[None, :] - np.asarray(query_times)[:, None]).argmin(axis=1)
    return np.asarray(res.labels)[idx] == config.STAGES.index(stage)


class FakeSeqModel:
    """Additive toy model: smoking logit = sum of stage weights over visible steps, drinking logit = 1."""

    def __init__(self, name):
        self.name = name

    def load_inputs(self, clip):
        assert Path(clip["pose_npz"]).exists()
        times = np.arange(0, 5, 0.1)
        return {"x": stage_codes(times), "times": times}

    def predict_logits(self, inputs):
        out = np.zeros((len(inputs), 9))
        for k, inp in enumerate(inputs):
            out[k, 0] = sum(STAGE_W[config.STAGES[c]] for c in inp["x"] if c)
            out[k, 1] = 1.0
        return out

    def mask(self, inputs, step_mask, strategy):
        assert strategy == "freeze"
        x = inputs["x"].copy()
        x[step_mask] = 0
        return {"x": x, "times": inputs["times"]}


class FakeStageModel:
    name = "stage"

    def load_inputs(self, clip):
        return {"x": clip["features"]}

    def predict_logits(self, inputs):
        return np.array([[2.0, 1.0] + [0.0] * 7 for _ in inputs])

    def mask_stages(self, inputs, stages):
        return inputs                                    # the toy stage model ignores stages


def assert_fused_shapley(r, steps_in):
    """The verdict here is the mean softmax of 2 additive sequence toys + a constant stage toy (fusion unfitted)."""
    from smokestage import fusion

    def margin(visible):
        seq = np.zeros((1, 9))
        seq[0, 0] = sum(STAGE_W[s] * steps_in[s] for s in visible)
        seq[0, 1] = 1.0
        p = fusion.mean_softmax({"frames": seq, "stgcn": seq, "stage": np.array([[2.0, 1.0] + [0.0] * 7])})[0]
        return np.log(p[0]) - np.log(p[1])

    phi = r["stage_contrib"]
    assert sum(phi.values()) == pytest.approx(margin(STAGE_W) - margin([]), abs=1e-3)   # efficiency
    order = sorted(STAGE_W, key=lambda s: STAGE_W[s] * steps_in[s], reverse=True)
    assert sorted(phi, key=phi.get, reverse=True) == order


def fake_get_model(name, seed=0, device=None):
    return FakeStageModel() if name == "stage" else FakeSeqModel(name)


def fake_available_seeds(name):
    return [] if name == "r2plus1d" else [0]


def fake_clip_objects(video_path, seq, stage_result, detector):
    scores = {"cigarette": 0.71, "vessel": 0.02, "phone": 0.0, "utensil": 0.0, "food": 0.0, "toothbrush": 0.0}
    return {"hold": scores, "any": scores, "frames": []}


def fake_clip_features(sig, res, objects):
    return {"hold_dur_max": 1.0, "hold_dur_med": 1.0, "raise_dur": 0.5, "lower_dur": 0.5, "exh_funnel": 0.55,
            "exh_pucker": 0.2, "n_cycles": 1, "obj_cigarette": objects["hold"]["cigarette"],
            "interval_med": float("nan"),
            "valid_frac": 0.9, "face_frac": 0.95, "pose_frac": 1.0}


@pytest.fixture()
def fake_modules(monkeypatch):
    mods = {
        "smokestage.stages": dict(analyze_pose=fake_analyze_pose, stage_mask=fake_stage_mask,
                                  main_window=lambda res, duration, length=6.4: (0.0, min(duration, length)),
                                  DEFAULT_PARAMS=types.SimpleNamespace(near_thr=0.6)),
        "smokestage.features": dict(clip_features=fake_clip_features),
        "smokestage.detect": dict(ObjectDetector=lambda device=None: object(), clip_objects=fake_clip_objects),
        "smokestage.models": dict(get_model=fake_get_model, available_seeds=fake_available_seeds),
    }
    for name, attrs in mods.items():
        monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(__name__=name, **attrs))
    # the ResNet-50 frame encoder is not needed: its import fails, the step is reported, the toy model ignores it
    monkeypatch.setitem(sys.modules, "smokestage.frame_features", None)


def synthetic_seq(seconds: float = 5.0) -> P.PoseSeq:
    T = int(seconds * 10)
    pose = np.full((T, 33, 5), np.nan, np.float32)
    pose[:, :, :] = [0.5, 0.4, 0.0, 0.9, 0.9]
    return P.PoseSeq(times=np.arange(T, dtype=np.float32) / 10, pose=pose,
                     face=np.full((T, 12, 3), 0.5, np.float32), blend=np.zeros((T, 52), np.float32),
                     hands=np.full((T, 2, 21, 3), np.nan, np.float32), blend_names=[""] * 52, width=320, height=240,
                     src_fps=10.0, sample_fps=10.0, n_src_frames=T)


# ------------------------------------------------------------------------------------------- infer: units

def test_shapley_additive_game_is_exact():
    w = {"raise": 0.3, "hold": 1.2, "lower": -0.4, "exhale": 0.7}
    from itertools import combinations
    values = {frozenset(c): 5.0 + sum(w[s] for s in c)
              for k in range(5) for c in combinations(infer.SHAPLEY_STAGES, k)}
    phi = infer.shapley_values(values, infer.SHAPLEY_STAGES)
    assert phi == pytest.approx(w)


def test_shapley_interaction_is_split_and_efficient():
    # v = 1 only when hold and exhale are both visible: the credit is split equally
    from itertools import combinations
    values = {frozenset(c): float({"hold", "exhale"} <= set(c))
              for k in range(5) for c in combinations(infer.SHAPLEY_STAGES, k)}
    phi = infer.shapley_values(values, infer.SHAPLEY_STAGES)
    assert phi["hold"] == pytest.approx(0.5) and phi["exhale"] == pytest.approx(0.5)
    assert sum(phi.values()) == pytest.approx(values[frozenset(infer.SHAPLEY_STAGES)] - values[frozenset()])


def test_texts_numbers_and_verdict():
    assert infer.fmt_num(1.94) == "1,9" and infer.fmt_num(-0.5, 2) == "−0,50"
    assert [infer.times_uk(n) for n in (1, 2, 5, 21, 11)] == ["один раз", "2 рази", "5 разів", "21 раз", "11 разів"]
    assert infer.verdict_sentence("smoking", None) == "На відео — куріння."
    assert infer.verdict_sentence("drinking", {"vessel": 0.6}) == "Не куріння: людина п'є з чашки, склянки чи пляшки."
    assert infer.verdict_sentence("drinking", {"vessel": 0.1}) == "Не куріння: людина п'є."
    feats = {"hold_dur_max": 1.9, "exh_funnel": 0.62, "raise_dur": 0.8, "lower_dur": 0.8}
    cycles = [{"raise": [1, 2], "hold": [2, 3.9], "lower": [3.9, 4.7], "exhale": [4.7, 6]}]
    lines = infer.explain(feats, cycles, {"raise": 0.05, "hold": 0.41, "lower": 0.08, "exhale": 0.22}, "пиття",
                          {"hold": {"cigarette": 0.83}})
    text = " ".join(lines)
    assert "сигарету (впевненість детектора 0,83)" in text and "1,9 с" in text and "трубочкою" in text
    assert "найсильніше свідчив на користь «куріння»" in text
    no_gesture = infer.explain({}, [], None, None, None)
    assert len(no_gesture) == 1 and "не наблизилась" in no_gesture[0]


def test_jsonable_handles_numpy_and_nan():
    out = infer.jsonable({"a": np.float32(1.5), "b": [np.nan, np.int64(3)], "c": (1, 2), "d": np.arange(2)})
    assert out == {"a": 1.5, "b": [None, 3], "c": [1, 2], "d": [0, 1]}
    json.dumps(out, allow_nan=False)


# ------------------------------------------------------------------------------------------- infer: whole analysis

def test_analyze_full_pipeline_with_fake_modules(tmp_path, video, fake_modules, monkeypatch):
    an = infer.Analyzer(fusion_dir=tmp_path / "no_fusion")
    monkeypatch.setattr(an, "_extract_pose", lambda v: synthetic_seq(5.0))
    r = an.analyze(video, tmp_path / "work")
    json.dumps(r, allow_nan=False)
    assert r["ok"] and r["error"] is None
    assert r["verdict"]["class"] == "smoking" and r["verdict"]["sentence"] == "На відео — куріння."
    assert set(r["models"]) == {"stage", "frames", "stgcn"}            # r2plus1d has no checkpoint -> skipped
    assert r["fusion_method"] == "mean"                                   # fusion not fitted -> mean of models
    assert r["verdict"]["reliability"] in ("середня", "знижена")         # ... and the level is capped
    assert not any(b in r["verdict"]["reliability_reason"] for b in BANNED)
    assert any("Поєднання моделей ще не навчене" in w for w in r["warnings"])
    # Shapley on the fused margin: efficiency and the stage order of the additive toy models
    steps_in = {s: int(round((t1 - t0) * 10)) for s, (t0, t1) in STAGE_SPANS.items()}
    assert_fused_shapley(r, steps_in)
    assert r["key_stage"] == "hold" and r["stage_contrib_pair"] == ["smoking", "drinking"]
    assert r["stage_contrib_models"] == ["frames", "stage", "stgcn"]
    assert any("сигарету" in s for s in r["explanation"])
    assert {k["stage"] for k in r["keyframes"]} == set(STAGE_SPANS)
    for kf in r["keyframes"]:
        assert (tmp_path / "work" / kf["file"]).stat().st_size > 0
    assert len(r["timeline"]["times"]) == len(r["timeline"]["d"]) == len(r["timeline"]["labels"]) == 50
    failed = {s["step"] for s in r["steps"] if not s["ok"]}
    assert failed == {"frame_features", "model:r2plus1d"}
    assert (tmp_path / "work" / "pose.npz").exists() and (tmp_path / "work" / "features.json").exists()
    assert r["analysis_window"] == [0.0, 5.0] and not any("фрагмента" in w for w in r["warnings"])


def test_analyze_with_fitted_fusion(tmp_path, video, fake_modules, monkeypatch):
    """Module E's fitted fusion (logistic regression saved by Fusion.save) is used when all its models answer."""
    from sklearn.linear_model import LogisticRegression

    from smokestage import fusion

    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(90, 27)), np.arange(90) % 9
    X[:, 0] += 3 * (y == 0)                                      # smoking logit of the first model matters
    fu = fusion.Fusion(["stage", "frames", "stgcn"], LogisticRegression(max_iter=500).fit(X, y),
                       {"t_high": 0.5, "a_high": 0.5, "t_low": 0.2, "q_min": 0.1})
    fu.save(tmp_path / "fusion")
    (tmp_path / "fusion" / "reliability.json").write_text(json.dumps({"thresholds": fu.thresholds}))
    an = infer.Analyzer(fusion_dir=tmp_path / "fusion")
    monkeypatch.setattr(an, "_extract_pose", lambda v: synthetic_seq(5.0))
    r = an.analyze(video, tmp_path / "work")
    assert r["ok"] and r["fusion_method"] == "lr"
    assert sum(r["verdict"]["probs"].values()) == pytest.approx(1.0, abs=1e-3)
    assert r["verdict"]["reliability"] in ("висока", "середня", "знижена")
    assert not any("ще не навчене" in w for w in r["warnings"])


def test_analyze_long_video_uses_one_training_length_window(tmp_path, fake_modules, monkeypatch):
    """A 30 s upload with one gesture at 21.5–24.5 s: every model input comes from the 10 s window around it."""
    offset, seen = 20.0, {}
    stages_fake = sys.modules["smokestage.stages"]
    monkeypatch.setattr(stages_fake, "analyze_pose", lambda seq: fake_analyze_pose(seq, offset))
    monkeypatch.setattr(stages_fake, "main_window", main_window)

    class PoseModel(FakeSeqModel):
        def load_inputs(self, clip):
            times = np.asarray(P.load_pose(clip["pose_npz"]).times, np.float64)
            seen[self.name] = times
            return {"x": stage_codes(times, offset), "times": times}

    def clip_features(sig, res, objects):
        seen["features"] = np.asarray(sig.times)
        return fake_clip_features(sig, res, objects)

    def clip_objects(video_path, seq, stage_result, detector):
        seen["objects"] = np.asarray(seq.times)
        return fake_clip_objects(video_path, seq, stage_result, detector)

    monkeypatch.setattr(sys.modules["smokestage.models"], "get_model",
                        lambda name, seed=0, device=None: FakeStageModel() if name == "stage" else PoseModel(name))
    monkeypatch.setattr(sys.modules["smokestage.features"], "clip_features", clip_features)
    monkeypatch.setattr(sys.modules["smokestage.detect"], "clip_objects", clip_objects)
    an = infer.Analyzer(fusion_dir=tmp_path / "no_fusion")
    monkeypatch.setattr(an, "_extract_pose", lambda v: synthetic_seq(30.0))
    monkeypatch.setattr(an, "_frame_features", lambda video, seq, window, work: seen.setdefault(
        "frame_features", (np.asarray(seq.times), window)) and None)
    r = an.analyze(make_video(tmp_path / "long.mp4", seconds=30.0, size=(160, 120)), tmp_path / "work")

    assert r["ok"] and r["video"]["duration"] == 30.0
    assert r["analysis_window"] == [17.5, 27.5]                       # centred on raise start .. lower end
    for key in ("stgcn", "frames", "features", "objects"):
        t = seen[key]
        assert len(t) == 100 and t[0] == pytest.approx(17.5) and t[-1] == pytest.approx(27.4), key
    assert seen["frame_features"][1] == (17.5, 27.5) and len(seen["frame_features"][0]) == 100
    steps_in = {s: int(round((t1 - t0) * 10)) for s, (t0, t1) in STAGE_SPANS.items()}
    assert_fused_shapley(r, steps_in)                                  # Shapley on the window inputs
    note = next(w for w in r["warnings"] if "фрагмента" in w)
    assert "10-секундного фрагмента 17,5–27,5 с навколо головного жесту" in note and "30,0 с" in note
    assert len(r["timeline"]["times"]) == 300 and r["cycles"][0]["hold"] == [22.0, 23.0]
    assert {k["t"] for k in r["keyframes"]} == {21.75, 22.5, 23.25, 24.0}
    assert {s["step"] for s in r["steps"] if s["ok"]} >= {"window_stages", "model:stgcn:seed0", "shapley"}
    assert (tmp_path / "work" / "pose_window.npz").exists()
    html = views.timeline_svg(r["timeline"], 30.0, window=r["analysis_window"])
    assert 'class="win"' in html and "17,5–27,5 с" in html


def test_analyze_caps_decoded_time_without_frame_count(tmp_path, video, fake_modules, monkeypatch):
    """The 60 s cap holds on decoded frames even when the container reports no frame count."""
    assert infer.decoded_seconds(video, 10.0) == pytest.approx(5.0)
    assert 2.0 < infer.decoded_seconds(video, 2.0) <= 2.1                  # stops just past the limit
    real_meta, used = infer.video_meta, []
    monkeypatch.setattr(infer, "video_meta", lambda p: dict(real_meta(p), duration=None, n_frames=0))
    monkeypatch.setattr(infer, "MAX_SECONDS", 3.0)
    an = infer.Analyzer(fusion_dir=tmp_path / "no_fusion")
    monkeypatch.setattr(an, "_extract_pose", lambda v: used.append(Path(v)) or synthetic_seq(3.0))
    r = an.analyze(video, tmp_path / "work")
    assert r["ok"] and used == [tmp_path / "work" / "clip.mp4"]
    assert infer.decoded_seconds(used[0], 10.0) == pytest.approx(3.0)
    assert "Відео довше за 3 с; проаналізовано перші 3 с." in r["warnings"]
    assert any(s["step"] == "trim" and s["ok"] for s in r["steps"])


def fitted_fusion(models, seeds_by_model=None):
    from sklearn.linear_model import LogisticRegression

    from smokestage import fusion

    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(90, 9 * len(models))), np.arange(90) % 9
    fu = fusion.Fusion(models, LogisticRegression(max_iter=500).fit(X, y),
                       {"t_high": 0.5, "a_high": 0.5, "t_low": 0.2, "q_min": 0.1})
    if seeds_by_model is not None:
        fu.seeds_by_model = seeds_by_model
    return fu


def model_steps(r) -> tuple[set, set]:
    ok = {s["step"] for s in r["steps"] if s["step"].startswith("model:") and s["ok"]}
    return ok, {s["step"] for s in r["steps"] if s["step"].startswith("model:") and not s["ok"]}


def test_seeds_follow_the_fitted_fusion(tmp_path, video, fake_modules, monkeypatch):
    have = {"stage": [0, 1, 2], "frames": [0, 1, 2], "stgcn": [0, 1, 2], "r2plus1d": [0]}
    monkeypatch.setattr(sys.modules["smokestage.models"], "available_seeds", lambda name: have[name])

    def run(an, name):
        monkeypatch.setattr(an, "_extract_pose", lambda v: synthetic_seq(5.0))
        return an.analyze(video, tmp_path / name)

    an = infer.Analyzer()
    an._fusion = fitted_fusion(["stage", "frames", "stgcn"],
                               {"stage": [0], "frames": [0, 1, 2], "stgcn": [1, 2, 5]})  # seed 5: no checkpoint
    r = run(an, "fitted")
    assert r["ok"] and r["fusion_method"] == "lr"
    assert model_steps(r) == ({"model:stage:seed0", "model:frames:seed0", "model:frames:seed1",
                               "model:frames:seed2", "model:stgcn:seed1", "model:stgcn:seed2"}, set())

    an = infer.Analyzer()
    an._fusion = fitted_fusion(["stage", "frames", "stgcn"])                     # older file: all checkpoints
    assert model_steps(run(an, "old"))[0] == {f"model:{m}:seed{k}" for m in ("stage", "frames", "stgcn")
                                              for k in range(3)}

    r = run(infer.Analyzer(seeds=(0, 7), fusion_dir=tmp_path / "no_fusion"), "override")
    assert model_steps(r) == ({f"model:{m}:seed0" for m in have}, set())         # seed 7 skipped, not failed
    assert any("Поєднання моделей ще не навчене" in w for w in r["warnings"])

    have["r2plus1d"] = []
    an = infer.Analyzer()
    an._fusion = fitted_fusion(["stage", "frames", "stgcn", "r2plus1d"], {m: [0] for m in have})
    r = run(an, "missing")
    assert r["ok"] and r["fusion_method"] == "mean"
    assert model_steps(r)[1] == {"model:r2plus1d"}
    assert any("Частина моделей, на яких навчено поєднання, недоступна" in w for w in r["warnings"])
    assert views.step_rows([{"step": "model:r2plus1d", "ok": False}])[0]["label"] == "Модель «Відео» (R(2+1)D-18)"


def test_analyze_unreadable_video(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video at all")
    r = infer.Analyzer().analyze(bad, tmp_path / "w")
    assert r["ok"] is False and r["verdict"] is None and "відео" in r["error"]


def test_mock_analyzer_writes_keyframes(tmp_path, video):
    r = infer.Analyzer.from_mock().analyze(video, tmp_path / "m")
    assert r["ok"] and r["mock"] and r["verdict"]["is_smoking"]
    assert r["video"]["width"] == 320
    for kf in r["keyframes"]:
        assert cv2.imread(str(tmp_path / "m" / kf["file"])) is not None
    r2 = infer.Analyzer.from_mock().analyze(None, tmp_path / "demo")
    assert (tmp_path / "demo" / "kf_hold.jpg").exists() and r2["ok"]


def test_mock_fixture_follows_schema():
    r = json.loads(infer.MOCK_PATH.read_text(encoding="utf-8"))
    for key in ("ok", "error", "verdict", "video", "quality", "timeline", "cycles", "stage_contrib", "key_stage",
                "explanation", "features", "keyframes", "models"):
        assert key in r, key
    assert set(r["verdict"]["probs"]) == set(config.CLASSES)
    assert sum(r["verdict"]["probs"].values()) == pytest.approx(1.0, abs=1e-3)
    tl = r["timeline"]
    assert len(tl["times"]) == len(tl["d"]) == len(tl["labels"]) == 100
    assert set(r["stage_contrib"]) == set(infer.SHAPLEY_STAGES)


# ------------------------------------------------------------------------------------------- web: helpers

def test_markdown_renderer():
    md = ("# Підсумок\n\nТекст **жирний** і `код`, <script>.\n\n| Модель | AUC |\n|---|---:|\n| stgcn | 0,81 |\n\n"
          "- пункт 1\n- пункт 2\n\n![рис](fig/a.png)\n")
    html = mdlite.render(md, lambda h: "/results/" + h, heading_shift=1)
    assert "<h2>Підсумок</h2>" in html and "<strong>жирний</strong>" in html and "<code>код</code>" in html
    assert "&lt;script&gt;" in html and "<script>" not in html
    assert '<td class="num">0,81</td>' in html and "<li>пункт 2</li>" in html
    assert 'src="/results/fig/a.png"' in html


def test_timeline_svg():
    tl = {"times": [0.0, 0.1, 0.2, 0.3, 0.4], "d": [2.0, None, 0.3, 0.2, 1.5], "labels": [0, 1, 2, 2, 3],
          "near_thr": 0.6}
    svg = str(views.timeline_svg(tl, 0.5))
    assert svg.startswith("<svg") and svg.endswith("</svg>")
    assert 'class="band band-hold"' in svg and 'class="band band-raise"' in svg and "thr-line" in svg
    assert svg.count(" M") + svg.count('"M') == 2  # the gap splits the curve in two
    assert views.timeline_svg(None) == "" and 'class="win"' not in svg


def test_result_page_marks_the_analysis_window(tmp_path):
    """A result whose models saw only part of the video outlines that part on the timeline and in the legend."""
    r = json.loads(infer.MOCK_PATH.read_text(encoding="utf-8"))
    r["video"]["duration"] = 30.0
    r["analysis_window"] = [17.5, 27.5]
    assert views.result_view(r)["window"] == [17.5, 27.5]
    assert views.result_view(dict(r, analysis_window=[0.0, 30.0]))["window"] is None
    (tmp_path / "up" / "win1").mkdir(parents=True)
    (tmp_path / "up" / "win1" / "result.json").write_text(json.dumps(r, ensure_ascii=False), encoding="utf-8")
    client = create_app(mock=True, uploads_dir=tmp_path / "up", examples_dir=tmp_path / "ex").test_client()
    html = client.get("/result/win1").get_data(as_text=True)
    assert html.count('class="win"') == 2 and "проаналізований фрагмент 17,5–27,5" in html


# ------------------------------------------------------------------------------------------- web: pages

@pytest.fixture()
def mock_client(tmp_path):
    results = tmp_path / "results"
    (results / "significance").mkdir(parents=True)
    (results / "summary.md").write_text("# Підсумок\n\n| Модель | macro-F1 |\n|---|---|\n| fusion | 0,9 |\n"
                                        "\n![криві](stage/history_seed0.png)\n", encoding="utf-8")
    (results / "stage").mkdir()
    cv2.imwrite(str(results / "stage" / "history_seed0.png"), np.full((20, 30, 3), 200, np.uint8))
    app = create_app(mock=True, uploads_dir=tmp_path / "uploads", results_dir=results,
                     examples_dir=tmp_path / "examples")
    app.testing = True
    return app.test_client()


def assert_clean(html: str):
    assert not any(b in html for b in BANNED)
    assert "https://" not in html.split("<main", 1)[0]  # no CDN / external assets in <head>


def test_all_pages_mock(mock_client):
    for url in ("/", "/experiments", "/method"):
        r = mock_client.get(url)
        assert r.status_code == 200, url
        html = r.get_data(as_text=True)
        assert_clean(html)
        assert "Магістерська робота · 2026" in html
    home = mock_client.get("/").get_data(as_text=True)
    assert "Прикладів відео поки немає" in home and "Демонстраційний режим" in home
    exp = mock_client.get("/experiments").get_data(as_text=True)
    assert "<td>fusion</td>" in exp and "/results/stage/history_seed0.png" in exp   # full report, collapsed
    assert 'class="missing-note"' in exp                                    # no JSON/CSV results -> short notes
    assert mock_client.get("/results/stage/history_seed0.png").status_code == 200
    assert mock_client.get("/results/../app.py").status_code == 404
    method = mock_client.get("/method").get_data(as_text=True)
    assert "Метод визначення значущості просторово-часових ознак" in method
    assert mock_client.get("/no-such-page").status_code == 404


# ------------------------------------------------------------------------------------------- web: «Експерименти»

SECTION_IDS = ("summary", "accuracy", "training", "pairs", "significance", "eatsense", "durations", "hmdb", "detector",
               "reports")


def _ci(v: float, d: float = 0.02) -> dict:
    return {"value": v, "ci_low": v - d, "ci_high": v + d}


def _write_csv(path: Path, rows: list[dict]) -> None:
    import csv
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _png(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full((12, 20, 3), 220, np.uint8))


def write_results(root: Path) -> Path:
    """Small but complete outputs/results tree with the structure the experiment scripts write."""
    pairs, k = config.LOOKALIKES, len(config.CLASSES)
    cm = [[90 if i == j else 4 for j in range(k)] for i in range(k)]
    cm[0][3] = 7                                                     # smoking mistaken for phone most often
    test = {"n": 1080, "accuracy": _ci(0.826), "macro_f1": _ci(0.8262),
            "per_class": {c: {"precision": 0.8, "recall": 0.75, "f1": 0.77, "support": 120} for c in config.CLASSES},
            "confusion": cm, "pairwise_auc": {p: {"auc": 0.95 + 0.005 * i, "ci_low": 0.9, "ci_high": 0.99}
                                              for i, p in enumerate(pairs)}}
    hmdb = {"three_way": {"n": 381, "accuracy": _ci(0.6), "macro_f1": _ci(0.57)}, "smoking_threshold": 0.23,
            "val_fpr": 0.0498, "other_false_alarm": _ci(0.28), "smoke_recall": _ci(0.83),
            "other_false_alarm_by_class": {"chew": 0.28, "talk": 0.5}}
    summary = {"n_boot": 2000, "models": {
        "stage": {"seeds": [0, 1, 2], "seed_mean": {"accuracy": {"mean": 0.375, "std": 0.011, "n_seeds": 3}},
                  "ensemble": {"test": dict(test, accuracy=_ci(0.375)), "hmdb": hmdb}},
        "r2plus1d": {"seeds": [0], "per_seed": {"0": {"test": dict(test, accuracy=_ci(0.731)), "hmdb": hmdb}}}},
        "fusion": {"fusion_lr": {"test": test, "hmdb": hmdb}, "fusion_mean": {"test": dict(test, accuracy=_ci(0.82))}}}
    (root / "fusion").mkdir(parents=True)
    (root / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (root / "fusion" / "metrics.json").write_text(json.dumps({"models": ["stage", "frames", "stgcn", "r2plus1d"]}))
    (root / "fusion" / "reliability.json").write_text(json.dumps({
        "thresholds": {"t_high": 0.3, "a_high": 0.25, "t_low": 0.72, "q_min": 0.0, "target_high": 0.95,
                       "target_met": True},
        "val": {"висока": {"n": 372, "share": 0.688, "accuracy": 0.952}, "знижена": {"n": 168, "share": 0.31,
                                                                                     "accuracy": 0.49}},
        "test": {"висока": {"n": 757, "share": 0.701, "accuracy": 0.9406}, "знижена": {"n": 323, "share": 0.299,
                                                                                       "accuracy": 0.557}}},
        ensure_ascii=False), encoding="utf-8")
    sig = {p: {"pair_ua": config.CLASS_UA[p], "key_stage": "hold" if i < 4 else None, "top_stage": "hold",
               "key_feature": "obj_vessel" if i == 0 else None, "top_feature": "hold_jaw",
               "rhythm": {"delta": 0.02 if i == 7 else 0.003, "ci": [0.005 if i == 7 else -0.004, 0.03]},
               "stages": {"raise": {"delta": 0.002, "ci": [-0.001, 0.004]},
                          "hold": {"delta": 0.034 + 0.009 * i, "ci": [0.019, 0.12]},
                          "lower": {"delta": 0.004, "ci": [0.001, 0.007]},
                          "exhale": {"delta": 0.008, "ci": [0.003 if i == 1 else -0.002, 0.013]}}}
           for i, p in enumerate(pairs)}
    sig["_info"] = {"n_clips": 1017, "n_videos": 961, "skipped": {"no_hold": 63}, "n_boot": 2000,
                    "models": ["frames/seed0", "stage/seed0"]}
    (root / "significance").mkdir()
    (root / "significance" / "summary.json").write_text(json.dumps(sig, ensure_ascii=False), encoding="utf-8")
    delta = []
    for i, p in enumerate(pairs):
        for st in views.STAGE_ORDER:
            vs = 0.02 if (st == "hold" and i < 4) else -0.005
            delta.append({"model": "all", "seed": "all", "pair": p, "strategy": "freeze", "stage": st, "delta": 0.01,
                          "ci_low": 0.0, "ci_high": 0.02, "vs_control": vs, "vs_control_low": vs - 0.015,
                          "vs_control_high": vs + 0.02, "n_clean": 70, "clean_frac": ""})
            delta.append({"model": "all", "seed": "all", "pair": p, "strategy": "freeze", "stage": f"control_{st}",
                          "delta": 0.005, "ci_low": 0.0, "ci_high": 0.01, "vs_control": "", "vs_control_low": "",
                          "vs_control_high": "", "n_clean": "", "clean_frac": 0.4})
            delta.append({"model": "frames", "seed": 0, "pair": p, "strategy": "drop", "stage": st, "delta": 0.03,
                          "ci_low": 0.0, "ci_high": 0.05, "vs_control": "", "vs_control_low": "",
                          "vs_control_high": "", "n_clean": "", "clean_frac": ""})
    _write_csv(root / "significance" / "delta_auc.csv", delta)
    _write_csv(root / "significance" / "shapley.csv", [
        {"model": m, "seed": "mean", "strategy": "permute" if m == "stage" else "freeze", "pair": p, "stage": st,
         "subset": "diff", "mean": 1.5 if st == "hold" else 0.1, "ci_low": 0.05, "ci_high": 2.0}
        for m in ("frames", "stage") for p in pairs for st in views.GROUPS5 if m == "stage" or st != "rhythm"])
    _write_csv(root / "significance" / "stage_model_importance.csv", [
        {"model": "stage", "seed": "mean", "pair": p, "group": g, "how": how, "delta": 0.3 if g == "hold" else 0.01,
         "ci_low": 0.2 if g == "hold" else -0.01, "ci_high": 0.35}
        for p in pairs for g in views.GROUPS5 for how in ("permute", "absent")])
    _write_csv(root / "significance" / "feature_importance.csv", [
        {"model": "stage", "seed": "mean", "pair": p, "feature": f, "group": "hold", "delta": d, "ci_low": d - 0.01,
         "ci_high": d + 0.01} for p in pairs for f, d in (("obj_vessel", 0.08), ("hold_jaw", 0.04), ("near_frac", 0.01),
                                                          ("hold_pitch", 0.001))])
    _write_csv(root / "significance" / "stability.csv", [
        {"model": "frames", "seed": s, "pair": "drinking", "kind": kind, "a": a, "b": b, "tau": t}
        for s, kind, a, b, t in ((0, "strategy", "drop", "freeze", 0.67), ("", "seed", "0", "1", 0.73))])
    _png(root / "figures" / "significance_delta_auc.png")
    _png(root / "figures" / "confusion_fusion_lr.png")
    _png(root / "figures" / "confusion_stage.png")
    for model, seed, ta, va in (("frames", 0, 0.99, 0.79), ("frames", 1, 0.99, 0.77), ("stgcn", 0, 0.45, 0.43)):
        _write_csv(root / model / f"history_seed{seed}.csv", [
            {"epoch": e, "train_loss": 1.0 / e, "val_loss": 0.8 + 0.01 * abs(e - 3), "train_acc": ta * e / 10,
             "val_acc": va * min(e, 8) / 8, "val_macro_f1": va * min(e, 8) / 8 - 0.001 * (e == 10)}
            for e in range(1, 11)])
        _png(root / "figures" / f"curves_{model}_seed{seed}.png")
    frame = {"frames": 171154, "accuracy": 0.886, "mean_f1": 0.583,
             **{st: {"precision": 0.6, "recall": 0.6, "f1": 0.6} for st in ("raise", "hold", "lower")}}
    block = {"frame": frame, "events": {"hold_event_recall": 0.91, "hold_event_precision": 0.77,
                                        "hold_start": {"median_abs_s": 0.14}, "hold_end": {"median_abs_s": 0.13}},
             "durations": {st: {"gt_median": 0.7, "pred_median": 0.6} for st in ("raise", "hold", "lower")}}
    (root / "stages").mkdir()
    (root / "stages" / "stages_eatsense.json").write_text(json.dumps({
        "official": {"split": {"test": ["a"] * 29}, "test": block},
        "pipeline": {"videos": ["v"] * 5, "lovo_pooled": dict(block, frame=dict(frame, mean_f1=0.626)),
                     "lovo": [dict(block, video="20210620_150313", params={"near_thr": 1.0})]}}), encoding="utf-8")
    _write_csv(root / "stages" / "stage_stats.csv", [
        {"class": c, "metric": m, "n_clips": 560, "n": 600, "median": med, "q25": med / 2, "q75": med * 2,
         "ci_low": "", "ci_high": ""}
        for c in config.CLASSES for m, med in (("n_cycles", 2.0), ("frac_with_hold", 0.925), ("raise_dur", 0.3),
                                               ("hold_dur", 0.56), ("lower_dur", 0.33), ("exhale_dur", 0.8))])
    _write_csv(root / "stages" / "stage_stats_compare.csv", [
        {"other": p, "feature": "hold_med", "median_smoking": 0.86, "median_other": 1.18, "cliffs_delta": -0.14,
         "p_mwu": 1e-5, "p_holm": 1e-4 if p == "inhaler" else 0.2} for p in pairs])
    _write_csv(root / "stages" / "stage_stats_sensitivity.csv", [
        {"class": "smoking", "min_hold": mh, "median_hold": 0.56, "median_cycles": 2, "frac_with_hold": 0.9}
        for mh in (0.0, 0.2)])
    (root / "stages" / "stage_stats.md").write_text(
        "# Статистика\n\n## Порівняння з літературою\n\n| Клас | Стадія |\n|---|---|\n| куріння | затримка |\n\n"
        "## Інше\n\nне показувати\n", encoding="utf-8")
    (root / "stages" / "stage_params.json").write_text(json.dumps({"params": {"exhale_max": 2.5}}))
    (root / "detector").mkdir()
    (root / "detector" / "metrics.json").write_text(json.dumps({
        "cigdet_test": {"images": 111, "ultralytics": {"precision": 0.848, "recall": 0.676, "mAP50": 0.7813,
                                                       "mAP50_95": 0.389},
                        "at_conf_0.25": {"conf": 0.25, "iou": 0.5, "tp": 78, "fp": 30, "fn": 33, "precision": 0.72,
                                         "recall": 0.70, "f1": 0.71}},
        "smoker_notsmoking_testing_fp": {"conf": 0.25, "images": 112, "with_detection": 3, "rate": 0.0268,
                                         "ci95": [0.009, 0.076]},
        "training": {"epochs_run": 50, "best_epoch": 41, "imgsz": 320, "batch": 32, "minutes": 43.2},
        "dataset": {"train": {"labelled": 379, "background": 358}}}), encoding="utf-8")
    _png(root / "detector" / "detector_curves.png")
    (root / "summary.md").write_text("# Підсумок\n\n| Модель | AUC |\n|---|---|\n| fusion | 0,9 |\n", encoding="utf-8")
    return root


def test_experiments_page_from_result_files(tmp_path):
    results = write_results(tmp_path / "results")
    client = create_app(mock=True, uploads_dir=tmp_path / "up", results_dir=results,
                        examples_dir=tmp_path / "ex").test_client()
    r = client.get("/experiments")
    assert r.status_code == 200
    html = r.get_data(as_text=True)
    assert_clean(html)
    assert not re.search(r"""(?:src|href)=["']https?://""", html) and "https://" not in html   # fully offline
    assert 'class="missing-note"' not in html
    for sid in SECTION_IDS:
        assert f'id="{sid}"' in html and f'href="#{sid}"' in html, sid
    for text in ("82,6\u00a0%", "Точність на 9 діях", "поєднання 4 моделей",          # «Коротко»
                 "0,950–0,985",                                                       # AUC range of the fusion
                 "70\u00a0% відео", "94,1\u00a0%", "Затримка біля рота", "0,91 / 0,77", "0,781",
                 "Пропущене куріння модель найчастіше відносить до класів: «розмова по телефону» (7)",
                 "ансамбль 3 сідів", "0,375 ± 0,011 (3 сіди)", "сід 0",               # models table
                 "головний етап", "Перевага над випадковим фрагментом доведена для 4 з 8 пар",
                 "Повтори жесту (ритм) важать мало", "значуще спирається на повтори лише для «льодяник у роті»",
                 "cell-key", "не встановлено", "Чашка чи пляшка біля рота",            # significance tables
                 "не більше 5\u00a0%", "Етап «видих» не перевірено", "HMDB51 — інший домен",
                 "Затримка біля рота: точність / повнота / F1", "0,626", "значуща", "не доведена",
                 "mAP50 (тест CigDet)", "2,7\u00a0% (3 з 112",
                 'class="zoom" href="/results/figures/significance_delta_auc.png"',
                 "/results/figures/curves_frames_seed1.png", 'id="lightbox"'):
        assert text in html, text
    assert "не показувати" not in html.split('id="reports"')[0]   # only the literature section of stage_stats.md
    assert html.index('id="significance"') < html.index('id="eatsense"')
    assert "перенавчання" in html and "без перенавчання" in html     # frames over-fits, ST-GCN does not


def test_experiments_page_tolerates_missing_and_broken_files(tmp_path):
    results = tmp_path / "results"
    (results / "significance").mkdir(parents=True)
    (results / "summary.json").write_text("{not json", encoding="utf-8")
    (results / "significance" / "summary.json").write_text(json.dumps({"drinking": {"stages": "oops"}}))
    (results / "significance" / "delta_auc.csv").write_text("", encoding="utf-8")
    (results / "detector").mkdir()
    (results / "detector" / "metrics.json").write_text(json.dumps({"cigdet_test": {"ultralytics": {"mAP50": 0.5}}}))
    client = create_app(mock=True, uploads_dir=tmp_path / "up", results_dir=results,
                        examples_dir=tmp_path / "ex").test_client()
    html = client.get("/experiments").get_data(as_text=True)
    assert 'id="significance"' in html and html.count('class="missing-note"') >= 6
    assert "0,500" in html                                           # what is readable is still shown
    empty = create_app(mock=True, uploads_dir=tmp_path / "up", results_dir=tmp_path / "none",
                       examples_dir=tmp_path / "ex").test_client().get("/experiments")
    assert empty.status_code == 200 and "Результатів поки немає" in empty.get_data(as_text=True)


def test_training_curve_reading():
    rows = [{"epoch": e, "train_acc": 0.5 + 0.05 * e, "val_acc": 0.5 + 0.02 * min(e, 5), "val_loss": 1 + abs(e - 2),
             "val_macro_f1": 0.5 + 0.02 * min(e, 5)} for e in range(1, 9)]
    h = views._history(rows)
    assert h["best"] == 5 and h["n"] == 8 and h["min_loss_epoch"] == 2 and h["loss_rises"]
    text, badge, tone = views._history_text(h, boosting=False)
    assert badge == "перенавчання" and tone == "warn" and "на епосі 5 з 8" in text and "0,900" in text
    close = views._history([{"epoch": 1, "train_acc": 0.42, "val_acc": 0.41, "val_macro_f1": 0.4}])
    assert views._history_text(close, boosting=True)[1] == "без перенавчання"
    assert views._history([]) is None


def test_method_page_novelty_and_final_pipeline(mock_client):
    html = mock_client.get("/method").get_data(as_text=True)
    assert_clean(html)
    assert 'id="novelty"' in html and html.index('id="novelty"') < html.index('id="scheme-title"')
    for text in ("Вперше запропоновано метод визначення значущості", "82,6 %", "0,03–0,10", "70 % відео",
                 "ResNet-50 (torchvision, ImageNet) + трансформер", "логістична регресія поєднує",
                 "10-секундне вікно", "точні значення Шеплі 4 етапів для поєднаного висновку",
                 "Етап «видих» не перевірено"):
        assert text in html, text
    assert "X3D" not in html and "https://" not in html


def test_novelty_numbers_match_results():
    """The numbers quoted in the «Наукова новизна» text (method.html) agree with outputs/results."""
    f = views.novelty_facts(config.RESULTS)
    if f is None:
        pytest.skip("no experiment results in outputs/results")
    assert round(100 * f["accuracy"], 1) == 82.6
    assert (round(f["auc_min"], 2), round(f["auc_max"], 2)) == (0.97, 1.0)
    assert f["n_pairs"] == 8 and len(f["hold_top"]) == 8
    assert (round(f["hold_min"], 2), round(f["hold_max"], 2)) == (0.03, 0.10) and f["raise_lower_max"] <= 0.01
    assert set(f["hold_key"]) == {"drinking", "inhaler", "yawning", "blowing_nose"}
    assert round(100 * f["high_share"]) == 70 and round(100 * f["high_accuracy"]) == 94
    assert len(f["models"]) == 4


def test_experiments_real_results_render():
    """Every section is built from the real result files when the full experiment has run."""
    if not (config.RESULTS / "summary.json").exists():
        pytest.skip("no experiment results in outputs/results")
    data = views.collect_experiments(config.RESULTS, lambda p: "/results/" + p)
    missing = [k for k, v in data["sections"].items() if not v]
    assert not missing, missing


def test_demo_result_page(mock_client):
    r = mock_client.get("/demo")
    assert r.status_code == 303 and r.headers["Location"].endswith("/result/demo")
    html = mock_client.get("/result/demo").get_data(as_text=True)
    assert_clean(html)
    assert html.index("На відео — куріння.") < html.index("Надійність висновку")
    for text in ("Надійність висновку: <strong class=\"reliability-value\">висока</strong>", "band-hold",
                 "Що вплинуло на рішення", "Імовірності класів", "kf_hold.jpg"):
        assert text in html, text
    assert mock_client.get("/result/demo/kf_hold.jpg").mimetype == "image/jpeg"
    assert mock_client.get("/result/demo/result.json").status_code == 404   # only key frames and the video
    assert mock_client.get("/api/result/demo").get_json()["verdict"]["class"] == "smoking"


def test_upload_mock(mock_client, video):
    with open(video, "rb") as f:
        r = mock_client.post("/analyze", data={"video": (f, "my clip.mp4")}, content_type="multipart/form-data")
    assert r.status_code == 303
    loc = r.headers["Location"]
    html = mock_client.get(loc).get_data(as_text=True)
    assert "На відео — куріння." in html and "my clip.mp4" in html and "<video" in html
    assert mock_client.get(loc + "/video.mp4").status_code == 200


def test_upload_validation(mock_client, tmp_path):
    r = mock_client.post("/analyze", data={"video": (io.BytesIO(b"abc"), "notes.txt")},
                         content_type="multipart/form-data")
    assert r.status_code == 400 and "Непідтримуваний формат" in r.get_data(as_text=True)
    r = mock_client.post("/analyze", data={"video": (io.BytesIO(b""), "empty.mp4")},
                         content_type="multipart/form-data")
    assert r.status_code == 400 and "порожній" in r.get_data(as_text=True)
    r = mock_client.post("/analyze", data={}, content_type="multipart/form-data")
    assert r.status_code == 400 and "Виберіть відеофайл" in r.get_data(as_text=True)
    r = mock_client.post("/analyze", data={"example": "../../etc/passwd"}, content_type="multipart/form-data")
    assert r.status_code == 400
    r = mock_client.post("/analyze", data={"video": (io.BytesIO(b"garbage" * 10), "broken.mp4")},
                         content_type="multipart/form-data")
    html = mock_client.get(r.headers["Location"]).get_data(as_text=True)
    assert "Висновку про куріння немає" in html
    assert "Не вдалося відкрити відео" in html or "жодного кадру" in html


def test_upload_too_large(mock_client):
    mock_client.application.config["MAX_CONTENT_LENGTH"] = 1000
    r = mock_client.post("/analyze", data={"video": (io.BytesIO(b"x" * 5000), "big.mp4")},
                         content_type="multipart/form-data")
    assert r.status_code == 413 and "Файл завеликий" in r.get_data(as_text=True)


def test_examples_listed_and_analyzed(tmp_path, video):
    examples = tmp_path / "examples"
    examples.mkdir()
    (examples / "drink.mp4").write_bytes(video.read_bytes())
    (examples / "examples.json").write_text(json.dumps([{"file": "drink.mp4", "title": "Пиття з чашки"}]),
                                            encoding="utf-8")
    client = create_app(mock=True, uploads_dir=tmp_path / "up", examples_dir=examples).test_client()
    assert "Пиття з чашки" in client.get("/").get_data(as_text=True)
    r = client.post("/analyze", data={"example": "drink.mp4"})
    assert r.status_code == 303
    assert "Приклад «Пиття з чашки»" in client.get(r.headers["Location"]).get_data(as_text=True)


def test_upload_real_analyzer_models_missing(tmp_path, video, monkeypatch):
    """Real pose and stage extraction on a tiny clip; no checkpoints, no detector -> graceful page, no crash."""
    import smokestage.models

    def no_detector(self, video, seq, res):
        raise FileNotFoundError("models_cache/detector/cigarette_yolo11n.pt")

    monkeypatch.setattr(smokestage.models, "available_seeds", lambda name: [])
    monkeypatch.setattr(infer.Analyzer, "_objects", no_detector)
    client = create_app(infer.Analyzer(), uploads_dir=tmp_path / "up", results_dir=tmp_path / "res").test_client()
    with open(video, "rb") as f:
        r = client.post("/analyze", data={"video": (f, "tiny.mp4")}, content_type="multipart/form-data")
    assert r.status_code == 303
    page = client.get(r.headers["Location"])
    html = page.get_data(as_text=True)
    assert page.status_code == 200
    assert_clean(html)
    assert "Висновку про куріння немає" in html and "Жодна з моделей ще не готова" in html
    rid = r.headers["Location"].rsplit("/", 1)[-1]
    result = json.loads((tmp_path / "up" / rid / "result.json").read_text(encoding="utf-8"))
    assert result["ok"] is False and result["verdict"] is None
    assert any(s["step"] == "pose" and s["ok"] for s in result["steps"])
    assert len(result["timeline"]["times"]) == 50          # 5 s at 10 fps
