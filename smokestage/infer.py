"""End-to-end analysis of one uploaded video (DESIGN §9), reusing the training code paths step by step.

pose.extract_clip (10 fps) -> stages.analyze_pose -> analysis window (stages.main_window, 10 s, the training clip
length) -> detect.clip_objects -> features.clip_features -> frame_features.extract_clip / r2plus1d.build_r3d_frames
-> models.get_model(...).predict_logits -> fusion.Fusion.apply (verdict + reliability) -> exact Shapley values of the
4 stages -> Ukrainian explanation. Every model input comes from the analysis window; the timeline and the key frames
show the whole (at most 60 s) video.

``Analyzer().analyze(video_path, work_dir)`` returns the result dict of DESIGN §9 and never raises: every optional
step is wrapped, and a step that fails is listed in ``result["steps"]`` while the rest of the analysis goes on.
``Analyzer.from_mock()`` returns the fixture ``webapp/mock_result.json`` for any video (UI work without models).
"""
from __future__ import annotations

from . import config  # first: sets the model cache paths before torch / ultralytics are imported

import dataclasses
import importlib
import json
import logging
import math
import time
from itertools import combinations
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from . import geometry
from . import pose as P
from . import significance

log = logging.getLogger(__name__)

SAMPLE_FPS = 10.0
MAX_SECONDS = 60.0              # longer uploads (counted on decoded frames) are trimmed to their beginning
WINDOW_SECONDS = 10.0           # model inputs: this window around the main gesture (training clips are <= 10.07 s)
WINDOW_SLACK = 0.5              # s: videos up to WINDOW_SECONDS + WINDOW_SLACK are analysed whole
MODEL_NAMES = ["stage", "frames", "stgcn", "r2plus1d"]
SHAPLEY_STAGES = ["raise", "hold", "lower", "exhale"]
OBJ_THR = 0.25                  # detector confidence worth mentioning in the explanation
OBJ_SURE = 0.4                  # ... and worth calling "виявлено" (below it: "слабко вказує")
FUNNEL_THR = 0.3                # lip funnel / pucker blendshape score read as "lips rounded"
KEYFRAME_SIDE = 640
MOCK_PATH = config.ROOT / "webapp" / "mock_result.json"

CLASS_PHRASE = {
    "drinking": "людина п'є",
    "eating": "людина їсть",
    "phone": "людина розмовляє по телефону",
    "inhaler": "людина користується інгалятором",
    "yawning": "людина позіхає",
    "brushing_teeth": "людина чистить зуби",
    "blowing_nose": "людина сякається",
    "lollipop": "людина смокче льодяник",
}
OBJECT_UA = {  # objects JSON key -> accusative phrase for "виявлено ..."
    "cigarette": "сигарету",
    "vessel": "чашку, склянку чи пляшку",
    "phone": "телефон",
    "utensil": "виделку, ложку чи ніж",
    "food": "їжу",
    "toothbrush": "зубну щітку",
}
# Reliability thresholds (fusion.reliability_level format) used only until scripts/train_fusion.py has written
# outputs/results/fusion/; the level is then also capped at «середня» by fusion.Fusion.apply (method "mean").
DEFAULT_THRESHOLDS = {"t_high": 0.8, "a_high": 0.75, "t_low": 0.5, "q_min": 0.3}


class AnalysisError(Exception):
    """Fatal problem of the uploaded video; the message is Ukrainian and shown to the user."""


# ------------------------------------------------------------------------------------------- small helpers

def jsonable(value):
    """Plain JSON values: numpy -> Python, tuples -> lists, NaN / inf -> None."""
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def fmt_num(x: float, digits: int = 1) -> str:
    """Ukrainian decimal comma: 1.9 -> '1,9'."""
    return f"{x:.{digits}f}".replace(".", ",").replace("-", "−")


def times_uk(n: int) -> str:
    if n == 1:
        return "один раз"
    if n % 10 == 1 and n % 100 != 11:
        return f"{n} раз"
    if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14):
        return f"{n} рази"
    return f"{n} разів"


def probs_dict(p) -> dict[str, float]:
    """Class probabilities [9] (config.CLASSES order) -> {class: rounded probability}."""
    return {c: round(float(v), 4) for c, v in zip(config.CLASSES, p)}


def _finite(x) -> float | None:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _import(name: str):
    return importlib.import_module(f"smokestage.{name}")


class Steps:
    """Runs pipeline steps, recording time and failures instead of raising."""

    def __init__(self):
        self.items: list[dict] = []

    def run(self, name: str, fn: Callable, *args, **kwargs):
        t0 = time.perf_counter()
        try:
            out = fn(*args, **kwargs)
        except Exception as exc:  # one optional step must never break the whole analysis
            log.warning("step %s failed: %s: %s", name, type(exc).__name__, exc)
            self.add(name, False, time.perf_counter() - t0, f"{type(exc).__name__}: {exc}")
            return None
        self.add(name, True, time.perf_counter() - t0)
        return out

    def add(self, name: str, ok: bool, seconds: float = 0.0, error: str | None = None) -> None:
        self.items.append({"step": name, "ok": ok, "seconds": round(seconds, 3), "error": error})

    def ok(self, name: str) -> bool:
        return any(s["step"] == name and s["ok"] for s in self.items)


# ------------------------------------------------------------------------------------------- video helpers

def video_meta(path: str | Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise AnalysisError("Не вдалося відкрити відео. Перевірте, що файл не пошкоджений і має формат "
                                "MP4, AVI, MOV, WebM або MKV.")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok or frame is None:
        raise AnalysisError("У відео не вдалося прочитати жодного кадру. Можливо, файл пошкоджений або кодек "
                            "не підтримується.")
    fps = fps if fps > 0 else 25.0
    h, w = frame.shape[:2] if not (w and h) else (h, w)
    return {"duration": round(n / fps, 3) if n > 0 else None, "fps": round(fps, 3), "width": w, "height": h,
            "n_frames": n}


def decoded_seconds(path: str | Path, limit: float) -> float:
    """Length in seconds of the frames OpenCV actually decodes (frames / fps, the pipeline's time axis), counted
    only until it passes ``limit``: container metadata may lack or understate the frame count."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = 0
    try:
        while n / fps <= limit and cap.grab():
            n += 1
    finally:
        cap.release()
    return n / fps


def trim_video(src: Path, dst: Path, seconds: float) -> Path:
    """Copy the first ``seconds`` of a video (OpenCV re-encode, mp4v)."""
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    writer = None
    try:
        for _ in range(int(round(seconds * fps))):
            ok, fr = cap.read()
            if not ok:
                break
            if writer is None:
                writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (fr.shape[1], fr.shape[0]))
            writer.write(fr)
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    return dst


def slice_pose(seq: P.PoseSeq, t0: float, t1: float) -> P.PoseSeq:
    """Pose samples with t0 <= t < t1; times stay those of the whole video."""
    keep = (seq.times >= t0 - 1e-6) & (seq.times < t1 - 1e-6)
    return dataclasses.replace(seq, times=seq.times[keep], pose=seq.pose[keep], face=seq.face[keep],
                               blend=seq.blend[keep], hands=seq.hands[keep],
                               n_src_frames=int(round((t1 - t0) * seq.src_fps)))


def analysis_window(stages_mod, res, duration: float) -> tuple[float, float]:
    """WINDOW_SECONDS centred on the main cycle (stages.main_window), or on the video centre without stages; the
    whole video when it is at most WINDOW_SECONDS + WINDOW_SLACK long."""
    if duration <= WINDOW_SECONDS + WINDOW_SLACK:
        return 0.0, float(duration)
    if res is not None:
        lo, hi = stages_mod.main_window(res, duration, WINDOW_SECONDS)
        return float(lo), float(hi)
    lo = (duration - WINDOW_SECONDS) / 2.0
    return lo, lo + WINDOW_SECONDS


def window_note(duration: float, window: tuple[float, float], centred: bool) -> str:
    where = "навколо головного жесту (найдовшої затримки руки біля рота)" if centred else "із середини відео"
    sec = fmt_num(WINDOW_SECONDS, 0)
    return (f"Відео триває {fmt_num(duration)} с, а моделі навчено на кліпах до {sec} с, тому висновок, ознаки, "
            f"внесок етапів і пояснення стосуються {sec}-секундного фрагмента {fmt_num(window[0])}–"
            f"{fmt_num(window[1])} с {where}. Часова шкала й ключові кадри показують усе відео.")


def read_frame_at(path: str | Path, t: float) -> np.ndarray | None:
    """BGR frame nearest to time ``t`` (original resolution), None if it cannot be read."""
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(int(round(t * fps)), 0))
        ok, fr = cap.read()
    finally:
        cap.release()
    return fr if ok else None


def save_jpeg(frame_bgr: np.ndarray, path: Path, side: int = KEYFRAME_SIDE) -> None:
    h, w = frame_bgr.shape[:2]
    s = side / max(h, w)
    if s < 1.0:
        frame_bgr = cv2.resize(frame_bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])


def schematic_frame(stage: str, size: tuple[int, int] = (480, 360)) -> np.ndarray:
    """Flat drawing of a person at one gesture stage (mock key frames; no real footage needed)."""
    w, h = size
    img = np.full((h, w, 3), (240, 235, 233), np.uint8)                     # BGR light grey
    cv2.rectangle(img, (w // 2 - 120, h - 90), (w // 2 + 120, h), (114, 56, 45), -1)  # shoulders, deep indigo
    head = (w // 2, h // 2 - 30)
    cv2.circle(img, head, 62, (216, 205, 200), -1)
    mouth = (head[0] + 4, head[1] + 30)
    rounded = stage == "exhale"
    if rounded:
        cv2.circle(img, mouth, 7, (60, 40, 40), 2)
        for k, r in enumerate((10, 14, 18)):
            cv2.circle(img, (mouth[0] + 34 + 30 * k, mouth[1] - 8 * k), r, (225, 222, 220), -1)
    else:
        cv2.line(img, (mouth[0] - 14, mouth[1]), (mouth[0] + 14, mouth[1]), (60, 40, 40), 3)
    hand = {"raise": (w // 2 + 95, h // 2 + 70), "hold": (mouth[0] + 32, mouth[1] + 8),
            "lower": (w // 2 + 110, h // 2 + 95), "exhale": (w // 2 + 135, h - 70)}.get(stage, (w // 2 + 135, h - 70))
    elbow = (w // 2 + 150, h - 20)
    cv2.line(img, elbow, hand, (114, 56, 45), 22)
    cv2.circle(img, hand, 20, (190, 178, 172), -1)
    cig_from = (hand[0] - 6, hand[1] - 18)
    cv2.line(img, cig_from, (cig_from[0] - 30, cig_from[1] - 6), (250, 250, 250), 6)
    cv2.line(img, (cig_from[0] - 30, cig_from[1] - 6), (cig_from[0] - 36, cig_from[1] - 7), (40, 110, 220), 6)
    return img


# ------------------------------------------------------------------------------------------- analysis parts

def shapley_values(values: dict[frozenset, float], players: list[str]) -> dict[str, float]:
    """Exact Shapley values from a value function given for every coalition of ``players``."""
    n = len(players)
    phi = {p: 0.0 for p in players}
    for p in players:
        others = [q for q in players if q != p]
        for k in range(n):
            w = math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n)
            for c in combinations(others, k):
                c = frozenset(c)
                phi[p] += w * (values[c | {p}] - values[c])
    return phi


def fused_stage_shapley(pairs: dict[str, list[tuple[Any, dict]]], res, stages_mod, fuse: Callable,
                        pos: int, neg: int) -> tuple[dict[str, float], float, float]:
    """Exact Shapley values of the 4 stages on the FUSED margin log p[pos] − log p[neg] (the verdict itself),
    plus that margin with every stage visible and with all four hidden (what the rest of the video says).

    v(C) = that margin when only the stages in C stay visible in every model's input; the hidden stages are frozen
    in the sequence models (``model.mask(..., "freeze")``, never on padding) and set to "absent" (NaN) in the stage
    model. ``pairs`` = {model: [(model, inputs) per seed]}; ``fuse`` maps {model: [S, 16, 9] logits} -> [16, 9] probs.
    """
    coalitions = [frozenset(c) for k in range(len(SHAPLEY_STAGES) + 1) for c in combinations(SHAPLEY_STAGES, k)]
    logits = {}
    for name, plist in pairs.items():
        per_seed = []
        for model, inputs in plist:
            if name == "stage":
                batch = [model.mask_stages(inputs, [s for s in SHAPLEY_STAGES if s not in c]) for c in coalitions]
            else:
                times = np.asarray(inputs["times"])
                valid = significance.valid_steps(inputs)  # ST-GCN padding is never "hidden"
                masks = {s: np.asarray(stages_mod.stage_mask(res, times, s), bool) & valid for s in SHAPLEY_STAGES}
                batch = []
                for c in coalitions:
                    hidden = np.zeros(len(times), bool)
                    for s in SHAPLEY_STAGES:
                        if s not in c:
                            hidden |= masks[s]
                    batch.append(model.mask(inputs, hidden, "freeze") if hidden.any() else inputs)
            per_seed.append(np.asarray(model.predict_logits(batch), dtype=np.float64))
        logits[name] = np.stack(per_seed)
    probs = np.clip(np.asarray(fuse(logits), dtype=np.float64), 1e-12, 1.0)
    margin = np.log(probs[:, pos]) - np.log(probs[:, neg])
    values = dict(zip(coalitions, margin))
    return (shapley_values(values, SHAPLEY_STAGES), float(values[frozenset(SHAPLEY_STAGES)]),
            float(values[frozenset()]))


def verdict_sentence(cls: str, objects_hold: dict | None) -> str:
    if cls == "smoking":
        return "На відео — куріння."
    phrase = CLASS_PHRASE.get(cls, config.CLASS_UA.get(cls, cls))
    if cls == "drinking" and objects_hold and (objects_hold.get("vessel") or 0) >= OBJ_THR:
        phrase += " з чашки, склянки чи пляшки"  # detect.COCO_GROUPS["vessel"]: cup, wine glass, bottle
    return f"Не куріння: {phrase}."


def cycle_stats(cycles: list[dict]) -> dict[str, float]:
    """Stage durations straight from the cycles (used when the stage features are unavailable)."""
    def durs(stage):
        return [c[stage][1] - c[stage][0] for c in cycles if c.get(stage)]
    out = {}
    if durs("hold"):
        out["hold_dur_max"] = float(max(durs("hold")))
    for stage in ("raise", "lower"):
        if durs(stage):
            out[f"{stage}_dur"] = float(np.median(durs(stage)))
    return out


def gesture_sentence(margins: tuple[float, float], pair_ua: str) -> str:
    """How the hand-to-mouth gesture as a whole moved the fused margin log p(smoking) − log p(look-alike)."""
    full, rest = margins
    delta = full - rest
    if abs(delta) < 0.25 * max(abs(full), 1.0):
        smoke = ", дим" if full >= 0 else ""
        return (f"Вирішальним був вигляд решти кадрів (людина, предмет у руці{smoke}), а не сам жест «рука — рот»: "
                "якщо приховати всі його етапи, висновок майже не змінюється.")
    if full >= 0:  # verdict side: smoking
        if delta > 0:
            return f"Жест «рука — рот» у цілому зсуває висновок на користь «куріння», а не «{pair_ua}»."
        return (f"Сам жест «рука — рот» схожий радше на «{pair_ua}»; на користь «куріння» свідчать інші кадри "
                "відео (людина, предмет у руці, дим).")
    if delta < 0:
        return f"Жест «рука — рот» у цілому зсуває висновок на користь «{pair_ua}», а не «куріння»."
    return (f"Сам жест «рука — рот» дещо схожий на куріння, але інші кадри відео (людина, предмет у руці) "
            f"свідчать на користь «{pair_ua}».")


def explain(features: dict, cycles: list[dict], contrib: dict | None, pair_ua: str | None,
            objects: dict | None, margins: tuple[float, float] | None = None) -> list[str]:
    """Plain Ukrainian sentences with concrete numbers about what the analysis saw."""
    f = {k: _finite(v) for k, v in (features or {}).items()}
    for k, v in cycle_stats(cycles).items():
        if f.get(k) is None:
            f[k] = v
    out: list[str] = []
    contrib = contrib or {}
    top = max(contrib, key=lambda s: abs(contrib[s])) if contrib else None
    scale = max((abs(v) for v in contrib.values()), default=0.0)

    def effect(stage: str, sep: str = " — ", subject: str = "цей етап") -> str:
        """Clause about the stage's Shapley contribution (empty when it is small)."""
        v = contrib.get(stage)
        if v is None or scale <= 0 or abs(v) < 0.25 * scale:
            return ""
        verb = "свідчив" if subject == "цей етап" else "свідчило"
        if v > 0:
            how = "найсильніше " if stage == top else ""
            return f"{sep}за оцінкою моделей, {subject} {how}{verb} на користь «куріння»"
        other = f" (на користь «{pair_ua}»)" if pair_ua else ""
        return f"{sep}за оцінкою моделей, {subject} {verb} проти куріння{other}"

    for where, part in (("У руці біля рота", "hold"), ("У кадрі", "any")):
        seen = (objects or {}).get(part) or {}
        found = [(k, _finite(v) or 0.0) for k, v in seen.items() if k in OBJECT_UA]
        found = [kv for kv in found if kv[1] >= OBJ_THR]
        if found:
            k, v = max(found, key=lambda kv: kv[1])
            if v >= OBJ_SURE:
                out.append(f"{where} виявлено {OBJECT_UA[k]} (впевненість детектора {fmt_num(v, 2)}).")
            else:
                out.append(f"{where} детектор предметів слабко вказує на {OBJECT_UA[k]} "
                           f"(впевненість {fmt_num(v, 2)}).")
            break
    else:
        if objects is not None:
            out.append("Детектор не знайшов біля рота знайомого предмета (сигарети, чашки, телефона, їжі).")

    if not cycles:
        out.append("Рука жодного разу не наблизилась до рота настільки, щоб виділити жест «рука — рот», "
                   "тож висновок спирається насамперед на вигляд кадрів.")
        return out

    if margins is not None and pair_ua:
        out.append(gesture_sentence(margins, pair_ua))
    n = len(cycles)
    hold = f.get("hold_dur_max")
    if hold is not None:
        reps = f", жест повторився {times_uk(n)}" if n > 1 else ""
        out.append(f"Рука трималась біля рота {fmt_num(hold)} с{reps}{effect('hold')}.")
    exh = max((v for v in (f.get("exh_funnel"), f.get("exh_pucker")) if v is not None), default=None)
    if any(c.get("exhale") for c in cycles) and exh is not None:
        if exh >= FUNNEL_THR:
            out.append(f"Після опускання руки губи складені трубочкою (оцінка {fmt_num(exh, 2)} з 1), як буває під "
                       f"час видиху диму{effect('exhale', '; ')}.")
        else:
            out.append(f"Після опускання руки губи не складались трубочкою (оцінка {fmt_num(exh, 2)} з 1) — "
                       f"видиху диму не видно{effect('exhale', '; ')}.")
    raise_d, lower_d = f.get("raise_dur"), f.get("lower_dur")
    if raise_d is not None and lower_d is not None:
        stage = max(("raise", "lower"), key=lambda st: abs(contrib.get(st) or 0.0))
        eff = effect(stage, subject="піднесення руки" if stage == "raise" else "опускання руки")
        out.append(f"Рука піднялась до рота за {fmt_num(raise_d)} с і опустилась за {fmt_num(lower_d)} с{eff}.")
    ear = f.get("hold_hand_ear")
    if ear is not None and ear < 0.6:
        out.append(f"Під час затримки рука була біля вуха ({fmt_num(ear)} ширини голови) — так тримають телефон.")
    return out


# ------------------------------------------------------------------------------------------- analyzer

class Analyzer:
    """Runs the whole method on one video. Heavy parts (MediaPipe, detector, encoders, models) load lazily once."""

    mock = False

    def __init__(self, seeds=None, device=None, model_names=MODEL_NAMES, fusion_dir: str | Path | None = None):
        """``seeds`` = None: per model exactly the seeds the fitted fusion was trained on (all checkpoints before
        the fusion exists); a tuple overrides that for every model. Seeds without a checkpoint are skipped."""
        self.seeds = None if seeds is None else tuple(seeds)
        self.device = device
        self.model_names = list(model_names)
        self.fusion_dir = Path(fusion_dir) if fusion_dir else config.RESULTS / "fusion"
        self._extractor = None
        self._detector = None
        self._encoder = None
        self._fusion = None
        self._models: dict = {}

    @classmethod
    def from_mock(cls, path: str | Path = MOCK_PATH) -> "MockAnalyzer":
        return MockAnalyzer(path)

    # -- single steps (each one is wrapped by Steps.run in _analyze)
    def _extract_pose(self, video: Path) -> P.PoseSeq:
        if self._extractor is None:
            self._extractor = P.PoseExtractor()
        return P.extract_clip(self._extractor, video, SAMPLE_FPS)

    def _objects(self, video: Path, seq, res) -> dict:
        detect = _import("detect")
        if self._detector is None:
            self._detector = detect.ObjectDetector(device=self.device)
        return detect.clip_objects(video, seq, res, self._detector)

    def _frame_features(self, video: Path, seq, window: tuple[float, float], work: Path) -> Path:
        ff = _import("frame_features")
        if self._encoder is None:
            self._encoder = ff.FrameEncoder(device=self.device)
        return ff.save_features(ff.extract_clip(video, seq, self._encoder, window=window), work / "frames.npz")

    @staticmethod
    def _r3d_frames(video: Path, res, duration: float, work: Path) -> Path:
        r3d = _import("models.r2plus1d")
        path = work / "r3d.npz"
        r3d.save_r3d(r3d.build_r3d_frames(video, res, duration), path)
        return path

    def _load_model(self, name: str, seed: int):
        key = (name, seed)
        if key not in self._models:
            self._models[key] = _import("models").get_model(name, seed=seed, device=self.device)
        return self._models[key]

    def _predict(self, name: str, seed: int, clip: dict):
        model = self._load_model(name, seed)
        inputs = model.load_inputs(clip)
        return np.asarray(model.predict_logits([inputs]), dtype=np.float64)[0], model, inputs

    def _load_fusion(self):
        """The fitted fusion (loaded once), or None while scripts/train_fusion.py has not written it."""
        if self._fusion is None:
            try:
                self._fusion = _import("fusion").Fusion.load(self.fusion_dir)
            except FileNotFoundError:
                return None
        return self._fusion

    def _seed_plan(self, models_mod) -> dict[str, list[int]]:
        """Seeds to run per model: the override for every model; else, with a fitted fusion, only the fusion's
        models with exactly the seeds it was fitted on (Fusion.seeds_by_model; every checkpoint for an older fusion
        file); else every checkpoint. Seeds without a checkpoint are dropped (empty list = the model is missing)."""
        try:
            fusion = self._load_fusion()
        except Exception:  # a broken fusion file is reported by the "fusion" step
            fusion = None
        fitted = getattr(fusion, "seeds_by_model", None) or {}
        plan = {}
        for name in self.model_names:
            if self.seeds is None and fusion is not None and name not in fusion.models:
                continue  # not an input of the fitted fusion
            have = models_mod.available_seeds(name)
            want = self.seeds if self.seeds is not None else fitted.get(name, have)
            plan[name] = [int(s) for s in want if s in have]
            if len(plan[name]) < len(want):
                log.warning("model %s: seeds %s have no checkpoint, using %s", name,
                            sorted(set(want) - set(have)), plan[name])
        return plan

    def _fuse_probs(self, logits: dict[str, np.ndarray]) -> np.ndarray:
        """Fused class probabilities [N, 9] for per-model logits [S, N, 9] (same rule as the verdict)."""
        fusion_mod = _import("fusion")
        fusion = self._load_fusion()
        return fusion.fuse(logits)[0] if fusion is not None else fusion_mod.mean_softmax(logits)

    def _fuse(self, logits: dict[str, np.ndarray], quality: dict) -> dict:
        """fusion.Fusion.apply: fitted fusion + VAL thresholds; before training, mean of the models (capped level)."""
        fusion = self._load_fusion() or _import("fusion").Fusion([], None, DEFAULT_THRESHOLDS)
        return fusion.apply(logits, quality)

    # -- main entry
    def analyze(self, video_path: str | Path, work_dir: str | Path) -> dict:
        work = Path(work_dir)
        work.mkdir(parents=True, exist_ok=True)
        steps = Steps()
        result: dict = {"ok": False, "error": None, "verdict": None, "warnings": [], "steps": steps.items}
        try:
            self._analyze(Path(video_path), work, steps, result)
        except AnalysisError as exc:
            result["error"] = str(exc)
        except Exception as exc:  # last resort: the page must still render
            log.exception("analysis failed")
            result["error"] = (f"Під час аналізу сталася внутрішня помилка ({type(exc).__name__}). "
                               "Подробиці — у технічних деталях.")
            steps.add("internal", False, error=f"{type(exc).__name__}: {exc}")
        return jsonable(result)

    def _analyze(self, video: Path, work: Path, steps: Steps, result: dict) -> None:
        meta = video_meta(video)
        long_meta = (meta["duration"] or 0.0) > MAX_SECONDS
        if long_meta or decoded_seconds(video, MAX_SECONDS) > MAX_SECONDS:
            told = f"триває {fmt_num(meta['duration'], 0)} с" if long_meta else f"довше за {fmt_num(MAX_SECONDS, 0)} с"
            result["warnings"].append(f"Відео {told}; проаналізовано перші {fmt_num(MAX_SECONDS, 0)} с.")
            video = steps.run("trim", trim_video, video, work / "clip.mp4", MAX_SECONDS)
            if video is None:
                raise AnalysisError(f"Відео довше за {fmt_num(MAX_SECONDS, 0)} с, і його не вдалося обрізати. "
                                    "Обріжте відео до кількох секунд навколо жесту й завантажте знову.")
        seq = steps.run("pose", self._extract_pose, video)
        if seq is None or seq.T == 0:
            raise AnalysisError("Не вдалося обробити кадри відео (оцінка пози людини). Спробуйте інший файл.")
        P.save_pose(seq, work / "pose.npz")
        duration = round(seq.n_src_frames / seq.src_fps, 3) if seq.src_fps else float(seq.times[-1])
        result["video"] = {"duration": duration, "fps": meta["fps"], "width": meta["width"],
                           "height": meta["height"]}

        # signals and stages of the whole video: timeline, key frames and the choice of the analysis window
        stages_mod = steps.run("import_stages", _import, "stages")
        sig, res = (steps.run("stages", stages_mod.analyze_pose, seq) if stages_mod else None) or (None, None)
        cycles = self._cycles(res)
        result.update(timeline=self._timeline(seq, sig, res, stages_mod), cycles=cycles)
        result["keyframes"] = steps.run("keyframes", self._keyframes, video, seq, sig, cycles, work) or []

        # every model input comes from one training-length window around the main gesture, segmented on its own
        # like a training clip (times stay those of the whole video)
        window = analysis_window(stages_mod, res, duration)
        result["analysis_window"] = [round(window[0], 2), round(window[1], 2)]
        seq_w, sig_w, res_w, pose_npz = seq, sig, res, work / "pose.npz"
        if window[1] - window[0] < duration - 1e-6:
            result["warnings"].append(window_note(duration, window, bool(res is not None and res.cycles)))
            seq_w, pose_npz = slice_pose(seq, *window), work / "pose_window.npz"
            P.save_pose(seq_w, pose_npz)
            if res is not None:
                sig_w, res_w = steps.run("window_stages", stages_mod.analyze_pose, seq_w) or (None, None)

        # objects and stage features: the same functions as the training caches
        objects = steps.run("objects", self._objects, video, seq_w, res_w) if res_w is not None else None
        features = None
        if res_w is not None:
            features = steps.run("features", lambda: _import("features").clip_features(sig_w, res_w, objects))
        if features is not None:
            (work / "features.json").write_text(json.dumps(jsonable(features), ensure_ascii=False))
        cycles_w = self._cycles(res_w)
        result.update(quality=self._quality(seq_w, sig_w, features), features=features or {}, objects=objects,
                      explanation=explain(features, cycles_w, None, None, objects))
        if result["quality"]["pose_frac"] == 0:
            where = "На відео" if seq_w is seq else "У проаналізованому фрагменті"
            result["warnings"].append(f"{where} не знайдено людини — етапи жесту визначити неможливо.")

        # model inputs are built only for models that have a checkpoint for the seeds in use
        models_mod = steps.run("import_models", _import, "models")
        plan = self._seed_plan(models_mod) if models_mod else {}
        clip = {"clip_id": "upload", "dataset": "upload", "path": str(video), "duration": duration,
                "pose_npz": str(pose_npz), "features": features}
        if plan.get("frames"):
            clip["frames_npz"] = steps.run("frame_features", self._frame_features, video, seq_w, window, work)
        if plan.get("r2plus1d"):  # stages.main_window(res, duration, 6.4) always lies inside the analysis window
            clip["r3d_npz"] = steps.run("r3d_frames", self._r3d_frames, video, res, duration, work)

        logits, pairs = {}, {}
        for name in self.model_names:
            if name not in plan:
                continue
            if not plan[name]:
                steps.add(f"model:{name}", False, error=f"no checkpoint in outputs/checkpoints/{name} "
                                                        "for the seeds in use")
                continue
            per_seed = []
            for seed in plan[name]:
                out = steps.run(f"model:{name}:seed{seed}", self._predict, name, seed, clip)
                if out is not None:
                    per_seed.append(out[0])
                    pairs.setdefault(name, []).append(out[1:])
            if per_seed:
                logits[name] = np.stack(per_seed)
        if not logits:
            raise AnalysisError("Жодна з моделей ще не готова (немає навчених контрольних точок), тож висновок "
                                "про куріння зробити не можна. Нижче — те, що вдалося визначити без моделей: "
                                "сигнал «рука — рот» і етапи жесту.")

        fused = steps.run("fusion", self._fuse, logits, {"valid_frac": result["quality"]["valid_frac"]})
        if fused is None:
            raise AnalysisError("Не вдалося поєднати оцінки моделей в один висновок. Подробиці — у технічних "
                                "деталях.")
        result["models"] = {m: probs_dict([p[c] for c in config.CLASSES]) for m, p in fused["models"].items()}
        result["fusion_method"] = fused["method"]
        if fused["method"] != "lr" and len(self.model_names) > 1:
            result["warnings"].append(
                "Поєднання моделей ще не навчене: висновок — середнє оцінок моделей, тому надійність не вища за "
                "середню." if self._fusion is None else
                "Частина моделей, на яких навчено поєднання, недоступна: висновок — середнє оцінок доступних "
                "моделей, тому надійність не вища за середню.")
        probs = np.array([fused["probs"][c] for c in config.CLASSES])
        cls = fused["class"]
        lookalike = config.CLASSES[1 + int(np.argmax(probs[1:]))]

        # contribution of each stage to the fused smoking-vs-look-alike margin (exact Shapley over all models used)
        contrib = margins = None
        used = {n: pairs[n] for n in logits if n in pairs}
        if res_w is not None and used and cycles_w:
            out = steps.run("shapley", fused_stage_shapley, used, res_w, stages_mod, self._fuse_probs, 0,
                            config.CLASSES.index(lookalike))
            if out is not None:
                contrib, margins = out[0], out[1:]
        result["stage_contrib"] = {s: round(v, 4) for s, v in contrib.items()} if contrib else None
        result["stage_margin"] = ({"all_stages": round(margins[0], 4), "no_stages": round(margins[1], 4)}
                                  if margins else None)
        result["stage_contrib_pair"] = ["smoking", lookalike]
        result["stage_contrib_models"] = sorted(used) if contrib else []
        result["key_stage"] = (max(contrib, key=lambda s: abs(contrib[s])) if contrib and any(contrib.values())
                               else self._longest_stage(cycles_w))
        result["explanation"] = explain(features, cycles_w, contrib, config.CLASS_UA[lookalike], objects, margins)
        result["verdict"] = {
            "is_smoking": cls == "smoking", "class": cls, "class_ua": config.CLASS_UA[cls],
            "sentence": verdict_sentence(cls, (objects or {}).get("hold")),
            "reliability": fused["reliability"], "reliability_reason": fused["reliability_reason"],
            "agreement": round(float(fused["agreement"]), 3), "probs": probs_dict(probs)}
        result["ok"] = True

    @staticmethod
    def _cycles(res) -> list[dict]:
        return [{k: (list(v) if isinstance(v, tuple) else v) for k, v in c.items()} for c in res.cycles] \
            if res is not None else []

    @staticmethod
    def _quality(seq, sig, features) -> dict:
        q = {k: _finite((features or {}).get(k)) for k in ("pose_frac", "face_frac", "valid_frac")}
        if q["pose_frac"] is None:
            q["pose_frac"] = float(np.mean(np.isfinite(seq.pose[:, 0, 0]))) if seq.T else 0.0
        if q["face_frac"] is None:
            q["face_frac"] = float(np.mean(np.isfinite(seq.face[:, 0, 0]))) if seq.T else 0.0
        if q["valid_frac"] is None:
            ok = np.isfinite(sig.d) if sig is not None else np.isfinite(geometry.hand_mouth_distance(seq)[0]).any(1)
            q["valid_frac"] = float(np.mean(ok)) if len(ok) else 0.0
        return {k: round(v, 3) for k, v in q.items()}

    @staticmethod
    def _timeline(seq, sig, res, stages_mod) -> dict:
        """10 fps curve for the chart: the stage signal d, or (without module A) the raw hand–mouth distance."""
        if sig is not None:
            times, d = np.asarray(sig.times), np.asarray(sig.d, dtype=np.float64)
        else:
            dist = geometry.hand_mouth_distance(seq)[0]
            dmin = np.where(np.isfinite(dist), dist, np.inf).min(axis=1)
            d = np.where(np.isfinite(dmin), dmin, np.nan) / geometry.head_width(seq)
            times = seq.times
        labels = np.asarray(res.labels, dtype=int) if res is not None else np.zeros(len(times), int)
        near = _finite(getattr(getattr(stages_mod, "DEFAULT_PARAMS", None), "near_thr", None))
        return {"times": [round(float(t), 3) for t in times],
                "d": [round(float(x), 3) if math.isfinite(x) else None for x in d],
                "labels": labels.tolist(), "near_thr": near}

    @staticmethod
    def _longest_stage(cycles: list[dict]) -> str | None:
        dur = {s: sum((c[s][1] - c[s][0]) for c in cycles if c.get(s)) for s in SHAPLEY_STAGES}
        best = max(dur, key=dur.get)
        return best if dur[best] > 0 else None

    @staticmethod
    def _keyframes(video: Path, seq, sig, cycles: list[dict], work: Path) -> list[dict]:
        """One JPEG per stage of the main cycle (longest hold), with the hand + mouth region outlined."""
        if cycles:
            main = max(cycles, key=lambda c: (c["hold"][1] - c["hold"][0]) if c.get("hold") else 0)
            picks = [(s, (main[s][0] + main[s][1]) / 2) for s in SHAPLEY_STAGES if main.get(s)]
        elif sig is not None and np.isfinite(sig.d).any():
            picks = [("rest", float(sig.times[int(np.nanargmin(sig.d))]))]
        else:
            picks = [("rest", float(seq.times[len(seq.times) // 2]))]
        out = []
        for stage, t in picks:
            frame = read_frame_at(video, t)
            if frame is None:
                continue
            if sig is not None:
                k = int(np.argmin(np.abs(np.asarray(sig.times) - t)))
                H, W = frame.shape[:2]
                sx, sy = W / seq.width, H / seq.height
                box = geometry.roi_box(sig.mouth[k] * (sx, sy), sig.hand[k] * (sx, sy), sig.head_w * sx, W, H)
                if np.all(np.isfinite(box)):
                    th = max(2, round(max(W, H) / 320))
                    cv2.rectangle(frame, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (178, 68, 56), th)
            name = f"kf_{stage}.jpg"
            save_jpeg(frame, work / name)
            out.append({"stage": stage, "t": round(float(t), 2), "file": name})
        return out


class MockAnalyzer:
    """Returns the fixture result for any video; key frames come from that video (or flat drawings)."""

    mock = True

    def __init__(self, path: str | Path = MOCK_PATH):
        self.path = Path(path)

    def analyze(self, video_path: str | Path | None, work_dir: str | Path) -> dict:
        work = Path(work_dir)
        work.mkdir(parents=True, exist_ok=True)
        result = json.loads(self.path.read_text(encoding="utf-8"))
        result["mock"] = True
        meta = None
        if video_path is not None:
            try:
                meta = video_meta(video_path)
            except AnalysisError as exc:
                return {"ok": False, "error": str(exc), "verdict": None, "mock": True, "warnings": [],
                        "steps": [{"step": "video", "ok": False, "seconds": 0.0, "error": str(exc)}]}
        for kf in result.get("keyframes", []):
            frame = read_frame_at(video_path, kf["t"]) if video_path is not None else None
            save_jpeg(frame if frame is not None else schematic_frame(kf["stage"]), work / kf["file"])
        if meta:
            result["video"].update({k: meta[k] for k in ("fps", "width", "height")})
        return result
