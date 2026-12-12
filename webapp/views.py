"""Presentation helpers of the web app: number formats, the stage timeline SVG, contribution bars, and the
«Експерименти» page built at request time from the result files in outputs/results."""
from __future__ import annotations

import csv
import json
import logging
import math
import re
from collections import Counter
from pathlib import Path
from typing import Callable

from markupsafe import Markup

from smokestage import config
from smokestage.features import FEATURE_UA as FEAT_UA

from . import mdlite

log = logging.getLogger(__name__)

NBSP = " "
STAGE_ORDER = ["raise", "hold", "lower", "exhale"]
STAGE_SHORT = {"rest": "поза жестом", "raise": "піднесення", "hold": "затримка", "lower": "опускання",
               "exhale": "видих"}
RELIABILITY = {"висока": ("high", 3), "середня": ("medium", 2), "знижена": ("reduced", 1)}
MODEL_UA = {
    "stage": ("Ознаки етапів", "градієнтний бустинг"),
    "frames": ("Кадри", "ResNet-50 + трансформер"),
    "stgcn": ("Скелет", "ST-GCN"),
    "r2plus1d": ("Відео", "R(2+1)D-18"),
}
STEP_UA = {
    "video": "Читання відео", "trim": "Обрізання відео до 60 с", "pose": "Поза людини (MediaPipe)",
    "import_stages": "Модуль етапів жесту", "stages": "Сигнал «рука — рот» і етапи",
    "window_stages": "Етапи в проаналізованому фрагменті",
    "objects": "Предмети біля рота (YOLO11n)", "features": "Ознаки етапів",
    "frame_features": "Ознаки кадрів (ResNet-50)", "r3d_frames": "Кадри для R(2+1)D-18",
    "fusion": "Поєднання моделей", "shapley": "Внесок етапів (значення Шеплі)", "keyframes": "Ключові кадри",
    "internal": "Внутрішня помилка",
}
# feature -> (label, unit, digits); digits None = percent
FEATURE_UA = {
    "hold_dur_max": ("Найдовша затримка руки біля рота", "с", 1),
    "hold_dur_med": ("Типова затримка (медіана)", "с", 1),
    "n_cycles": ("Жестів «рука — рот» у відео", "", 0),
    "obj_cigarette": ("Сигарета в руці (впевненість детектора)", "", 2),
    "obj_vessel": ("Чашка, склянка чи пляшка", "", 2),
    "obj_phone": ("Телефон", "", 2),
    "obj_utensil": ("Виделка, ложка чи ніж", "", 2),
    "obj_food": ("Їжа", "", 2),
    "obj_toothbrush": ("Зубна щітка", "", 2),
    "exh_funnel": ("Губи трубочкою після жесту (MediaPipe)", "з 1", 2),
    "exh_pucker": ("Губи витягнуті після жесту", "з 1", 2),
    "raise_dur": ("Піднесення руки", "с", 1),
    "lower_dur": ("Опускання руки", "с", 1),
    "raise_speed": ("Швидкість піднесення", "ширини голови/с", 1),
    "lower_speed": ("Швидкість опускання", "ширини голови/с", 1),
    "hold_min_d": ("Найменша відстань рука — рот", "ширини голови", 2),
    "hold_jaw": ("Відкритий рот під час затримки", "з 1", 2),
    "hold_hand_ear": ("Відстань руки до вуха під час затримки", "ширини голови", 1),
    "cycles_per_10s": ("Жестів за 10 с", "", 1),
    "interval_med": ("Інтервал між жестами (медіана)", "с", 1),
    "near_frac": ("Частка часу з рукою біля рота", "", None),
}
REPORTS = [  # (glob under outputs/results, title)
    ("summary.md", "Підсумок експериментів"),
    ("significance/significance.md", "Значущість етапів для кожної пари «куріння — схожа дія»"),
    ("stages/stages_eatsense.md", "Перевірка поділу на етапи на EatSense"),
    ("stages/stage_stats.md", "Тривалості етапів за класами"),
    ("detector/*.md", "Детектор сигарет"),
]
SECTIONS = [  # (id, table-of-contents label, card title)
    ("summary", "Коротко", "Коротко"),
    ("accuracy", "Точність на 9 діях", "Точність розпізнавання 9 дій"),
    ("training", "Графіки навчання", "Графіки навчання"),
    ("pairs", "Куріння проти схожих дій", "Розрізнення куріння і схожих дій"),
    ("significance", "Значущість етапів", "Значущість етапів жесту (наукова новизна)"),
    ("eatsense", "Перевірка етапів", "Перевірка поділу жесту на етапи (EatSense)"),
    ("durations", "Тривалості етапів", "Тривалості етапів за класами"),
    ("hmdb", "HMDB51 і надійність", "Зовнішній тест HMDB51 і надійність висновку"),
    ("detector", "Детектор сигарет", "Детектор сигарет (YOLO11n)"),
    ("reports", "Повні звіти", "Повні звіти"),
]
MODELS = ["stage", "frames", "stgcn", "r2plus1d"]
FUSIONS = {"fusion_lr": ("Поєднання моделей", "логістична регресія"),
           "fusion_mean": ("Поєднання моделей", "середнє ймовірностей")}
GROUPS5 = STAGE_ORDER + ["rhythm"]                    # stage-model players: 4 stages + repetitions
GROUP_UA = {**config.STAGE_UA, "rhythm": "повтори жесту (ритм)"}
LEVELS = ["висока", "середня", "знижена"]
HMDB_OTHER_UA = {"chew": "жування", "talk": "розмова", "laugh": "сміх", "smile": "усмішка", "kiss": "поцілунок"}
SIG_UA = {"freeze": "заморожування", "neutral": "нейтральне заповнення", "drop": "вилучення кадрів",
          "delta_auc": "ΔAUC", "shapley": "Шеплі", "permute": "перестановка", "absent": "NaN (етапу немає)",
          "strategy": "Способи приховування етапу", "seed": "Сіди (повторні навчання)", "method": "ΔAUC проти Шеплі",
          "how": "Модель етапів: перестановка проти NaN"}
STAGE_STATS_UA = {"hold_med": "медіана затримки в кліпі, с", "n_cycles": "циклів «рука — рот» на кліп"}
OVERFIT_GAP, MILD_GAP = 0.15, 0.05      # train − val accuracy at the last epoch: over-fitting / mild gap
RAW_EXT = {".png", ".jpg", ".jpeg", ".svg", ".csv", ".md", ".json", ".txt"}  # what /results/<path> serves
BANNED = (("не впевнений", "знижена надійність"), ("Не впевнений", "Знижена надійність"),
          ("не знаю", "знижена надійність"), ("Не знаю", "Знижена надійність"))


# ------------------------------------------------------------------------------------------- formats

def num(x, digits: int = 1) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "—"
    return f"{float(x):.{digits}f}".replace(".", ",").replace("-", "−")


def pct(p, digits: int = 0) -> str:
    return "—" if p is None else f"{num(100 * float(p), digits)}{NBSP}%"


def seconds(x) -> str:
    return "—" if x is None else f"{num(x, 1)}{NBSP}с"


def cap(text) -> str:
    """Upper-case the first letter only (Jinja's ``capitalize`` lower-cases the rest)."""
    text = "" if text is None else str(text)
    return text[:1].upper() + text[1:]


def site_terms(text: str) -> str:
    for old, new in BANNED:
        text = text.replace(old, new)
    return text


# ------------------------------------------------------------------------------------------- timeline SVG

def _nice_step(span: float, target: int) -> float:
    for step in (0.25, 0.5, 1, 2, 5, 10, 15, 30, 60):
        if span / step <= target:
            return step
    return 120.0


def _ticks(lo: float, hi: float, step: float) -> list[float]:
    n = int(math.floor(hi / step + 1e-9))
    return [round(k * step, 6) for k in range(int(math.ceil(lo / step - 1e-9)), n + 1)]


def timeline_svg(tl: dict | None, duration: float | None = None, compact: bool = False,
                 window: list | None = None) -> Markup:
    """Hand–mouth distance over time with coloured stage bands (inline SVG; colours come from CSS classes);
    ``window`` = [t0, t1] outlines the part of the video the models analysed."""
    if not tl or not tl.get("times"):
        return Markup("")
    times = [float(t) for t in tl["times"]]
    d = tl.get("d") or [None] * len(times)
    labels = tl.get("labels") or [0] * len(times)
    dt = (times[-1] - times[0]) / (len(times) - 1) if len(times) > 1 else 0.1
    T = max(float(duration or 0), times[-1] + dt / 2, 0.5)
    W, H = (400, 250) if compact else (760, 272)
    ml, mr, mt, mb = (34, 10, 30, 44) if compact else (46, 16, 30, 36)
    pw, ph = W - ml - mr, H - mt - mb
    vals = sorted(float(v) for v in d if v is not None)
    hi = vals[int(0.98 * (len(vals) - 1))] if vals else 2.0
    ymax = max(2.0, min(6.0, math.ceil(hi * 1.1 * 2) / 2))

    def sx(t):
        return ml + pw * min(max(t, 0.0), T) / T

    def sy(v):
        return mt + ph * (1 - min(max(v, 0.0), ymax) / ymax)

    parts = [f'<svg class="chart timeline {"chart--compact" if compact else "chart--wide"}" viewBox="0 0 {W} {H}" '
             f'role="img" aria-labelledby="tl-title-{int(compact)}" preserveAspectRatio="xMidYMid meet">',
             f'<title id="tl-title-{int(compact)}">Відстань «рука — рот» і етапи жесту за часом</title>']
    i = 0
    while i < len(labels):
        j = i
        while j + 1 < len(labels) and labels[j + 1] == labels[i]:
            j += 1
        code = int(labels[i])
        if 0 < code < len(config.STAGES):
            x0, x1 = sx(times[i] - dt / 2), sx(times[j] + dt / 2)
            parts.append(f'<rect class="band band-{config.STAGES[code]}" x="{x0:.1f}" y="{mt}" '
                         f'width="{max(x1 - x0, 1):.1f}" height="{ph}"><title>{STAGE_SHORT[config.STAGES[code]]}: '
                         f'{num(times[i] - dt / 2)}–{num(times[j] + dt / 2)} с</title></rect>')
        i = j + 1
    if window:
        x0, x1 = sx(float(window[0])), sx(float(window[1]))
        parts.append(f'<rect class="win" x="{x0:.1f}" y="{mt}" width="{max(x1 - x0, 1):.1f}" height="{ph}">'
                     f'<title>Проаналізований фрагмент: {num(window[0])}–{num(window[1])} с</title></rect>')
    ystep = 0.5 if ymax <= 2.5 else 1.0
    for v in _ticks(0, ymax, ystep):
        y = sy(v)
        parts.append(f'<line class="grid" x1="{ml}" x2="{W - mr}" y1="{y:.1f}" y2="{y:.1f}"/>')
        parts.append(f'<text class="tick" x="{ml - 6}" y="{y + 4:.1f}" text-anchor="end">'
                     f'{num(v, 1 if v % 1 else 0)}</text>')
    near = tl.get("near_thr")
    if near is not None and 0 < near < ymax:
        y = sy(float(near))
        parts.append(f'<line class="thr-line" x1="{ml}" x2="{W - mr}" y1="{y:.1f}" y2="{y:.1f}"/>')
    path, pen = [], False
    for t, v in zip(times, d):
        if v is None:
            pen = False
            continue
        path.append(f"{'L' if pen else 'M'}{sx(t):.1f},{sy(float(v)):.1f}")
        pen = True
    if path:
        parts.append(f'<path class="line s-d" d="{" ".join(path)}"/>')
    xstep = _nice_step(T, 6 if compact else 12)
    for t in _ticks(0, T, xstep):
        x = sx(t)
        parts.append(f'<line class="axis" x1="{x:.1f}" x2="{x:.1f}" y1="{mt + ph}" y2="{mt + ph + 4}"/>')
        parts.append(f'<text class="tick" x="{x:.1f}" y="{mt + ph + 17}" text-anchor="middle">'
                     f'{num(t, 0 if float(t).is_integer() else 1)}</text>')
    parts.append(f'<line class="axis" x1="{ml}" x2="{W - mr}" y1="{mt + ph}" y2="{mt + ph}"/>')
    parts.append(f'<text class="axis-title" x="{W - mr}" y="{H - 4}" text-anchor="end">час, с</text>')
    parts.append(f'<text class="axis-title" x="{ml - 6 if compact else 4}" y="14" text-anchor="start">'
                 f'{"відстань, ширини голови" if compact else "відстань рука — рот, у ширинах голови"}</text>')
    parts.append("</svg>")
    return Markup("".join(parts))


# ------------------------------------------------------------------------------------------- result page

def contrib_rows(r: dict) -> list[dict]:
    c = r.get("stage_contrib") or {}
    if not c:
        return []
    scale = max((abs(v) for v in c.values() if v is not None), default=0.0) or 1.0
    rows = []
    for s in STAGE_ORDER:
        v = c.get(s)
        if v is None:
            continue
        rows.append({"stage": s, "name": STAGE_SHORT[s], "value": v,
                     "text": ("+" if v > 0 else "") + num(v, 2), "side": "pos" if v >= 0 else "neg",
                     "width": round(50 * abs(v) / scale, 1), "key": s == r.get("key_stage")})
    return rows


def prob_rows(probs: dict | None) -> list[dict]:
    if not probs:
        return []
    rows = sorted(((c, float(p)) for c, p in probs.items() if p is not None), key=lambda cp: -cp[1])
    return [{"cls": c, "name": config.CLASS_UA.get(c, c), "p": p, "text": pct(p, 1 if p < 0.1 else 0),
             "width": round(100 * p, 1)} for c, p in rows]


def model_rows(models: dict | None, fused_cls: str | None) -> list[dict]:
    out = []
    for name in ("stage", "frames", "stgcn", "r2plus1d"):
        probs = (models or {}).get(name)
        title, net = MODEL_UA[name]
        if not probs:
            out.append({"name": title, "net": net, "available": False})
            continue
        top = max(probs, key=lambda c: probs[c] or 0)
        out.append({"name": title, "net": net, "available": True, "top": config.CLASS_UA.get(top, top),
                    "p": pct(probs[top]), "smoking": pct(probs.get("smoking")), "agrees": top == fused_cls})
    return out


def feature_rows(features: dict | None, limit: int = 10) -> list[dict]:
    out = []
    for key, (label, unit, digits) in FEATURE_UA.items():
        v = (features or {}).get(key)
        if v is None or (isinstance(v, float) and not math.isfinite(v)):
            continue
        if key.startswith("obj_") and v < 0.05 and key != "obj_cigarette":
            continue
        text = pct(v) if digits is None else num(v, digits) + (f"{NBSP}{unit}" if unit else "")
        out.append({"key": key, "label": label, "value": text})
    return out[:limit]


def step_rows(steps: list | None) -> list[dict]:
    out = []
    for s in steps or []:
        name = s.get("step", "")
        if name.startswith("model:"):
            _, model, seed = (name.split(":") + ["", ""])[:3]
            title, net = MODEL_UA.get(model, (model, ""))
            label = f"Модель «{title}» ({net})" + (f", {seed.replace('seed', 'зерно ')}" if seed else "")
        else:
            label = STEP_UA.get(name, name)
        out.append({"label": label, "ok": bool(s.get("ok")), "seconds": s.get("seconds"),
                    "error": s.get("error")})
    return out


def result_view(r: dict) -> dict:
    """Everything the result template needs, with safe defaults for partial (failed) analyses."""
    v = r.get("verdict") or {}
    level = v.get("reliability")
    rel_class, notches = RELIABILITY.get(level, ("reduced", 1))
    cycles = r.get("cycles") or []
    duration = (r.get("video") or {}).get("duration")
    window = r.get("analysis_window")
    if not (window and duration and window[1] - window[0] < duration - 1e-3):
        window = None  # the models saw the whole video
    kfs = [dict(k, stage_name=STAGE_SHORT.get(k.get("stage"), k.get("stage")),
                stage_full=config.STAGE_UA.get(k.get("stage"), k.get("stage"))) for k in r.get("keyframes") or []]
    key_stage = r.get("key_stage")
    probs = v.get("probs") or {}
    pair = r.get("stage_contrib_pair") or ["smoking", None]
    reason = (v.get("reliability_reason") or "").strip().rstrip(".")
    return {
        "ok": bool(r.get("ok")) and bool(v), "v": v, "rel_class": rel_class, "notches": notches,
        "reason": site_terms(reason[:1].lower() + reason[1:]),
        "segments": [k < notches for k in range(3)],
        "p_top": pct(probs.get(v.get("class"))) if v else None,
        "key_stage": key_stage, "key_stage_name": config.STAGE_UA.get(key_stage) if key_stage else None,
        "timeline_wide": timeline_svg(r.get("timeline"), duration, window=window),
        "timeline_compact": timeline_svg(r.get("timeline"), duration, compact=True, window=window),
        "window": window,
        "stages_present": [s for s in STAGE_ORDER if any(c.get(s) for c in cycles)] or STAGE_ORDER,
        "n_cycles": len(cycles), "cycles": cycles,
        "contrib": contrib_rows(r), "pair_name": config.CLASS_UA.get(pair[1]) if pair[1] else None,
        "contrib_models": [MODEL_UA[m][1] for m in r.get("stage_contrib_models") or [] if m in MODEL_UA],
        "probs": prob_rows(probs), "models": model_rows(r.get("models"), v.get("class")),
        "features": feature_rows(r.get("features")), "steps": step_rows(r.get("steps")),
        "failed_steps": [s for s in step_rows(r.get("steps")) if not s["ok"]],
        "keyframes": kfs, "quality": r.get("quality") or {}, "video": r.get("video") or {},
        "explanation": [site_terms(s) for s in r.get("explanation") or []],
        "warnings": r.get("warnings") or [], "mock": bool(r.get("mock")),
        "error": site_terms(r["error"]) if r.get("error") else None,
    }


# ------------------------------------------------------------------------------------------- experiments: helpers

def _fl(x) -> float | None:
    """Finite float or None (CSV cells and JSON values alike)."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _dig(d, *keys):
    for k in keys:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def count(n) -> str:
    """Integer with thin-space thousands (171 154)."""
    v = _fl(n)
    return "—" if v is None else f"{int(round(v)):,}".replace(",", NBSP)


def pval(p) -> str:
    p = _fl(p)
    return "—" if p is None else ("< 0,001" if p < 0.001 else num(p, 3))


def _plural(n: int, one: str, few: str, many: str) -> str:
    n = abs(int(n))
    if n % 10 == 1 and n % 100 != 11:
        return one
    return few if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14 else many


def _join(items: list[str]) -> str:
    items = [i for i in items if i]
    return items[0] if len(items) == 1 else (", ".join(items[:-1]) + " і " + items[-1] if items else "")


def stat(v, lo=None, hi=None, digits: int = 3) -> dict:
    """Table cell: value, its 95 % CI and flags (CI wholly above / below 0)."""
    v, lo, hi = _fl(v), _fl(lo), _fl(hi)
    has_ci = lo is not None and hi is not None
    return {"v": v, "text": num(v, digits), "ci": f"[{num(lo, digits)}; {num(hi, digits)}]" if has_ci else "",
            "lo": lo, "hi": hi, "pos": has_ci and lo > 0, "neg": has_ci and hi < 0}


def _vstat(d, digits: int = 3) -> dict:
    """stat() of a {"value", "ci_low", "ci_high"} block."""
    d = d if isinstance(d, dict) else {}
    return stat(d.get("value"), d.get("ci_low"), d.get("ci_high"), digits)


def _ci_pct(d, digits: int = 1) -> str:
    """«80,3–84,8 %» from a {"ci_low", "ci_high"} block."""
    lo, hi = _fl(_dig(d, "ci_low")), _fl(_dig(d, "ci_high"))
    return "" if lo is None or hi is None else f"{num(100 * lo, digits)}–{num(100 * hi, digits)}{NBSP}%"


def _model_title(name: str) -> tuple[str, str]:
    return MODEL_UA.get(name) or FUSIONS.get(name) or (name, "")


def _md_section(text: str, heading: str) -> str:
    """Body of the Markdown section whose heading contains ``heading`` (up to the next heading of that level)."""
    out, level = [], None
    for line in text.splitlines():
        m = re.match(r"^(#{1,6})\s+(.*)$", line.strip())
        if level is None:
            if m and heading in m.group(2):
                level = len(m.group(1))
            continue
        if m and len(m.group(1)) <= level:
            break
        out.append(line)
    return "\n".join(out).strip()


class _Results:
    """Cached access to the files under outputs/results; a missing or broken file reads as None."""

    def __init__(self, root: Path, url: Callable[[str], str]):
        self.root, self.url, self._cache = Path(root), url, {}

    def _load(self, rel: str, reader):
        if rel not in self._cache:
            try:
                self._cache[rel] = reader(self.root / rel)
            except (OSError, ValueError, UnicodeDecodeError, csv.Error):
                self._cache[rel] = None
        return self._cache[rel]

    def json(self, rel: str):
        return self._load(rel, lambda p: json.loads(p.read_text(encoding="utf-8")))

    def csv(self, rel: str) -> list[dict] | None:
        def read(p: Path):
            with open(p, newline="", encoding="utf-8") as f:
                return list(csv.DictReader(f))
        return self._load(rel, read)

    def text(self, rel: str) -> str | None:
        return self._load(rel, lambda p: p.read_text(encoding="utf-8"))

    def fig(self, rel: str, caption: str, *alts: str) -> dict | None:
        """The first existing figure among ``rel`` and ``alts`` (relative paths), as {url, file, caption}."""
        for r in (rel, *alts):
            if (self.root / r).is_file():
                return {"url": self.url(r), "file": r, "caption": caption}
        return None

    def link(self, rel: str) -> dict | None:
        return {"url": self.url(rel), "file": rel} if (self.root / rel).is_file() else None


def _model_eval(models: dict | None, name: str) -> tuple[dict | None, str]:
    """Evaluation block the report shows for a model: the seed ensemble if present, else its first seed."""
    m = (models or {}).get(name) or {}
    if m.get("ensemble"):
        n = len(m.get("seeds") or [])
        return m["ensemble"], f"ансамбль {n} {_plural(n, 'сіду', 'сідів', 'сідів')}"
    seeds = m.get("seeds") or sorted(m.get("per_seed") or {}, key=lambda s: int(s))
    if seeds:
        return _dig(m, "per_seed", str(seeds[0])), f"сід {seeds[0]}"
    return None, ""


def _evaluated(summ: dict) -> list[tuple[str, dict, str]]:
    """(name, evaluation block, source text) for the four models and the two fusions present in summary.json."""
    out = []
    for name in MODELS:
        ev, src = _model_eval(summ.get("models"), name)
        if ev:
            out.append((name, ev, src))
    for name in FUSIONS:
        ev = _dig(summ, "fusion", name)
        if ev:
            out.append((name, ev, "навчено на валідації"))
    return out


# ------------------------------------------------------------------------------------------- experiments: sections

def _accuracy(res: _Results) -> dict | None:
    summ = res.json("summary.json")
    if not summ:
        return None
    rows = []
    for name, ev, src in _evaluated(summ):
        t = ev.get("test")
        if not t:
            continue
        title, net = _model_title(name)
        sm = _dig(summ, "models", name, "seed_mean", "accuracy") or {}
        n_seeds = int(sm.get("n_seeds") or 0)
        seeds = (f"{num(sm.get('mean'), 3)} ± {num(sm.get('std'), 3)} "
                 f"({n_seeds} {_plural(n_seeds, 'сід', 'сіди', 'сідів')})" if n_seeds > 1 else "—")
        rows.append({"name": title, "net": net, "src": src, "n": count(t.get("n")), "fusion": name in FUSIONS,
                     "key": name == "fusion_lr", "acc": _vstat(t.get("accuracy")), "f1": _vstat(t.get("macro_f1")),
                     "seeds": seeds})
    if not rows:
        return None
    lr = _dig(summ, "fusion", "fusion_lr", "test") or {}
    per_class = [{"name": config.CLASS_UA.get(c, c), "smoking": c == "smoking", "p": num(v.get("precision"), 3),
                  "r": num(v.get("recall"), 3), "f1": num(v.get("f1"), 3), "n": count(v.get("support"))}
                 for c, v in (lr.get("per_class") or {}).items()]
    others = [res.fig(f"figures/confusion_{m}.png", "Матриця помилок: {} ({})".format(*_model_title(m)))
              for m in MODELS + ["fusion_mean"]]
    return {"rows": rows, "per_class": per_class, "notes": _confusion_notes(lr.get("confusion")),
            "n_boot": summ.get("n_boot"),
            "figure": res.fig("figures/confusion_fusion_lr.png",
                              "Матриця помилок поєднання моделей (логістична регресія), тест Kinetics"),
            "others": [f for f in others if f]}


def _confusion_notes(cm) -> list[str]:
    """Plain reading of the fused confusion matrix (rows = true class, columns = predicted)."""
    k = len(config.CLASSES)
    if not (isinstance(cm, list) and len(cm) == k and all(isinstance(r, list) and len(r) == k for r in cm)):
        return []
    s, ua = config.CLASSES.index("smoking"), config.CLASS_UA
    row, col = cm[s], [cm[i][s] for i in range(k)]
    n_s, n_all = sum(row), sum(map(sum, cm))
    notes = [f"Із {n_s} тестових відео куріння правильно розпізнано {row[s]}."]
    misses = sorted(((row[j], j) for j in range(k) if j != s and row[j]), reverse=True)[:3]
    if misses:
        notes.append("Пропущене куріння модель найчастіше відносить до класів: " +
                     _join([f"«{ua[config.CLASSES[j]]}» ({c})" for c, j in misses]) + ".")
    n_false = sum(col) - col[s]
    alarms = sorted(((col[i], i) for i in range(k) if i != s and col[i]), reverse=True)[:3]
    if alarms:
        notes.append(f"Хибна тривога «куріння» — на {n_false} з {n_all - n_s} відео інших дій; найчастіше на класах " +
                     _join([f"«{ua[config.CLASSES[i]]}» ({c})" for c, i in alarms]) + ".")
    worst = max(((cm[i][j], i, j) for i in range(k) for j in range(k) if i != j), default=None)
    if worst and worst[0]:
        c, i, j = worst
        notes.append(f"Найчастіша помилка серед усіх дій: «{ua[config.CLASSES[i]]}» → «{ua[config.CLASSES[j]]}» ({c}).")
    return notes


def _history(rows: list[dict] | None) -> dict | None:
    """Best epoch (val macro-F1, as the training scripts select it), last-epoch accuracies and the train−val gap."""
    pts = []
    for r in rows or []:
        e, va = _fl(r.get("epoch")), _fl(r.get("val_acc"))
        if e is not None and va is not None:
            f1 = _fl(r.get("val_macro_f1"))
            pts.append({"epoch": int(e), "va": va, "ta": _fl(r.get("train_acc")), "f1": va if f1 is None else f1,
                        "vl": _fl(r.get("val_loss"))})
    if not pts:
        return None
    best, last = max(pts, key=lambda p: p["f1"]), pts[-1]
    losses = [p for p in pts if p["vl"] is not None]
    min_loss = min(losses, key=lambda p: p["vl"]) if losses else None
    gap = None if last["ta"] is None else last["ta"] - last["va"]
    return {"best": best["epoch"], "best_f1": best["f1"], "n": last["epoch"], "va_last": last["va"],
            "ta_last": last["ta"], "gap": gap, "min_loss_epoch": min_loss["epoch"] if min_loss else None,
            "loss_rises": bool(min_loss and last["vl"] is not None and min_loss["epoch"] < last["epoch"]
                               and last["vl"] > 1.05 * min_loss["vl"])}


def _history_text(h: dict, boosting: bool) -> tuple[str, str, str]:
    """Two-sentence caption reading the curve, and the badge (label, tone) for over-fitting."""
    if boosting:
        first = (f"Бустинг зупинився після {h['n']} ітерацій (рання зупинка за втратами); найвищий macro-F1 на "
                 f"валідації ({num(h['best_f1'], 3)}) — на ітерації {h['best']}, точність на валідації в кінці — "
                 f"{num(h['va_last'], 3)}.")
    else:
        first = (f"Найвищий macro-F1 на валідації ({num(h['best_f1'], 3)}) — на епосі {h['best']} з {h['n']}, її ваги "
                 f"й збережено; точність на валідації в кінці навчання — {num(h['va_last'], 3)}.")
    gap, ta, va = h["gap"], num(h["ta_last"], 3), num(h["va_last"], 3)
    if gap is None:
        return first, "", ""
    loss = (f" (втрати на валідації найменші вже на {'ітерації' if boosting else 'епосі'} {h['min_loss_epoch']}, "
            "далі зростають)" if h["loss_rises"] else "")
    if gap >= OVERFIT_GAP:
        second = (f"Точність на навчанні ({ta}) значно вища, ніж на валідації ({va}) — ознака перенавчання{loss}; "
                  "тому всі висновки зроблено лише за валідацією й тестом.")
        return first + " " + second, "перенавчання", "warn"
    if gap >= MILD_GAP:
        second = f"Точність на навчанні ({ta}) помірно вища, ніж на валідації ({va}) — легке перенавчання{loss}."
        return first + " " + second, "легке перенавчання", "neutral"
    second = f"Криві навчання й валідації йдуть поруч ({ta} і {va}) — ознак перенавчання немає."
    return first + " " + second, "без перенавчання", "good"


def _seeds_on_disk(res: _Results, model: str) -> list[int]:
    seeds = set()
    paths = list((res.root / model).glob("history_seed*.csv"))
    paths += list((res.root / "figures").glob(f"curves_{model}_seed*.png"))
    for p in paths:
        m = re.search(r"seed(\d+)\.", p.name)
        if m:
            seeds.add(int(m.group(1)))
    return sorted(seeds)


def _training(res: _Results) -> dict | None:
    cards = []
    for model in MODELS:
        seeds = _seeds_on_disk(res, model)
        if not seeds:
            continue
        title, net = MODEL_UA[model]
        runs = []
        for k in seeds:
            h = _history(res.csv(f"{model}/history_seed{k}.csv"))
            text, badge, tone = _history_text(h, model == "stage") if h else ("", "", "")
            runs.append({"seed": k, "h": h, "text": text, "badge": badge, "tone": tone,
                         "fig": res.fig(f"figures/curves_{model}_seed{k}.png", f"{title} ({net}), сід {k}",
                                        f"{model}/curves_seed{k}.png"),
                         "csv": res.link(f"{model}/history_seed{k}.csv")})
        main = next((r for r in runs if r["seed"] == 0), runs[0])
        cards.append({"model": model, "title": title, "net": net, "main": main, "boosting": model == "stage",
                      "others": [r for r in runs if r is not main]})
    return {"cards": cards} if cards else None


def _pairs(res: _Results) -> dict | None:
    summ = res.json("summary.json")
    if not summ:
        return None
    cols = []
    for name, ev, src in _evaluated(summ):
        auc = _dig(ev, "test", "pairwise_auc")
        if auc:
            title, net = _model_title(name)
            cols.append({"name": name, "title": title, "net": net, "src": src, "fusion": name in FUSIONS, "auc": auc})
    if not cols:
        return None
    rows = [{"name": config.CLASS_UA[p],
             "cells": [dict(stat(_dig(c["auc"], p, "auc"), _dig(c["auc"], p, "ci_low"), _dig(c["auc"], p, "ci_high")),
                            fusion=c["fusion"]) for c in cols]}
            for p in config.LOOKALIKES if any(p in c["auc"] for c in cols)]
    ranges = []
    for i, c in enumerate(cols):
        vals = [r["cells"][i]["v"] for r in rows if r["cells"][i]["v"] is not None]
        ranges.append(f"{num(min(vals), 3)}–{num(max(vals), 3)}" if vals else "—")
    notes = []
    lr = next((c for c in cols if c["name"] == "fusion_lr"), None)
    if lr:
        vals = {p: _fl(_dig(lr["auc"], p, "auc")) for p in config.LOOKALIKES}
        vals = {p: v for p, v in vals.items() if v is not None}
        if vals:
            lo, hi = min(vals, key=vals.get), max(vals, key=vals.get)
            notes.append(f"Після поєднання моделей найважче відрізнити куріння від дії «{config.CLASS_UA[lo]}» "
                         f"(AUC {num(vals[lo], 3)}), найлегше — від дії «{config.CLASS_UA[hi]}» ({num(vals[hi], 3)}).")
    singles = [(i, c, [r["cells"][i]["v"] for r in rows if r["cells"][i]["v"] is not None])
               for i, c in enumerate(cols) if not c["fusion"]]
    singles = [(i, c, v) for i, c, v in singles if v]
    if singles:
        weak = min(singles, key=lambda icv: sum(icv[2]) / len(icv[2]))[1]
        strong = max(singles, key=lambda icv: sum(icv[2]) / len(icv[2]))[1]
        notes.append(f"Серед окремих моделей у середньому найкраще розрізняє «{strong['title']}» ({strong['net']}), "
                     f"найслабше — «{weak['title']}» ({weak['net']}).")
        if lr:
            k = cols.index(lr)
            wins = sum(1 for r in rows if r["cells"][k]["v"] is not None and all(
                r["cells"][k]["v"] >= r["cells"][i]["v"] for i, _, _ in singles if r["cells"][i]["v"] is not None))
            notes.append(f"Поєднання (логістична регресія) має AUC не нижчу, ніж кожна окрема модель, у {wins} з "
                         f"{len(rows)} пар.")
    return {"cols": cols, "rows": rows, "ranges": ranges, "notes": notes}


def _sig_main(sig: dict, pairs: list[str]) -> list[dict]:
    rows = []
    for p in pairs:
        s = sig[p]
        cells = []
        for st in STAGE_ORDER:
            c = (s.get("stages") or {}).get(st) or {}
            ci = c.get("ci") or [None, None]
            cells.append(dict(stat(c.get("delta"), *ci[:2]), key=st == s.get("key_stage"),
                              top=st == s.get("top_stage")))
        rh = s.get("rhythm") or {}
        feat = s.get("key_feature") or s.get("top_feature")
        rows.append({"pair": p, "name": s.get("pair_ua") or config.CLASS_UA.get(p, p), "cells": cells,
                     "rhythm": stat(rh.get("delta"), *(rh.get("ci") or [None, None])[:2]) if rh else None,
                     "key": config.STAGE_UA.get(s.get("key_stage")) if s.get("key_stage") else None,
                     "feature": FEAT_UA.get(feat, feat) if feat else None, "feature_ok": bool(s.get("key_feature"))})
    return rows


def _sig_control(delta: list[dict], pairs: list[str]) -> dict | None:
    pooled = {(r["pair"], r["stage"]): r for r in delta if r.get("model") == "all" and r.get("strategy") == "freeze"}
    if not pooled:
        return None
    ctrl, excess = [], []
    for p in pairs:
        cr, ex = [], []
        for st in STAGE_ORDER:
            c = pooled.get((p, f"control_{st}")) or {}
            cr.append(stat(c.get("delta"), c.get("ci_low"), c.get("ci_high")))
            r = pooled.get((p, st)) or {}
            if _fl(r.get("vs_control_low")) is None:
                ex.append(dict(stat(None), na=True, n=count(r.get("n_clean")) if r else "—"))
            else:
                ex.append(dict(stat(r.get("vs_control"), r.get("vs_control_low"), r.get("vs_control_high")),
                               na=False, n=count(r.get("n_clean"))))
        ctrl.append({"name": config.CLASS_UA[p], "cells": cr})
        excess.append({"name": config.CLASS_UA[p], "cells": ex})
    clean = []
    for st in STAGE_ORDER:
        vals = [_fl(r.get("clean_frac")) for (p, s), r in pooled.items() if s == f"control_{st}"]
        vals = [v for v in vals if v is not None]
        clean.append(pct(sum(vals) / len(vals)) if vals else "—")
    return {"control": ctrl, "excess": excess, "clean": clean}


def _sig_by_model(delta: list[dict]) -> list[dict]:
    """ΔAUC per model × strategy × pair (mean over seeds), as in the full report."""
    acc: dict[tuple, list] = {}
    for r in delta:
        if r.get("model") in ("all", None) or r.get("stage") not in STAGE_ORDER:
            continue
        v = _fl(r.get("delta"))
        if v is not None:
            acc.setdefault((r["model"], r["strategy"], r["pair"], r["stage"]), []).append(v)
    rows = []
    for model in [m for m in MODELS if m != "stage"]:
        for strategy in ("freeze", "neutral", "drop"):
            for p in config.LOOKALIKES:
                vals = [acc.get((model, strategy, p, st)) for st in STAGE_ORDER]
                if any(vals):
                    means = [sum(v) / len(v) if v else None for v in vals]
                    top = max((m for m in means if m is not None), default=None)
                    rows.append({"model": MODEL_UA[model][0], "net": MODEL_UA[model][1], "strategy": SIG_UA[strategy],
                                 "pair": config.CLASS_UA[p],
                                 "cells": [{"text": num(m, 3), "top": m is not None and m == top} for m in means]})
    return rows


def _sig_shapley(rows: list[dict] | None) -> list[dict]:
    """Seed-mean Shapley values per model × pair (sequence models: freeze; stage model: permutation)."""
    sel = [r for r in rows or [] if r.get("seed") == "mean" and r.get("subset") == "diff"
           and (r.get("model") != "stage" or r.get("strategy") == "permute")]
    by: dict[tuple, dict] = {}
    for r in sel:
        by.setdefault((r["model"], r["pair"]), {})[r["stage"]] = r
    out = []
    for model in ["frames", "stgcn", "r2plus1d", "stage"]:
        for p in config.LOOKALIKES:
            g = by.get((model, p))
            if not g:
                continue
            cells = [stat(g[s]["mean"], g[s]["ci_low"], g[s]["ci_high"], 2) if s in g else None for s in GROUPS5]
            top = max((c["v"] for c in cells if c and c["v"] is not None), default=None)
            for c in cells:
                if c:
                    c["top"] = c["v"] is not None and c["v"] == top
            top_stage = next((s for s, c in zip(GROUPS5, cells) if c and c.get("top")), None)
            out.append({"model": MODEL_UA[model][0], "net": MODEL_UA[model][1], "pair": config.CLASS_UA[p],
                        "cells": cells, "top_stage": top_stage})
    return out


def _sig_groups(rows: list[dict] | None, how: str) -> list[dict]:
    sel = [r for r in rows or [] if r.get("seed") == "mean" and r.get("how") == how]
    out = []
    for p in config.LOOKALIKES:
        g = {r["group"]: r for r in sel if r.get("pair") == p}
        if g:
            cells = [stat(g[s]["delta"], g[s]["ci_low"], g[s]["ci_high"]) if s in g else stat(None) for s in GROUPS5]
            out.append({"name": config.CLASS_UA[p], "cells": cells})
    return out


def _sig_features(rows: list[dict] | None) -> list[dict]:
    sel = [r for r in rows or [] if r.get("seed") == "mean" and _fl(r.get("delta")) is not None]
    out = []
    for p in config.LOOKALIKES:
        top = sorted((r for r in sel if r.get("pair") == p), key=lambda r: -_fl(r["delta"]))[:3]
        if top:
            out.append({"name": config.CLASS_UA[p],
                        "feats": [dict(stat(r["delta"], r.get("ci_low"), r.get("ci_high")),
                                       label=cap(FEAT_UA.get(r["feature"], r["feature"])),
                                       group=GROUP_UA.get(r.get("group"), r.get("group") or "")) for r in top]})
    return out


def _sig_stability(rows: list[dict] | None) -> list[dict]:
    acc: dict[tuple, list] = {}
    for r in rows or []:
        t = _fl(r.get("tau"))
        if t is not None:
            acc.setdefault((r.get("kind"), r.get("a"), r.get("b")), []).append(t)

    def name(x: str) -> str:
        return f"сід {x}" if str(x).isdigit() else SIG_UA.get(x, x)

    return [{"kind": SIG_UA.get(k, k), "kind_key": k, "a": name(a), "b": name(b), "tau": sum(v) / len(v),
             "tau_text": num(sum(v) / len(v), 2), "n": len(v)} for (k, a, b), v in sorted(acc.items())]


def _sig_insights(sig: dict, pairs: list[str], control: dict | None, shapley: list[dict],
                  stability: list[dict], cycles: str | None) -> list[dict]:
    """«Що це означає»: plain-language findings computed from the significance files."""
    out, ua = [], config.CLASS_UA
    n = len(pairs)
    tops = Counter(sig[p].get("top_stage") for p in pairs if sig[p].get("top_stage"))
    if not tops:
        return out
    top, k = tops.most_common(1)[0]
    vals = {p: _fl(_dig(sig[p], "stages", top, "delta")) for p in pairs if sig[p].get("top_stage") == top}
    vals = {p: v for p, v in vals.items() if v is not None}
    lo, hi = min(vals, key=vals.get), max(vals, key=vals.get)
    out.append({"lead": f"«{cap(config.STAGE_UA[top])}» — головний етап.",
                "text": f"Її приховування найбільше погіршує розрізнення в {k} з {n} "
                        f"{_plural(n, 'пари', 'пар', 'пар')}: "
                        f"AUC падає на {num(vals[lo], 3)} («{ua[lo]}») — {num(vals[hi], 3)} («{ua[hi]}»)."})
    rest = []
    for st in STAGE_ORDER:
        if st == top:
            continue
        v = [_fl(_dig(sig[p], "stages", st, "delta")) for p in pairs]
        v = [x for x in v if x is not None]
        if v:
            rest.append(f"{config.STAGE_UA[st]} — не більше {num(max(v), 3)}")
    if rest:
        out.append({"lead": "Інші етапи важать набагато менше.",
                    "text": "Найбільше падіння AUC: " + "; ".join(rest) + "."})
    keyed: dict[str, list] = {}
    for p in pairs:
        if sig[p].get("key_stage"):
            keyed.setdefault(sig[p]["key_stage"], []).append(p)
    unkeyed = [p for p in pairs if not sig[p].get("key_stage")]
    for st, ps in keyed.items():
        ex = {r["name"]: c for r in (control or {}).get("excess", [])
              for s, c in zip(STAGE_ORDER, r["cells"]) if s == st}
        detail = "; ".join(f"«{ua[p]}» +{ex[ua[p]]['text']} {ex[ua[p]]['ci']}" for p in ps if ua[p] in ex
                           and not ex[ua[p]].get("na"))
        edge = [p for p in ps if ua[p] in ex and ex[ua[p]].get("lo") is not None and ex[ua[p]]["lo"] < 0.001]
        out.append({"lead": f"Перевага над випадковим фрагментом доведена для {len(ps)} з {n} пар.",
                    "text": f"Для {_join(['«' + ua[p] + '»' for p in ps])} етап «{config.STAGE_UA[st]}» знижує AUC "
                            "статистично значуще більше, ніж приховування випадкового фрагмента такої ж довжини поза "
                            "жестом (на кліпах, де фрагмент повністю поза жестом)" + (f": {detail}." if detail else ".")
                            + (f" Для {_join(['«' + ua[p] + '»' for p in edge])} нижня межа ДІ лише ледь вища за нуль "
                               "(менше 0,001), тож тут перевага на межі значущості." if edge else "")})
    if unkeyed:
        out.append({"lead": "Де перевага не доведена.",
                    "text": f"Для {_join(['«' + ua[p] + '»' for p in unkeyed])} етап «{config.STAGE_UA[top]}» теж дає "
                            "найбільше падіння AUC, але різниця з випадковим фрагментом такої ж довжини в межах "
                            "похибки (довірчий інтервал перетинає 0)."})
    def ci_low(d) -> float | None:
        ci = (d or {}).get("ci") or [None]
        return _fl(ci[0])

    ex_sig = [p for p in pairs if (ci_low(_dig(sig[p], "stages", "exhale")) or 0) > 0]
    if ex_sig:
        v = {p: _fl(_dig(sig[p], "stages", "exhale", "delta")) or 0.0 for p in ex_sig}
        best = max(v, key=v.get)
        out.append({"lead": f"Видих важить мало, але для {len(ex_sig)} з {n} пар — значущо.",
                    "text": f"Нижня межа ДІ вища за 0 для {_join(['«' + ua[p] + '»' for p in ex_sig])}; "
                            "найбільше падіння AUC — "
                            f"{num(v[best], 3)} («{ua[best]}»). Етап «видих» на EatSense не перевірявся (там немає "
                            "такої розмітки), тож цей висновок обережніший."})
    rh = {p: sig[p]["rhythm"] for p in pairs if isinstance(sig[p].get("rhythm"), dict)}
    rh_sig = [p for p, r in rh.items() if (ci_low(r) or 0) > 0]
    if rh:
        text = (f"Модель етапів значуще спирається на повтори лише для {_join(['«' + ua[p] + '»' for p in rh_sig])} "
                f"(ΔAUC до {num(max(_fl(rh[p].get('delta')) or 0.0 for p in rh_sig), 3)}); для інших пар — ні."
                if rh_sig else "Для жодної пари внесок повторів не значущий.")
        if cycles:
            text += f" У короткому кліпі Kinetics з курінням медіанно {cycles}, тож ритм затяжок тут видно обмежено."
        out.append({"lead": "Повтори жесту (ритм) важать мало.", "text": text})
    objs = [p for p in pairs if str(sig[p].get("key_feature") or "").startswith("obj_")]
    if objs:
        out.append({"lead": "Предмет біля рота — найвагоміша окрема ознака для "
                            f"{len(objs)} з {n} {_plural(n, 'пари', 'пар', 'пар')}.",
                    "text": "; ".join(f"«{ua[p]}»: {FEAT_UA.get(sig[p]['key_feature'], sig[p]['key_feature'])}"
                                      for p in objs) + ". Предмет детектор шукає саме під час затримки."})
    if shapley:
        k_hold = sum(1 for r in shapley if r["top_stage"] == top)
        out.append({"lead": "Значення Шеплі це підтверджують.",
                    "text": f"Етап «{config.STAGE_UA[top]}» має найбільший внесок у {k_hold} з {len(shapley)} "
                            "поєднань «модель × пара»."})
    by_kind: dict[str, list] = {}
    for r in stability:
        by_kind.setdefault(r["kind_key"], []).append(r["tau"])
    parts = [f"{SIG_UA[k].lower()} — {num(min(v), 2)}–{num(max(v), 2)}" for k, v in by_kind.items()
             if k in ("seed", "strategy")]
    if parts:
        out.append({"lead": "Порядок етапів стійкий.",
                    "text": "Середнє τ Кендалла (1 = однаковий порядок етапів): " + "; ".join(parts) + "."})
    return out


def _models_seeds(names: list[str]) -> str:
    """["frames/seed0", "frames/seed1", "stage/seed0"] -> «Кадри (ResNet-50 + трансформер): сіди 0, 1; …»."""
    seeds: dict[str, list] = {}
    for n in names:
        model, _, seed = str(n).partition("/")
        seeds.setdefault(model, []).append(seed.replace("seed", ""))
    return "; ".join("{} ({}): {} {}".format(*_model_title(m), "сід" if len(v) == 1 else "сіди", ", ".join(v))
                     for m, v in seeds.items())


def _significance(res: _Results) -> dict | None:
    sig = res.json("significance/summary.json")
    if not isinstance(sig, dict):
        return None
    pairs = [p for p in config.LOOKALIKES if isinstance(sig.get(p), dict)]
    if not pairs:
        return None
    info = sig.get("_info") or {}
    delta = res.csv("significance/delta_auc.csv") or []
    control = _sig_control(delta, pairs)
    shapley = _sig_shapley(res.csv("significance/shapley.csv"))
    stability = _sig_stability(res.csv("significance/stability.csv"))
    stats = {(r.get("class"), r.get("metric")): r for r in res.csv("stages/stage_stats.csv") or []}
    cyc = stats.get(("smoking", "n_cycles")) or {}
    med = _fl(cyc.get("median"))
    cycles = (f"{num(med, 0)} {_plural(int(med or 0), 'цикл', 'цикли', 'циклів')} "
              f"[Q1–Q3: {num(_fl(cyc.get('q25')), 0)}–{num(_fl(cyc.get('q75')), 0)}]"
              if med is not None else None)
    groups = res.csv("significance/stage_model_importance.csv")
    return {
        "info": {"n_clips": count(info.get("n_clips")), "n_videos": count(info.get("n_videos")),
                 "no_hold": count(_dig(info, "skipped", "no_hold")), "n_boot": count(info.get("n_boot")),
                 "models": _models_seeds(info.get("models") or []), "shap_repeats": info.get("shap_repeats")},
        "figure": res.fig("figures/significance_delta_auc.png",
                          "Падіння AUC «куріння проти …» при прихованому етапі (середнє послідовнісних моделей)"),
        "main": _sig_main(sig, pairs), "has_rhythm": any(isinstance(sig[p].get("rhythm"), dict) for p in pairs),
        "insights": _sig_insights(sig, pairs, control, shapley, stability, cycles),
        "control": control, "by_model": _sig_by_model(delta), "shapley": shapley,
        "groups": _sig_groups(groups, "permute"), "groups_absent": _sig_groups(groups, "absent"),
        "features": _sig_features(res.csv("significance/feature_importance.csv")), "stability": stability,
    }


def _eatsense(res: _Results) -> dict | None:
    d = res.json("stages/stages_eatsense.json")
    if not isinstance(d, dict):
        return None
    sets = []
    off, lovo = _dig(d, "official", "test"), _dig(d, "pipeline", "lovo_pooled")
    if off:
        n = len(_dig(d, "official", "split", "test") or [])
        sets.append(("Офіційні пози EatSense (HigherHRNet), тест", f"{n} відео, яких не було в налаштуванні", off))
    if lovo:
        n = len(_dig(d, "pipeline", "videos") or [])
        sets.append(("Наш конвеєр (MediaPipe), LOVO", f"{n} відео, кожне оцінено моделлю, налаштованою на решті", lovo))
    if not sets:
        return None

    def prf(b, st):
        f = _dig(b, "frame", st) or {}
        return " / ".join(num(f.get(k), 2) for k in ("precision", "recall", "f1"))

    def pair_of(b, *paths, digits=2):
        return " / ".join(num(_fl(_dig(b, *p)), digits) for p in paths)

    metrics = [("Кадрів із розміткою", lambda b: count(_dig(b, "frame", "frames"))),
               ("Точність за кадрами (етапи разом із «поза жестом»)",
                lambda b: num(_dig(b, "frame", "accuracy"), 3))]
    metrics += [(f"{cap(config.STAGE_UA[st])}: точність / повнота / F1", lambda b, st=st: prf(b, st))
                for st in ("raise", "hold", "lower")]
    metrics += [
        ("Середній F1 трьох етапів", lambda b: num(_dig(b, "frame", "mean_f1"), 3)),
        ("Затримки як події: повнота / точність",
         lambda b: pair_of(b, ("events", "hold_event_recall"), ("events", "hold_event_precision"))),
        ("Медіана похибки початку / кінця затримки, с",
         lambda b: pair_of(b, ("events", "hold_start", "median_abs_s"), ("events", "hold_end", "median_abs_s"))),
        ("Повнота кадрів затримки: їжа / пиття",
         lambda b: pair_of(b, ("hold_recall_by_action", "eat it", "recall"),
                           ("hold_recall_by_action", "drink", "recall"))),
    ]
    rows = [{"label": label, "values": [fn(b) for _, _, b in sets], "key": "F1 трьох" in label}
            for label, fn in metrics]
    durations = [{"name": cap(config.STAGE_UA[st]),
                  "values": [" / ".join(num(_dig(b, "durations", st, k), 2) for k in ("gt_median", "pred_median"))
                             for _, _, b in sets]} for st in ("raise", "hold", "lower")]
    videos = [{"video": v.get("video"), "frames": count(_dig(v, "frame", "frames")),
               "near_thr": num(_dig(v, "params", "near_thr"), 1), "acc": num(_dig(v, "frame", "accuracy"), 3),
               "mean_f1": num(_dig(v, "frame", "mean_f1"), 3),
               "events": pair_of(v, ("events", "hold_event_recall"), ("events", "hold_event_precision"))}
              for v in _dig(d, "pipeline", "lovo") or [] if isinstance(v, dict)]
    return {"cols": [{"title": t, "sub": s} for t, s, _ in sets], "rows": rows, "durations": durations,
            "videos": videos, "created": d.get("created"), "params": res.link("stages/stage_params.json")}


def _durations(res: _Results) -> dict | None:
    rows = res.csv("stages/stage_stats.csv")
    if not rows:
        return None
    by = {(r.get("class"), r.get("metric")): r for r in rows}

    def med(c, metric, digits=2):
        r = by.get((c, metric))
        if not r or _fl(r.get("median")) is None:
            return {"text": "—", "iqr": "", "n": ""}
        iqr = (f"{num(_fl(r.get('q25')), digits)}–{num(_fl(r.get('q75')), digits)}"
               if _fl(r.get("q25")) is not None else "")
        return {"text": num(_fl(r["median"]), digits), "iqr": iqr, "n": count(r.get("n"))}

    table = []
    for c in config.CLASSES:
        if not any(k[0] == c for k in by):
            continue
        n_clips = by.get((c, "n_cycles"), {}).get("n_clips")
        table.append({"name": config.CLASS_UA[c], "smoking": c == "smoking", "n": count(n_clips),
                      "with_hold": pct(_fl(_dig(by.get((c, "frac_with_hold")), "median")), 1),
                      "valid": pct(_fl(_dig(by.get((c, "valid_frac_median")), "median"))),
                      "cycles": med(c, "n_cycles", 0),
                      "stages": [med(c, f"{st}_dur") for st in STAGE_ORDER]})
    compare = []
    for r in res.csv("stages/stage_stats_compare.csv") or []:
        p = _fl(r.get("p_holm"))
        compare.append({"name": config.CLASS_UA.get(r.get("other"), r.get("other")),
                        "feature": STAGE_STATS_UA.get(r.get("feature"), r.get("feature")),
                        "smoking": num(_fl(r.get("median_smoking")), 2), "other": num(_fl(r.get("median_other")), 2),
                        "delta": num(_fl(r.get("cliffs_delta")), 2), "p": pval(p), "sig": p is not None and p < 0.05})
    sens = {}
    for r in res.csv("stages/stage_stats_sensitivity.csv") or []:
        sens.setdefault(r.get("class"), []).append(
            f"{num(_fl(r.get('median_hold')), 2)} / {num(_fl(r.get('median_cycles')), 0)} / "
            f"{num(_fl(r.get('frac_with_hold')), 2)}")
    sens_heads = sorted({_fl(r.get("min_hold")) for r in res.csv("stages/stage_stats_sensitivity.csv") or []
                         if _fl(r.get("min_hold")) is not None})
    md = res.text("stages/stage_stats.md")
    lit = _md_section(md, "Порівняння з літературою") if md else ""
    exhale_max = _dig(res.json("stages/stage_params.json"), "params", "exhale_max")
    return {"table": table, "compare": compare,
            "sens": [{"name": config.CLASS_UA.get(c, c), "values": v} for c, v in sens.items()],
            "sens_heads": [num(h, 1) for h in sens_heads],
            "literature": Markup(mdlite.render(site_terms(lit))) if lit else None,
            "exhale_max": num(_fl(exhale_max), 1) if _fl(exhale_max) is not None else None}


def _hmdb(res: _Results) -> dict | None:
    summ = res.json("summary.json")
    rows = []
    for name, ev, src in _evaluated(summ or {}):
        h = ev.get("hmdb") if isinstance(ev, dict) else None
        if not h:
            continue
        title, net = _model_title(name)
        three = h.get("three_way") or {}
        by_cls = h.get("other_false_alarm_by_class") or {}
        rows.append({"name": title, "net": net, "src": src, "fusion": name in FUSIONS, "key": name == "fusion_lr",
                     "n": count(three.get("n")), "acc": _vstat(three.get("accuracy")),
                     "f1": _vstat(three.get("macro_f1")),
                     "thr": num(h.get("smoking_threshold"), 2), "fa": _vstat(h.get("other_false_alarm")),
                     "recall": _vstat(h.get("smoke_recall")),
                     "by_class": [pct(_fl(by_cls.get(c)), 1) if c in by_cls else "—" for c in HMDB_OTHER_UA]})
    rel = res.json("fusion/reliability.json")
    levels = []
    if isinstance(rel, dict):
        for lv in LEVELS:
            v, t = _dig(rel, "val", lv) or {}, _dig(rel, "test", lv) or {}
            if v or t:
                levels.append({"name": lv, "tone": {"висока": "good", "середня": "neutral"}.get(lv, "warn"),
                               "val_n": count(v.get("n")), "val_share": pct(_fl(v.get("share")), 1),
                               "val_acc": pct(_fl(v.get("accuracy")), 1),
                               "test_n": count(t.get("n")), "test_share": pct(_fl(t.get("share")), 1),
                               "test_acc": pct(_fl(t.get("accuracy")), 1)})
    th = (rel or {}).get("thresholds") or {}
    t_low, t_high = _fl(th.get("t_low")), _fl(th.get("t_high"))
    rule = None
    if t_low is not None and _fl(th.get("a_high")) is not None:
        rule = {"t_low": num(t_low, 2), "t_high": num(max(t_low, t_high or 0), 2), "a_high": num(th.get("a_high"), 2),
                "q_min": num(th.get("q_min"), 2) if _fl(th.get("q_min")) else None,
                "target": pct(_fl(th.get("target_high"))), "met": th.get("target_met")}
    if not rows and not levels:
        return None
    fpr = [_fl(h.get("val_fpr")) for _, ev, _ in _evaluated(summ or {}) for h in [ev.get("hmdb") or {}]]
    fpr = [f for f in fpr if f is not None]
    return {"rows": rows, "other_heads": list(HMDB_OTHER_UA.values()), "levels": levels, "rule": rule,
            "val_fpr": pct(max(fpr)) if fpr else None}


def _detector(res: _Results) -> dict | None:
    m = res.json("detector/metrics.json")
    if not isinstance(m, dict):
        return None
    test, u = m.get("cigdet_test") or {}, _dig(m, "cigdet_test", "ultralytics") or {}
    at = test.get("at_conf_0.25") or {}
    rows = []
    if test:
        rows += [("mAP50 (тест CigDet)", num(u.get("mAP50"), 3), True),
                 ("mAP50-95", num(u.get("mAP50_95"), 3), False),
                 ("Точність / повнота (поріг максимального F1)",
                  f"{num(u.get('precision'), 3)} / {num(u.get('recall'), 3)}", False)]
        if at:
            rows.append((f"Точність / повнота / F1 при порозі {num(at.get('conf'), 2)} (IoU ≥ {num(at.get('iou'), 1)})",
                         f"{num(at.get('precision'), 3)} / {num(at.get('recall'), 3)} / {num(at.get('f1'), 3)}", False))
            rows.append(("Знайдено / хибних / пропущено сигарет", f"{count(at.get('tp'))} / {count(at.get('fp'))} / "
                                                                   f"{count(at.get('fn'))}", False))
    fp = m.get("smoker_notsmoking_testing_fp") or {}
    if fp:
        ci = fp.get("ci95") or [None, None]
        rows.append((f"Хибні спрацювання на фото «не курять» (поріг {num(fp.get('conf'), 2)})",
                     f"{pct(_fl(fp.get('rate')), 1)} ({count(fp.get('with_detection'))} з {count(fp.get('images'))}; "
                     f"95 % ДІ {pct(_fl(ci[0]), 1)}–{pct(_fl(ci[1]), 1)})", True))
        hi = fp.get("at_conf_0.5") or {}
        if hi:
            rows.append((f"Те саме при порозі {num(hi.get('conf'), 2)}",
                         f"{pct(_fl(hi.get('rate')), 1)} ({count(hi.get('with_detection'))} з "
                         f"{count(hi.get('images'))})",
                         False))
    tr, ds = m.get("training") or {}, m.get("dataset") or {}
    train = []
    if tr:
        train.append(("Епох", f"{count(tr.get('epochs_run'))} (найкраща — {count(tr.get('best_epoch'))})"))
        train.append(("Розмір зображення / батч", f"{count(tr.get('imgsz'))} px / {count(tr.get('batch'))}"))
        train.append(("Час навчання", f"{num(tr.get('minutes'), 0)} хв"))
    for split, label in (("train", "Навчання"), ("val", "Валідація"), ("test", "Тест")):
        s = ds.get(split)
        if s:
            train.append((f"{label}: з сигаретою / фонових",
                          f"{count(s.get('labelled'))} / {count(s.get('background'))}"))
    info = m.get("smoker_smoking_testing_detection_info_only") or {}
    return {"rows": [{"label": a, "value": b, "key": c} for a, b, c in rows],
            "train": [{"label": a, "value": b} for a, b in train],
            "n_test": count(test.get("images")), "dirty": bool(info.get("identical_to_cigdet_test")),
            "figure": res.fig("detector/detector_curves.png",
                              "Детектор сигарет: криві навчання і крива точність — повнота")}


def _summary(res: _Results) -> list[dict]:
    """Key-number tiles of «Коротко» (each only if its source file is there)."""
    tiles = []
    summ = res.json("summary.json") or {}
    sig_raw = res.json("significance/summary.json")
    sig_raw = sig_raw if isinstance(sig_raw, dict) else None
    t = _dig(summ, "fusion", "fusion_lr", "test") or {}
    a = t.get("accuracy")
    if isinstance(a, dict) and _fl(a.get("value")) is not None:
        n_models = len(_dig(res.json("fusion/metrics.json"), "models") or (summ.get("models") or {}))
        n_cls = len(t.get("per_class") or {}) or len(config.CLASSES)
        tiles.append({"label": f"Точність на {n_cls} діях", "value": pct(a["value"], 1), "key": True,
                      "note": f"95 % ДІ {_ci_pct(a)}; поєднання {n_models} "
                              f"{_plural(n_models, 'моделі', 'моделей', 'моделей')}, {count(t.get('n'))} тестових "
                              "відео Kinetics"})
    auc = {p: _fl(_dig(t, "pairwise_auc", p, "auc")) for p in config.LOOKALIKES}
    auc = {p: v for p, v in auc.items() if v is not None}
    if auc:
        lo, hi = min(auc, key=auc.get), max(auc, key=auc.get)
        tiles.append({"label": "AUC «куріння — схожа дія»", "value": f"{num(auc[lo], 3)}–{num(auc[hi], 3)}",
                      "note": f"{len(auc)} {_plural(len(auc), 'пара', 'пари', 'пар')}; найважче — "
                              f"«{config.CLASS_UA[lo]}», найлегше — «{config.CLASS_UA[hi]}»"})
    high = _dig(res.json("fusion/reliability.json"), "test", "висока") or {}
    if _fl(high.get("share")) is not None:
        tiles.append({"label": "«Висока» надійність", "value": f"{pct(high['share'])} відео",
                      "note": f"висновок правильний у {pct(_fl(high.get('accuracy')), 1)} з них (тест)"})
    if sig_raw:
        pairs_ = [p for p in config.LOOKALIKES if isinstance(sig_raw.get(p), dict)]
        tops = Counter(sig_raw[p].get("top_stage") for p in pairs_ if sig_raw[p].get("top_stage"))
        if tops:
            top, k = tops.most_common(1)[0]
            d = [_fl(_dig(sig_raw[p], "stages", top, "delta")) for p in pairs_ if sig_raw[p].get("top_stage") == top]
            d = [x for x in d if x is not None]
            n_key = sum(1 for p in pairs_ if sig_raw[p].get("key_stage") == top)
            tiles.append({"label": "Ключовий етап жесту", "value": config.STAGE_UA[top], "text": True, "key": True,
                          "note": f"найбільше падіння AUC у {k} з {len(pairs_)} пар ({num(min(d), 3)}–"
                                  f"{num(max(d), 3)}); перевага над випадковим фрагментом доведена для {n_key} "
                                  f"{_plural(n_key, 'пари', 'пар', 'пар')}"})
    lovo = _dig(res.json("stages/stages_eatsense.json"), "pipeline", "lovo_pooled") or {}
    ev = lovo.get("events") or {}
    if _fl(ev.get("hold_event_recall")) is not None:
        tiles.append({"label": "Виявлення затримок (EatSense)",
                      "value": f"{num(ev['hold_event_recall'], 2)} / {num(ev.get('hold_event_precision'), 2)}",
                      "note": f"повнота / точність; середній F1 трьох етапів {num(_dig(lovo, 'frame', 'mean_f1'), 3)} "
                              "(наш конвеєр, LOVO)"})
    m = res.json("detector/metrics.json") or {}
    u = _dig(m, "cigdet_test", "ultralytics") or {}
    if _fl(u.get("mAP50")) is not None:
        fp = _fl(_dig(m, "smoker_notsmoking_testing_fp", "rate"))
        tiles.append({"label": "Детектор сигарет (mAP50)", "value": num(u["mAP50"], 3),
                      "note": f"тест CigDet, {count(_dig(m, 'cigdet_test', 'images'))} зображень"
                              + (f"; хибні спрацювання на «не курять» {pct(fp, 1)}" if fp is not None else "")})
    return tiles


def _reports(res: _Results) -> dict:
    reports = []
    for pattern, title in REPORTS:
        for path in sorted(res.root.glob(pattern)):
            try:
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            rel_dir = path.parent.relative_to(res.root)

            def link(href: str, rel_dir=rel_dir) -> str:
                if "://" in href or href.startswith(("/", "#", "mailto:")):
                    return href
                return res.url((rel_dir / href).as_posix())

            name = path.relative_to(res.root).as_posix()
            reports.append({"id": "r-" + name.replace("/", "-").replace(".", "-"), "title": title, "file": name,
                            "url": res.url(name),
                            "html": Markup(mdlite.render(site_terms(text), link, heading_shift=2))})
    files: dict[str, list] = {}
    for p in sorted(res.root.rglob("*")) if res.root.is_dir() else []:
        if p.is_file() and p.suffix.lower() in RAW_EXT:
            rel = p.relative_to(res.root)
            files.setdefault(rel.parts[0] if len(rel.parts) > 1 else "", []).append(
                {"url": res.url(rel.as_posix()), "name": rel.name, "kb": max(1, round(p.stat().st_size / 1024))})
    return {"reports": reports, "files": [{"dir": d or "outputs/results", "items": v}
                                          for d, v in sorted(files.items(), key=lambda kv: (kv[0] != "", kv[0]))]}


def _safe(fn, *args):
    """A section that cannot be built from broken files is skipped (with a note), not a 500 page."""
    try:
        return fn(*args)
    except (KeyError, TypeError, ValueError, IndexError, AttributeError, ZeroDivisionError):
        log.exception("experiments section %s", fn.__name__)
        return None


def collect_experiments(results_dir: Path, url: Callable[[str], str]) -> dict:
    """Curated sections of the «Експерименти» page, built at request time from the structured result files under
    outputs/results (JSON / CSV); a missing file leaves its section as None (the page shows a short note)."""
    res = _Results(results_dir, url)
    sec = {"summary": _safe(_summary, res) or None, "accuracy": _safe(_accuracy, res),
           "training": _safe(_training, res), "pairs": _safe(_pairs, res), "significance": _safe(_significance, res),
           "eatsense": _safe(_eatsense, res), "durations": _safe(_durations, res), "hmdb": _safe(_hmdb, res),
           "detector": _safe(_detector, res)}
    sec["reports"] = _safe(_reports, res) or {"reports": [], "files": []}
    has_any = any(sec[k] for k in sec if k != "reports") or bool(sec["reports"]["reports"])
    return {"sections": sec, "toc": [{"id": i, "label": label, "title": title} for i, label, title in SECTIONS],
            "titles": {i: title for i, _, title in SECTIONS}, "has_any": has_any,
            "stage_heads": [config.STAGE_UA[s] for s in STAGE_ORDER], "group_heads": [GROUP_UA[g] for g in GROUPS5]}


def novelty_facts(results_dir: Path) -> dict | None:
    """The numbers quoted in the «Наукова новизна» text, recomputed from the result files (for the tests)."""
    res = _Results(results_dir, str)
    summ, sig = res.json("summary.json"), res.json("significance/summary.json")
    rel = res.json("fusion/reliability.json")
    if not (summ and sig and rel):
        return None
    t = _dig(summ, "fusion", "fusion_lr", "test")
    pairs = [p for p in config.LOOKALIKES if isinstance(sig.get(p), dict)]
    aucs = [_dig(t, "pairwise_auc", p, "auc") for p in config.LOOKALIKES]
    hold = [_dig(sig[p], "stages", "hold", "delta") for p in pairs]
    return {"accuracy": _dig(t, "accuracy", "value"), "auc_min": min(aucs), "auc_max": max(aucs),
            "n_pairs": len(pairs), "hold_top": [p for p in pairs if sig[p].get("top_stage") == "hold"],
            "hold_min": min(hold), "hold_max": max(hold),
            "raise_lower_max": max(_dig(sig[p], "stages", s, "delta") for p in pairs for s in ("raise", "lower")),
            "hold_key": [p for p in pairs if sig[p].get("key_stage") == "hold"],
            "high_share": _dig(rel, "test", "висока", "share"),
            "high_accuracy": _dig(rel, "test", "висока", "accuracy"),
            "models": _dig(res.json("fusion/metrics.json"), "models")}


def dataset_counts(csv_path: Path) -> dict | None:
    """Clip counts per class and split from data/clips.csv (None if the file is missing)."""
    try:
        with open(csv_path, newline="") as f:
            rows = [(r["label"], r["split"], r["dataset"]) for r in csv.DictReader(f)]
    except (OSError, KeyError):
        return None
    cnt = Counter((label, split) for label, split, _ in rows)
    splits = ["train", "val", "test", "hmdb_test"]
    table = [{"name": config.CLASS_UA.get(c, c), "counts": [cnt.get((c, s), 0) for s in splits]}
             for c in config.CLASSES]
    other = cnt.get(("other", "hmdb_test"), 0)
    totals = [sum(cnt.get((c, s), 0) for c in config.CLASSES + ["other"]) for s in splits]
    return {"rows": table, "other_hmdb": other, "totals": totals}
