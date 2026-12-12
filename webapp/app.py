"""Offline Flask site: upload a video and see whether it shows smoking, with the gesture stages behind the verdict.

Run: ``python -m webapp.app --port 5002 [--mock]``. ``--mock`` answers every upload with the fixture
``webapp/mock_result.json`` (no models needed). ``create_app(analyzer=...)`` accepts any object with
``analyze(video_path, work_dir) -> dict``, which the tests use.
"""
from __future__ import annotations

from smokestage import config  # noqa: F401  (first: model cache paths)

import argparse
import hashlib
import json
import logging
import re
import secrets
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path

from flask import Flask, abort, jsonify, redirect, render_template, request, send_from_directory, url_for
from werkzeug.exceptions import RequestEntityTooLarge

from smokestage.infer import Analyzer, jsonable

from . import views

log = logging.getLogger(__name__)

WEBAPP = Path(__file__).resolve().parent
EXAMPLES_DIR = WEBAPP / "static" / "examples"
UPLOADS_DIR = config.OUTPUTS / "uploads"
ALLOWED_EXT = {"mp4", "avi", "mov", "webm", "mkv"}
PLAYABLE_EXT = {"mp4", "webm", "mov"}
MAX_UPLOAD_MB = 200
RESULT_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
SERVED_FILE = re.compile(r"^(kf_[a-z]+\.jpg|video\.(mp4|avi|mov|webm|mkv))$")
RESULT_FILE_EXT = {".png", ".jpg", ".jpeg", ".svg", ".csv", ".md", ".json", ".txt"}


class InputError(ValueError):
    """Invalid upload; the message is Ukrainian and shown on the page."""


def list_examples(examples_dir: Path) -> list[dict]:
    """Example clips in static/examples (optional examples.json: [{"file", "title", "note"}])."""
    meta = {}
    try:
        meta = {e["file"]: e for e in json.loads((examples_dir / "examples.json").read_text(encoding="utf-8"))}
    except (OSError, ValueError, KeyError, TypeError):
        pass
    out = []
    for path in sorted(examples_dir.glob("*")) if examples_dir.is_dir() else []:
        if path.suffix.lower().lstrip(".") in ALLOWED_EXT:
            m = meta.get(path.name, {})
            out.append({"file": path.name, "title": m.get("title") or path.stem.replace("_", " "),
                        "note": m.get("note", ""), "size_mb": round(path.stat().st_size / 1e6, 1)})
    return out


def asset_version(static_dir: Path) -> str:
    h = hashlib.sha1()
    for p in sorted(static_dir.glob("*.*")):
        h.update(f"{p.name}{p.stat().st_mtime_ns}".encode())
    return h.hexdigest()[:8]


def new_result_id() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3)


def create_app(analyzer=None, *, mock: bool = False, uploads_dir: Path | None = None,
               results_dir: Path | None = None, examples_dir: Path | None = None) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024 + 256 * 1024
    uploads = Path(uploads_dir or UPLOADS_DIR)
    results = Path(results_dir or config.RESULTS)
    examples = Path(examples_dir or EXAMPLES_DIR)
    analyzer = analyzer or (Analyzer.from_mock() if mock else Analyzer())
    is_mock = bool(getattr(analyzer, "mock", False))
    lock = threading.Lock()  # one analysis at a time: MediaPipe and the GPU are shared
    asset_v = asset_version(WEBAPP / "static")

    app.jinja_env.filters.update(num=views.num, pct=views.pct, seconds=views.seconds, cap=views.cap)

    @app.context_processor
    def inject():
        return {"mock": is_mock, "asset_v": asset_v, "max_mb": MAX_UPLOAD_MB,
                "allowed_ext": sorted(ALLOWED_EXT), "stage_ua": config.STAGE_UA, "stage_short": views.STAGE_SHORT}

    def index_page(error: str | None = None, status: int = 200):
        return render_template("index.html", active="analyze", error=error, examples=list_examples(examples),
                               classes=[config.CLASS_UA[c] for c in config.LOOKALIKES]), status

    def run_analysis(video: Path, work: Path, source: dict) -> str:
        t0 = time.perf_counter()
        with lock:
            result = analyzer.analyze(video, work)
        created = datetime.now().isoformat(timespec="seconds")
        result = jsonable(dict(result, id=work.name, source=source, created=created,
                               total_seconds=round(time.perf_counter() - t0, 2)))
        (work / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        return work.name

    def save_upload() -> tuple[Path, Path, dict]:
        example = request.form.get("example", "").strip()
        rid = new_result_id()
        work = uploads / rid
        if example:
            match = next((e for e in list_examples(examples) if e["file"] == example), None)
            if match is None:
                raise InputError("Такого прикладу немає. Оновіть сторінку й виберіть приклад зі списку.")
            work.mkdir(parents=True, exist_ok=True)
            dst = work / f"video{Path(example).suffix.lower()}"
            shutil.copyfile(examples / example, dst)
            return dst, work, {"kind": "example", "name": match["title"]}
        file = request.files.get("video")
        if file is None or not file.filename:
            raise InputError("Виберіть відеофайл або один із прикладів.")
        ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
        if ext not in ALLOWED_EXT:
            raise InputError("Непідтримуваний формат. Завантажте відео MP4, AVI, MOV, WebM або MKV.")
        work.mkdir(parents=True, exist_ok=True)
        dst = work / f"video.{ext}"
        file.save(dst)
        if dst.stat().st_size == 0:
            shutil.rmtree(work, ignore_errors=True)
            raise InputError("Файл порожній. Виберіть інше відео.")
        return dst, work, {"kind": "upload", "name": Path(file.filename).name}

    def load_result(rid: str) -> dict:
        if not RESULT_ID.match(rid):
            abort(404)
        try:
            return json.loads((uploads / rid / "result.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            abort(404)

    @app.get("/")
    def index():
        return index_page()

    @app.post("/analyze")
    def analyze():
        try:
            video, work, source = save_upload()
        except InputError as exc:
            return index_page(str(exc), 400)
        rid = run_analysis(video, work, source)
        return redirect(url_for("result", rid=rid), code=303)

    @app.get("/demo")
    def demo():
        if not is_mock:
            abort(404)
        work = uploads / "demo"
        if not (work / "result.json").exists():
            work.mkdir(parents=True, exist_ok=True)
            run_analysis(None, work, {"kind": "demo", "name": "демонстраційний приклад"})
        return redirect(url_for("result", rid="demo"), code=303)

    @app.get("/result/<rid>")
    def result(rid: str):
        r = load_result(rid)
        video = next((p.name for p in (uploads / rid).glob("video.*")), None)
        playable = video if video and video.rsplit(".", 1)[-1] in PLAYABLE_EXT else None
        return render_template("result.html", active="analyze", r=r, view=views.result_view(r), rid=rid,
                               video=playable)

    @app.get("/result/<rid>/<name>")
    def result_file(rid: str, name: str):
        if not RESULT_ID.match(rid) or not SERVED_FILE.match(name):
            abort(404)
        return send_from_directory(uploads / rid, name)

    @app.get("/api/result/<rid>")
    def api_result(rid: str):
        return jsonify(load_result(rid))

    @app.get("/experiments")
    def experiments():
        data = views.collect_experiments(results, lambda p: url_for("results_file", path=p))
        return render_template("experiments.html", active="experiments", data=data)

    @app.get("/results/<path:path>")
    def results_file(path: str):
        if Path(path).suffix.lower() not in RESULT_FILE_EXT:
            abort(404)
        return send_from_directory(results, path)

    @app.get("/method")
    def method():
        return render_template("method.html", active="method", counts=views.dataset_counts(config.METADATA_CSV),
                               classes=[(c, config.CLASS_UA[c]) for c in config.CLASSES])

    @app.errorhandler(404)
    def not_found(_):
        return render_template("error.html", code=404, title="Сторінку не знайдено",
                               text="Можливо, результат аналізу видалено або адреса неповна."), 404

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_):
        return index_page(f"Файл завеликий: максимум {MAX_UPLOAD_MB} МБ. Обріжте відео до кількох секунд "
                          "навколо жесту.", 413)

    return app


def main() -> None:
    ap = argparse.ArgumentParser(description="Web interface: smoking vs look-alike actions")
    ap.add_argument("--port", type=int, default=5002)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--mock", action="store_true", help="answer with webapp/mock_result.json (no models)")
    ap.add_argument("--seeds", default=None,
                    help="override for every model, e.g. 0,1,2 (default: per model the seeds the fitted fusion used)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    seeds = None if args.seeds is None else tuple(int(s) for s in args.seeds.split(",") if s.strip())
    analyzer = None if args.mock else Analyzer(seeds=seeds)
    app = create_app(analyzer, mock=args.mock)
    app.run(host=args.host, port=args.port, threaded=True, debug=False)


if __name__ == "__main__":
    main()
