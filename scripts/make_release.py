"""Build the release ZIP for the supervisor: code, trained models, offline model files, results and launchers.

    .venv/bin/python scripts/make_release.py --dry-run        # file list with sizes + all checks, nothing written
    .venv/bin/python scripts/make_release.py                  # -> ../magisterska-program-2-release.zip
    .venv/bin/python scripts/make_release.py --verify         # check the written ZIP (CRC, names, sizes); no unpacking
    .venv/bin/python scripts/make_release.py --check-wheels   # every pin of requirements-lock.txt has a wheel (PyPI)

What goes in (everything under the top folder ``magisterska-program-2/``, ASCII names only):

* the code: smokestage/, webapp/ (templates, static, the 7 Kinetics test clips of static/examples), scripts/, tests/,
  docs/DESIGN.md, docs/research/*.md, data/clips.csv (clip list read by the «Про метод» page), pytest.ini,
  requirements.txt and requirements-lock.txt (exact versions);
* launchers and the instruction from release/ at the top level (START_WINDOWS.bat, START_MACOS.command,
  start_linux.sh, 00_START_HERE.txt);
* the trained models: outputs/checkpoints/<model>/seed<k>.pt|.joblib (the fusion's inputs) and the fusion itself
  (outputs/results/fusion/fusion.joblib + reliability.json);
* the pretrained networks needed OFFLINE at inference: MediaPipe pose / hand / face landmarkers, COCO YOLO11n,
  the fine-tuned cigarette YOLO11n and ResNet-50 (ImageNet) in the torch hub cache;
* experiment results: outputs/results (reports, CSV / JSON tables, figures).

Left out on purpose: the datasets (data/raw, data/videos, data/cache, data/eatsense_x, data/cigdet_x, data/smoker_x,
data/detector_yolo: licences and size), outputs/uploads, outputs/logs, outputs/preview_examples (holds a UAV-Human
clip that must not be redistributed), training-only weights (R(2+1)D-18 Kinetics-400 initialisation: a trained
checkpoint is built without it; YOLO11n-pose: not used by the code), models_cache/hf, models_cache/detector/runs,
the significance logits caches (outputs/results/significance/logits_*.npz: bound to this computer's paths) and logs.

Absolute paths of this computer are rewritten to project-relative ones in the shipped text files, and the build fails
if any shipped file still contains one. ``--dry-run`` also checks against the code that every module the program
imports and every file it loads at run time is in the archive (and that the lock covers every third-party import).
"""
from __future__ import annotations

import argparse
import ast
import email.parser
import fnmatch
import json
import re
import shutil
import sys
import time
import urllib.parse
import urllib.request
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from smokestage import config  # noqa: E402  (sets the model cache paths)

TOP = "magisterska-program-2"
DEFAULT_OUT = ROOT.parent / "magisterska-program-2-release.zip"
RELEASE_DIR = ROOT / "release"
LOCK = ROOT / "requirements-lock.txt"
MANIFEST_ARC = "scripts/release_manifest.json"

CODE_DIRS = ("smokestage", "webapp", "scripts", "tests")
RUNTIME_PACKAGES = ("smokestage", "webapp")          # imported by the web app (the import check covers these)
TOP_FILES = ("pytest.ini", "requirements.txt", "requirements-lock.txt")
DOC_FILES = ("docs/DESIGN.md",)
DOC_GLOBS = ("docs/research/*.md",)
DATA_FILES = ("data/clips.csv",)
SKIP_DIRS = {"__pycache__", ".pytest_cache", ".ruff_cache", ".ipynb_checkpoints", ".venv", ".git"}
SKIP_NAMES = {".DS_Store", "Thumbs.db", "desktop.ini"}
SKIP_SUFFIXES = {".pyc", ".pyo", ".log", ".tmp"}

# Pretrained networks the program loads at inference (offline), relative to ROOT.
MODEL_FILES = (
    "models_cache/mediapipe/pose_landmarker_full.task",
    "models_cache/mediapipe/hand_landmarker.task",
    "models_cache/mediapipe/face_landmarker.task",
    "models_cache/ultralytics/yolo11n.pt",
    "models_cache/detector/cigarette_yolo11n.pt",
    "models_cache/torch/hub/checkpoints/resnet50-11ad3fa6.pth",
)
NOT_SHIPPED = {  # existing files / folders deliberately left out -> reason (printed by --dry-run)
    "models_cache/torch/hub/checkpoints/r2plus1d_18-91a641e6.pth":
        "Kinetics-400 initialisation, needed only for training (the trained checkpoint is built without it)",
    "models_cache/ultralytics/yolo11n-pose.pt": "not used by the code",
    "models_cache/hf": "Hugging Face cache of the HMDB51 download",
    "models_cache/detector/runs": "detector training runs (curves are in outputs/results/detector)",
    "models_cache/matplotlib": "font cache of this computer (rebuilt on first use)",
    "outputs/results/significance/logits_*.npz": "logits caches bound to this computer's checkpoint paths",
    "outputs/uploads": "videos analysed on this computer",
    "outputs/logs": "training logs",
    "outputs/preview_examples": "contains a UAV-Human clip that must not be redistributed",
    "data/raw": "datasets (licences, size)", "data/videos": "datasets", "data/cache": "per-clip caches of the datasets",
    "data/eatsense_x": "EatSense (academic use only)", "data/cigdet_x": "CigDet", "data/smoker_x": "Smoker Detection",
    "data/detector_yolo": "detector training set",
}

CHECKPOINT_RE = re.compile(r"^[a-z0-9_]+/seed\d+\.(pt|joblib)$")
RESULT_SUFFIXES = {".md", ".csv", ".json", ".png", ".joblib"}
RESULT_SKIP = ("significance/logits_*.npz",)
RUNTIME_RESULTS = ("outputs/results/fusion/fusion.joblib", "outputs/results/fusion/reliability.json",
                   "outputs/results/stages/stage_params.json")  # read by the analysis (sizes go to the manifest)

EXECUTABLE = {".sh", ".command"}
CRLF = {".bat", ".cmd"}
TEXT_SUFFIXES = {".py", ".md", ".txt", ".json", ".csv", ".ini", ".sh", ".command", ".bat", ".html", ".css", ".js",
                 ".cfg", ".toml", ".yaml", ".yml"}
PLACEHOLDER = re.compile(r"\{\{([A-Z_]+)\}\}")


@dataclass
class Entry:
    arc: str                   # path inside TOP/
    src: Path | None = None    # file on disk (copied as is)
    data: bytes | None = None  # or generated / rewritten content
    executable: bool = False
    group: str = ""
    note: str = ""             # shown by --dry-run

    def size(self) -> int:
        return len(self.data) if self.data is not None else self.src.stat().st_size

    def mtime(self) -> float:
        return self.src.stat().st_mtime if self.src is not None else time.time()

    def read(self) -> bytes:
        return self.data if self.data is not None else self.src.read_bytes()


# ---------------------------------------------------------------------------- collecting

def _skip(rel: Path) -> bool:
    return (rel.name in SKIP_NAMES or rel.suffix in SKIP_SUFFIXES or ".pyc." in rel.name
            or any(part in SKIP_DIRS for part in rel.parts))


def relativize(text: str) -> str:
    """Absolute paths of this project -> project-relative POSIX paths."""
    root = str(ROOT)
    text = text.replace(root + "/", "").replace(root + "\\", "")
    return text.replace(root, ".")


def file_entry(rel: str, group: str) -> Entry:
    path = ROOT / rel
    if not path.is_file():
        raise SystemExit(f"Required file missing: {rel}")
    if path.suffix in TEXT_SUFFIXES and path.suffix != ".py":
        text = path.read_text(encoding="utf-8")
        fixed = relativize(text)
        if fixed != text:
            return Entry(rel, data=fixed.encode("utf-8"), group=group, note="absolute paths made relative")
    return Entry(rel, src=path, executable=path.suffix in EXECUTABLE, group=group)


def tree(rel_dir: str, group: str) -> list[Entry]:
    out = []
    for path in sorted((ROOT / rel_dir).rglob("*")):
        rel = path.relative_to(ROOT)
        if path.is_file() and not _skip(rel):
            out.append(file_entry(rel.as_posix(), group))
    return out


def code_entries() -> list[Entry]:
    entries = []
    for d in CODE_DIRS:
        entries += [e for e in tree(d, "code") if e.arc != MANIFEST_ARC]
    for rel in TOP_FILES + DOC_FILES + DATA_FILES:
        entries.append(file_entry(rel, "code" if rel in TOP_FILES else "docs" if rel.startswith("docs/") else "data"))
    for pattern in DOC_GLOBS:
        entries += [file_entry(p.relative_to(ROOT).as_posix(), "docs") for p in sorted(ROOT.glob(pattern))]
    return entries


def release_entries(values: dict[str, str]) -> list[Entry]:
    """Launchers and the instruction (release/) at the top level, with the right line endings; {{NAME}} placeholders
    are filled from ``values`` (numbers measured at build time, never typed by hand)."""
    out = []
    for path in sorted(RELEASE_DIR.iterdir()):
        if not path.is_file() or _skip(path.relative_to(ROOT)):
            continue
        raw = path.read_bytes()
        if raw.startswith(b"\xef\xbb\xbf"):
            raw = raw[3:]
        text = raw.decode("utf-8").replace("\r\n", "\n")
        unknown = sorted(set(PLACEHOLDER.findall(text)) - set(values))
        if unknown:
            raise SystemExit(f"release/{path.name}: unknown placeholders {unknown}")
        text = PLACEHOLDER.sub(lambda m: values[m.group(1)], text)
        if path.suffix in CRLF:  # cmd.exe needs CRLF; a BOM would break the first line
            data = text.replace("\n", "\r\n").encode("utf-8")
        elif path.suffix == ".txt":  # Notepad: BOM to detect UTF-8, CRLF for old versions
            data = b"\xef\xbb\xbf" + text.replace("\n", "\r\n").encode("utf-8")
        else:  # shell scripts: LF only
            data = text.encode("utf-8")
        out.append(Entry(path.name, data=data, executable=path.suffix in EXECUTABLE, group="launchers",
                         note=f"from release/{path.name}"))
    return out


def model_entries() -> list[Entry]:
    return [file_entry(rel, "models") for rel in MODEL_FILES]


def checkpoint_entries() -> list[Entry]:
    out = []
    for path in sorted(config.CHECKPOINTS.rglob("*")):
        rel = path.relative_to(config.CHECKPOINTS).as_posix()
        if path.is_file() and CHECKPOINT_RE.match(rel):
            out.append(file_entry(path.relative_to(ROOT).as_posix(), "checkpoints"))
    return out


def result_entries() -> list[Entry]:
    out = []
    for path in sorted(config.RESULTS.rglob("*")):
        rel = path.relative_to(config.RESULTS)
        if (not path.is_file() or _skip(path.relative_to(ROOT)) or path.suffix not in RESULT_SUFFIXES
                or any(fnmatch.fnmatch(rel.as_posix(), p) for p in RESULT_SKIP)):
            continue
        out.append(file_entry(path.relative_to(ROOT).as_posix(), "results"))
    return out


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1000 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1000
    return f"{n:.1f} GB"


def ua_size(n: int) -> str:
    """Size for the Ukrainian instruction, e.g. «0,6 ГБ» / «450 МБ»."""
    return f"{n / 1e9:.1f} ГБ".replace(".", ",") if n >= 1e9 else f"{n / 1e6:.0f} МБ"


def collect() -> list[Entry]:
    entries = code_entries() + model_entries() + checkpoint_entries() + result_entries()
    # scripts/launcher.py checks these sizes before the start (catches an incomplete unzip, e.g. too long paths)
    sized = sorted((e for e in entries if e.group in ("models", "checkpoints") or e.arc in RUNTIME_RESULTS),
                   key=lambda e: e.arc)
    manifest = {"note": "Sizes of the model files of the release, checked by scripts/launcher.py.",
                "models": {e.arc: e.size() for e in sized if e.group == "models"},
                "checkpoints": {e.arc: e.size() for e in sized if e.group != "models"}}
    entries.append(Entry(MANIFEST_ARC, data=json.dumps(manifest, indent=1, ensure_ascii=True).encode(), group="code",
                         note="generated"))
    payload = sum(e.size() for e in entries)
    examples = json.loads((ROOT / "webapp/static/examples/examples.json").read_text(encoding="utf-8"))
    values = {"UNPACKED_SIZE": ua_size(payload), "N_EXAMPLES": str(len(examples))}
    entries += release_entries(values)
    seen = {}
    for e in entries:
        if e.arc in seen:
            raise SystemExit(f"Duplicate path in the release: {e.arc}")
        seen[e.arc] = e
    first = {"00_START_HERE.txt": 0}
    return sorted(entries, key=lambda e: (first.get(e.arc, 1), e.arc))


# ---------------------------------------------------------------------------- checks: names and paths

def check_paths(entries: list[Entry]) -> tuple[list[str], list[str]]:
    """Problems (bad names, absolute paths in text files) and notes (absolute paths inside binary model files,
    e.g. the training arguments Ultralytics stores in a checkpoint: metadata, not used at inference)."""
    problems, notes = [], []
    users = "Users"  # spelled out so that this file does not flag itself
    needles = {str(ROOT).encode(), str(Path.home()).encode(), f"/{users}/".encode(), f"C:\\{users}\\".encode()}
    for e in entries:
        if not e.arc.isascii() or "\\" in e.arc or e.arc.startswith("/") or ".." in e.arc.split("/"):
            problems.append(f"bad name (non-ASCII, backslash or not relative): {e.arc}")
        if e.size() > 4 * 1024 ** 3 - 1:
            problems.append(f"file over 4 GB: {e.arc}")
        if e.size() < 300_000_000:
            hits = [n.decode() for n in needles if n in e.read()]
            if hits and Path(e.arc).suffix in TEXT_SUFFIXES:
                problems.append(f"absolute path of this computer ({hits[0]}) in {e.arc}")
            elif hits:
                notes.append(f"{e.arc}: binary file mentions a path of this computer ({hits[0]}…), "
                             "left as is (metadata, not read at run time)")
    return list(dict.fromkeys(problems)), notes


# ---------------------------------------------------------------------------- checks: run-time files and imports

def _module_file(module: str, arcs: set[str]) -> str | None:
    base = module.replace(".", "/")
    for cand in (f"{base}.py", f"{base}/__init__.py"):
        if cand in arcs:
            return cand
    return None


def _module_on_disk(module: str) -> bool:
    base = ROOT / module.replace(".", "/")
    return base.with_suffix(".py").is_file() or (base / "__init__.py").is_file()


def _package_of(arc: str) -> str:
    parts = arc[:-3].split("/")
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts[:-1])


def _lock_names() -> set[str]:
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name
    return {canonicalize_name(Requirement(line).name) for line in _lock_lines()}


def _lock_lines() -> list[str]:
    return [ln.strip() for ln in LOCK.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")]


def check_imports(entries: list[Entry]) -> tuple[list[str], list[str]]:
    """Every local module imported by smokestage/ and webapp/ (also infer._import("x") dynamic imports) is shipped,
    and every third-party import belongs to a distribution pinned in requirements-lock.txt."""
    import importlib.metadata as md

    from packaging.utils import canonicalize_name

    arcs = {e.arc for e in entries}
    dists = md.packages_distributions()
    lock = _lock_names()
    local = set(RUNTIME_PACKAGES)
    problems = []
    dev_only: dict[str, set[str]] = {}
    third: dict[str, set[str]] = {}
    py_files = sorted(a for a in arcs if a.endswith(".py") and a.split("/")[0] in CODE_DIRS)
    for arc in py_files:
        runtime = arc.split("/")[0] in RUNTIME_PACKAGES
        tree_ = ast.parse((ROOT / arc).read_text(encoding="utf-8"), filename=arc)
        pkg = _package_of(arc)
        wanted: list[str] = []
        for node in ast.walk(tree_):
            if isinstance(node, ast.Import):
                wanted += [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    base = pkg.split(".")
                    base = base[:len(base) - node.level + 1]
                    mod = ".".join(base + ([node.module] if node.module else []))
                else:
                    mod = node.module or ""
                wanted.append(mod)
                if mod.split(".")[0] in local:  # "from . import x": x is a submodule when it is one on disk
                    wanted += [f"{mod}.{a.name}" for a in node.names if _module_on_disk(f"{mod}.{a.name}")]
            elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "_import"
                  and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)):
                wanted.append(f"smokestage.{node.args[0].value}")
        for mod in wanted:
            top = mod.split(".")[0]
            if not top or top == "__future__":
                continue
            if top in local:
                if not _module_file(mod, arcs):
                    problems.append(f"{arc}: imports {mod}, which is not in the archive")
            elif top in sys.stdlib_module_names:
                continue
            elif runtime:
                third.setdefault(top, set()).add(arc)
            elif f"{arc.rsplit('/', 1)[0]}/{top}.py" not in arcs:  # not a sibling script
                names = {canonicalize_name(d) for d in dists.get(top, [])}
                if not names & lock:
                    dev_only.setdefault(top, set()).add(arc)
    for top, users in sorted(third.items()):
        names = {canonicalize_name(d) for d in dists.get(top, [])}
        if not names:
            problems.append(f"third-party import {top} ({', '.join(sorted(users))}) is not installed in .venv")
        elif not names & lock:
            problems.append(f"third-party import {top} ({', '.join(sorted(names))}) is not in requirements-lock.txt")
    notes = [f"{top} (imported by {', '.join(sorted(users))}) is not in the lock: development / data preparation only"
             for top, users in sorted(dev_only.items())]
    return list(dict.fromkeys(problems)), notes


def runtime_files() -> dict[str, str]:
    """Files the program reads at run time, taken from the code itself -> what reads them."""
    import joblib

    from smokestage import detect, fusion, infer, pose, stages
    from smokestage import frame_features as ff
    from smokestage import models

    from webapp import app as webapp_app
    from webapp import views

    req: dict[str, str] = {}

    def add(path: Path, why: str) -> None:
        req[Path(path).resolve().relative_to(ROOT).as_posix()] = why

    add(detect.CIG_WEIGHTS, "smokestage/detect.py CIG_WEIGHTS")
    add(detect.COCO_WEIGHTS, "smokestage/detect.py COCO_WEIGHTS")
    add(ff.WEIGHTS_FILE, "smokestage/frame_features.py WEIGHTS_FILE (ResNet-50)")
    for name in re.findall(r'"([\w.-]+\.task)"', Path(pose.__file__).read_text(encoding="utf-8")):
        add(pose.MP_DIR / name, "smokestage/pose.py MediaPipe task")
    add(stages.PARAMS_JSON, "smokestage/stages.py PARAMS_JSON (tuned stage parameters)")
    add(infer.MOCK_PATH, "smokestage/infer.py MOCK_PATH")
    fusion_src = Path(fusion.__file__).read_text(encoding="utf-8")
    load_src = fusion_src[fusion_src.index("def load("):]
    for name in sorted(set(re.findall(r'"([\w.-]+\.(?:joblib|json))"', load_src[:600]))):
        add(fusion.FUSION_DIR / name, "smokestage/fusion.py Fusion.load")
    fitted = joblib.load(fusion.FUSION_DIR / "fusion.joblib")
    for name in fitted["models"]:
        for seed in fitted.get("seeds", {}).get(name) or models.available_seeds(name):
            add(models.checkpoint_file(name, int(seed)), f"checkpoint of the fusion input {name} seed {seed}")
    add(config.METADATA_CSV, "webapp «Про метод» (views.dataset_counts)")

    web = Path(webapp_app.__file__).parent
    templates = web / "templates"
    todo = set(re.findall(r'render_template\(\s*"([^"]+)"', Path(webapp_app.__file__).read_text(encoding="utf-8")))
    seen: set[str] = set()
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        add(templates / name, "webapp template")
        if (templates / name).exists():
            text = (templates / name).read_text(encoding="utf-8")
            todo |= set(re.findall(r'{%-?\s*(?:extends|include|import|from)\s+["\']([^"\']+)["\']', text))
            for static in re.findall(r"url_for\(\s*['\"]static['\"]\s*,\s*filename\s*=\s*['\"]([^'\"]+)['\"]", text):
                add(web / "static" / static, f"static file of {name}")
    examples = web / "static" / "examples"
    add(examples / "examples.json", "webapp examples list")
    for item in json.loads((examples / "examples.json").read_text(encoding="utf-8")):
        add(examples / item["file"], "webapp example clip")
    for pattern, title in views.REPORTS:
        matches = sorted(config.RESULTS.glob(pattern))
        if not matches:
            req[f"outputs/results/{pattern}"] = f"report «{title}» (views.REPORTS) — no file matches"
        for p in matches:
            add(p, f"report «{title}» (views.REPORTS)")
    for p in sorted(config.RESULTS.rglob("*.png")):
        add(p, "figure of the «Експерименти» page (views.collect_experiments)")
    return req


# String literals in webapp/ that look like result / data file names; anything not shipped is reported.
FILE_LITERAL = re.compile(r"^[\w./*<>{}-]*[\w*}]\.(md|csv|json|png|jpg|joblib|pt|pth|task|npz|mp4)$")
WRITTEN_AT_RUN_TIME = {"result.json", "features.json", "pose.npz", "pose_window.npz", "frames.npz", "r3d.npz",
                       "clip.mp4", "neutral.npz"}


def webapp_literals(arcs: set[str]) -> list[str]:
    """Literals naming files in webapp/*.py and templates that are not shipped (e.g. a new results file)."""
    found: dict[str, str] = {}
    for arc in sorted(a for a in arcs if a.startswith("webapp/") and a.endswith((".py", ".html", ".js"))):
        text = (ROOT / arc).read_text(encoding="utf-8")
        if arc.endswith(".py"):
            nodes = list(ast.walk(ast.parse(text)))
            parts = {id(v) for n in nodes if isinstance(n, ast.JoinedStr) for v in n.values}
            lits = [n.value for n in nodes if isinstance(n, ast.Constant) and isinstance(n.value, str)
                    and id(n) not in parts]
            # f"figures/curves_{model}_seed{k}.png" -> glob "figures/curves_*_seed*.png"
            lits += ["".join(v.value if isinstance(v, ast.Constant) else "*" for v in n.values)
                     for n in nodes if isinstance(n, ast.JoinedStr)]
        else:
            lits = re.findall(r"['\"]([^'\"\s]+)['\"]", text)
        for lit in lits:
            if FILE_LITERAL.match(lit) and "{" not in lit and "<" not in lit:
                found.setdefault(lit, arc)
    missing = []
    for lit, arc in sorted(found.items()):
        name = lit.split("/")[-1]
        if name in WRITTEN_AT_RUN_TIME:
            continue
        if "*" in lit:
            ok = any(fnmatch.fnmatch(a, "*/" + lit) or fnmatch.fnmatch(a, lit) for a in arcs)
        else:
            ok = any(a == lit or a.endswith("/" + lit) for a in arcs)
        if not ok:
            missing.append(f"{arc}: «{lit}» is not in the archive (written at run time? then add it to "
                           "WRITTEN_AT_RUN_TIME)")
    return missing


def run_checks(entries: list[Entry]) -> tuple[list[str], list[str]]:
    arcs = {e.arc for e in entries}
    problems, path_notes = check_paths(entries)
    for rel, why in sorted(runtime_files().items()):
        if rel not in arcs:
            exists = (ROOT / rel).exists()
            problems.append(f"required at run time but {'not in the archive' if exists else 'MISSING on disk'}: "
                            f"{rel}  [{why}]")
    imp_problems, notes = check_imports(entries)
    notes = path_notes + notes
    problems += imp_problems
    problems += webapp_literals(arcs)
    for name in ("START_WINDOWS.bat", "START_MACOS.command", "start_linux.sh", "00_START_HERE.txt",
                 "scripts/launcher.py", "scripts/launcher.sh", "requirements-lock.txt"):
        if name not in arcs:
            problems.append(f"launcher file missing: {name}")
    return list(dict.fromkeys(problems)), notes


# ---------------------------------------------------------------------------- output

def print_listing(entries: list[Entry]) -> None:
    groups: dict[str, list[Entry]] = {}
    for e in entries:
        groups.setdefault(e.group, []).append(e)
    for group in ("launchers", "code", "docs", "data", "models", "checkpoints", "results"):
        items = groups.pop(group, [])
        if not items:
            continue
        print(f"\n== {group}: {len(items)} files, {human(sum(e.size() for e in items))}")
        for e in items:
            print(f"  {e.size():>12,d}  {e.arc}" + (f"  ({e.note})" if e.note else ""))
    for group, items in groups.items():
        print(f"\n== {group or 'other'}: {len(items)} files")
        for e in items:
            print(f"  {e.size():>12,d}  {e.arc}")


def print_not_shipped() -> None:
    print("\nLeft out on purpose:")
    for rel, why in NOT_SHIPPED.items():
        paths = sorted(ROOT.glob(rel)) if "*" in rel else [ROOT / rel]
        paths = [p for p in paths if p.exists()]
        if not paths:
            continue
        size = sum(f.stat().st_size for p in paths for f in ([p] if p.is_file() else p.rglob("*")) if f.is_file())
        print(f"  {human(size):>9}  {rel}: {why}")


# ---------------------------------------------------------------------------- writing / verifying the ZIP

def zip_info(e: Entry) -> zipfile.ZipInfo:
    t = time.localtime(max(e.mtime(), 315532800))  # zip dates start in 1980
    info = zipfile.ZipInfo(f"{TOP}/{e.arc}", date_time=t[:6])
    info.create_system = 3  # Unix: macOS / Linux unzip tools then apply the permission bits below
    info.external_attr = ((0o100755 if e.executable else 0o100644) & 0xFFFF) << 16
    info.compress_type = zipfile.ZIP_DEFLATED
    return info


def write_zip(entries: list[Entry], out: Path) -> None:
    tmp = out.with_name(out.name + ".partial")
    total = sum(e.size() for e in entries)
    done = 0
    t0 = time.time()
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as zf:
        for e in entries:
            info = zip_info(e)
            if e.data is not None:
                zf.writestr(info, e.data)
            else:
                big = e.size() >= zipfile.ZIP64_LIMIT
                with e.src.open("rb") as fin, zf.open(info, "w", force_zip64=big) as fout:
                    shutil.copyfileobj(fin, fout, 16 * 1024 * 1024)
            done += e.size()
            if e.size() > 50_000_000:
                print(f"  {done / 1e6:7.0f}/{total / 1e6:.0f} MB  {e.arc}  ({time.time() - t0:.0f} s)", flush=True)
    tmp.replace(out)


def _crc(e: Entry) -> int:
    if e.data is not None:
        return zlib.crc32(e.data) & 0xFFFFFFFF
    crc = 0
    with e.src.open("rb") as fh:
        while chunk := fh.read(16 * 1024 * 1024):
            crc = zlib.crc32(chunk, crc)
    return crc & 0xFFFFFFFF


def verify_zip(entries: list[Entry], out: Path) -> list[str]:
    """Check the ZIP without unpacking it: every member's CRC (testzip reads and decompresses in memory), the names
    (ASCII, under TOP/), and that the members are exactly the collected files with the same sizes and CRCs."""
    problems = []
    with zipfile.ZipFile(out) as zf:
        bad = zf.testzip()
        if bad:
            problems.append(f"CRC error in {bad}")
        infos = {i.filename: i for i in zf.infolist() if not i.is_dir()}
        for name in infos:
            if not name.isascii() or not name.startswith(TOP + "/") or ".." in name.split("/"):
                problems.append(f"bad member name: {name}")
        expected = {f"{TOP}/{e.arc}": e for e in entries}
        for name in sorted(set(expected) - set(infos)):
            problems.append(f"missing in the ZIP: {name}")
        for name in sorted(set(infos) - set(expected)):
            problems.append(f"unexpected in the ZIP: {name}")
        for name in sorted(set(infos) & set(expected)):
            e, i = expected[name], infos[name]
            if i.file_size != e.size():
                problems.append(f"size differs: {name} ({i.file_size} != {e.size()}; changed since the build?)")
            elif i.CRC != _crc(e):
                problems.append(f"content differs: {name} (changed since the build?)")
            mode = (i.external_attr >> 16) & 0o777
            if e.executable and not mode & 0o100:
                problems.append(f"not executable: {name}")
        print(f"ZIP {out}: {len(infos)} files, {human(sum(i.file_size for i in infos.values()))} uncompressed, "
              f"{human(out.stat().st_size)} on disk")
    return problems


# ---------------------------------------------------------------------------- wheels of the lock (network)

PY_FULL = {(3, 12): "3.12.10", (3, 13): "3.13.5"}
MACOS_MIN = (14, 0)        # macOS 14 Sonoma on Apple Silicon
GLIBC_MAX = 35             # Ubuntu 22.04 / Debian 12 have glibc 2.35 / 2.36
TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"
CPU_INDEX_PACKAGES = {"torch", "torchvision"}


def _platforms() -> dict[str, tuple[dict, list[str]]]:
    from packaging import tags
    linux = [f"manylinux_2_{m}_x86_64" for m in range(GLIBC_MAX, 16, -1)]
    linux += ["manylinux2014_x86_64", "manylinux2010_x86_64", "manylinux1_x86_64", "linux_x86_64"]
    return {
        "Windows x86-64": ({"sys_platform": "win32", "platform_system": "Windows", "platform_machine": "AMD64",
                            "os_name": "nt"}, ["win_amd64"]),
        "macOS arm64": ({"sys_platform": "darwin", "platform_system": "Darwin", "platform_machine": "arm64",
                         "os_name": "posix"}, list(tags.mac_platforms(MACOS_MIN, "arm64"))),
        "Linux x86-64": ({"sys_platform": "linux", "platform_system": "Linux", "platform_machine": "x86_64",
                          "os_name": "posix"}, linux),
    }


_INDEX_CACHE: dict[str, list[dict]] = {}


def _index_files(index: str, name: str) -> list[dict]:
    """Files of a project on a simple index (PEP 691 JSON, or the HTML page): [{"filename", "url", "metadata"}]."""
    url = f"{index}/{name}/"
    if url in _INDEX_CACHE:
        return _INDEX_CACHE[url]
    req = urllib.request.Request(url, headers={"Accept": "application/vnd.pypi.simple.v1+json, text/html;q=0.1"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = resp.read().decode("utf-8")
        ctype = resp.headers.get("Content-Type", "")
    files = []
    if "json" in ctype:
        for f in json.loads(body)["files"]:
            files.append({"filename": f["filename"], "url": f["url"], "yanked": bool(f.get("yanked")),
                          "metadata": bool(f.get("core-metadata") or f.get("dist-info-metadata"))})
    else:
        base = url
        for m in re.finditer(r"<a\s+([^>]*)>([^<]+)</a>", body):
            attrs, filename = m.group(1), m.group(2).strip()
            href = re.search(r'href="([^"]+)"', attrs).group(1).split("#")[0]
            files.append({"filename": urllib.request.unquote(filename),
                          "url": urllib.parse.urljoin(base, href), "yanked": "data-yanked" in attrs,
                          "metadata": "data-core-metadata" in attrs or "data-dist-info-metadata" in attrs})
    _INDEX_CACHE[url] = files
    return files


def _requires(url: str) -> list[str]:
    with urllib.request.urlopen(url + ".metadata", timeout=60) as resp:
        msg = email.parser.Parser().parsestr(resp.read().decode("utf-8"))
    return msg.get_all("Requires-Dist") or []


def check_wheels(pythons: list[tuple[int, int]]) -> list[str]:
    """For every pin, platform and Python: the wheel pip would pick (--only-binary=:all:), and its Requires-Dist are
    all pinned in the lock with matching versions."""
    from packaging import tags
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name, parse_wheel_filename

    pins = [Requirement(line) for line in _lock_lines()]
    problems = []
    for py in pythons:
        for plat, (env_part, platforms) in _platforms().items():
            env = dict(env_part, python_version=f"{py[0]}.{py[1]}", python_full_version=PY_FULL[py],
                       implementation_name="cpython", platform_python_implementation="CPython", extra="")
            interp = f"cp{py[0]}{py[1]}"
            supported = list(tags.cpython_tags(py, [interp, "abi3", "none"], platforms))
            supported += list(tags.compatible_tags(py, interp, platforms))
            rank = {t: i for i, t in enumerate(supported)}
            active = {canonicalize_name(r.name): r for r in pins if r.marker is None or r.marker.evaluate(env)}
            worst_mac, worst_glibc, n_ok = (0, 0), 0, 0
            for name, req in sorted(active.items()):
                cpu = plat.startswith("Linux") and name in CPU_INDEX_PACKAGES
                index = TORCH_CPU_INDEX if cpu else "https://pypi.org/simple"
                try:
                    files = _index_files(index, name)
                except OSError as exc:
                    problems.append(f"[{plat}, Python {py[0]}.{py[1]}] {name}: index not reachable ({exc})")
                    continue
                best = None
                for f in files:
                    if not f["filename"].endswith(".whl"):
                        continue
                    _, version, _, ftags = parse_wheel_filename(f["filename"])
                    if not req.specifier.contains(version, prereleases=True):
                        continue
                    if cpu and version.local != "cpu":
                        continue
                    r = min((rank[t] for t in ftags if t in rank), default=None)
                    if r is not None and (best is None or r < best[0] or (r == best[0] and version > best[2])):
                        best = (r, f, version, ftags)
                if best is None:
                    problems.append(f"[{plat}, Python {py[0]}.{py[1]}] {req}: NO compatible wheel"
                                    + (" on the PyTorch CPU index" if cpu else " on PyPI"))
                    continue
                _, f, version, ftags = best
                if f["yanked"]:
                    problems.append(f"[{plat}, Python {py[0]}.{py[1]}] {f['filename']} is yanked")
                for t in ftags:
                    m = re.match(r"macosx_(\d+)_(\d+)_", t.platform)
                    if m and t in rank:
                        worst_mac = max(worst_mac, (int(m.group(1)), int(m.group(2))))
                    m = re.match(r"manylinux_2_(\d+)_", t.platform)
                    if m and t in rank:
                        worst_glibc = max(worst_glibc, int(m.group(1)))
                if not f["metadata"]:
                    print(f"  note [{plat}] {f['filename']}: no separate metadata on the index, dependencies "
                          "not checked")
                    n_ok += 1
                    continue
                for dep in _requires(f["url"]):
                    d = Requirement(dep)
                    if d.marker is not None and not d.marker.evaluate(env):
                        continue
                    pin = active.get(canonicalize_name(d.name))
                    if pin is None:
                        problems.append(f"[{plat}, Python {py[0]}.{py[1]}] {name}=={version} needs {dep}: "
                                        "not pinned in the lock")
                        continue
                    pinned = next(iter(pin.specifier)).version
                    if not d.specifier.contains(pinned, prereleases=True):
                        problems.append(f"[{plat}, Python {py[0]}.{py[1]}] {name}=={version} needs {dep}, "
                                        f"lock has {pinned}")
                n_ok += 1
            extra = (f", newest macOS tag {worst_mac[0]}.{worst_mac[1]}" if worst_mac != (0, 0) else "") + \
                    (f", newest manylinux glibc 2.{worst_glibc}" if worst_glibc else "")
            print(f"Python {py[0]}.{py[1]} / {plat}: {n_ok}/{len(active)} pins have a wheel{extra}", flush=True)
    return problems


# ---------------------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"ZIP file (default {DEFAULT_OUT})")
    parser.add_argument("--dry-run", action="store_true", help="list the files with sizes and run the checks only")
    parser.add_argument("--verify", action="store_true", help="check an already written ZIP (no unpacking)")
    parser.add_argument("--check-wheels", action="store_true",
                        help="check on PyPI that every pin of requirements-lock.txt has a wheel for every platform")
    parser.add_argument("--python", default="3.12", help="Python versions for --check-wheels, e.g. 3.12,3.13")
    args = parser.parse_args(argv)
    if not RELEASE_DIR.is_dir():
        raise SystemExit("make_release.py працює лише в робочій копії проєкту (потрібна тека release/ із "
                         "запускачами); у копії з архіву він не потрібен.")

    if args.check_wheels:
        pythons = [tuple(int(x) for x in v.split(".")) for v in args.python.split(",")]
        problems = check_wheels(pythons)
        for p in problems:
            print("  PROBLEM " + p)
        print("Wheels: OK" if not problems else f"Wheels: {len(problems)} problem(s)")
        return 1 if problems else 0

    entries = collect()
    total = sum(e.size() for e in entries)
    if args.verify:
        if not args.out.exists():
            raise SystemExit(f"No ZIP at {args.out}")
        problems = verify_zip(entries, args.out)
        for p in problems:
            print("  PROBLEM " + p)
        print("ZIP verified: OK" if not problems else f"ZIP verification: {len(problems)} problem(s)")
        return 1 if problems else 0

    if args.dry_run:
        print_listing(entries)
        print_not_shipped()
    problems, notes = run_checks(entries)
    for n in notes:
        print("  note: " + n)
    print(f"\n{len(entries)} files, {human(total)} uncompressed ({total:,d} bytes)")
    if problems:
        print("Release check FAILED:")
        for p in problems:
            print("  " + p)
        return 1
    print("Release check: OK (all run-time files and imports are in the archive, no absolute paths)")
    if args.dry_run:
        return 0
    write_zip(entries, args.out)
    print(f"ZIP: {args.out} ({human(args.out.stat().st_size)})")
    problems = verify_zip(entries, args.out)
    for p in problems:
        print("  PROBLEM " + p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
