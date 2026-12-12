"""Paths, class list and shared constants.

Importing this module points every model cache (Hugging Face, torch hub, Ultralytics, Matplotlib)
inside the project folder, so the program works offline after the first download.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models_cache"
os.environ.setdefault("HF_HOME", str(MODELS / "hf"))
os.environ.setdefault("TORCH_HOME", str(MODELS / "torch"))
os.environ.setdefault("YOLO_CONFIG_DIR", str(MODELS / "ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(MODELS / "matplotlib"))
os.environ.setdefault("YOLO_OFFLINE", "1")

DATA = ROOT / "data"
RAW = DATA / "raw"
VIDEOS = DATA / "videos"          # extracted .mp4 clips: VIDEOS/<source>/<class>/<clip>.mp4
CACHE = DATA / "cache"            # per-clip pose / frame / feature caches
OUTPUTS = ROOT / "outputs"
RESULTS = OUTPUTS / "results"
CHECKPOINTS = OUTPUTS / "checkpoints"
METADATA_CSV = DATA / "clips.csv"

# Kinetics class -> method class (9 classes). Two drinking and two eating classes are merged.
KINETICS_TO_CLASS = {
    "smoking": "smoking",
    "sipping cup": "drinking",
    "drinking shots": "drinking",
    "eating burger": "eating",
    "eating chips": "eating",
    "talking on cell phone": "phone",
    "using inhaler": "inhaler",
    "yawning": "yawning",
    "brushing teeth": "brushing_teeth",
    "blowing nose": "blowing_nose",
    "sucking lolly": "lollipop",
}
CLASSES = ["smoking", "drinking", "eating", "phone", "inhaler", "yawning",
           "brushing_teeth", "blowing_nose", "lollipop"]
CLASS_UA = {
    "smoking": "куріння",
    "drinking": "пиття",
    "eating": "їжа",
    "phone": "розмова по телефону",
    "inhaler": "користування інгалятором",
    "yawning": "позіхання",
    "brushing_teeth": "чищення зубів",
    "blowing_nose": "сякання носа",
    "lollipop": "льодяник у роті",
}
LOOKALIKES = [c for c in CLASSES if c != "smoking"]

# Gesture stages (per-frame labels). 0 = outside any hand-to-mouth gesture.
STAGES = ["rest", "raise", "hold", "lower", "exhale"]
STAGE_UA = {
    "rest": "поза жестом",
    "raise": "рука піднімається",
    "hold": "затримка біля рота",
    "lower": "рука опускається",
    "exhale": "видих",
}

SEED = 42


def device():
    """Apple GPU (MPS) when available, else CPU."""
    import torch
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
