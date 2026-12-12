"""Download only the HMDB51 classes used as an external test set (smoke vs. mouth-related look-alikes).

Source: Hugging Face mirror CVML-TueAI/HMDB51 (CC BY 4.0), per-class folders + official split files.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / "models_cache" / "hf"))

from huggingface_hub import snapshot_download  # noqa: E402

CLASSES = ["smoke", "drink", "eat", "chew", "talk", "laugh", "smile", "kiss"]

if __name__ == "__main__":
    path = snapshot_download(
        repo_id="CVML-TueAI/HMDB51",
        repo_type="dataset",
        local_dir=ROOT / "data" / "raw" / "hmdb51",
        allow_patterns=[f"hmdb51_org/{c}/*" for c in CLASSES] + ["data/*.parquet", "README.md"],
        max_workers=8,
    )
    n = {c: len(list((Path(path) / "hmdb51_org" / c).glob("*"))) for c in CLASSES}
    print("HMDB51 files per class:", n)
