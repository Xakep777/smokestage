"""Fusion + reliability, stage-model training, evaluation and report scripts on small synthetic inputs."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from smokestage import common, config
from smokestage.features import FEATURES
from smokestage.fusion import LEVELS, LOGIT_COLS, Fusion, choose_thresholds, reliability_reason, seed_average

ROOT = Path(__file__).resolve().parents[1]


def _script(name: str):
    spec = importlib.util.spec_from_file_location(f"script_{name}", ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run(name: str, argv: list[str], monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", [name] + [str(a) for a in argv])
    _script(name).main()


def _clips() -> pd.DataFrame:
    rows = []
    for split, n in (("val", 12), ("test", 12)):
        for c in config.CLASSES:
            rows += [{"clip_id": f"{split}_{c}_{i}", "dataset": "kinetics", "split": split, "label": c}
                     for i in range(n)]
    for lb, n in (("smoking", 10), ("drinking", 10), ("eating", 10), ("other", 20)):
        rows += [{"clip_id": f"hmdb_{lb}_{i}", "dataset": "hmdb51", "split": "hmdb_test", "label": lb}
                 for i in range(n)]
    return pd.DataFrame(rows)


def _write_predictions(pred_dir: Path, clips: pd.DataFrame) -> None:
    pred_dir.mkdir(parents=True, exist_ok=True)
    y = np.array([config.CLASSES.index(lb) if lb in config.CLASSES else -1 for lb in clips.label])
    for name, seeds, strength in (("stgcn", (0, 1), 2.0), ("frames", (0,), 1.5)):
        for seed in seeds:
            rng = np.random.default_rng([seed, len(name)])
            lg = rng.normal(0, 1.0, (len(clips), len(config.CLASSES)))
            lg[y >= 0, y[y >= 0]] += strength
            df = clips.copy()
            df[LOGIT_COLS] = lg
            df.to_csv(pred_dir / f"{name}_seed{seed}.csv", index=False)


def test_seed_average_is_idempotent_normalised():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3, 5, 9))
    a = seed_average(x)
    np.testing.assert_allclose(np.exp(a).sum(-1), 1.0)
    np.testing.assert_allclose(seed_average(a), a)
    np.testing.assert_allclose(seed_average(a[None]), a)


def test_choose_thresholds_targets():
    rng = np.random.default_rng(0)
    n = 600
    p = rng.uniform(0.15, 1.0, n)
    correct = rng.random(n) < p                    # calibrated: accuracy grows with p
    agree = np.where(rng.random(n) < 0.8, 1.0, 0.5)
    q = rng.uniform(0, 1, n)
    th = choose_thresholds(p, agree, q, correct)
    high = (p >= th["t_high"]) & (agree >= th["a_high"]) & (p >= th["t_low"]) & ~(q < th["q_min"])
    assert th["target_met"] and correct[high].mean() >= 0.95
    assert 0.6 < th["t_low"] < 0.8                 # calibrated scores: expected accuracy 0.70 near p = 0.70
    assert th["q_min"] == 0.0                      # quality is unrelated to correctness here
    bad = q < 0.3
    th2 = choose_thresholds(p, agree, q, correct & ~(bad & (rng.random(n) < 0.6)))
    assert th2["q_min"] >= 0.2                     # poor pose quality now costs accuracy


def test_fusion_evaluate_report_pipeline(tmp_path, monkeypatch):
    clips = _clips()
    _write_predictions(tmp_path / "pred", clips)
    rng = np.random.default_rng(1)
    feats = clips[["clip_id"]].assign(valid_frac=rng.uniform(0.3, 1.0, len(clips)))
    feats.to_csv(tmp_path / "features.csv", index=False)
    res = tmp_path / "results"
    _run("train_fusion", ["--pred-dir", tmp_path / "pred", "--features", tmp_path / "features.csv",
                          "--out-dir", res / "fusion", "--folds", 3], monkeypatch)
    metrics = json.loads((res / "fusion" / "metrics.json").read_text())
    rel = json.loads((res / "fusion" / "reliability.json").read_text())
    assert metrics["models"] == ["frames", "stgcn"] and metrics["n_clips"]["test"] == 108
    assert metrics["seeds"] == {"frames": [0], "stgcn": [0, 1]}
    hmdb = metrics["methods"]["fusion_lr"]["hmdb_test"]
    assert hmdb["n"] == 30 and metrics["hmdb_test_classes"] == ["smoking", "drinking", "eating"]
    assert hmdb["macro_f1"] > 0.4                                  # 3-way, no longer capped at 3/9 by absent classes
    assert metrics["methods"]["fusion_lr"]["test"]["accuracy"] > 0.5
    assert set(rel["thresholds"]) >= {"t_high", "a_high", "t_low", "q_min"} and set(rel["val"]) == set(LEVELS)
    pred = pd.read_csv(res / "fusion" / "pred_lr.csv")
    np.testing.assert_allclose(np.exp(pred[LOGIT_COLS].to_numpy()).sum(axis=1), 1.0, atol=1e-5)

    fusion = Fusion.load(res / "fusion")
    assert fusion.seeds_by_model == {"frames": [0], "stgcn": [0, 1]}
    lg = np.zeros(len(config.CLASSES))
    lg[0] = 4.0
    out = fusion.apply({"stgcn": np.stack([lg, lg]), "frames": lg}, {"valid_frac": 0.95})
    assert out["class"] == "smoking" and out["is_smoking"] and out["method"] == "lr"
    assert out["reliability"] in LEVELS and abs(sum(out["probs"].values()) - 1) < 1e-9
    assert out["agreement"] == 1.0 and set(out["models"]) == {"stgcn", "frames"}
    part = fusion.apply({"stgcn": lg}, {"valid_frac": 0.95})
    assert part["method"] == "mean" and part["reliability"] != "висока"
    low = fusion.apply({"stgcn": np.zeros(9), "frames": np.zeros(9)}, None)
    assert low["reliability"] == "знижена"
    for text in (out["reliability_reason"], low["reliability_reason"]):
        assert "не впевнен" not in text and "не знаю" not in text

    (res / "stgcn").mkdir()
    pd.DataFrame({"epoch": [1, 2, 3], "train_loss": [2.0, 1.5, 1.2], "val_loss": [2.1, 1.7, 1.6],
                  "train_acc": [0.2, 0.4, 0.5], "val_acc": [0.2, 0.3, 0.4], "val_macro_f1": [0.1, 0.3, 0.35]}) \
        .to_csv(res / "stgcn" / "history_seed0.csv", index=False)
    _run("evaluate", ["--pred-dir", tmp_path / "pred", "--fusion-dir", res / "fusion", "--results-dir", res,
                      "--out", res / "summary.json", "--fig-dir", res / "figures", "--n-boot", 200], monkeypatch)
    summary = json.loads((res / "summary.json").read_text())
    st = summary["models"]["stgcn"]
    assert st["seeds"] == [0, 1] and "ensemble" in st and st["seed_mean"]["accuracy"]["n_seeds"] == 2
    t = st["ensemble"]["test"]
    assert t["accuracy"]["ci_low"] <= t["accuracy"]["value"] <= t["accuracy"]["ci_high"]
    assert set(t["pairwise_auc"]) == set(config.LOOKALIKES)
    h = st["ensemble"]["hmdb"]
    assert h["three_way"]["n"] == 30 and h["val_fpr"] <= 0.05 and h["other_false_alarm"]["n"] == 20
    assert {"fusion_lr", "fusion_mean"} <= set(summary["fusion"])
    assert "stage" in summary["missing"] and "r2plus1d" in summary["missing"]
    assert (res / "figures" / "confusion_stgcn.png").exists()
    assert (res / "figures" / "curves_stgcn_seed0.png").exists()

    _run("make_report", ["--results-dir", res, "--out", res / "summary.md"], monkeypatch)
    md = (res / "summary.md").read_text()
    assert "# Підсумок експериментів" in md and "ST-GCN" in md and "куріння" in md.lower()
    assert "Аналіз значущості ще не виконано" in md


def test_reliability_reason_wording():
    th = {"t_high": 0.8, "a_high": 0.75, "t_low": 0.4, "q_min": 0.3}
    assert "висновок підтримує одна з 4 моделей;" in reliability_reason("середня", 0.62, 1, 4, 0.9, th)
    assert "жодна з 4 моделей не вважає цей клас найімовірнішим" in reliability_reason("середня", 0.5, 0, 4, None, th)
    assert "висновок підтримують 3 з 4 моделей" in reliability_reason("висока", 0.9, 3, 4, None, th)
    assert "з 21 моделі" in reliability_reason("висока", 0.9, 5, 21, None, th)
    assert "працювала одна модель" in reliability_reason("висока", 0.9, 1, 1, None, th)
    lg = np.zeros(len(config.CLASSES))
    lg[0] = 6.0
    four = {m: lg for m in ("stage", "frames", "stgcn", "r2plus1d")}
    th0 = {**th, "t_high": 0.5, "a_high": 0.5}
    untrained = Fusion([], None, th0).apply(four)
    assert untrained["reliability"] == "середня" and "ще не навчене" in untrained["reliability_reason"]
    assert "недоступна" not in untrained["reliability_reason"]


def test_fusion_cv_groups_follow_youtube_videos():
    clips = pd.read_csv(config.METADATA_CSV, dtype=str)
    twins = clips[clips.dataset == "kinetics"].groupby("youtube_id").clip_id.apply(list)
    a, b = next(v for v in twins if len(v) > 1)[:2]
    other = clips[clips.dataset == "hmdb51"].clip_id.iloc[0]
    g = _script("train_fusion").video_groups(pd.Index([a, b, other, "not_in_clips"]))
    assert g[0] == g[1] and len({g[1], g[2], g[3]}) == 3


def test_fusion_scores_restricted_labels():
    sc = _script("train_fusion").scores
    y = np.array([0, 1, 2, 0, 1, 2, -1])
    probs = np.full((7, len(config.CLASSES)), 0.01)
    probs[np.arange(6), y[:6]] = 0.5
    probs[1, 5] = 0.9                                              # an absent class wins over all 9 logits
    assert sc(y, probs, [0, 1, 2]) == {"n": 6, "accuracy": 1.0, "macro_f1": 1.0}
    assert sc(y, probs)["accuracy"] == pytest.approx(5 / 6)


def test_train_stage_model_script(tmp_path, monkeypatch):
    rows = []
    for split, n in (("train", 14), ("val", 6), ("test", 4)):
        by_class = {}
        for c in common.load_clips((split,), "kinetics"):
            by_class.setdefault(c["label"], []).append(c)
        rows += [c for cs in by_class.values() for c in cs[:n]]
    rows += common.load_clips(("hmdb_test",))[:5]
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(len(rows), len(FEATURES))), columns=FEATURES)
    X["hold_dur_med"] += [r["label_idx"] for r in rows]
    X.insert(0, "clip_id", [r["clip_id"] for r in rows])
    X["valid_frac"] = 1.0
    X.to_csv(tmp_path / "features.csv", index=False)
    monkeypatch.setattr(config, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(config, "CHECKPOINTS", tmp_path / "ckpt")
    _run("train_stage_model", ["--seed", 2, "--features", tmp_path / "features.csv", "--max-iter", 40,
                               "--threads", 1], monkeypatch)
    assert (tmp_path / "ckpt" / "stage" / "seed2.joblib").exists()
    hist = pd.read_csv(tmp_path / "results" / "stage" / "history_seed2.csv")
    assert list(hist.columns[:6]) == ["epoch", "train_loss", "val_loss", "train_acc", "val_acc", "val_macro_f1"]
    assert len(hist) >= 1 and (tmp_path / "results" / "stage" / "curves_seed2.png").exists()
    pred = pd.read_csv(tmp_path / "results" / "predictions" / "stage_seed2.csv")
    assert set(pred.split) == {"val", "test", "hmdb_test"} and list(pred.columns[4:]) == LOGIT_COLS
    assert len(pd.read_csv(tmp_path / "results" / "stage" / "tuning_seed2.csv")) == 8
    assert pytest.approx(1.0, abs=1e-5) == float(np.exp(pred[LOGIT_COLS].to_numpy()).sum(1).mean())


def test_boot_scores_match_sklearn():
    from sklearn.metrics import accuracy_score, f1_score
    rng = np.random.default_rng(0)
    y = rng.integers(0, 9, 200)
    pred = np.where(rng.random(200) < 0.6, y, rng.integers(0, 9, 200))
    out = _script("evaluate").boot_scores(y, pred, list(range(9)), 300, rng)
    assert out["accuracy"]["value"] == pytest.approx(accuracy_score(y, pred))
    assert out["macro_f1"]["value"] == pytest.approx(f1_score(y, pred, average="macro", labels=list(range(9))))
    assert out["macro_f1"]["ci_low"] < out["macro_f1"]["value"] < out["macro_f1"]["ci_high"]


def test_cluster_bootstrap_of_duplicated_clips():
    """Clips duplicated as twins in one cluster: the CIs equal the plain bootstrap of the originals."""
    ev = _script("evaluate")
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 150)
    pred = np.where(rng.random(150) < 0.7, y, rng.integers(0, 3, 150))
    plain = ev.boot_scores(y, pred, [0, 1, 2], 400, np.random.default_rng(5))
    twins = ev.boot_scores(np.r_[y, y], np.r_[pred, pred], [0, 1, 2], 400, np.random.default_rng(5),
                           np.r_[np.arange(150), np.arange(150)])
    for key in ("accuracy", "macro_f1"):
        assert twins[key] == pytest.approx(plain[key])
    naive = ev.boot_scores(np.r_[y, y], np.r_[pred, pred], [0, 1, 2], 400, np.random.default_rng(5))
    assert naive["accuracy"]["ci_high"] - naive["accuracy"]["ci_low"] < plain["accuracy"]["ci_high"] - \
        plain["accuracy"]["ci_low"]
    hit = rng.random(150) < 0.2
    r1 = ev._rate(hit, 400, np.random.default_rng(3))
    r2 = ev._rate(np.r_[hit, hit], 400, np.random.default_rng(3), np.r_[np.arange(150), np.arange(150)])
    assert r2["ci_low"] == pytest.approx(r1["ci_low"]) and r2["ci_high"] == pytest.approx(r1["ci_high"])
    df = pd.DataFrame({"youtube_id": ["v1", "v1", np.nan]}, index=["a", "b", "c"])
    g = ev.clip_groups(df)
    assert g[0] == g[1] != g[2]
