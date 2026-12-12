"""Significance math on a synthetic ClipModel whose logits are a known additive function of the visible stages."""
from __future__ import annotations

import importlib.util
import json
import os
from argparse import Namespace
from itertools import permutations
from math import factorial
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from smokestage import config, stages
from smokestage import significance as S

CODE = {s: config.STAGES.index(s) for s in config.STAGES}
DRINK = config.CLASSES.index("drinking")
ROOT = Path(__file__).resolve().parents[1]


class ToyModel:
    """logit = base + sum over visible stages s of w[s] * evidence[s]; a stage is visible when an unmasked step
    carries its code. freeze / neutral / drop keep that property, so every masking game is exactly additive."""

    name = "toy"

    def __init__(self, w: dict):
        self.w = w
        self.calls = 0

    def load_inputs(self, clip: dict) -> dict:
        return clip["inputs"]

    def predict_logits(self, inputs: list[dict]) -> np.ndarray:
        self.calls += len(inputs)
        out = []
        for d in inputs:
            lg = d["base"].copy()
            present = set(d["x"][d["x"] >= 0].tolist())
            for s in S.STAGES4:
                if CODE[s] in present:
                    lg = lg + self.w[s] * d["ev"][s]
            out.append(lg)
        return np.array(out)

    def mask(self, inputs: dict, step_mask: np.ndarray, strategy: str) -> dict:
        x = inputs["x"].copy()
        if strategy == "drop":
            return {**inputs, "x": x[~step_mask], "times": inputs["times"][~step_mask]}
        if strategy == "neutral":
            x[step_mask] = -1
        else:
            for i in np.flatnonzero(step_mask):
                prev, nxt = np.flatnonzero(~step_mask[:i]), np.flatnonzero(~step_mask[i:]) + i
                x[i] = x[prev[-1]] if len(prev) else (x[nxt[0]] if len(nxt) else -1)
        return {**inputs, "x": x}


def toy_clips(n_per_class: int = 30, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    clips = []
    for label in ("smoking", "drinking"):
        k = S.SMOKING if label == "smoking" else DRINK
        for j in range(n_per_class):
            parts = [("rest", 10), ("raise", 5), ("hold", 10), ("lower", 5)]
            if j % 3:
                parts.append(("exhale", 8))       # a third of the clips have no exhale
            parts.append(("rest", 12))
            x = np.concatenate([np.full(n, CODE[s]) for s, n in parts])
            ev = {s: rng.normal(0, 0.3, len(config.CLASSES)) for s in S.STAGES4}
            ev["hold"][k] += 1.5
            ev["exhale"][k] += 0.5
            inputs = {"x": x, "times": np.arange(len(x)) / 10.0, "base": rng.normal(0, 1, len(config.CLASSES)),
                      "ev": ev}
            clips.append({"clip_id": f"{label}_{j}", "label": label, "inputs": inputs})
    return clips


def toy_cases(clips: list[dict]) -> list[S.Case]:
    cases = []
    for c in clips:
        x = c["inputs"]["x"]
        masks = S.case_masks({s: x == CODE[s] for s in S.STAGES4}, np.random.default_rng(1))
        cases.append(S.Case(c["clip_id"], c["label"], c["inputs"], masks))
    return cases


W = {"raise": 0.7, "hold": 2.0, "lower": 0.0, "exhale": 1.0}


@pytest.mark.parametrize("strategy", S.STRATEGIES)
def test_shapley_recovers_additive_contributions(strategy):
    clips = toy_clips(8)
    model, cases = ToyModel(W), toy_cases(clips)
    cond = S.condition_logits(model.predict_logits, cases, S.sequence_hider(model, strategy),
                              S.coalition_conditions(), batch_size=5)
    V = S.coalition_values(cond)                                      # [N, 9, 16]
    phi = S.shapley_values(V)                                         # [N, 9, 4]
    for i, c in enumerate(clips):
        x = c["inputs"]["x"]
        for k, s in enumerate(S.STAGES4):
            expected = W[s] * c["inputs"]["ev"][s] if (x == CODE[s]).any() else np.zeros(len(config.CLASSES))
            np.testing.assert_allclose(phi[i, :, k], expected, atol=1e-10)
    np.testing.assert_allclose(phi.sum(-1), V[..., 15] - V[..., 0], atol=1e-10)   # efficiency


def test_shapley_axioms_on_random_game():
    rng = np.random.default_rng(3)
    v = rng.normal(size=(5, 16))
    v[:, 0] = 0.0
    phi = S.shapley_values(v)
    np.testing.assert_allclose(phi.sum(-1), v[:, 15] - v[:, 0], atol=1e-12)
    # brute force over the 4! orderings
    brute = np.zeros_like(phi)
    for order in permutations(range(4)):
        s = 0
        for p in order:
            brute[:, p] += v[:, s | 1 << p] - v[:, s]
            s |= 1 << p
    np.testing.assert_allclose(phi, brute / factorial(4), atol=1e-12)


def test_shapley_interaction_split_equally():
    # value = 1 only when players 0 and 1 are both present; players 2, 3 are dummies
    v = np.array([1.0 if (b & 3) == 3 else 0.0 for b in range(16)])
    np.testing.assert_allclose(S.shapley_values(v), [0.5, 0.5, 0.0, 0.0], atol=1e-12)


def test_delta_auc_zero_for_ignored_stage_and_positive_for_used_one():
    clips = toy_clips(30)
    model, cases = ToyModel(W), toy_cases(clips)
    conds = S.single_conditions()
    cond = S.condition_logits(model.predict_logits, cases, S.sequence_hider(model, "neutral"), conds)
    labels = np.array([c["label"] for c in clips])
    idx, y = S.pair_rows(labels, "drinking")
    boot = S.bootstrap_counts(y, 500, np.random.default_rng(0))
    full = S.pair_margin(cond[S.FULL][idx], "drinking")
    out = {s: S.delta_auc(full, S.pair_margin(cond[frozenset({s})][idx], "drinking"), y, boot,
                          S.pair_margin(cond[frozenset({f"control_{s}"})][idx], "drinking")) for s in S.STAGES4}
    assert out["lower"]["delta"] == 0.0 and out["lower"]["ci_low"] == 0.0 and out["lower"]["ci_high"] == 0.0
    assert out["hold"]["delta"] > 0.1 and out["hold"]["ci_low"] > 0
    assert out["hold"]["vs_control_low"] > 0          # control windows sit in rest: the toy ignores rest
    assert S.key_stage(out) == "hold"
    assert out["hold"]["n_pos"] == 30 and out["hold"]["n_neg"] == 30
    hold = S.pair_margin(cond[frozenset({"hold"})][idx], "drinking")
    lower = S.pair_margin(cond[frozenset({"lower"})][idx], "drinking")
    mixed = S.delta_auc([full, full], [hold, lower], y, boot, weights=[3, 1])
    assert mixed["delta"] == pytest.approx(0.75 * out["hold"]["delta"])


def test_condition_logits_only_reruns_changed_clips():
    clips = toy_clips(6)
    model, cases = ToyModel(W), toy_cases(clips)
    full = model.predict_logits([c.inputs for c in cases])
    model.calls = 0
    S.condition_logits(model.predict_logits, cases, S.sequence_hider(model, "freeze"), [frozenset({"exhale"})],
                       full=full)
    with_exhale = sum((c["inputs"]["x"] == CODE["exhale"]).any() for c in clips)
    assert model.calls == with_exhale < len(clips)


def test_auc_matches_sklearn_with_ties():
    rng = np.random.default_rng(5)
    s = np.round(rng.normal(size=80), 1)
    y = (rng.random(80) < 0.4).astype(int)
    assert S.auc(s, y) == pytest.approx(roc_auc_score(y, s))
    unit = S.Boot(np.ones((1, y.sum())), np.ones((1, (1 - y).sum())))
    assert S.boot_auc(S.comparison_matrix(s, y), unit)[0] == pytest.approx(roc_auc_score(y, s))
    assert np.isnan(S.auc(s, np.ones(80, int)))


def test_bootstrap_is_stratified_and_ci_brackets_estimate():
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(40, int), np.zeros(60, int)]
    s = y + rng.normal(0, 1.0, 100)
    boot = S.bootstrap_counts(y, 1000, rng)
    assert (boot.cp.sum(1) == 40).all() and (boot.cn.sum(1) == 60).all()
    lo, hi = S.ci(S.boot_auc(S.comparison_matrix(s, y), boot))
    assert lo < S.auc(s, y) < hi


def test_bootstrap_clusters_move_together():
    """Each clip duplicated (as K600/K700 copies of one segment): the cluster bootstrap over the pairs reproduces the
    plain bootstrap of the originals exactly, while treating copies as independent narrows the CI."""
    rng = np.random.default_rng(1)
    y = np.r_[np.ones(40, int), np.zeros(60, int)]
    s = y + rng.normal(0, 1.5, 100)
    y2, s2, g2 = np.r_[y, y], np.r_[s, s], np.r_[np.arange(100), np.arange(100)]
    plain = S.boot_auc(S.comparison_matrix(s, y), S.bootstrap_counts(y, 1000, np.random.default_rng(7)))
    boot2 = S.bootstrap_counts(y2, 1000, np.random.default_rng(7), g2)
    np.testing.assert_allclose(S.boot_auc(S.comparison_matrix(s2, y2), boot2), plain)
    first, second = boot2.cp[:, :40], boot2.cp[:, 40:]
    np.testing.assert_array_equal(first, second)                      # both copies always drawn together
    naive = S.boot_auc(S.comparison_matrix(s2, y2), S.bootstrap_counts(y2, 1000, np.random.default_rng(7)))
    assert np.ptp(S.ci(naive)) < 0.85 * np.ptp(S.ci(plain))
    np.testing.assert_allclose(S.boot_mean(np.full((80, 2), 3.0), boot2.cp), 3.0)
    ids = S.cluster_ids(["a_1", "a_2", "h_1"], ["vid", "vid", np.nan])
    assert ids[0] == ids[1] != ids[2]


def test_control_mask_inside_rest_or_least_overlap():
    rng = np.random.default_rng(0)
    gesture = np.zeros(40, bool)
    gesture[10:25] = True
    for _ in range(20):
        m = S.control_mask(gesture, 8, rng)
        assert m.sum() == 8 and not (m & gesture).any()
        assert np.ptp(np.flatnonzero(m)) == 7                        # contiguous
    m = S.control_mask(np.ones(10, bool), 4, rng)
    assert m.sum() == 4
    assert S.control_mask(gesture, 0, rng).sum() == 0
    assert S.control_mask(gesture, 100, rng).sum() == 40


def test_control_mask_valid_steps_and_stage_tiebreak():
    rng = np.random.default_rng(0)
    gesture, stage = np.zeros(20, bool), np.zeros(20, bool)
    gesture[4:8] = gesture[12:16] = True
    stage[4:8] = True                                   # tested stage; rest runs are too short for 6 steps
    starts = {int(np.flatnonzero(S.control_mask(gesture, 6, rng, None, stage))[0]) for _ in range(40)}
    assert starts == {8, 14}                            # least gesture overlap, then least overlap with the stage
    valid = np.arange(20) < 12                          # ST-GCN style zero padding after step 12
    for _ in range(20):
        m = S.control_mask(gesture, 6, rng, valid, stage)
        assert m.sum() == 6 and not (m & ~valid).any()
    assert S.control_mask(gesture, 30, rng, valid).sum() == 12
    assert S.control_mask(gesture, 3, rng, np.array([True, False] * 10)).sum() == 0     # no window fits


def _stage_result(edges: dict, n: int = 60) -> stages.StageResult:
    t = np.arange(n) / 10.0
    labels = np.zeros(n, np.int8)
    for s, (a, b) in edges.items():
        labels[(t >= a - 1e-9) & (t <= b + 1e-9)] = CODE[s]
    return stages.StageResult(times=t, labels=labels, cycles=[])


def test_make_case_uses_valid_steps_only():
    res = _stage_result({"raise": (2.0, 2.4), "hold": (2.5, 3.9), "lower": (4.0, 4.4), "exhale": (4.5, 5.9)})
    t = np.arange(100) / 10.0                            # 60 real steps, then padding with continuing times
    case = S.make_case({"clip_id": "c", "label": "smoking"}, {"times": t, "n_valid": 60}, res,
                       np.random.default_rng(0))
    assert case.masks["exhale"][59] and not case.masks["exhale"][60:].any()   # t = 6.0 lies within dt of the end
    for s in S.STAGES4:
        c = case.masks[f"control_{s}"]
        assert c.sum() == case.masks[s].sum() and not c[60:].any()
    assert S.control_clean(case.masks).all()                                   # 20 rest steps hold every control
    np.testing.assert_array_equal(S.control_overlap(case.masks), 0.0)
    short = _stage_result({"raise": (0.5, 0.9), "hold": (1.0, 4.9), "lower": (5.0, 5.4)})
    case = S.make_case({"clip_id": "c", "label": "smoking"}, {"times": t[:60]}, short, np.random.default_rng(0))
    clean = dict(zip(S.STAGES4, S.control_clean(case.masks)))
    assert clean == {"raise": True, "hold": False, "lower": True, "exhale": False}   # exhale absent, hold too long
    k = S.STAGES4.index("hold")
    assert 0 < S.control_overlap(case.masks)[k] <= 1 and np.isnan(S.control_stage_overlap(case.masks)[3])
    assert S.control_stage_overlap(case.masks)[k] < 1


def test_vs_control_only_on_clean_controls():
    rng = np.random.default_rng(2)
    y = np.r_[np.ones(30, int), np.zeros(30, int)]
    full = y * 3.0 + rng.normal(0, 1, 60)
    masked = rng.normal(0, 1, 60)                                      # hiding the stage removes the signal
    clean = rng.random(60) < 0.7
    control = np.where(clean, full, masked)                           # unclean controls also hide the stage
    boot = S.bootstrap_counts(y, 500, rng)
    r = S.delta_auc(full, masked, y, boot, control, clean=clean)
    expected = S.auc(full[clean], y[clean]) - S.auc(masked[clean], y[clean])
    assert r["vs_control"] == pytest.approx(expected) and r["n_clean"] == clean.sum()
    assert r["vs_control_low"] > 0 and r["n_control_sets"] == 1
    naive = S.delta_auc(full, masked, y, boot, control)
    assert naive["vs_control"] < r["vs_control"]                       # unclean controls shrink the excess
    few = clean & (np.arange(60) >= 25)                                # only 5 clean smoking clips
    r = S.delta_auc(full, masked, y, boot, control, clean=few)
    assert np.isnan(r["vs_control"]) and np.isnan(r["vs_control_low"]) and r["n_control_sets"] == 0
    assert not S.control_checked(r) and S.key_stage({"hold": r}) == "hold"           # control criterion dropped
    pooled = S.delta_auc([full, full], [masked, masked], y, boot, [control, control], clean=[clean, few])
    assert pooled["n_control_sets"] == 1 and pooled["vs_control"] == pytest.approx(expected)


def test_shapley_summary_diff_is_pos_minus_neg():
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(10, int), np.zeros(15, int)]
    phi = rng.normal(size=(25, 4))
    rows = pd.DataFrame(S.shapley_summary(phi, y, S.bootstrap_counts(y, 200, rng)))
    d = rows[rows.subset == "diff"].set_index("stage")["mean"]
    np.testing.assert_allclose(d.to_numpy(), phi[:10].mean(0) - phi[10:].mean(0))
    assert (rows.ci_low <= rows["mean"]).all() and (rows["mean"] <= rows.ci_high).all()


class GroupModel:
    """Tabular toy: logit_smoking = sum over the 5 feature groups of w[g] * (mean of the group's columns), NaN -> 0."""

    def __init__(self, w: dict):
        from smokestage.features import GROUP_FEATURES
        self.w, self.groups = w, GROUP_FEATURES

    def group_means(self, df: pd.DataFrame) -> dict:
        return {g: np.nan_to_num(df[cols].to_numpy(float), nan=0.0).mean(1) for g, cols in self.groups.items()}

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        lg = np.zeros((len(df), len(config.CLASSES)))
        lg[:, S.SMOKING] = sum(self.w[g] * v for g, v in self.group_means(df).items())
        return lg


def test_tabular_shapley_over_five_groups():
    from smokestage.features import FEATURES, GROUP_FEATURES, GROUPS
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(12, len(FEATURES))), columns=FEATURES)
    model = GroupModel({"raise": 0.5, "hold": 2.0, "lower": 0.0, "exhale": 1.0, "rhythm": 1.5})
    means = model.group_means(X)
    for how in ("absent", "permute"):
        cond = S.tabular_coalition_logits(model.predict, X, GROUP_FEATURES, how, np.random.default_rng(1), 4)
        assert len(cond) == 32
        V = S.coalition_values(cond, GROUPS)
        phi = S.shapley_values(V)[:, S.SMOKING]                        # [N, 5]
        np.testing.assert_allclose(phi.sum(-1), V[:, S.SMOKING, -1] - V[:, S.SMOKING, 0], atol=1e-10)
        donor_rng = np.random.default_rng(1)
        donors = [donor_rng.permutation(12) for _ in range(4)]          # the same donors as inside the call
        for k, g in enumerate(GROUPS):
            ref = 0.0 if how == "absent" else np.mean([means[g][d] for d in donors], axis=0)
            np.testing.assert_allclose(phi[:, k], model.w[g] * (means[g] - ref), atol=1e-10)
    with pytest.raises(ValueError):
        S.tabular_coalition_logits(model.predict, X, GROUP_FEATURES, "blur")


def test_permutation_importance_ignores_unused_groups():
    from smokestage.features import FEATURES
    from smokestage.stage_model import group_columns
    rng = np.random.default_rng(0)
    n = 40
    y = np.r_[np.ones(n // 2, int), np.zeros(n // 2, int)]
    X = pd.DataFrame(rng.normal(size=(n, len(FEATURES))), columns=FEATURES)
    X["hold_dur_med"] += 2.0 * y

    def predict(df: pd.DataFrame) -> np.ndarray:
        lg = np.zeros((len(df), len(config.CLASSES)))
        lg[:, S.SMOKING] = np.nan_to_num(df["hold_dur_med"].to_numpy(), nan=0.0)
        return lg

    sets = {g: group_columns([g]) for g in ("raise", "hold", "rhythm")}
    boot = S.bootstrap_counts(y, 300, rng)
    for how in ("permute", "absent"):
        rows = {r["name"]: r for r in S.permutation_importance(predict, X, y, "drinking", sets, boot, rng, how, 10)}
        assert rows["hold"]["delta"] > 0.3 and rows["hold"]["ci_low"] > 0
        assert (rows["hold"]["ci_low"], rows["hold"]["ci_high"]) == S.ci(rows["hold"]["samples"])
        for g in ("raise", "rhythm"):
            assert rows[g]["delta"] == 0.0 and rows[g]["ci_low"] == 0.0 and rows[g]["ci_high"] == 0.0


def test_rank_stability_and_key_stage():
    df = pd.DataFrame([{"model": "m", "pair": "drinking", "strategy": st, "stage": s, "delta": d}
                       for st, sign in (("freeze", 1), ("neutral", 1), ("drop", -1))
                       for s, d in zip(S.STAGES4, sign * np.array([0.1, 0.4, 0.0, 0.2]))])
    tab = S.rank_stability(df, "strategy", ["model", "pair"]).set_index(["a", "b"])["tau"]
    assert tab[("freeze", "neutral")] == pytest.approx(1.0)
    assert tab[("drop", "freeze")] == pytest.approx(-1.0)
    rows = {"raise": {"delta": 0.3, "ci_low": 0.1, "vs_control_low": -0.01},
            "hold": {"delta": 0.2, "ci_low": 0.05, "vs_control_low": 0.02},
            "lower": {"delta": 0.5, "ci_low": -0.1, "vs_control_low": 0.2}}
    assert S.key_stage(rows) == "hold"
    assert S.key_stage({"hold": {"delta": 0.1, "ci_low": -0.01}}) is None
    rows["raise"]["vs_control_low"] = float("nan")                 # too few clean controls: criterion dropped
    assert S.key_stage(rows) == "raise"


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(f"script_{name}", ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_significance_script_pipeline_on_toy_model(tmp_path, monkeypatch):
    """run_sequence_model -> ΔAUC / Shapley / pooled rows -> stability -> summary -> markdown + heatmap."""
    sig = _load_script("significance")
    clips = toy_clips(12)
    for c in clips:
        c["dataset"] = "toy"
    models = {}

    def get_model(name, seed=0, device=None):
        models[(name, seed)] = ToyModel({**W, "raise": W["raise"] * (1 + seed)})
        return models[(name, seed)]

    def make_case(clip, inputs, res, rng):
        return toy_cases([clip])[0]

    monkeypatch.setattr(sig, "get_model", get_model)
    monkeypatch.setattr(S, "make_case", make_case)
    args = type("A", (), {"out_dir": tmp_path, "strategies": S.STRATEGIES, "recompute": False, "device": None,
                          "batch": 16, "n_boot": 200})()
    results = {c["clip_id"]: None for c in clips}
    runs = {(m, s): sig.run_sequence_model(m, s, clips, results, args) for m in ("frames", "stgcn") for s in (0, 1)}
    assert (tmp_path / "logits_frames_seed0.npz").exists()
    cached = sig.run_sequence_model("frames", 0, clips, results, args)          # served from the npz cache
    np.testing.assert_allclose(cached["logits"]["freeze|hold"], runs[("frames", 0)]["logits"]["freeze|hold"])
    delta, shap = [], []
    for (m, s), d in runs.items():
        delta += sig.delta_rows(m, s, [d], args.strategies, args.n_boot)
        rows, eff = sig.shapley_rows(m, s, d, "freeze", args.n_boot)
        shap += rows
        assert eff < 1e-9
    delta += sig.delta_rows("all", "all", sig.common_data(list(runs.values())), args.strategies, args.n_boot,
                            [0.25] * 4)
    for m in ("frames", "stgcn"):
        shap += sig.shapley_rows(m, sig.MEAN, sig.seed_mean_data([runs[(m, 0)], runs[(m, 1)]]), "freeze",
                                 args.n_boot)[0]
    delta, shap = pd.DataFrame(delta), pd.DataFrame(shap)
    lower = delta[(delta.stage == "lower")]
    assert (lower.delta == 0).all()
    hold = delta[(delta.stage == "hold") & (delta.model == "all") & (delta.strategy == "freeze")]
    assert (hold.n_clean == 24).all() and (hold.n_control_sets == 4).all() and (hold.vs_control_low > 0).all()
    ctrl = delta[delta.stage == "control_hold"]
    assert (ctrl.stage_overlap == 0).all() and (ctrl.clean_frac == 1).all() and (ctrl.control_overlap == 0).all()
    mean_raise = shap[(shap.seed == sig.MEAN) & (shap.model == "frames") & (shap.stage == "raise")
                      & (shap.subset == "diff")]["mean"].iloc[0]
    per_seed = shap[(shap.seed != sig.MEAN) & (shap.model == "frames") & (shap.stage == "raise")
                    & (shap.subset == "diff")]["mean"]
    assert mean_raise == pytest.approx(per_seed.mean())                    # Shapley is linear in the logits
    stab = sig.stability(delta, shap, pd.DataFrame())
    assert {"strategy", "seed", "method"} <= set(stab.kind)
    summary, src = sig.pair_summary(delta, pd.DataFrame(), pd.DataFrame())
    assert src == "sequence_models_mean" and summary["drinking"]["key_stage"] == "hold"
    info = {"n_clips": len(clips), "skipped": {"no_pose": 0, "no_hold": 0}, "models": ["toy"], "n_boot": 200}
    md = sig.markdown(summary, src, delta, shap, pd.DataFrame(), pd.DataFrame(), stab, info)
    assert "| пиття |" in md and "**" in md and "чистим контролем" in md and "Точні значення Шеплі" in md
    assert sig.heatmap(summary, src, tmp_path).exists()


def test_logits_cache_fingerprint(tmp_path, monkeypatch, capsys):
    """Cached logits are reused only for the same checkpoint, stage parameters and strategies, and are recomputed
    once a clip that had no inputs gets them."""
    sig = _load_script("significance")
    clips = toy_clips(6)
    monkeypatch.setattr(sig, "get_model", lambda name, seed=0, device=None: ToyModel(W))
    monkeypatch.setattr(S, "make_case", lambda clip, inputs, res, rng: toy_cases([clip])[0])
    monkeypatch.setattr(config, "CHECKPOINTS", tmp_path / "ckpt")
    ckpt = tmp_path / "ckpt" / "frames" / "seed0.pt"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"v1")
    broken = {k: v for k, v in clips[0].items() if k != "inputs"}            # no inputs yet
    args = Namespace(out_dir=tmp_path, strategies=["freeze"], recompute=False, device=None, batch=8)
    results = {c["clip_id"]: None for c in clips}

    def run(run_clips, **kw) -> tuple[dict, str]:
        for k, v in kw.items():
            setattr(args, k, v)
        capsys.readouterr()
        data = sig.run_sequence_model("frames", 0, run_clips, results, args)
        return data, capsys.readouterr().out

    first, _ = run([broken] + clips[1:])
    assert len(first["clip_ids"]) == len(clips) - 1
    data, out = run([broken] + clips[1:])
    assert "cached logits for 11" in out and set(data["logits"]) == set(first["logits"])
    data, out = run(clips[3:])                                              # subset of the cached clips
    assert "cached" in out and list(data["clip_ids"]) == [c["clip_id"] for c in clips[3:]]
    _, out = run(clips[1:], strategies=["freeze", "neutral"])              # strategy not in the cache
    assert "stale" in out
    _, out = run(clips[1:], strategies=["freeze"])                         # cache now holds both strategies
    assert "cached" in out
    ckpt.write_bytes(b"retrained")
    _, out = run(clips[1:])
    assert "stale" in out
    monkeypatch.setattr(stages, "DEFAULT_PARAMS", stages.StageParams(near_thr=0.9))
    _, out = run(clips[1:])
    assert "stale" in out
    _, out = run(clips[1:])
    assert "cached" in out
    data, out = run(clips)                                                  # the clip's inputs exist now
    assert "stale" in out and len(data["clip_ids"]) == len(clips)
    z = np.load(tmp_path / "logits_frames_seed0.npz")
    assert json.loads(str(z["fingerprint"]))["checkpoint"] == str(ckpt) and len(z["no_inputs"]) == 0


def _toy_stage_checkpoints(clips: list[dict], root: Path, seeds=(0, 1)) -> Path:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from smokestage.features import FEATURES
    from smokestage.stage_model import StageFeatureModel
    rng = np.random.default_rng(0)
    y = np.array([S.SMOKING if c["label"] == "smoking" else DRINK for c in clips])
    X = pd.DataFrame(rng.normal(size=(len(clips), len(FEATURES))), columns=FEATURES)
    X["hold_dur_med"] += 1.0 * (y == S.SMOKING)
    X["n_cycles"] += 3.0 * (y == S.SMOKING)                                 # repetitions carry the pair here
    for seed in seeds:
        clf = HistGradientBoostingClassifier(max_iter=20, min_samples_leaf=2, early_stopping=False, random_state=seed)
        StageFeatureModel(clf).fit(X, y).save(root / "ckpt" / "stage" / f"seed{seed}.joblib")
    X.assign(clip_id=[c["clip_id"] for c in clips]).to_csv(root / "features.csv", index=False)
    return root / "features.csv"


def test_significance_analyse_end_to_end(tmp_path, monkeypatch):
    """analyse(): toy sequence models + a toy stage model -> pooled rows, joint seed means, 5-player stage-model
    Shapley, rhythm in the summary; with the stage model alone the key stage comes from its permute rows."""
    sig = _load_script("significance")
    clips = toy_clips(12)
    for k, c in enumerate(clips):
        c.update(dataset="toy", youtube_id=f"v{k // 2}")                    # two clips per video
    monkeypatch.setattr(config, "CHECKPOINTS", tmp_path / "ckpt")
    features = _toy_stage_checkpoints(clips, tmp_path)
    monkeypatch.setattr(sig, "eligible_clips", lambda per_class: (clips, {c["clip_id"]: None for c in clips},
                                                                  {"no_pose": 0, "no_hold": 0, "error": 0}))
    monkeypatch.setattr(sig, "available_seeds", lambda name: [0, 1] if name in ("frames", "stage") else [])
    monkeypatch.setattr(sig, "get_model",
                        lambda name, seed=0, device=None: ToyModel({**W, "raise": W["raise"] * (1 + seed)}))
    monkeypatch.setattr(S, "make_case", lambda clip, inputs, res, rng: toy_cases([clip])[0])
    args = Namespace(models=["frames", "stage"], seeds=None, strategies=["freeze"], per_class=0, n_boot=200,
                     repeats=3, feat_repeats=2, feat_boot=100, shap_repeats=3, batch=16, device=None,
                     features=features, out_dir=tmp_path / "sig", fig_dir=tmp_path / "fig", recompute=False)
    sig.analyse(args)
    out = tmp_path / "sig"
    groups = pd.read_csv(out / "stage_model_importance.csv", dtype={"seed": str})
    mean = groups[groups.seed == "mean"].set_index(["how", "group"])
    assert set(mean.index) == {(h, g) for h in ("permute", "absent") for g in sig.GROUPS}
    per_seed = groups[groups.seed != "mean"].groupby(["how", "group"])["delta"].mean()
    np.testing.assert_allclose(mean.loc[per_seed.index, "delta"], per_seed, atol=1e-6)
    assert (mean.n_seeds == 2).all() and (mean.ci_low <= mean.delta + 1e-9).all()
    shap = pd.read_csv(out / "shapley.csv", dtype={"seed": str})
    st = shap[shap.model == "stage"]
    assert set(st.stage) == set(sig.GROUPS) and set(st.strategy) == {"permute", "absent"}
    assert {"0", "1", "mean"} <= set(shap[shap.model == "frames"].seed)
    feats = pd.read_csv(out / "feature_importance.csv", dtype={"seed": str})
    assert (feats.seed == "mean").any() and "samples" not in feats.columns
    summary = json.loads((out / "summary.json").read_text())
    assert summary["_info"]["source"] == "sequence_models_mean" and summary["drinking"]["key_stage"] == "hold"
    assert summary["drinking"]["rhythm"]["delta"] > 0
    assert summary["drinking"]["control_dropped"] == ["exhale"]           # exhale in 8 of 12 clips per class < 10
    md = (out / "significance.md").read_text()
    assert "повтори жесту" in md and "32 коаліції" in md and "Допоміжний режим" in md
    assert "пиття: видих" in md and "не застосовано, n = 16" in md
    delta = pd.read_csv(out / "delta_auc.csv")
    assert {"n_clean", "vs_control", "stage_overlap", "clean_frac"} <= set(delta.columns)

    args.models, args.out_dir = ["stage"], tmp_path / "sig_stage"
    sig.analyse(args)
    summary = json.loads((tmp_path / "sig_stage" / "summary.json").read_text())
    assert summary["_info"]["source"] == "stage_model_permute"
    groups = pd.read_csv(tmp_path / "sig_stage" / "stage_model_importance.csv", dtype={"seed": str})
    row = groups[(groups.seed == "mean") & (groups.how == "permute") & (groups.pair == "drinking")
                 & (groups.group == summary["drinking"]["top_stage"])]
    assert summary["drinking"]["delta"] == pytest.approx(float(row.delta.iloc[0]), abs=1e-6)
