"""Stage significance analysis (DESIGN §8) for every available model and seed.

Kinetics TEST clips whose StageResult has >= 1 hold. Sequence models (frames, stgcn, r2plus1d): logits with each
stage hidden (freeze / neutral / drop) and a matched random-window control on valid steps, ΔAUC per pair
smoking-vs-X with paired bootstrap CI (stage vs control only on clips whose control lies wholly in rest), exact
Shapley values over the 4 stages (freeze, 16 coalitions); the average over all sequence models and seeds ("all")
gives the key stage. Stage model: grouped permutation importance per pair over the 4 stages + rhythm (primary:
permute, 50 repeats; secondary: absent = NaN, out of the training distribution), single-feature permutation
importance and exact Shapley over the 5 groups (32 coalitions; permute and absent). Seed means (seed "mean") come
from one joint bootstrap with resamples shared by the seeds. Bootstraps resample YouTube videos (clusters).
Kendall tau stability of the rankings across strategies, seeds and methods.
Outputs in outputs/results/significance/: delta_auc.csv, shapley.csv, stage_model_importance.csv,
feature_importance.csv, stability.csv, summary.json, significance.md, logits_<model>_seed<k>.npz (cached logits,
reused only while their fingerprint matches); figure outputs/results/figures/significance_delta_auc.png.

    python scripts/significance.py
    python scripts/significance.py --models stgcn stage --per-class 20 --n-boot 500     # quick look
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from smokestage import config  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from smokestage import common, pose, stages  # noqa: E402
from smokestage import significance as S  # noqa: E402
from smokestage.features import FEATURE_GROUPS, FEATURE_UA, FEATURES_CSV, GROUP_UA, GROUPS  # noqa: E402
from smokestage.models import SEQUENCE_MODELS, available_seeds, checkpoint_file, get_model  # noqa: E402
from smokestage.report_plots import fmt, fmt_ci, plot_delta_heatmap  # noqa: E402
from smokestage.stage_model import StageClipModel, feature_frame, group_columns  # noqa: E402

PAIRS = config.LOOKALIKES
OUT_DIR = config.RESULTS / "significance"
PRIMARY = "freeze"
STAGE_PRIMARY = "permute"
STAGE_MODES = ["permute", "absent"]
MEAN = "mean"          # seed value of the rows averaged over a model's seeds (joint bootstrap)
CACHE_VERSION = 2      # bump when the step masks or conditions change
NAME_UA = {"freeze": "заморожування", "neutral": "нейтральне", "drop": "вилучення", "delta_auc": "ΔAUC",
           "shapley": "Шеплі", "permute": "перестановка", "absent": "NaN (стадії немає)",
           "strategy": "стратегії приховування", "seed": "сіди", "method": "ΔAUC проти Шеплі",
           "how": "модель стадій: перестановка проти NaN",
           "frames": "кадри + трансформер", "stgcn": "ST-GCN", "r2plus1d": "R(2+1)D-18", "stage": "модель стадій"}


def ua(name) -> str:
    return NAME_UA.get(str(name), str(name))


def clip_rng(clip_id: str, seed: int) -> np.random.Generator:
    return np.random.default_rng([config.SEED, seed, zlib.crc32(clip_id.encode())])


def eligible_clips(per_class: int) -> tuple[list[dict], dict, dict]:
    """Kinetics test clips with a pose cache and >= 1 hold; their StageResults; skip counts."""
    clips, results, skipped = [], {}, {"no_pose": 0, "no_hold": 0, "error": 0}
    taken: dict[str, int] = {}
    for c in common.load_clips(("test",), "kinetics"):
        if per_class and taken.get(c["label"], 0) >= per_class:
            continue
        path = pose.pose_path(c["clip_id"], c["dataset"])
        if not path.exists():
            skipped["no_pose"] += 1
            continue
        try:
            _, res = stages.analyze_pose(pose.load_pose(path))
        except Exception as e:  # report and continue: one bad cache must not stop the analysis
            skipped["error"] += 1
            print(f"  stage analysis failed for {c['clip_id']}: {e}")
            continue
        if not res.cycles:
            skipped["no_hold"] += 1
            continue
        clips.append(c)
        results[c["clip_id"]] = res
        taken[c["label"]] = taken.get(c["label"], 0) + 1
    return clips, results, skipped


def conditions(strategies: list[str]) -> list[tuple[str, frozenset]]:
    out = []
    for st in strategies:
        conds = S.single_conditions() + (S.coalition_conditions() if st == PRIMARY else [])
        out += [(st, h) for h in dict.fromkeys(conds) if h]
    return out


PER_CLIP = ["labels", "control_overlap", "control_stage_overlap", "control_clean"]   # [N, ...] arrays of a run


def cache_fingerprint(name: str, seed: int) -> dict:
    """What the cached logits depend on besides the clips: checkpoint file, stage parameters, mask code version."""
    ckpt = checkpoint_file(name, seed)
    st = ckpt.stat() if ckpt.exists() else None
    params = json.dumps(stages.DEFAULT_PARAMS.to_dict(), sort_keys=True)
    return {"version": CACHE_VERSION, "checkpoint": str(ckpt), "mtime_ns": st.st_mtime_ns if st else None,
            "size": st.st_size if st else None, "stage_params": hashlib.sha256(params.encode()).hexdigest()}


def has_inputs(model, clip: dict) -> bool:
    try:
        model.load_inputs(clip)
    except (OSError, KeyError, ValueError):
        return False
    return True


def cached_run(cache: Path, fp: dict, keys: list[str], clips: list[dict], strategies: list[str], model_fn):
    """The cached run restricted to `clips`, or None when it is stale: other fingerprint, missing strategies or
    conditions, clips never tried, or a clip without inputs at the time whose inputs exist now."""
    z = np.load(cache, allow_pickle=False)
    stored = json.loads(str(z["fingerprint"])) if "fingerprint" in z.files else {}
    if {k: stored.get(k) for k in fp} != fp or not set(strategies) <= set(stored.get("strategies", [])):
        return None
    if not set(keys) <= set(z.files) or not set(PER_CLIP) <= set(z.files):
        return None
    no_inputs = set(z["no_inputs"])
    if not set(z["clip_ids"]) | no_inputs >= {c["clip_id"] for c in clips}:
        return None
    retry = [c for c in clips if c["clip_id"] in no_inputs]
    if retry and any(has_inputs(model_fn(), c) for c in retry):
        return None
    pos = {c: i for i, c in enumerate(z["clip_ids"])}
    take = [pos[c["clip_id"]] for c in clips if c["clip_id"] in pos]
    return {"clip_ids": z["clip_ids"][take], **{k: z[k][take] for k in PER_CLIP},
            "logits": {k: z[k][take] for k in keys}}


def run_sequence_model(name: str, seed: int, clips: list[dict], results: dict, args) -> dict | None:
    """{"clip_ids", "labels", per-clip control stats, "logits": {condition key: [N, 9]}}, cached in
    logits_<name>_seed<k>.npz together with a fingerprint (checkpoint, stage parameters, strategies, clips)."""
    cache = args.out_dir / f"logits_{name}_seed{seed}.npz"
    conds = conditions(args.strategies)
    keys = ["full"] + [S.condition_key(st, h) for st, h in conds]
    fp = cache_fingerprint(name, seed)
    loaded = []

    def model_fn():
        if not loaded:
            loaded.append(get_model(name, seed=seed, device=args.device))
        return loaded[0]

    if cache.exists() and not args.recompute:
        data = cached_run(cache, fp, keys, clips, args.strategies, model_fn)
        if data is not None:
            print(f"  {name} seed {seed}: cached logits for {len(data['clip_ids'])} clips")
            return data
        print(f"  {name} seed {seed}: cache is stale, recomputing")
    model = model_fn()
    cases, missing = [], []
    for c in clips:
        try:
            inputs = model.load_inputs(c)
        except (OSError, KeyError, ValueError) as e:
            missing.append(c["clip_id"])
            if len(missing) <= 3:
                print(f"  {name}: no inputs for {c['clip_id']} ({type(e).__name__}: {e})")
            continue
        cases.append(S.make_case(c, inputs, results[c["clip_id"]], clip_rng(c["clip_id"], seed)))
    if not cases:
        print(f"  {name} seed {seed}: no clips with inputs, skipped")
        return None
    t0 = time.time()
    full = S.batched_logits(model.predict_logits, [c.inputs for c in cases], args.batch)
    logits = {"full": full}
    for st in args.strategies:
        hidden = [h for s, h in conds if s == st]
        out = S.condition_logits(model.predict_logits, cases, S.sequence_hider(model, st), hidden, args.batch, full)
        logits.update({S.condition_key(st, h): v for h, v in out.items() if h})
    print(f"  {name} seed {seed}: {len(cases)} clips ({len(missing)} without inputs), {len(logits)} conditions, "
          f"{time.time() - t0:.0f} s")
    data = {"clip_ids": np.array([c.clip_id for c in cases]), "labels": np.array([c.label for c in cases]),
            "control_overlap": np.stack([S.control_overlap(c.masks) for c in cases]),
            "control_stage_overlap": np.stack([S.control_stage_overlap(c.masks) for c in cases]),
            "control_clean": np.stack([S.control_clean(c.masks) for c in cases]), "logits": logits}
    fp["strategies"] = sorted(args.strategies)
    np.savez_compressed(cache, fingerprint=np.array(json.dumps(fp)), clip_ids=data["clip_ids"],
                        no_inputs=np.array(missing, str), **{k: data[k] for k in PER_CLIP}, **logits)
    return data


def pair_rng(pair: str, salt: int = 0) -> np.random.Generator:
    return np.random.default_rng([config.SEED, config.CLASSES.index(pair), salt])


def clip_clusters(clips: list[dict]) -> dict:
    """{clip_id: bootstrap cluster} (YouTube video, else the clip itself)."""
    ids = [c["clip_id"] for c in clips]
    return dict(zip(ids, S.cluster_ids(ids, [c.get("youtube_id") for c in clips])))


def pair_clusters(clip_ids, idx: np.ndarray, clusters: dict | None) -> np.ndarray | None:
    """Bootstrap clusters of the pair rows (None: every clip is its own cluster)."""
    if clusters is None:
        return None
    return np.array([clusters.get(c, f"clip:{c}") for c in np.asarray(clip_ids)[idx]])


def _nanmean(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(x.mean()) if len(x) else float("nan")


def delta_rows(model: str, seed, data_list: list[dict], strategies: list[str], n_boot: int,
               weights: list[float] | None = None, clusters: dict | None = None) -> list[dict]:
    """ΔAUC rows for one model/seed (one data dict) or the weighted average over several on their common clips.

    Stage rows carry vs_control (only clips whose control lies wholly in rest, S.delta_auc) and n_clean; control rows
    carry the control's mean share on the gesture (control_overlap) and on the matched stage (stage_overlap) over the
    clips that have the stage, and the share of those clips with a clean control (clean_frac).
    """
    rows = []
    labels = data_list[0]["labels"]
    for pair in PAIRS:
        idx, y = S.pair_rows(labels, pair)
        if y.min() == y.max():
            continue
        boot = S.bootstrap_counts(y, n_boot, pair_rng(pair), pair_clusters(data_list[0]["clip_ids"], idx, clusters))
        full = [S.pair_margin(d["logits"]["full"][idx], pair) for d in data_list]
        for st in strategies:
            for k, stage in enumerate(S.STAGES4):
                key = S.condition_key(st, frozenset({stage}))
                ckey = S.condition_key(st, frozenset({f"control_{stage}"}))
                masked = [S.pair_margin(d["logits"][key][idx], pair) for d in data_list]
                ctrl = [S.pair_margin(d["logits"][ckey][idx], pair) for d in data_list]
                clean = [d["control_clean"][idx, k] for d in data_list]
                cover = float(np.mean([np.any(d["logits"][key][idx] != d["logits"]["full"][idx], axis=1).mean()
                                       for d in data_list]))
                base = {"model": model, "seed": seed, "pair": pair, "strategy": st}
                rows.append({**base, "stage": stage, **S.delta_auc(full, masked, y, boot, ctrl, weights, clean),
                             "changed_frac": cover})
                present = [np.isfinite(d["control_overlap"][idx, k]) for d in data_list]
                rows.append({**base, "stage": f"control_{stage}", **S.delta_auc(full, ctrl, y, boot, None, weights),
                             "control_overlap": float(np.mean([_nanmean(d["control_overlap"][idx, k])
                                                               for d in data_list])),
                             "stage_overlap": float(np.mean([_nanmean(d["control_stage_overlap"][idx, k])
                                                             for d in data_list])),
                             "clean_frac": float(np.mean([c[p].mean() if p.any() else np.nan
                                                          for c, p in zip(clean, present)]))})
    return rows


def shapley_rows(model: str, seed, data: dict, strategy: str, n_boot: int, players: list[str] = S.STAGES4,
                 clusters: dict | None = None) -> tuple[list[dict], float]:
    """Shapley summary rows per pair over `players` (2**n coalition logits in data["logits"]) and the largest
    efficiency error."""
    V = np.stack([data["logits"][S.condition_key(strategy, S.coalition_hidden(b, players))]
                  for b in range(2 ** len(players))], axis=-1)
    phi = S.shapley_values(V)                                   # [N, 9, players]
    eff = float(np.abs(phi.sum(-1) - (V[..., -1] - V[..., 0])).max())
    rows = []
    for pair in PAIRS:
        idx, y = S.pair_rows(data["labels"], pair)
        if y.min() == y.max():
            continue
        pm = phi[idx, S.SMOKING] - phi[idx, config.CLASSES.index(pair)]
        boot = S.bootstrap_counts(y, n_boot, pair_rng(pair, 1), pair_clusters(data["clip_ids"], idx, clusters))
        for r in S.shapley_summary(pm, y, boot, players):
            rows.append({"model": model, "seed": seed, "strategy": strategy, "pair": pair, **r,
                         "n": int((y == 1).sum() if r["subset"] == "pos" else (y == 0).sum() if r["subset"] == "neg"
                                  else len(y))})
    return rows, eff


def common_data(datas: list[dict]) -> list[dict]:
    """Restrict several runs to their common clips (same order)."""
    ids = set(datas[0]["clip_ids"])
    for d in datas[1:]:
        ids &= set(d["clip_ids"])
    order = [c for c in datas[0]["clip_ids"] if c in ids]
    out = []
    for d in datas:
        pos = {c: i for i, c in enumerate(d["clip_ids"])}
        take = [pos[c] for c in order]
        out.append({**{k: v[take] for k, v in d.items() if k != "logits"},
                    "logits": {k: v[take] for k, v in d["logits"].items()}})
    return out


def seed_mean_data(datas: list[dict]) -> dict:
    """One run whose logits are the mean of several seeds' runs on their common clips; Shapley values and pair
    margins are linear in the logits, so its rows are the seed means inside one bootstrap."""
    runs = common_data(datas)
    keys = set.intersection(*(set(d["logits"]) for d in runs))
    return {**runs[0], "logits": {k: np.mean([d["logits"][k] for d in runs], axis=0) for k in keys}}


def seed_mean(rows: list[dict], keys: list[str]) -> list[dict]:
    """Rows averaged over seeds per `keys` (seed "mean"): AUCs and ΔAUC averaged, CI from the averaged bootstrap
    "samples" (the seeds share their resamples, so this is one joint bootstrap of the seed-mean ΔAUC)."""
    by_key: dict[tuple, list[dict]] = {}
    for r in rows:
        if r["seed"] != MEAN:
            by_key.setdefault(tuple(r[k] for k in keys), []).append(r)
    out = []
    for key, rs in by_key.items():
        samples = np.mean([r["samples"] for r in rs], axis=0)
        lo, hi = S.ci(samples)
        means = {k: float(np.mean([r[k] for r in rs])) for k in ("auc_full", "auc_hidden", "delta", "repeat_std")}
        out.append({**dict(zip(keys, key)), "seed": MEAN, **means,
                    "ci_low": lo, "ci_high": hi, "n_pos": rs[0]["n_pos"], "n_neg": rs[0]["n_neg"], "n_seeds": len(rs),
                    "samples": samples})
    return out


def stage_model_analysis(seed: int, clips: list[dict], args, clusters: dict | None = None) -> tuple[list, list, dict]:
    """(group importance rows, feature importance rows, coalition run) for the stage model of one seed.

    Importance rows keep their bootstrap "samples" (resamples shared by all seeds) for seed_mean. The run holds
    the coalition logits over the 5 groups (4 stages + rhythm) for both hiding modes (permute, absent).
    """
    model = StageClipModel(seed=seed, features_csv=args.features)
    table = pd.read_csv(args.features, dtype={"clip_id": str}).set_index("clip_id")
    ids = [c["clip_id"] for c in clips if c["clip_id"] in table.index]
    labels = np.array([c["label"] for c in clips if c["clip_id"] in table.index])
    X = feature_frame(table.loc[ids].reset_index(drop=True), model.model.features)
    predict = model.model.predict_logits
    groups_rows, feat_rows = [], []
    group_sets = {g: group_columns([g], model.model.features) for g in GROUPS}
    feat_sets = {f: [f] for f in model.model.features}
    for pair in PAIRS:
        idx, y = S.pair_rows(labels, pair)
        if y.min() == y.max():
            continue
        Xp = X.iloc[idx].reset_index(drop=True)
        cl = pair_clusters(ids, idx, clusters)
        boot = S.bootstrap_counts(y, args.n_boot, pair_rng(pair, 2), cl)
        fboot = S.bootstrap_counts(y, args.feat_boot, pair_rng(pair, 3), cl)
        rng = pair_rng(pair, 100 + seed)
        for how in STAGE_MODES:
            for r in S.permutation_importance(predict, Xp, y, pair, group_sets, boot, rng, how, args.repeats):
                groups_rows.append({"model": "stage", "seed": seed, "pair": pair, "group": r.pop("name"), **r})
        for r in S.permutation_importance(predict, Xp, y, pair, feat_sets, fboot, rng, "permute", args.feat_repeats):
            name = r.pop("name")
            feat_rows.append({"model": "stage", "seed": seed, "pair": pair, "feature": name,
                              "group": FEATURE_GROUPS[name], **r})
    logits = {}
    for how in STAGE_MODES:
        cond = S.tabular_coalition_logits(predict, X, group_sets, how, np.random.default_rng([config.SEED, 4]),
                                          args.shap_repeats)
        logits.update({S.condition_key(how, h): v for h, v in cond.items()})
    print(f"  stage seed {seed}: {len(ids)} clips")
    return groups_rows, feat_rows, {"clip_ids": np.array(ids), "labels": labels, "logits": logits}


def _not_mean(df: pd.DataFrame) -> pd.DataFrame:
    return df[df.seed.astype(str) != MEAN] if len(df) else df


def _seed_means(df: pd.DataFrame, **match) -> pd.DataFrame:
    """Seed-mean rows (joint bootstrap) of a stage-model or Shapley table, optionally filtered by column values."""
    if not len(df):
        return df
    sel = df.seed.astype(str) == MEAN
    for col, val in match.items():
        sel &= df[col] == val
    return df[sel]


def stability(delta: pd.DataFrame, shap: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    """Kendall tau of stage rankings (stage model: the 5 groups): across strategies / hiding modes and seeds, and
    ΔAUC vs Shapley ("method")."""
    parts = []
    shap = _not_mean(shap)
    diff = shap[shap.subset == "diff"].rename(columns={"mean": "delta"}) if len(shap) else pd.DataFrame()
    cols = ["model", "seed", "pair", "stage", "delta"]
    if len(delta):
        per_model = delta[delta.stage.isin(S.STAGES4) & (delta.model != "all")]
        parts.append(S.rank_stability(per_model, "strategy", ["model", "seed", "pair"]))
        if per_model.seed.nunique() > 1:
            parts.append(S.rank_stability(per_model, "seed", ["model", "strategy", "pair"]))
        seq_shap = diff[diff.model != "stage"] if len(diff) else diff
        if len(seq_shap):
            a = per_model[per_model.strategy == PRIMARY][cols].assign(method="delta_auc")
            parts.append(S.rank_stability(pd.concat([a, seq_shap[cols].assign(method="shapley")]), "method",
                                          ["model", "seed", "pair"]))
    groups = _not_mean(groups)
    if len(groups):
        g = groups[groups.group.isin(GROUPS)].rename(columns={"group": "stage"})
        parts.append(S.rank_stability(g, "how", ["model", "seed", "pair"]))
        if g.seed.nunique() > 1:
            parts.append(S.rank_stability(g[g.how == STAGE_PRIMARY], "seed", ["model", "pair"]))
        stage_shap = diff[diff.model == "stage"] if len(diff) else diff
        for how in STAGE_MODES:
            sh = stage_shap[stage_shap.strategy == how] if len(stage_shap) else stage_shap
            if len(sh):
                a = g[g.how == how][cols].assign(method="delta_auc")
                parts.append(S.rank_stability(pd.concat([a, sh[cols].assign(method="shapley")]), "method",
                                              ["model", "seed", "pair"]))
    parts = [p for p in parts if len(p)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def pair_summary(delta: pd.DataFrame, groups: pd.DataFrame, feats: pd.DataFrame) -> tuple[dict, str]:
    """Key stage per pair: average over sequence models (freeze) if present, else the stage model (grouped
    permutation, seed mean from one joint bootstrap). key_feature and the rhythm (repetitions) group always come
    from the stage model's seed mean."""
    gm = _seed_means(groups, how=STAGE_PRIMARY)
    if len(delta) and (delta.model == "all").any():
        src, base = "sequence_models_mean", delta[(delta.model == "all") & (delta.strategy == PRIMARY)]
        table = {p: {r.stage: r._asdict() for r in base[base.pair == p].itertuples(index=False)} for p in PAIRS}
    elif len(gm):
        src = "stage_model_permute"
        table = {p: {r.group: r._asdict() for r in gm[gm.pair == p].itertuples(index=False)} for p in PAIRS}
    else:
        return {}, "none"
    out = {}
    fmean = _seed_means(feats)
    for p in PAIRS:
        rows = {s: r for s, r in table.get(p, {}).items() if s in S.STAGES4}
        if not rows:
            continue
        key = S.key_stage(rows)
        top = key or max(rows, key=lambda s: rows[s]["delta"])
        f = fmean[fmean.pair == p].sort_values("delta", ascending=False) if len(fmean) else fmean
        rh = gm[(gm.pair == p) & (gm.group == "rhythm")] if len(gm) else gm
        out[p] = {"pair_ua": config.CLASS_UA[p], "key_stage": key,
                  "key_stage_ua": config.STAGE_UA[key] if key else None,
                  "delta": float(rows[top]["delta"]), "ci": [float(rows[top]["ci_low"]), float(rows[top]["ci_high"])],
                  "top_stage": top,
                  "control_dropped": [s for s, r in rows.items()
                                      if src == "sequence_models_mean" and not S.control_checked(r)],
                  "key_feature": f.feature.iloc[0] if len(f) and f.ci_low.iloc[0] > 0 else None,
                  "top_feature": f.feature.iloc[0] if len(f) else None,
                  "top_feature_delta": float(f.delta.iloc[0]) if len(f) else None,
                  "rhythm": ({"delta": float(rh.delta.iloc[0]), "ci": [float(rh.ci_low.iloc[0]),
                                                                       float(rh.ci_high.iloc[0])]}
                             if len(rh) else None),
                  "stages": {s: {"delta": float(r["delta"]), "ci": [float(r["ci_low"]), float(r["ci_high"])]}
                             for s, r in rows.items()}}
    return out, src


def _group_table(gm: pd.DataFrame) -> list[str]:
    L = ["| Куріння проти … | " + " | ".join(GROUP_UA[g] for g in GROUPS) + " |", "|---" * (len(GROUPS) + 1) + "|"]
    for p in PAIRS:
        g = gm[gm.pair == p].set_index("group")
        if len(g):
            L.append(f"| {config.CLASS_UA[p]} | " + " | ".join(
                fmt_ci(g.loc[k, "delta"], g.loc[k, "ci_low"], g.loc[k, "ci_high"]) if k in g.index else "—"
                for k in GROUPS) + " |")
    return L + [""]


def markdown(summary: dict, src: str, delta: pd.DataFrame, shap: pd.DataFrame, groups: pd.DataFrame,
             feats: pd.DataFrame, stab: pd.DataFrame, info: dict) -> str:
    stage_cols = [config.STAGE_UA[s] for s in S.STAGES4]
    L = ["# Значущість стадій жесту «рука до рота»", ""]
    L += [f"Тестові кліпи Kinetics з принаймні однією затримкою руки біля рота: {info['n_clips']} "
          f"(пропущено: без пози {info['skipped']['no_pose']}, без затримки {info['skipped']['no_hold']}). "
          f"Моделі: {', '.join(info['models']) or 'немає'}. Бутстреп: {info['n_boot']} повторів; кліпи одного "
          "відео YouTube (сусідні або перекриті відрізки) вибираються лише разом.", ""]
    if not summary:
        return "\n".join(L + ["Немає результатів: жодна модель не має чекпойнта або прогнозів.", ""])
    seq = src == "sequence_models_mean"
    what = ("середнє ΔAUC за всіма послідовнісними моделями та сідами, стратегія «заморожування»" if seq else
            "модель стадій: ознаки стадії спільно переставлено між кліпами пари, середнє за сідами")
    rhythm = any(s.get("rhythm") for s in summary.values())
    L += ["## Головна таблиця", "",
          f"Клітинка — ΔAUC = AUC(усе видно) − AUC(стадію приховано) для пари «куріння проти …» ({what}); "
          "у дужках 95 % бутстреп-ДІ. **Жирним** — ключова стадія: найбільше ΔAUC серед стадій, у яких нижня межа "
          "ДІ > 0" + (" і ΔAUC більше, ніж для випадкового вікна такої ж довжини в спокої (порівняння лише на "
                      f"кліпах, де це вікно повністю вміщується в спокій; якщо таких кліпів менше {S.MIN_CLEAN} "
                      "в будь-якому з двох класів, цю умову не застосовано)" if seq else "")
          + ". «—» у колонці ключової стадії: жодна стадія не пройшла цей критерій."
          + (" Колонка «повтори жесту» — модель стадій: кількість циклів, їх частота та інтервал між ними "
             "переставлено між кліпами (середнє за сідами)." if rhythm else ""), ""]
    extra = ["Повтори жесту (модель стадій)"] if rhythm else []
    head = stage_cols + extra + ["Ключова стадія", "Найвагоміша ознака"]
    L.append("| Куріння проти … | " + " | ".join(head) + " |")
    L.append("|---" * (len(head) + 1) + "|")
    for p in PAIRS:
        if p not in summary:
            continue
        s = summary[p]
        cells = []
        for st in S.STAGES4:
            r = s["stages"].get(st)
            txt = fmt_ci(r["delta"], *r["ci"]) if r else "—"
            cells.append(f"**{txt}**" if st == s["key_stage"] else txt)
        if rhythm:
            cells.append(fmt_ci(s["rhythm"]["delta"], *s["rhythm"]["ci"]) if s.get("rhythm") else "—")
        feat = s["key_feature"] or s["top_feature"]
        feat_txt = (FEATURE_UA.get(feat, feat) + ("" if s["key_feature"] else " (ДІ перетинає 0)")) if feat else "—"
        L.append(f"| {s['pair_ua']} | " + " | ".join(cells) + f" | {s['key_stage_ua'] or '—'} | {feat_txt} |")
    L.append("")
    dropped = [f"{s['pair_ua']}: {', '.join(config.STAGE_UA[x] for x in s['control_dropped'])}"
               for s in summary.values() if s.get("control_dropped")]
    if dropped:
        L += ["Умову «більше, ніж для випадкового вікна» не застосовано (замало кліпів, де контрольне вікно "
              "повністю вміщується в спокій) — " + "; ".join(dropped) + ".", ""]

    seq_rows = delta[(delta.model != "all") & delta.stage.isin(S.STAGES4)] if len(delta) else delta
    if len(seq_rows):
        L += ["## ΔAUC за моделями та стратегіями приховування", "",
              "Середнє за сідами; стратегії: заморожування (повтор останнього видимого кроку), нейтральне "
              "(«нічого не видно»), вилучення кроків.", ""]
        agg = seq_rows.groupby(["model", "strategy", "pair", "stage"], as_index=False)["delta"].mean()
        L.append("| Модель | Стратегія | Куріння проти … | " + " | ".join(stage_cols) + " |")
        L.append("|---" * (len(stage_cols) + 3) + "|")
        for (m, st), g in agg.groupby(["model", "strategy"], sort=True):
            for p in PAIRS:
                gp = g[g.pair == p].set_index("stage")["delta"]
                if len(gp):
                    L.append(f"| {ua(m)} | {ua(st)} | {config.CLASS_UA[p]} | " +
                             " | ".join(fmt(gp.get(s, np.nan)) for s in S.STAGES4) + " |")
        L.append("")
        pooled = delta[(delta.model == "all") & (delta.strategy == PRIMARY)]
        ctrl = pooled[pooled.stage.str.startswith("control_")]
        if len(ctrl):
            by = ctrl.groupby("stage")[["control_overlap", "stage_overlap", "clean_frac"]].mean()

            def shares(col: str) -> str:
                return ", ".join(f"{config.STAGE_UA[s]} — {fmt(100 * by[col].get(f'control_{s}', np.nan), 0)} %"
                                 for s in S.STAGES4)
            L += ["### Контроль: приховано випадкове вікно такої ж довжини (у спокої, де можливо)", "",
                  "Вікно ставиться лише на справжні кроки входу (не на доповнення нулями). Частка кроків вікна на "
                  f"жесті: {shares('control_overlap')}; на самій перевірюваній стадії: {shares('stage_overlap')}. "
                  f"Частка кліпів, де вікно повністю вміщується в спокій (чистий контроль): {shares('clean_frac')}.",
                  "", "ΔAUC при прихованому контрольному вікні:", "",
                  "| Куріння проти … | " + " | ".join(stage_cols) + " |", "|---" * (len(stage_cols) + 1) + "|"]
            for p in PAIRS:
                g = ctrl[ctrl.pair == p].set_index("stage")
                if len(g):
                    L.append(f"| {config.CLASS_UA[p]} | " + " | ".join(
                        fmt_ci(g.loc[f'control_{s}', 'delta'], g.loc[f'control_{s}', 'ci_low'],
                               g.loc[f'control_{s}', 'ci_high']) if f"control_{s}" in g.index else "—"
                        for s in S.STAGES4) + " |")
            L += ["", "Перевага стадії над контролем, AUC(контроль приховано) − AUC(стадію приховано), лише на "
                  "кліпах із чистим контролем (у дужках ДІ; n — кількість таких кліпів у парі):", "",
                  "| Куріння проти … | " + " | ".join(stage_cols) + " |", "|---" * (len(stage_cols) + 1) + "|"]
            st_rows = pooled[pooled.stage.isin(S.STAGES4)]
            for p in PAIRS:
                g = st_rows[st_rows.pair == p].set_index("stage")
                if len(g):
                    cells = []
                    for s in S.STAGES4:
                        if s not in g.index:
                            cells.append("—")
                            continue
                        r = g.loc[s]
                        n = f"n = {int(r['n_clean'])}"
                        cells.append(f"{fmt_ci(r['vs_control'], r['vs_control_low'], r['vs_control_high'])}, {n}"
                                     if S.control_checked(r.to_dict()) else f"не застосовано, {n}")
                    L.append(f"| {config.CLASS_UA[p]} | " + " | ".join(cells) + " |")
            L.append("")

    shap_mean = _seed_means(shap, subset="diff")
    if len(shap_mean):
        d = shap_mean[(shap_mean.model != "stage") | (shap_mean.strategy == STAGE_PRIMARY)]
        L += ["## Точні значення Шеплі", "",
              "Внесок стадії в різницю логітів «куріння − схожа дія»: середнє на кліпах куріння мінус середнє на "
              "кліпах схожої дії (більше = стадія сильніше розводить класи); середнє за сідами з одним бутстрепом. "
              "Послідовнісні моделі: 4 стадії, 16 коаліцій, заморожування. Модель стадій: 5 гравців (4 стадії й "
              "повтори жесту), 32 коаліції; приховані групи ознак беруть значення випадкового іншого кліпу "
              f"(середнє за {info.get('shap_repeats', '—')} повторами).", "",
              "| Модель | Куріння проти … | " + " | ".join(GROUP_UA[g] for g in GROUPS) + " |",
              "|---" * (len(GROUPS) + 2) + "|"]
        for m, g in d.groupby("model", sort=True):
            for p in PAIRS:
                gp = g[g.pair == p].set_index("stage")
                if len(gp):
                    L.append(f"| {ua(m)} | {config.CLASS_UA[p]} | " + " | ".join(
                        fmt_ci(gp.loc[s, "mean"], gp.loc[s, "ci_low"], gp.loc[s, "ci_high"], 2) if s in gp.index
                        else "—" for s in GROUPS) + " |")
        L.append("")

    if len(groups):
        L += ["## Модель стадій: групова перестановочна важливість", "",
              "ΔAUC пари, коли ознаки групи спільно переставлено між кліпами пари (основний режим); середнє за "
              "сідами, ДІ — один бутстреп зі спільними для сідів вибірками. Повтори жесту — кількість циклів, "
              "їх частота та інтервал між початками затримок (тривалості затримок належать до групи «затримка»).",
              ""] + _group_table(_seed_means(groups, how=STAGE_PRIMARY))
        L += ["Допоміжний режим: ознаки групи замінено на NaN, як у кліпі без цієї стадії. Для затримки такий "
              "рядок поза навчальним розподілом (без затримки не буває циклів), тому ці числа лише для порівняння.",
              ""]
        L += _group_table(_seed_means(groups, how="absent"))
    fm = _seed_means(feats)
    if len(fm):
        L += ["## Модель стадій: три найвагоміші ознаки для кожної пари", "",
              "| Куріння проти … | 1 | 2 | 3 |", "|---|---|---|---|"]
        for p in PAIRS:
            top = fm[fm.pair == p].sort_values("delta", ascending=False).head(3)
            if len(top):
                L.append(f"| {config.CLASS_UA[p]} | " + " | ".join(
                    f"{FEATURE_UA[r.feature]}: {fmt_ci(r.delta, r.ci_low, r.ci_high)}" for r in top.itertuples())
                    + " |")
        L.append("")
    if len(stab):
        s = stab.groupby(["kind", "a", "b"], as_index=False)["tau"].agg(["mean", "count"])
        L += ["## Стійкість рангів стадій (τ Кендалла)", "",
              "Середнє τ між рангами стадій (для моделі стадій — і повторів жесту) за ΔAUC (1 = однаковий порядок).",
              "", "| Що порівнюємо | A | B | τ (середнє) | Кількість порівнянь |", "|---|---|---|---|---|"]
        for r in s.itertuples():
            L.append(f"| {ua(r.kind)} | {ua(r.a)} | {ua(r.b)} | {fmt(r.mean, 2)} | {r.count} |")
        L.append("")
    return "\n".join(L)


def heatmap(summary: dict, src: str, fig_dir: Path) -> Path | None:
    pairs = [p for p in PAIRS if p in summary]
    if not pairs:
        return None
    cell = {"delta": np.nan, "ci": [np.nan, np.nan]}
    rows = [[summary[p]["stages"].get(s, cell) for s in S.STAGES4] for p in pairs]
    delta = np.array([[c["delta"] for c in r] for r in rows], dtype=float)
    lo = np.array([[c["ci"][0] for c in r] for r in rows], dtype=float)
    hi = np.array([[c["ci"][1] for c in r] for r in rows], dtype=float)
    marked = [S.STAGES4.index(summary[p]["key_stage"]) if summary[p]["key_stage"] else None for p in pairs]
    title = ("ΔAUC «куріння проти …» при прихованій стадії (середнє моделей)" if src == "sequence_models_mean"
             else "ΔAUC «куріння проти …»: модель стадій, ознаки стадії переставлено")
    return plot_delta_heatmap(delta, lo, hi, [config.CLASS_UA[p] for p in pairs],
                              [config.STAGE_UA[s] for s in S.STAGES4], fig_dir / "significance_delta_auc.png", title,
                              marked)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=SEQUENCE_MODELS + ["stage"])
    ap.add_argument("--seeds", nargs="+", type=int, default=None, help="default: every seed with a checkpoint")
    ap.add_argument("--strategies", nargs="+", default=S.STRATEGIES)
    ap.add_argument("--per-class", type=int, default=0, help="cap clips per class (0 = all)")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--repeats", type=int, default=50, help="permutation repeats, grouped importance")
    ap.add_argument("--feat-repeats", type=int, default=20)
    ap.add_argument("--feat-boot", type=int, default=1000)
    ap.add_argument("--shap-repeats", type=int, default=20, help="donor repeats, stage-model Shapley (permute)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default=None)
    ap.add_argument("--features", type=Path, default=FEATURES_CSV)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--fig-dir", type=Path, default=config.RESULTS / "figures")
    ap.add_argument("--recompute", action="store_true", help="ignore cached logits")
    ap.add_argument("--threads", type=int, default=None, help="CPU threads for numpy / boosting (default: all)")
    args = ap.parse_args()
    with threadpool_limits(args.threads):
        analyse(args)


def _drop_samples(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([{k: v for k, v in r.items() if k != "samples"} for r in rows])


def analyse(args: argparse.Namespace) -> None:
    if PRIMARY not in args.strategies:
        args.strategies = [PRIMARY] + args.strategies
    args.out_dir.mkdir(parents=True, exist_ok=True)

    clips, results, skipped = eligible_clips(args.per_class)
    clusters = clip_clusters(clips)
    print(f"eligible test clips: {len(clips)} ({len(set(clusters.values()))} videos); skipped {skipped}")
    runs, shap, effs, used = {}, [], {}, []
    for name in [m for m in args.models if m in SEQUENCE_MODELS]:
        seeds = [s for s in (args.seeds or available_seeds(name)) if s in available_seeds(name)]
        if not seeds:
            print(f"{name}: no checkpoint, skipped")
            continue
        for seed in seeds:
            try:
                data = run_sequence_model(name, seed, clips, results, args)
            except ImportError as e:
                print(f"{name}: module not available ({e}), skipped")
                break
            if data is None:
                continue
            runs[(name, seed)] = data
            rows, effs[(name, seed)] = shapley_rows(name, seed, data, PRIMARY, args.n_boot, clusters=clusters)
            shap += rows
            used.append(f"{name}/seed{seed}")
        model_runs = [d for (m, _), d in runs.items() if m == name]
        if model_runs:
            shap += shapley_rows(name, MEAN, seed_mean_data(model_runs), PRIMARY, args.n_boot, clusters=clusters)[0]
    delta = []
    for (name, seed), data in runs.items():
        delta += delta_rows(name, seed, [data], args.strategies, args.n_boot, clusters=clusters)
    if runs:   # every model weighs the same, whatever its number of seeds
        n_seeds = {m: sum(k[0] == m for k in runs) for m, _ in runs}
        weights = [1.0 / n_seeds[m] for m, _ in runs]
        delta += delta_rows("all", "all", common_data(list(runs.values())), args.strategies, args.n_boot, weights,
                            clusters)

    groups, feats = [], []
    if "stage" in args.models:
        seeds = [s for s in (args.seeds or available_seeds("stage")) if s in available_seeds("stage")]
        if not seeds or not args.features.exists():
            print("stage: no checkpoint or features.csv, skipped")
        stage_runs = []
        for seed in seeds if args.features.exists() else []:
            g, f, run = stage_model_analysis(seed, clips, args, clusters)
            groups += g
            feats += f
            stage_runs.append(run)
            for how in STAGE_MODES:
                rows, effs[("stage", seed, how)] = shapley_rows("stage", seed, run, how, args.n_boot, GROUPS, clusters)
                shap += rows
            used.append(f"stage/seed{seed}")
        if stage_runs:
            groups += seed_mean(groups, ["model", "pair", "group", "how"])
            feats += seed_mean(feats, ["model", "pair", "feature", "group", "how"])
            mean_run = seed_mean_data(stage_runs)
            for how in STAGE_MODES:
                shap += shapley_rows("stage", MEAN, mean_run, how, args.n_boot, GROUPS, clusters)[0]
    for k, e in effs.items():
        print(f"  Shapley efficiency error {k}: {e:.2e}")

    delta, shap = pd.DataFrame(delta), pd.DataFrame(shap)
    groups, feats = _drop_samples(groups), _drop_samples(feats)
    stab = stability(delta, shap, groups)
    summary, src = pair_summary(delta, groups, feats)
    for name, df in (("delta_auc", delta), ("shapley", shap), ("stage_model_importance", groups),
                     ("feature_importance", feats), ("stability", stab)):
        df.to_csv(args.out_dir / f"{name}.csv", index=False, float_format="%.6g")
    info = {"n_clips": len(clips), "n_videos": len(set(clusters.values())), "skipped": skipped, "models": used,
            "n_boot": args.n_boot, "bootstrap": "stratified cluster bootstrap over YouTube videos",
            "min_clean_per_class": S.MIN_CLEAN, "shap_repeats": args.shap_repeats, "source": src,
            "strategies": args.strategies}
    with open(args.out_dir / "summary.json", "w") as fh:
        json.dump({**summary, "_info": info}, fh, ensure_ascii=False, indent=2)
    (args.out_dir / "significance.md").write_text(markdown(summary, src, delta, shap, groups, feats, stab, info))
    fig = heatmap(summary, src, args.fig_dir)
    print(f"wrote {args.out_dir} ({src}); figure {fig}")
    for p, s in summary.items():
        print(f"  {p:15s} key stage {s['key_stage']!s:7s} top {s['top_stage']:7s} ΔAUC {s['delta']:+.4f} "
              f"[{s['ci'][0]:+.4f}, {s['ci'][1]:+.4f}]  feature {s['key_feature'] or s['top_feature']}")


if __name__ == "__main__":
    main()
