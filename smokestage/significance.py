"""Significance of the gesture stages for telling smoking apart from each look-alike action (the method's core).

Model-agnostic over the ClipModel protocol (smokestage.models):
  * Case / make_case      one test clip: model inputs + per-stage step masks + random-window controls (valid steps)
  * condition_logits      batched logits for many "hidden mask" conditions (stage sets, controls)
  * pairwise AUC          margin = logit_smoking - logit_X; paired stratified cluster bootstrap via resampling counts
  * shapley_values        exact Shapley values over the players (4 stages: 16 coalitions; stage model: 5 groups)
  * permutation_importance  grouped / single-feature importance for the tabular stage model
  * rank_stability        Kendall tau between stage rankings (strategies, seeds)

AUC is computed from the comparison matrix H[i, j] = 1[s_i > s_j] + 0.5 * 1[s_i == s_j] (positives x negatives).
With bootstrap counts c_pos, c_neg the resampled AUC is c_pos^T H c_neg / (sum c_pos sum c_neg): linear in H, so
paired differences and averages over repeats / models / seeds (with shared counts) are exact and cheap. Clusters
(clips of one YouTube video) are resampled as a whole.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import factorial
from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from . import config
from .stage_model import hide_columns
from .stages import stage_mask

STAGES4 = ["raise", "hold", "lower", "exhale"]
STRATEGIES = ["freeze", "neutral", "drop"]
SMOKING = config.CLASSES.index("smoking")
FULL = frozenset()
MIN_CLEAN = 10       # clips per class with a clean control (>= 20 per pair) needed to compare a stage with its control


@dataclass
class Case:
    clip_id: str
    label: str
    inputs: dict
    masks: dict          # name -> bool[T_in]; stage names and "control_<stage>"


@dataclass
class Boot:
    cp: np.ndarray       # [B, n_pos] resampling counts of positives
    cn: np.ndarray       # [B, n_neg]

    def subset(self, pos: np.ndarray, neg: np.ndarray) -> "Boot":
        """The same resamples restricted to some positives / negatives (bool masks)."""
        return Boot(self.cp[:, pos], self.cn[:, neg])


# ---------------------------------------------------------------- masks and conditions

def control_mask(gesture: np.ndarray, length: int, rng: np.random.Generator, valid: np.ndarray | None = None,
                 stage: np.ndarray | None = None) -> np.ndarray:
    """Random contiguous window of `length` valid steps placed where it overlaps the gesture least (inside rest if
    possible); ties go to the least overlap with `stage` (the matched stage), then uniformly at random. Windows that
    touch an invalid step (e.g. ST-GCN zero padding) are never used; empty if no window fits."""
    gesture = np.asarray(gesture, bool)
    valid = np.ones(len(gesture), bool) if valid is None else np.asarray(valid, bool)
    stage = np.zeros(len(gesture), bool) if stage is None else np.asarray(stage, bool)
    m = np.zeros(len(gesture), bool)
    length = min(int(length), int(valid.sum()))
    if length <= 0:
        return m
    win = np.ones(length, int)
    fits = np.convolve(valid.astype(int), win, mode="valid") == length
    if not fits.any():
        return m
    cost = (np.convolve(gesture.astype(int), win, mode="valid") * (length + 1)
            + np.convolve(stage.astype(int), win, mode="valid"))          # gesture overlap first, then stage overlap
    cost = np.where(fits, cost, np.iinfo(np.int64).max)
    start = int(rng.choice(np.flatnonzero(cost == cost.min())))
    m[start:start + length] = True
    return m


def valid_steps(inputs: dict) -> np.ndarray:
    """bool[T_in]: real input steps; ST-GCN inputs carry n_valid (the rest is zero padding), others are all real."""
    T = len(inputs["times"])
    return np.arange(T) < int(inputs.get("n_valid", T))


def case_masks(stage_masks: dict, rng: np.random.Generator, valid: np.ndarray | None = None) -> dict:
    """Stage masks restricted to the valid steps plus a matched random-window control "control_<s>" (same number of
    valid steps) for every stage."""
    masks = {s: np.asarray(stage_masks[s], bool) for s in STAGES4}
    if valid is not None:
        masks = {s: m & np.asarray(valid, bool) for s, m in masks.items()}
    gesture = np.logical_or.reduce([masks[s] for s in STAGES4])
    for s in STAGES4:
        masks[f"control_{s}"] = control_mask(gesture, int(masks[s].sum()), rng, valid, masks[s])
    return masks


def _control_share(masks: dict, on: dict) -> np.ndarray:
    out = np.full(len(STAGES4), np.nan)
    for k, s in enumerate(STAGES4):
        c = masks[f"control_{s}"]
        if c.any():
            out[k] = (c & on[s]).sum() / c.sum()
    return out


def control_overlap(masks: dict) -> np.ndarray:
    """[4] share of each matched control window on gesture steps (0 = fully in rest; NaN = stage absent)."""
    gesture = np.logical_or.reduce([masks[s] for s in STAGES4])
    return _control_share(masks, dict.fromkeys(STAGES4, gesture))


def control_stage_overlap(masks: dict) -> np.ndarray:
    """[4] share of each matched control window on the very stage it is matched to (NaN = stage absent)."""
    return _control_share(masks, masks)


def control_clean(masks: dict) -> np.ndarray:
    """[4] bool: the stage is present and its control has the same length and lies wholly in rest."""
    gesture = np.logical_or.reduce([masks[s] for s in STAGES4])
    return np.array([masks[s].any() and masks[f"control_{s}"].sum() == masks[s].sum()
                     and not (masks[f"control_{s}"] & gesture).any() for s in STAGES4])


def make_case(clip: dict, inputs: dict, res, rng: np.random.Generator) -> Case:
    """Case for a sequence model: step masks from stages.stage_mask on the model's valid input steps."""
    times = np.asarray(inputs["times"])
    masks = case_masks({s: stage_mask(res, times, s) for s in STAGES4}, rng, valid_steps(inputs))
    return Case(clip["clip_id"], clip["label"], inputs, masks)


def coalition_hidden(coalition: int, players: list[str] = STAGES4) -> frozenset:
    """Hidden set for a coalition bitmask (bit k set = player k visible)."""
    return frozenset(p for k, p in enumerate(players) if not coalition >> k & 1)


def single_conditions() -> list[frozenset]:
    return [frozenset({s}) for s in STAGES4] + [frozenset({f"control_{s}"}) for s in STAGES4]


def coalition_conditions(players: list[str] = STAGES4) -> list[frozenset]:
    return [coalition_hidden(b, players) for b in range(2 ** len(players))]


def condition_key(strategy: str, hidden: frozenset) -> str:
    return "full" if not hidden else f"{strategy}|{'+'.join(sorted(hidden))}"


def sequence_hider(model, strategy: str) -> Callable[[Case, frozenset], dict | None]:
    """hide(case, hidden) for a time-based ClipModel; None means nothing to hide (reuse the full logits)."""
    def hide(case: Case, hidden: frozenset):
        m = np.zeros(len(case.inputs["times"]), bool)
        for k in hidden:
            m |= case.masks[k]
        return model.mask(case.inputs, m, strategy) if m.any() else None
    return hide


def condition_logits(predict: Callable[[list[dict]], np.ndarray], cases: list[Case],
                     hide: Callable[[Case, frozenset], dict | None], conditions: list[frozenset],
                     batch_size: int = 32, full: np.ndarray | None = None) -> dict:
    """{hidden set: logits [N, 9]}; only clips whose input actually changes are re-run, in batches."""
    if full is None:
        full = batched_logits(predict, [c.inputs for c in cases], batch_size)
    out = {FULL: full}
    for cond in conditions:
        if cond in out:
            continue
        lg = full.copy()
        changed = [(i, x) for i, c in enumerate(cases) if (x := hide(c, cond)) is not None]
        if changed:
            idx, xs = zip(*changed)
            lg[list(idx)] = batched_logits(predict, list(xs), batch_size)
        out[cond] = lg
    return out


def batched_logits(predict: Callable[[list[dict]], np.ndarray], xs: list, batch_size: int) -> np.ndarray:
    """predict() over xs in batches -> [N, 9] float64."""
    parts = [predict(xs[i:i + batch_size]) for i in range(0, len(xs), batch_size)]
    return np.concatenate(parts).astype(np.float64) if parts else np.zeros((0, len(config.CLASSES)))


# ---------------------------------------------------------------- pairwise AUC with paired bootstrap

def pair_rows(labels, x_class: str) -> tuple[np.ndarray, np.ndarray]:
    """Indices of smoking / X clips (positives first) and y (1 = smoking)."""
    labels = np.asarray(labels)
    pos, neg = np.flatnonzero(labels == "smoking"), np.flatnonzero(labels == x_class)
    return np.concatenate([pos, neg]), np.r_[np.ones(len(pos), int), np.zeros(len(neg), int)]


def pair_margin(logits: np.ndarray, x_class: str) -> np.ndarray:
    return logits[..., SMOKING] - logits[..., config.CLASSES.index(x_class)]


def comparison_matrix(scores: np.ndarray, y: np.ndarray) -> np.ndarray:
    pos, neg = scores[y == 1], scores[y == 0]
    return (pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])


def auc(scores: np.ndarray, y: np.ndarray) -> float:
    """ROC AUC (ties count 1/2); NaN if a class is missing."""
    y = np.asarray(y)
    if (y == 1).sum() == 0 or (y == 0).sum() == 0:
        return float("nan")
    return float(comparison_matrix(np.asarray(scores, float), y).mean())


def cluster_ids(clip_ids, youtube_ids) -> np.ndarray:
    """Bootstrap cluster of every clip: its YouTube video (overlapping segments of one video are resampled
    together), or the clip itself when it has no YouTube id (HMDB51)."""
    return np.array([f"yt:{y}" if isinstance(y, str) and y.strip() else f"clip:{c}"
                     for c, y in zip(clip_ids, youtube_ids)])


def cluster_counts(groups: np.ndarray, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """[n_boot, n] resampling counts of a cluster bootstrap: as many clusters as there are are drawn with
    replacement and every clip gets its cluster's count (distinct groups = the ordinary multinomial bootstrap)."""
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    k = int(inv.max()) + 1
    return rng.multinomial(k, np.full(k, 1.0 / k), size=n_boot)[:, inv.ravel()].astype(float)


def bootstrap_counts(y: np.ndarray, n_boot: int, rng: np.random.Generator, groups: np.ndarray | None = None) -> Boot:
    """Stratified (positives and negatives resampled separately) cluster bootstrap as resampling counts; `groups`
    = cluster of every clip (default: each clip is its own cluster)."""
    y = np.asarray(y)
    groups = np.arange(len(y)) if groups is None else np.asarray(groups)
    return Boot(cp=cluster_counts(groups[y == 1], n_boot, rng), cn=cluster_counts(groups[y == 0], n_boot, rng))


def boot_auc(H: np.ndarray, boot: Boot) -> np.ndarray:
    """[B] resampled AUC (or AUC difference when H is a difference of comparison matrices); NaN for a resample
    without positives or negatives (possible only for a subset, see Boot.subset)."""
    den = boot.cp.sum(1) * boot.cn.sum(1)
    return np.divide(((boot.cp @ H) * boot.cn).sum(1), den, out=np.full(len(den), np.nan), where=den > 0)


def boot_mean(values: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """[B, ...] resampled means of per-clip values [n, ...] given counts [B, n]."""
    values = np.asarray(values, float)
    total = counts.sum(1).reshape((-1,) + (1,) * (values.ndim - 1))
    return np.tensordot(counts, values, axes=(1, 0)) / total


def ci(samples: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Percentile interval; NaN resamples are ignored."""
    a = (1 - level) / 2
    samples = np.asarray(samples, float)
    if not np.isfinite(samples).any():
        return float("nan"), float("nan")
    return float(np.nanquantile(samples, a)), float(np.nanquantile(samples, 1 - a))


def delta_auc(full: list[np.ndarray] | np.ndarray, masked: list[np.ndarray] | np.ndarray, y: np.ndarray,
              boot: Boot, control: list[np.ndarray] | np.ndarray | None = None,
              weights: list[float] | None = None, clean: list[np.ndarray] | np.ndarray | None = None,
              min_clean: int = MIN_CLEAN) -> dict:
    """ΔAUC = AUC(full) - AUC(masked) for margins on the same clips, with paired bootstrap CI.

    Lists of margins (several models / seeds on the same clips) give the weighted average ΔAUC over them (equal
    weights by default). With `control` (margins with a matched random window hidden) also returns the
    stage-minus-control excess vs_control = AUC(control hidden) - AUC(stage hidden) and its CI, computed only on
    the clips whose control is clean (`clean`, bool per clip and margin set; default: all clips). A margin set with
    fewer than `min_clean` clean clips of either class is left out of vs_control (weights renormalised); when none
    is left, vs_control is NaN. n_clean = clean clips of the pair (smallest over the sets used, or over all sets
    when none is used), n_control_sets = number of sets used.
    """
    full, masked = _as_list(full), _as_list(masked)
    w = np.full(len(full), 1.0 / len(full)) if weights is None else np.asarray(weights, float) / np.sum(weights)
    Hf = [comparison_matrix(m, y) for m in full]
    Hm = [comparison_matrix(m, y) for m in masked]
    D = sum(wi * (a - b) for wi, a, b in zip(w, Hf, Hm))
    lo, hi = ci(boot_auc(D, boot))
    out = {"auc_full": float(sum(wi * h.mean() for wi, h in zip(w, Hf))),
           "auc_masked": float(sum(wi * h.mean() for wi, h in zip(w, Hm))),
           "delta": float(D.mean()), "ci_low": lo, "ci_high": hi,
           "n_pos": int((y == 1).sum()), "n_neg": int((y == 0).sum())}
    if control is not None:
        Hc = [comparison_matrix(m, y) for m in _as_list(control)]
        if clean is None:
            clean = np.ones(len(y), bool)
        cl = [np.asarray(c, bool) for c in clean] if isinstance(clean, list) else [np.asarray(clean, bool)] * len(Hc)
        pos = [c[y == 1] for c in cl]
        neg = [c[y == 0] for c in cl]
        used = [k for k in range(len(Hc)) if pos[k].sum() >= min_clean and neg[k].sum() >= min_clean]
        n_clean = [int(cl[k].sum()) for k in (used or range(len(Hc)))]
        out.update(vs_control=float("nan"), vs_control_low=float("nan"), vs_control_high=float("nan"),
                   n_clean=min(n_clean), n_control_sets=len(used))
        if used:
            wc = w[used] / w[used].sum()
            point, samples = 0.0, 0.0
            for wk, k in zip(wc, used):
                E = (Hc[k] - Hm[k])[np.ix_(pos[k], neg[k])]
                point += wk * E.mean()
                samples = samples + wk * boot_auc(E, boot.subset(pos[k], neg[k]))
            out["vs_control"] = float(point)
            out["vs_control_low"], out["vs_control_high"] = ci(samples)
    return out


def _as_list(x) -> list[np.ndarray]:
    return [np.asarray(m, float) for m in x] if isinstance(x, list) else [np.asarray(x, float)]


# ---------------------------------------------------------------- exact Shapley values

def shapley_values(v: np.ndarray) -> np.ndarray:
    """Exact Shapley values from coalition values v[..., 2**n] (bit k of the index = player k present).

    Returns phi[..., n]; sum(phi) == v[..., all] - v[..., none] (efficiency).
    """
    n = int(round(np.log2(v.shape[-1])))
    if 2 ** n != v.shape[-1]:
        raise ValueError("last axis must have 2**n coalitions")
    w = [factorial(k) * factorial(n - k - 1) / factorial(n) for k in range(n)]
    phi = np.zeros(v.shape[:-1] + (n,))
    for i in range(n):
        bit = 1 << i
        for s in range(2 ** n):
            if not s & bit:
                phi[..., i] += w[bin(s).count("1")] * (v[..., s | bit] - v[..., s])
    return phi


def tabular_coalition_logits(predict: Callable[[pd.DataFrame], np.ndarray], X: pd.DataFrame, column_sets: dict,
                             how: str = "permute", rng: np.random.Generator | None = None,
                             n_repeats: int = 20) -> dict:
    """{hidden set: logits [N, 9]} for every coalition of the players `column_sets` (name -> columns, in player
    order) of a tabular model. how="absent": hidden columns are NaN; how="permute": hidden columns take the values
    of a random other row (one donor per row and repeat, shared by all players and coalitions; needs rng), and the
    outputs are averaged over n_repeats (interventional value function)."""
    if how not in ("permute", "absent"):
        raise ValueError(f"unknown hiding mode {how!r}")
    players = list(column_sets)
    donors = [rng.permutation(len(X)) for _ in range(n_repeats)] if how == "permute" else []
    full = np.asarray(predict(X), float)
    out = {}
    for b in range(2 ** len(players)):
        hidden = coalition_hidden(b, players)
        cols = [c for p in players if p in hidden for c in column_sets[p]]
        if not cols:
            out[hidden] = full
        elif how == "absent":
            out[hidden] = np.asarray(predict(hide_columns(X, cols, "absent")), float)
        else:
            parts = []
            for perm in donors:
                Xh = X.copy()
                Xh[cols] = X[cols].to_numpy()[perm]
                parts.append(Xh)
            lg = np.asarray(predict(pd.concat(parts, ignore_index=True)), float)
            out[hidden] = lg.reshape(n_repeats, len(X), -1).mean(0)
    return out


def coalition_values(cond_logits: dict, players: list[str] = STAGES4) -> np.ndarray:
    """Stack condition logits into coalition values [N, 9, 2**n] (player visible when its bit is set)."""
    return np.stack([cond_logits[coalition_hidden(b, players)] for b in range(2 ** len(players))], axis=-1)


def shapley_summary(phi_margin: np.ndarray, y: np.ndarray, boot: Boot, players: list[str] = STAGES4) -> list[dict]:
    """Rows per player: mean Shapley value of the pair margin on smoking clips ("pos"), on X clips ("neg") and the
    separation pos - neg ("diff"), each with a bootstrap 95 % CI. phi_margin: [n, players] in pair order."""
    pos, neg = phi_margin[y == 1], phi_margin[y == 0]
    bp, bn = boot_mean(pos, boot.cp), boot_mean(neg, boot.cn)
    rows = []
    for k, p in enumerate(players):
        for subset, mean, samples in (("pos", pos[:, k].mean(), bp[:, k]), ("neg", neg[:, k].mean(), bn[:, k]),
                                      ("diff", pos[:, k].mean() - neg[:, k].mean(), bp[:, k] - bn[:, k])):
            lo, hi = ci(samples)
            rows.append({"stage": p, "subset": subset, "mean": float(mean), "ci_low": lo, "ci_high": hi})
    return rows


# ---------------------------------------------------------------- tabular stage model

def permutation_importance(predict: Callable[[pd.DataFrame], np.ndarray], X: pd.DataFrame, y: np.ndarray,
                           x_class: str, column_sets: dict, boot: Boot, rng: np.random.Generator,
                           how: str = "permute", n_repeats: int = 50) -> list[dict]:
    """ΔAUC of the smoking-vs-X margin when each column set is hidden (rows = pair clips, positives first).

    how="permute": columns of the set shuffled jointly across the pair's rows, averaged over n_repeats;
    how="absent": the set is NaN (stage missing). CI from the paired bootstrap (same resamples for all sets);
    "samples" = the [B] resampled ΔAUCs, so runs that share `boot` (e.g. seeds) can be averaged before the CI.
    """
    base = pair_margin(predict(X), x_class)
    Hb = comparison_matrix(base, y)
    reps = 1 if how == "absent" else n_repeats
    rows = []
    for name, cols in column_sets.items():
        hidden = [hide_columns(X, cols, how, rng) for _ in range(reps)]
        m = pair_margin(predict(pd.concat(hidden, ignore_index=True)), x_class).reshape(reps, len(X))
        Hh = np.mean([comparison_matrix(r, y) for r in m], axis=0)
        aucs = [comparison_matrix(r, y).mean() for r in m]
        samples = boot_auc(Hb - Hh, boot)
        lo, hi = ci(samples)
        rows.append({"name": name, "how": how, "auc_full": float(Hb.mean()), "auc_hidden": float(Hh.mean()),
                     "delta": float(Hb.mean() - Hh.mean()), "ci_low": lo, "ci_high": hi,
                     "repeat_std": float(np.std(aucs)), "n_pos": int((y == 1).sum()), "n_neg": int((y == 0).sum()),
                     "samples": samples})
    return rows


# ---------------------------------------------------------------- stability of rankings

def rank_stability(df: pd.DataFrame, compare: str, keys: list[str], item: str = "stage",
                   value: str = "delta") -> pd.DataFrame:
    """Kendall tau between the rankings of `item` by `value` for every pair of `compare` levels within `keys`."""
    rows = []
    for key, g in df.groupby(keys, sort=True):
        tables = {lvl: s.set_index(item)[value] for lvl, s in g.groupby(compare, sort=True)}
        for a, b in combinations(sorted(tables), 2):
            common = tables[a].index.intersection(tables[b].index)
            va, vb = tables[a][common].to_numpy(float), tables[b][common].to_numpy(float)
            tau, p = kendalltau(va, vb) if len(common) >= 2 else (np.nan, np.nan)
            rows.append({**dict(zip(keys, key if isinstance(key, tuple) else (key,))), "kind": compare,
                         "a": a, "b": b, "tau": float(tau), "p_value": float(p), "n_items": len(common)})
    return pd.DataFrame(rows)


def control_checked(row: dict) -> bool:
    """Whether the stage-vs-control comparison exists for a ΔAUC row (False: no control, or too few clean ones)."""
    lo = row.get("vs_control_low")
    return lo is not None and bool(np.isfinite(lo))


def key_stage(stage_rows: dict) -> str | None:
    """Stage with the largest ΔAUC among those whose CI is above 0 and above the matched random control; the
    control criterion is dropped for a row where it could not be measured (see control_checked)."""
    ok = {s: r for s, r in stage_rows.items()
          if r["ci_low"] > 0 and (not control_checked(r) or r["vs_control_low"] > 0)}
    return max(ok, key=lambda s: ok[s]["delta"]) if ok else None
