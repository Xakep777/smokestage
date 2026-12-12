"""Per-class statistics of the gesture stages on Kinetics train+val clips (never test).

For every clip whose pose cache exists: cycles per clip and per 10 s, durations of raise / hold / lower / exhale
(median, IQR, 95 % bootstrap CI of the median, resampling clips), fraction of clips with at least one hold;
smoking vs every other class (Mann-Whitney U on per-clip median hold duration and on cycles per clip, Cliff's
delta), comparison with literature values and the sensitivity of hold statistics to min_hold.
Outputs in outputs/results/stages/: stage_stats.csv, stage_stats_compare.csv, stage_stats_sensitivity.csv,
stage_stats.md. --show N prints the cycles and a text timeline of N smoking and N drinking clips.
"""
import argparse
import csv
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from scipy.stats import mannwhitneyu  # noqa: E402

from smokestage import config, pose, stages  # noqa: E402
from smokestage.common import load_clips  # noqa: E402

OUT = config.RESULTS / "stages"
STAGE_NAMES = ["raise", "hold", "lower", "exhale"]
N_BOOT = 2000
SENS_MIN_HOLD = (0.0, 0.2, 0.4)  # sensitivity of hold statistics to the minimal hold duration (s)
# literature reference values as specified in docs/DESIGN.md
LITERATURE = [
    ("smoking", "hold", "1,9 ± 0,8 с — тривалість затяжки (Blank et al., 2009)"),
    ("smoking", "raise", "≈ 0,8 с — підняття руки до рота (Odhiambo et al., 2020)"),
    ("smoking", "lower", "≈ 0,8 с — опускання руки (Odhiambo et al., 2020)"),
    ("drinking", "hold", "1,71 с — фаза пиття (Alt Murphy et al., 2006)"),
]


def _analyze(job):
    clip_id, label = job
    seq = pose.load_pose(pose.pose_path(clip_id, "kinetics"))
    sig, res = stages.analyze_pose(seq)
    durs = {s: [c[s][1] - c[s][0] for c in res.cycles if c[s] is not None] for s in STAGE_NAMES}
    T = max(float(seq.times[-1]) if seq.T else 0.0, 1e-6)
    sens = {}
    for mh in SENS_MIN_HOLD:
        cyc = stages.segment(sig, stages.StageParams.from_dict({**stages.DEFAULT_PARAMS.to_dict(), "min_hold": mh}))
        sens[mh] = [c["hold"][1] - c["hold"][0] for c in cyc.cycles]
    return {"clip_id": clip_id, "label": label, "n_cycles": len(res.cycles), "cycles_per_10s": 10 * len(res.cycles) / T,
            "valid_frac": float(np.isfinite(sig.d).mean()) if seq.T else 0.0, "durs": durs, "sens": sens,
            "timeline": stages.ascii_timeline(res, sig.d), "cycles": res.cycles}


def boot_median_ci(values_per_clip: list[np.ndarray], rng: np.random.Generator) -> tuple[float, float]:
    """95 % CI of the pooled median, resampling clips with replacement (cluster bootstrap)."""
    sizes = np.array([len(v) for v in values_per_clip])
    if sizes.sum() == 0:
        return float("nan"), float("nan")
    vals = np.concatenate(values_per_clip)
    owner = np.repeat(np.arange(len(values_per_clip)), sizes)
    order = np.argsort(vals)
    vals, owner = vals[order], owner[order]
    meds = np.empty(N_BOOT)
    for b in range(N_BOOT):
        counts = rng.multinomial(len(values_per_clip), np.full(len(values_per_clip), 1 / len(values_per_clip)))
        w = counts[owner].astype(float)
        cw = np.cumsum(w)
        meds[b] = vals[np.searchsorted(cw, cw[-1] / 2.0)] if cw[-1] > 0 else np.nan
    return tuple(np.nanpercentile(meds, [2.5, 97.5]).tolist())


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) == 0 or len(y) == 0:
        return float("nan")
    gt = (x[:, None] > y[None, :]).mean()
    lt = (x[:, None] < y[None, :]).mean()
    return float(gt - lt)


def _row(cls: str, metric: str, n_clips: int, per_clip: list[np.ndarray], rng: np.random.Generator) -> dict:
    pooled = np.concatenate(per_clip)
    q = np.percentile(pooled, [25, 50, 75]) if len(pooled) else [np.nan] * 3
    lo, hi = boot_median_ci(per_clip, rng)
    return {"class": cls, "metric": metric, "n_clips": n_clips, "n": len(pooled), "median": q[1], "q25": q[0],
            "q75": q[2], "ci_low": lo, "ci_high": hi}


def _share(cls: str, metric: str, n_clips: int, n: int, value: float) -> dict:
    return {"class": cls, "metric": metric, "n_clips": n_clips, "n": n, "median": value, "q25": np.nan,
            "q75": np.nan, "ci_low": np.nan, "ci_high": np.nan}


def summarise(items: list[dict], rng: np.random.Generator) -> list[dict]:
    rows = []
    for cls in config.CLASSES:
        its = [r for r in items if r["label"] == cls]
        if not its:
            continue
        n = len(its)
        rows.append(_row(cls, "n_cycles", n, [np.array([r["n_cycles"]], float) for r in its], rng))
        rows.append(_row(cls, "cycles_per_10s", n, [np.array([r["cycles_per_10s"]], float) for r in its], rng))
        for s in STAGE_NAMES:
            rows.append(_row(cls, f"{s}_dur", n, [np.array(r["durs"][s], float) for r in its], rng))
        rows.append(_share(cls, "frac_with_hold", n, n, float(np.mean([r["n_cycles"] > 0 for r in its]))))
        rows.append(_share(cls, "valid_frac_median", n, n, float(np.median([r["valid_frac"] for r in its]))))
        cyc = [c for r in its for c in r["cycles"]]
        for s in ("raise", "lower"):
            have = float(np.mean([c[s] is not None for c in cyc])) if cyc else float("nan")
            rows.append(_share(cls, f"frac_cycles_with_{s}", n, len(cyc), have))
    return rows


def compare(items: list[dict]) -> list[dict]:
    """Smoking vs each other class: per-clip median hold duration and cycles per clip."""
    def per_clip(cls, key):
        its = [r for r in items if r["label"] == cls]
        if key == "hold_med":
            return np.array([np.median(r["durs"]["hold"]) for r in its if r["durs"]["hold"]])
        return np.array([r[key] for r in its], float)
    out = []
    for other in config.LOOKALIKES:
        for key in ("hold_med", "n_cycles"):
            x, y = per_clip("smoking", key), per_clip(other, key)
            if len(x) < 3 or len(y) < 3:
                continue
            p = float(mannwhitneyu(x, y, alternative="two-sided").pvalue)
            out.append({"other": other, "feature": key, "n_smoking": len(x), "n_other": len(y),
                        "median_smoking": float(np.median(x)), "median_other": float(np.median(y)),
                        "cliffs_delta": cliffs_delta(x, y), "p_mwu": p})
    m = len(out)  # Holm correction over all comparisons
    order = np.argsort([r["p_mwu"] for r in out])
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * out[i]["p_mwu"]))
        out[i]["p_holm"] = running
    return out


def sensitivity(items: list[dict]) -> list[dict]:
    rows = []
    for cls in config.CLASSES:
        its = [r for r in items if r["label"] == cls]
        for mh in SENS_MIN_HOLD:
            holds = [h for r in its for h in r["sens"][mh]]
            rows.append({"class": cls, "min_hold": mh, "n_clips": len(its),
                         "frac_with_hold": float(np.mean([len(r["sens"][mh]) > 0 for r in its])) if its else np.nan,
                         "median_cycles": float(np.median([len(r["sens"][mh]) for r in its])) if its else np.nan,
                         "median_hold": float(np.median(holds)) if holds else np.nan, "n_holds": len(holds)})
    return rows


def fmt(x, nd=2):
    return "—" if x is None or not np.isfinite(x) else f"{x:.{nd}f}".replace(".", ",")


def pfmt(p: float) -> str:
    return f"{p:.2g}".replace(".", ",")


def write_md(rows, comps, sens, items, params) -> str:
    get = {(r["class"], r["metric"]): r for r in rows}
    L = ["# Статистика стадій жесту «рука до рота» (Kinetics, train + val)", "",
         f"Кліпів з позами: {len(items)}. Параметри сегментації: `{params}`.",
         "Тривалості — медіана [Q1; Q3] за всіма циклами класу, у дужках 95 % бутстреп-ДІ медіани "
         f"(повторна вибірка кліпів, {N_BOOT} повторів). Тривалість «видиху» обмежена параметром exhale_max.", "",
         "| Клас | Кліпів | Частка кадрів із сигналом (медіана) | Частка з ≥1 затримкою | Циклів на кліп, медіана "
         "[Q1; Q3] | Підняття, с | Затримка, с | Опускання, с | Видих, с |", "|---|---|---|---|---|---|---|---|---|"]
    for cls in config.CLASSES:
        if (cls, "n_cycles") not in get:
            continue
        nc = get[(cls, "n_cycles")]
        cells = []
        for s in STAGE_NAMES:
            r = get[(cls, f"{s}_dur")]
            cells.append(f"{fmt(r['median'])} [{fmt(r['q25'])}; {fmt(r['q75'])}] "
                         f"({fmt(r['ci_low'])}–{fmt(r['ci_high'])}), n={r['n']}")
        L.append(f"| {config.CLASS_UA[cls]} | {nc['n_clips']} | {fmt(get[(cls, 'valid_frac_median')]['median'])} | "
                 f"{fmt(get[(cls, 'frac_with_hold')]['median'])} | "
                 f"{fmt(nc['median'], 0)} [{fmt(nc['q25'], 0)}; {fmt(nc['q75'], 0)}] | " + " | ".join(cells) + " |")
    L += ["", "## Порівняння з літературою", "",
          "Літературні значення виміряно інакше (топографія затяжки, кінематика руки в лабораторії), тому це "
          "орієнтир порядку величини, а не перевірка точності.", "",
          "| Клас | Стадія | Наша медіана, с (95 % ДІ) | Частка циклів зі стадією | Літературне значення |",
          "|---|---|---|---|---|"]
    for cls, s, text in LITERATURE:
        r = get.get((cls, f"{s}_dur"))
        if r:
            share = get.get((cls, f"frac_cycles_with_{s}"), {"median": 1.0})["median"]
            L.append(f"| {config.CLASS_UA[cls]} | {config.STAGE_UA[s]} | {fmt(r['median'])} "
                     f"({fmt(r['ci_low'])}–{fmt(r['ci_high'])}) | {fmt(share)} | {text} |")
    L += ["", "## Куріння проти схожих дій (Манн–Вітні, поправка Холма)", "",
          "| Клас | Ознака | Медіана куріння | Медіана класу | δ Кліффа | p | p (Холм) |",
          "|---|---|---|---|---|---|---|"]
    names = {"hold_med": "медіана затримки в кліпі, с", "n_cycles": "циклів на кліп"}
    for c in comps:
        L.append(f"| {config.CLASS_UA[c['other']]} | {names[c['feature']]} | {fmt(c['median_smoking'])} | "
                 f"{fmt(c['median_other'])} | {fmt(c['cliffs_delta'])} | {pfmt(c['p_mwu'])} | {pfmt(c['p_holm'])} |")
    L += ["", "## Чутливість до мінімальної тривалості затримки (min_hold)", "",
          "Медіана тривалості затримки, с / медіана циклів на кліп / частка кліпів з затримкою.", "",
          "| Клас | " + " | ".join(f"min_hold = {fmt(m, 1)} с" for m in SENS_MIN_HOLD) + " |",
          "|---|" + "---|" * len(SENS_MIN_HOLD)]
    for cls in config.CLASSES:
        cells = [r for r in sens if r["class"] == cls]
        if cells and cells[0]["n_clips"]:
            L.append(f"| {config.CLASS_UA[cls]} | " + " | ".join(
                f"{fmt(r['median_hold'])} / {fmt(r['median_cycles'], 0)} / {fmt(r['frac_with_hold'])}"
                for r in cells) + " |")
    L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--show", type=int, default=3, help="print timelines of N smoking and N drinking clips")
    args = ap.parse_args()
    clips = [r for r in load_clips(splits=("train", "val"), dataset="kinetics")
             if pose.pose_path(r["clip_id"], "kinetics").exists()]
    jobs = [(r["clip_id"], r["label"]) for r in clips]
    with Pool(args.workers) as pool:
        items = pool.map(_analyze, jobs, chunksize=16)
    print(f"{len(items)} clips with pose (train+val)")
    rng = np.random.default_rng(config.SEED)
    rows = summarise(items, rng)
    comps = compare(items)
    sens = sensitivity(items)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "stage_stats.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(OUT / "stage_stats_compare.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(comps[0]) if comps else ["other"])
        w.writeheader()
        w.writerows(comps)
    with open(OUT / "stage_stats_sensitivity.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sens[0]))
        w.writeheader()
        w.writerows(sens)
    params = stages.DEFAULT_PARAMS.to_dict()
    (OUT / "stage_stats.md").write_text(write_md(rows, comps, sens, items, params))
    for r in rows:
        if r["metric"] in ("hold_dur", "raise_dur", "lower_dur", "n_cycles", "frac_with_hold"):
            print(f"{r['class']:15s} {r['metric']:15s} n={r['n']:5d} median={r['median']:.2f} "
                  f"IQR=[{r['q25']:.2f}, {r['q75']:.2f}] CI=[{r['ci_low']:.2f}, {r['ci_high']:.2f}]")
    for cls in ("smoking", "drinking"):
        shown = [r for r in items if r["label"] == cls and r["n_cycles"] > 0][:args.show]
        for r in shown:
            print(f"\n{cls} {r['clip_id']} cycles:")
            for c in r["cycles"]:
                print("  " + ", ".join(f"{k}={tuple(round(x, 2) for x in v) if isinstance(v, tuple) else v}"
                                       for k, v in c.items() if k != "min_d") + f", min_d={c['min_d']:.2f}")
            print(r["timeline"])


if __name__ == "__main__":
    main()
