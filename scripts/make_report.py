"""Write outputs/results/summary.md (Ukrainian) from the result files that exist.

Reads outputs/results/summary.json (scripts/evaluate.py), fusion/{metrics,reliability}.json
(scripts/train_fusion.py) and significance/{summary.json,significance.md} (scripts/significance.py).
Sections whose inputs are missing say so instead of failing.

    python scripts/make_report.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from smokestage import config  # noqa: E402
from smokestage.report_plots import fmt, fmt_ci  # noqa: E402

DISPLAY = {"stage": "модель стадій (бустинг)", "frames": "кадри + трансформер", "stgcn": "ST-GCN (скелет)",
           "r2plus1d": "R(2+1)D-18", "fusion_lr": "злиття: логістична регресія",
           "fusion_mean": "злиття: середнє softmax"}
LEVEL_ORDER = ["висока", "середня", "знижена"]


def _load(path: Path) -> dict | None:
    if not path.exists():
        return None
    with open(path) as fh:
        return json.load(fh)


def _ci(m: dict | None) -> str:
    return fmt_ci(m["value"], m["ci_low"], m["ci_high"]) if m else "—"


def _rows(summary: dict) -> list[tuple[str, str, dict]]:
    """(name, which predictions, metrics) for every model (ensemble when several seeds) and fusion."""
    rows = []
    for name, e in summary.get("models", {}).items():
        if "ensemble" in e:
            rows.append((name, f"ансамбль {len(e['seeds'])} сідів", e["ensemble"]))
        else:
            rows.append((name, f"seed {e['seeds'][0]}", next(iter(e["per_seed"].values()))))
    for name, res in summary.get("fusion", {}).items():
        rows.append((name, "VAL → тест", res))
    return rows


def table(header: list[str], body: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"] + \
        ["| " + " | ".join(r) + " |" for r in body]


def section_classification(summary: dict | None) -> list[str]:
    out = ["## 1. Розпізнавання 9 дій (тест Kinetics)", ""]
    if not summary:
        return out + ["Немає `summary.json` — спершу запустіть `scripts/evaluate.py`.", ""]
    body = []
    for name, which, res in _rows(summary):
        t = res.get("test")
        if not t:
            continue
        sm = summary["models"].get(name, {}).get("seed_mean", {})
        spread = (f"{fmt(sm['accuracy']['mean'])} ± {fmt(sm['accuracy']['std'])}"
                  if sm.get("accuracy", {}).get("n_seeds", 0) > 1 else "—")
        body.append([DISPLAY.get(name, name), which, str(t["n"]), _ci(t["accuracy"]), _ci(t["macro_f1"]), spread])
    out += table(["Модель", "Прогнози", "n", "Точність [95 % ДІ]", "Macro-F1 [95 % ДІ]",
                  "Точність по сідах (сер. ± ст. відх.)"], body)
    out += ["", "ДІ — бутстреп за відео YouTube: кліпи одного відео вибираються лише разом (" +
            str(summary.get("n_boot")) + " повторів).", ""]
    best = next((r for r in _rows(summary) if r[0] == "fusion_lr" and r[2].get("test")), None) or \
        next((r for r in _rows(summary) if r[2].get("test")), None)
    if best:
        pc = best[2]["test"]["per_class"]
        out += [f"### Точність і повнота за класами: {DISPLAY.get(best[0], best[0])}", ""]
        out += table(["Клас", "Precision", "Recall", "F1", "n"],
                     [[config.CLASS_UA[c], fmt(v["precision"]), fmt(v["recall"]), fmt(v["f1"]), str(v["support"])]
                      for c, v in pc.items()])
        out.append("")
    return out


def section_pairwise(summary: dict | None) -> list[str]:
    out = ["## 2. Попарна розрізненність «куріння проти схожої дії» (AUC, тест)", ""]
    rows = [r for r in _rows(summary or {}) if r[2].get("test")]
    if not rows:
        return out + ["Немає даних.", ""]
    body = []
    for x in config.LOOKALIKES:
        cells = []
        for _, _, res in rows:
            a = res["test"]["pairwise_auc"].get(x)
            cells.append(fmt_ci(a["auc"], a["ci_low"], a["ci_high"]) if a else "—")
        body.append([config.CLASS_UA[x]] + cells)
    out += table(["Куріння проти …"] + [DISPLAY.get(n, n) for n, _, _ in rows], body)
    return out + ["", "Оцінка пари — різниця логітів «куріння» і схожої дії; у дужках 95 % бутстреп-ДІ.", ""]


def section_hmdb(summary: dict | None) -> list[str]:
    out = ["## 3. Зовнішній тест HMDB51", ""]
    rows = [r for r in _rows(summary or {}) if r[2].get("hmdb")]
    if not rows:
        return out + ["Немає прогнозів для HMDB51.", ""]
    body = []
    for name, _, res in rows:
        h = res["hmdb"]
        tw = h.get("three_way")
        body.append([DISPLAY.get(name, name), str(tw["n"]) if tw else "—", _ci(tw["accuracy"]) if tw else "—",
                     _ci(tw["macro_f1"]) if tw else "—", fmt(h.get("smoking_threshold")),
                     _ci(h.get("other_false_alarm")), _ci(h.get("smoke_recall"))])
    out += table(["Модель", "n (smoke/drink/eat)", "Точність, 3 класи", "Macro-F1, 3 класи", "Поріг P(куріння)",
                  "Хибні тривоги на інших діях", "Повнота «smoke»"], body)
    return out + ["", "Поріг імовірності куріння вибрано на VAL так, щоб хибні тривоги там не перевищували 5 %; "
                      "«інші дії» — chew, talk, laugh, smile, kiss.", ""]


def section_fusion(metrics: dict | None, rel: dict | None) -> list[str]:
    out = ["## 4. Злиття моделей і рівень надійності", ""]
    if not metrics:
        return out + ["Злиття ще не навчено (`scripts/train_fusion.py`).", ""]
    out += [f"Моделі у злитті: {', '.join(DISPLAY.get(m, m) for m in metrics['models'])}; "
            f"C = {metrics['C']} (вибрано крос-валідацією на VAL; кліпи одного відео YouTube в одній частині). "
            f"Відсутні: {', '.join(metrics['missing_models']) or 'немає'}.", ""]
    body = []
    for name, res in metrics["methods"].items():
        t = res.get("test", {})
        if t.get("n"):
            body.append([DISPLAY.get(name, name), fmt(t["accuracy"]), fmt(t["macro_f1"]), str(t["n"])])
    out += table(["Метод", "Точність (тест)", "Macro-F1 (тест)", "n"], body) + [""]
    if rel:
        th = rel["thresholds"]
        p_high = max(th["t_high"], th["t_low"])  # "знижена" is checked first, so this is the effective bar
        gate = (f" або частка кадрів із видимими рукою й ротом < {fmt(th['q_min'], 2)}" if th["q_min"] > 0
                else " (поріг якості пози на VAL не знадобився)")
        out += [f"Пороги (лише VAL, out-of-fold): спершу «знижена» — P < {fmt(th['t_low'], 2)}{gate}; "
                f"серед решти «висока» — P ≥ {fmt(p_high, 2)} і згода моделей ≥ {fmt(th['a_high'], 2)}; "
                f"інакше «середня». Ціль точності для «висока» {fmt(th['target_high'], 2)} "
                f"{'досягнута' if th['target_met'] else 'на VAL не досягнута'}.", ""]
        body = []
        for lv in LEVEL_ORDER:
            cells = [lv]
            for split in ("val", "test"):
                s = rel.get(split, {}).get(lv)
                cells += [f"{s['n']} ({fmt(100 * s['share'], 1)} %)", fmt(s["accuracy"])] if s else ["—", "—"]
            body.append(cells)
        out += table(["Рівень", "VAL: кліпів", "VAL: точність", "Тест: кліпів", "Тест: точність"], body) + [""]
    return out


def section_significance(sig_dir: Path) -> list[str]:
    out = ["## 5. Значущість стадій жесту", ""]
    md = sig_dir / "significance.md"
    if not md.exists():
        return out + ["Аналіз значущості ще не виконано (`scripts/significance.py`).", ""]
    text = md.read_text().splitlines()
    body = [ln for ln in text if not ln.startswith("# ")]
    return out + [ln.replace("## ", "### ", 1) if ln.startswith("## ") else ln for ln in body] + [""]


def section_figures(summary: dict | None, results: Path) -> list[str]:
    out = ["## 6. Рисунки", ""]
    figs = (summary or {}).get("figures", []) + (summary or {}).get("curves", [])
    figs += sorted(str(p) for p in (results / "figures").glob("significance_*.png"))
    if not figs:
        return out + ["Рисунків немає.", ""]
    for f in dict.fromkeys(figs):
        p = Path(f)
        out.append(f"- `{p.relative_to(config.ROOT) if p.is_relative_to(config.ROOT) else p}`")
    return out + [""]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", type=Path, default=config.RESULTS)
    ap.add_argument("--out", type=Path, default=config.RESULTS / "summary.md")
    args = ap.parse_args()
    r = args.results_dir
    summary = _load(r / "summary.json")
    lines = ["# Підсумок експериментів", ""]
    if summary:
        lines += [f"Згенеровано {summary['generated']} з наявних файлів результатів.", ""]
        if summary.get("missing"):
            lines += ["Немає прогнозів моделей: " + ", ".join(DISPLAY.get(m, m) for m in summary["missing"]) +
                      " — їх пропущено.", ""]
    lines += section_classification(summary)
    lines += section_pairwise(summary)
    lines += section_hmdb(summary)
    lines += section_fusion(_load(r / "fusion" / "metrics.json"), _load(r / "fusion" / "reliability.json"))
    lines += section_significance(r / "significance")
    lines += section_figures(summary, r)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines).rstrip() + "\n")
    print(f"wrote {args.out} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
