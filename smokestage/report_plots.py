"""Matplotlib figures for the reports (PNG, Ukrainian labels) and Ukrainian number formatting."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import config  # noqa: F401  (sets MPLCONFIGDIR before matplotlib is imported)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#fcfcfb", "#cde2fb", "#86b6ef", "#2a78d6", "#184f95",
                                                     "#0d366b"])
DIV = LinearSegmentedColormap.from_list("div_blue_red", ["#2a78d6", "#86b6ef", "#f0efec", "#ec9a95", "#e34948"])

HISTORY_SERIES = {"train_loss": "навчання: втрати", "val_loss": "валідація: втрати",
                  "es_val_loss": "відкладена частина train: втрати",
                  "train_acc": "навчання: точність", "val_acc": "валідація: точність",
                  "val_macro_f1": "валідація: macro-F1"}


def fmt(x: float, nd: int = 3) -> str:
    """Number with a decimal comma (Ukrainian style); '—' for NaN / None."""
    if x is None or not np.isfinite(x):
        return "—"
    return f"{x:.{nd}f}".replace(".", ",").replace("-", "−")


def fmt_ci(x: float, lo: float, hi: float, nd: int = 3) -> str:
    return f"{fmt(x, nd)} [{fmt(lo, nd)}; {fmt(hi, nd)}]"


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_history(df, path: str | Path, title: str, xlabel: str = "Епоха") -> Path:
    """Two panels: losses and accuracy / macro-F1 per epoch (columns of the common history CSV)."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), facecolor=SURFACE)
    panels = (("Втрати (log loss)", ["train_loss", "val_loss", "es_val_loss"]),
              ("Якість", ["train_acc", "val_acc", "val_macro_f1"]))
    x = df["epoch"].to_numpy()
    for ax, (ylabel, cols) in zip(axes, panels):
        _style(ax)
        for k, c in enumerate(c for c in cols if c in df.columns and df[c].notna().any()):
            ax.plot(x, df[c].to_numpy(float), color=SERIES[k], linewidth=2, label=HISTORY_SERIES[c])
        ax.set_xlabel(xlabel, color=INK2)
        ax.set_ylabel(ylabel, color=INK2)
        ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.suptitle(title, color=INK, fontsize=11)
    fig.tight_layout()
    return _save(fig, path)


def plot_confusion(cm: np.ndarray, labels: list[str], path: str | Path, title: str) -> Path:
    """Confusion matrix: colour = share of the true class (row), text = clip count."""
    cm = np.asarray(cm, dtype=float)
    share = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7.2, 6.2), facecolor=SURFACE)
    ax.imshow(share, cmap=SEQ, vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j]:
                ax.text(j, i, f"{int(cm[i, j])}", ha="center", va="center", fontsize=8,
                        color="white" if share[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(labels)), labels, rotation=40, ha="right", fontsize=8, color=INK2)
    ax.set_yticks(range(len(labels)), labels, fontsize=8, color=INK2)
    ax.set_xlabel("Передбачений клас", color=INK2)
    ax.set_ylabel("Справжній клас", color=INK2)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(title, color=INK, fontsize=11)
    fig.tight_layout()
    return _save(fig, path)


def plot_delta_heatmap(delta: np.ndarray, lo: np.ndarray, hi: np.ndarray, rows: list[str], cols: list[str],
                       path: str | Path, title: str, marked: list[int | None] | None = None) -> Path:
    """Heatmap of ΔAUC with 95 % CI in each cell (diverging: red = AUC drops when the stage is hidden).
    marked[i] = column index of the key stage of row i (drawn with a frame)."""
    delta = np.asarray(delta, dtype=float)
    lim = max(float(np.nanmax(np.abs(delta))) if np.isfinite(delta).any() else 0.0, 0.01)
    fig, ax = plt.subplots(figsize=(1.9 * len(cols) + 2.5, 0.62 * len(rows) + 1.4), facecolor=SURFACE)
    ax.imshow(np.nan_to_num(delta), cmap=DIV, norm=TwoSlopeNorm(0.0, -lim, lim), aspect="auto")
    for i in range(len(rows)):
        for j in range(len(cols)):
            ax.text(j, i, f"{fmt(delta[i, j])}\n[{fmt(lo[i, j])}; {fmt(hi[i, j])}]", ha="center", va="center",
                    fontsize=7.5, color=INK)
        if marked and marked[i] is not None:
            ax.add_patch(plt.Rectangle((marked[i] - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=INK, linewidth=2))
    ax.set_xticks(range(len(cols)), cols, fontsize=8.5, color=INK2)
    ax.set_yticks(range(len(rows)), rows, fontsize=8.5, color=INK2)
    ax.xaxis.tick_top()
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(title, color=INK, fontsize=11, pad=28)
    fig.tight_layout()
    return _save(fig, path)
