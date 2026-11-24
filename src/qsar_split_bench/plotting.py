"""Publication-style figures comparing split strategies and analogue leakage."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from qsar_split_bench.benchmark import BenchmarkResult, PRIMARY_METRIC

# Color-blind-friendly, print-safe palette. Random is warm (the "optimistic"
# split); structure-aware splits are cooler.
SPLIT_COLORS = {
    "random": "#C44E52",
    "scaffold": "#4C72B0",
    "butina": "#55A868",
    "time": "#8172B3",
}
SPLIT_LABELS = {
    "random": "Random",
    "scaffold": "Scaffold",
    "butina": "Butina cluster",
    "time": "Time",
}
# Preferred display order.
SPLIT_ORDER = ["random", "scaffold", "butina", "time"]


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "savefig.dpi": 200,
        }
    )


def _metric_label(task: str, metric: str) -> str:
    labels = {
        "r2": "Test $R^2$",
        "rmse": "Test RMSE",
        "mae": "Test MAE",
        "spearman": r"Test Spearman $\rho$",
        "roc_auc": "Test ROC-AUC",
        "pr_auc": "Test PR-AUC",
        "f1": "Test F1",
        "balanced_accuracy": "Test balanced accuracy",
        "accuracy": "Test accuracy",
    }
    return labels.get(metric, metric)


def _ordered_splits(names: list[str]) -> list[str]:
    known = [s for s in SPLIT_ORDER if s in names]
    extra = [s for s in names if s not in SPLIT_ORDER]
    return known + extra


def plot_split_comparison(
    result: BenchmarkResult,
    output: str | Path | None = None,
    *,
    metric: str | None = None,
    model: str | None = None,
    figsize: tuple[float, float] = (10.2, 4.4),
) -> Path | None:
    """Two-panel figure: model performance vs. test-to-train NN Tanimoto.

    The left panel shows the primary metric (default $R^2$ or ROC-AUC) for
    each splitter. The right panel shows the distribution of nearest-neighbour
    Tanimoto similarities between every test molecule and the training set —
    the visual signature of analogue leakage in a random split.

    If ``output`` is given the figure is saved and the axes are closed;
    otherwise the ``(fig, axes)`` pair is left open for interactive use and
    this function returns ``None``.
    """
    _apply_style()
    metric = metric or result.primary_metric or PRIMARY_METRIC.get(result.config.task, "r2")
    frame = result.metrics_frame()
    if frame.empty:
        raise ValueError("BenchmarkResult has no metrics to plot")
    if model is not None:
        frame = frame[frame["model"] == model]
        if frame.empty:
            raise ValueError(f"No metrics for model '{model}'")

    models = list(dict.fromkeys(frame["model"].tolist()))
    splits = _ordered_splits(list(dict.fromkeys(frame["splitter"].tolist())))

    fig, axes = plt.subplots(1, 2, figsize=figsize, constrained_layout=True)
    ax_perf, ax_nn = axes

    # --- left: performance bars (mean over seeds, error bar = std) ----------
    x = np.arange(len(splits), dtype=float)
    n_models = len(models)
    width = 0.72 / max(n_models, 1)
    for i, model_name in enumerate(models):
        means, stds = [], []
        for split in splits:
            sub = frame[(frame["splitter"] == split) & (frame["model"] == model_name)][metric]
            means.append(float(sub.mean()) if len(sub) else np.nan)
            stds.append(float(sub.std(ddof=1)) if len(sub) > 1 else 0.0)
        offset = (i - (n_models - 1) / 2) * width
        color = None  # color by split, hatch/alpha by model if several models
        colors = [SPLIT_COLORS.get(s, "#7A7A7A") for s in splits]
        bars = ax_perf.bar(
            x + offset,
            means,
            width=width * 0.95,
            yerr=stds,
            capsize=3,
            color=colors,
            edgecolor="white",
            linewidth=0.6,
            error_kw={"ecolor": "#333333", "elinewidth": 0.8},
            label=model_name.upper() if n_models > 1 else None,
            alpha=0.95 if n_models == 1 else 0.75 + 0.2 * (i / max(n_models - 1, 1)),
        )
        # If multiple models, overlay a thin hatch to distinguish them
        if n_models > 1:
            hatches = ["", "//", "xx"]
            for bar in bars:
                bar.set_hatch(hatches[i % len(hatches)])

    ax_perf.set_xticks(x)
    ax_perf.set_xticklabels([SPLIT_LABELS.get(s, s) for s in splits])
    ax_perf.set_ylabel(_metric_label(result.config.task, metric))
    ax_perf.set_title("Predictive performance by split")
    ax_perf.set_xlim(-0.6, len(splits) - 0.4)
    # For R² / AUC start at a readable baseline; don't force 0 if values are high.
    ymin, ymax = ax_perf.get_ylim()
    if metric in {"r2", "roc_auc", "pr_auc", "spearman", "balanced_accuracy", "f1", "accuracy"}:
        ax_perf.set_ylim(min(ymin, 0.0) if ymin < 0.15 else 0.0, max(ymax, 1.02) if ymax > 0.85 else ymax * 1.08)
    if n_models > 1:
        ax_perf.legend(frameon=False, fontsize=8, loc="best")
    ax_perf.yaxis.grid(True, linestyle="--", alpha=0.35)
    ax_perf.set_axisbelow(True)

    # --- right: NN Tanimoto distributions -----------------------------------
    # Average random-split vectors (one per seed) would over-plot; show each
    # split type once. For random, concatenate NN values across seeds so the
    # violin reflects the typical leakage, or show the first seed plus a note.
    # Cleaner: pool all random-seed NN values; one violin per splitter type.
    grouped: dict[str, list[float]] = {}
    for diag in result.diagnostics:
        grouped.setdefault(diag.split_name, []).extend(float(v) for v in diag.nn_tanimoto)
    nn_splits = _ordered_splits(list(grouped))
    data = [np.asarray(grouped[s], dtype=float) for s in nn_splits]
    colors = [SPLIT_COLORS.get(s, "#7A7A7A") for s in nn_splits]
    positions = np.arange(1, len(nn_splits) + 1)

    body = ax_nn.violinplot(
        data,
        positions=positions,
        showmeans=False,
        showmedians=False,
        showextrema=False,
        widths=0.75,
    )
    for patch, color in zip(body["bodies"], colors):
        patch.set_facecolor(color)
        patch.set_edgecolor(color)
        patch.set_alpha(0.35)

    bp = ax_nn.boxplot(
        data,
        positions=positions,
        widths=0.22,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#222222", "linewidth": 1.4},
        whiskerprops={"color": "#222222", "linewidth": 0.8},
        capprops={"color": "#222222", "linewidth": 0.8},
        boxprops={"facecolor": "white", "edgecolor": "#222222", "linewidth": 0.8},
    )
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)

    ax_nn.axhline(0.7, color="#666666", linestyle="--", linewidth=0.8, zorder=0)
    ax_nn.axhline(0.85, color="#666666", linestyle=":", linewidth=0.8, zorder=0)
    ax_nn.text(len(nn_splits) + 0.45, 0.70, "0.70", va="center", ha="left", fontsize=7, color="#555555")
    ax_nn.text(len(nn_splits) + 0.45, 0.85, "0.85", va="center", ha="left", fontsize=7, color="#555555")

    ax_nn.set_xticks(positions)
    ax_nn.set_xticklabels([SPLIT_LABELS.get(s, s) for s in nn_splits])
    ax_nn.set_ylabel("Test-to-train nearest-neighbour Tanimoto")
    ax_nn.set_title("Analogue leakage by split")
    ax_nn.set_ylim(-0.02, 1.05)
    ax_nn.yaxis.grid(True, linestyle="--", alpha=0.35)
    ax_nn.set_axisbelow(True)

    fig.suptitle(
        "How much does a random split overestimate QSAR performance?",
        fontsize=12,
        fontweight="bold",
        y=1.03,
    )

    if output is None:
        return None
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path
