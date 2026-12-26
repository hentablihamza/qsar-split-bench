"""JSON and Markdown reports for a split-benchmark run."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qsar_split_bench.benchmark import BenchmarkResult
from qsar_split_bench.version import __version__

SPLIT_LABELS = {
    "random": "Random",
    "scaffold": "Bemis–Murcko scaffold",
    "butina": "Butina cluster",
    "time": "Time (chronological)",
}
METRIC_LABELS = {
    "r2": "R²",
    "rmse": "RMSE",
    "mae": "MAE",
    "spearman": "Spearman ρ",
    "roc_auc": "ROC-AUC",
    "pr_auc": "PR-AUC",
    "f1": "F1",
    "balanced_accuracy": "Balanced accuracy",
    "accuracy": "Accuracy",
}


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_json_safe(v) for v in value.tolist()]
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return None if not np.isfinite(v) else v
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if value is None:
        return None
    return value


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "—"
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        return str(int(value))
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _pct(value: Any, digits: int = 1) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "—"
    return f"{100.0 * float(value):.{digits}f}%"


def _mean_std(series: pd.Series, digits: int = 3) -> str:
    series = pd.to_numeric(series, errors="coerce")
    series = series.dropna()
    if series.empty:
        return "—"
    mean = float(series.mean())
    if len(series) == 1:
        return _fmt(mean, digits)
    std = float(series.std(ddof=1))
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def _performance_table(result: BenchmarkResult) -> tuple[list[str], pd.DataFrame]:
    frame = result.metrics_frame()
    if frame.empty:
        return [], frame
    metric_cols = [
        c
        for c in frame.columns
        if c not in {"splitter", "model", "seed", "n_train", "n_test", "note"}
    ]
    header = ["Split", "Model", "N train", "N test"] + [METRIC_LABELS.get(c, c) for c in metric_cols]
    rows: list[dict[str, Any]] = []
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * 2 + ["---:"] * (len(header) - 2)) + " |",
    ]
    for (splitter, model), sub in frame.groupby(["splitter", "model"], sort=False):
        n_train = int(sub["n_train"].iloc[0])
        n_test = int(sub["n_test"].iloc[0])
        cells = [
            SPLIT_LABELS.get(splitter, splitter),
            str(model),
            str(n_train),
            str(n_test),
        ]
        row: dict[str, Any] = {
            "splitter": splitter,
            "model": model,
            "n_train": n_train,
            "n_test": n_test,
        }
        for col in metric_cols:
            cells.append(_mean_std(sub[col]))
            row[col + "_mean"] = float(pd.to_numeric(sub[col], errors="coerce").mean())
            if len(sub) > 1:
                row[col + "_std"] = float(pd.to_numeric(sub[col], errors="coerce").std(ddof=1))
        lines.append("| " + " | ".join(cells) + " |")
        rows.append(row)
    return lines, pd.DataFrame(rows)


def _diagnostics_table(result: BenchmarkResult) -> list[str]:
    # Average random-split diagnostics across seeds; keep other splits as-is.
    records = [d.to_dict(include_vector=False) for d in result.diagnostics]
    if not records:
        return ["_No diagnostics were computed._"]
    frame = pd.DataFrame(records)
    header = [
        "Split",
        "N train",
        "N test",
        "NN Tanimoto mean",
        "NN Tanimoto median",
        "% NN ≥ 0.70",
        "% NN ≥ 0.85",
        "Scaffold overlap",
        "KS (target)",
    ]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] + ["---:"] * (len(header) - 1)) + " |",
    ]
    # Preserve first-seen splitter order.
    order = list(dict.fromkeys(frame["split_name"].tolist()))
    for name in order:
        sub = frame[frame["split_name"] == name]
        n_train = int(round(sub["n_train"].mean()))
        n_test = int(round(sub["n_test"].mean()))
        lines.append(
            "| "
            + " | ".join(
                [
                    SPLIT_LABELS.get(name, name),
                    str(n_train),
                    str(n_test),
                    _mean_std(sub["nn_tanimoto_mean"]),
                    _mean_std(sub["nn_tanimoto_median"]),
                    _pct(sub["frac_nn_ge_07"].mean()),
                    _pct(sub["frac_nn_ge_085"].mean()),
                    _pct(sub["scaffold_overlap_frac"].mean()),
                    _mean_std(sub["ks_statistic"]) if sub["ks_statistic"].notna().any() else "—",
                ]
            )
            + " |"
        )
    return lines


def _takeaway(result: BenchmarkResult) -> str:
    if not result.optimism_gaps:
        return (
            "Optimism gaps were not computed (a random split is required as the "
            "baseline). Compare the performance table and the nearest-neighbour "
            "Tanimoto diagnostics to judge how much chemical overlap remains."
        )
    primary = result.primary_metric
    primary_label = METRIC_LABELS.get(primary, primary)
    # Prefer RF if present, else the first model.
    models = list(dict.fromkeys(g["model"] for g in result.optimism_gaps))
    model = "rf" if "rf" in models else models[0]
    relevant = [g for g in result.optimism_gaps if g["model"] == model]
    bits: list[str] = []
    for gap in relevant:
        other = gap["compared_to"]
        other_label = SPLIT_LABELS.get(other, other)
        gval = gap.get("gap")
        r_val = gap.get(f"random_{primary}")
        o_val = gap.get(f"{other}_{primary}")
        if gval is None:
            continue
        direction = "overestimated" if gval > 0 else "underestimated"
        bits.append(
            f"a random split {direction} {model.upper()} {primary_label} by "
            f"{abs(float(gval)):.3f} relative to the {other_label} split "
            f"(random { _fmt(r_val) } vs {other_label} { _fmt(o_val) })"
        )

    # Leakage sentence from averaged diagnostics.
    by_name: dict[str, list] = {}
    for d in result.diagnostics:
        by_name.setdefault(d.split_name, []).append(d)
    leak_bits = []
    for name in ("random", "scaffold", "butina", "time"):
        if name not in by_name:
            continue
        med = float(np.mean([d.nn_tanimoto_median for d in by_name[name]]))
        frac = float(np.mean([d.frac_nn_ge_07 for d in by_name[name]]))
        leak_bits.append(
            f"{SPLIT_LABELS[name]} median NN Tanimoto {med:.3f} "
            f"({_pct(frac)} of test molecules ≥ 0.70)"
        )

    opener = (
        f"On this dataset ({result.n_valid} valid molecules"
        f"{'' if result.n_invalid == 0 else f', {result.n_invalid} dropped'}), "
    )
    if bits:
        body = opener + "; ".join(bits) + "."
    else:
        body = opener + "see the performance table for per-split scores."
    if leak_bits:
        body += " Analog overlap: " + "; ".join(leak_bits) + "."
    body += (
        " If a paper reports only a random split, this is the kind of optimistic "
        "bias to look for. A scaffold or cluster split gives a more realistic estimate "
        "of performance on unseen chemotypes."
    )
    return body


def render_markdown(result: BenchmarkResult) -> str:
    """Crisp Markdown summary of performance, leakage, and optimism gaps."""
    cfg = result.config
    lines = [
        f"# qsar-split-bench report",
        "",
        f"Generated by **qsar-split-bench** {__version__}.",
        "",
        "## Setup",
        "",
        f"- Task: `{cfg.task}`",
        f"- SMILES column: `{cfg.smiles_col}`; target column: `{cfg.target_col}`",
        f"- Input rows: {result.n_input}; valid molecules: {result.n_valid}; dropped: {result.n_invalid}",
        f"- Test size: {cfg.test_size}",
        f"- Splitters: {', '.join(cfg.splitters)}"
        + (f"; random seeds: {cfg.seeds}" if "random" in [s.lower() for s in cfg.splitters] else ""),
        f"- Models: {', '.join(cfg.models)}",
        f"- Morgan fingerprints: radius {cfg.radius}, {cfg.n_bits} bits",
    ]
    if "butina" in [s.lower() for s in cfg.splitters] or "butina_cluster" in [s.lower() for s in cfg.splitters]:
        lines.append(f"- Butina Tanimoto distance cutoff: {cfg.butina_cutoff}")
    if cfg.date_col:
        lines.append(f"- Date column: `{cfg.date_col}`")
    lines += ["", "## Predictive performance", ""]
    perf_lines, _ = _performance_table(result)
    lines.extend(perf_lines or ["_No models were evaluated._"])
    if "random" in [s.lower() for s in cfg.splitters] and len(cfg.seeds) > 1:
        lines.append("")
        lines.append(
            "Random-split scores are the mean ± standard deviation across "
            f"seeds {cfg.seeds}."
        )
    lines += ["", "## Leakage and domain-shift diagnostics", ""]
    lines.extend(_diagnostics_table(result))
    lines += [
        "",
        "NN Tanimoto is the Morgan similarity of each test molecule to its "
        "*nearest* training-set neighbour. Scaffold overlap is the fraction of "
        "unique Bemis–Murcko scaffolds in the test set that also appear in train "
        "(0 by construction for a scaffold split). KS is the two-sample "
        "Kolmogorov–Smirnov statistic on the target distribution (regression only).",
        "",
        "## Optimism gap",
        "",
        _takeaway(result),
        "",
    ]
    if result.optimism_gaps:
        lines += [
            "The **optimism gap** is the difference between random-split performance "
            "and a structure-aware split, averaged over seeds. A positive gap means "
            "the random split looked better (higher R² / AUC, or lower RMSE / MAE).",
            "",
        ]
        # Compact gap table for the primary metric.
        header = ["Model", "Compared to", f"Random {METRIC_LABELS.get(result.primary_metric, result.primary_metric)}",
                  f"Comparator {METRIC_LABELS.get(result.primary_metric, result.primary_metric)}", "Optimism gap"]
        lines += [
            "| " + " | ".join(header) + " |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
        for gap in result.optimism_gaps:
            other = gap["compared_to"]
            lines.append(
                "| "
                + " | ".join(
                    [
                        str(gap["model"]),
                        SPLIT_LABELS.get(other, other),
                        _fmt(gap.get(f"random_{result.primary_metric}")),
                        _fmt(gap.get(f"{other}_{result.primary_metric}")),
                        _fmt(gap.get("gap")),
                    ]
                )
                + " |"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def result_to_json(result: BenchmarkResult) -> dict[str, Any]:
    cfg = result.config
    return _json_safe(
        {
            "package": "qsar-split-bench",
            "version": __version__,
            "config": {
                "smiles_col": cfg.smiles_col,
                "target_col": cfg.target_col,
                "task": cfg.task,
                "test_size": cfg.test_size,
                "models": list(cfg.models),
                "splitters": list(cfg.splitters),
                "seeds": list(cfg.seeds),
                "radius": cfg.radius,
                "n_bits": cfg.n_bits,
                "butina_cutoff": cfg.butina_cutoff,
                "generic_scaffolds": cfg.generic_scaffolds,
                "date_col": cfg.date_col,
                "n_estimators": cfg.n_estimators,
            },
            "n_input": result.n_input,
            "n_valid": result.n_valid,
            "n_invalid": result.n_invalid,
            "primary_metric": result.primary_metric,
            "metrics": result.metrics,
            "diagnostics": [d.to_dict(include_vector=True) for d in result.diagnostics],
            "optimism_gaps": result.optimism_gaps,
            "takeaway": _takeaway(result),
        }
    )


def write_report(
    result: BenchmarkResult,
    markdown_path: str | Path | None = None,
    json_path: str | Path | None = None,
) -> dict[str, Path]:
    """Write Markdown and/or JSON reports. Returns the paths that were written."""
    written: dict[str, Path] = {}
    if markdown_path is not None:
        path = Path(markdown_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_markdown(result), encoding="utf-8")
        written["markdown"] = path
    if json_path is not None:
        path = Path(json_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result_to_json(result), indent=2), encoding="utf-8")
        written["json"] = path
    return written
